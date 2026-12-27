// External clients: GPU work recorded outside any graph and ordered through the runtime's sequencer. See ExternalClient.h.
#include "OpenRenderGraph/ExternalClient.h"
#include "Render/Validation/Memcheck.h"
#include "RenderGraphPersistentState.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Render/CommandListPool.h"
#include "Render/Capture/Journal.h"

#include <spdlog/spdlog.h>

namespace org {

namespace {
std::atomic<bool> g_exclusiveCheck{false};
std::atomic<uint64_t> g_exclusiveMisses{0};
}

void ExternalClient::SetExclusiveCheck(bool on) noexcept { g_exclusiveCheck.store(on, std::memory_order_release); }
uint64_t ExternalClient::ExclusiveCheckMisses() noexcept { return g_exclusiveMisses.load(std::memory_order_acquire); }

struct ExternalClient::SlotState {
	Queue queue;
	rhi::TimelinePtr timeline;
	uint64_t identity = 0;
	uint64_t next = 1;
	std::shared_ptr<CommandListPool> pool;
	// Command lists of submissions that may still be running, with the timeline value that marks each one done.
	std::deque<std::pair<uint64_t, CommandListPair>> running;
	// Objects held for submissions that may still be running, with the same timeline values.
	std::deque<std::pair<uint64_t, std::shared_ptr<const void>>> held;
	// The completed value the last retirement saw. Retirement is skipped while no slot moves past it.
	uint64_t retired = 0;
};

// Recently built publications, keyed by what they were built from: the slot, and for each access its resource, its current
// backing (RotationKeyOfResource), range and state. Consecutive uploads usually touch the same backings, so a hit skips
// capturing bindings and building. The bindings' captured states may be out of date by then, but admission only uses them
// for a backing the ledgers don't know yet.
// A publication's bindings hold their backings' allocations. So an entry goes once a resource it was built from is gone or
// has another backing: its key can never match again, and it would keep the old memory alive. Native mode makes few
// external submissions once a scene settles, so without this a texture made again at each window resize stayed in memory.
struct ExternalClient::PublicationCache {
	static constexpr size_t kEntries = 32;
	struct Source {
		std::weak_ptr<Resource> resource;  // empty for a resource no shared_ptr owns; such a source is never stale
		RotationKey backing;
		bool tracked = false;
	};
	struct Entry {
		std::vector<uint64_t> key;
		std::shared_ptr<const persistent::SelectedPublication> publication;
		std::vector<Source> sources;
		uint64_t lastUse = 0;
	};
	std::vector<Entry> entries;
	uint64_t clock = 0;

	// Drops the entries a resource of which is gone. Cheap: no lock is taken.
	void DropExpired() {
		std::erase_if(entries, [](const Entry& entry) {
			return std::ranges::any_of(entry.sources, [](const Source& source) { return source.tracked && source.resource.expired(); });
		});
	}
	// Drops the entries a resource of which is gone or has another backing now.
	void DropStale() {
		std::erase_if(entries, [](const Entry& entry) {
			return std::ranges::any_of(entry.sources, [](const Source& source) {
				if (!source.tracked) return false;
				const auto resource = source.resource.lock();
				return !resource || !(RotationKeyOfResource(*resource) == source.backing);
			});
		});
	}
};

ExternalClient::ExternalClient(Desc desc) : m_desc(std::move(desc)) {
	if (!m_desc.runtime) throw std::invalid_argument("ExternalClient requires a runtime");
	if (m_desc.queues.empty()) throw std::invalid_argument("ExternalClient requires queues");
	m_empty = std::make_unique<persistent::GraphProgram>();
	m_admission = std::make_unique<persistent::SynchronousAdmission>(m_desc.capacity,
		std::function<void(std::shared_ptr<const void>)>{},
		m_desc.runtime->Sequencer());
	m_workspace = std::make_unique<compiler::CompileWorkspace>();
	m_workspace->SetScheduleCache(m_desc.runtime->Schedules());
	m_slots.resize(m_desc.queues.size());
	m_publications = std::make_unique<PublicationCache>();
	m_kept = std::make_unique<relocation::KeeperListing>([this](relocation::Keepers& keepers) {
		std::lock_guard lock(m_mutex);
		for (const auto& entry : m_publications->entries) persistent::ListKept(m_desc.name + "'s cache", entry.publication, {}, keepers);
		m_admission->ForEachRetained([&](const auto& publication) {
			persistent::ListKept(m_desc.name + "'s work on the GPU", publication, {}, keepers, relocation::Keep::UntilGpuDone);
		});
	});
}

ExternalClient::~ExternalClient() {
	// Queued submissions name this client: they go to the queue first. Not on the submission thread itself, which would wait
	// for its own queue (the host retires a graph only once its queued work has passed, so none is left then).
	if (m_queuedPending.load(std::memory_order_acquire)) {
		const auto router = Router();
		if (router && router->OnThread()) {
			spdlog::error("ExternalClient {}: destroyed on the submission thread with {} queued submissions", m_desc.name,
				m_queuedPending.load(std::memory_order_acquire));
		} else {
			std::unique_lock done(m_queuedDoneMutex);
			m_queuedDone.wait(done, [&] { return m_queuedPending.load(std::memory_order_acquire) == 0; });
		}
	}
	m_kept.reset();  // without the lock below, which a report takes inside its own
	std::lock_guard lock(m_mutex);
	for (auto& slot : m_slots) {
		if (!slot || !slot->timeline || slot->next == 1) continue;
		slot->timeline->HostWait(slot->next - 1);
	}
	RetireLocked(true);
	// A timeline reads its last value a moment before the submission that signals it counts as complete. Vulkan allows a
	// semaphore to be destroyed only after that, and other queues may still run work that waited on it. So the timelines go
	// to the deferred deletions, which destroy them once every queue is past all of that work.
	auto& deletions = DeletionManager::GetInstance();
	for (auto& slot : m_slots)
		if (slot && slot->timeline) {
			m_desc.runtime->Sequencer()->RetireTimeline(slot->identity);
			m_desc.runtime->NoteTimelineDestroyed(slot->timeline.Get());
			deletions.MarkForDelete(rhi::helpers::AnyObjectPtr(std::move(slot->timeline)), m_desc.name + " timeline");
		}
	// The queued timelines were signalled with the slots' submissions (or on their queues after a failure), waited for above.
	// Callers may still hold points on them (a readback polled after its graph went), which count as reached from here on.
	for (size_t slot = 0; slot < m_queuedTimelines.size(); ++slot) {
		if (!m_queuedTimelines[slot]) continue;
		if (m_queuedValues[slot]) (void)m_queuedTimelines[slot]->HostWait(m_queuedValues[slot]);
		m_desc.runtime->NoteTimelineDestroyed(m_queuedTimelines[slot].Get());
		deletions.MarkForDelete(rhi::helpers::AnyObjectPtr(std::move(m_queuedTimelines[slot])), m_desc.name + " queued timeline");
	}
}

std::shared_ptr<ExternalSubmitRouter> ExternalClient::Router() {
	std::lock_guard lock(m_routerMutex);
	return m_desc.router;
}

void ExternalClient::SetRouter(std::shared_ptr<ExternalSubmitRouter> router) {
	std::lock_guard lock(m_routerMutex);
	m_desc.router = std::move(router);
}

ExternalClient::SlotState& ExternalClient::Slot(uint32_t slot) {
	if (slot >= m_slots.size()) throw std::out_of_range("ExternalClient queue slot");
	auto& state = m_slots[slot];
	if (!state) {
		BT_ZONE_SCOPE("ORG.ExternalClient.CreateSlot");
		state = std::make_unique<SlotState>();
		state->queue = m_desc.queues[slot];
		auto device = m_desc.runtime->Device();
		const auto name = m_desc.name + ".Slot" + std::to_string(slot);
		if (device.CreateTimeline(state->timeline, 0, name.c_str()) != rhi::Result::Ok || !state->timeline)
			throw std::runtime_error("ExternalClient timeline creation failed");
		state->identity = m_desc.runtime->TimelineIdentity(state->timeline.Get());
		state->pool = std::make_shared<CommandListPool>(device, state->queue.kind);
	}
	return *state;
}

uint32_t ExternalClient::UsedSlots() {
	std::lock_guard lock(m_mutex);
	uint32_t mask = 0;
	for (size_t slot = 0; slot < m_slots.size() && slot < 32; ++slot)
		if (m_slots[slot]) mask |= 1u << slot;
	return mask;
}

void ExternalClient::Prewarm(uint32_t slots) {
	std::lock_guard lock(m_mutex);
	for (size_t slot = 0; slot < m_slots.size() && slot < 32; ++slot) {
		if (!(slots & (1u << slot))) continue;
		auto& state = Slot(static_cast<uint32_t>(slot));
		// Each submission takes a list for its work and one for its barriers, and a frame submits several (readbacks, streaming
		// uploads): enough for one frame stand ready, made in the background.
		if (state.pool) state.pool->PublishDemand(6, 0);
	}
}

void ExternalClient::ShutdownTaskWorkers() {
	std::lock_guard lock(m_mutex);
	for (auto& slot : m_slots)
		if (slot && slot->pool) slot->pool->ShutdownBackgroundReset();
}

void ExternalClient::Retire() {
	std::lock_guard lock(m_mutex);
	RetireLocked();
}

void ExternalClient::RetireLocked(bool wait) {
	std::vector<compiler::ExecutionTimelinePoint> completed;
	for (auto& slot : m_slots) {
		if (!slot || !slot->timeline) continue;
		const auto value = (std::min)(slot->timeline->GetCompletedValue(), slot->next - 1);
		m_ledgerRetirementDue = m_ledgerRetirementDue || value > slot->retired;
		slot->retired = (std::max)(slot->retired, value);
		completed.push_back({slot->identity, value});
		while (!slot->running.empty() && slot->running.front().first <= value) {
			slot->pool->Recycle(std::move(slot->running.front().second), 0);
			slot->running.pop_front();
		}
		while (!slot->held.empty() && slot->held.front().first <= value) slot->held.pop_front();
	}
	while (!m_inFlight.empty() && m_slots[m_inFlight.front().slot]->timeline->GetCompletedValue() >= m_inFlight.front().value)
		m_inFlight.pop_front();
	if (!m_ledgerRetirementDue) return;
	const auto sequencer = wait ? m_admission->HoldSequencer() : m_admission->TryHoldSequencer();
	if (!sequencer.owns_lock()) return;
	for (auto& point : completed) point.value = (std::min)(point.value, m_admission->Submitted(point.timeline));
	m_admission->RetireCompleted(completed);
	m_ledgerRetirementDue = false;
}

// What Record took for SubmitRecorded.
struct ExternalClient::Recorded {
	// From before anything of the accesses' backings is read until the ledgers know the work. A move in between would copy the resources
	// without its writes, which then go to the memory they left.
	std::vector<relocation::Hold> holds;
	uint32_t slot = 0;
	std::shared_ptr<const persistent::SelectedPublication> publication;
	CommandListPair body;  // closed
	std::vector<rhi::TimelinePoint> signals;
	std::vector<rhi::TimelinePoint> waits;
	std::shared_ptr<const void> keepAlive;
	// A queued submission's failure report: the flag its Signal shares.
	std::shared_ptr<std::atomic<bool>> failed;
	// The exclusive accesses' backings and names, for the exclusive-access check. Empty while it is off.
	std::vector<std::pair<rhi::ResourceHandle, std::string>> exclusive;
};

// One submission's value on its slot, and what is kept until the GPU reaches it. All of it is noted before the queue gets the
// work, so once the queue has it nothing can fail that would free it. Work the queue refused gives its value and lists back.
struct ExternalClient::Submission {
	ExternalClient& client;
	SlotState& slot;
	const uint32_t index;
	const uint64_t value;
	bool taken = false;  // the queue has the work, and signals its values

	Submission(ExternalClient& owner, uint32_t slotIndex, SlotState& state) noexcept
		: client(owner), slot(state), index(slotIndex), value(state.next++) {}
	Submission(const Submission&) = delete;
	Submission& operator=(const Submission&) = delete;
	~Submission() {
		if (taken) return;
		while (!slot.running.empty() && slot.running.back().first == value) {
			slot.pool->Recycle(std::move(slot.running.back().second), 0);
			slot.running.pop_back();
		}
		while (!slot.held.empty() && slot.held.back().first == value) slot.held.pop_back();
		auto& inFlight = client.m_inFlight;
		if (!inFlight.empty() && inFlight.back().slot == index && inFlight.back().value == value) inFlight.pop_back();
		--slot.next;  // Nothing will signal this value, and shutdown waits for the last one taken.
	}
	rhi::TimelinePoint Point() const { return {slot.timeline->GetHandle(), value}; }
	void Keep(CommandListPair&& lists) {
		if (lists.list) slot.running.emplace_back(value, std::move(lists));
	}
	void Hold(std::shared_ptr<const void> object) {
		if (object) slot.held.emplace_back(value, std::move(object));
	}
	void NoteInFlight() { client.m_inFlight.push_back({index, value}); }
	void Submit(std::span<const rhi::CommandList> lists, const rhi::SubmitDesc& desc) {
		const capture::Naming naming(client.m_desc.name.c_str());
		const auto result = slot.queue.queue.Submit({lists.data(), static_cast<uint32_t>(lists.size())}, desc);
		if (result != rhi::Result::Ok) throw std::runtime_error(std::string("ExternalClient submission failed: ") + rhi::ResultName(result));
		taken = true;
	}
};

void ExternalClient::FinishUnnotedLocked(SlotState& slot, uint64_t value, const char* what) noexcept {
	// Bounded: the work may wait for a point that another thread submits, and that thread may need the sequencer held here.
	constexpr uint32_t kTimeoutMs = 5000;
	const auto waited = slot.timeline->HostWait(value, kTimeoutMs);
	try {
		spdlog::error("ExternalClient {}: the queue has a submission that the ledgers could not note ({}). {}. The states they hold of its "
			"resources may be wrong", m_desc.name, what, waited == rhi::Result::Ok ? "Waited for the GPU to finish it" : "It did not finish in time");
		if (m_admission->Submitted(slot.identity) < value) m_admission->ExtendSubmitted({slot.identity, value});
	} catch (...) {
	}
	basic_telemetry::AddCounter("ORG.ExternalClient.Unnoted");
}

ExternalClient::Signal ExternalClient::Submit(uint32_t slotIndex, std::span<const Access> accesses,
	const std::function<void(rhi::CommandList&)>& record, std::span<const rhi::TimelinePoint> signals,
	std::shared_ptr<const void> keepAlive, std::span<const rhi::TimelinePoint> extraWaits, bool cachePublication) {
	const auto router = Router();
	if (!router || !router->MustQueue())
		return SubmitRecorded(Record(slotIndex, accesses, record, signals, std::move(keepAlive), extraWaits, cachePublication));
	// Off the submission thread, with work queued there: record now (the caller's captures are valid only during this call),
	// and admit and submit behind that work. The admission then starts from the states the queued executions leave.
	BT_ZONE_SCOPE("ORG.ExternalClient.Queue");
	auto recorded = Record(slotIndex, accesses, record, signals, std::move(keepAlive), extraWaits, cachePublication);
	recorded->failed = std::make_shared<std::atomic<bool>>(false);
	// Values are reserved and pushed under one lock: the thread submits them in push order, so each slot's queued timeline
	// is signalled in increasing order.
	std::lock_guard queueLock(m_queueMutex);
	if (m_queuedTimelines.size() < m_desc.queues.size()) {
		m_queuedTimelines.resize(m_desc.queues.size());
		m_queuedValues.resize(m_desc.queues.size(), 0);
	}
	auto& timeline = m_queuedTimelines[slotIndex];
	if (!timeline) {
		const auto name = m_desc.name + ".Queued" + std::to_string(slotIndex);
		if (m_desc.runtime->Device().CreateTimeline(timeline, 0, name.c_str()) != rhi::Result::Ok || !timeline)
			throw std::runtime_error("ExternalClient queued timeline creation failed");
	}
	const auto value = ++m_queuedValues[slotIndex];
	recorded->signals.push_back({timeline->GetHandle(), value});
	const Signal result{timeline.Get(), value, recorded->failed};
	m_queuedPending.fetch_add(1, std::memory_order_acq_rel);
	if (router->Queue([this, recorded] { SubmitQueued(recorded); })) {
		m_queuedTotal.fetch_add(1, std::memory_order_relaxed);
		basic_telemetry::AddCounter("ORG.ExternalClient.Queued");
		return result;
	}
	// The thread takes no more work (the host's end): submitted here, still in value order (the lock is held).
	m_queuedPending.fetch_sub(1, std::memory_order_acq_rel);
	try {
		(void)SubmitRecorded(recorded);
	} catch (...) {
		--m_queuedValues[slotIndex];  // Nothing will signal it, and shutdown waits for the last one reserved.
		throw;
	}
	return result;
}

void ExternalClient::SubmitQueued(const std::shared_ptr<Recorded>& recorded) {
	BT_ZONE_SCOPE("ORG.ExternalClient.SubmitQueued");
	// The caller has returned, so a failure cannot throw to it. A throw here means that the queue never got the work, so nothing has
	// signalled its values. It is reported instead:
	// - the Signal's failed flag is set,
	// - then the values are signalled anyway, without the work, so no wait on them hangs.
	const auto slot = recorded->slot;
	const auto signals = recorded->signals;
	const auto failed = recorded->failed;
	const auto fail = [&](const char* what) {
		spdlog::error("ExternalClient {}: a queued submission failed: {}", m_desc.name, what);
		m_queuedFailed.fetch_add(1, std::memory_order_relaxed);
		basic_telemetry::AddCounter("ORG.ExternalClient.QueuedFailed");
		if (failed) failed->store(true, std::memory_order_release);
		for (const auto& point : signals) (void)m_desc.queues[slot].queue.Signal(point);
	};
	try {
		(void)SubmitRecorded(recorded);
	} catch (const std::exception& error) {
		fail(error.what());
	} catch (...) {
		fail("unknown error");
	}
	{
		std::lock_guard done(m_queuedDoneMutex);
		m_queuedPending.fetch_sub(1, std::memory_order_acq_rel);
	}
	m_queuedDone.notify_all();
}

std::shared_ptr<ExternalClient::Recorded> ExternalClient::Record(uint32_t slotIndex, std::span<const Access> accesses,
	const std::function<void(rhi::CommandList&)>& record, std::span<const rhi::TimelinePoint> signals,
	std::shared_ptr<const void> keepAlive, std::span<const rhi::TimelinePoint> extraWaits, bool cachePublication) {
	BT_ZONE_SCOPE("ORG.ExternalClient.RecordWork");
	for (const auto& signal : signals)
		if (!signal.value || signal.value == UINT64_MAX) throw std::invalid_argument("ExternalClient: a signal has no value a queue can signal");
	std::lock_guard lock(m_mutex);
	auto recorded = std::make_shared<Recorded>();
	recorded->holds.reserve(accesses.size());
	for (const auto& access : accesses) {
		if (!access.resource) throw std::invalid_argument("ExternalClient access has no resource");
		// One that no shared_ptr owns has no mover either.
		const auto& hold = recorded->holds.emplace_back(UnwrapDynamic(access.resource)->weak_from_this().lock(), relocation::HoldReason::OutsideWork);
		if (!hold.Ready()) throw ResourceMoving("ExternalClient: '" + access.resource->GetName() + "' is being moved");
	}
	auto& slot = Slot(slotIndex);
	std::vector<compiler::CompileQueue> queues;
	for (const auto& queue : m_desc.queues)
		queues.push_back({0, true, queue.kind == rhi::QueueKind::Copy && m_desc.runtime->Backend() == rhi::Backend::D3D12});
	// Look for a publication built from the same accesses.
	std::vector<uint64_t> key{slotIndex};
	key.reserve(1 + accesses.size() * 12);
	for (const auto& access : accesses) {
		const auto shape = ShapeOf(*access.resource);
		const auto range = LowerRange(access.range, shape);
		if (!range) continue;
		auto state = LowerState(access.state);
		state.write = state.write || access.exclusive;
		const auto backing = RotationKeyOfResource(*access.resource);
		key.insert(key.end(), {reinterpret_cast<uintptr_t>(access.resource), backing.concreteID, backing.backingGeneration,
			reinterpret_cast<uintptr_t>(backing.views), (uint64_t{backing.apiGeneration} << 32) | backing.apiIndex,
			(uint64_t{range->mip} << 32) | range->mips, (uint64_t{range->slice} << 32) | range->slices,
			state.access, state.layout, state.sync, state.write ? 1u : 0u});
	}
	basic_telemetry::AddCounter("ORG.ExternalClient.Accesses", static_cast<int64_t>(accesses.size()));
	auto& cache = *m_publications;
	cache.DropExpired();
	std::shared_ptr<const persistent::SelectedPublication> publication;
	auto found = cachePublication ? std::ranges::find(cache.entries, key, &PublicationCache::Entry::key) : cache.entries.end();
	if (found != cache.entries.end()) {
		found->lastUse = ++cache.clock;
		publication = found->publication;
		basic_telemetry::AddCounter("ORG.ExternalClient.PublicationReuses");
	} else {
		std::vector<persistent::ExternalAccess> lowered;
		lowered.reserve(accesses.size());
		{
		BT_ZONE_SCOPE("ORG.ExternalClient.CaptureBindings");
		for (uint32_t index = 0; index < accesses.size(); ++index) {
			const auto& access = accesses[index];
			const auto shape = ShapeOf(*access.resource);
			const auto range = LowerRange(access.range, shape);
			if (!range) continue;
			auto binding = CaptureSlotBinding(*access.resource, index, shape);
			if (!binding) throw std::runtime_error("ExternalClient resource has no backing: " + access.resource->GetName());
			auto state = LowerState(access.state);
			state.write = state.write || access.exclusive;
			lowered.push_back({std::move(*binding), *range, state});
		}
		}
		publication = persistent::BuildExternalPublication(*m_empty, queues, slotIndex, lowered, *m_workspace);
		if (!publication) throw std::runtime_error("ExternalClient publication failed to build");
		if (cachePublication) {
			cache.DropStale();
			if (cache.entries.size() >= PublicationCache::kEntries)
				cache.entries.erase(std::ranges::min_element(cache.entries, {}, &PublicationCache::Entry::lastUse));
			std::vector<PublicationCache::Source> sources;
			sources.reserve(accesses.size());
			for (const auto& access : accesses) {
				PublicationCache::Source source;
				source.resource = access.resource->weak_from_this();
				source.tracked = !source.resource.expired();
				if (source.tracked) source.backing = RotationKeyOfResource(*access.resource);
				sources.push_back(std::move(source));
			}
			cache.entries.push_back({std::move(key), publication, std::move(sources), ++cache.clock});
		}
	}

	// Record the caller's commands first, outside the sequencer lock. They don't depend on the barriers computed below.
	CommandListPair body;
	{ BT_ZONE_SCOPE("ORG.ExternalClient.RequestList"); body = slot.pool->Request(); }
	auto bodyList = body.list.Get();
#if ORG_ENABLE_MEMCHECK
	// The caller's commands may write what its accesses declare written, whole resources.
	if (rhi::memcheck::Active()) {
		std::vector<rhi::memcheck::DeclaredUse> declared;
		declared.reserve(accesses.size());
		for (const auto& access : accesses) {
			if (!access.resource) continue;
			rhi::memcheck::DeclaredUse use;
			use.resource = access.resource->GetAPIResource().GetHandle();
			use.write = LowerState(access.state).write || access.exclusive;
			use.how = memcheck::WriteKindOf(LowerState(access.state).access);
			declared.push_back(use);
		}
		memcheck::Annotate(bodyList, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::ExternalClient, "ExternalClient", std::move(declared)));
	}
#endif
	{ BT_ZONE_SCOPE("ORG.ExternalClient.Record"); if (record) record(bodyList); }
	if (bodyList.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient command list close failed");
	body.EndRecording();
	recorded->slot = slotIndex;
	recorded->publication = std::move(publication);
	recorded->body = std::move(body);
	recorded->signals.assign(signals.begin(), signals.end());
	recorded->waits.assign(extraWaits.begin(), extraWaits.end());
	recorded->keepAlive = std::move(keepAlive);
	if (g_exclusiveCheck.load(std::memory_order_acquire))
		for (const auto& access : accesses)
			if (access.exclusive) recorded->exclusive.emplace_back(access.resource->GetAPIResource().GetHandle(), access.resource->GetName());
	return recorded;
}

ExternalClient::Signal ExternalClient::SubmitRecorded(std::shared_ptr<Recorded> recorded) {
	BT_ZONE_SCOPE("ORG.ExternalClient.Submit");
	if (!recorded || !recorded->body.list) throw std::invalid_argument("ExternalClient: SubmitRecorded needs work from Record, once");
	// Called while a pass records at execution: the submitting thread's held group goes to the queue first.
	if (!RenderGraph::FlushRecordingSubmitCarry()) throw std::runtime_error("ExternalClient: a held queue submission was refused");
	std::lock_guard lock(m_mutex);
	const uint32_t slotIndex = recorded->slot;
	auto& slot = Slot(slotIndex);
	{ BT_ZONE_SCOPE("ORG.ExternalClient.Retire"); RetireLocked(); }
	// The admission keeps each submission's publication until the GPU finishes it. When it is full, wait for the oldest.
	while (m_admission->RetainedFrames() + 1 >= m_desc.capacity && !m_inFlight.empty()) {
		BT_ZONE_SCOPE("ORG.ExternalClient.WaitForCapacity");
		const auto oldest = m_inFlight.front();
		runtime::NoteLateWait("the GPU (an external client's oldest submission)");
		m_slots[oldest.slot]->timeline->HostWait(oldest.value);
		RetireLocked(true);
	}
	const auto& publication = recorded->publication;
	auto& body = recorded->body;
	auto bodyList = body.list.Get();
	const std::span<const rhi::TimelinePoint> signals = recorded->signals;
	const std::span<const rhi::TimelinePoint> extraWaits = recorded->waits;
	auto keepAlive = std::move(recorded->keepAlive);

	std::vector<compiler::ExecutionTimelinePoint> points;
	for (uint32_t index = 0; index < m_slots.size(); ++index) {
		auto& other = Slot(index);
		points.push_back({other.identity, other.next - 1});
	}
	auto admission = [&] { BT_ZONE_SCOPE("ORG.ExternalClient.Prepare"); return m_admission->Prepare(publication, points); }();
	try {
		auto hold = m_admission->HoldSequencer();
		{
			BT_ZONE_SCOPE("ORG.ExternalClient.Readmit");
			m_admission->Readmit(admission);
		}
		auto& waits = admission.incomingWaits.at(0);
		if (!recorded->exclusive.empty()) CheckExclusiveLocked(slotIndex, recorded->exclusive, waits);
		// A texture last used on another queue must be released on that queue first.
		// We submit the release there with its own signal, and this submission waits for it.
		for (const auto& release : admission.barriers.releases) SubmitReleaseLocked(release.queue, release.textures, waits);
		// Before the caller's commands, record:
		// - the entry barriers that hand each resource over from its previous user,
		// - for textures acquired from another queue family, the barriers that move them out of Common,
		// - a full memory barrier when the queue is shared with another API,
		// - the pass's own barriers.
		// After the caller's commands, record the pass's closing barriers (declared final states).
		const auto& entry = admission.barriers.batches.at(0);
		const auto* before = entry.beforePass.empty() ? nullptr : &entry.beforePass.front();
		const auto* after = entry.afterPass.empty() ? nullptr : &entry.afterPass.front();
		auto barriersOf = [](rhi::CommandList& list, std::span<const rhi::TextureBarrier> textures, std::span<const rhi::BufferBarrier> buffers) {
			if (textures.empty() && buffers.empty()) return;
			rhi::BarrierBatch barriers{};
			barriers.textures = {textures.data(), static_cast<uint32_t>(textures.size())};
			barriers.buffers = {buffers.data(), static_cast<uint32_t>(buffers.size())};
			list.Barriers(barriers);
		};
		std::vector<rhi::CommandList> lists;
		CommandListPair entryPair, exitPair;
		const bool fullBarrier = m_desc.entryFullBarrier;
		const bool entryWork = !entry.textures.empty() || !entry.buffers.empty() || !entry.acquired.empty() || fullBarrier
			|| (before && (!before->textures.empty() || !before->buffers.empty()));
		if (entryWork) {
			entryPair = slot.pool->Request();
			auto list = entryPair.list.Get();
#if ORG_ENABLE_MEMCHECK
			memcheck::Annotate(list, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::EntryBarriers, "ExternalClient entry", {}));
#endif
			barriersOf(list, entry.textures, entry.buffers);
			barriersOf(list, entry.acquired, {});
			if (fullBarrier) {
				const auto full = rhi::FullMemoryBarrier();
				rhi::BarrierBatch barriers{};
				barriers.globals = {&full, 1u};
				list.Barriers(barriers);
			}
			if (before) barriersOf(list, before->textures, before->buffers);
			if (list.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient entry list close failed");
			entryPair.EndRecording();
			lists.push_back(list);
		}
		lists.push_back(bodyList);
		if (after && (!after->textures.empty() || !after->buffers.empty())) {
			exitPair = slot.pool->Request();
			auto list = exitPair.list.Get();
#if ORG_ENABLE_MEMCHECK
			memcheck::Annotate(list, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::EntryBarriers, "ExternalClient exit", {}));
#endif
			barriersOf(list, after->textures, after->buffers);
			if (list.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient exit list close failed");
			exitPair.EndRecording();
			lists.push_back(list);
		}
		auto waitPoints = WaitPointsLocked(slot, waits);
		// The caller's own waits, already on this queue's device.
		waitPoints.insert(waitPoints.end(), extraWaits.begin(), extraWaits.end());
		Submission submission(*this, slotIndex, slot);
		const auto value = submission.value;
		std::vector<rhi::TimelinePoint> signalPoints{submission.Point()};
		signalPoints.insert(signalPoints.end(), signals.begin(), signals.end());
		compiler::GraphExecutionTimeline receipt;
		receipt.batches.resize(1);
		receipt.batches[0].signal = {slot.identity, value};
		submission.Keep(std::move(entryPair));
		submission.Keep(std::move(exitPair));
		submission.Keep(std::move(body));
		submission.Hold(std::move(keepAlive));
		submission.NoteInFlight();
		rhi::SubmitDesc submit{};
		submit.waits = {waitPoints.data(), static_cast<uint32_t>(waitPoints.size())};
		submit.signals = {signalPoints.data(), static_cast<uint32_t>(signalPoints.size())};
		{ BT_ZONE_SCOPE("ORG.ExternalClient.QueueSubmit"); submission.Submit(lists, submit); }
		// From here on the work runs and signals its values: nothing below may reach the handler of a failed submission.
		const auto unnoted = [&](const char* what) {
			FinishUnnotedLocked(slot, value, what);
			try { m_admission->Abandon(admission); } catch (...) {}  // The commit may have got past it.
		};
		try {
			BT_ZONE_SCOPE("ORG.ExternalClient.Commit");
			m_admission->Commit(admission, receipt);
		} catch (const std::exception& error) {
			unnoted(error.what());
		} catch (...) {
			unnoted("unknown error");
		}
		// The ledgers order a later move behind this work now, whoever keeps `recorded`.
		recorded->holds.clear();
		basic_telemetry::AddCounter("ORG.ExternalClient.Submissions");
		return {slot.timeline.Get(), value};
	} catch (...) {
		recorded->holds.clear();
		m_admission->Abandon(admission);
		if (body.list) slot.pool->Recycle(std::move(body), 0);
		throw;
	}
}

void ExternalClient::CheckExclusiveLocked(uint32_t slotIndex, const std::vector<std::pair<rhi::ResourceHandle, std::string>>& exclusive,
	const std::vector<compiler::ExecutionTimelinePoint>& waits) {
	// Every earlier access on another queue the ledger holds of an exclusive backing is reached, or waited for. The ledger only
	// holds submitted work, so an access on this queue runs first anyway.
	const auto& sequencer = *m_admission->Sequencer();
	const auto own = Slot(slotIndex).identity;
	std::vector<compiler::ExecutionTimelinePoint> earlier;
	for (const auto& [handle, name] : exclusive) {
		earlier.clear();
		sequencer.accesses.CollectAccesses(handle, earlier);
		for (const auto point : earlier) {
			if (point.timeline == own || sequencer.Reached(point)) continue;
			const bool covered = std::ranges::any_of(waits, [&](const auto& wait) {
				return wait.timeline == point.timeline && wait.value >= point.value;
			});
			if (covered) continue;
			const auto misses = g_exclusiveMisses.fetch_add(1, std::memory_order_acq_rel) + 1;
			if (misses <= 32)
				spdlog::error("ORG overlap check: '{}' ({}) takes '{}' exclusively without waiting for its access at timeline {} value {}",
					m_desc.name, slotIndex, name, point.timeline, point.value);
		}
	}
}

void ExternalClient::SubmitReleaseLocked(uint32_t queue, std::span<const rhi::TextureBarrier> textures,
	std::vector<compiler::ExecutionTimelinePoint>& waits) {
	auto& from = Slot(queue);
	auto pair = from.pool->Request();
	auto list = pair.list.Get();
#if ORG_ENABLE_MEMCHECK
	memcheck::Annotate(list, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::EntryBarriers, "ExternalClient release", {}));
#endif
	rhi::BarrierBatch barriers{};
	barriers.textures = {textures.data(), static_cast<uint32_t>(textures.size())};
	list.Barriers(barriers);
	if (list.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient release list close failed");
	pair.EndRecording();
	Submission submission(*this, queue, from);
	const auto signal = submission.Point();
	rhi::SubmitDesc submit{};
	submit.signals = {&signal, 1u};
	submission.Keep(std::move(pair));
	waits.push_back({from.identity, submission.value});
	submission.Submit({&list, 1u}, submit);
	m_admission->ExtendSubmitted({from.identity, submission.value});
	basic_telemetry::AddCounter("ORG.ExternalClient.HandoffReleases");
}

std::vector<rhi::TimelinePoint> ExternalClient::WaitPointsLocked(SlotState& slot, const std::vector<compiler::ExecutionTimelinePoint>& waits) {
	std::vector<rhi::TimelinePoint> waitPoints;
	// A point on another device's timeline (a graph's queue on a peer device) is relayed: the queue's device waits only
	// on its own timelines.
	const void* device = slot.timeline->impl;
	std::vector<std::pair<const void*, std::vector<rhi::TimelinePoint>>> relayed;
	for (const auto wait : waits) {
		if (wait.timeline == slot.identity) continue;  // same queue: earlier submissions already run first
		const auto handle = m_desc.runtime->TimelineHandleOf(wait.timeline);
		if (!handle.valid()) throw std::runtime_error("ExternalClient waits on an unknown timeline");
		const auto* owner = m_desc.runtime->TimelineDeviceOf(wait.timeline);
		if (!owner || owner == device) {
			waitPoints.push_back({handle, wait.value});
			continue;
		}
		auto group = std::ranges::find_if(relayed, [&](const auto& entry) { return entry.first == owner; });
		if (group == relayed.end()) group = relayed.insert(relayed.end(), {owner, {}});
		group->second.push_back({handle, wait.value});
	}
	for (const auto& [owner, points] : relayed) {
		const auto relay = m_desc.runtime->RelayWaits(owner, device, points);
		waitPoints.push_back(relay.point);
		basic_telemetry::AddCounter("ORG.ExternalClient.CrossDeviceRelays");
	}
	return waitPoints;
}

// What Take read of the resources.
struct ExternalClient::Exclusive {
	struct Entry {
		rhi::ResourceHandle handle;
		CompileResourceShape shape;
		std::shared_ptr<const std::vector<PreparedStateRegion>> seed;  // textures
		CompileResourceState state;
		bool buffer = false;
		bool leftOut = false;
		std::shared_ptr<const BackingVersion> version;
		std::shared_ptr<const void> resource;
		std::string name;  // for the exclusive-access check, while it is on
	};
	std::vector<Entry> entries;
	bool checked = false;
};

std::shared_ptr<ExternalClient::Exclusive> ExternalClient::Take(std::span<const Access> accesses) {
	auto taken = std::make_shared<Exclusive>();
	taken->entries.reserve(accesses.size());
	taken->checked = g_exclusiveCheck.load(std::memory_order_acquire);
	for (const auto& access : accesses) {
		if (!access.resource) throw std::invalid_argument("ExternalClient access has no resource");
		auto& resource = *access.resource;
		const bool immutable = resource.GetGraphOwnership() == Resource::GraphOwnership::ExternalImmutableShaderResource;
		if (immutable || resource.AcquireAPIRepresentationSet() || UnwrapDynamic(&resource) != &resource)
			throw std::invalid_argument("ExternalClient cannot take '" + resource.GetName() + "' exclusively");
		auto& entry = taken->entries.emplace_back();
		if (auto* owner = dynamic_cast<BackingVersionOwner*>(&resource)) {
			// The handle and the lease that keeps it alive come from one backing.
			entry.version = owner->CaptureBackingVersion();
			if (!entry.version) throw std::runtime_error("ExternalClient resource has no backing: " + resource.GetName());
			if (entry.version->allocation.aliasSize) throw std::invalid_argument("ExternalClient cannot take aliased '" + resource.GetName() + "' exclusively");
			entry.handle = entry.version->allocation.resource.GetHandle();
		} else {
			entry.handle = resource.GetAPIResource().GetHandle();
		}
		if (!entry.handle.valid()) throw std::runtime_error("ExternalClient resource has no backing: " + resource.GetName());
		entry.resource = resource.weak_from_this().lock();
		entry.shape = ShapeOf(resource);
		entry.buffer = !resource.HasLayout();
		if (!entry.buffer) entry.seed = CaptureRegions(resource, entry.shape);
		entry.state = LowerState(access.state);
		if (taken->checked) entry.name = resource.GetName();
	}
	return taken;
}

const std::shared_ptr<const BackingVersion>& ExternalClient::TakenVersion(const Exclusive& taken, size_t index) { return taken.entries.at(index).version; }

void ExternalClient::LeaveOut(Exclusive& taken, size_t index) noexcept {
	if (index < taken.entries.size()) taken.entries[index].leftOut = true;
}

ExternalClient::Signal ExternalClient::SubmitExclusive(uint32_t slotIndex, std::span<const Access> accesses,
	const std::function<void(rhi::CommandList&)>& record, std::shared_ptr<const void> keepAlive, std::span<const rhi::TimelinePoint> extraWaits) {
	const auto taken = Take(accesses);
	return SubmitExclusive(slotIndex, *taken, record, std::make_shared<std::pair<std::shared_ptr<const void>, std::shared_ptr<const void>>>(taken, std::move(keepAlive)),
		extraWaits);
}

ExternalClient::Signal ExternalClient::SubmitExclusive(uint32_t slotIndex, const Exclusive& taken,
	const std::function<void(rhi::CommandList&)>& record, std::shared_ptr<const void> keepAlive, std::span<const rhi::TimelinePoint> extraWaits) {
	BT_ZONE_SCOPE("ORG.ExternalClient.SubmitExclusive");
	if (!RenderGraph::FlushRecordingSubmitCarry()) throw std::runtime_error("ExternalClient: a held queue submission was refused");
	std::lock_guard lock(m_mutex);
	auto& slot = Slot(slotIndex);
	RetireLocked();
	while (m_inFlight.size() >= m_desc.capacity) {
		BT_ZONE_SCOPE("ORG.ExternalClient.WaitForCapacity");
		const auto oldest = m_inFlight.front();
		runtime::NoteLateWait("the GPU (an external client's oldest submission)");
		m_slots[oldest.slot]->timeline->HostWait(oldest.value);
		RetireLocked(true);
	}
	basic_telemetry::AddCounter("ORG.ExternalClient.Accesses", static_cast<int64_t>(taken.entries.size()));
	bool buffers = false;

	// Recorded outside the sequencer's lock, as Record does.
	CommandListPair body = slot.pool->Request();
	CommandListPair entry;
	try {
		auto bodyList = body.list.Get();
#if ORG_ENABLE_MEMCHECK
		// An exclusive access may write all of each resource taken.
		if (rhi::memcheck::Active()) {
			std::vector<rhi::memcheck::DeclaredUse> declared;
			declared.reserve(taken.entries.size());
			for (const auto& resource : taken.entries) {
				if (resource.leftOut) continue;
				rhi::memcheck::DeclaredUse use;
				use.resource = resource.handle;
				use.write = true;
				declared.push_back(use);
			}
			memcheck::Annotate(bodyList, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::ExternalClient, "ExternalClient " + m_desc.name, std::move(declared)));
		}
#endif
		{ BT_ZONE_SCOPE("ORG.ExternalClient.Record"); if (record) record(bodyList); }
		if (bodyList.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient command list close failed");
		body.EndRecording();

		auto hold = m_admission->HoldSequencer();
		auto& sequencer = *m_admission->Sequencer();
		compiler::WholeHandoff handoff;
		std::vector<compiler::ExecutionTimelinePoint> waits;
		{
			BT_ZONE_SCOPE("ORG.ExternalClient.ReadLedgers");
			handoff.textures.reserve(taken.entries.size());
			for (const auto& resource : taken.entries) {
				if (resource.leftOut) continue;
				// A buffer has no layout, and one full barrier does for all of them, whatever the last uses were.
				if (resource.buffer) buffers = true;
				else sequencer.states.AppendWholeHandoff(resource.handle, resource.shape, *resource.seed, resource.state, slotIndex,
					static_cast<uint32_t>(m_slots.size()), handoff);
				sequencer.accesses.CollectAccesses(resource.handle, waits);
			}
			// Points already reached (a retired timeline's among them) need no wait.
			std::erase_if(waits, [&](compiler::ExecutionTimelinePoint point) { return point.timeline == slot.identity || sequencer.Reached(point); });
		}
		if (taken.checked) {
			std::vector<std::pair<rhi::ResourceHandle, std::string>> checked;
			for (const auto& resource : taken.entries)
				if (!resource.leftOut) checked.emplace_back(resource.handle, resource.name);
			CheckExclusiveLocked(slotIndex, checked, waits);
		}
		for (const auto& release : handoff.releases) SubmitReleaseLocked(release.queue, release.textures, waits);

		entry = slot.pool->Request();
		auto entryList = entry.list.Get();
#if ORG_ENABLE_MEMCHECK
		memcheck::Annotate(entryList, memcheck::AnnotateAccesses(rhi::memcheck::ListKind::EntryBarriers, "ExternalClient exclusive entry", {}));
#endif
		// Another API's earlier work on a shared queue comes first: the transitions below are ordered after it.
		if (m_desc.entryFullBarrier || buffers) {
			const auto full = rhi::FullMemoryBarrier();
			rhi::BarrierBatch barriers{};
			barriers.globals = {&full, 1u};
			entryList.Barriers(barriers);
		}
		if (!handoff.acquires.empty()) {
			rhi::BarrierBatch barriers{};
			barriers.textures = {handoff.acquires.data(), static_cast<uint32_t>(handoff.acquires.size())};
			entryList.Barriers(barriers);
		}
		if (!handoff.textures.empty()) {
			rhi::BarrierBatch barriers{};
			barriers.textures = {handoff.textures.data(), static_cast<uint32_t>(handoff.textures.size())};
			entryList.Barriers(barriers);
		}
		if (entryList.EndChecked() != rhi::Result::Ok) throw std::runtime_error("ExternalClient entry list close failed");
		entry.EndRecording();

		auto waitPoints = WaitPointsLocked(slot, waits);
		waitPoints.insert(waitPoints.end(), extraWaits.begin(), extraWaits.end());
		const std::array<rhi::CommandList, 2> lists{entryList, bodyList};
		Submission submission(*this, slotIndex, slot);
		const auto value = submission.value;
		const auto signal = submission.Point();
		submission.Keep(std::move(entry));
		submission.Keep(std::move(body));
		submission.Hold(std::move(keepAlive));
		submission.NoteInFlight();
		rhi::SubmitDesc submit{};
		submit.waits = {waitPoints.data(), static_cast<uint32_t>(waitPoints.size())};
		submit.signals = {&signal, 1u};
		{ BT_ZONE_SCOPE("ORG.ExternalClient.QueueSubmit"); submission.Submit(lists, submit); }
		// As in SubmitRecorded: the work runs from here on.
		try {
			BT_ZONE_SCOPE("ORG.ExternalClient.Commit");
			const auto common = LowerState({rhi::ResourceAccessType::Common, rhi::ResourceLayout::Common, rhi::ResourceSyncState::All});
			m_admission->ExtendSubmitted({slot.identity, value});
			for (const auto& resource : taken.entries) {
				if (resource.leftOut) continue;
				sequencer.states.CommitWhole(resource.handle, resource.shape, common, slotIndex);
				sequencer.accesses.CommitWholeWrite(resource.handle, resource.shape, {slot.identity, value});
			}
			sequencer.RetireGone();
		} catch (const std::exception& error) {
			FinishUnnotedLocked(slot, value, error.what());
		} catch (...) {
			FinishUnnotedLocked(slot, value, "unknown error");
		}
		basic_telemetry::AddCounter("ORG.ExternalClient.Submissions");
		return {slot.timeline.Get(), value};
	} catch (...) {
		if (entry.list) slot.pool->Recycle(std::move(entry), 0);
		if (body.list) slot.pool->Recycle(std::move(body), 0);
		throw;
	}
}

} // namespace org
