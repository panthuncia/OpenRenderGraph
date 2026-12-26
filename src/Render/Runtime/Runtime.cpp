#include "OpenRenderGraph/Runtime.h"
#include "OpenRenderGraph/DriverWorkarounds.h"

#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <string_view>

#include "Render/FrameArena.h"
#include "Render/QueueRegistry.h"
#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/Runtime/Deleter.h"
#include "Render/Runtime/IDescriptorService.h"
#include "Render/Runtime/IRenderGraphSettingsService.h"
#include "Render/Runtime/IStatisticsService.h"
#include "Render/Runtime/IUploadService.h"
#include "Render/Runtime/OpenRenderGraphSettings.h"
#include "Render/Runtime/RuntimeDevice.h"
#include "Render/Runtime/TaskServiceAccess.h"

#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Managers/Singletons/StatisticsManager.h"
#include "Managers/Singletons/UploadManager.h"
#include "Render/Capture/Journal.h"

namespace org {

struct Runtime::DeviceRelay {
	const void* owner = nullptr;
	const void* consumer = nullptr;
	rhi::Device ownerDevice{};
	rhi::TimelinePtr ownerSide, consumerSide;
	uint64_t identity = 0;
	std::mutex mutex;   // A value is taken and signalled together: a fence's signals must not go backwards.
	uint64_t next = 1;
};

namespace {
// A free slower than this is logged: it waited for something, the GPU or the kernel's paging.
constexpr double kSlowFreeMs = 100.0;

std::string_view FileName(const char* path) noexcept {
	if (!path) return "?";
	std::string_view view(path);
	const auto slash = view.find_last_of("/\\");
	return slash == std::string_view::npos ? view : view.substr(slash + 1);
}

std::string DescribePoint(const runtime::SubmittedPoint& point) {
	return std::string(point.source ? point.source : "timeline") + "#" + std::to_string(point.sourceIndex);
}

// Logs one slow free of a retired object: what it was, where it was marked, sealed and retired, the frontier it waited
// for and each of its timelines' completed values now, and every timeline's last value now. A sealed point whose timeline
// has not completed it is the frontier gap: the object was retired before that work ran.
void ReportSlowFree(const DeletionManager::Retired& retired, const DeletionManager::Retired::SlowFree& slow) {
	static std::atomic<uint64_t> reported{0};
	const auto count = reported.fetch_add(1, std::memory_order_relaxed) + 1;
	// The first 100, then one in 100: a burst of them must not flood the log.
	if (count > 100 && count % 100 != 0) return;
	auto* runtime = Runtime::Current();
	std::string sealed, now;
	bool gap = false;
	if (slow.batch) {
		for (const auto& point : slow.batch->frontier) {
			auto timeline = point.timeline;
			// A destroyed timeline's points count as reached, and its handle is not read.
			const bool counted = runtime && runtime->TimelineDestroyed(timeline);
			const uint64_t completed = !counted && timeline.IsValid() ? timeline.GetCompletedValue() : UINT64_MAX;
			const bool reached = completed != UINT64_MAX && completed >= point.value;
			gap = gap || (!reached && !counted);
			sealed += (sealed.empty() ? "" : "; ") + DescribePoint(point) + " sealed " + std::to_string(point.value) + " completed " +
				(completed == UINT64_MAX ? std::string("lost") : std::to_string(completed)) +
				(reached ? "" : counted ? " (counted reached: its timeline is gone)" : " (NOT REACHED)");
		}
	}
	if (runtime)
		for (auto point : runtime->Frontier()) {
			const uint64_t completed = point.timeline.GetCompletedValue();
			now += (now.empty() ? "" : "; ") + DescribePoint(point) + " last " + std::to_string(point.value) + " completed " +
				(completed == UINT64_MAX ? std::string("lost") : std::to_string(completed));
		}
	const auto* label = slow.label;
	const double sealedAgoMs = slow.batch && slow.batch->sealedAt != std::chrono::steady_clock::time_point{}
		? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - slow.batch->sealedAt).count() - slow.ms : -1.0;
	spdlog::warn("ORG runtime: freeing {} '{}' ({} bytes) took {:.0f} ms on the {} thread{}. Marked at {}:{}; sealed at {}:{} {:.0f} ms "
		"before the free, frontier [{}]; retired at {}:{}. Timelines now: [{}]{}",
		slow.kind, label && !label->name.empty() ? label->name : std::string("unnamed"), label ? label->bytes : 0, slow.ms,
		runtime::Deleter::OnThread() ? "deleter" : "calling", count > 100 ? " (" + std::to_string(count) + " slow frees so far)" : std::string(),
		FileName(label ? label->marked.file : nullptr), label ? label->marked.line : 0,
		FileName(slow.batch ? slow.batch->sealedBy.file : nullptr), slow.batch ? slow.batch->sealedBy.line : 0, sealedAgoMs, sealed,
		FileName(retired.retiredBy.file), retired.retiredBy.line, now,
		gap ? ". A sealed point is not reached: the object was retired while GPU work still used it"
		    : ". Every sealed point was reached: the free waited for something else (other queued GPU work, or the kernel's paging)");
}

// A retired batch that destroys itself entry by entry, timing each free (ReportSlowFree), wherever it is dropped.
struct TimedRetired {
	DeletionManager::Retired retired;
	explicit TimedRetired(DeletionManager::Retired a_retired) : retired(std::move(a_retired)) {}
	TimedRetired(const TimedRetired&) = delete;
	TimedRetired& operator=(const TimedRetired&) = delete;
	~TimedRetired() {
		BT_ZONE_SCOPE("ORG.Runtime.DestroyRetired");
		retired.DestroyTimed(kSlowFreeMs, [this](const DeletionManager::Retired::SlowFree& slow) { ReportSlowFree(retired, slow); });
	}
};
} // namespace

namespace {
std::atomic<Runtime*> g_current{nullptr};

bool SameQueue(const rhi::Queue& a, const rhi::Queue& b) noexcept {
	const auto ha = a.GetQueueHandle(), hb = b.GetQueueHandle();
	return a.impl == b.impl && ha.index == hb.index && ha.generation == hb.generation;
}
} // namespace

std::shared_ptr<Runtime> Runtime::Create(Desc desc) {
	if (!desc.device) throw std::invalid_argument("Runtime requires a device");
	if (desc.backend == rhi::Backend::Null) throw std::invalid_argument("Runtime requires a device backend");
	if (desc.slots == 0 || desc.slots > kMaxSlots)
		throw std::invalid_argument("Runtime slots must be 1-" + std::to_string(kMaxSlots) + ", not " + std::to_string(desc.slots));
	// ORG has no thread pool of its own. The host brings its job system.
	if (!desc.tasks) throw std::invalid_argument("org::Runtime needs a task service (Desc::tasks)");
	Runtime* expected = nullptr;
	std::shared_ptr<Runtime> runtime(new Runtime(std::move(desc)));
	if (!g_current.compare_exchange_strong(expected, runtime.get()))
		throw std::logic_error("Runtime: one runtime per process (its services are still process-wide)");
	// If it throws, ~Runtime takes down what it had set up, as the runtime is current already.
	runtime->Initialize();
	return runtime;
}

Runtime* Runtime::Current() noexcept {
	return g_current.load(std::memory_order_acquire);
}

void Runtime::ReportError(std::string_view error) {
	const auto* runtime = Current();
	if (runtime && runtime->m_desc.onError) {
		runtime->m_desc.onError(error);
		return;
	}
	spdlog::critical("[ORG] {}", error);
}

Runtime::Runtime(Desc desc)
	: m_desc(std::move(desc)), m_sequencer(std::make_shared<persistent::ResourceSequencer>()),
	  m_schedules(std::make_shared<compiler::ScheduleCache>()) {}

void Runtime::Initialize() {
	// Slot-indexed services size themselves from the settings: the runtime's slots, set once here.
	auto settings = runtime::GetOpenRenderGraphSettings();
	settings.numFramesInFlight = m_desc.slots;
	runtime::SetOpenRenderGraphSettings(settings);

	runtime::InitializeRuntimeDevice(m_desc.device);
	m_keepsSlots = runtime::KeepsSlotsAcrossSizeChange(m_desc.device, m_desc.backend);
	GoneBackings::Process().Listen(m_desc.device.impl);
	m_sequencer->gone = &GoneBackings::Process();
	runtime::SetDefaultTaskService(m_desc.tasks);
	{
		std::scoped_lock lock(m_relaysMutex);
		m_devices.emplace_back(m_desc.device, m_desc.backend);
	}

	for (auto kind : { rhi::QueueKind::Graphics, rhi::QueueKind::Compute, rhi::QueueKind::Copy })
		RegisterQueue(m_desc.device.GetQueue(kind));
	// The render thread and a graph host's thread hand their frees to the process's deleter thread (runtime::Deleter).
	m_deleter = runtime::Deleter::Shared();
	DeletionManager::GetInstance().Initialize();
	DeletionManager::GetInstance().SetFrontier([this] { return Frontier(); }, [this](const runtime::SubmittedPoint& point) { return Reached(point); }, Gate());
	// Descriptor releases and freed pinned regions wait for the scopes open at them too: a submission still queued on a
	// host's submission thread holds an AssignmentScope until its values are published (GraphHost::TicketCommit).
	DescriptorHeapManager::GetInstance().SetFrontier([this] { return Frontier(); }, [this](const runtime::SubmittedPoint& point) { return Reached(point); }, Gate());

	// Freed pinned regions wait for the GPU like deferred deletions do.
	m_arena = std::make_shared<FrameArena>();
	m_arena->SetFrontier([this] { return Frontier(); }, [this](const runtime::SubmittedPoint& point) { return Reached(point); }, Gate());

	m_descriptors = runtime::CreateDefaultDescriptorService();
	m_settings = runtime::CreateDefaultRenderGraphSettingsService();
	m_uploads = runtime::CreateDefaultUploadService();
	m_uploads->Initialize();
	if (auto queue = UploadManager::GetInstance().GetDedicatedUploadQueue()) RegisterQueue(queue);

	m_statistics = runtime::CreateDefaultStatisticsService();
	m_statistics->Initialize();
	m_statistics->RegisterQueue(rhi::QueueKind::Graphics);
	m_statistics->RegisterQueue(rhi::QueueKind::Compute);
	m_statistics->SetupQueryHeap();
}

Runtime::~Runtime() {
	if (g_current.load() != this) return;  // Create failed before publishing it
	// Initialize may have thrown anywhere, so any member below may be unset.
	// Drops what the deleter still holds while the device and the services are alive.
	if (m_deleter) m_deleter->Drain();
	{
		std::scoped_lock lock(m_relaysMutex);
		m_relays.clear(); // Their last signals were waited for with the queues that consumed them.
	}
	DeletionManager::GetInstance().SetFrontier({}, {});
	DescriptorHeapManager::GetInstance().SetFrontier({}, {});
	// Blocks still alive keep the arena. Its frontier is this runtime's, which is going.
	if (m_arena) m_arena->SetFrontier({}, {});
	m_arena.reset();
	StatisticsManager::GetInstance().ClearAll();
	m_uploads.reset();
	m_statistics.reset();
	m_descriptors.reset();
	m_settings.reset();
	runtime::ShutdownRuntimeDevice();  // drains the deleter again, with what the services dropped
	m_deleter.reset();
	GoneBackings::Process().Listen(nullptr);
	{
		std::scoped_lock lock(m_queuesMutex);
		m_queues.clear();
		m_assignedTimelines.clear();
		m_externalPoints.clear();
	}
	if (runtime::GetDefaultTaskService() == m_desc.tasks) runtime::SetDefaultTaskService({});
	g_current.store(nullptr, std::memory_order_release);
}

void Runtime::RegisterQueue(rhi::Queue queue) {
	if (!queue) return;
	std::scoped_lock lock(m_queuesMutex);
	if (std::none_of(m_queues.begin(), m_queues.end(), [&](const rhi::Queue& known) { return SameQueue(known, queue); }))
		m_queues.push_back(queue);
}

void Runtime::UnregisterQueue(rhi::Queue queue) {
	if (!queue) return;
	// Its progress timeline goes with it, and a destroyed timeline reads as never reached: wait for what was submitted, then
	// answer its points as reached from now on.
	auto progress = queue.Progress();
	if (progress.timeline && progress.submitted) (void)progress.timeline.HostWait(progress.submitted);
	std::scoped_lock lock(m_queuesMutex);
	const auto before = m_queues.size();
	std::erase_if(m_queues, [&](const rhi::Queue& known) { return SameQueue(known, queue); });
	if (m_queues.size() != before && progress.timeline) m_retiredTimelines.emplace_back(progress.timeline.impl, progress.timeline.GetHandle());
}

void Runtime::RegisterAssignedTimeline(std::shared_ptr<rhi::TimelinePtr> fence, std::shared_ptr<const std::atomic<uint64_t>> nextValue) {
	if (!fence || !*fence || !nextValue) return;
	std::scoped_lock lock(m_queuesMutex);
	if (std::ranges::any_of(m_assignedTimelines, [&](const auto& known) { return known.first == fence; })) return;
	m_assignedTimelines.emplace_back(std::move(fence), std::move(nextValue));
}

void Runtime::UnregisterAssignedTimeline(const std::shared_ptr<rhi::TimelinePtr>& fence) {
	std::scoped_lock lock(m_queuesMutex);
	std::erase_if(m_assignedTimelines, [&](const auto& known) { return known.first == fence; });
}

void Runtime::NoteExternalPoint(const rhi::Timeline& timeline, uint64_t value) {
	if (!timeline.IsValid() || !value || value == UINT64_MAX) return;
	const auto handle = timeline.GetHandle();
	std::scoped_lock lock(m_queuesMutex);
	for (auto& point : m_externalPoints) {
		const auto known = point.timeline.GetHandle();
		if (point.timeline.impl != timeline.impl || known.index != handle.index || known.generation != handle.generation) continue;
		point.value = (std::max)(point.value, value);
		return;
	}
	m_externalPoints.push_back({timeline, value});
}

void Runtime::NoteTimelineDestroyed(const rhi::Timeline& timeline) {
	if (!timeline.IsValid()) return;
	std::scoped_lock lock(m_queuesMutex);
	m_retiredTimelines.emplace_back(timeline.impl, timeline.GetHandle());
	// Its external points go too: a destroyed timeline would read as never reached.
	const auto handle = timeline.GetHandle();
	std::erase_if(m_externalPoints, [&](const runtime::SubmittedPoint& point) {
		const auto known = point.timeline.GetHandle();
		return point.timeline.impl == timeline.impl && known.index == handle.index && known.generation == handle.generation;
	});
}

uint64_t Runtime::TimelineIdentity(const rhi::Timeline& timeline) {
	const auto handle = timeline.GetHandle();
	std::lock_guard lock(m_identitiesMutex);
	auto [found, inserted] = m_identities.try_emplace({timeline.impl, handle.index, handle.generation}, m_nextIdentity);
	if (inserted) {
		m_owners.emplace(m_nextIdentity, timeline.impl);
		m_handles.emplace(m_nextIdentity++, handle);
	}
	return found->second;
}

const void* Runtime::TimelineDeviceOf(uint64_t identity) const {
	std::lock_guard lock(m_identitiesMutex);
	const auto found = m_owners.find(identity);
	return found == m_owners.end() ? nullptr : found->second;
}

rhi::TimelineHandle Runtime::TimelineHandleOf(uint64_t identity) const {
	std::lock_guard lock(m_identitiesMutex);
	const auto found = m_handles.find(identity);
	return found == m_handles.end() ? rhi::TimelineHandle{} : found->second;
}

bool Runtime::TimelineDestroyed(const rhi::Timeline& timeline) const {
	const auto handle = timeline.GetHandle();
	std::scoped_lock lock(m_queuesMutex);
	return std::ranges::any_of(m_retiredTimelines, [&](const auto& entry) {
		const auto& [impl, retired] = entry;
		return impl == timeline.impl && retired.index == handle.index && retired.generation == handle.generation;
	});
}

bool Runtime::Reached(const runtime::SubmittedPoint& point) const {
	if (!point.timeline.IsValid() || TimelineDestroyed(point.timeline)) return true;
	return runtime::TimelineReached(point);
}

Runtime::RelayedPoint Runtime::RelayWaits(const void* owner, const void* consumer, std::span<const rhi::TimelinePoint> points) {
	if (!owner || !consumer || owner == consumer) throw std::invalid_argument("RelayWaits needs two different devices");
	DeviceRelay* relay = nullptr;
	{
		std::scoped_lock lock(m_relaysMutex);
		for (const auto& existing : m_relays)
			if (existing->owner == owner && existing->consumer == consumer) relay = existing.get();
		if (!relay) {
			const std::pair<rhi::Device, rhi::Backend>* ownerEntry = nullptr;
			const std::pair<rhi::Device, rhi::Backend>* consumerEntry = nullptr;
			for (const auto& entry : m_devices) {
				if (entry.first.impl == owner) ownerEntry = &entry;
				if (entry.first.impl == consumer) consumerEntry = &entry;
			}
			if (!ownerEntry || !consumerEntry || ownerEntry->second == rhi::Backend::Null || consumerEntry->second == rhi::Backend::Null)
				throw std::logic_error("RelayWaits: a device is not registered with its API");
			auto created = std::make_unique<DeviceRelay>();
			created->owner = owner;
			created->consumer = consumer;
			created->ownerDevice = ownerEntry->first;
			if (rhi::Failed(CreateBridgeTimelinePair(ownerEntry->first, ownerEntry->second, consumerEntry->first, consumerEntry->second,
					"ORG cross-device relay", created->ownerSide, created->consumerSide)))
				throw std::runtime_error("RelayWaits: failed to create a fence shared by the two devices");
			created->identity = TimelineIdentity(created->consumerSide.Get());
			relay = created.get();
			m_relays.push_back(std::move(created));
		}
	}
	std::scoped_lock lock(relay->mutex);
	const uint64_t value = relay->next++;
	const rhi::TimelinePoint signal{relay->ownerSide->GetHandle(), value};
	rhi::SubmitDesc submit{};
	submit.waits = {points.data(), static_cast<uint32_t>(points.size())};
	submit.signals = {&signal, 1u};
	const capture::Naming naming("device relay");
	if (const auto result = relay->ownerDevice.GetQueue(rhi::QueueKind::Graphics).Submit({}, submit); result != rhi::Result::Ok) {
		--relay->next;
		throw std::runtime_error(std::string("RelayWaits: the relay submission failed: ") + rhi::ResultName(result));
	}
	return {relay->identity, {relay->consumerSide->GetHandle(), value}};
}

void Runtime::RegisterDevice(rhi::Device device, rhi::Backend backend) {
	if (!device) return;
	{
		std::scoped_lock lock(m_relaysMutex);
		auto found = std::ranges::find_if(m_devices, [&](const auto& entry) { return entry.first.impl == device.impl; });
		if (found == m_devices.end()) m_devices.emplace_back(device, backend);
		else if (found->second == rhi::Backend::Null) found->second = backend;
	}
	for (auto kind : { rhi::QueueKind::Graphics, rhi::QueueKind::Compute, rhi::QueueKind::Copy })
		RegisterQueue(device.GetQueue(kind));
}

uint64_t Runtime::OpenAssignment() {
	std::scoped_lock lock(m_assignmentMutex);
	const uint64_t id = m_nextAssignment++;
	m_openAssignments.insert(id);
	return id;
}

void Runtime::CloseAssignment(uint64_t a_id) {
	std::scoped_lock lock(m_assignmentMutex);
	m_openAssignments.erase(a_id);
}

runtime::AssignmentGate Runtime::Gate() {
	return {
		.mark = [this] {
			std::scoped_lock lock(m_assignmentMutex);
			return m_nextAssignment;
		},
		.closedBefore = [this](uint64_t a_mark) {
			std::scoped_lock lock(m_assignmentMutex);
			return m_openAssignments.empty() || *m_openAssignments.begin() >= a_mark;
		},
	};
}

void Runtime::WaitForShaderQueues() const {
	std::vector<rhi::QueueProgress> points;
	{
		std::scoped_lock lock(m_queuesMutex);
		for (const auto& queue : m_queues) {
			if (queue.GetKind() == rhi::QueueKind::Copy) continue;
			if (const auto progress = queue.Progress(); progress.timeline && progress.submitted) points.push_back(progress);
		}
	}
	// The wait is for the GPU alone. A long one is logged, so that a stopped GPU is not taken for a stopped host.
	for (auto& point : points)
		while (true) {
			const auto result = point.timeline.HostWait(point.submitted, 2000);
			if (result == rhi::Result::Ok) break;
			if (result != rhi::Result::WaitTimeout) {
				spdlog::error("[ORG] the wait for the shader queues ended early: {}", rhi::ResultName(result));
				return;
			}
			spdlog::error("[ORG] still waiting for the GPU to finish what was submitted (value {}, completed {})", point.submitted, point.timeline.GetCompletedValue());
		}
}

runtime::SubmissionFrontier Runtime::Frontier() const {
	runtime::SubmissionFrontier frontier;
	std::scoped_lock lock(m_queuesMutex);
	frontier.reserve(m_queues.size());
	for (uint32_t index = 0; index < m_queues.size(); ++index) {
		auto progress = m_queues[index].Progress();
		if (progress.timeline && progress.submitted) frontier.push_back({ progress.timeline, progress.submitted, "queue", index });
	}
	// Values given out on a host's timelines: work in a host's own stream (in-stream epochs) that no queue above was given.
	for (uint32_t index = 0; index < m_assignedTimelines.size(); ++index) {
		const auto& [fence, nextValue] = m_assignedTimelines[index];
		const auto next = nextValue->load(std::memory_order_acquire);
		if (next > 1 && *fence) frontier.push_back({ fence->Get(), next - 1, "host timeline", index });
	}
	// Values external streams signal after their own uses of ORG objects (NoteExternalPoint).
	for (uint32_t index = 0; index < m_externalPoints.size(); ++index) {
		auto point = m_externalPoints[index];
		point.source = "external";
		point.sourceIndex = index;
		frontier.push_back(point);
	}
	return frontier;
}

Runtime::PendingRetirement Runtime::Pending() const {
	const auto deletions = DeletionManager::GetInstance().GetStats();
	PendingRetirement pending;
	pending.objects = deletions.objectCount;
	pending.allocations = deletions.allocationCount + deletions.trackedAllocationCount;
	pending.allocationBytes = deletions.allocationBytes;
	pending.owners = deletions.ownerCount;
	pending.oldestDeletion = deletions.oldestBatch;
	const auto descriptors = DescriptorHeapManager::GetInstance().GetDeferredReleaseStats();
	pending.descriptorReleases = descriptors.releaseCount;
	pending.oldestDescriptorRelease = descriptors.oldestSerial;
	return pending;
}

void Runtime::Retire(const std::source_location& where) {
	DescriptorHeapManager::GetInstance().ProcessDeferredReleases(0);
	TimedRetired retired(DeletionManager::GetInstance().Retire(where));
}

std::shared_ptr<void> Runtime::RetireElsewhere(const std::source_location& where) {
	// The host calls this for every ticket. With nothing marked there is nothing to seal or retire, and no lock to take.
	auto& deletions = DeletionManager::GetInstance();
	if (deletions.Empty()) return {};
	auto retired = deletions.Retire(where);
	if (retired.Empty()) return {};
	return std::make_shared<TimedRetired>(std::move(retired));
}

void Runtime::RetireDetached(const std::source_location& where) {
	DestroyDetached(DescriptorHeapManager::GetInstance().ProcessDeferredReleasesElsewhere(), "descriptor releases");
	DestroyDetached(RetireElsewhere(where), "deferred deletions");
}

void Runtime::WakeDeleter() noexcept {
	if (m_deleter) m_deleter->Wake();
}

void Runtime::DestroyDetached(std::shared_ptr<void> objects, const char* what) {
	if (!objects) return;
	// No deleter (the runtime is being torn down): dropped here.
	if (!m_deleter) return;
	m_deleter->Post(std::move(objects), what ? what : "objects");
}

} // namespace org
