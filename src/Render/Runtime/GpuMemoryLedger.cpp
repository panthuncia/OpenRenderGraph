#include "OpenRenderGraph/GpuMemoryLedger.h"

#if ORG_ENABLE_GPU_LEDGER

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <utility>

#include <spdlog/spdlog.h>

#include "OpenRenderGraph/Switches.h"

namespace org {

namespace {

// Freed occupants are kept this long (in frees) for the checks and the report, then forgotten.
constexpr size_t kFreedKept = 8192;
// Placements and frees kept for the report.
constexpr size_t kEventsKept = 16384;
// Findings logged per check; later ones are only counted.
constexpr uint64_t kLoggedPerCheck = 200;
// Findings kept for the report.
constexpr size_t kFindingsKept = 256;
// Ranges a report reads back.
constexpr size_t kReadbacks = 256;
// Reports written per process.
constexpr uint64_t kReportsMax = 8;
// D3D12_BARRIER_SYNC_NONE, without the D3D12 headers.
constexpr uint32_t kD3D12SyncNone = 0;

std::mutex g_installMutex;
std::unique_ptr<GpuMemoryLedger> g_ledger;
std::atomic<GpuMemoryLedger*> g_current{ nullptr };
std::mutex g_directoryMutex;
std::filesystem::path g_directory;

uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

size_t QueueIndex(rhi::QueueKind queue) noexcept {
	return (std::min)(static_cast<size_t>(queue), size_t{ 2 });
}

bool Overlaps(uint64_t aOffset, uint64_t aSize, uint64_t bOffset, uint64_t bSize) noexcept {
	return aOffset < bOffset + bSize && bOffset < aOffset + aSize;
}

std::string Hex(uint64_t value) {
	return std::format("{:#x}", value);
}

// A JSON string literal.
std::string Quote(std::string_view text) {
	std::string out;
	out.reserve(text.size() + 2);
	out.push_back('"');
	for (const char c : text) {
		switch (c) {
		case '"': out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default:
			if (static_cast<unsigned char>(c) < 0x20) out += std::format("\\u{:04x}", static_cast<unsigned>(c));
			else out.push_back(c);
		}
	}
	out.push_back('"');
	return out;
}

template<size_t N>
std::string Array(const std::array<uint64_t, N>& values) {
	std::string out = "[";
	for (size_t i = 0; i < N; ++i) out += std::format("{}{}", i ? "," : "", values[i]);
	return out + "]";
}

const char* KindName(rhi::MemoryUseKind kind) noexcept {
	switch (kind) {
	case rhi::MemoryUseKind::Barrier: return "barrier";
	case rhi::MemoryUseKind::RenderTarget: return "render target";
	case rhi::MemoryUseKind::DepthTarget: return "depth target";
	case rhi::MemoryUseKind::IndirectArguments: return "indirect arguments";
	case rhi::MemoryUseKind::IndirectCount: return "indirect count";
	case rhi::MemoryUseKind::ConstantBuffer: return "constant buffer";
	case rhi::MemoryUseKind::Descriptor: return "descriptor";
	}
	return "?";
}

constexpr size_t kHandlesKept = 8;   // different descriptors remembered per pass and binding
constexpr size_t kPushesShown = 64;  // of one pass, in a report

template<class Occupant>
bool InFlight(const Occupant& occupant, const std::array<uint64_t, 3>& completed) noexcept {
	for (size_t q = 0; q < completed.size(); ++q)
		if (occupant.lastUse[q] > completed[q]) return true;
	return false;
}

}  // namespace

struct GpuMemoryLedger::Event {
	enum class Kind : uint8_t { SpaceCreated, SpaceFreed, RangeAllocated, RangeFreed, Owner, Placed, Freed, Renamed, Submitted };
	Event* next = nullptr;
	Kind kind = Kind::Placed;
	rhi::MemoryObjectKind objectKind = rhi::MemoryObjectKind::Buffer;
	rhi::ContentLifetime content = rhi::ContentLifetime::Unspecified;
	uint8_t queue = 0;
	uint8_t spaceKinds = 0;
	bool d3d12 = false;
	uint32_t heapTier = 0;
	uint64_t object = 0, space = 0, offset = 0, size = 0;
	uint64_t seq = 0, point = 0;
	Points progress{};
	std::string text;  // the resource's or owner's name, or the space's backend
	std::vector<rhi::MemoryRecordingRef> lists;
	std::vector<rhi::MemorySlotChange> slotChanges;
};

const char* GpuMemoryLedger::CheckName(Check check) noexcept {
	switch (check) {
	case Check::CreatedInFlight: return "created over in-flight bytes";
	case Check::SameCall: return "two occupants of the same bytes in one barrier call";
	case Check::FirstUseUninitialized: return "first use without initialization";
	case Check::StaleContents: return "stale contents";
	case Check::Interleave: return "interleaved occupants";
	case Check::FreedInFlight: return "freed while in flight";
	case Check::StaleBake: return "stale bake";
	case Check::DeadHandle: return "handle of a dead resource";
	case Check::Count: break;
	}
	return "?";
}

GpuMemoryLedger::Settings GpuMemoryLedger::SettingsFromSwitches() {
	Settings settings;
	settings.level = static_cast<uint8_t>((std::min<uint64_t>)(runtime::SwitchNumber("ORG_GPU_LEDGER").value_or(0), 2));
	settings.fatal = runtime::SwitchOn("ORG_GPU_LEDGER_FATAL");
	settings.history = static_cast<uint32_t>(std::clamp<uint64_t>(runtime::SwitchNumber("ORG_GPU_LEDGER_HISTORY").value_or(64), 4, 4096));
	settings.strictCreate = runtime::SwitchOn("ORG_GPU_LEDGER_STRICT_CREATE");
	settings.handles = settings.level >= 2 && runtime::SwitchOn("ORG_GPU_LEDGER_HANDLES");
	return settings;
}

GpuMemoryLedger* GpuMemoryLedger::Install() {
	std::lock_guard lock(g_installMutex);
	if (g_ledger) return g_ledger.get();
	const auto settings = SettingsFromSwitches();
	if (settings.level == 0) {
		spdlog::info("[GPULEDGER] off (ORG_GPU_LEDGER=1 or 2 turns it on)");
		return nullptr;
	}
	g_ledger = std::make_unique<GpuMemoryLedger>(settings);
	s_notesHandles = settings.handles;
	g_current.store(g_ledger.get(), std::memory_order_release);
	rhi::SetMemoryTap(g_ledger.get(), settings.level >= 2 ? rhi::MemoryTapLevel::Stream : rhi::MemoryTapLevel::Bakes);
	spdlog::info("[GPULEDGER] level {}{}{}{}, history {} submissions per queue", settings.level, settings.level >= 2 ? " (checks on)" : "", settings.handles ? ", descriptors checked" : "",
		settings.fatal ? ", findings end the process" : settings.strictCreate ? ", creates over in-flight bytes end the process" : "", settings.history);
	return g_ledger.get();
}

GpuMemoryLedger* GpuMemoryLedger::Get() noexcept {
	return g_current.load(std::memory_order_acquire);
}

void GpuMemoryLedger::SetReportDirectory(std::filesystem::path directory) {
	std::lock_guard lock(g_directoryMutex);
	g_directory = std::move(directory);
}

GpuMemoryLedger::GpuMemoryLedger(Settings settings) : m_settings(settings) {
	if (m_settings.checkerThread) m_checker = std::thread([this] { CheckerMain(); });
}

GpuMemoryLedger::~GpuMemoryLedger() {
	if (rhi::GetMemoryTap() == this) rhi::SetMemoryTap(nullptr, rhi::MemoryTapLevel::Off);
	if (g_current.load(std::memory_order_acquire) == this) g_current.store(nullptr, std::memory_order_release);
	m_stop.store(true, std::memory_order_release);
	if (m_checker.joinable()) m_checker.join();
	for (auto* event = m_inbox.exchange(nullptr); event;) delete std::exchange(event, event->next);
}

// ---- The tap calls: each leaves an event and returns ----

void GpuMemoryLedger::Push(Event* event) noexcept {
	event->next = m_inbox.load(std::memory_order_relaxed);
	while (!m_inbox.compare_exchange_weak(event->next, event, std::memory_order_release, std::memory_order_relaxed)) {
	}
	if (Synchronous()) CatchUp();
}

void GpuMemoryLedger::CatchUp() noexcept {
	try {
		Drain();
	} catch (...) {
	}
}

void GpuMemoryLedger::SpaceCreated(const rhi::MemorySpace& created) noexcept {
	try {
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::SpaceCreated;
		event->space = created.space;
		event->size = created.size;
		event->spaceKinds = created.kinds;
		event->heapTier = created.heapTier;
		event->text = created.backend ? created.backend : "";
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::SpaceFreed(uint64_t space, const rhi::MemoryProgress& progress) noexcept {
	try {
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::SpaceFreed;
		event->space = space;
		event->progress = progress.completed;
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::AllocatorRange(uint64_t space, uint64_t offset, uint64_t size, bool allocated, const rhi::MemoryProgress& progress) noexcept {
	try {
		auto event = std::make_unique<Event>();
		event->kind = allocated ? Event::Kind::RangeAllocated : Event::Kind::RangeFreed;
		event->space = space;
		event->offset = offset;
		event->size = size;
		event->progress = progress.completed;
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::NoteOwner(uint64_t space, uint64_t offset, uint64_t size, std::string owner) {
	auto event = std::make_unique<Event>();
	event->kind = Event::Kind::Owner;
	event->space = space;
	event->offset = offset;
	event->size = size;
	event->text = std::move(owner);
	Push(event.release());
}

void GpuMemoryLedger::NoteAllocationOwner(rhi::ma::Allocation* allocation, std::string owner) {
	if (!allocation) return;
	const auto heap = allocation->GetHeap();
	if (!heap.valid()) return;
	NoteOwner(rhi::MemorySpaceId(heap.index, heap.generation), allocation->GetOffset(), allocation->GetSize(), std::move(owner));
}

void GpuMemoryLedger::Placed(const rhi::MemoryPlacement& placement) noexcept {
	try {
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::Placed;
		event->object = placement.object;
		event->space = placement.space;
		event->offset = placement.offset;
		event->size = placement.size;
		event->objectKind = placement.kind;
		event->content = placement.content;
		event->progress = placement.progress.completed;
		event->text = placement.name ? placement.name : "";
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::Freed(uint64_t object, const rhi::MemoryProgress& progress) noexcept {
	try {
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::Freed;
		event->object = object;
		event->progress = progress.completed;
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::Renamed(uint64_t object, const char* name) noexcept {
	if (!name) return;
	try {
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::Renamed;
		event->object = object;
		event->text = name;
		Push(event.release());
	} catch (...) {
	}
}

void GpuMemoryLedger::Submitted(const rhi::MemorySubmission& submission) noexcept {
	try {
		const auto start = NowNs();
		auto event = std::make_unique<Event>();
		event->kind = Event::Kind::Submitted;
		event->queue = static_cast<uint8_t>(QueueIndex(submission.queue));
		event->seq = submission.seq;
		event->point = submission.point;
		event->d3d12 = submission.backend && submission.backend[0] == 'd';
		event->lists.assign(submission.lists.begin(), submission.lists.end());
		event->slotChanges.assign(submission.slotChanges.begin(), submission.slotChanges.end());
		Push(event.release());
		m_tapNanoseconds.fetch_add(NowNs() - start, std::memory_order_relaxed);
	} catch (...) {
	}
}

// ---- The table, brought up to date in the order of the calls ----

void GpuMemoryLedger::Drain() {
	Check fail = Check::Count;
	{
		std::lock_guard lock(m_mutex);
		// Taken under the lock, so two threads that catch up keep the order.
		Event* newest = m_inbox.exchange(nullptr, std::memory_order_acquire);
		if (newest) {
			const auto start = NowNs();
			Event* oldest = nullptr;
			while (newest) {
				auto* next = newest->next;
				newest->next = oldest;
				oldest = newest;
				newest = next;
			}
			while (oldest) {
				const std::unique_ptr<Event> event(oldest);
				oldest = event->next;
				try {
					ProcessLocked(*event);
				} catch (...) {
				}
			}
			m_census.spaces = m_spaces.size();
			m_census.ranges = m_ranges.Count();
			m_census.rangeBytes = m_ranges.Bytes();
			m_census.checkerNanoseconds += NowNs() - start;
			std::lock_guard published(m_publishedMutex);
			m_published = m_census;
		}
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::ProcessLocked(Event& event) {
	switch (event.kind) {
	case Event::Kind::SpaceCreated: {
		auto& space = m_spaces[event.space];
		space.size = event.size;
		space.kinds = event.spaceKinds;
		space.backend = std::move(event.text);
		space.heapTier = event.heapTier;
		break;
	}
	case Event::Kind::SpaceFreed: SpaceFreedLocked(event); break;
	case Event::Kind::RangeAllocated: m_ranges.Allocate(event.space, event.offset, event.size); break;
	case Event::Kind::RangeFreed: RangeFreedLocked(event); break;
	case Event::Kind::Owner: m_ranges.SetOwner(event.space, event.offset, event.size, OwnerLocked(std::move(event.text))); break;
	case Event::Kind::Placed: PlacedLocked(event); break;
	case Event::Kind::Freed: FreedLocked(event); break;
	case Event::Kind::Renamed:
		if (auto* occupant = FindLocked(event.object)) occupant->name = std::move(event.text);
		break;
	case Event::Kind::Submitted: SubmittedLocked(event); break;
	}
}

GpuMemoryLedger::Occupant* GpuMemoryLedger::FindLocked(uint64_t object) const noexcept {
	const auto index = rhi::MemoryObjectIndex(object);
	if (index < m_byIndex.size() && m_byIndex[index] && m_byIndex[index]->object == object) return m_byIndex[index];
	if (m_older.empty()) return nullptr;
	const auto found = m_older.find(object);
	return found != m_older.end() ? found->second : nullptr;
}

GpuMemoryLedger::Occupant& GpuMemoryLedger::MakeOccupantLocked(uint64_t object) {
	if (auto* known = FindLocked(object)) ForgetOccupantLocked(*known);
	const auto index = rhi::MemoryObjectIndex(object);
	if (index >= m_byIndex.size()) m_byIndex.resize((std::max)(static_cast<size_t>(index) + 1, m_byIndex.size() * 2));
	if (auto* previous = m_byIndex[index]) m_older[previous->object] = previous;
	if (m_unused.empty()) m_unused.push_back(&m_occupants.emplace_back());
	auto* occupant = m_unused.back();
	m_unused.pop_back();
	occupant->object = object;
	m_byIndex[index] = occupant;
	return *occupant;
}

void GpuMemoryLedger::Unshare(Occupant& occupant) {
	for (auto* other : occupant.sharers) std::erase(other->sharers, &occupant);
	occupant.sharers.clear();
}

void GpuMemoryLedger::ForgetOccupantLocked(Occupant& occupant) {
	if (occupant.state == State::Freed) {
		--m_census.freedTracked;
	} else {
		--m_census.occupants;
		m_census.occupantBytes -= occupant.size;
	}
	Unshare(occupant);
	if (const auto space = m_spaces.find(occupant.space); space != m_spaces.end())
		std::erase_if(space->second.occupants, [&](const Space::Entry& entry) { return entry.occupant == &occupant; });
	const auto index = rhi::MemoryObjectIndex(occupant.object);
	if (m_byIndex[index] == &occupant) m_byIndex[index] = nullptr;
	else m_older.erase(occupant.object);
	occupant = {};
	m_unused.push_back(&occupant);
}

uint32_t GpuMemoryLedger::OwnerLocked(std::string&& name) {
	const auto [found, made] = m_ownerNumbers.try_emplace(std::move(name), static_cast<uint32_t>(m_owners.size()));
	if (made) m_owners.push_back(found->first);
	return found->second;
}

std::string GpuMemoryLedger::DescribeLocked(uint64_t object) const {
	const auto* occupant = FindLocked(object);
	if (!occupant) return std::format("object {} (unknown)", Hex(object));
	return std::format("'{}' {} {} space {} [{}, {}) gen {} {}{} last use {}", occupant->name, Hex(object), rhi::MemoryObjectKindName(occupant->kind),
		Hex(occupant->space), occupant->offset, occupant->offset + occupant->size, occupant->generation, rhi::ContentLifetimeName(occupant->content),
		occupant->state == State::Freed ? " FREED" : "", Array(occupant->lastUse));
}

void GpuMemoryLedger::FindingLocked(Check check, std::string text, uint64_t a, uint64_t b) {
	const auto index = static_cast<size_t>(check);
	const auto count = ++m_census.findings[index];
	if (count <= kLoggedPerCheck)
		spdlog::critical("[GPULEDGER] {} #{}: {}", CheckName(check), count, text);
	else if (count == kLoggedPerCheck + 1)
		spdlog::critical("[GPULEDGER] {}: more than {} findings; the rest are only counted", CheckName(check), kLoggedPerCheck);
	m_findings.push_back({ check, std::move(text), { a, b } });
	if (m_findings.size() > kFindingsKept) m_findings.pop_front();
	if (m_settings.fatal || (m_settings.strictCreate && check == Check::CreatedInFlight))
		m_failing.store(static_cast<uint32_t>(index) + 1, std::memory_order_release);
}

void GpuMemoryLedger::Fail(Check check) {
	static std::atomic<bool> failing{ false };
	// The report below comes back here, and so may another thread.
	if (failing.exchange(true)) return;
	try {
		rhi::MemoryReport report;
		const std::string why = std::string("finding: ") + CheckName(check);
		report.why = why.c_str();
		WriteReport(report);
		spdlog::critical("[GPULEDGER] ending the process: {} ({})", CheckName(check),
			m_settings.fatal ? "ORG_GPU_LEDGER_FATAL" : "ORG_GPU_LEDGER_STRICT_CREATE");
		spdlog::default_logger()->flush();
	} catch (...) {
	}
	rhi::WaitForDeviceLossReports();
	std::abort();
}

void GpuMemoryLedger::SpaceFreedLocked(const Event& event) {
	m_ranges.FreeSpace(event.space);
	const auto found = m_spaces.find(event.space);
	if (found == m_spaces.end()) return;
	// The occupants stay in the table: a live one until it is freed itself, a freed one until it is forgotten. A later use of
	// either is reported.
	for (const auto& entry : found->second.occupants) {
		auto& occupant = *entry.occupant;
		if (m_settings.level >= 2 && InFlight(occupant, event.progress))
			FindingLocked(Check::FreedInFlight,
				std::format("heap {} freed while an occupant's last use is in flight (completed {}): {}", Hex(event.space), Array(event.progress),
					DescribeLocked(occupant.object)),
				occupant.object, 0);
		if (occupant.state == State::Occupied) occupant.orphaned = true;
	}
	m_spaces.erase(found);
}

void GpuMemoryLedger::RangeFreedLocked(const Event& event) {
	const auto range = m_ranges.Free(event.space, event.offset);
	const uint64_t size = range ? range->size : event.size;
	// No progress (no device told the tap how to read it): the GPU's position is unknown, so nothing is checked.
	const bool progressKnown = std::ranges::any_of(event.progress, [](uint64_t value) { return value != 0; });
	if (m_settings.level < 2 || !size || !progressKnown) return;
	const auto space = m_spaces.find(event.space);
	if (space == m_spaces.end()) return;
	for (const auto& entry : space->second.occupants) {
		if (entry.offset >= event.offset + size || event.offset >= entry.end || !InFlight(*entry.occupant, event.progress)) continue;
		FindingLocked(Check::FreedInFlight,
			std::format("allocator range {} [{}, {}) '{}' given back while an occupant's last use is in flight (completed {}): {}", Hex(event.space), event.offset,
				event.offset + size, range ? m_owners[range->owner] : std::string(), Array(event.progress), DescribeLocked(entry.occupant->object)),
			entry.occupant->object, 0);
		break;
	}
}

void GpuMemoryLedger::PlacedLocked(Event& event) {
	auto& occupant = MakeOccupantLocked(event.object);
	occupant.name = std::move(event.text);
	occupant.space = event.space;
	occupant.offset = event.offset;
	occupant.size = event.size;
	occupant.kind = event.objectKind;
	occupant.content = event.content;
	occupant.placedSeq = ++m_event;
	++m_census.occupants;
	m_census.occupantBytes += event.size;
	// Memory of its own is shared with nobody: only its uses and its free are followed.
	if (!event.space) return;
	auto& space = m_spaces[event.space];
	occupant.generation = ++space.generation;
	m_events.push_back({ m_event, event.object, event.space, event.offset, event.size, occupant.generation, event.progress, true });
	if (m_events.size() > kEventsKept) m_events.pop_front();
	const uint64_t end = event.offset + event.size;
	if (event.size)
		for (const auto& entry : space.occupants) {
			if (entry.offset >= end || event.offset >= entry.end) continue;
			auto& previous = *entry.occupant;
			if (m_settings.level >= 2 && !previous.superseded && (previous.state == State::Occupied || previous.last.seq)) {
				occupant.sharers.push_back(&previous);
				previous.sharers.push_back(&occupant);
			}
			if ((m_settings.level < 2 && !m_settings.strictCreate) || !InFlight(previous, event.progress)) continue;
			uint8_t inFlight = 0;
			for (size_t q = 0; q < kQueues; ++q)
				if (previous.lastUse[q] > event.progress[q]) inFlight |= static_cast<uint8_t>(1u << q);
			occupant.pendingCreates.push_back({ previous.object, inFlight });
			// Placing touches no memory, so the first use decides (SubmittedLocked). The strict switch wants the stop here, in the create.
			if (!m_settings.strictCreate) continue;
			FindingLocked(Check::CreatedInFlight,
				std::format("'{}' {} placed at {} [{}, {}) over bytes whose last use is in flight (completed {}): {}", occupant.name, Hex(event.object), Hex(event.space),
					event.offset, end, Array(event.progress), DescribeLocked(previous.object)),
				event.object, previous.object);
		}
	space.occupants.push_back({ event.offset, end, &occupant });
}

void GpuMemoryLedger::FreedLocked(const Event& event) {
	auto* occupant = FindLocked(event.object);
	if (!occupant || occupant->state == State::Freed) return;
	if (m_settings.level >= 2 && InFlight(*occupant, event.progress))
		FindingLocked(Check::FreedInFlight,
			std::format("freed while its last use is in flight (completed {}): {}", Array(event.progress), DescribeLocked(event.object)), event.object, 0);
	occupant->state = State::Freed;
	occupant->pendingCreates.clear();
	--m_census.occupants;
	m_census.occupantBytes -= occupant->size;
	++m_census.freedTracked;
	// Its last use stays with the occupants of the same bytes: their first use or a History read must still see it. Without one
	// it says nothing.
	if (!occupant->last.seq) Unshare(*occupant);
	++m_event;
	if (occupant->space) {
		m_events.push_back({ m_event, event.object, occupant->space, occupant->offset, occupant->size, occupant->generation, event.progress, false });
		if (m_events.size() > kEventsKept) m_events.pop_front();
	}
	m_freedOrder.push_back(event.object);
	while (m_freedOrder.size() > kFreedKept) {
		if (auto* oldest = FindLocked(m_freedOrder.front()); oldest && oldest->state == State::Freed) ForgetOccupantLocked(*oldest);
		m_freedOrder.pop_front();
	}
}

void GpuMemoryLedger::SubmittedLocked(Event& event) {
	const uint8_t q = event.queue;
	++m_census.submissions;
	m_ranges.Submitted(q, event.point);
	HistoryEntry entry{ event.seq, event.point, m_event, std::move(event.lists) };
	for (const auto& ref : entry.lists) {
		if (!ref) continue;
		auto& recording = *ref;
		const bool first = !recording.sorted;
		if (first) {
			++m_census.recordings;
			m_census.recordedUses += recording.uses.size();
		}
		for (const auto object : recording.SortObjects()) {
			auto* occupant = FindLocked(object);
			if (!occupant) continue;
			if (occupant->state == State::Freed || occupant->orphaned) {
				++m_census.staleBakes;
				// One it reads through a descriptor is DeadHandle's finding, which names the pass.
				const bool read = m_settings.handles && occupant->state == State::Freed && std::ranges::any_of(recording.uses, [&](const auto& use) {
					return use.object == object && use.kind == rhi::MemoryUseKind::Descriptor;
				});
				if (m_settings.level >= 2 && !read)
					FindingLocked(Check::StaleBake,
						std::format("list '{}' (recording {}) submitted #{} touches a resource whose {} was released: {}", recording.name, recording.number,
							event.seq, occupant->state == State::Freed ? "object" : "heap", DescribeLocked(object)),
						object, 0);
				continue;
			}
			if (event.point) {
				if (!occupant->firstUse[q]) occupant->firstUse[q] = event.point;
				occupant->lastUse[q] = (std::max)(occupant->lastUse[q], event.point);
			}
			occupant->lastSubmission = event.seq;
			++m_census.stamps;
			if (occupant->pendingCreates.empty()) continue;
			// Its first use: the names are known by now, and the queue says whether the GPU orders it after the previous
			// occupant's last use.
			for (const auto& create : occupant->pendingCreates) {
				const bool ordered = create.inFlightQueues == (1u << q);
				++(ordered ? m_census.createsOrdered : m_census.createsCrossQueue);
				const auto* previous = FindLocked(create.previous);
				if (ordered || m_settings.strictCreate) continue;
				FindingLocked(Check::CreatedInFlight,
					std::format("'{}' {} first used on queue {} in submission #{} list '{}' over bytes that '{}' {} was still using on queues {:#x} when it was placed: "
								"no one queue orders the two",
						occupant->name, Hex(object), q, event.seq, recording.name, previous ? previous->name : std::string(), Hex(create.previous),
						create.inFlightQueues),
					object, create.previous);
			}
			occupant->pendingCreates.clear();
		}
		if (m_settings.handles)
			for (const auto& use : recording.uses)
				if (use.kind == rhi::MemoryUseKind::Descriptor) {
					const auto change = std::ranges::find_if(event.slotChanges, [&](const rhi::MemorySlotChange& changed) {
						return changed.recording == recording.number && changed.slot == use.DescriptorSlot();
					});
					CheckHandleLocked(use, change != event.slotChanges.end() ? change->object : use.object, recording, event, first);
				}
	}
	if (m_settings.level >= 2)
		for (const auto& ref : entry.lists)
			if (ref)
				for (const auto& use : ref->uses)
					if (use.kind != rhi::MemoryUseKind::Descriptor) CheckUseLocked(use, *ref, event);
	auto& history = m_history[q];
	history.push_back(std::move(entry));
	while (history.size() > m_settings.history) history.pop_front();
}

void GpuMemoryLedger::CheckUseLocked(const rhi::MemoryUse& use, const rhi::MemoryRecording& recording, const Event& submission) {
	auto* occupant = FindLocked(use.object);
	// Objects with memory of their own, or made before the ledger, share bytes with nothing it knows. A freed one was reported.
	if (!occupant || !occupant->space || !occupant->size || occupant->state == State::Freed) return;
	const uint64_t seq = ++m_useSeq;
	++m_census.uses;

	// The newest use of the other occupants of these bytes.
	const Occupant* newest = nullptr;
	for (const auto* other : occupant->sharers)
		if (other->last.seq && (!newest || other->last.seq > newest->last.seq)) newest = other;
	if (newest) {
		const bool since = newest->last.seq > occupant->last.seq;
		const bool first = occupant->last.seq == 0;
		const bool barrier = use.kind == rhi::MemoryUseKind::Barrier;
		const bool discards = (use.flags & (rhi::MemoryUseDiscard | rhi::MemoryUseInitializes)) != 0;
		const bool keepsNothing = discards || (use.flags & rhi::MemoryUseNoAccessBefore) != 0;
		const bool lasting = occupant->content == rhi::ContentLifetime::History || occupant->content == rhi::ContentLifetime::Persistent ||
			occupant->content == rhi::ContentLifetime::Static;
		const auto& last = newest->last;
		Check check = Check::Count;
		if (barrier && use.call && last.call == use.call && last.submission == submission.seq && last.recording == recording.number)
			check = Check::SameCall;
		else if (first && (use.flags & rhi::MemoryUseTexture) && !discards)
			check = Check::FirstUseUninitialized;
		else if (submission.d3d12 && barrier && (use.flags & rhi::MemoryUseDiscard) && use.syncBefore == kD3D12SyncNone && last.submission == submission.seq &&
			last.queue == submission.queue)
			check = Check::FirstUseUninitialized;
		else if (!first && !keepsNothing && since && (lasting || barrier))
			check = lasting ? Check::StaleContents : Check::Interleave;
		if (check != Check::Count)
			FindingLocked(check,
				std::format("{} in list '{}' submission #{} q{} label '{}': {} (before {:#x} after {:#x} sync {:#x}->{:#x}{}) / other occupant used in submission #{} q{}: {}",
					KindName(use.kind), recording.name, submission.seq, submission.queue, recording.Label(use.label), DescribeLocked(use.object), use.before, use.after,
					use.syncBefore, use.syncAfter, discards ? " discards" : "", last.submission, last.queue, DescribeLocked(newest->object)),
				use.object, newest->object);
	}

	occupant->last = { seq, submission.seq, recording.number, use.call, submission.queue };
	// A freed occupant's last use whose bytes this use covers tells the checks nothing this one does not. From the back, as
	// unsharing takes the entry out of this list.
	for (size_t i = occupant->sharers.size(); i-- > 0;) {
		auto& other = *occupant->sharers[i];
		if (other.state != State::Freed || other.offset < occupant->offset || other.offset + other.size > occupant->offset + occupant->size) continue;
		other.superseded = true;
		Unshare(other);
	}
}

bool GpuMemoryLedger::GoneLocked(uint64_t object) const noexcept {
	if (!object) return false;
	if (const auto* occupant = FindLocked(object)) return occupant->state == State::Freed;
	const auto index = rhi::MemoryObjectIndex(object);
	return index < m_byIndex.size() && m_byIndex[index] &&
		rhi::MemoryObjectGeneration(m_byIndex[index]->object) > rhi::MemoryObjectGeneration(object);
}

const GpuMemoryLedger::Occupant* GpuMemoryLedger::LiveNamedLocked(const std::string& name) const noexcept {
	const Occupant* newest = nullptr;
	if (!name.empty())
		for (const auto* occupant : m_byIndex)
			if (occupant && occupant->state == State::Occupied && occupant->name == name && (!newest || occupant->placedSeq > newest->placedSeq)) newest = occupant;
	return newest;
}

std::string GpuMemoryLedger::PushedWordsLocked(const rhi::MemoryRecording& recording, std::string_view pass) const {
	const auto describe = [&](uint64_t object) {
		return std::format("\"object\":{},\"resource\":{},\"gone\":{}", Quote(Hex(object)), Quote(object ? DescribeLocked(object) : std::string()),
			GoneLocked(object) ? "true" : "false");
	};
	std::string out = "\"pushes\":[";
	size_t shown = 0;
	for (const auto& push : recording.pushes) {
		if (recording.Label(push.label) != pass || shown >= kPushesShown) continue;
		out += std::format("{}{{\"first\":{},\"words\":[", shown++ ? "," : "", push.first);
		for (uint32_t w = 0; w < push.count; ++w) {
			const auto word = recording.pushWords[push.start + w];
			out += std::format("{}{{\"word\":{},\"value\":{}", w ? "," : "", push.first + w, word);
			for (const auto& use : recording.uses)
				if (use.kind == rhi::MemoryUseKind::Descriptor && use.DescriptorSlot() == word && recording.Label(use.label) == pass) {
					out += std::format(",\"binding\":{}", use.DescriptorBinding());
					break;
				}
			// Any small number is some slot's, so a word without a binding may be a sampler, an offset or a count.
			if (const auto object = recording.pushObjects[push.start + w]) out += "," + describe(object);
			out += "}";
		}
		out += "]}";
	}
	out += "],\"declared\":[";
	bool firstUse = true;
	for (const auto& use : recording.uses) {
		if (use.kind != rhi::MemoryUseKind::Descriptor || recording.Label(use.label) != pass) continue;
		out += std::format("{}{{\"binding\":{},\"slot\":{},{},\"others\":[", firstUse ? "" : ",", use.DescriptorBinding(), use.DescriptorSlot(), describe(use.object));
		firstUse = false;
		bool firstOther = true;
		if (const auto known = m_handles.find(std::pair{ std::string(pass), use.DescriptorBinding() }); known != m_handles.end())
			for (const auto& handle : known->second) {
				if (handle.slot == use.DescriptorSlot() && handle.object == use.object) continue;
				out += std::format("{}{{\"slot\":{},{}}}", firstOther ? "" : ",", handle.slot, describe(handle.object));
				firstOther = false;
			}
		out += "]}";
	}
	return out + "]";
}

void GpuMemoryLedger::CheckHandleLocked(const rhi::MemoryUse& use, uint64_t now, const rhi::MemoryRecording& recording, const Event& submission, bool first) {
	++m_census.handles;
	if (first) {
		auto& handles = m_handles[{ std::string(recording.Label(use.label)), use.DescriptorBinding() }];
		const auto same = [&](const Handle& handle) { return handle.slot == use.DescriptorSlot() && handle.object == use.object; };
		if (std::ranges::none_of(handles, same)) {
			if (handles.size() >= kHandlesKept) handles.erase(handles.begin());
			handles.push_back({ use.DescriptorSlot(), use.object });
		}
	}
	const bool changed = now != use.object;
	// Without a declared resource, the list means the one its first submission read.
	const auto expected = use.DescriptorExpected() ? use.DescriptorExpected() : changed ? use.object : 0;
	const bool gone = GoneLocked(now);
	// Another resource in the slot is told once, and again at each submission after the slot was written again: the slot's number is
	// still right then, but the list was recorded for a resource that is no longer behind it.
	const bool other = expected && now != expected;
	if (!gone && !(other && (first || changed))) return;
	// Naming the live resource takes a walk over the table, which only the findings that are logged are worth.
	std::string live;
	if (m_census.findings[static_cast<size_t>(Check::DeadHandle)] < kLoggedPerCheck) {
		const auto* dead = gone ? FindLocked(now) : nullptr;
		if (const auto* current = dead ? LiveNamedLocked(dead->name) : nullptr) live = "; the live resource of that name: " + DescribeLocked(current->object);
	}
	FindingLocked(Check::DeadHandle,
		std::format("pass '{}' in list '{}' (recording {}, {}) submission #{} q{} {} binding {} through slot {}, which named {}{}{}{}", recording.Label(use.label),
			recording.name, recording.number, first ? "first submission" : "submitted before", submission.seq, submission.queue,
			(use.flags & rhi::MemoryUseWrites) ? "writes" : "reads", use.DescriptorBinding(), use.DescriptorSlot(), DescribeLocked(now),
			gone ? ", released before this submission" : "", other ? "; the pass declared " + DescribeLocked(expected) : std::string(), live),
		now, expected);
}

void GpuMemoryLedger::CheckerMain() {
	uint64_t pass = 0;
	uint64_t logged = 0;
	while (!m_stop.load(std::memory_order_acquire)) {
		std::this_thread::sleep_for(std::chrono::milliseconds(4));
		// When a finding ends the process, the calls do the checks.
		if (!Synchronous()) CatchUp();
		// Every ten seconds, and within a second of new findings, so the log's last stats line has nearly every finding (cs-test
		// reads it for the run's result).
		if (++pass % 250 != 0) continue;
		const auto census = GetCensus();
		uint64_t findings = 0;
		for (const auto count : census.findings) findings += count;
		if (findings == logged && pass % 2500 != 0) continue;
		logged = findings;
		spdlog::info("[GPULEDGER] stats: {} submissions, {} stamps, {} uses checked, {} findings {}, {} stale bakes, created-in-flight first uses {} "
					 "ordered {} cross-queue; tap {:.3f} ms, checks {:.3f} ms in total; {} recordings with {} uses, {} descriptors checked",
			census.submissions, census.stamps, census.uses, findings, Array(census.findings), census.staleBakes, census.createsOrdered,
			census.createsCrossQueue, census.tapNanoseconds / 1e6, census.checkerNanoseconds / 1e6, census.recordings, census.recordedUses, census.handles);
	}
}

GpuMemoryLedger::Census GpuMemoryLedger::GetCensus() const {
	Census census;
	{
		std::lock_guard lock(m_publishedMutex);
		census = m_published;
	}
	census.tapNanoseconds = m_tapNanoseconds.load(std::memory_order_relaxed);
	census.reports = m_reports.load(std::memory_order_relaxed);
	return census;
}

std::string GpuMemoryLedger::BuildReport(const rhi::MemoryReport& report) {
	Drain();

	// What to read back, chosen under the lock and read outside it: the readback waits for a copy queue.
	struct Read {
		uint64_t object = 0, generation = 0;
		std::string name, what, label;
		rhi::MemoryReadRequest request;
	};
	std::vector<Read> reads;
	std::string stuckJson = "[";
	std::vector<uint64_t> spacesSeen;
	std::string body;
	{
		std::lock_guard lock(m_mutex);
		const auto occupantJson = [&](const Occupant& occupant) {
			return std::format("{{\"object\":{},\"name\":{},\"space\":{},\"offset\":{},\"size\":{},\"generation\":{},\"kind\":{},\"content\":{},\"state\":{},"
							   "\"firstUse\":{},\"lastUse\":{},\"lastSubmission\":{},\"placedEvent\":{}}}",
				Quote(Hex(occupant.object)), Quote(occupant.name), Quote(Hex(occupant.space)), occupant.offset, occupant.size, occupant.generation,
				Quote(rhi::MemoryObjectKindName(occupant.kind)), Quote(rhi::ContentLifetimeName(occupant.content)),
				Quote(occupant.state == State::Freed ? "freed" : "occupied"), Array(occupant.firstUse), Array(occupant.lastUse), occupant.lastSubmission,
				occupant.placedSeq);
		};
		const auto findingsOf = [&](uint64_t object) {
			std::string out = "[";
			for (const auto& finding : m_findings)
				if (finding.objects[0] == object || finding.objects[1] == object)
					out += std::format("{}{}", out.size() > 1 ? "," : "", Quote(std::string(CheckName(finding.check)) + ": " + finding.text));
			return out + "]";
		};

		for (uint32_t s = 0; s < report.stuck.size; ++s) {
			const auto& stuck = report.stuck[s];
			const auto q = QueueIndex(stuck.queue);
			const HistoryEntry* entry = nullptr;
			for (const auto& candidate : m_history[q])
				if (candidate.seq == stuck.seq) entry = &candidate;
			const rhi::MemoryRecording* list = nullptr;
			if (entry)
				for (const auto& candidate : entry->lists)
					if (candidate && candidate->name == (stuck.list ? stuck.list : "")) {
						list = candidate.get();
						break;
					}
			stuckJson += std::format("{}{{\"queue\":{},\"seq\":{},\"list\":{},\"began\":{},\"finished\":{},\"started\":{},\"inHistory\":{}", s ? "," : "", q, stuck.seq,
				Quote(stuck.list ? stuck.list : ""), Quote(stuck.began ? stuck.began : ""), Quote(stuck.finished ? stuck.finished : ""), stuck.started ? "true" : "false",
				list ? "true" : "false");
			if (list) {
				stuckJson += std::format(",\"point\":{},\"recording\":{},\"occupants\":[", entry->point, list->number);
				bool firstOccupant = true;
				for (const auto object : list->objects) {
					const auto* occupant = FindLocked(object);
					if (!occupant) continue;
					stuckJson += std::format("{}{{\"occupant\":{},\"findings\":{},\"others\":[", firstOccupant ? "" : ",", occupantJson(*occupant), findingsOf(object));
					firstOccupant = false;
					if (occupant->space) {
						if (std::ranges::find(spacesSeen, occupant->space) == spacesSeen.end()) spacesSeen.push_back(occupant->space);
						bool firstOther = true;
						if (const auto space = m_spaces.find(occupant->space); space != m_spaces.end())
							for (const auto& other : space->second.occupants) {
								const auto& o = *other.occupant;
								if (&o == occupant || !Overlaps(o.offset, o.size, occupant->offset, occupant->size)) continue;
								stuckJson += std::format("{}{{\"occupant\":{},\"findings\":{}}}", firstOther ? "" : ",", occupantJson(o), findingsOf(o.object));
								firstOther = false;
							}
					}
					stuckJson += "]}";
					// The first bytes of each buffer the list touches.
					if ((occupant->kind == rhi::MemoryObjectKind::Buffer || occupant->kind == rhi::MemoryObjectKind::PackedBuffer) && reads.size() < 96) {
						Read read;
						read.object = object;
						read.generation = occupant->generation;
						read.name = occupant->name;
						read.what = "first bytes";
						read.request.object = object;
						read.request.size = (std::min<uint64_t>)(occupant->size ? occupant->size : 256, 256);
						reads.push_back(std::move(read));
					}
				}
				stuckJson += "]";
				// A stopped list's pass: the marker it began, and the one it finished last when that is another.
				if (stuck.started && m_settings.handles) {
					stuckJson += ",\"passes\":[";
					const std::string_view passes[] = { stuck.finished ? stuck.finished : "", stuck.began ? stuck.began : "" };
					for (size_t p = passes[0] == passes[1] ? 1 : 0; p < 2; ++p)
						stuckJson += std::format("{}{{\"pass\":{},{}}}", stuckJson.back() == '[' ? "" : ",", Quote(passes[p]), PushedWordsLocked(*list, passes[p]));
					stuckJson += "]";
				}
				// The stuck pass's indirect arguments and constants: those under the marker it began, else all of the list's.
				const std::string_view began = stuck.began ? stuck.began : "";
				const bool any = !began.empty() && std::ranges::any_of(list->reads, [&](const auto& kept) { return list->Label(kept.label) == began; });
				for (const auto& kept : list->reads) {
					if (reads.size() >= kReadbacks) break;
					if (any && list->Label(kept.label) != began) continue;
					const auto* occupant = FindLocked(kept.object);
					Read read;
					read.object = kept.object;
					read.generation = occupant ? occupant->generation : 0;
					read.name = occupant ? occupant->name : std::string();
					read.what = KindName(kept.kind);
					read.label = list->Label(kept.label);
					read.request.object = kept.object;
					read.request.offset = kept.offset;
					const uint64_t cap = kept.kind == rhi::MemoryUseKind::IndirectArguments ? 64 * 1024 : 4096;
					read.request.size = (std::min)(kept.size ? kept.size : 256, cap);
					reads.push_back(std::move(read));
				}
			}
			stuckJson += "}";
		}
		stuckJson += "]";
		// The newest findings' spaces too, so a report a finding wrote shows the heap it is about.
		size_t findingsSeen = 0;
		for (auto it = m_findings.rbegin(); it != m_findings.rend() && findingsSeen < 16; ++it, ++findingsSeen)
			for (const auto object : it->objects)
				if (const auto* occupant = object ? FindLocked(object) : nullptr; occupant && occupant->space &&
					std::ranges::find(spacesSeen, occupant->space) == spacesSeen.end())
					spacesSeen.push_back(occupant->space);

		body = std::format("\"why\":{},\"deviceLost\":{},\"level\":{},\"submitted\":{},", Quote(report.why ? report.why : ""), report.deviceLost ? "true" : "false", m_settings.level,
			Array(m_ranges.Position()));
		body += "\"spaces\":[";
		for (size_t i = 0; i < spacesSeen.size(); ++i) {
			const auto found = m_spaces.find(spacesSeen[i]);
			if (found == m_spaces.end()) continue;
			const auto& space = found->second;
			std::string kinds;
			for (uint8_t k = 0; k < 4; ++k)
				if (space.kinds & (1u << k)) kinds += std::format("{}{}", kinds.empty() ? "" : ",", Quote(rhi::MemoryObjectKindName(static_cast<rhi::MemoryObjectKind>(k))));
			std::string held;
			std::array<uint64_t, 4> heldKinds{};
			for (const auto& entry : space.occupants)
				if (entry.occupant->state == State::Occupied) ++heldKinds[static_cast<size_t>(entry.occupant->kind)];
			body += std::format("{}{{\"space\":{},\"size\":{},\"backend\":{},\"heapTier\":{},\"mayHold\":[{}],\"holds\":{},\"ranges\":[", i ? "," : "", Quote(Hex(spacesSeen[i])),
				space.size, Quote(space.backend), space.heapTier, kinds, Array(heldKinds));
			const auto& ranges = m_ranges.Ranges(spacesSeen[i]);
			for (size_t r = 0; r < ranges.size(); ++r)
				body += std::format("{}{{\"offset\":{},\"size\":{},\"owner\":{}}}", r ? "," : "", ranges[r].offset, ranges[r].size, Quote(m_owners[ranges[r].owner]));
			body += "]}";
		}
		body += "],\"events\":[";
		bool firstEvent = true;
		for (const auto& event : m_events) {
			if (std::ranges::find(spacesSeen, event.space) == spacesSeen.end()) continue;
			const auto* o = FindLocked(event.object);
			body += std::format("{}{{\"event\":{},\"what\":{},\"object\":{},\"name\":{},\"space\":{},\"offset\":{},\"size\":{},\"generation\":{},\"completed\":{}}}",
				firstEvent ? "" : ",", event.event, Quote(event.placed ? "placed" : "freed"), Quote(Hex(event.object)), Quote(o ? o->name : std::string()),
				Quote(Hex(event.space)), event.offset, event.size, event.generation, Array(event.progress));
			firstEvent = false;
		}
		body += "],\"history\":[";
		bool firstEntry = true;
		for (size_t q = 0; q < kQueues; ++q)
			for (const auto& entry : m_history[q]) {
				std::string lists;
				for (const auto& list : entry.lists)
					if (list)
						lists += std::format("{}{{\"name\":{},\"recording\":{},\"bakes\":{}}}", lists.empty() ? "" : ",", Quote(list->name), list->number, list->objects.size());
				body += std::format("{}{{\"queue\":{},\"seq\":{},\"point\":{},\"event\":{},\"lists\":[{}]}}", firstEntry ? "" : ",", q, entry.seq, entry.point, entry.event, lists);
				firstEntry = false;
			}
		body += "],\"findings\":[";
		for (size_t i = 0; i < m_findings.size(); ++i)
			body += std::format("{}{}", i ? "," : "", Quote(std::string(CheckName(m_findings[i].check)) + ": " + m_findings[i].text));
		const auto& census = m_census;
		body += std::format("],\"census\":{{\"spaces\":{},\"occupants\":{},\"occupantBytes\":{},\"submissions\":{},\"stamps\":{},\"staleBakes\":{},\"findings\":{}}}",
			census.spaces, census.occupants, census.occupantBytes, census.submissions, census.stamps, census.staleBakes, Array(census.findings));
	}

	// Readbacks, outside the lock: the backend copies on a queue that is not stuck and waits for it.
	std::string readJson = "[";
	if (!reads.empty() && report.readBack) {
		std::vector<rhi::MemoryReadRequest> requests;
		requests.reserve(reads.size());
		for (auto& read : reads) requests.push_back(read.request);
		report.readBack(report.readBackContext, requests.data(), static_cast<uint32_t>(requests.size()), 1500);
		for (size_t i = 0; i < reads.size(); ++i) {
			const auto& read = reads[i];
			const auto& request = requests[i];
			std::string words;
			for (size_t at = 0; request.ok && at + 4 <= request.bytes.size() && at < 1024; at += 4) {
				uint32_t word = 0;
				std::memcpy(&word, request.bytes.data() + at, 4);
				words += std::format("{}{}", words.empty() ? "" : ",", word);
			}
			readJson += std::format("{}{{\"object\":{},\"name\":{},\"expectedGeneration\":{},\"what\":{},\"label\":{},\"offset\":{},\"size\":{},\"ok\":{},\"why\":{},\"words\":[{}]}}",
				i ? "," : "", Quote(Hex(read.object)), Quote(read.name), read.generation, Quote(read.what), Quote(read.label), request.offset, request.size,
				request.ok ? "true" : "false", Quote(request.why ? request.why : ""), words);
		}
	} else if (!reads.empty()) {
		readJson += std::format("{{\"why\":{}}}", Quote("the backend cannot read back now"));
	}
	readJson += "]";
	return "{" + body + ",\"stuck\":" + stuckJson + ",\"readbacks\":" + readJson + "}\n";
}

std::filesystem::path GpuMemoryLedger::WriteReport(const rhi::MemoryReport& report) {
	static std::atomic<uint64_t> written{ 0 };
	const auto number = ++written;
	if (number > kReportsMax) return {};
	m_reports.fetch_add(1, std::memory_order_relaxed);
	const auto json = BuildReport(report);
	std::filesystem::path directory;
	{
		std::lock_guard lock(g_directoryMutex);
		directory = g_directory;
	}
	if (directory.empty()) directory = std::filesystem::current_path();
	const auto path = directory / std::format("GpuLedger-{}.json", number);
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	out << json;
	out.close();
	spdlog::critical("[GPULEDGER] {} report written to {} ({} stuck lists)", report.why ? report.why : "", path.string(), report.stuck.size);
	return path;
}

void GpuMemoryLedger::Report(const rhi::MemoryReport& report) noexcept {
	try {
		WriteReport(report);
	} catch (const std::exception& error) {
		spdlog::error("[GPULEDGER] report failed: {}", error.what());
	} catch (...) {
	}
}

} // namespace org

#endif // ORG_ENABLE_GPU_LEDGER
