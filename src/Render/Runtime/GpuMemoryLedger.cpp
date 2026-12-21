#include "OpenRenderGraph/GpuMemoryLedger.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>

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
// Reports written per process.
constexpr uint64_t kReportsMax = 8;
// D3D12_BARRIER_LAYOUT_UNDEFINED and D3D12_BARRIER_SYNC_NONE, without the D3D12 headers.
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
	case rhi::MemoryUseKind::DescriptorSlot: return "descriptor slot";
	case rhi::MemoryUseKind::ConstantBuffer: return "constant buffer";
	}
	return "?";
}

// Uses a report reads back: what the GPU reads to decide how much work to do, and the constants it reads.
bool Readable(const rhi::MemoryUse& use) noexcept {
	return use.kind == rhi::MemoryUseKind::IndirectArguments || use.kind == rhi::MemoryUseKind::IndirectCount ||
		use.kind == rhi::MemoryUseKind::ConstantBuffer;
}

std::string LabelOf(const rhi::MemoryList& list, uint32_t label) {
	if (label == UINT32_MAX || label >= list.labelStarts.size || !list.labelText) return {};
	return list.labelText + list.labelStarts[label];
}

}  // namespace

const char* GpuMemoryLedger::CheckName(Check check) noexcept {
	switch (check) {
	case Check::CreatedInFlight: return "created over in-flight bytes";
	case Check::SameCall: return "two occupants of the same bytes in one barrier call";
	case Check::FirstUseUninitialized: return "first use without initialization";
	case Check::StaleContents: return "stale contents";
	case Check::Interleave: return "interleaved occupants";
	case Check::FreedInFlight: return "freed while in flight";
	case Check::StaleBake: return "stale bake";
	case Check::Count: break;
	}
	return "?";
}

GpuMemoryLedger::Settings GpuMemoryLedger::SettingsFromSwitches() {
	Settings settings;
	settings.level = static_cast<uint8_t>((std::min<uint64_t>)(runtime::SwitchNumber("ORG_GPU_LEDGER").value_or(1), 2));
	settings.fatal = runtime::SwitchOn("ORG_GPU_LEDGER_FATAL");
	settings.history = static_cast<uint32_t>(std::clamp<uint64_t>(runtime::SwitchNumber("ORG_GPU_LEDGER_HISTORY").value_or(64), 4, 4096));
	settings.strictCreate = runtime::SwitchOn("ORG_GPU_LEDGER_STRICT_CREATE");
	return settings;
}

GpuMemoryLedger* GpuMemoryLedger::Install() {
	std::lock_guard lock(g_installMutex);
	if (g_ledger) return g_ledger.get();
	const auto settings = SettingsFromSwitches();
	if (settings.level == 0) {
		spdlog::info("[GPULEDGER] off (ORG_GPU_LEDGER=0)");
		return nullptr;
	}
	g_ledger = std::make_unique<GpuMemoryLedger>(settings);
	g_current.store(g_ledger.get(), std::memory_order_release);
	rhi::SetMemoryTap(g_ledger.get(), settings.level >= 2 ? rhi::MemoryTapLevel::Stream : rhi::MemoryTapLevel::Bakes);
	spdlog::info("[GPULEDGER] level {}{}{}, history {} submissions per queue", settings.level, settings.level >= 2 ? " (checks on)" : "",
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
	if (m_settings.level >= 2 && m_settings.checkerThread) m_checker = std::thread([this] { CheckerMain(); });
}

GpuMemoryLedger::~GpuMemoryLedger() {
	if (rhi::GetMemoryTap() == this) rhi::SetMemoryTap(nullptr, rhi::MemoryTapLevel::Off);
	if (g_current.load(std::memory_order_acquire) == this) g_current.store(nullptr, std::memory_order_release);
	m_stop.store(true, std::memory_order_release);
	if (m_checker.joinable()) m_checker.join();
}

GpuMemoryLedger::Occupant* GpuMemoryLedger::FindLocked(uint64_t object) {
	const auto found = m_occupants.find(object);
	return found != m_occupants.end() ? &found->second : nullptr;
}

std::string GpuMemoryLedger::DescribeLocked(uint64_t object) {
	const auto* occupant = FindLocked(object);
	if (!occupant) return std::format("object {} (unknown)", Hex(object));
	return std::format("'{}' {} {} space {} [{}, {}) gen {} {}{} last use {}", occupant->name, Hex(object), rhi::MemoryObjectKindName(occupant->kind),
		Hex(occupant->space), occupant->offset, occupant->offset + occupant->size, occupant->generation, rhi::ContentLifetimeName(occupant->content),
		occupant->state == State::Freed ? " FREED" : "", Array(occupant->lastUse));
}

bool GpuMemoryLedger::InFlight(const Occupant& occupant, const Points& completed) const noexcept {
	for (size_t q = 0; q < kQueues; ++q)
		if (occupant.lastUse[q] > completed[q]) return true;
	return false;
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

void GpuMemoryLedger::PruneFreedLocked(Space& space, uint64_t spaceId) {
	(void)spaceId;
	std::erase_if(space.occupants, [&](uint64_t object) { return !m_occupants.contains(object); });
}

void GpuMemoryLedger::SpaceCreated(const rhi::MemorySpace& created) noexcept {
	try {
		const auto start = NowNs();
		std::lock_guard lock(m_mutex);
		auto& space = m_spaces[created.space];
		space.size = created.size;
		space.kinds = created.kinds;
		space.backend = created.backend ? created.backend : "";
		space.heapTier = created.heapTier;
		m_census.tapNanoseconds += NowNs() - start;
	} catch (...) {
	}
}

void GpuMemoryLedger::SpaceFreed(uint64_t spaceId, const rhi::MemoryProgress& progress) noexcept {
	Check fail = Check::Count;
	try {
		const auto start = NowNs();
		std::lock_guard lock(m_mutex);
		const auto found = m_spaces.find(spaceId);
		if (found == m_spaces.end()) return;
		for (const auto object : found->second.occupants) {
			auto* occupant = FindLocked(object);
			if (!occupant) continue;
			if (m_settings.level >= 2 && InFlight(*occupant, progress.completed))
				FindingLocked(Check::FreedInFlight,
					std::format("heap {} freed while an occupant's last use is in flight (completed {}): {}", Hex(spaceId), Array(progress.completed), DescribeLocked(object)),
					object, 0);
			// A live occupant stays in the table until it is freed itself, marked so that a later use of it is reported.
			if (occupant->state == State::Occupied) {
				occupant->orphaned = true;
				continue;
			}
			--m_census.freedTracked;
			m_occupants.erase(object);
		}
		m_spaces.erase(found);
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
		m_census.tapNanoseconds += NowNs() - start;
	} catch (...) {
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::AllocatorRange(uint64_t spaceId, uint64_t offset, uint64_t size, bool allocated, const rhi::MemoryProgress& progress) noexcept {
	Check fail = Check::Count;
	try {
		const auto start = NowNs();
		std::lock_guard lock(m_mutex);
		auto& space = m_spaces[spaceId];
		if (allocated) {
			std::erase_if(space.ranges, [&](const Range& range) { return range.offset == offset; });
			space.ranges.push_back({ offset, size, {} });
			++m_census.ranges;
			m_census.rangeBytes += size;
		} else {
			const auto found = std::ranges::find_if(space.ranges, [&](const Range& range) { return range.offset == offset; });
			const uint64_t rangeSize = found != space.ranges.end() ? found->size : size;
			// No progress (no device told the tap how to read it): the GPU's position is unknown, so nothing is checked.
			const bool progressKnown = std::ranges::any_of(progress.completed, [](uint64_t value) { return value != 0; });
			if (m_settings.level >= 2 && rangeSize && progressKnown)
				for (const auto object : space.occupants) {
					const auto* occupant = FindLocked(object);
					if (!occupant || !Overlaps(occupant->offset, occupant->size, offset, rangeSize) || !InFlight(*occupant, progress.completed)) continue;
					FindingLocked(Check::FreedInFlight,
						std::format("allocator range {} [{}, {}) '{}' given back while an occupant's last use is in flight (completed {}): {}", Hex(spaceId), offset,
							offset + rangeSize, found != space.ranges.end() ? found->owner : std::string(), Array(progress.completed), DescribeLocked(object)),
						object, 0);
					break;
				}
			if (found != space.ranges.end()) {
				--m_census.ranges;
				m_census.rangeBytes -= found->size;
				space.ranges.erase(found);
			}
		}
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
		m_census.tapNanoseconds += NowNs() - start;
	} catch (...) {
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::NoteOwner(uint64_t spaceId, uint64_t offset, uint64_t size, std::string_view owner) {
	std::lock_guard lock(m_mutex);
	auto& space = m_spaces[spaceId];
	for (auto& range : space.ranges)
		if (range.offset == offset) {
			range.owner = owner;
			return;
		}
	space.ranges.push_back({ offset, size, std::string(owner) });
	++m_census.ranges;
	m_census.rangeBytes += size;
}

void GpuMemoryLedger::NoteAllocationOwner(rhi::ma::Allocation* allocation, std::string_view owner) {
	auto* ledger = Get();
	if (!ledger || !allocation) return;
	const auto heap = allocation->GetHeap();
	if (!heap.valid()) return;
	ledger->NoteOwner(rhi::MemorySpaceId(heap.index, heap.generation), allocation->GetOffset(), allocation->GetSize(), owner);
}

void GpuMemoryLedger::ForgetOwner(uint64_t spaceId, uint64_t offset) {
	std::lock_guard lock(m_mutex);
	const auto found = m_spaces.find(spaceId);
	if (found == m_spaces.end()) return;
	for (auto& range : found->second.ranges)
		if (range.offset == offset) range.owner.clear();
}

void GpuMemoryLedger::Placed(const rhi::MemoryPlacement& placement) noexcept {
	Check fail = Check::Count;
	try {
		const auto start = NowNs();
		std::lock_guard lock(m_mutex);
		Occupant occupant;
		occupant.object = placement.object;
		occupant.name = placement.name ? placement.name : "";
		occupant.space = placement.space;
		occupant.offset = placement.offset;
		occupant.size = placement.size;
		occupant.kind = placement.kind;
		occupant.content = placement.content;
		occupant.placedSeq = ++m_event;
		if (placement.space) {
			auto& space = m_spaces[placement.space];
			occupant.generation = ++space.generation;
			if ((m_settings.level >= 2 || m_settings.strictCreate) && placement.size)
				for (const auto other : space.occupants) {
					const auto* previous = FindLocked(other);
					if (!previous || other == placement.object || !Overlaps(previous->offset, previous->size, placement.offset, placement.size)) continue;
					if (!InFlight(*previous, placement.progress.completed)) continue;
					uint8_t inFlight = 0;
					for (size_t q = 0; q < kQueues; ++q)
						if (previous->lastUse[q] > placement.progress.completed[q]) inFlight |= static_cast<uint8_t>(1u << q);
					m_pendingCreates[placement.object].push_back({ other, inFlight });
					FindingLocked(Check::CreatedInFlight,
						std::format("'{}' {} placed at {} [{}, {}) over bytes whose last use is in flight (completed {}): {}", occupant.name, Hex(placement.object),
							Hex(placement.space), placement.offset, placement.offset + placement.size, Array(placement.progress.completed), DescribeLocked(other)),
						placement.object, other);
				}
			std::erase(space.occupants, placement.object);
			space.occupants.push_back(placement.object);
		}
		m_occupants[placement.object] = std::move(occupant);
		++m_census.occupants;
		m_census.occupantBytes += placement.size;
		m_events.push_back({ m_event, placement.object, placement.space, placement.offset, placement.size, m_occupants[placement.object].generation,
			placement.progress.completed, true });
		if (m_events.size() > kEventsKept) m_events.pop_front();
		if (m_settings.level >= 2) {
			StreamItem item;
			item.kind = StreamItem::PlacedEvent;
			item.object = placement.object;
			item.use.use.space = placement.space;
			item.use.use.offset = placement.offset;
			item.use.use.size = placement.size;
			item.use.use.flags = static_cast<uint8_t>(placement.content);
			std::lock_guard inbox(m_inboxMutex);
			m_inbox.push_back(item);
		}
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
		m_census.tapNanoseconds += NowNs() - start;
	} catch (...) {
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::Freed(uint64_t object, const rhi::MemoryProgress& progress) noexcept {
	Check fail = Check::Count;
	try {
		const auto start = NowNs();
		std::lock_guard lock(m_mutex);
		auto* occupant = FindLocked(object);
		if (!occupant || occupant->state == State::Freed) return;
		if (m_settings.level >= 2 && InFlight(*occupant, progress.completed))
			FindingLocked(Check::FreedInFlight, std::format("freed while its last use is in flight (completed {}): {}", Array(progress.completed), DescribeLocked(object)),
				object, 0);
		occupant->state = State::Freed;
		occupant->freedAt = progress.completed;
		m_pendingCreates.erase(object);
		--m_census.occupants;
		m_census.occupantBytes -= occupant->size;
		++m_census.freedTracked;
		m_events.push_back({ ++m_event, object, occupant->space, occupant->offset, occupant->size, occupant->generation, progress.completed, false });
		if (m_events.size() > kEventsKept) m_events.pop_front();
		m_freedOrder.push_back(object);
		while (m_freedOrder.size() > kFreedKept) {
			const auto oldest = m_freedOrder.front();
			m_freedOrder.pop_front();
			const auto found = m_occupants.find(oldest);
			if (found == m_occupants.end() || found->second.state != State::Freed) continue;
			if (const auto space = m_spaces.find(found->second.space); space != m_spaces.end()) std::erase(space->second.occupants, oldest);
			m_occupants.erase(found);
			--m_census.freedTracked;
		}
		if (m_settings.level >= 2) {
			StreamItem item;
			item.kind = StreamItem::FreedEvent;
			item.object = object;
			std::lock_guard inbox(m_inboxMutex);
			m_inbox.push_back(item);
		}
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
		m_census.tapNanoseconds += NowNs() - start;
	} catch (...) {
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::Renamed(uint64_t object, const char* name) noexcept {
	try {
		std::lock_guard lock(m_mutex);
		if (auto* occupant = FindLocked(object); occupant && name) occupant->name = name;
	} catch (...) {
	}
}

void GpuMemoryLedger::Submitted(const rhi::MemorySubmission& submission) noexcept {
	Check fail = Check::Count;
	try {
		const auto start = NowNs();
		const size_t q = QueueIndex(submission.queue);
		std::lock_guard lock(m_mutex);
		++m_census.submissions;
		auto& history = m_history[q];
		HistoryEntry entry;
		if (history.size() >= m_settings.history) {
			entry = std::move(history.front());
			history.pop_front();
		}
		entry.seq = submission.seq;
		entry.point = submission.point;
		entry.event = m_event;
		entry.queue = static_cast<uint8_t>(q);
		entry.lists.resize(submission.lists.size);
		for (uint32_t l = 0; l < submission.lists.size; ++l) {
			const auto& list = submission.lists[l];
			auto& kept = entry.lists[l];
			kept.name = list.name ? list.name : "";
			kept.recording = list.recording;
			kept.bakes.assign(list.bakes.begin(), list.bakes.end());
			kept.readable.clear();
			for (const auto& use : list.uses)
				if (Readable(use) && kept.readable.size() < 64) kept.readable.push_back({ use, LabelOf(list, use.label) });
			for (const auto object : list.bakes) {
				auto* occupant = FindLocked(object);
				if (!occupant) continue;
				if (occupant->state == State::Freed || occupant->orphaned) {
					++m_census.staleBakes;
					if (m_settings.level >= 2)
						FindingLocked(Check::StaleBake,
							std::format("list '{}' (recording {}) submitted #{} touches a resource whose {} was released: {}", kept.name, list.recording,
								submission.seq, occupant->state == State::Freed ? "object" : "heap", DescribeLocked(object)),
							object, 0);
					continue;
				}
				if (submission.point) {
					if (!occupant->firstUse[q]) occupant->firstUse[q] = submission.point;
					occupant->lastUse[q] = (std::max)(occupant->lastUse[q], submission.point);
				}
				occupant->lastSubmission = submission.seq;
				++m_census.stamps;
				if (const auto pending = m_pendingCreates.find(object); pending != m_pendingCreates.end()) {
					// Its first use: the names are known by now, and the queue says whether the GPU orders it after the previous
					// occupant's last use.
					for (const auto& create : pending->second) {
						const bool ordered = create.inFlightQueues == (1u << q);
						++(ordered ? m_census.createsOrdered : m_census.createsCrossQueue);
						const auto* previous = FindLocked(create.previous);
						if (m_census.createsOrdered + m_census.createsCrossQueue <= kLoggedPerCheck)
							spdlog::info("[GPULEDGER] created-in-flight first use: '{}' {} on queue {} in submission #{} list '{}'; previous occupant '{}' {} in flight on "
										 "queues {:#x}: {}",
								occupant->name, Hex(object), q, submission.seq, kept.name, previous ? previous->name : std::string(), Hex(create.previous),
								create.inFlightQueues, ordered ? "ordered by the queue" : "not ordered by one queue");
					}
					m_pendingCreates.erase(pending);
				}
			}
		}
		history.push_back(std::move(entry));
		if (m_settings.level >= 2) {
			std::lock_guard inbox(m_inboxMutex);
			for (uint32_t l = 0; l < submission.lists.size; ++l) {
				const auto& list = submission.lists[l];
				const std::string name = list.name ? list.name : "";
				auto [found, made] = m_listNameIds.try_emplace(name, static_cast<uint16_t>((std::min<size_t>)(m_listNames.size(), 0xFFFF)));
				if (made && m_listNames.size() < 0xFFFF) m_listNames.push_back(name);
				for (const auto& use : list.uses) {
					StreamItem item;
					item.use.use = use;
					item.use.submission = submission.seq;
					item.use.point = submission.point;
					item.use.list = reinterpret_cast<uintptr_t>(list.list) ^ (list.recording << 48);
					item.use.queue = static_cast<uint8_t>(q);
					item.use.listName = found->second;
					item.use.d3d12 = submission.backend && submission.backend[0] == 'd';
					m_inbox.push_back(item);
				}
			}
		}
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
		m_census.tapNanoseconds += NowNs() - start;
		// Level 1 has no checker thread to log stats: its cost is logged from here, every 16384 submissions.
		if (m_settings.level < 2 && m_census.submissions % 16384 == 0)
			spdlog::info("[GPULEDGER] stats: {} submissions, {} stamps, {} stale bakes; tap {:.3f} ms in total", m_census.submissions, m_census.stamps,
				m_census.staleBakes, m_census.tapNanoseconds / 1e6);
	} catch (...) {
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::CheckerMain() {
	uint64_t pass = 0;
	uint64_t logged = 0;
	while (!m_stop.load(std::memory_order_acquire)) {
		std::this_thread::sleep_for(std::chrono::milliseconds(4));
		Drain();
		// Every ten seconds, and within a second of new findings, so the log's last stats line has nearly every finding (cs-test
		// reads it for the run's result).
		if (++pass % 250 != 0) continue;
		const auto census = GetCensus();
		uint64_t findings = 0;
		for (const auto count : census.findings) findings += count;
		if (findings == logged && pass % 2500 != 0) continue;
		logged = findings;
		spdlog::info("[GPULEDGER] stats: {} submissions, {} stamps, {} uses checked, {} findings {}, {} stale bakes, created-in-flight first uses {} "
					 "ordered {} cross-queue; tap {:.3f} ms, checks {:.3f} ms in total",
			census.submissions, census.stamps, census.uses, findings, Array(census.findings), census.staleBakes, census.createsOrdered,
			census.createsCrossQueue, census.tapNanoseconds / 1e6, census.checkerNanoseconds / 1e6);
	}
}

void GpuMemoryLedger::Drain() {
	if (m_settings.level < 2) return;
	std::vector<StreamItem> items;
	{
		std::lock_guard inbox(m_inboxMutex);
		items.swap(m_inbox);
	}
	if (items.empty()) return;
	Check fail = Check::Count;
	{
		const auto start = NowNs();
		std::lock_guard check(m_checkMutex);
		ProcessLocked(items);
		std::lock_guard lock(m_mutex);
		m_census.checkerNanoseconds += NowNs() - start;
		if (const auto failing = m_failing.load(std::memory_order_acquire)) fail = static_cast<Check>(failing - 1);
	}
	if (fail != Check::Count) Fail(fail);
}

void GpuMemoryLedger::ProcessLocked(std::vector<StreamItem>& items) {
	for (auto& item : items) {
		switch (item.kind) {
		case StreamItem::PlacedEvent: {
			auto& state = m_checkState[item.object];
			state = {};
			state.space = item.use.use.space;
			state.offset = item.use.use.offset;
			state.size = item.use.use.size;
			state.content = static_cast<rhi::ContentLifetime>(item.use.use.flags);
			break;
		}
		case StreamItem::FreedEvent: {
			const auto found = m_checkState.find(item.object);
			if (found == m_checkState.end()) break;
			// The last use stays: the next occupant of these bytes was placed over it, and its first use or a History read must
			// still see it. A later use that covers the bytes drops it.
			if (const auto space = m_lastBySpace.find(found->second.space); space != m_lastBySpace.end())
				if (const auto recent = space->second.find(item.object); recent != space->second.end()) {
					recent->second.freed = true;
					m_freedRecent.emplace_back(found->second.space, item.object);
				}
			while (m_freedRecent.size() > kFreedKept) {
				const auto [spaceId, object] = m_freedRecent.front();
				m_freedRecent.pop_front();
				if (const auto space = m_lastBySpace.find(spaceId); space != m_lastBySpace.end()) {
					space->second.erase(object);
					if (space->second.empty()) m_lastBySpace.erase(space);
				}
			}
			m_checkState.erase(found);
			break;
		}
		case StreamItem::Use: CheckUse(item.use); break;
		}
	}
}

void GpuMemoryLedger::CheckUse(const StreamUse& stream) {
	const auto& use = stream.use;
	if (!use.object || use.kind == rhi::MemoryUseKind::DescriptorSlot) return;
	const auto found = m_checkState.find(use.object);
	// Objects with memory of their own, or made before the ledger, share bytes with nothing it knows.
	if (found == m_checkState.end() || !found->second.space || !found->second.size) return;
	auto& state = found->second;
	const uint64_t seq = ++m_checkSeq;
	{
		std::lock_guard lock(m_mutex);
		++m_census.uses;
	}
	const bool first = state.lastSeq == 0;
	const bool barrier = use.kind == rhi::MemoryUseKind::Barrier;
	const bool discards = (use.flags & (rhi::MemoryUseDiscard | rhi::MemoryUseInitializes)) != 0;
	const bool keepsNothing = discards || (use.flags & rhi::MemoryUseNoAccessBefore) != 0;
	auto& spaceUses = m_lastBySpace[state.space];

	// The other occupants of these bytes: the newest use of any, and the newest since this one's last use.
	const RecentUse* newest = nullptr;
	const RecentUse* since = nullptr;
	for (const auto& [object, recent] : spaceUses) {
		if (object == use.object || !Overlaps(recent.offset, recent.size, state.offset, state.size)) continue;
		if (!newest || recent.seq > newest->seq) newest = &recent;
		if (recent.seq > state.lastSeq && (!since || recent.seq > since->seq)) since = &recent;
	}
	const auto describe = [&](const RecentUse* other) {
		std::lock_guard lock(m_mutex);
		std::string text = std::format("{} in list '{}' submission #{} q{} label {}: {}", KindName(use.kind),
			stream.listName < m_listNames.size() ? m_listNames[stream.listName] : std::string(), stream.submission, stream.queue,
			use.label == UINT32_MAX ? -1 : static_cast<int64_t>(use.label), DescribeLocked(use.object));
		text += std::format(" (before {:#x} after {:#x} sync {:#x}->{:#x}{})", use.before, use.after, use.syncBefore, use.syncAfter, discards ? " discards" : "");
		if (other)
			text += std::format(" / other occupant used in submission #{} q{}: {}", other->submission, other->queue, DescribeLocked(other->object));
		return text;
	};
	const auto finding = [&](Check check, const RecentUse* other) {
		auto text = describe(other);
		std::lock_guard lock(m_mutex);
		FindingLocked(check, std::move(text), use.object, other ? other->object : 0);
	};

	if (barrier && newest && use.call && newest->call == use.call && newest->submission == stream.submission && newest->list == stream.list)
		finding(Check::SameCall, newest);
	else if (first && (use.flags & rhi::MemoryUseTexture) && !discards && newest)
		finding(Check::FirstUseUninitialized, newest);
	else if (stream.d3d12 && barrier && (use.flags & rhi::MemoryUseDiscard) && use.syncBefore == kD3D12SyncNone && newest && newest->submission == stream.submission &&
		newest->queue == stream.queue)
		finding(Check::FirstUseUninitialized, newest);
	else if (!first && !keepsNothing && since &&
		(state.content == rhi::ContentLifetime::History || state.content == rhi::ContentLifetime::Persistent || state.content == rhi::ContentLifetime::Static))
		finding(Check::StaleContents, since);
	else if (!first && barrier && !keepsNothing && since)
		finding(Check::Interleave, since);

	state.lastSeq = seq;
	auto& recent = spaceUses[use.object];
	recent.object = use.object;
	recent.offset = state.offset;
	recent.size = state.size;
	recent.seq = seq;
	recent.submission = stream.submission;
	recent.list = stream.list;
	recent.call = use.call;
	recent.queue = stream.queue;
	// A freed object's last use whose bytes this use covers tells the checks nothing this one does not.
	std::erase_if(spaceUses, [&](const auto& entry) {
		const auto& other = entry.second;
		return other.freed && other.offset >= state.offset && other.offset + other.size <= state.offset + state.size;
	});
}

GpuMemoryLedger::Census GpuMemoryLedger::GetCensus() const {
	std::lock_guard lock(m_mutex);
	auto census = m_census;
	census.spaces = m_spaces.size();
	return census;
}

std::string GpuMemoryLedger::BuildReport(const rhi::MemoryReport& report) {
	if (m_settings.level >= 2) Drain();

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
			const HistoryList* list = nullptr;
			if (entry)
				for (const auto& candidate : entry->lists)
					if (candidate.name == (stuck.list ? stuck.list : "")) {
						list = &candidate;
						break;
					}
			stuckJson += std::format("{}{{\"queue\":{},\"seq\":{},\"list\":{},\"began\":{},\"finished\":{},\"started\":{},\"inHistory\":{}", s ? "," : "", q, stuck.seq,
				Quote(stuck.list ? stuck.list : ""), Quote(stuck.began ? stuck.began : ""), Quote(stuck.finished ? stuck.finished : ""), stuck.started ? "true" : "false",
				list ? "true" : "false");
			if (list) {
				stuckJson += std::format(",\"point\":{},\"recording\":{},\"occupants\":[", entry->point, list->recording);
				bool firstOccupant = true;
				for (const auto object : list->bakes) {
					const auto* occupant = FindLocked(object);
					if (!occupant) continue;
					stuckJson += std::format("{}{{\"occupant\":{},\"findings\":{},\"others\":[", firstOccupant ? "" : ",", occupantJson(*occupant), findingsOf(object));
					firstOccupant = false;
					if (occupant->space) {
						if (std::ranges::find(spacesSeen, occupant->space) == spacesSeen.end()) spacesSeen.push_back(occupant->space);
						bool firstOther = true;
						if (const auto space = m_spaces.find(occupant->space); space != m_spaces.end())
							for (const auto other : space->second.occupants) {
								const auto* o = FindLocked(other);
								if (!o || other == object || !Overlaps(o->offset, o->size, occupant->offset, occupant->size)) continue;
								stuckJson += std::format("{}{{\"occupant\":{},\"findings\":{}}}", firstOther ? "" : ",", occupantJson(*o), findingsOf(other));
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
				// The stuck pass's indirect arguments and constants: those under the marker it began, else all of the list's.
				bool any = false;
				for (const auto& readable : list->readable)
					if (stuck.began && *stuck.began && readable.label == stuck.began) any = true;
				for (const auto& readable : list->readable) {
					if (any && readable.label != stuck.began) continue;
					const auto* occupant = FindLocked(readable.use.object);
					Read read;
					read.object = readable.use.object;
					read.generation = occupant ? occupant->generation : 0;
					read.name = occupant ? occupant->name : std::string();
					read.what = KindName(readable.use.kind);
					read.label = readable.label;
					read.request.object = readable.use.object;
					read.request.offset = readable.use.offset;
					const uint64_t cap = readable.use.kind == rhi::MemoryUseKind::IndirectArguments ? 64 * 1024 : 4096;
					read.request.size = (std::min)(readable.use.size ? readable.use.size : 256, cap);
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

		body = std::format("\"why\":{},\"deviceLost\":{},\"level\":{},", Quote(report.why ? report.why : ""), report.deviceLost ? "true" : "false", m_settings.level);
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
			for (const auto object : space.occupants)
				if (const auto* o = FindLocked(object); o && o->state == State::Occupied) ++heldKinds[static_cast<size_t>(o->kind)];
			body += std::format("{}{{\"space\":{},\"size\":{},\"backend\":{},\"heapTier\":{},\"mayHold\":[{}],\"holds\":{},\"ranges\":[", i ? "," : "", Quote(Hex(spacesSeen[i])),
				space.size, Quote(space.backend), space.heapTier, kinds, Array(heldKinds));
			for (size_t r = 0; r < space.ranges.size(); ++r)
				body += std::format("{}{{\"offset\":{},\"size\":{},\"owner\":{}}}", r ? "," : "", space.ranges[r].offset, space.ranges[r].size, Quote(space.ranges[r].owner));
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
					lists += std::format("{}{{\"name\":{},\"recording\":{},\"bakes\":{}}}", lists.empty() ? "" : ",", Quote(list.name), list.recording, list.bakes.size());
				body += std::format("{}{{\"queue\":{},\"seq\":{},\"point\":{},\"event\":{},\"lists\":[{}]}}", firstEntry ? "" : ",", q, entry.seq, entry.point, entry.event, lists);
				firstEntry = false;
			}
		body += "],\"findings\":[";
		for (size_t i = 0; i < m_findings.size(); ++i)
			body += std::format("{}{}", i ? "," : "", Quote(std::string(CheckName(m_findings[i].check)) + ": " + m_findings[i].text));
		auto census = m_census;
		census.spaces = m_spaces.size();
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
	{
		std::lock_guard lock(m_mutex);
		++m_census.reports;
	}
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
