#include "FramePlacement.h"
#include "OpenRenderGraph/Host/HostFramePlacement.h"
#include "OpenRenderGraph/Switches.h"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <string>

#include <format>
#include <spdlog/spdlog.h>

#include "Render/RenderGraph/FrameAliasArena.h"
#include "Render/RenderGraph/PersistentAliasArena.h"

namespace org {

FramePlacementSettings FramePlacementSettings::FromSwitches(bool enabledByDefault) {
	FramePlacementSettings settings{};
	const auto enabled = runtime::SwitchValue("ORG_FRAME_PLACEMENT");
	settings.enabled = enabled && !enabled->empty() ? enabled->front() != '0' : enabledByDefault;
	settings.logLifetimes = runtime::SwitchOn("ORG_FRAME_PLACEMENT_LOG");
	settings.checkUses = settings.logLifetimes;
	return settings;
}

namespace {
double MB(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

const char* MemoryName(PlacementMemory memory) {
	switch (memory) {
	case PlacementMemory::SharedArena: return "shared arena";
	case PlacementMemory::PrivatePools: return "private pools";
	case PlacementMemory::FrameArena: return "frame arena";
	}
	return "?";
}
}  // namespace

FramePlacement::FramePlacement(std::vector<uint32_t> epochOrder, std::shared_ptr<runtime::ITaskService> tasks)
	: m_epochOrder(std::move(epochOrder)), m_tasks(std::move(tasks)) {
	if (!m_tasks) throw std::invalid_argument("FramePlacement requires a task service");
	m_scope = m_tasks->CreateScope("ORG frame placement");
}

FramePlacement::~FramePlacement() {
	{
		std::lock_guard lock(m_mutex);
		m_stopping = true;
	}
	// A queued or delayed step is dropped, a running one finishes: no step runs once this returns.
	m_scope->CancelAndWait();
}

void FramePlacement::Wake() {
	std::lock_guard lock(m_mutex);
	WakeLocked();
}

void FramePlacement::WakeLocked() {
	if (m_stopping || !m_working) return;
	// A step queued or running looks again before it ends.
	if (m_stepping) {
		m_stepAgain = true;
		return;
	}
	m_stepping = true;
	if (!m_tasks->Submit(m_scope, runtime::TaskPriority::Background, "ORG frame placement", [this] { Step(0); })) m_stepping = false;
}

void FramePlacement::SetSettings(Settings settings) {
	std::sort(settings.repeatedEpochs.begin(), settings.repeatedEpochs.end());
	{
		std::lock_guard lock(m_mutex);
		m_settings = std::move(settings);
		m_enabled.store(m_settings.enabled, std::memory_order_release);
		// Disabled: graphs place on their own from their next plan.
		if (!m_settings.enabled) {
			m_current.reset();
			m_building.reset();
			m_emptied.clear();
			KeepBlocksLocked();
		}
		++m_changes;
		++m_reports;
		m_lastChange = std::chrono::steady_clock::now();
		if (!m_summaries.empty()) m_working = true;
		WakeLocked();
	}
}

FramePlacement::Settings FramePlacement::GetSettings() const {
	std::lock_guard lock(m_mutex);
	return m_settings;
}

void FramePlacement::SetFrameArena(std::weak_ptr<FrameAliasArena> arena) {
	std::lock_guard lock(m_mutex);
	m_frameArena = std::move(arena);
}

void FramePlacement::SetFrameEpochs(std::vector<uint32_t> epochs) {
	{
		std::lock_guard lock(m_mutex);
		m_frameEpochs = std::move(epochs);
		++m_changes;
		++m_reports;
		m_lastChange = std::chrono::steady_clock::now();
		WakeLocked();
	}
}

bool FramePlacement::SummariesCompleteLocked() const {
	const auto& epochs = m_frameEpochs.empty() ? m_epochOrder : m_frameEpochs;
	return std::ranges::all_of(epochs, [&](uint32_t epoch) { return m_summaries.contains(epoch); });
}

FramePlacementInputs FramePlacement::InputsLocked(std::vector<std::shared_ptr<const PlacementSummary>>& summaries) const {
	FramePlacementInputs inputs;
	inputs.epochOrder = m_epochOrder;
	inputs.repeatedEpochs = m_settings.repeatedEpochs;
	inputs.beamSearch = m_settings.beamSearch;
	inputs.previous = m_current;
	inputs.emptied = m_emptied;
	summaries.clear();
	for (const auto& [epoch, summary] : m_summaries) summaries.push_back(summary);
	inputs.summaries = summaries;
	// The versioned resources in use now, with a use that has their current size.
	std::map<uint64_t, const PlacementUse*> inUse;
	for (const auto& summary : summaries)
		for (const auto& use : summary->uses)
			if (use.versioned) inUse.emplace(use.objectId, &use);
	for (auto& summary : inputs.summaries) {
		std::shared_ptr<PlacementSummary> with;
		for (auto it = m_versionedUses.lower_bound({summary->epoch, 0}); it != m_versionedUses.end() && it->first.first == summary->epoch; ++it) {
			const auto now = inUse.find(it->first.second);
			if (now == inUse.end() || std::ranges::any_of(summary->uses, [&](const auto& use) { return use.objectId == it->first.second; })) continue;
			if (!with) with = std::make_shared<PlacementSummary>(*summary);
			auto use = it->second;
			use.size = now->second->size;
			use.alignment = now->second->alignment;
			use.memoryClass = now->second->memoryClass;
			use.backendMask = now->second->backendMask;
			const uint32_t lastRank = with->rankCount ? with->rankCount - 1 : 0;
			use.firstRank = (std::min)(use.firstRank, lastRank);
			use.lastRank = (std::min)(use.lastRank, lastRank);
			with->uses.push_back(std::move(use));
		}
		if (!with) continue;
		with->Finish();
		summary = std::move(with);
	}
	return inputs;
}

void FramePlacement::Publish(PlacementSummary summary) {
	auto published = std::make_shared<const PlacementSummary>(std::move(summary));
	std::lock_guard lock(m_mutex);
	auto& kept = m_summaries[published->epoch];
	const bool changed = !kept || kept->hash != published->hash;
	// The same uses give the same placement. The new summary is kept for its pooled bytes alone.
	kept = std::move(published);
	if (!changed) return;
	for (const auto& use : kept->uses)
		if (use.versioned && use.objectId) m_versionedUses[{kept->epoch, use.objectId}] = use;
	++m_changes;
	++m_reports;
	m_lastChange = std::chrono::steady_clock::now();
	m_working = true;
	WakeLocked();
}

std::shared_ptr<const FramePlacementVersion> FramePlacement::Current() const {
	std::lock_guard lock(m_mutex);
	return m_current;
}

std::shared_ptr<const FramePlacementVersion> FramePlacement::Proposed() const {
	std::lock_guard lock(m_mutex);
	if (!m_settings.enabled || !m_latest || m_latest == m_current) return nullptr;
	// Computed from a layout adopted before the current one: what it leaves in place may be elsewhere. The next one is on its way.
	if (m_latest->BaseId() != (m_current ? m_current->Id() : 0)) return nullptr;
	// Nothing to place, or the same places: not worth a build.
	if (m_current ? m_latest->PlacementHash() == m_current->PlacementHash() : m_latest->Blocks().empty()) return nullptr;
	return m_latest;
}

void FramePlacement::Adopt(std::shared_ptr<const FramePlacementVersion> version) {
	std::lock_guard lock(m_mutex);
	if (!m_settings.enabled || !version || version == m_current) return;
	const auto before = m_current ? m_current->Bytes() : 0;
	const bool compacts = !version->Emptied().empty();
	m_current = std::move(version);
	m_building.reset();
	m_emptied.clear();
	m_lastAdoption = std::chrono::steady_clock::now();
	m_reportsAtAdoption = m_reports;
	KeepBlocksLocked();
	spdlog::info("Frame placement {}: adopted{} (layout change {}): {:.2f} MB in {} blocks, {:.2f} MB before", m_current->Id(),
		compacts ? " to close gaps" : "", ++m_adoptions, MB(m_current->Bytes()), m_current->Blocks().size(), MB(before));
	// A layout computed meanwhile started from the one before.
	if (m_latest != m_current) ++m_changes;
	WakeLocked();
}

void FramePlacement::SetBuilding(std::shared_ptr<const FramePlacementVersion> version) {
	std::lock_guard lock(m_mutex);
	m_building = std::move(version);
	KeepBlocksLocked();
}

void FramePlacement::SetMemoryShort(bool isShort) {
	std::lock_guard lock(m_mutex);
	if (m_memoryShort == isShort) return;
	m_memoryShort = isShort;
	m_compactChecked = UINT64_MAX;
	WakeLocked();
}

void FramePlacement::KeepBlocksLocked() {
	std::vector<uint64_t> kept;
	if (m_settings.enabled)
		for (const auto& version : {m_current, m_latest, m_building})
			if (version)
				for (const auto& block : version->Blocks()) kept.push_back(block.poolID);
	m_memory->Keep(kept);
}

std::shared_ptr<const FramePlacementVersion> FramePlacement::Latest() const {
	std::lock_guard lock(m_mutex);
	return m_latest;
}

std::vector<std::shared_ptr<const PlacementSummary>> FramePlacement::Summaries() const {
	std::lock_guard lock(m_mutex);
	std::vector<std::shared_ptr<const PlacementSummary>> out;
	out.reserve(m_summaries.size());
	for (const auto& [epoch, summary] : m_summaries) out.push_back(summary);
	return out;
}

void FramePlacement::Log(bool detailed) const {
	const auto latest = Latest();
	if (!latest) {
		spdlog::info("Frame placement: nothing computed yet ({} usage summaries)", Summaries().size());
		return;
	}
	LogVersion(*latest, Summaries(), detailed);
}

bool FramePlacement::MemoryLogDue() {
	std::lock_guard lock(m_mutex);
	if (!m_settings.logLifetimes || m_settings.memoryLogPeriod.count() <= 0) return false;
	const auto now = std::chrono::steady_clock::now();
	// The first call starts the first period.
	if (m_nextMemoryLog == std::chrono::steady_clock::time_point{}) {
		m_nextMemoryLog = now + m_settings.memoryLogPeriod;
		return false;
	}
	if (now < m_nextMemoryLog) return false;
	m_nextMemoryLog = now + m_settings.memoryLogPeriod;
	return true;
}

void FramePlacement::LogMemory(PersistentAliasArena* pools, const std::string& graphs) const {
	std::shared_ptr<FrameAliasArena> arena;
	std::shared_ptr<const FramePlacementVersion> current;
	{
		std::lock_guard lock(m_mutex);
		arena = m_frameArena.lock();
		current = m_current;
	}
	// The resources still placed from a frame placement, by heap generation.
	struct Holders {
		size_t count = 0;
		uint64_t bytes = 0;
		std::map<uint32_t, size_t> byEpoch;
		std::vector<std::string> names;
	};
	std::map<const AliasHeapGeneration*, Holders> holders;
	for (const auto& resident : FramePlacedResidents()) {
		auto& held = holders[resident.heap];
		++held.count;
		held.bytes += resident.size;
		++held.byEpoch[resident.epoch];
		if (held.names.size() < 4) held.names.push_back(resident.name);
	}
	const auto heaps = m_memory->Heaps();
	uint64_t currentBytes = 0, replacedBytes = 0;
	for (const auto& heap : heaps) (heap.current ? currentBytes : replacedBytes) += heap.capacity;
	uint64_t arenaBytes = 0, arenaReserved = 0;
	size_t arenaBlocks = 0, arenaRanges = 0;
	if (arena) {
		for (const auto& block : arena->Blocks()) {
			++arenaBlocks;
			arenaBytes += block.capacity;
			// Ranges whose spans do not overlap share bytes, so the bytes in use are the highest range end, not the sum.
			uint64_t end = 0;
			for (const auto& range : block.ranges) {
				++arenaRanges;
				end = (std::max)(end, range.end);
			}
			arenaReserved += end;
		}
	}
	uint64_t poolBytes = 0, poolRequired = 0;
	size_t poolCount = 0, poolsStale = 0;
	std::string poolList;
	if (pools) {
		auto& locked = *pools;
		std::lock_guard lock(locked.mutex);
		for (const auto& [poolID, pool] : locked.pools) {
			++poolCount;
			poolBytes += pool.capacityBytes;
			const auto required = PersistentAliasArena::Required(pool);
			poolRequired += required;
			poolList += (poolList.empty() ? "" : "; ") + std::format("{:#x} class {} {:.2f}/{:.2f} MB gen {} graphs {}{}", poolID, pool.resourceClass,
				MB(required), MB(pool.capacityBytes), pool.generation, pool.required.size(), pool.idleSinceFrame ? " idle" : "");
		}
		poolsStale = locked.stale.size();
	}
	spdlog::info("Frame placement memory: placement heaps {:.2f} MB kept + {:.2f} MB let go and still placed in ({} blocks); frame arena "
				 "{:.2f} MB in {} blocks, {:.2f} MB of it reserved by {} ranges; shared arena pools {:.2f} MB in {} pools, {:.2f} MB required, "
				 "{} graphs with placements in replaced pool generations; current version {}{}{}",
		MB(currentBytes), MB(replacedBytes), heaps.size(), MB(arenaBytes), arenaBlocks, MB(arenaReserved), arenaRanges, MB(poolBytes), poolCount,
		MB(poolRequired), poolsStale, current ? current->Id() : 0, graphs.empty() ? "" : "; graphs: ", graphs);
	for (const auto& heap : heaps) {
		const auto found = holders.find(heap.identity);
		std::string held = "no resources";
		if (found != holders.end()) {
			std::string epochs;
			for (const auto& [epoch, count] : found->second.byEpoch) epochs += (epochs.empty() ? "" : ",") + std::format("{}x{}", epoch, count);
			std::string names;
			for (const auto& name : found->second.names) names += (names.empty() ? "'" : ", '") + name + "'";
			held = std::format("{} resources {:.2f} MB (by placing epoch {}: {}{})", found->second.count, MB(found->second.bytes), epochs, names,
				found->second.count > found->second.names.size() ? ", ..." : "");
		}
		spdlog::info("Frame placement memory: block {:#x} class {} backends {:#x} {}: {:.2f} MB; held by {} (references {})", heap.poolID,
			heap.memoryClass, heap.backendMask, heap.current ? "kept" : "let go", MB(heap.capacity), held, heap.references);
	}
	if (!poolList.empty()) spdlog::info("Frame placement memory: shared arena pools: {}", poolList);
}

std::optional<std::chrono::steady_clock::time_point> FramePlacement::CompactionDueLocked() const {
	// A layout on its way moves things already, and the next one starts from it.
	if (!m_settings.enabled || !m_current || m_settings.compactAfter.count() <= 0 || m_compactChecked == m_changes || !m_latest
		|| m_latest->PlacementHash() != m_current->PlacementHash() || m_building) return std::nullopt;
	const bool gaps = m_memoryShort ? m_latest->Bytes() > m_latest->FreshBytes() : m_latest->Fragmented();
	if (!gaps) return std::nullopt;
	return m_memoryShort ? m_lastAdoption + m_settings.rest : (std::max)(m_lastChange, m_lastAdoption) + m_settings.compactAfter;
}

void FramePlacement::Step(uint64_t timer) {
	std::unique_lock lock(m_mutex);
	if (timer) {
		// A timer a later wake replaced, or one that finds a step already queued: that step looks.
		if (timer != m_timer || m_stopping) return;
		m_timer = 0;
		if (m_stepping) {
			m_stepAgain = true;
			return;
		}
		m_stepping = true;
	}
	for (;;) {
		m_stepAgain = false;
		const auto due = RunLocked(lock);
		if (m_stopping) break;
		if (m_stepAgain) continue;
		if (due) {
			// The wait, as a delayed step. A wake before it starts a step of its own.
			const auto delay = (std::max)(*due - std::chrono::steady_clock::now(), std::chrono::steady_clock::duration::zero());
			const auto id = m_timer = ++m_timerSerial;
			if (!m_tasks->ScheduleAfter(m_scope, delay, runtime::TaskPriority::Background, "ORG frame placement", [this, id] { Step(id); })) m_timer = 0;
		}
		break;
	}
	m_stepping = false;
}

std::optional<std::chrono::steady_clock::time_point> FramePlacement::RunLocked(std::unique_lock<std::mutex>& lock) {
	while (!m_stopping) {
		if (m_changes == m_computed) {
			// Quiet. Gaps the layouts left are closed by emptying a block, one at a time.
			const auto compactDue = CompactionDueLocked();
			if (!compactDue) return std::nullopt;
			if (std::chrono::steady_clock::now() < *compactDue) return compactDue;
			std::vector<std::shared_ptr<const PlacementSummary>> summaries;
			auto inputs = InputsLocked(summaries);
			const auto changes = m_changes;
			const auto base = m_current;
			const uint64_t least = m_memoryShort ? uint64_t{1} << 20 : uint64_t{4} << 20;
			const auto id = m_nextId++;
			lock.unlock();
			std::shared_ptr<FramePlacementVersion> compacted;
			try {
				compacted = FramePlacementVersion::Compact(std::move(inputs), id, least);
				if (compacted) compacted->SetMemory(m_memory);
			} catch (const std::exception& error) {
				spdlog::error("Frame placement: the computation to close gaps failed: {}", error.what());
			}
			lock.lock();
			if (m_changes != changes || m_current != base) continue;
			if (!compacted) {
				m_compactChecked = changes;
				continue;
			}
			m_emptied = compacted->Emptied();
			m_latest = std::move(compacted);
			KeepBlocksLocked();
			spdlog::info("Frame placement {}: proposed to close gaps: {:.2f} MB in {} blocks, {:.2f} MB in {} now", m_latest->Id(), MB(m_latest->Bytes()),
				m_latest->Blocks().size(), MB(base->Bytes()), base->Blocks().size());
			continue;
		}
		// Wait until the summaries have been quiet for the settle time, so a burst of builds gives one computation.
		// A layout change is never urgent, so one follows another only after a rest, with all that changed meanwhile.
		auto due = m_lastChange + m_settings.settle;
		if (m_current) due = (std::max)(due, m_lastAdoption + m_settings.rest);
		if (std::chrono::steady_clock::now() < due) return due;
		// The first version waits a bounded time for a summary of every frame epoch (SetFrameEpochs). An epoch that reports
		// later gets a new version.
		if (!m_current && !m_latest && !SummariesCompleteLocked()) {
			if (m_summaries.empty()) {
				m_computed = m_changes;
				continue;
			}
			const auto latest = m_lastChange + (std::max)(m_settings.settle, m_settings.missingEpochs);
			if (std::chrono::steady_clock::now() < latest) return latest;
			if (!m_latest) {
				std::string missing;
				for (const auto epoch : m_frameEpochs.empty() ? m_epochOrder : m_frameEpochs)
					if (!m_summaries.contains(epoch)) missing += (missing.empty() ? "" : ",") + std::to_string(epoch);
				spdlog::info("Frame placement: the first version is made without epochs {}, which have reported no plan", missing);
			}
		}
		std::vector<std::shared_ptr<const PlacementSummary>> summaries;
		const auto inputs = InputsLocked(summaries);
		const auto changes = m_changes;
		const auto base = m_current;
		const bool onlyOlderReports = base && m_reports == m_reportsAtAdoption;
		const bool detailed = m_settings.logLifetimes;
		const auto id = m_nextId++;
		lock.unlock();
		std::shared_ptr<const FramePlacementVersion> version;
		try {
			auto computed = FramePlacementVersion::Compute(inputs, id);
			if (computed) {
				computed->SetMemory(m_memory);
				computed->SetOnlyOlderReports(onlyOlderReports);
			}
			version = std::move(computed);
		} catch (const std::exception& error) {
			spdlog::error("Frame placement: the computation failed: {}", error.what());
		}
		lock.lock();
		m_computed = changes;
		if (!version) continue;
		// A layout was adopted meanwhile: this one started from the one before.
		if (m_current != base) {
			++m_changes;
			continue;
		}
		// An unchanged layout keeps the version already proposed, so graphs built for it stand.
		const bool newLayout = !m_latest || m_latest->LayoutHash() != version->LayoutHash();
		const bool newPlaces = !m_latest || m_latest->PlacementHash() != version->PlacementHash();
		if (newLayout || m_latest->BaseId() != version->BaseId()) {
			m_latest = version;
			KeepBlocksLocked();
		}
		if (!newLayout) continue;
		const auto toLog = m_latest;
		lock.unlock();
		LogVersion(*toLog, summaries, detailed);
		if (newPlaces) LogPeaks(*toLog, summaries);
		lock.lock();
	}
	return std::nullopt;
}

// What sets the size of the frame's working memory: for each memory class the pass at which most of it is in use, and what lives there.
void FramePlacement::LogPeaks(const FramePlacementVersion& version, const std::vector<std::shared_ptr<const PlacementSummary>>& summaries) {
	static constexpr std::array<const char*, 4> kClasses{"", "buffers", "targets", "textures"};
	static constexpr uint64_t kNamed = uint64_t{1} << 20;  // smaller ones are only counted
	for (uint8_t memoryClass = 1; memoryClass < kClasses.size(); ++memoryClass) {
		const auto peak = version.PeakOfClass(memoryClass);
		if (peak.entries.empty()) continue;
		std::string where = "?";
		for (const auto& slot : version.Slots()) {
			if (peak.position < slot.base || peak.position >= slot.base + slot.rankCount) continue;
			const auto rank = peak.position - slot.base;
			const auto summary = std::ranges::find(summaries, slot.epoch, [](const auto& s) { return s->epoch; });
			where = std::format("epoch {} step {} of {} '{}'", slot.epoch, rank, slot.rankCount,
				summary != summaries.end() && rank < (*summary)->passNames.size() ? (*summary)->passNames[rank] : std::string{});
		}
		std::string members;
		uint64_t restBytes = 0;
		size_t rest = 0;
		for (const auto index : peak.entries) {
			const auto& entry = version.Entries()[index];
			if (entry.size >= kNamed) members += std::format("{}'{}' {:.2f}", members.empty() ? "" : ", ", entry.name, MB(entry.size));
			else ++rest, restBytes += entry.size;
		}
		spdlog::info("Frame placement {} peak of {}: {:.2f} MB in use of {:.2f} MB at {}, {} resources: {}{} smaller ones {:.2f}", version.Id(),
			kClasses[memoryClass], MB(peak.bytes), MB(version.BytesOfClass(memoryClass)), where, peak.entries.size(), members.empty() ? "" : members + ", ", rest,
			MB(restBytes));
	}
}

void FramePlacement::LogVersion(const FramePlacementVersion& version, const std::vector<std::shared_ptr<const PlacementSummary>>& summaries,
	bool detailed) const {
	std::shared_ptr<FrameAliasArena> arena;
	{
		std::lock_guard lock(m_mutex);
		arena = m_frameArena.lock();
	}
	// Today's own pools. Epochs in the shared arena pack from offset 0 of the same pools, so the arena needs the largest epoch
	// of each memory class. Private pools add up. The frame arena's blocks are read as they are now.
	std::array<uint64_t, 4> sharedByClass{};
	uint64_t privateBytes = 0, frameArenaPlanned = 0, framePlaced = 0;
	for (const auto& summary : summaries) {
		framePlaced += summary->framePlacedBytes;
		switch (summary->memory) {
		case PlacementMemory::SharedArena:
			for (size_t c = 0; c < sharedByClass.size(); ++c) sharedByClass[c] = (std::max)(sharedByClass[c], summary->pooledBytesByClass[c]);
			break;
		case PlacementMemory::PrivatePools: privateBytes += summary->pooledBytes; break;
		case PlacementMemory::FrameArena: frameArenaPlanned += summary->pooledBytes; break;
		}
	}
	uint64_t sharedBytes = 0;
	for (const auto bytes : sharedByClass) sharedBytes += bytes;
	const uint64_t arenaBytes = arena ? arena->Bytes() : 0;
	size_t placed = 0, placedMulti = 0, previousFrame = 0, gated = 0, other = 0;
	uint64_t placedBytes = 0;
	for (const auto& entry : version.Entries()) {
		if (entry.placed) {
			++placed;
			placedBytes += entry.size;
			if (entry.MultiEpoch()) ++placedMulti;
		} else if (entry.reason.starts_with("previous-frame read")) ++previousFrame;
		else if (entry.reason.find("may not write") != std::string::npos) ++gated;
		else ++other;
	}
	spdlog::info("Frame placement {}: {} epochs, {} candidates: {} placed ({} used by several epochs), {} previous-frame reads, {} with a "
				 "first writer that may not write, {} not eligible. Whole-frame packing needs {:.2f} MB in {} blocks (buffers {:.2f}, "
				 "targets {:.2f}, textures {:.2f}; {:.2f} packed afresh) for {:.2f} MB of resources. Today's own pools: shared arena {:.2f} MB (the largest "
				 "epoch per class), private pools {:.2f} MB, frame arena {:.2f} MB of blocks ({:.2f} MB planned by its epochs); placed from "
				 "a frame placement now {:.2f} MB",
		version.Id(), version.Slots().size(), version.Entries().size(), placed, placedMulti, previousFrame, gated, other, MB(version.Bytes()),
		version.Blocks().size(), MB(version.BytesOfClass(1)), MB(version.BytesOfClass(2)), MB(version.BytesOfClass(3)), MB(version.FreshBytes()), MB(placedBytes),
		MB(sharedBytes), MB(privateBytes), MB(arenaBytes), MB(frameArenaPlanned), MB(framePlaced));
	// Resources several epochs use whose first use in frame order reads: either they hold content across frames, or an epoch
	// reads before the frame writes them. Always worth a line.
	for (const auto& entry : version.Entries()) {
		if (!entry.MultiEpoch() || !entry.reason.starts_with("previous-frame read")) continue;
		std::string epochs;
		for (const auto& use : entry.uses) epochs += (epochs.empty() ? "" : ",") + std::to_string(use.epoch);
		spdlog::info("Frame placement {} finding: '{}' (epochs {}) {}", version.Id(), entry.name, epochs, entry.reason);
	}
	if (!detailed) return;
	for (const auto& slot : version.Slots())
		spdlog::info("Frame placement {} slot: epoch {} at {} ranks={}{} memory={}", version.Id(), slot.epoch, slot.base, slot.rankCount,
			slot.repeated ? " repeated" : "", MemoryName(slot.memory));
	for (const auto& entry : version.Entries()) {
		std::string uses;
		for (const auto& use : entry.uses)
			uses += (uses.empty() ? "" : " ") + std::to_string(use.epoch) + ":" + std::to_string(use.firstRank) + "-" + std::to_string(use.lastRank)
				+ (use.firstUseWrites ? "w" : "r");
		if (entry.placed) {
			const auto& block = version.Blocks()[entry.block];
			spdlog::info("Frame placement {} resource '{}': uses {} frame {}-{} bytes={} block {:#x} [{}, {}){}", version.Id(), entry.name, uses,
				entry.frameFirst, entry.frameLast, entry.size, block.poolID, entry.offset, entry.offset + entry.size,
				entry.acrossRuns ? " across runs" : "");
		} else {
			spdlog::info("Frame placement {} resource '{}': uses {} frame {}-{} bytes={} not placed: {}", version.Id(), entry.name, uses,
				entry.frameFirst, entry.frameLast, entry.size, entry.reason);
		}
	}
}

}  // namespace org
