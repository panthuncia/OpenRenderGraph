#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <atomic>
#include <mutex>
#include <optional>
#include <vector>

#include "Render/RenderGraph/FramePlacement.h"
#include "Render/Runtime/ITaskService.h"

namespace org {

class FrameAliasArena;
class PersistentAliasArena;

/**
 * @brief GraphHost's frame-wide placement of transients.
 *
 * Each epoch graph's alias plan publishes a usage summary (Publish). This keeps the latest summary of each epoch. A task on
 * the runtime's task service computes a frame placement (FramePlacementVersion) from them once they have been quiet for a
 * while, so a burst of builds gives one computation. One step runs at a time; a wait is a delayed step, and a change wakes a
 * step at once. Each new layout is logged with what it would need against today's pools.
 *
 * A layout that moves something is proposed (Proposed) and changes nothing by itself. The application builds the graphs it
 * changes and adopts it (Adopt) with all of them, so no frame mixes two layouts. Until the first one is adopted graphs place on
 * their own. The first one waits for a summary of every frame epoch (SetFrameEpochs), but only for a bounded time.
 *
 * A layout starts from the one in use and leaves gaps. Once the layouts have been quiet for Settings::compactAfter and the gaps
 * are worth it, one that empties a block is proposed, like any other.
 *
 * Any thread.
 */
class FramePlacement {
public:
	struct Settings {
		bool enabled = false;
		std::vector<uint32_t> repeatedEpochs;
		bool beamSearch = false;
		bool logLifetimes = false;
		std::chrono::milliseconds settle{250};
		std::chrono::milliseconds missingEpochs{3000};
		// The least time from one adoption to the next layout.
		std::chrono::milliseconds rest{2000};
		// The period of the memory breakdown (LogMemory) while logLifetimes is set. Zero: never.
		std::chrono::seconds memoryLogPeriod{10};
		// How long the summaries and layouts stay quiet before a block is emptied to close gaps. Zero: never.
		std::chrono::milliseconds compactAfter{5000};
	};

	FramePlacement(std::vector<uint32_t> epochOrder, std::shared_ptr<runtime::ITaskService> tasks);
	// Drops a queued step and waits for a running one. Not on the task service's own threads.
	~FramePlacement();
	FramePlacement(const FramePlacement&) = delete;
	FramePlacement& operator=(const FramePlacement&) = delete;

	void SetSettings(Settings settings);
	Settings GetSettings() const;
	/** @brief The frame alias arena, for its bytes in the diagnostic. */
	void SetFrameArena(std::weak_ptr<FrameAliasArena> arena);
	/** @brief The epochs the first version waits for (Settings::missingEpochs). Empty: the epoch order. */
	void SetFrameEpochs(std::vector<uint32_t> epochs);
	/** @brief An epoch graph's latest summary. The first one that changes something starts the steps. */
	void Publish(PlacementSummary summary);
	/** @brief The version graphs place from: null while disabled or before the first one. */
	std::shared_ptr<const FramePlacementVersion> Current() const;
	/** @brief The latest layout, when it has something in another place than the current one. Null otherwise. */
	std::shared_ptr<const FramePlacementVersion> Proposed() const;
	/** @brief Makes a proposed layout the current one. The next proposals start from it. */
	void Adopt(std::shared_ptr<const FramePlacementVersion> version);
	/** @brief The layout graphs are being built for, or null: its blocks keep their memory meanwhile. */
	void SetBuilding(std::shared_ptr<const FramePlacementVersion> version);
	/** @brief Whether video memory is short: gaps of any size are closed then, without waiting for quiet. */
	void SetMemoryShort(bool isShort);
	/** @brief Settings::enabled. Lock-free, for each graph preparation. True before the first version too. */
	bool Enabled() const noexcept { return m_enabled.load(std::memory_order_acquire); }
	/** @brief The block memory's heaps (FramePlacementMemory::Heaps). */
	std::vector<FramePlacementMemory::HeapInfo> Heaps() const { return m_memory->Heaps(); }
	/** @brief The last layout computed, enabled or not. Null before the first one. */
	std::shared_ptr<const FramePlacementVersion> Latest() const;
	/** @brief The latest summary of each epoch, in ascending epoch order. */
	std::vector<std::shared_ptr<const PlacementSummary>> Summaries() const;
	/** @brief Logs the latest layout against today's pools. detailed: one line per resource too. */
	void Log(bool detailed) const;
	/** @brief Whether the memory breakdown is due (Settings::memoryLogPeriod while logLifetimes is set). Starts the next period. */
	bool MemoryLogDue();
	/**
	 * @brief Logs where alias memory goes now:
	 * - the memory of each frame placement block, kept or only still placed in: its class, its bytes, and what holds it (the resources still placed in it, by epoch, and its reference count),
	 * - the frame alias arena's blocks against the bytes reserved in them,
	 * - the shared arena's pools (pools may be null),
	 * - graphs, the line the host gives (which version each graph placed from).
	 */
	void LogMemory(PersistentAliasArena* pools, const std::string& graphs) const;

private:
	// A step at once, unless one is queued or running (that one looks again).
	void Wake();
	void WakeLocked();
	// One step: what changed since the last, computed until the next wait, which it schedules. timer: the delayed step's id, 0
	// for one a wake queued.
	void Step(uint64_t timer);
	// Under m_mutex (unlocked while a version is computed): the work due now. Returns when the next is due, none when nothing
	// is.
	std::optional<std::chrono::steady_clock::time_point> RunLocked(std::unique_lock<std::mutex>& lock);
	// Under m_mutex: whether every frame epoch has a summary.
	bool SummariesCompleteLocked() const;
	// Under m_mutex: the inputs of a computation from the latest summaries, which summaries receives.
	FramePlacementInputs InputsLocked(std::vector<std::shared_ptr<const PlacementSummary>>& summaries) const;
	// Under m_mutex: when gaps are closed next, if there is a reason to.
	std::optional<std::chrono::steady_clock::time_point> CompactionDueLocked() const;
	// Under m_mutex: the blocks of the current layout, the latest and the one graphs are built for keep their memory.
	void KeepBlocksLocked();
	void LogVersion(const FramePlacementVersion& version, const std::vector<std::shared_ptr<const PlacementSummary>>& summaries,
		bool detailed) const;
	static void LogPeaks(const FramePlacementVersion& version, const std::vector<std::shared_ptr<const PlacementSummary>>& summaries);

	const std::vector<uint32_t> m_epochOrder;
	mutable std::mutex m_mutex;
	Settings m_settings;
	std::weak_ptr<FrameAliasArena> m_frameArena;
	std::map<uint32_t, std::shared_ptr<const PlacementSummary>> m_summaries;
	// Each epoch's last use of a versioned resource, by epoch and identity. One its latest build no longer has still counts in a
	// layout: a place that another location or setting makes wrong again would be taken away while the frames run.
	std::map<std::pair<uint32_t, uint64_t>, PlacementUse> m_versionedUses;
	uint64_t m_changes = 0;    // summary or setting changes so far
	uint64_t m_computed = 0;   // the changes the last computation saw
	uint64_t m_reports = 0;    // of the changes, those that came from outside: summaries and settings
	uint64_t m_reportsAtAdoption = 0;  // m_reports when the current version was adopted
	std::chrono::steady_clock::time_point m_lastChange{};
	std::chrono::steady_clock::time_point m_lastAdoption{};  // when the current version was adopted
	std::vector<uint32_t> m_frameEpochs;                    // SetFrameEpochs
	uint64_t m_adoptions = 0;
	bool m_memoryShort = false;                             // SetMemoryShort
	std::shared_ptr<const FramePlacementVersion> m_building;  // SetBuilding
	// The blocks of the current layout that the proposed one empties. A layout computed meanwhile empties them too.
	std::vector<uint64_t> m_emptied;
	uint64_t m_compactChecked = UINT64_MAX;                 // the changes the last compaction that found nothing to gain saw
	uint64_t m_nextId = 1;
	std::shared_ptr<const FramePlacementVersion> m_latest, m_current;
	// Block memory every version shares (FramePlacementMemory).
	const std::shared_ptr<FramePlacementMemory> m_memory = std::make_shared<FramePlacementMemory>();
	std::atomic<bool> m_enabled{false};    // m_settings.enabled
	std::chrono::steady_clock::time_point m_nextMemoryLog{};  // MemoryLogDue, under m_mutex
	const std::shared_ptr<runtime::ITaskService> m_tasks;
	std::shared_ptr<runtime::ITaskScope> m_scope;
	// Under m_mutex.
	bool m_stopping = false;
	bool m_working = false;    // a summary arrived: steps may run
	bool m_stepping = false;   // a step is queued or running
	bool m_stepAgain = false;  // a wake came while it was
	uint64_t m_timer = 0;      // the delayed step that stands, 0 for none
	uint64_t m_timerSerial = 0;
};

}  // namespace org
