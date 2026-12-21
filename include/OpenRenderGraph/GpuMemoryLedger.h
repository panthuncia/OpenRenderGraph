#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <rhi.h>
#include <rhi_allocator.h>

namespace org {

/**
 * One table of who holds which GPU bytes, and until which submission. It is fed by BasicRHI's memory tap (rhi::MemoryTap): every
 * placed resource, every heap, every allocator range, and per submission each list's bake set. Owners in ORG add what the tap
 * cannot know: which owner a range belongs to (NoteOwner).
 *
 * It observes only: no allocation or free asks it. It answers "who else may hold these bytes, and until when" for its checks
 * and for the hang and device-loss report.
 *
 * Levels (ORG_GPU_LEDGER):
 * - 0: off.
 * - 1 (default): the table, the per-queue first and last use of every occupant (stamped at each submission from the lists' bake
 *   sets), the history ring and the report.
 * - 2: also the use stream and the checks, run on a thread of their own in submission order. Each finding logs a [GPULEDGER] line.
 *
 * The checks:
 * - CreatedInFlight: a resource placed over bytes whose previous occupant's last use the GPU has not finished.
 * - SameCall: two occupants of the same bytes in one barrier call.
 * - FirstUseUninitialized: the first use of a new texture occupant is not a discard over bytes another occupant used; or (D3D12)
 *   a discard with no before-sync while the previous occupant runs in the same submission.
 * - StaleContents: an occupant whose contents last across frames (History, Persistent, Static) is read after another occupant
 *   used its bytes.
 * - Interleave: any occupant that keeps its contents through a barrier while another occupant used its bytes since its last use.
 * - FreedInFlight: a resource, heap or allocator range freed while the GPU may still use it.
 * - StaleBake: a submitted list touches a resource that was freed since it was recorded.
 *
 * With ORG_GPU_LEDGER_FATAL=1 a finding ends the process after the report. With ORG_GPU_LEDGER_STRICT_CREATE=1 a CreatedInFlight
 * finding does, whatever ORG_GPU_LEDGER_FATAL says.
 *
 * Threads: the tap calls come from the threads that create, free and submit; they take the table's lock briefly. The checks and
 * their logging run on the checker thread. Reports run on the reporting thread.
 */
class GpuMemoryLedger final : public rhi::MemoryTap {
public:
	enum class Check : uint8_t { CreatedInFlight, SameCall, FirstUseUninitialized, StaleContents, Interleave, FreedInFlight, StaleBake, Count };
	static constexpr size_t kChecks = static_cast<size_t>(Check::Count);
	static const char* CheckName(Check check) noexcept;

	struct Settings {
		uint8_t level = 1;             // ORG_GPU_LEDGER
		bool fatal = false;            // ORG_GPU_LEDGER_FATAL
		uint32_t history = 64;         // ORG_GPU_LEDGER_HISTORY: submissions kept per queue
		bool strictCreate = false;     // ORG_GPU_LEDGER_STRICT_CREATE
		bool checkerThread = true;     // false: the checks run when Drain is called (tests)
	};
	// The switches' settings (ORG's switch source).
	static Settings SettingsFromSwitches();

	/**
	 * @brief Makes the process's ledger from the switches and sets it as BasicRHI's memory tap. Call before the device makes
	 * resources: what was made before is unknown to it. Null when ORG_GPU_LEDGER=0. A second call returns the first ledger.
	 */
	static GpuMemoryLedger* Install();
	// The process's ledger, or null.
	static GpuMemoryLedger* Get() noexcept;
	// Where reports are written (GpuLedger-<n>.json). The host's log folder, so a capture carries them. Any thread.
	static void SetReportDirectory(std::filesystem::path directory);

	explicit GpuMemoryLedger(Settings settings);
	~GpuMemoryLedger() override;
	GpuMemoryLedger(const GpuMemoryLedger&) = delete;
	GpuMemoryLedger& operator=(const GpuMemoryLedger&) = delete;

	const Settings& GetSettings() const noexcept { return m_settings; }

	/**
	 * @brief An owner's name for a range of a space (an allocator heap): "FramePlacement block 0x..", "AliasPool ..". The report
	 * and the census name it. space is rhi::MemorySpaceId of the allocation's heap. Any thread.
	 */
	void NoteOwner(uint64_t space, uint64_t offset, uint64_t size, std::string_view owner);
	// The owner of a range goes (its allocation was given back).
	void ForgetOwner(uint64_t space, uint64_t offset);
	// NoteOwner for an allocator allocation, on the process's ledger, if any.
	static void NoteAllocationOwner(rhi::ma::Allocation* allocation, std::string_view owner);

	// What the table holds, for a census. Any thread.
	struct Census {
		uint64_t spaces = 0, occupants = 0, occupantBytes = 0;
		uint64_t ranges = 0, rangeBytes = 0;     // allocator ranges
		uint64_t freedTracked = 0;               // freed occupants kept for the checks
		uint64_t submissions = 0, stamps = 0;
		uint64_t staleBakes = 0;                 // bakes of a freed resource, at any level
		// CreatedInFlight resources at their first use: on the one queue the previous occupant was still in flight on (the queue
		// orders the two), or on another queue or with the previous occupant in flight on several.
		uint64_t createsOrdered = 0, createsCrossQueue = 0;
		std::array<uint64_t, kChecks> findings{};
		uint64_t uses = 0;                       // uses the checks processed
		uint64_t tapNanoseconds = 0;             // time spent in the tap calls on the submitting and creating threads
		uint64_t checkerNanoseconds = 0;
		uint64_t reports = 0;
	};
	Census GetCensus() const;

	// Runs the checks on everything submitted so far, on the caller's thread. Tests, and the report.
	void Drain();

	/**
	 * @brief Writes a report: the stuck lists' bake sets with every occupant's space, range, generation, state and per-queue
	 * uses, the other occupants of those ranges over the history, the findings on them, GPU readbacks of the stuck pass's
	 * indirect arguments, constant buffers and buffers, and each space's kind mix. Returns the file written, empty when none.
	 * Waits at most two seconds for readbacks.
	 */
	std::filesystem::path WriteReport(const rhi::MemoryReport& report);
	// The JSON of a report, without writing it (tests).
	std::string BuildReport(const rhi::MemoryReport& report);

	// rhi::MemoryTap
	void SpaceCreated(const rhi::MemorySpace& space) noexcept override;
	void SpaceFreed(uint64_t space, const rhi::MemoryProgress& progress) noexcept override;
	void AllocatorRange(uint64_t space, uint64_t offset, uint64_t size, bool allocated, const rhi::MemoryProgress& progress) noexcept override;
	void Placed(const rhi::MemoryPlacement& placement) noexcept override;
	void Freed(uint64_t object, const rhi::MemoryProgress& progress) noexcept override;
	void Renamed(uint64_t object, const char* name) noexcept override;
	void Submitted(const rhi::MemorySubmission& submission) noexcept override;
	void Report(const rhi::MemoryReport& report) noexcept override;

private:
	static constexpr size_t kQueues = 3;
	using Points = std::array<uint64_t, kQueues>;

	enum class State : uint8_t { Occupied, Freed };

	struct Occupant {
		uint64_t object = 0;
		std::string name;
		uint64_t space = 0, offset = 0, size = 0;
		uint64_t generation = 0;
		rhi::MemoryObjectKind kind = rhi::MemoryObjectKind::Buffer;
		rhi::ContentLifetime content = rhi::ContentLifetime::Unspecified;
		State state = State::Occupied;
		Points firstUse{}, lastUse{};  // submission points per queue; 0 for none
		Points freedAt{};              // each queue's completed progress when it was freed
		uint64_t placedSeq = 0;        // the ledger's event number when placed
		uint64_t lastSubmission = 0;   // the newest submission (MemorySubmission::seq) that baked it
		// Its heap was released while it lived. Legal until it is used again: a D3D12 placed resource keeps its heap alive, and
		// Vulkan only forbids using an object whose memory is gone. A later bake of it is a StaleBake finding.
		bool orphaned = false;
	};

	struct Range {
		uint64_t offset = 0, size = 0;
		std::string owner;
	};

	struct Space {
		uint64_t size = 0;
		uint8_t kinds = 0;
		std::string backend;
		uint32_t heapTier = 0;
		uint64_t generation = 0;  // the newest generation of an occupant
		std::vector<uint64_t> occupants;    // objects, live and recently freed
		std::vector<Range> ranges;          // allocator ranges and their owners
	};

	// One submission in the history ring.
	// A use the report reads back (indirect arguments, constants), with the label it was recorded under.
	struct ReadableUse {
		rhi::MemoryUse use;
		std::string label;
	};
	struct HistoryList {
		std::string name;
		uint64_t recording = 0;
		std::vector<uint64_t> bakes;
		std::vector<ReadableUse> readable;
	};
	struct HistoryEntry {
		uint64_t seq = 0, point = 0, event = 0;
		uint8_t queue = 0;
		std::vector<HistoryList> lists;
	};
	// A placement or free, in the history ring.
	struct HistoryEvent {
		uint64_t event = 0;
		uint64_t object = 0, space = 0, offset = 0, size = 0, generation = 0;
		Points progress{};
		bool placed = false;
	};

	// One use the checks process, with the submission it came in.
	struct StreamUse {
		rhi::MemoryUse use;
		uint64_t submission = 0, point = 0, list = 0;
		uint8_t queue = 0;
		uint16_t listName = 0;
		bool d3d12 = false;
	};
	struct StreamItem {
		enum Kind : uint8_t { Use, PlacedEvent, FreedEvent } kind = Use;
		StreamUse use;
		uint64_t object = 0;  // PlacedEvent, FreedEvent
	};

	// What the checks know per object, on the checker thread.
	struct CheckState {
		uint64_t space = 0, offset = 0, size = 0;
		rhi::ContentLifetime content = rhi::ContentLifetime::Unspecified;
		uint64_t lastSeq = 0;  // the check sequence of its last use; 0 before its first
	};
	// An occupant's newest use, per space.
	struct RecentUse {
		uint64_t object = 0, offset = 0, size = 0, seq = 0, submission = 0, list = 0;
		uint32_t call = 0;
		uint8_t queue = 0;
		// The object was freed: its bytes' next occupant still sees this as the last use before it.
		bool freed = false;
	};

	struct Finding {
		Check check;
		std::string text;
		uint64_t objects[2]{};
	};

	Occupant* FindLocked(uint64_t object);
	std::string DescribeLocked(uint64_t object);
	void FindingLocked(Check check, std::string text, uint64_t a, uint64_t b);
	void Fail(Check check);
	bool InFlight(const Occupant& occupant, const Points& completed) const noexcept;
	void PruneFreedLocked(Space& space, uint64_t spaceId);
	void CheckerMain();
	void ProcessLocked(std::vector<StreamItem>& items);
	void CheckUse(const StreamUse& use);

	Settings m_settings;
	mutable std::mutex m_mutex;
	std::unordered_map<uint64_t, Occupant> m_occupants;
	std::unordered_map<uint64_t, Space> m_spaces;
	// CreatedInFlight resources not used yet: the previous occupant and the queues it was in flight on when this one was placed.
	struct PendingCreate {
		uint64_t previous = 0;
		uint8_t inFlightQueues = 0;
	};
	std::unordered_map<uint64_t, std::vector<PendingCreate>> m_pendingCreates;
	std::deque<uint64_t> m_freedOrder;  // freed occupants in the order freed, pruned past kFreedKept
	std::array<std::deque<HistoryEntry>, kQueues> m_history;
	std::deque<HistoryEvent> m_events;
	std::vector<std::string> m_listNames;
	std::unordered_map<std::string, uint16_t> m_listNameIds;
	uint64_t m_event = 0;
	Census m_census;
	std::deque<Finding> m_findings;  // the newest, for the report

	// The use stream (level 2).
	std::mutex m_inboxMutex;
	std::vector<StreamItem> m_inbox;
	std::mutex m_checkMutex;  // held while the checks run
	std::unordered_map<uint64_t, CheckState> m_checkState;
	std::unordered_map<uint64_t, std::unordered_map<uint64_t, RecentUse>> m_lastBySpace;
	// Freed objects' last uses, oldest first (space, object): kept until a later use covers their bytes, at most kFreedKept.
	std::deque<std::pair<uint64_t, uint64_t>> m_freedRecent;
	uint64_t m_checkSeq = 0;
	std::atomic<bool> m_stop{ false };
	std::thread m_checker;
	std::atomic<uint32_t> m_failing{ 0 };
};

} // namespace org
