#pragma once

// The GPU memory ledger, compiled only with ORG_ENABLE_GPU_LEDGER (a debug and lab build). Owners and hosts use GpuLedger.h, which
// is empty without it.
#if ORG_ENABLE_GPU_LEDGER

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <rhi.h>
#include <rhi_allocator.h>

#include "OpenRenderGraph/GpuRangeTable.h"

namespace org {

/**
 * One table of who holds which GPU bytes, and until which submission. It is fed by BasicRHI's memory tap (rhi::MemoryTap): every
 * placed resource, every heap, every allocator range, and per submission a reference to each list's recording. Owners in ORG add
 * what the tap cannot know: which owner a range belongs to (NoteOwner).
 *
 * It observes only: no allocation or free asks it. It answers "who else may hold these bytes, and until when" for its checks
 * and for the hang and device-loss report.
 *
 * Levels (ORG_GPU_LEDGER):
 * - 0 (default): off.
 * - 1: the table, the per-queue first and last use of every occupant (stamped from the objects each submitted list touches), the
 *   history ring and the report.
 * - 2: also the use stream and the checks. Each finding logs a [GPULEDGER] line.
 *
 * The checks:
 * - CreatedInFlight: a resource placed over bytes whose previous occupant the GPU had not finished with, first used where no one queue orders the two.
 * - SameCall: two occupants of the same bytes in one barrier call.
 * - FirstUseUninitialized: the first use of a new texture occupant is not a discard over bytes another occupant used; or (D3D12)
 *   a discard with no before-sync while the previous occupant runs in the same submission.
 * - StaleContents: an occupant whose contents last across frames (History, Persistent, Static) is read after another occupant
 *   used its bytes.
 * - Interleave: any occupant that keeps its contents through a barrier while another occupant used its bytes since its last use.
 * - FreedInFlight: a resource, heap or allocator range freed while the GPU may still use it.
 * - StaleBake: a submitted list touches a resource that was freed since it was recorded.
 * - DeadHandle (ORG_GPU_LEDGER_HANDLES): a submitted list reads a descriptor whose resource was freed, or that named another
 *   resource than the pass declared when it was recorded.
 *
 * With ORG_GPU_LEDGER_FATAL=1 a finding ends the process after the report. With ORG_GPU_LEDGER_STRICT_CREATE=1 a CreatedInFlight
 * finding does, whatever ORG_GPU_LEDGER_FATAL says.
 *
 * Threads: a tap call only adds an event to a lock-free list. The table is updated and checked on the checker thread, in the order
 * of the calls; each free and placement carries the queues' progress from the moment it happened, so the later look at it decides
 * the same. When a finding must end the process, each call does its checks itself instead, so the process ends in the faulty
 * create or free, or before the lists go to the GPU. Reports run on the reporting thread and catch up first.
 */
class GpuMemoryLedger final : public rhi::MemoryTap {
public:
	enum class Check : uint8_t { CreatedInFlight, SameCall, FirstUseUninitialized, StaleContents, Interleave, FreedInFlight, StaleBake, DeadHandle, Count };
	static constexpr size_t kChecks = static_cast<size_t>(Check::Count);
	static const char* CheckName(Check check) noexcept;

	struct Settings {
		uint8_t level = 0;             // ORG_GPU_LEDGER
		bool fatal = false;            // ORG_GPU_LEDGER_FATAL
		uint32_t history = 64;         // ORG_GPU_LEDGER_HISTORY: submissions kept per queue
		bool strictCreate = false;     // ORG_GPU_LEDGER_STRICT_CREATE
		bool handles = false;          // ORG_GPU_LEDGER_HANDLES: recordings note the descriptors they read. Level 2 only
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
	// Whether the process's ledger asks recordings for the descriptors they read. Install sets it, before anything is recorded.
	static bool NotesHandles() noexcept { return s_notesHandles; }
	// Where reports are written (GpuLedger-<n>.json). The host's log folder, so a capture carries them. Any thread.
	static void SetReportDirectory(std::filesystem::path directory);

	explicit GpuMemoryLedger(Settings settings);
	~GpuMemoryLedger() override;
	GpuMemoryLedger(const GpuMemoryLedger&) = delete;
	GpuMemoryLedger& operator=(const GpuMemoryLedger&) = delete;

	const Settings& GetSettings() const noexcept { return m_settings; }

	/**
	 * @brief An owner's name for a range of a space (an allocator heap): "FramePlacement block 0x..", "AliasPool ..". The report
	 * names it. space is rhi::MemorySpaceId of the allocation's heap. Any thread.
	 */
	void NoteOwner(uint64_t space, uint64_t offset, uint64_t size, std::string owner);
	void NoteAllocationOwner(rhi::ma::Allocation* allocation, std::string owner);

	// What the table holds, as of the last checks. Any thread.
	struct Census {
		uint64_t spaces = 0, occupants = 0, occupantBytes = 0;
		uint64_t ranges = 0, rangeBytes = 0;     // allocator ranges
		uint64_t freedTracked = 0;               // freed occupants kept for the checks
		uint64_t submissions = 0;
		uint64_t stamps = 0;                     // objects touched by submitted lists, once per list and submission
		uint64_t staleBakes = 0;                 // bakes of a freed resource, at any level
		// CreatedInFlight resources at their first use: on the one queue the previous occupant was still in flight on (the queue
		// orders the two), or on another queue or with the previous occupant in flight on several.
		uint64_t createsOrdered = 0, createsCrossQueue = 0;
		std::array<uint64_t, kChecks> findings{};
		uint64_t uses = 0;                       // uses the checks processed
		uint64_t handles = 0;                    // descriptor reads the DeadHandle check looked at
		uint64_t recordings = 0, recordedUses = 0;  // lists seen for the first time, and the uses they recorded
		uint64_t tapNanoseconds = 0;             // time the submitting threads spent in Submitted
		uint64_t checkerNanoseconds = 0;
		uint64_t reports = 0;
	};
	Census GetCensus() const;

	// Brings the table up to date with every call so far and runs the checks, on the caller's thread.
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
	inline static bool s_notesHandles = false;
	static constexpr size_t kQueues = GpuRangeTable::kQueues;
	using Points = GpuRangeTable::Points;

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
		uint64_t placedSeq = 0;        // the ledger's event number when placed
		uint64_t lastSubmission = 0;   // the newest submission (MemorySubmission::seq) that touched it
		// Its heap was released while it lived. Legal until it is used again: a D3D12 placed resource keeps its heap alive, and
		// Vulkan only forbids using an object whose memory is gone. A later use of it is a StaleBake finding.
		bool orphaned = false;

		// ---- The checks' view (level 2) ----
		// The other occupants of its bytes whose uses still say something: the live ones, and freed ones until a use of a live
		// occupant covers their bytes. Each of them lists this one too.
		std::vector<Occupant*> sharers;
		bool superseded = false;  // freed, and a use since then covers its bytes: it shares with nobody any more
		// Its newest use in the use stream; seq 0 before its first.
		struct {
			uint64_t seq = 0, submission = 0, recording = 0;
			uint32_t call = 0;
			uint8_t queue = 0;
		} last;
		// CreatedInFlight, until its first use: each previous occupant and the queues it was in flight on.
		struct PendingCreate {
			uint64_t previous = 0;
			uint8_t inFlightQueues = 0;
		};
		std::vector<PendingCreate> pendingCreates;
	};

	struct Space {
		uint64_t size = 0;
		uint8_t kinds = 0;
		std::string backend;
		uint32_t heapTier = 0;
		uint64_t generation = 0;  // the newest generation of an occupant
		// Live and recently freed, with their ranges beside the pointers: a placement compares with all of them.
		struct Entry {
			uint64_t offset = 0, end = 0;
			Occupant* occupant = nullptr;
		};
		std::vector<Entry> occupants;
	};

	// One submission in the history ring. It holds the recordings, so nothing is copied from them.
	struct HistoryEntry {
		uint64_t seq = 0, point = 0, event = 0;
		std::vector<rhi::MemoryRecordingRef> lists;
	};
	// A placement or free, in the history ring.
	struct HistoryEvent {
		uint64_t event = 0;
		uint64_t object = 0, space = 0, offset = 0, size = 0, generation = 0;
		Points progress{};
		bool placed = false;
	};

	// What a tap call leaves for the checker (GpuMemoryLedger.cpp).
	struct Event;

	struct Finding {
		Check check;
		std::string text;
		uint64_t objects[2]{};
	};

	void Push(Event* event) noexcept;
	void CatchUp() noexcept;
	// Findings end the process: each call does its checks itself.
	bool Synchronous() const noexcept { return m_settings.fatal || m_settings.strictCreate; }
	void ProcessLocked(Event& event);
	void SpaceFreedLocked(const Event& event);
	void RangeFreedLocked(const Event& event);
	void PlacedLocked(Event& event);
	void FreedLocked(const Event& event);
	void SubmittedLocked(Event& event);
	void CheckUseLocked(const rhi::MemoryUse& use, const rhi::MemoryRecording& recording, const Event& submission);

	Occupant* FindLocked(uint64_t object) const noexcept;
	Occupant& MakeOccupantLocked(uint64_t object);
	void ForgetOccupantLocked(Occupant& occupant);
	static void Unshare(Occupant& occupant);
	uint32_t OwnerLocked(std::string&& name);
	std::string DescribeLocked(uint64_t object) const;
	// first: the recording's first submission.
	// now: what the slot names at this submission.
	void CheckHandleLocked(const rhi::MemoryUse& use, uint64_t now, const rhi::MemoryRecording& recording, const Event& submission, bool first);
	// The stuck pass's root constants beside the descriptors it declared, each with the slots the same binding had before, as JSON.
	std::string PushedWordsLocked(const rhi::MemoryRecording& recording, std::string_view pass) const;
	// Whether an object is known to be gone: freed, or forgotten and its handle's index given to a newer resource.
	bool GoneLocked(uint64_t object) const noexcept;
	// The newest live resource of a name, for reports. Looks at every occupant.
	const Occupant* LiveNamedLocked(const std::string& name) const noexcept;
	void FindingLocked(Check check, std::string text, uint64_t a, uint64_t b);
	void Fail(Check check);
	void CheckerMain();

	const Settings m_settings;
	// What tap calls left, newest first.
	std::atomic<Event*> m_inbox{ nullptr };
	std::atomic<uint64_t> m_tapNanoseconds{ 0 }, m_reports{ 0 };

	mutable std::mutex m_mutex;  // guards the table: held while events are processed and while a report reads it
	// By handle index: the newest resource of each index. m_older has the ones an index's next resource replaced.
	std::vector<Occupant*> m_byIndex;
	std::unordered_map<uint64_t, Occupant*> m_older;
	std::deque<Occupant> m_occupants;  // stable storage
	std::vector<Occupant*> m_unused;
	std::unordered_map<uint64_t, Space> m_spaces;
	GpuRangeTable m_ranges;
	std::vector<std::string> m_owners{ std::string() };  // by GpuRangeTable::Range::owner
	std::unordered_map<std::string, uint32_t> m_ownerNumbers;
	std::deque<uint64_t> m_freedOrder;  // freed occupants in the order freed, forgotten past kFreedKept
	std::array<std::deque<HistoryEntry>, kQueues> m_history;
	std::deque<HistoryEvent> m_events;
	uint64_t m_event = 0;
	uint64_t m_useSeq = 0;
	Census m_census;
	std::deque<Finding> m_findings;  // the newest, for the report
	struct Handle {
		uint32_t slot = 0;
		uint64_t object = 0;
	};
	// Per pass and binding, the newest different descriptors it declared, oldest first.
	std::map<std::pair<std::string, uint32_t>, std::vector<Handle>, std::less<>> m_handles;

	mutable std::mutex m_publishedMutex;
	Census m_published;

	std::atomic<bool> m_stop{ false };
	std::thread m_checker;
	std::atomic<uint32_t> m_failing{ 0 };
};

} // namespace org

#endif // ORG_ENABLE_GPU_LEDGER
