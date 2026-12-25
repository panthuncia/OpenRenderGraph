#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/SubmissionFrontier.h"

namespace org::runtime {
class ITaskService;
class IUploadService;
class IDescriptorService;
class IStatisticsService;
class IRenderGraphSettingsService;
class StagedUploadBatch;
class Deleter;
}

namespace org::persistent { class ResourceSequencer; }
namespace org::compiler { class ScheduleCache; }

namespace org {

class FrameArena;

// The ORG runtime of a device: what every graph on it shares. One per process for now (the services behind it are still
// process singletons); graphs and hosts take it and never initialize, reset or shut down shared state themselves.
// - The device, and the queues whose progress bounds retirement (the device's three, plus RegisterQueue's).
// - The services: tasks, uploads, descriptors, statistics, settings.
// - Retirement by submission frontier (Retire): deferred deletions and descriptor releases are destroyed once every queue
//   has completed what was submitted to it when they were released, whoever submitted it.
// Thread safety: Frontier, Retire and RegisterQueue may be called from any thread. Synchronization across threads is a first
// cut (docs/job-graphs.md, "WIP: cross-thread synchronization and locking").
class Runtime : public std::enable_shared_from_this<Runtime> {
public:
	struct Desc {
		rhi::Device device;
		rhi::Backend backend = rhi::Backend::Null;
		// The first capacity of the services indexed by run (upload pages and statistics query ranges, by GraphHost's lease
		// index), and a graph's admission depth. They grow when more runs are in flight. At most kMaxSlots.
		uint32_t slots = 3;
		// Required: the host's job system, which runs graph builds, recording fan-out and background work.
		std::shared_ptr<runtime::ITaskService> tasks;
		// The host's handler of a failure deep in a runtime service that no call can return: a staging page that could not be
		// mapped, the copy-queue uploader's thread stopping. Any thread. After it returns, the service acts as if the work
		// failed (the copy is left out, the uploader stays stopped). Empty: the failure is only logged.
		std::function<void(std::string_view)> onError;
	};

	// The most runs in flight a runtime serves: a bound on GraphHost's lease indices, and on Desc::slots. Indices are 32-bit
	// everywhere, so this is not a type limit. It is a sanity bound. A run in flight holds a range of the statistics query
	// pools (two timestamps per pass), an upload page list, and the frame arena regions it wrote.
	static constexpr uint32_t kMaxSlots = 4096;

	static std::shared_ptr<Runtime> Create(Desc desc);
	// The live runtime, for code with none in reach (resource teardown). Null when there is none.
	static Runtime* Current() noexcept;
	// Hands a failure no call can return to the live runtime's Desc::onError. Logged as critical without a runtime or a
	// handler. Any thread.
	static void ReportError(std::string_view error);

	Runtime(const Runtime&) = delete;
	Runtime& operator=(const Runtime&) = delete;
	// The caller has joined its CPU work and completed (or abandoned) its GPU work, and destroyed its graphs.
	~Runtime();

	rhi::Device Device() const noexcept { return m_desc.device; }
	rhi::Backend Backend() const noexcept { return m_desc.backend; }
	uint32_t Slots() const noexcept { return m_desc.slots; }

	const std::shared_ptr<runtime::ITaskService>& Tasks() const noexcept { return m_desc.tasks; }
	const std::shared_ptr<runtime::IUploadService>& Uploads() const noexcept { return m_uploads; }
	const std::shared_ptr<runtime::IDescriptorService>& Descriptors() const noexcept { return m_descriptors; }
	const std::shared_ptr<runtime::IStatisticsService>& Statistics() const noexcept { return m_statistics; }
	const std::shared_ptr<runtime::IRenderGraphSettingsService>& Settings() const noexcept { return m_settings; }
	// The memory of every LatchBlock (per-run constants), shared by the runtime's graphs and hosts.
	const std::shared_ptr<FrameArena>& Arena() const noexcept { return m_arena; }

	// Another queue whose submissions can use ORG objects (a peer device's, one made with CreateQueue): the frontier covers it
	// from now on. Registering twice is harmless.
	void RegisterQueue(rhi::Queue queue);
	// The queue is about to be destroyed: its submissions have completed, or are covered by whoever destroys it.
	void UnregisterQueue(rhi::Queue queue);
	// A timeline whose values are given out before the work that signals them reaches a queue ORG submits to: a graph host's
	// shared queue timeline, which a host's own command stream signals for in-stream epochs (when it submits them). The
	// frontier covers every value given out so far (nextValue - 1), so a deferred deletion or descriptor release waits for
	// that work too. Registering twice is harmless.
	void RegisterAssignedTimeline(std::shared_ptr<rhi::TimelinePtr> fence, std::shared_ptr<const std::atomic<uint64_t>> nextValue);
	// The owner is about to destroy it, after waiting for every value it gave out (then call NoteTimelineDestroyed).
	void UnregisterAssignedTimeline(const std::shared_ptr<rhi::TimelinePtr>& fence);
	// A timeline its owner is about to destroy, after waiting for everything signalled on it (a graph's queue fence, an
	// external client's slot timeline). Points on it read as reached from now on, as an unregistered queue's do: a
	// destroyed timeline would read as never reached.
	void NoteTimelineDestroyed(const rhi::Timeline& timeline);
	// Whether NoteTimelineDestroyed or UnregisterQueue named it: its handle must not be read any more. Any thread.
	bool TimelineDestroyed(const rhi::Timeline& timeline) const;
	// Another device: its queues join the frontier, and with its API given, other devices' work can wait on its timelines
	// (RelayWaits).
	void RegisterDevice(rhi::Device device, rhi::Backend backend = rhi::Backend::Null);
	// A device waits only on its own timelines. For points on timelines of the device `owner` (an rhi::Device::impl, as
	// TimelineDeviceOf names it) that work on `consumer` must wait for: `owner` waits for them in an empty submission on its
	// graphics queue and signals a fence it shares with `consumer`. Returned is that fence's point as `consumer` sees it, with its
	// identity: wait on it instead. Any thread. Throws when either device is not registered with its API, or the two are not one
	// D3D12 and one Vulkan device.
	struct RelayedPoint { uint64_t identity = 0; rhi::TimelinePoint point{}; };
	RelayedPoint RelayWaits(const void* owner, const void* consumer, std::span<const rhi::TimelinePoint> points);

	// A value an external stream signals after work of its own that may use ORG objects: a host's frame timeline signalled
	// in its command stream after the frame's last use (GraphHost::BeginExternalRun). No ORG queue sees that work. The
	// frontier covers the latest value noted per timeline, so a deferred deletion waits for it. The value may still be
	// unsignalled, or not yet submitted: retirement waits until the GPU reaches it. So the stream must signal it (or a later
	// value) eventually, or deferred deletions wait forever. Its owner calls NoteTimelineDestroyed before destroying the
	// timeline. Any thread.
	void NoteExternalPoint(const rhi::Timeline& timeline, uint64_t value);

	// Held by a submitter from taking values on the host's shared timelines until it publishes them (GraphHost::SubmitTicket).
	// Meanwhile the work that signals them may already be queued, and Frontier would miss them: a release waits for the
	// scopes open at it to close before it takes its frontier (Gate). Any thread.
	class AssignmentScope {
	public:
		// Closed: holds no assignment open.
		AssignmentScope() noexcept = default;
		explicit AssignmentScope(Runtime& runtime) : m_runtime(&runtime), m_id(runtime.OpenAssignment()) {}
		~AssignmentScope() { Close(); }
		AssignmentScope(const AssignmentScope&) = delete;
		AssignmentScope& operator=(const AssignmentScope&) = delete;
		AssignmentScope(AssignmentScope&& other) noexcept : m_runtime(std::exchange(other.m_runtime, nullptr)), m_id(other.m_id) {}
		AssignmentScope& operator=(AssignmentScope&& other) noexcept {
			if (this != &other) {
				Close();
				m_runtime = std::exchange(other.m_runtime, nullptr);
				m_id = other.m_id;
			}
			return *this;
		}
		// Closes the assignment now, if it holds one open.
		void Close() noexcept {
			if (auto* runtime = std::exchange(m_runtime, nullptr)) runtime->CloseAssignment(m_id);
		}
	private:
		Runtime* m_runtime = nullptr;
		uint64_t m_id = 0;
	};

	// The assignment gate the runtime's deferred releases use: a release notes Mark() and takes its frontier once every
	// scope open then has closed. Any thread.
	runtime::AssignmentGate Gate();

	/**
	 * @brief Whether a resource made again for another size takes the descriptor slots of the one it replaces. A driver workaround, on
	 * only with NVIDIA's D3D12 driver (DriverWorkarounds.h). The host then makes the new resource inside a ScopedSlotKeeping, and calls
	 * WaitForShaderQueues and WriteKeptSlots when it takes over (Resources/KeptSlots.h).
	 */
	bool KeepsSlotsAcrossSizeChange() const noexcept { return m_keepsSlots; }
	/**
	 * @brief Blocks until the GPU has finished everything submitted to the graphics and compute queues so far. Then no submitted list
	 * can read a shader-visible descriptor. Copy queues read none, and are not waited for. Returns early when the device is lost.
	 * Work that a host has not submitted yet is not covered: call GraphHost::DrainSubmissions first.
	 */
	void WaitForShaderQueues() const;

	// Every registered queue's progress now.
	runtime::SubmissionFrontier Frontier() const;
	// Whether the GPU reached a point of a frontier, including the points of queues unregistered since (reached: they were
	// drained when they went).
	bool Reached(const runtime::SubmittedPoint& point) const;
	// What the deferred deletions and descriptor releases hold now, for a census. Any thread.
	struct PendingRetirement {
		uint64_t objects = 0;
		uint64_t allocations = 0;       // allocations and tracked allocations
		uint64_t allocationBytes = 0;
		uint64_t owners = 0;
		uint64_t descriptorReleases = 0;  // descriptor heap releases waiting for their frontier
		// Each names the oldest entry of its queue, 0 with none, so a census can tell an entry that stays the oldest.
		uint64_t oldestDeletion = 0, oldestDescriptorRelease = 0;
	};
	PendingRetirement Pending() const;
	// The upload instance's pages as its last deferred-release pass left them, for a census. Any thread.
	struct UploadPages {
		uint64_t free = 0, ready = 0, open = 0, inFlight = 0;
		uint64_t bytes = 0;  // all four lists' capacity
	};
	static UploadPages UploadPageCensus() noexcept;
	// Releases the descriptors and destroys the deferred deletions whose frontier is reached.
	// where (all three): the caller, named in the log of a slow free. A free of a retired object that takes over 100 ms is
	// logged with the object, where it was marked, the frontier its batch was sealed with, and each timeline now.
	void Retire(const std::source_location& where = std::source_location::current());
	// The deferred deletions alone, handed back to be destroyed wherever the caller drops them: for a latency-critical thread
	// (the driver frees take the device's memory locks). Descriptor releases wait for the next Retire.
	std::shared_ptr<void> RetireElsewhere(const std::source_location& where = std::source_location::current());
	// Retire, with every driver free on the runtime's deleter thread instead of the caller's. For a thread whose work the GPU
	// may wait on (a graph host's thread produces the signals of the work it prepares). On Windows a driver free can block
	// until the GPU is done with the memory, and the GPU may be waiting for a signal only that thread will give. The
	// descriptor slots are released here; only the objects behind them go to the deleter.
	void RetireDetached(const std::source_location& where = std::source_location::current());
	// Hands objects to the runtime's deleter thread, which drops them in the order given. For what RetireElsewhere returned,
	// on a thread that must not block on a driver free. Null is ignored. Any thread.
	// what names them in the deleter's log of a slow batch.
	void DestroyDetached(std::shared_ptr<void> objects, const char* what = "objects");
	// Starts the deleter's pass for what DestroyDetached, RetireDetached and the cleanup queues posted since the last: the host
	// calls it once a frame, so the thread wakes once a frame. Any thread.
	void WakeDeleter() noexcept;

	// The process-unique identity of a timeline, what admission and the ledgers name its points by (never 0; below
	// RenderGraph::kFrameWaitTimelineIdentity). Stable for the timeline's life; a timeline created later in its place (the same
	// handle index, another generation) gets a new one.
	uint64_t TimelineIdentity(const rhi::Timeline& timeline);
	// The timeline an identity names, for a submission that waits on another graph's (its packets bind only their own).
	// Invalid for an unknown identity.
	rhi::TimelineHandle TimelineHandleOf(uint64_t identity) const;
	// The device a timeline identity's timeline belongs to, as its rhi::Device::impl (a timeline names its device by it). Null for an
	// unknown identity.
	const void* TimelineDeviceOf(uint64_t identity) const;
	// The resource ledgers every graph's admission on the runtime shares (docs/job-graphs.md, "Phase 2 investigation").
	const std::shared_ptr<persistent::ResourceSequencer>& Sequencer() const noexcept { return m_sequencer; }
	// Holding the sequencer, before the admission of the work that first follows the batches' copies: each texture the batches
	// write gets its ledger state, Common last committed on queueSlot, as its copies leave it (StagedUploadBatch::RecordCopies).
	// The copies must be submitted on that queue ahead of that work. A later use on another queue is then released on queueSlot
	// behind the copies and waits for the release. Throws when the ledger holds one of the textures already (a queue used it).
	void SeedFreshTextureUploads(std::span<const std::shared_ptr<runtime::StagedUploadBatch>> batches, uint32_t queueSlot);
	// The schedule cache shared by every graph on this runtime (compiler::ScheduleCache).
	const std::shared_ptr<compiler::ScheduleCache>& Schedules() const noexcept { return m_schedules; }

private:
	explicit Runtime(Desc desc);
	void Initialize();

	Desc m_desc;
	bool m_keepsSlots = false;  // KeepsSlotsAcrossSizeChange
	std::shared_ptr<runtime::IUploadService> m_uploads;
	std::shared_ptr<runtime::IDescriptorService> m_descriptors;
	std::shared_ptr<runtime::IStatisticsService> m_statistics;
	std::shared_ptr<runtime::IRenderGraphSettingsService> m_settings;
	std::shared_ptr<FrameArena> m_arena;
	std::shared_ptr<persistent::ResourceSequencer> m_sequencer;
	std::shared_ptr<compiler::ScheduleCache> m_schedules;

	mutable std::mutex m_queuesMutex;
	std::vector<rhi::Queue> m_queues;
	// The progress timelines of unregistered queues (destroyed with them), and timelines noted destroyed: device and handle.
	std::vector<std::pair<void*, rhi::TimelineHandle>> m_retiredTimelines;
	// RegisterAssignedTimeline's timelines and the next value each gives out. Guarded by m_queuesMutex.
	std::vector<std::pair<std::shared_ptr<rhi::TimelinePtr>, std::shared_ptr<const std::atomic<uint64_t>>>> m_assignedTimelines;
	// NoteExternalPoint's latest point per timeline. Guarded by m_queuesMutex.
	std::vector<runtime::SubmittedPoint> m_externalPoints;
	// Open AssignmentScopes by id, and the next id. Ids grow, so a release's mark is the first id it does not wait for.
	uint64_t OpenAssignment();
	void CloseAssignment(uint64_t a_id);
	std::mutex m_assignmentMutex;
	std::set<uint64_t> m_openAssignments;
	uint64_t m_nextAssignment = 1;

	// The thread DestroyDetached and RetireDetached hand objects to.
	std::shared_ptr<runtime::Deleter> m_deleter;

	struct DeviceRelay;
	std::mutex m_relaysMutex;
	std::vector<std::pair<rhi::Device, rhi::Backend>> m_devices;  // Guarded by m_relaysMutex.
	std::vector<std::unique_ptr<DeviceRelay>> m_relays;            // Guarded by m_relaysMutex.

	mutable std::mutex m_identitiesMutex;
	std::map<std::tuple<void*, uint32_t, uint32_t>, uint64_t> m_identities;
	std::map<uint64_t, rhi::TimelineHandle> m_handles;
	std::map<uint64_t, const void*> m_owners;
	uint64_t m_nextIdentity = 1;
};

} // namespace org
