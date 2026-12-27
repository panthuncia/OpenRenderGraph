#pragma once

#include "Render/Capture/Contents.h"

// GraphHost's state and what works on it. Private to GraphHost.cpp.

#include "OpenRenderGraph/GraphHost.h"
#include "OpenRenderGraph/ThreadIdentity.h"
#include "Render/LatchBlock.h"
#include "../Render/RenderGraph/RenderGraphImpl.h"
#include "LateRecorder.h"
#include "Resources/ResourceIdentifier.h"

#include <unordered_set>
#include <utility>

namespace org {

class FramePlacement;

namespace detail {

// The names a graph whose build failed looked up before it failed (GraphHost::RequestRebuildFor).
struct LookedUpNames {
	explicit LookedUpNames(std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> lookedUp) : names(std::move(lookedUp)) {}

	std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> names;
};

} // namespace detail

struct GraphHost::Impl {
	Impl(GraphHost& host, Desc desc);
	~Impl();
	Impl(const Impl&) = delete;
	Impl& operator=(const Impl&) = delete;

	// The host this is the state of.
	GraphHost& m_host;

	// One epoch's graph (the only one, of every pass, without epochs).
	struct Instance {
		uint32_t epoch = UINT32_MAX;  // persistent::AllEpochs without epochs
		std::unique_ptr<RenderGraph> graph;
		bool rebuildRequested = true;
		// Why the rebuild was requested (RequestRebuild's reasons, each with its count), logged with the build and cleared by it.
		std::vector<std::pair<std::string, uint32_t>> rebuildReasons;
		uint64_t buildGeneration = 0;  // BuildGeneration(epoch)
		// Its graph failed to build (with none to keep) or to prepare: it runs nothing until a build of it succeeds (EpochFailed).
		bool failed = false;
		std::string failure;
		// Read by BuildEpochGraph on any thread. requests counts rebuild requests (MarkRebuild). configuration counts changes to
		// what the epoch's graph is built from (its extensions, whether its epoch is external), moved under m_configMutex.
		std::shared_ptr<std::atomic<uint64_t>> requests = std::make_shared<std::atomic<uint64_t>>(0);
		std::shared_ptr<std::atomic<uint64_t>> configuration = std::make_shared<std::atomic<uint64_t>>(0);
		std::shared_ptr<FramePlacementPin> placement;  // the layout its graph was built for
		uint64_t attachedSerial = 0;  // the build serial of the graph it runs (AttachEpochGraph refuses older ones)
		// StageEpochGraph: the graph staged for the epoch and the generation it takes at its attach. lastGeneration is the highest
		// generation given out, attached or staged, so every build's generation is new.
		std::unique_ptr<EpochGraph> staged;
		uint64_t stagedGeneration = 0;
		uint64_t lastGeneration = 0;
		// The names its last failed build looked up, and that build's serial (NoteFailedBuild). Null once a later build is attached.
		std::shared_ptr<const detail::LookedUpNames> failedLookups;
		uint64_t failedSerial = 0;
	};
	// Owner thread, the host's thread holding or stopped: retires the instance's staged graph and clears the host thread's view of it.
	void RetireStaged(size_t index);
	// Owner thread, the instance not in the host's thread's hands: swaps its staged graph in, with the recordings made on it.
	bool SwapStagedIn(size_t index);
	// Owner thread, without async epochs: the attached graph places the transients its detached build left to its first
	// preparation (RenderGraph::Impl::PlaceDeferredAliasesNow). A failure marks the epoch failed, as a failed preparation does.
	void PlaceAttachedAliases(size_t index);
	// Per instance (index as m_instances): the external client slots its attached graphs have used, so a new build of the epoch
	// makes them ready ahead (PlaceEpochGraphs). Written on the owner thread, read by builds.
	std::unique_ptr<std::atomic<uint32_t>[]> m_externalSlots;
	// Owner thread: publishes what the instance's attached and staged graphs declare, for EpochsDeclaring, and their build
	// generations, for BuildsOf. Every change of either graph calls it.
	void PublishDeclared(size_t index);
	// Owner thread: publishes the instance's attached and staged generations (BuildsOf).
	void PublishBuilds(size_t index) noexcept;
	// BuildsOf's pair per instance (index as m_instances), behind a sequence count. The owner writes it alone: the count is odd
	// while it writes. A reader takes the pair when the count is even and the same before and after.
	struct BuildsCell {
		std::atomic<uint64_t> sequence{0};
		std::atomic<uint64_t> attached{0};
		std::atomic<uint64_t> staged{0};
	};
	std::unique_ptr<BuildsCell[]> m_builds;  // made with the instances, never resized
	// Owner-thread check (ORG_THREAD_CHECKS in GraphHost.cpp; otherwise it does nothing): a call from a thread that does not own the
	// host is logged and aborts. The first call claims an unowned host.
	void CheckOwner(const char* api) const noexcept;
	// An attach inside a hold of the host's thread would swap a graph its thread still runs (it was not detached): it throws.
	void CheckNotHolding(const char* api) const;
	mutable std::atomic<std::thread::id> m_ownerThread{};  // SetOwnerThread's, or the first checked call's; none before
	// Whether these graphs may be attached together. On success `adopt` is the layout they bring, null
	// when it is the one the host runs.
	struct PlacementMember {
		uint32_t epoch = UINT32_MAX;
		FramePlacementPin* pin = nullptr;  // null for a graph built while the frame placement was off
	};
	AttachResult CheckPlacement(std::span<const PlacementMember> members, std::shared_ptr<const FramePlacementVersion>& adopt);
	// Owner thread, while no graph is prepared: the layout becomes the host's, and the graphs it changes nothing for move on to it.
	void AdoptPlacement(std::shared_ptr<const FramePlacementVersion> placement);
	// BuildForPlacement: the layout builds of these epochs are for, set on the owner thread under m_configMutex. Null: the host's.
	std::shared_ptr<const FramePlacementVersion> m_buildPlacement;
	std::vector<uint32_t> m_buildPlacementEpochs;
	// Owner thread: the newest layout BuildForPlacement gave up (0: none). A graph built for it or an older layout never adopted is
	// refused, since no revision will adopt that layout.
	uint64_t m_givenUpPlacement = 0;
	// Whether a graph built for `version` waits for a layout that was given up.
	bool PlacementGivenUp(const FramePlacementVersion* version) const;
	// Counts a refusal and returns it as an AttachResult.
	AttachResult Refuse(AttachRefusal refusal, uint32_t epoch, std::string reason) noexcept;
	// EpochsDeclaring's view, per instance (index as m_instances). Written on the owner thread under the mutex.
	struct DeclaredGraphs {
		std::shared_ptr<const RenderGraph::DeclaredVersions> attached, staged;
	};
	mutable std::mutex m_declaredMutex;
	std::vector<DeclaredGraphs> m_declared;
	// AttachStatsTotal's counters.
	std::atomic<uint64_t> m_attachCount{0}, m_stageCount{0}, m_setAttachCount{0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(AttachRefusal::Count)> m_refusalCounts{};
	// A graph an epoch's rebuild replaced, released once the work it submitted is done and its CPU work drained.
	struct RetiredGraph {
		std::unique_ptr<RenderGraph> graph;
		GpuPoint done;
		uint32_t epoch = UINT32_MAX;
		std::chrono::steady_clock::time_point retired = std::chrono::steady_clock::now();
		bool reported = false;  // a long drain was logged
	};
	// Retires a graph an attach replaced, or a staged graph never attached. Never blocks (RenderGraph::CancelFrameProduction).
	void RetireGraph(std::unique_ptr<RenderGraph> graph, GpuPoint done, uint32_t epoch);
	static constexpr size_t kNoInstance = ~size_t{0};
	size_t InstanceOf(uint32_t epoch) const noexcept;
	// The first graph built, null with none: what the runtime's services are reached through on the owner thread.
	RenderGraph* AnyGraph() const noexcept;
	// The epoch's graph is to be built before an execution or submission: there is none, or a rebuild was requested without
	// explicit builds.
	// An epoch whose build failed waits for a rebuild request: it is not built again every frame.
	bool BuildDue(size_t index) const noexcept {
		const auto& instance = m_instances[index];
		return (!instance.graph && !instance.failed) || (instance.rebuildRequested && !m_explicitBuilds);
	}
	bool AnyBuildDue() const noexcept;
	// Owner thread, the instance not in the host's thread's hands (async epochs stopped, or the host's thread holding): builds its graph
	// anew. The one it replaces goes to the retired graphs once the new one is built. False when the build failed: the old graph is
	// kept (or there is none), the failure is reported (PollEpochFailures), and nothing is thrown. Host-wide errors still throw.
	bool BuildInstance(size_t index);
	// After a failed BuildInstance, whose graph is gone: a build in place points the shared upload service at its own registry. Back
	// to the kept graph's, else another instance's, else none.
	void RestoreUploadContext(size_t index) noexcept;
	// What a build of one instance is made from, taken under m_configMutex (any thread).
	struct BuildInputs;
	// attached: the graph runs at once, so it is for the layout the host runs whatever BuildForPlacement says.
	BuildInputs SnapshotBuildInputs(size_t index, bool attached);
	// Any thread: makes the instance's graph from a snapshot, through Setup. With detached it also runs the first build
	// (RenderGraph::Impl::PrepareFirstPersistentBuild) and defers the shared setup steps. Throws on failure, with the names the
	// graph looked up in failedLookups.
	std::unique_ptr<RenderGraph> MakeGraph(const BuildInputs& inputs, bool detached, detail::HostUploadExtension** uploads,
		std::shared_ptr<const detail::LookedUpNames>& failedLookups);
	// Owner thread, the instance not in the host's thread's hands: the graph replaces the instance's. The old one is retired by
	// the work submitted so far.
	void InstallGraph(size_t index, std::unique_ptr<RenderGraph> graph, uint64_t serial, std::shared_ptr<FramePlacementPin> placement,
		uint64_t generation = 0);
	// Owner thread: whether the instance runs nothing (its own failure, or its async epoch's).
	bool InstanceFailed(size_t index) const noexcept;
	// Any thread: queues a failure for PollEpochFailures.
	void ReportEpochFailure(EpochFailure failure);
	struct Async;
	// Host thread: the async epoch's preparation failed. It runs nothing until its instance is built again.
	void FailAsyncEpoch(Async& state, uint32_t epochIndex, std::string error);
	// Owner thread: builds every instance BuildDue names (all: every one requested, explicit builds or not).
	bool BuildDueInstances(bool all);
	// Releases the retired graphs whose GPU and CPU work is done (all: waits for the rest). With async epochs (not all) it only
	// hands them to the host's thread (Async::Message::Kind::Release), and never blocks.
	void ReleaseRetiredGraphs(bool all);
	// Host-owned queue timelines, made at the first build: graphics, compute, copy.
	void EnsureTimelines();

	Desc m_desc;
	rhi::Device m_device;
	struct Registered {
		std::string id;
		ExtensionFactory factory;
		std::vector<uint32_t> epochs;  // AddExtension's: empty for every graph
		std::shared_ptr<const ModuleBindings> bindings;  // AddExtension's: null for none
	};
	// Whether the extension is made into the epoch's graph (Registered::epochs).
	static bool ExtensionInEpoch(const Registered& extension, uint32_t epoch) noexcept;
	// Marks the instance's graph for a rebuild and records why (Instance::rebuildReasons).
	static void MarkRebuild(Instance& instance, std::string_view reason) noexcept;
	// Owner thread: the names RequestRebuildFor was called with while builds were held (built or in progress, not attached), each
	// with the last build serial given out then. A build of that serial or an earlier one may have looked the name up before.
	struct LateLookup {
		ResourceIdentifier id;
		std::string reason;
		uint64_t serial = 0;
	};
	std::vector<LateLookup> m_lateLookups;
	// Every EpochGraph shares it from before its build starts, so a use count of one means that no build is held.
	const std::shared_ptr<const char> m_heldBuilds = std::make_shared<const char>('\0');
	// Owner thread: `graph`, built as `built`, answers the rebuilds requested before its build started. Later ones stay, and so does
	// one for a name it looked up (m_lateLookups).
	void AnswerRequests(Instance& instance, const RenderGraph& graph, const EpochGraph& built) noexcept;
	// Owner thread: a build of the instance failed. Its lookups are kept for RequestRebuildFor, and a name it looked up that was
	// requested while it was held (m_lateLookups) marks the instance now.
	void NoteFailedBuild(Instance& instance, const EpochGraph& built) noexcept;
	// Owner thread: whether the build may still become the instance's graph (attached), or why not. The staged graph passes too.
	AttachResult CheckBuild(const Instance& instance, const EpochGraph& built) noexcept;
	// Marks the graphs the extension is made into.
	void RequestRebuildOf(const Registered& extension, std::string_view reason) noexcept;
	// Moves the configuration of the instances the extension is made into. With m_configMutex held.
	void NoteConfigurationOf(const Registered& extension) noexcept;
	// Guards what a build on another thread reads: m_extensions, m_externalEpochs, m_inlineAtExecution, m_frameWaitTimeline,
	// m_timelines and m_aliasArena. The owner thread writes them under it, and reads them without it.
	mutable std::mutex m_configMutex;
	RenderExtent m_renderExtent{};  // SetRenderExtent's, under m_configMutex
	std::atomic<uint64_t> m_hostConfiguration{0};  // host-wide changes that a graph is built with (EpochGraph)
	std::atomic<uint64_t> m_buildSerial{0};        // every build of any instance takes the next
	std::vector<Registered> m_extensions;
	// Kept state of the extensions, shared by every graph the host builds (KeptState).
	std::shared_ptr<KeptStateStore> m_keptState = std::make_shared<KeptStateStore>();
	std::vector<Instance> m_instances;  // by Desc::epochOrder (one without epochs)
	std::vector<RetiredGraph> m_retiredGraphs;
	// The graphs whose queues a submitted point covers: every attached one, and a replaced one until it is released. Its own list
	// because SubmittedPointNow runs on the submission thread too, while the owner thread changes the two above.
	mutable std::mutex m_pointGraphsMutex;
	std::vector<const RenderGraph*> m_pointGraphs;
	void ForgetPointGraph(const RenderGraph* graph);
	std::vector<SharedQueueTimeline> m_timelines;  // EnsureTimelines
	std::shared_ptr<PersistentAliasArena> m_aliasArena;  // Desc::sharedAliasArena: the epochs' graphs' alias pools
	// Run leases (RunRef). A lease is opened for each run and retired when the run's GPU work is done; what it held is freed
	// then. The table lives as long as the host, so a run submitted by the sync path or by one async state is retired by
	// whichever comes next. m_leaseMutex guards the free list and the store; a lease's own fields are its owner's: the
	// thread that opened it until it is submitted, then the thread that retires runs (the host's thread with async epochs,
	// the render thread without).
	struct RunLease;
	mutable std::mutex m_leaseMutex;
	std::vector<std::unique_ptr<RunLease>> m_leaseStore;     // every lease made, by index
	std::unique_ptr<std::atomic<RunLease*>[]> m_leaseTable;  // the same, read without the lock (Runtime::kMaxSlots entries)
	std::vector<uint32_t> m_freeLeases;                      // retired live leases, reused last in first out
	std::vector<RunLease*> m_submittedLeases;                // submitted and not retired, in submission order
	uint32_t m_leasesInFlight = 0, m_leasesPeak = 0;
	// Each revision-driven epoch's published copies' leases, framesInFlight of them, made at the epoch's first use and kept for
	// the host's life, so a copy's LatchBlock regions stay at its index (RunRef::Copy).
	std::vector<std::pair<uint32_t, std::vector<RunLease*>>> m_copyLeases;
	// Each revision-driven epoch's staging leases, one per published copy (EpochStagingRun), made with the copies and never run.
	std::vector<std::pair<uint32_t, std::vector<RunLease*>>> m_stagingLeases;
	// Each live epoch's kept copies' leases (with Desc::reuseRecordings), made as its runs need them and kept for the host's life.
	std::vector<std::pair<uint32_t, std::vector<RunLease*>>> m_liveCopyLeases;
	// SetKeptEpochs, and each epoch instance's kept copies' leases (framesInFlight + 1, made on first use and kept for the host's
	// life), the copy its next run takes, and its runs' outcomes since TakeKeptStats.
	std::vector<uint32_t> m_keptEpochs;
	// m_keptEpochs for other threads (RecordStagedCopies), under m_configMutex.
	std::vector<uint32_t> m_keptEpochsShared;
	// Grown and filled under m_leaseMutex: RecordStagedCopies reads it on the building thread. Each instance has two sets of
	// copies (m_syncCopySets): its runs take the current one (m_syncCopyLeases), and a staging by run records into the other, whose
	// last runs are long done by the attach. Its first run then takes copy 0 of that set without waiting for the GPU.
	std::vector<std::vector<RunLease*>> m_syncCopyLeases;
	std::vector<std::array<std::vector<RunLease*>, 2>> m_syncCopySets;
	std::vector<uint8_t> m_syncCopySet;
	std::vector<uint64_t> m_syncCopyNext;
	// Graphs whose copies RecordStagedCopies recorded by run, with the set they were recorded into (under m_leaseMutex), and the
	// graph each instance's copies last served (owner thread): a graph's first TakeSyncCopy starts its copies at copy 0 of that set
	// when they are free.
	struct StagedByRun {
		const RenderGraph* graph = nullptr;
		uint8_t set = 0;
	};
	std::vector<StagedByRun> m_stagedByRun;
	std::vector<const RenderGraph*> m_syncCopyGraph;
	StagedRecordings RecordStagedRuns(EpochGraph& graph, std::span<const UpdateExecutionContext> runs, bool everyCopy);
	std::vector<KeptStats> m_keptStats;
	// The submission thread adds to m_keptStats (Desc::executeOnSubmissionThread).
	std::mutex m_keptStatsMutex;
	uint32_t m_keptAudit = 0;
	bool m_keptBatchReuse = false;
	// The next kept copy's lease of the instance, open for its run. Its last run is waited for and retired first if it is not yet.
	RunLease& TakeSyncCopy(size_t index);
	// The sync path's frame pacing: its runs of the last framesInFlight frames, by position.
	std::vector<RunLease*> m_syncLeases;
	// The submission each position's run had (RunLease::submission). A lease is taken again once its run retired: a pointer whose
	// lease now holds another submission names a newer run, which must not be waited for (that waited each epoch for the one
	// before it, in the same frame, and the GPU ran dry between the epochs' graphs).
	std::vector<uint64_t> m_syncSubmissions;
	// Each epoch instance's executions so far, and the position this execution paces on (framesInFlight per instance).
	std::vector<uint64_t> m_syncExecutions;
	size_t m_syncPosition = 0;
	// Desc::executeOnSubmissionThread (owner thread): the pending part of each position's run, and of each instance's last
	// execution. Its passed flag says the thread has finished the execution: its lease then holds the run's points.
	std::vector<std::shared_ptr<GpuPoint::Pending>> m_syncPending;
	std::vector<std::shared_ptr<GpuPoint::Pending>> m_epochPending;
	// Waits until the thread has passed a queued execution (no wait once it has). why names the wait in SubmitThreadStats.
	void WaitExecutionPassed(const std::shared_ptr<GpuPoint::Pending>& pending, const char* why);
	// The instance's last execution, before something on this thread touches the graph's execution state.
	void WaitEpochPassed(size_t index, const char* why);
	// Whether a lease's run is still queued on the submission thread. Owner thread.
	static bool LeaseQueued(const RunLease& lease) noexcept;
	// The rest of ExecuteFrame with Desc::executeOnSubmissionThread: an execution handed to the thread, and what the thread does.
	struct ExecutionEntry;
	// Submission thread: false when the execution failed (the epoch's next ExecuteFrame throws it).
	bool FinishExecution(ExecutionEntry& entry);
	// Adds a kept epoch's run to its KeptStats, with m_keptStatsMutex held.
	void AddKeptRun(size_t index, const KeptRun& run);
	// What the thread reports back. Under m_threadExecutionsMutex.
	std::mutex m_threadExecutionsMutex;
	std::vector<SubmittedExecution> m_threadExecutions;
	// A failure on the thread, by instance: the epoch's next ExecuteFrame throws it (EpochFailedError), unless the build that failed
	// was replaced since.
	struct ThreadFailure {
		uint64_t buildGeneration = 0;  // the failed execution's build
		std::string error;
	};
	std::vector<std::optional<ThreadFailure>> m_threadFailures;
	// Opens a live lease (or, at Runtime::kMaxSlots, null). With m_leaseMutex held.
	RunLease* OpenLeaseLocked(bool external);
	// Opens a live lease. At Runtime::kMaxSlots in flight, waits for the oldest sealed run and retires it first (throws when none
	// is sealed). Then sizes the statistics ranges for its index. The thread that retires runs.
	RunLease& OpenLease(Async* state);
	// The published copies' leases of the epoch, made on first use. The thread that retires runs.
	std::vector<RunLease*>& CopyLeases(uint32_t epoch);
	// The run's GPU work is done: its statistics read back (the completed-frame callback), then its memory freed. The thread
	// that retires runs; state: the async state whose pools gave its lists (null on the sync path).
	void RetireLease(RunLease& lease, Async* state);
	// Frees what the lease holds (arena regions, upload lists, keep-alives) and returns it: to the free list, or idle for a copy.
	void ReleaseLease(RunLease& lease, Async* state);
	// Retires every submitted lease whose points are reached, and reports the retired submissions (the retired callback).
	// Returns how many it retired.
	size_t RetireReachedLeases(Async* state);
	// Every submission numbered this or less has completed: below the oldest submitted lease whose points are not reached, or seen
	// (the newest submission retirement knows of) when there is none. With m_leaseMutex held.
	uint64_t RetiredSubmissionsLocked(uint64_t seen) const;
	uint64_t m_retiredReported = 0;
	// Every graph follows it, staged and detached ones too (RenderGraph::Impl::FollowPersistentRecordingTimestampMode).
	const std::shared_ptr<std::atomic<RecordingTimestampMode>> m_recordingTimestamps =
		std::make_shared<std::atomic<RecordingTimestampMode>>(RecordingTimestampMode::Off);
	std::atomic<bool> m_boundaryOverridden{false}, m_boundaryEntry{false}, m_boundaryExit{false};
	std::atomic<bool> m_scheduleTrace{false};
	bool m_explicitBuilds = false;
	uint64_t m_frameNumber = 0;
	// Called on the async host's thread while the owner thread may set others: each is replaced whole. Null: none.
	std::atomic<std::shared_ptr<const CompletedFrameCallback>> m_completedFrame;
	std::atomic<std::shared_ptr<const RetiredCallback>> m_retired;
	uint64_t m_submissions = 0;  // submitting thread (SubmissionsMade)
	// Every graph follows it, staged and detached ones too (RenderGraph::Impl::FollowGpuPassRanges).
	const std::shared_ptr<RenderGraph::Impl::GpuPassRangeSource> m_gpuPassRanges = std::make_shared<RenderGraph::Impl::GpuPassRangeSource>();
	FrameTimings m_lastTimings{};
	uint64_t m_lastHostFrame = 0;
	std::shared_ptr<rhi::TimelinePtr> m_frameWaitTimeline;  // SetFrameWaitTimeline
	uint64_t m_frameWaitValue = 0;
	mutable std::mutex m_sealedMutex;  // SealedPoint is read on other threads
	GpuPoint m_sealed;
	GpuPoint m_sealedPassed;  // the last seal the submission thread passed (PassedSealedPoint)
	// Seals the submission thread has passed. The lease logic reads it: a run is flushed once a seal after it was passed.
	std::atomic<uint64_t> m_seals{0};
	// SealSubmitted calls, queued seals included (Seals). The render owner's commits take it: the seals queued before them.
	std::atomic<uint64_t> m_sealsPushed{0};
	// Where a seal is passed: on the submission thread for a queued seal (a_marker set), else on the calling thread.
	void PassSeal(const std::shared_ptr<GpuPoint::Pending>& a_marker);
	// CommitRelocations without the owner check, for SealSubmitted.
	size_t CommitRelocationsNow();
	// ReportBlocks: the memory the graphs, the tickets and the recordings keep. Owner thread, the host's thread held still.
	void ListKept(relocation::Keepers& keepers);
	relocation::BlockReport ReportBlocksNow();
	void LogBlockReport();
	double m_blockReportSeconds = 0;  // ORG_BLOCK_REPORT, 0 without it
	std::chrono::steady_clock::time_point m_blockReportAt{};  // the next one
	// Submitting thread: an admitted ticket of a_segment, and the frame's end (the seal).
	uint64_t m_buildGeneration = 0;
	std::unique_ptr<Async> m_async;
	EpochFailedCallback m_epochFailed;
	// Failures not handed to the callback yet: the host's thread and the owner thread both report them.
	std::mutex m_failureMutex;
	std::vector<EpochFailure> m_failures;
	// Recording requests (RequestEpochRecording) and the wake of the host's thread: the host's lifetime, never a build's, so a
	// requester on any thread never touches the async state a build replaces.
	struct RecordingQueue;
	std::unique_ptr<RecordingQueue> m_recordingQueue;
	std::unique_ptr<rhi::CompletionWait> m_completionWake;
	bool m_ending = false;  // the destructor: requests still queued are dropped without their callbacks
	// A failed/uncertain GPU completion cannot release submitted owners during
	// a graph rebuild. Keep them until device teardown has stopped execution.
	// Under m_uncertainOwnersMutex: the submission thread adds to them too (FinishTicket, a failed async submission).
	std::mutex m_uncertainOwnersMutex;
	std::vector<std::shared_ptr<const void>> m_uncertainExecutionOwners;
	std::vector<std::shared_ptr<void>> m_uncertainUploadOwners;
	void KeepUncertainOwners(std::shared_ptr<const void> execution, std::shared_ptr<void> uploads);
	// Submitting thread: CurrentRun's sources.
	RunRef m_syncRun{}, m_asyncRun{};
	// The caller's update context during ExecuteFrame(const UpdateExecutionContext&), null otherwise.
	const UpdateExecutionContext* m_frameContext = nullptr;
	std::optional<RunRef> m_externalRun;
	std::optional<RunRef> m_heldRun;  // UseRun's, until EndHeldRun
	// m_heldRun changes: the calling thread's latch write window moves with it (LatchBlock::OpenWrites).
	void HoldRun(std::optional<RunRef> run) noexcept {
		if (m_heldRun) LatchBlock::CloseWrites(m_heldRun->lease);
		m_heldRun = run;
		m_heldRunThread.store(run ? ThisThread() : 0, std::memory_order_relaxed);
		if (m_heldRun) LatchBlock::OpenWrites(m_heldRun->lease);
	}
	// The threads that set CurrentRun's sources, 0 when unset. CurrentRun answers with the calling thread's own run, and reads a
	// source only when the calling thread set it, so a call from another thread never takes a run that thread is writing.
	std::atomic<uint32_t> m_heldRunThread{0};      // HoldRun
	std::atomic<uint32_t> m_externalRunThread{0};  // BeginExternalRun, until EndExternalRun
	std::atomic<uint32_t> m_submittingThread{0};   // CommitTicket, during beforeSubmit
	std::atomic<uint32_t> m_preparingThread{0};    // ExecuteFrame, during beforePrepare
	static uint32_t ThisThread() noexcept { return CurrentThreadNumber(); }
	// Submitting thread, with async epochs: what releases at an external run's start retired, handed to the host's thread with the
	// next submission (its driver frees take the device's memory locks).
	std::vector<std::shared_ptr<void>> m_externalRetired;
	std::vector<uint32_t> m_asyncEpochs;  // restarted with these after a rebuild
	std::vector<uint32_t> m_revisionEpochs;
	std::vector<uint32_t> m_stagedEpochs;  // SetStagedEpochs
	std::vector<std::pair<uint32_t, uint32_t>> m_ticketsAhead;  // SetEpochTicketsAhead: (epoch, most)
	std::vector<uint32_t> m_privateAliasEpochs;  // SetPrivateAliasEpochs, under m_configMutex
	std::vector<FramePosition> m_framePositions;         // SetFramePositions, under m_configMutex
	std::shared_ptr<FrameAliasArena> m_frameAliasArena;  // made by SetFramePositions, under m_configMutex
	// AddFrameTransients: the groups, their derived spans and reservations. Shared with each placement's owner, which removes its
	// group when it goes.
	struct FrameTransients;
	std::shared_ptr<FrameTransients> m_frameTransients;  // made by SetFramePositions, under m_configMutex
	// A graph's plan reports what its passes use (RenderGraph::Impl::SetFrameTransientObserver). lane: the epoch's lane in the frame
	// arena (its own transients' ranges), 0 for none.
	void NoteFrameTransientUses(uint32_t epoch, uint32_t position, uint32_t lane, std::span<Resource* const> resources);
	// SetFramePlacement's settings, under m_configMutex. The repeated epochs given to m_framePlacement add the epochs with
	// several tickets ahead (ApplyFramePlacementSettings).
	FramePlacementSettings m_framePlacementSettings;
	void ApplyFramePlacementSettings();
	// Owner thread: the frame placement's memory breakdown (FramePlacement::LogMemory), with which version each graph placed from.
	void LogFramePlacementMemory() const;
	// The frame-wide placement: summaries, the worker and its versions. Made with the host. Graphs hold it weakly.
	std::shared_ptr<FramePlacement> m_framePlacement;
	std::vector<uint32_t> m_externalEpochs;  // SetExternalEpochs; set on every build's graph
	bool m_inlineAtExecution = false;        // SetInlineAtExecution; set on every build's graph
	// SetLateRecording; read by the committing thread. The recorder is made at the first switch away from Inline.
	GraphHost::LateRecording m_lateRecording = GraphHost::LateRecording::Inline;
	std::unique_ptr<LateRecorder> m_lateRecorder;
	std::shared_ptr<ExternalEpochExecution> m_externalExecution;  // submitting thread: the last external SubmitEpoch's
	// Submitting thread: the external executions issued and not yet settled (every segment executed or signalled unexecuted).
	// One its caller dropped unsettled is signalled unexecuted when the next one is made, and at StopAsync: the graphs' timelines
	// wait for those signals, and teardown with them. One still held is its caller's to settle.
	struct IssuedExternalExecution {
		std::weak_ptr<ExternalEpochExecution> execution;
		std::shared_ptr<ExternalEpochExecution::Progress> progress;
	};
	std::vector<IssuedExternalExecution> m_issuedExternal;
	// Signals unexecuted the unsettled segments of the issued executions their callers dropped.
	void SettleDroppedExternalExecutions();
	// Claims segments [from, to) of `progress` in order and submits each as unexecuted: no lists, its waits and signals.
	void SubmitUnexecutedSegments(ExternalEpochExecution::Progress& progress, size_t from,
		std::span<const ExternalEpochExecution::SegmentPoints> segments);
	std::shared_ptr<const EpochRecording> m_chosenRecording;  // submitting thread: UseEpochRecording's, until SubmitEpoch takes it
	// Submitting thread, during SubmitTicket's beforeSubmit: the ticket being submitted.
	const RenderGraph::Impl::PersistentTicket* m_submittingTicket = nullptr;
	// Submitting thread, during ExecuteFrame's beforePrepare.
	bool m_inBeforePrepare = false;
	// CurrentRun() outside every run window: logs it (rate-limited). `elsewhere`: another thread has a run window open.
	void NoteCurrentRunFallback(bool elsewhere = false) const noexcept;
	std::shared_ptr<void> m_submissionContext;  // submitting thread: SetSubmissionContext's
	void* m_finishingContext = nullptr;         // the finishing thread, during FinishTicket: its ticket's context
	AsyncStats m_asyncStats{};
	void StartAsync();
	void StopAsync();
	// Owner thread, async epochs running: the instances are given back by the host's thread (their tickets abandoned, their recording
	// requests dropped), which holds still while they are built again, and handed back. The other epochs keep their tickets.
	void RebuildAsyncInstances(std::span<const size_t> indices);
	// The same, with replace(index) in place of BuildInstance. replace returns true when the instance's graph was replaced.
	void ReplaceAsyncInstances(std::span<const size_t> indices, const std::function<bool(size_t)>& replace);
	// Owner thread, async epochs running: the host's thread lets go of the instances to detach and holds still while work runs on
	// this thread (a build, an attach, a release of every retired graph: they change services every graph shares).
	void HoldAsync(std::span<const size_t> detach, const std::function<void()>& work);
	// Host thread: prepares the epoch's next ticket. reprepare: a stale ticket's run lease, prepared again (its latch regions were
	// written); otherwise a new lease, or for a revision-driven epoch a published copy's (TakeCopyLease).
	void PrepareTicket(Async& state, uint32_t epochIndex, RunLease* reprepare);
	// Host thread, after a stale ticket's replacement: the epoch's queued tickets that are no longer current are abandoned and
	// their leases freed, so the render thread does not find them stale one by one.
	void DropStaleTickets(Async& state, uint32_t epochIndex);
	// Host thread, on each pass: every epoch's kept recordings that bound a backing a move left behind go, and so do the tickets
	// prepared ahead for an epoch that has stopped running. Nothing else would free that memory before the epoch's next run, which
	// may not come. Two loads while nothing was left behind.
	void DropSuperseded(Async& state);
	// Host thread: gives up tickets taken out of the epoch's queue, with their leases.
	void AbandonTickets(Async& state, uint32_t epochIndex, std::span<const std::shared_ptr<RenderGraph::Impl::PersistentTicket>> tickets);
	// Host thread: the published copy a revision-driven epoch's next ticket takes: an idle one, else the least recently submitted
	// one whose last run is done or sealed (waited for here: never a run that may still be in the host's stream). Null when every
	// copy holds an unsealed run that is not done: the copies are busy until the next seal or one of their runs completes.
	RunLease* TakeCopyLease(Async& state, uint32_t epochIndex);
	// Host thread: the kept copy a live epoch's next run takes (with Desc::reuseRecordings). An idle copy whose kept recording is
	// still of the epoch's graph comes first, then any idle copy, then a new copy (up to Desc::liveCopiesMost), then the least
	// recently submitted copy whose last run is sealed (waited for here). Null when none of these exists.
	RunLease* TakeLiveCopy(Async& state, uint32_t epochIndex);
	bool AdvanceRecordingRequests(Async& state);
	// Host thread: records the copies a capture asked for (capture::ContentsSession). For each epoch still without them, the recording its
	// next run submits is recorded once more, with copies.
	void AdvanceContents(Async& state);
	// Spends the request's bytes on the epochs known to run. False until each has shown the recording it submits.
	bool DecideContents(Async& state);
	// The same for one recording, for the epoch's prepared ticket.
	void RecordContents(Async& state, uint32_t epochIndex, capture::ContentsSession::Epoch& entry, const std::shared_ptr<const EpochRecording>& of);
	// Host thread: admits the recording's copy for the ticket's run as one of the revision ticket's candidates.
	void AddRevisionCandidate(Async& state, uint32_t epochIndex, RenderGraph::Impl::PersistentTicket& ticket, const EpochRecording& recording);
	void SubmitTicket(Async& state, uint32_t epochIndex, std::shared_ptr<RenderGraph::Impl::PersistentTicket> ticket,
		const FrameCallback& beforeSubmit, std::shared_ptr<const void> resourceOwner = {}, std::shared_ptr<const EpochRecording> recording = {});
	// A submission in two parts. CommitTicket runs on the render thread: the caller's commit (beforeSubmit), the recording
	// choice, and the revision check with its re-preparation, which all read the caller's state. An external ticket's execution
	// is made there too, for the caller to take at once. FinishTicket does the rest, in the same order as before: the upload
	// lists, the admission, the submission (an external ticket's segments added to its execution) and the post to the host's
	// thread.
	struct TicketCommit;
	TicketCommit CommitTicket(Async& state, uint32_t epochIndex, std::shared_ptr<RenderGraph::Impl::PersistentTicket> ticket,
		const FrameCallback& beforeSubmit, std::shared_ptr<const void> resourceOwner, std::shared_ptr<const EpochRecording> recording);
	// timings and stats: where its times and counts go (the render thread's own, or the submission thread's).
	// carry and carryOut: the submission thread's group of tickets (RenderGraph::Impl::SubmitPersistentTicket's). posts: the ticket's
	// completion message goes there instead of to the host's thread, for the caller to post once the group's held submission is
	// on its queue.
	struct DeferredPosts;
	void FinishTicket(Async& state, TicketCommit& commit, FrameTimings& timings, AsyncStats& stats, RenderGraph::Impl::SubmitCarry* carry = nullptr,
		bool carryOut = false, DeferredPosts* posts = nullptr);
	// The submission thread (Desc::submissionThread): its queue, made with the host and stopped first by its destructor.
	struct SubmitQueue;
	std::unique_ptr<SubmitQueue> m_submitQueue;
	// With Desc::executeOnSubmissionThread: the graphs' external clients queue submissions made off the thread behind it
	// (ExternalSubmitRouter, O-M7-3). Made with the host, closed when the thread stops.
	struct ExternalRouter;
	std::shared_ptr<ExternalRouter> m_externalRouter;
	// The submission thread's held group of batches (RenderGraph::Impl::SubmitCarry), across the tickets of one group.
	std::shared_ptr<RenderGraph::Impl::SubmitCarry> m_submitCarry;
	// SubmittedPoint's values now: every queue's last value handed out.
	GpuPoint SubmittedPointNow() const;
	// The thread's counts (FinishTicket's stats there), added to TakeAsyncStats.
	std::mutex m_threadStatsMutex;
	AsyncStats m_threadStats{};
	void RunSubmitThread();
	void StopSubmitThread();
	// Render owner: hands a committed ticket to the thread. Waits for room when the queue is full.
	void EnqueueTicket(Async& state, TicketCommit commit);
	// Submission thread: records the first failure. SubmitEpoch throws it from then on, and PollEpochFailures reports it.
	void FailSubmitThread(Async& state, uint32_t epochIndex, const std::string& error);
	// Throws the thread's failure, if it failed.
	void ThrowIfSubmitThreadFailed() const;
};

}  // namespace org
