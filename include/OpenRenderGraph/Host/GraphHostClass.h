#pragma once

// GraphHost's calls. What they take and return is declared here and defined by the header of its use:
// - Host/HostOptions.h: what a host is made with,
// - Host/GpuPoint.h: points of the GPU's progress, for waits and retirement,
// - Host/EpochBuilds.h: detached builds, attaching and failures,
// - Host/EpochRecording.h: recordings made ahead for a revision,
// - Host/HostFramePlacement.h: the epochs' places in the frame and the frame placement,
// - Host/HostStatistics.h: counters and timings.
// Host/HostAccess.h gives the calls a pass or a service makes, without this header. OpenRenderGraph/GraphHost.h includes everything.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <rhi.h>

#include "Render/RenderGraph/KeptStateStore.h"
#include "Render/RenderGraph/ModuleBindings.h"
#include "Render/RenderGraph/RenderGraphTypes.h"
#include "Render/RunRef.h"

namespace org::relocation { struct BlockReport; }

namespace org::runtime {
class IDescriptorService;
class IStatisticsService;
class IUploadService;
class ResourceCleanupQueue;
}

namespace org {

namespace capture { struct ContentsSession; }
class ExternalEpochExecution;
class FrameAliasArena;
class IVersionedResource;
class ResolverCaptureContext;
class PersistentAliasArena;
class PixelBuffer;
class Runtime;
struct IHostExecutionData;
struct IRenderGraphExtension;
struct PlacementSummary;
struct ResourceIdentifier;
struct UpdateExecutionContext;
struct FramePlacementHeapInfo;
class FramePlacementVersion;

class EpochGraph;
enum class AttachRefusal : uint8_t;
struct AttachResult;
struct EpochAttachStats;
struct EpochBuilds;
struct EpochCopiesBusyError;
struct EpochFailedError;
struct EpochFailure;
struct EpochFramePlacementUse;
struct EpochRecording;
struct EpochRecordingDropped;
struct FramePlacementSettings;
struct FramePosition;
struct FrameTransientGroup;
struct FrameTransientInfo;
struct GpuPoint;
struct HostAsyncStats;
struct HostDesc;
struct HostFrameTimings;
struct HostKeptStats;
struct HostRunMemoryStats;
struct HostSubmitThreadStats;
struct HostSubmittedExecution;
struct StageResult;
struct StagedRecordings;
using EpochRecordingCallback = std::function<void(std::shared_ptr<const EpochRecording>, std::exception_ptr)>;

// Drives persistent (static) execution for an application that embeds ORG in its own renderer, for example a host that
// adopted another API's device. It owns what every such embedding needs and nothing application-specific (the device,
// task service, services and retirement are the Runtime's, which the host is given):
//   - one graph per host epoch (Desc::epochOrder), or one graph without epochs. Each is built from the registered
//     extension factories and takes only its epoch's passes and the untagged ones (RenderGraph::SetPassEpochFilter), so
//     it compiles, admits and executes that epoch alone, and one epoch's rebuild leaves the others running,
//   - one timeline per queue, shared by every graph (RenderGraph::SetSharedQueueTimelines): an epoch's work on a queue
//     needs no wait on an earlier epoch's work there, as with one graph,
//   - the built-in upload pass (submitted through the graph's external client ahead of each execution),
//   - persistent execution with the requested external queue boundary,
//   - rebuilding graphs from the registered extension factories on request,
//   - synchronous per-frame Update + Execute (Execute submits before returning),
//   - run leases: each run (an execution, or a ticket's submission) holds a lease for what it uses beyond its recording
//     (its upload lists, frame arena regions, statistics range, upload pages and keep-alives). The lease retires once the
//     run's GPU work is done, and what it held is freed then (CurrentRun, RecordingContext::Run),
//   - an orderly shutdown that waits only for the graphs' own work.
//
// Backpressure. The only blocking wait for the GPU is frame pacing: ExecuteFrame waits for the run of its position
// framesInFlight frames back, and a host that runs async epochs paces its own frames. Leases never wait for a run of the
// current frame: a host that holds its submissions in a stream until the frame's end (an external queue boundary,
// another API's in-stream epochs) has not handed those runs to the device yet, so the wait would never end. When something runs
// dry, it waits only for a run behind a seal (SealSubmitted), or it grows.
// Not thread-safe: all calls come from the host's render thread. With async epochs (SetAsyncEpochs) the host
// runs one thread of its own that owns the graphs from then on; the render thread submits, and builds a graph only
// while the host's thread has let go of it.
//
// Owner thread. The calls marked "Owner thread" are checked when GraphHost.cpp is built with ORG_THREAD_CHECKS (on by
// default without NDEBUG): a call from another thread logs the call and both threads, then aborts. The first checked call
// claims the host for its thread. An application whose render thread changes moves it with SetOwnerThread.
class GraphHost {
public:
	using Desc = org::HostDesc;

	using ExtensionFactory = std::function<std::unique_ptr<IRenderGraphExtension>()>;

	explicit GraphHost(Desc desc);

	~GraphHost();
	GraphHost(const GraphHost&) = delete;
	GraphHost& operator=(const GraphHost&) = delete;

	// Extensions are instantiated from their factories each time a graph is (re)built, once per graph, so they may size
	// resources from current host state. Each graph takes the passes of its own epoch from them.
	// epochs: the epochs whose graphs the extension is made into (empty, or one of them persistent::AllEpochs: every graph).
	// An extension whose passes and registered resources only some epochs use names them: the other epochs' graphs never
	// make it, and adding it again, or removing it, rebuilds only its epochs' graphs. Adding or removing one without epochs
	// rebuilds every graph.
	// bindings: how the extension's own resource names, anchors and epochs map to the host's (ModuleBindings.h). Each graph
	// the extension is made into applies them to its instance. Empty: its names are used as they are. Changing them means
	// adding the extension again, which rebuilds its graphs.
	void AddExtension(std::string id, ExtensionFactory factory, std::vector<uint32_t> epochs = {}, ModuleBindings bindings = {});
	void RemoveExtension(const std::string& id);
	// Kept state (KeptStateStore.h): what an extension keeps across the graphs the host builds, keyed by its id. An extension asks
	// for its own with RenderGraph::KeptState(*this); every graph the host builds shares the host's store. A host may read or
	// seed an entry here. RemoveExtension keeps it: a host that removes and adds its extensions again to change the set keeps
	// their state. DropKeptState drops it, on device loss or when the module goes for good. Any thread.
	template<class T>
	std::shared_ptr<T> KeptState(std::string_view id) { return KeptStates().Get<T>(id); }
	void DropKeptState(std::string_view id) { KeptStates().Drop(id); }
	// The render extent of the graphs built from now on (RenderGraph::GetRenderExtent): what modules size their Frame exports
	// from. It does not request a rebuild: a host that renders at another size builds its graphs again anyway. Any thread; a
	// build takes the value when it starts.
	void SetRenderExtent(RenderExtent extent);
	RenderExtent GetRenderExtent() const;
	/** @brief Whether an extension is registered under id (AddExtension). Owner thread. */
	bool HasExtension(std::string_view id) const noexcept;

	// Every graph is built again before its next execution or submission. reason: why, named in the build's log line
	// ("GraphHost: epoch N's graph built again ... why: ..."); requests with the same reason are counted together.
	void RequestRebuild(std::string_view reason = {}) noexcept;
	// The epoch's graph alone is built again; the others keep running as built. With async epochs, the epoch's ticket is given
	// back and its graph replaced at its next submission (or BuildIfRequested), and the old graph is released once its own
	// submitted work completes, without waiting for it. An epoch the host does not have is ignored.
	void RequestRebuild(uint32_t epoch, std::string_view reason = {}) noexcept;
	/**
	 * @brief The graphs that looked id up by name (RenderGraph::LookedUp, found or not) are built again; the others keep theirs.
	 * For a name whose meaning changed without anything being dropped: a resource registered under a new name, which no graph that
	 * never asked for it needs. A graph that still holds a resource being dropped needs RequestRebuild instead.
	 *
	 * Staged graphs count too. A build in progress, or one its caller still holds, is asked at its staging or attach: when it
	 * looked id up, its epoch's rebuild stays requested then. A build that failed counts until a graph of its epoch whose build
	 * started later is attached: BuildIfRequested's, or one its caller gave to StageEpochGraph or AttachEpochGraph, which refuse
	 * it. Owner thread. Returns how many epochs were marked now.
	 */
	size_t RequestRebuildFor(const ResourceIdentifier& id, std::string_view reason = {}) noexcept;
	// Pass and barrier-batch timestamps in the recordings kept across frames (RenderGraph::Impl::SetPersistentRecordingTimestamps),
	// off by default: read back with the other pass timestamps (IStatisticsService::GetCompletedTimestamps, in the completed
	// frame callback). Every recording made after a change has the new mode. A change requests a rebuild, so the kept
	// recordings (a revision's epochs) are recorded again with them, or without; until that build they stay as they were
	// recorded, and a graph built or staged before the change stays valid.
	// With RecordingTimestampSwitch::RecordAgain nothing is built. A recording from RequestEpochRecording stays valid and is
	// submitted as before; the caller asks for another when EpochRecordingTimestampsCurrent says it is of the old mode.
	void SetRecordingTimestamps(bool enabled) noexcept {
		SetRecordingTimestampMode(enabled ? RecordingTimestampMode::Passes : RecordingTimestampMode::Off);
	}
	// Per pass (Passes) or one range per kept list (Lists; RenderGraph::Impl::SetPersistentRecordingTimestampMode).
	void SetRecordingTimestampMode(RecordingTimestampMode mode, RecordingTimestampSwitch how = RecordingTimestampSwitch::Rebuild) noexcept;
	/** @brief Any thread: the mode new recordings are made with. */
	RecordingTimestampMode CurrentRecordingTimestampMode() const noexcept;
	bool RecordingTimestamps() const noexcept;
	// Diagnostics: the external queue boundary's entry and exit barriers in place of Desc::queueBoundary's, from the next build
	// (dropping them is unsafe: the graphs' first and last accesses are then unordered against the host's work).
	void SetQueueBoundary(ExternalQueueBoundary boundary) noexcept;
	// Schedule introspection (RenderGraph::SetScheduleTraceEnabled) on every graph and on every graph built after, so it
	// survives rebuilds. Host thread (it reads the current graphs); read the snapshots through Graph(epoch).
	void SetScheduleTraceEnabled(bool enabled) noexcept;
	bool ScheduleTraceEnabled() const noexcept;

	// Explicit builds: a rebuild requested (an extension added or removed, RequestRebuild) waits for the caller's build point,
	// BuildIfRequested; until then every execution, submission and preparation runs the graphs as built, whose extensions keep
	// the state they were made with. For a caller that decides once a frame what its recordings cover (RequestEpochRecording,
	// UseEpochRecording): a recording of the current build stays its tickets' until that point. Without, the next execution or
	// submission of an epoch builds its graph (the default). A graph is built whenever there is none.
	void SetExplicitBuilds(bool explicitBuilds) noexcept;
	// Owner thread: builds every graph whose rebuild was requested (or that has none); true when it built one. With async epochs,
	// the other epochs keep their tickets.
	bool BuildIfRequested();
	// A rebuild was requested and has not been built (with explicit builds, until BuildIfRequested).
	bool RebuildRequested() const noexcept;
	/** @brief Owner thread: a rebuild of the epoch's graph was requested, and no build or attach has answered it yet. */
	bool RebuildRequested(uint32_t epoch) const noexcept;
	/**
	 * @brief Owner thread: how many rebuilds of the epoch's graph were requested so far (0 for an epoch the host does not have). It only
	 * grows. An application that builds with BuildEpochGraph compares it across a build: a request made after the build started is not
	 * answered by attaching it.
	 */
	uint64_t RebuildRequests(uint32_t epoch) const noexcept;
	/** @brief Owner thread: the reasons of the epoch's rebuild requests not answered yet, each with its count ("" with none). */
	std::string RebuildReasons(uint32_t epoch) const;

	using EpochGraph = org::EpochGraph;
	// Application-driven builds. The two primitives below let an application build an epoch's graph wherever it likes (a worker
	// thread of its own) while the host keeps running the old one, and attach it at a point it chooses. The policy is the
	// application's: which thread builds, when, what supersedes what, and what a failure does. RequestRebuild and
	// BuildIfRequested stay the synchronous path.
	/**
	 * @brief Any thread: builds a new graph for the epoch and returns it detached. The host and its graphs are not touched: the old
	 * graph keeps running, preparing and submitting meanwhile.
	 *
	 * A detached build lowers each versioned texture for its reshaped version when one is pending, else for the current one
	 * (VersionedResource, "Array-size versions"). Its preparations bind that version until it is current.
	 *
	 * It does everything the host's own build does: the extensions made for the epoch, the shared queue timelines, the epoch
	 * filter, external epochs, the alias arena, the settings, CompileStructural and Setup. It also does the work the first
	 * preparation would do inline. It lowers every pass, waits for the passes' pipelines, and builds and installs the first schedule.
	 * So AttachEpochGraph only swaps. The alias placement waits for the graph's first preparation (on the host's thread with async
	 * epochs): it re-materializes transients the epoch's running graph shares. The steps that touch objects every graph shares (the statistics
	 * query heap, the host's upload pass, the upload service's registry) wait for the attach.
	 *
	 * The extension factories run on the calling thread (see "Extension factories" in persistent-epochs.md). Builds of different
	 * epochs may run in parallel. Two builds of one epoch may run in parallel too, each making a graph of its own. A graph can be
	 * attached only if its build started after the build of the graph the epoch runs. A build that throws returns a graph that
	 * is not Built(), with the error. Throws std::invalid_argument for an epoch the host does not have. The host must outlive
	 * the call. The build blocks while its pipelines compile on the runtime's task service, so call it from a thread of your own
	 * (or a pool with workers to spare), never from the last free worker of a small pool.
	 */
	std::unique_ptr<EpochGraph> BuildEpochGraph(uint32_t epoch, std::string_view reason = {});
	/**
	 * @brief As above, with the context the build captures its resolvers' declarations in. An application whose resolvers read
	 * a publication of its own (a frame's manifest) gives the one the build is made for; the build then lowers versioned
	 * textures for their current versions, as a frame with that context would. Null: the reshaped versions, as above.
	 */
	std::unique_ptr<EpochGraph> BuildEpochGraph(uint32_t epoch, std::string_view reason,
		std::shared_ptr<const ResolverCaptureContext> captureContext);
	/**
	 * @brief As above, for a frame placement the host proposed (ProposedFramePlacement): the graph places from it, and attaching it
	 * adopts it. Null: the one the host runs.
	 */
	std::unique_ptr<EpochGraph> BuildEpochGraph(uint32_t epoch, std::string_view reason,
		std::shared_ptr<const ResolverCaptureContext> captureContext, std::shared_ptr<const FramePlacementVersion> placement);
	using AttachRefusal = org::AttachRefusal;
	/** @brief A short fixed name for the reason, for counters and logs. */
	static const char* AttachRefusalName(AttachRefusal refusal) noexcept;
	using AttachResult = org::AttachResult;
	/**
	 * @brief Owner thread, where the epoch is not being submitted: attaches a graph BuildEpochGraph made. On success `graph` is
	 * taken. Otherwise it stays with the caller, who drops it or builds again.
	 *
	 * The swap is small. The old graph stops and is released once the work it submitted completes (no device wait). The epoch's
	 * failure is cleared and its build generation moves (BuildGeneration). With async epochs the host's thread drops its
	 * unsubmitted tickets of the old graph. The host's thread is held only for the swap and the shared setup steps, never for a
	 * build. A rebuild requested before the build started is answered. One requested since stays requested.
	 *
	 * Rejected, with a reason, when:
	 * - the build failed,
	 * - the host's configuration changed since the build started: an extension of the epoch added or removed, its epoch made
	 *   external or not, the frame-wait timeline, the queue boundary, DestroyGraph,
	 * - the epoch runs, or has staged, a graph whose build started after this one's.
	 */
	AttachResult AttachEpochGraph(std::unique_ptr<EpochGraph>& graph);
	using StageResult = org::StageResult;
	/**
	 * @brief Staged builds: a built graph the host's thread records for before it runs (persistent-epochs.md, "Staged graphs").
	 *
	 * Owner thread, where the epoch is not being submitted. The graph is checked as AttachEpochGraph checks it, then handed to the host's
	 * thread as the epoch's staged graph. The attached graph keeps preparing and submitting. A recording request that names the staged
	 * generation (RequestEpochRecording's generation) is recorded on the staged graph. Its recording is current once
	 * AttachStagedEpochGraphs swaps the graph in, so a caller can switch graph and recordings in one step at a frame boundary.
	 *
	 * From the staged graph's first recording, its alias placement may move transients the attached graph binds. So while a graph is
	 * staged, the attached graph keeps the backings it bound (RenderGraph::FreezeAliasedBindings) and takes no new recording: a request
	 * for it is dropped (EpochRecordingDropped). Its kept recordings still submit.
	 *
	 * A second staging replaces the first, whose graph is retired. AttachEpochGraph on the epoch drops a staged graph too.
	 * DropStagedEpochGraphs drops staged graphs without attaching anything.
	 *
	 * Without async epochs the graph is staged too, so several epochs can be switched in one step (AttachStagedEpochGraphs). Nothing
	 * records for it while it is staged, and its alias placement waits for the attach. So the attached graph keeps running as it is,
	 * and its bindings are not frozen. For an epoch with no graph the graph is attached at once (StageResult::attached).
	 *
	 * Like AttachEpochGraph and AttachStagedEpochGraphs, it throws std::logic_error when called inside a hold of the host's thread
	 * (from code a build or an attach runs on the owner thread): the hold did not detach the epoch, so its thread would keep the
	 * old generation.
	 */
	StageResult StageEpochGraph(std::unique_ptr<EpochGraph>& graph);
	/**
	 * @brief The calling thread (the one that built them), before they are staged or attached: places the transients of graphs
	 * BuildEpochGraph made, in the host's epoch order, so their attach only swaps them in. Without async epochs.
	 *
	 * Each graph places from the frame placement it was built for (BuildEpochGraph, BuildForPlacement). What that layout has no
	 * place for goes to the graph's own pools, as at an attach. A transient that several of the graphs use gets memory of its own
	 * first, so the first graph does not place what a later one uses too.
	 *
	 * Nothing the running graphs bind moves. A graph whose placement would move a resource another graph placed or made, or grow a
	 * pool other graphs have placements in, is left to its attach, which places it as before.
	 *
	 * Returns how many graphs were placed. A graph whose placement throws is left failed (not Built()).
	 */
	size_t PlaceEpochGraphs(std::span<EpochGraph* const> graphs);
	using Builds = org::EpochBuilds;
	/**
	 * @brief Any thread: the epoch's attached and staged builds ({0, 0} for an epoch the host does not have).
	 *
	 * The owner thread publishes the pair whenever it changes: at a build, an attach, a staging, a staged set's attach, a staged
	 * graph's retirement and DestroyGraph. A reader always gets one pair the owner published, never half of one. On the owner
	 * thread it is the host's state now. Elsewhere it may be one change behind. It never blocks the owner. A reader retries only
	 * while the owner is inside a publish (a few stores).
	 */
	Builds BuildsOf(uint32_t epoch) const noexcept;
	/** @brief Any thread: the staged graph's build generation (0 with none). BuildsOf(epoch).staged. */
	uint64_t StagedGeneration(uint32_t epoch) const noexcept;
	/**
	 * @brief Owner thread: whether the epoch has a staged graph that was built before the host's or the epoch's configuration last
	 * changed. Its attach would be refused. The change also asked for a rebuild, whose graph replaces it.
	 */
	bool StagedOutdated(uint32_t epoch) const noexcept;
	/**
	 * @brief Owner thread, at a frame boundary: swaps the staged graphs of several epochs in as one step (frame revisions, rule R3).
	 *
	 * Every epoch is checked before anything changes:
	 * - it is one of the host's, and named once;
	 * - a graph is staged for it;
	 * - the host's and the epoch's configuration are unchanged since the staged build started;
	 * - it runs no graph whose build started later;
	 * - the call is not inside a submission;
	 * - with a frame placement, the graphs were built for one frame placement. When that is a proposed one, the set has
	 *   every running epoch it changes, and the attach adopts it.
	 *
	 * If any check fails, nothing is attached and the result names the first refused epoch and why. A refusal drops no staged
	 * graph: the caller decides what to do. Otherwise the host's thread is held once and every staged graph is swapped in with its
	 * recordings. An empty set attaches nothing and succeeds.
	 *
	 * Without async epochs the swapped graphs then place their transients at once, in the host's epoch order (AttachEpochGraph does
	 * the same for one graph). So a resource two of them share is placed before either records.
	 */
	AttachResult AttachStagedEpochGraphs(std::span<const uint32_t> epochs);
	/**
	 * @brief Owner thread, where no epoch is being submitted: retires the staged graphs of these epochs (a refused set the caller
	 * gives up). An epoch with nothing staged, or not the host's, is skipped. Returns how many staged graphs were dropped.
	 *
	 * With async epochs each one's rebuild is requested again: its staging answered the requests, and the attached graph stays
	 * frozen until another replaces it.
	 */
	size_t DropStagedEpochGraphs(std::span<const uint32_t> epochs);
	/**
	 * @brief Any thread: the epochs whose attached or staged graph declares any of `slots` (a closure's members). In the host's epoch
	 * order, each once.
	 *
	 * A graph's declared versioned resources are set by its first build and kept current by its preparations
	 * (RenderGraph::PersistentDeclaredVersions). A graph built on the owner thread declares nothing until its first preparation.
	 * Resources match by IVersionedResource::Key, so a clone matches its original. Null entries are skipped.
	 */
	std::vector<uint32_t> EpochsDeclaring(std::span<const IVersionedResource* const> slots) const;
	/**
	 * @brief Any thread: the epochs that would bind `slot` lowered for another slice count than `slices` after their next attach.
	 * That is the staged graph when one is staged, else the attached one. In the host's epoch order, each once.
	 *
	 * A new slice count of a versioned texture is adopted with graphs built for it (VersionedResource, "Array-size versions").
	 * Its owner builds the epochs that declare the slot (EpochsDeclaring) after making the version, and adopts it once this is
	 * empty, attaching those staged graphs at the same frame boundary.
	 */
	std::vector<uint32_t> EpochsAwaitingSlices(const IVersionedResource& slot, uint32_t slices) const;
	using AttachStats = org::EpochAttachStats;
	/** @brief Any thread. */
	AttachStats AttachStatsTotal() const noexcept;
	/**
	 * @brief Owner thread: the graphs attaches replaced (or staged graphs dropped) that are not released yet. One is released
	 * once its submitted work is done and its own CPU work (builds, frame-worker tasks, ownership retirements) has drained.
	 * An attach never waits for that. An application that attaches often can hold its next attach while this is high.
	 */
	size_t RetiredGraphCount() const noexcept;
	/**
	 * @brief Owner thread: the epochs whose graph has alias placements in a pool generation another graph replaced (the pool
	 * grew). With Desc::reportStaleAliasPlacements the application rebuilds them (BuildEpochGraph). Otherwise the next build
	 * point does.
	 */
	std::vector<uint32_t> StaleAliasPlacementEpochs() const;

	using EpochFailure = org::EpochFailure;
	// Failure isolation. A failure while one epoch's graph is built or prepared stays with that epoch: the host's thread keeps
	// running, and every other epoch keeps its graph and its tickets. Only host-wide errors (a failed GPU completion wait, a lost
	// device) still end the host's thread.
	/** @brief Called on the owner thread by PollEpochFailures, once per failure. It must not throw. */
	using EpochFailedCallback = std::function<void(const EpochFailure&)>;
	/** @brief The owner's handler of epoch failures (PollEpochFailures calls it). Owner thread. */
	void SetEpochFailedCallback(EpochFailedCallback callback);
	/**
	 * @brief Owner thread: hands the failures reported since the last call to the callback, in the order they happened. A failure
	 * of a build the epoch has since replaced is dropped. Call it where nothing of the failed epoch's is in progress, for example
	 * before deciding what a frame's epochs run. Returns how many were handed over.
	 */
	size_t PollEpochFailures();
	/** @brief Owner thread: whether the epoch runs nothing because its graph failed (until a rebuild of it succeeds). */
	bool EpochFailed(uint32_t epoch) const noexcept;
	using EpochFailedError = org::EpochFailedError;
	using EpochCopiesBusyError = org::EpochCopiesBusyError;

	// Runs after any rebuild and before the frame is prepared, with the graphs' upload
	// and descriptor services active: the place to queue this frame's uploads
	// (BUFFER_UPLOAD) into graph resources.
	using FrameCallback = std::function<void(RenderGraph&)>;

	// Called on the thread that retires runs (ExecuteFrame's, or the async host's thread) once a run is complete on the GPU, after
	// its pass timestamps were read back: the passes whose gpuSampleSerial equals stats.GetFrameSerial() are the ones that run
	// recorded. frameNumber is the run's host frame number.
	using CompletedFrameCallback = std::function<void(uint64_t frameNumber, const runtime::IStatisticsService& stats)>;
	void SetCompletedFrameCallback(CompletedFrameCallback callback);
	// Called on the thread that sees completions (ExecuteFrame's, or the async host's thread) with n: every submission numbered n or
	// less (SubmissionsMade) has completed on the GPU. Never decreases. Frame numbers cannot say this: an async ticket's is given when
	// it is prepared, so a frame's submissions are not numbered in their order, and a frame number completing says nothing of a
	// ticket submitted after it with a lower one. What a submitter keeps from reuse until its work is done retires on this.
	using RetiredCallback = std::function<void(uint64_t submissions)>;
	void SetRetiredCallback(RetiredCallback callback);
	// Both may be replaced at any time. With async epochs, a call of the one replaced may still be running when the setter returns.

	// GPU ranges around every pass (RenderGraph::SetGpuPassRangeCallbacks), on every graph of the host, staged and
	// later ones included. Each recording takes the pair once, so they may be replaced at any time. The old pair may still be
	// called until the executions handed over before have recorded (DrainSubmissions): what it captures lives until then.
	void SetGpuPassRangeCallbacks(GpuPassRangeBegin begin, GpuPassRangeEnd end);

	// Builds if needed, then prepares and submits one frame. hostData is visible to
	// passes through PassPrepareContext::preparationData for this frame only.
	// With an epoch, that epoch's graph runs (its passes and the untagged ones); without, the first graph.
	// Throws EpochFailedError when the epoch's graph failed to build or prepare (now or before): it is then marked failed and
	// reported (PollEpochFailures), and the other epochs run on.
	void ExecuteFrame(const IHostExecutionData* hostData = nullptr, const FrameCallback& beforePrepare = {},
		uint32_t epoch = UINT32_MAX, std::shared_ptr<const void> resourceOwner = {});  // persistent::AllEpochs
	// As ExecuteFrame, with the caller's update context for the preparation. The graph gets its host data, owned host data,
	// resolver capture context, delta time and beforeCompileFrame. The host sets the slot, run and fence fields itself.
	// For a host that selects a publication per frame (its resolvers read the capture context).
	void ExecuteFrame(const UpdateExecutionContext& frame, const FrameCallback& beforePrepare = {},
		uint32_t epoch = UINT32_MAX, std::shared_ptr<const void> resourceOwner = {});

	// Retires every graph: stops frame production and waits for their work.
	void DestroyGraph();

	// Async epochs. The host prepares each listed epoch's execution ahead of time, as a ticket
	// (RenderGraph::Impl::PreparePersistentTicket), on a thread of its own - which from then on is the only thread
	// that touches the graphs: it waits for frame slots, prepares, admits and records tickets, completes them
	// in submission order and retires finished work. The render thread calls SubmitEpoch instead of
	// ExecuteFrame. Each ticket is admitted when it is submitted. Empty stops it (and waits for the thread); an
	// epoch's rebuild pauses that epoch alone. The recordings made before a call are no candidates after it: ask for them again.
	// revisionEpochs (a subset of epochs): recorded ahead for a revision (RequestEpochRecording) and submitted with that
	// recording (SubmitEpoch's recording). Their tickets carry the admission alone; nothing about them is recorded or prepared
	// again at submission. They need Desc::reuseRecordings' replayable recordings.
	void SetAsyncEpochs(std::vector<uint32_t> epochs, std::vector<uint32_t> revisionEpochs = {});
	/**
	 * @brief Owner thread, before SetAsyncEpochs (it takes effect when the host's thread starts, and is kept across rebuilds):
	 * revision-driven epochs whose every submission's beforeSubmit makes the copy's run an exact copy of its staging run
	 * (LatchBlock::CopyStableRun and RunGate::CopyOpenAll, see EpochStagingRun) before anything reads the run. The host does not
	 * clear such a run's latch regions and gate bits before beforeSubmit: the copy replaces them all.
	 */
	void SetStagedEpochs(std::vector<uint32_t> epochs);
	bool AsyncEpochs() const noexcept;
	/**
	 * @brief Owner thread, before SetAsyncEpochs (it takes effect when the host's thread starts, and is kept across rebuilds): a live
	 * async epoch that runs several times a frame keeps up to `most` tickets prepared, as many as it ran in the last frame. Its
	 * back-to-back runs then find their tickets ready instead of each waiting for a preparation.
	 *
	 * - 1 (the default): the next ticket is prepared once the last one was submitted.
	 * - The extra tickets are prepared while earlier ones of the epoch are submitted, so the epoch's passes are prepared on the
	 *   host's thread while the render thread runs the epoch's commits and checks its passes' revisions. Enable it only for epochs
	 *   whose passes' Prepare and Revision read nothing a commit writes.
	 * - Each ticket holds a run lease. Only the first one queued has its upload lists begun on the host's thread; the render
	 *   thread begins the others' when it submits them.
	 * - When a ticket was stale at submission, the queued ones that are stale too are dropped and prepared again.
	 * - A revision-driven epoch always keeps one.
	 */
	void SetEpochTicketsAhead(uint32_t epoch, uint32_t most);
	/**
	 * @brief Owner thread, before the listed epochs' graphs are built: their transients get pools of their own instead of the shared
	 * alias arena (Desc::sharedAliasArena). Another epoch's transient then never takes their memory between two of their
	 * executions, so their admissions find no alias activation and can take a predicted plan. Kept across rebuilds.
	 */
	void SetPrivateAliasEpochs(std::vector<uint32_t> epochs);
	using FramePosition = org::FramePosition;
	/**
	 * @brief Owner thread, before the listed epochs' graphs are built: each epoch's place in the frame, and the host's frame alias
	 * arena (FrameAliasArena, made by the first call).
	 * - An epoch with ownTransients puts its transients in the arena, reserved for its position. Epochs whose positions differ
	 *   share memory. It leaves the shared alias arena and SetPrivateAliasEpochs.
	 * - Every listed epoch's graphs count for the frame transients' spans (AddFrameTransients): a resource's span is the
	 *   positions of the graphs that use it, first to last. An epoch that runs several times a frame keeps one position.
	 * Kept across rebuilds.
	 */
	void SetFramePositions(std::vector<FramePosition> positions);
	/** @brief The frame alias arena SetFramePositions made; null before. */
	std::shared_ptr<FrameAliasArena> FrameArena() const;
	/**
	 * @brief Frame transients: textures several epochs' graphs use within a frame, placed together in the frame alias arena. Their
	 * span is derived, never declared: each graph's alias plan (before it runs) reports the resources its passes use, and a
	 * texture's span grows to cover that graph's position (a graph of an epoch with no position: the whole frame). It starts empty
	 * (nothing uses it yet), so it may sit over other ranges' bytes, and only grows, in place: a placement never moves. Ranges
	 * placed later avoid it where its span conflicts with theirs. A growth into bytes another range holds at those positions fails
	 * that graph's plan, with both named (its content would not survive there).
	 *
	 * Textures made again under the same label (a resize) start with the span the last ones reached.
	 *
	 * The textures must be unmaterialized; they are materialized at their places now. The placement lasts as long as the
	 * returned object. Null when the host has no frame arena (SetFramePositions was not called): the caller materializes them.
	 * Throws when the memory cannot be allocated. Any thread.
	 */
	std::shared_ptr<const void> AddFrameTransients(std::span<const std::shared_ptr<PixelBuffer>> textures, std::string label);
	using FrameTransientInfo = org::FrameTransientInfo;
	/** @brief A frame transient's label and its span now, by its resource name; empty for anything else. Any thread. */
	std::optional<FrameTransientInfo> FrameTransientOf(std::string_view name) const;
	using FrameTransientGroup = org::FrameTransientGroup;
	/** @brief Every frame transient group: its label, span and member names. Any thread. */
	std::vector<FrameTransientGroup> FrameTransientGroups() const;
	using FramePlacementSettings = org::FramePlacementSettings;
	/** @brief Owner thread. Kept across rebuilds. */
	void SetFramePlacement(FramePlacementSettings settings);
	FramePlacementSettings GetFramePlacement() const;
	/** @brief Any thread: video memory is short, or no longer. The frame placement closes its gaps sooner while it is. */
	void SetFramePlacementMemoryShort(bool isShort);
	/** @brief Any thread: logs the latest frame placement against today's pools. detailed: one line per resource too. */
	void LogFramePlacement(bool detailed = true) const;
	/** @brief Any thread: the latest usage summary of each epoch, in ascending epoch order. */
	std::vector<std::shared_ptr<const PlacementSummary>> PlacementSummaries() const;
	/** @brief Any thread: the latest frame placement computed, or null. */
	std::shared_ptr<const FramePlacementVersion> LatestFramePlacement() const;
	/** @brief Any thread: the memory of the frame placement's blocks, the kept ones first, then those only placements keep alive. */
	std::vector<FramePlacementHeapInfo> FramePlacementHeaps() const;
	using FramePlacementUse = org::EpochFramePlacementUse;
	FramePlacementUse FramePlacementInUse(uint32_t epoch) const;
	/** @brief Any thread: the newest layout that moves something, or null when there is none. */
	std::shared_ptr<const FramePlacementVersion> ProposedFramePlacement() const;
	/** @brief Any thread: the layout the host's graphs run, or null. */
	std::shared_ptr<const FramePlacementVersion> AdoptedFramePlacement() const;
	/** @brief Owner thread: the epochs with a graph that a proposed layout changes. They have to be built for it and attached together. */
	std::vector<uint32_t> EpochsChangedBy(const FramePlacementVersion& placement) const;
	/**
	 * @brief Owner thread: from now on, builds of the epochs `placement` changes are for it (ProposedFramePlacement), and each of them is
	 * asked for. Builds that started before are refused at their staging. It ends when the layout is adopted, or with null, which asks
	 * for those epochs' builds again, for the layout the host runs. A layout it ends without adopting is given up: the graphs staged
	 * for it are dropped, and a later build for it is refused at its staging. A build the host makes itself at a submission is always
	 * for the layout it runs. Returns the epochs.
	 */
	std::vector<uint32_t> BuildForPlacement(std::shared_ptr<const FramePlacementVersion> placement, std::string_view reason);
	/**
	 * @brief Owner thread: the epochs of BuildForPlacement whose graph for the layout is not staged yet. One that isn't asked for
	 * any more, because the host built it itself, is asked for again.
	 */
	std::vector<uint32_t> EpochsAwaitingPlacement();
	/** @brief Any thread: submissions that bound the old place of a resource that moved (FramePlacementSettings::checkUses). */
	uint64_t FramePlacementStaleUses() const;
	/**
	 * @brief Submitting thread, for a revision-driven async epoch: its runs take their published copies by the caller's index
	 * from now on, starting with copy `copy` for the next SubmitEpoch.
	 *
	 * A host that keys per-run data by its own frame slot (a slot is the frame number modulo Desc::framesInFlight) calls this
	 * before each submission with the slot. The copy's LatchBlock regions then belong to that slot, so the host can write them
	 * by slot (EpochCopyRun) and a slot's recording always reads the same place.
	 *
	 * - The ticket prepared ahead takes the copy as far past the one submitted last as that one was past the one before (the
	 *   next copy at first). When the caller names another copy, the ready ticket is given back here and one for the named copy is
	 *   prepared on the host's thread; SubmitEpoch waits for it if it is not ready yet (AsyncStats::copyRepins). A caller that knows
	 *   its slot before the submission (at its frame's start) names it then, so the ticket is prepared meanwhile.
	 * - Taking a copy waits for its last run as for any copy: a run behind a seal is waited for on the host's thread, and a
	 *   run neither sealed nor done makes SubmitEpoch throw EpochCopiesBusyError.
	 * Throws std::invalid_argument for an epoch that is not a revision-driven async epoch. Nothing before async epochs start.
	 */
	void SetEpochCopy(uint32_t epoch, uint32_t copy);
	/**
	 * @brief Submitting thread, for an async epoch it is about to submit: wakes the host's thread when the epoch has no ticket ready,
	 * so the ticket is prepared now and not at the thread's next GPU wake-up. A caller whose epoch does not run every frame calls it
	 * once it knows the epoch runs this frame (its first input), ahead of SubmitEpoch. Costs a wake only while no ticket is ready.
	 */
	void HurryEpoch(uint32_t epoch);
	/**
	 * @brief Any thread, after SetAsyncEpochs listed the epoch as revision-driven: the run of its published copy `copy`
	 * (RunRef::Copy of the copy's lease). Every submission of that copy names this run, so what a host writes for it
	 * (LatchBlock::Write, run gates) is what the copy's recording reads at its next submission. Before each submission's
	 * beforeSubmit, the host clears the run's regions in latch blocks whose policy is Zero (LatchBlock::ResetStableRun) and its
	 * run gates' open bits; Keep blocks hold their last values. Write it only while the copy's last run is done: inside
	 * SubmitEpoch's beforeSubmit for that copy. Throws std::invalid_argument otherwise.
	 */
	RunRef EpochCopyRun(uint32_t epoch, uint32_t copy) const;
	/**
	 * @brief Any thread, after SetAsyncEpochs listed the epoch as revision-driven: the staging run of its published copy `copy`. It
	 * is a lease index of its own, never handed to a run and never read by a recording. A host that gathers a copy's per-run values
	 * at several points before it takes the copy (its frame's hooks) writes them here (UseRun), then copies them into the copy's run
	 * inside the copy's beforeSubmit (LatchBlock::CopyStableRun). The copy is exact: the run reads what was staged, whatever the
	 * blocks' policy, after the host's own clear before beforeSubmit. No GPU work reads the staging regions, so they can be written
	 * at any time. Throws std::invalid_argument for an epoch without published copies.
	 */
	RunRef EpochStagingRun(uint32_t epoch, uint32_t copy) const;
	/**
	 * @brief Async epochs whose graphics-queue work the caller executes itself, in its own command buffers
	 * (RenderGraph::Impl::SetExternalPersistentEpochs): SubmitEpoch submits only their batches on other queues. Their graphics uploads
	 * are recorded into a secondary list, the execution is taken with TakeExternalExecution, and the caller executes its
	 * segments in order, each in a submission that waits for and signals what the segment names (a segment marked split in a new
	 * one). Their uploads must be plain copies (no producer-recorded lists). The epochs that change are built again
	 * (RequestRebuild(epoch)); kept across rebuilds.
	 */
	void SetExternalEpochs(std::vector<uint32_t> epochs);
	/**
	 * @brief Passes recorded at execution (ExternalPassDesc::RecordAtExecution) of the epochs that are not external are recorded
	 * inline (RenderGraph::Impl::SetInlineAtExecution): SubmitEpoch records each such batch on the calling thread, after the commit
	 * (beforeSubmit), into a primary list of its own, and submits it in its place in the graph's order with the graph's barriers.
	 * Nothing is taken or executed by the caller. For a host that owns its queues; external epochs keep their behaviour. Every epoch
	 * whose setting changes is built again; kept across rebuilds.
	 */
	void SetInlineAtExecution(bool enabled);
	/** @brief Whether SetInlineAtExecution is on. */
	bool InlineAtExecution() const;
	/** @brief Where inline late batches (SetInlineAtExecution) are recorded. */
	enum class LateRecording : uint8_t {
		Inline,      // on the thread that committed the run, before the ticket goes to the submission thread
		WorkerJoin,  // on a late recording worker, while the committing thread waits for it (finds code bound to that thread)
		Worker,      // on a late recording worker while the committing thread goes on; the submission waits for it
	};
	/**
	 * @brief Selects where inline late batches are recorded. Only batches whose passes all opt in (PreparedPass::RecordsOnWorker)
	 * leave the committing thread; the others are recorded there as with Inline, a fallback that strict late recording makes
	 * fatal (SetLateRecordingStrict). Workers need the submission thread; without one every batch is recorded inline. Owner
	 * thread, between frames.
	 */
	void SetLateRecording(LateRecording mode);
	LateRecording GetLateRecording() const noexcept;
	/** @brief How many late recording workers may record at once (at least 1). */
	void SetLateRecordingConcurrency(uint32_t workers);
	/**
	 * @brief Owner thread: records the late recording jobs no worker took yet, on this thread. Cheap when none is queued. Nothing
	 * needs it to make progress: a submission that needs a job's lists claims the job itself.
	 */
	void HelpLateRecording() noexcept;
	/**
	 * @brief Owner thread: waits until every late recording job handed out so far is done, recording the queued ones here. Before
	 * another thread drives the host (a park, device loss, shutdown). A job reads only its ticket and its run, so a frame's start
	 * does not need it.
	 */
	void JoinLateRecording() noexcept;
	/**
	 * @brief Submitting thread, after SubmitEpoch of an external epoch: its execution (null: none since the last call). The caller
	 * must execute its segments (ExternalEpochExecution::Execute), or signal the ones it did not unexecuted: the graphs' later
	 * work on their timelines waits for those signals. Until it is taken, the next external tickets' segments are appended to it,
	 * so a caller that takes it after several SubmitEpoch calls executes their tickets in order as one execution. With a
	 * submission thread its tickets may still be finishing there: read its segments only after ExternalEpochExecution::WaitFinished.
	 */
	std::shared_ptr<ExternalEpochExecution> TakeExternalExecution() noexcept;
	/**
	 * @brief Submitting thread: the segments of an external execution the caller will not execute, from a_first on (SIZE_MAX: from
	 * ExecutedSegments on), completed without running them (per segment, a submission on the graphics queue of no lists, with its
	 * waits and signals). What their passes would have written is left as it was.
	 */
	void SignalExternalExecutionUnexecuted(const ExternalEpochExecution& execution, size_t a_first = SIZE_MAX);

	using EpochRecording = org::EpochRecording;
	using EpochRecordingCallback = org::EpochRecordingCallback;
	using EpochRecordingDropped = org::EpochRecordingDropped;
	// Any thread, lock-free, safe across a build: records the revision-driven epoch for hostData (what its passes prepare for: the
	// revision) on the host's thread, one recording per published copy. Recording a copy waits for nothing: the copy's next
	// submission waits for its last run instead. The request goes onto a queue of the host's own lifetime, never through the async
	// state a build replaces; the host's thread takes it whole, in posting order. done runs exactly once: on the host's thread once
	// every copy is recorded (the recording carries the build it was recorded on, EpochRecording::buildGeneration), or with the
	// error that stopped it (an epoch that is not a revision-driven async epoch is one), or with EpochRecordingDropped when its
	// epoch's graph was built again, or the host's thread stopped, before it was recorded. False only when async epochs were never
	// started or are off (SetAsyncEpochs with none): done is not called then. The host's end drops what is queued without calling
	// done (its callers may be gone).
	// copy: record that published copy alone (a host that pins its runs to copies, SetEpochCopy). The recording's other copies stay
	// null, and it is a candidate only for runs of that copy. A copy whose last run is done is recorded at once, so a host that asks
	// for the copy it submits next waits for no GPU work.
	// generation: the build to record on (0: the attached one). The staged graph's generation (StageEpochGraph) records on the staged
	// graph. Any other generation that is not the attached one completes with EpochRecordingDropped.
	bool RequestEpochRecording(uint32_t epoch, std::shared_ptr<const IHostExecutionData> hostData, EpochRecordingCallback done,
		uint32_t copy = RunRef::kNoCopy, uint64_t generation = 0);
	// Asks for copies of what epochs' passes write (OpenRenderGraph/Capture.h, BeginContents calls it). Any thread. False without async
	// epochs.
	bool PostContents(std::shared_ptr<capture::ContentsSession> session);
	// Render thread, for an async epoch it did not submit this frame: its ready ticket, prepared and not submitted, goes back to the
	// host's thread (abandoned, its run lease freed, a new one prepared). False when no ticket was ready (or the mailbox is full: it
	// stays).
	bool ReleaseEpochTicket(uint32_t epoch);
	// Render thread: whether the async epoch's next ticket is prepared, so SubmitEpoch would not wait for it. False for an epoch
	// without tickets.
	bool EpochTicketReady(uint32_t epoch) const noexcept;
	/**
	 * @brief Render thread: CurrentRun() is `run` from now until EndHeldRun, outside a ticket's beforeSubmit. For a staging run
	 * (EpochStagingRun): what is written for CurrentRun() meanwhile goes to its regions.
	 */
	void UseRun(const RunRef& run) noexcept;
	void EndHeldRun() noexcept;
	// Submits the epoch at the current point of the host's queue stream. Builds the epoch's graph first when its rebuild is due.
	// Waits for its ticket if the host's thread has not finished it; runs beforeSubmit with the graphs' services active and
	// CurrentRun() the ticket's run (write latches and queue uploads there); has the ticket prepared again (and waits)
	// if a pass would now prepare differently; records the uploads queued since the last submission; and
	// hands both to the queue - timeline values are assigned here, in submission order. Throws when the
	// graph failed (on either thread): EpochFailedError when only this epoch's did, and nothing was submitted.
	// What beforeSubmit throws comes out of here, with nothing submitted: the epoch's next submission gets another ticket.
	// resourceOwner pins immutable descriptors/imports named by this execution
	// until all accepted queue submissions complete.
	// recording: a revision-driven epoch's (RequestEpochRecording), whose copy for the ticket's run is submitted; it must be one
	// the ticket admitted, or this throws (it is never prepared again). Throws EpochCopiesBusyError when no copy can take the run.
	void SubmitEpoch(uint32_t epoch, const FrameCallback& beforeSubmit = {}, std::shared_ptr<const void> resourceOwner = {},
		std::shared_ptr<const EpochRecording> recording = {});
	// Submitting thread, inside SubmitEpoch's beforeSubmit for a revision-driven epoch: submit this revision recording (one of the
	// ticket's candidates: RequestEpochRecording) when SubmitEpoch was given none. A recording the ticket did not admit makes
	// SubmitEpoch throw.
	void UseEpochRecording(std::shared_ptr<const EpochRecording> recording) noexcept;
	// Owner thread: moves with every graph build, of any epoch.
	uint64_t BuildGeneration() const noexcept;
	// Owner thread: moves with every build of the epoch's graph: a recording (RequestEpochRecording) is of the build it was made on,
	// and no later one's tickets take it. 0 for an epoch the host does not have. Another thread reads BuildsOf(epoch).attached.
	uint64_t BuildGeneration(uint32_t epoch) const noexcept;
	// Any thread: whether a recording is of its epoch's graph as built now (BuildsOf(epoch).attached) - with explicit builds, what
	// decides before a frame's submissions whether they can take it (until the next BuildIfRequested). Off the owner thread it may be
	// one change behind.
	bool EpochRecordingCurrent(const EpochRecording& recording) const noexcept;
	/**
	 * @brief The calling thread owns the host from now on: the "Owner thread" calls are checked against it (ORG_THREAD_CHECKS). For an
	 * application whose render thread changes, called by the new one before its first owner call. Any thread.
	 */
	void SetOwnerThread() noexcept;
	/** @brief Any thread: whether the calling thread owns the host (SetOwnerThread, or the first checked call's thread). */
	bool IsOwnerThread() const noexcept;
	// Any thread: whether copy `copy` of the recording was recorded with the versions its versioned slots have now (a recording
	// for host data that names no versions binds the current ones). False for a copy it does not have. A host whose revision does
	// not name versions checks this: a version of a resource the epoch does not use leaves it true.
	bool EpochRecordingVersionsCurrent(const EpochRecording& recording, uint32_t copy) const noexcept;
	// Any thread: whether copy `copy` of the recording bound only backings that have not moved since (relocation::Service). A copy
	// whose backing moved still holds the old backing, so submitting it stays safe while the application records it again. The
	// application switches to the new recording once it is ready. False for a copy it does not have.
	bool EpochRecordingBackingsCurrent(const EpochRecording& recording, uint32_t copy) const noexcept;
	// Any thread: whether every copy the recording has was made with the timestamp mode set now (SetRecordingTimestampMode). One that
	// was not stays safe to submit, and reports the timings of its own mode.
	bool EpochRecordingTimestampsCurrent(const EpochRecording& recording) const noexcept;
	// Any thread: the versioned slot that makes copy `copy` of the recording not current, by name (empty when none).
	std::string EpochRecordingStaleVersion(const EpochRecording& recording, uint32_t copy) const;
	using AsyncStats = org::HostAsyncStats;
	// SubmitEpoch counters since the last call.
	AsyncStats TakeAsyncStats() noexcept;

	using RunMemoryStats = org::HostRunMemoryStats;
	// What the runs in flight hold, for a memory log line. Any thread.
	RunMemoryStats TakeRunMemoryStats();

	// The first epoch's graph (the only one without epochs), null before the first build. Services (uploads, descriptors,
	// readbacks, statistics) are the runtime's, the same in every graph.
	RenderGraph* Graph() noexcept;
	// The epoch's graph, null for an epoch the host does not have or before its build. Diagnostics and schedule snapshots.
	RenderGraph* Graph(uint32_t epoch) noexcept;
	// Every graph, in epoch order (null entries before their builds), and the epoch of each.
	size_t GraphCount() const noexcept;
	RenderGraph* GraphAt(size_t index) noexcept;
	uint32_t EpochAt(size_t index) const noexcept;
	/** @brief The device the host was made with (Desc::device), e.g. for a producer recording its uploads ahead (StagedUploadBatch::Record). */
	rhi::Device Device() const noexcept;
	Runtime& GetRuntime() const noexcept;
	/** @brief The device-generation cleanup lane used for immutable binding roots. */
	std::shared_ptr<runtime::ResourceCleanupQueue> ResourceCleanup() const;
	runtime::IUploadService* Uploads() noexcept;
	// Owner thread: the graphs' descriptor service (its resource and sampler heaps: what a recording binds), null without a graph.
	runtime::IDescriptorService* Descriptors() noexcept;
	// The same, kept alive by the caller: a producer on another thread (growth as graph work, its worker upload path).
	std::shared_ptr<runtime::IUploadService> RetainUploads() noexcept;
	// The epochs' graphs' shared alias pools (Desc::sharedAliasArena), made with the first graph; null without.
	std::shared_ptr<PersistentAliasArena> AliasArena() const noexcept;
	/**
	 * @brief Submitting thread: the run the host may write per-run data for now (LatchBlock regions, CPU payloads). Inside
	 * SubmitEpoch's beforeSubmit, the ticket's run; inside ExecuteFrame's beforePrepare, the execution's run; otherwise the run
	 * UseRun named; otherwise the external run (BeginExternalRun) when one is active; otherwise the last run submitted, which is
	 * logged: that run's values may already be on the GPU, so a write there is late. RecordingContext::Run names the same run.
	 * Each source counts only on the thread that set it, so the answer is the calling thread's own run. A thread without a run
	 * window gets the logged fallback, never a run another thread is writing through its window.
	 */
	RunRef CurrentRun() const noexcept;
	/**
	 * @brief Submitting thread: a client that records work reading its LatchBlocks outside the host's executions (into another
	 * submitter's command buffer, such as a CPU pipeline's or a translation layer's own list) opens a run of its own. CurrentRun() returns
	 * it from now until EndExternalRun, except inside a ticket's beforeSubmit. The run's lease retires once `timeline` reaches
	 * `value`, which the client signals after its last work that reads the run (its frame's end, maybe later than this call). Its
	 * upload pages are taken now (what was staged since the last submission), and every descriptor slot, resource or backing
	 * retired from now on waits for the point too. Opening another external run replaces this one as CurrentRun(); both stay
	 * leased until their points.
	 */
	RunRef BeginExternalRun(std::shared_ptr<rhi::TimelinePtr> timeline, uint64_t value);
	void EndExternalRun() noexcept;
	// The host frame number of the last execution (ExecuteFrame or SubmitEpoch); the completed-frame
	// callback reports frames by it.
	uint64_t LastHostFrame() const noexcept;
	// Submitting thread: the executions submitted so far (ExecuteFrame and SubmitEpoch), each numbered in submission order from 1.
	// Work submitted before this returns has retired once the retired callback reports this value.
	uint64_t SubmissionsMade() const noexcept;

	using GpuPoint = org::GpuPoint;
	// Submitting thread: the point every queue reaches once everything submitted so far (ExecuteFrame, SubmitEpoch) is done.
	// Submitted to the host, not always to the device: a host that queues its submissions behind a stream (an external queue
	// boundary) may hold them until its next flush. So a producer whose signal later work of the same frame waits for must not
	// wait for this point: the work it names may be queued behind that later work, or flushed only once the frame ends. It
	// waits for SealedPoint instead.
	// With a submission thread, a point taken while tickets are still queued there has a pending part (GpuPoint::Pending): it is not
	// reached, and its waits wait, until the thread has submitted them.
	GpuPoint SubmittedPoint() const;
	// Submitting thread, at a frame boundary: everything submitted so far is on the device's queues (the host flushed its stream).
	// With a submission thread, it drains the thread first, so the sealed point is complete. With Desc::queuedSeals it queues the
	// seal on the thread instead, behind the tickets queued so far.
	// Seals SubmittedPoint's current value as SealedPoint, and counts a frame boundary (Seals): a run is waited for only once a seal
	// came after it. Also trims the frame arena's idle chunks, then commits pending relocations (CommitRelocations): the seal is
	// the frame boundary, and no preparation of the next frame has started on this thread.
	void SealSubmitted();
	/**
	 * @brief Owner thread, at a frame boundary before any preparation: commits the relocations the sources have ready
	 * (relocation::Service::Commit). SealSubmitted calls it; a host that never seals calls it between frames itself.
	 *
	 * The copies go through the first graph's external client on the graphics queue. They are queued on the submission thread behind
	 * every epoch already queued, so they are admitted in the order the GPU runs them, and the ledgers carry their states and waits
	 * to the next work. With Desc::relocationFence the batch waits for every registered queue's latest submission. In every mode each
	 * queue the graphs use waits for the batch, and for the ready points of data another API copied, before its next work. The
	 * moves switch at the first later call that finds all this submitted. So the call waits for no other thread, unless a source
	 * has moves that must switch at once (Relocation::unwritten is false): those are submitted here, after a drain of the thread.
	 * With Desc::queuedRelocations off, all of them are.
	 * @return How many relocations were switched. 0 before the first graph is built.
	 */
	size_t CommitRelocations();
	// Owner thread, at a frame boundary: what is in the blocks of video memory, what keeps it there, and which blocks would be released if
	// more of it could move (Resources/BlockReport.h). The host's other threads stand still while it reads. A development tool: the
	// frame that asks for it pays for it. SealSubmitted logs one every ORG_BLOCK_REPORT seconds when that environment variable is set.
	relocation::BlockReport ReportBlocks();
	// Any thread: the SealSubmitted calls so far, queued seals included.
	uint64_t Seals() const noexcept;
	// Any thread: the point SealSubmitted last captured (none before the first). It names only work already on the device, and
	// none of the current frame's, so a mid-frame producer may wait for it whatever the frame's later work waits for.
	// With a queued seal the point has a pending part until the thread passes the seal. Its waits wait for the thread first.
	GpuPoint SealedPoint() const;
	// Any thread: the last seal the thread has passed. It never has a pending part, so its values can be read at once. It may be
	// a frame older than SealedPoint. Use it to ask whether a point is sealed, not to wait for the frame boundary.
	GpuPoint PassedSealedPoint() const;
	/**
	 * @brief Submitting thread: what the tickets submitted from now on carry, for the code their submission calls (the queue
	 * submission hooks), wherever it runs. Returns the one it replaces.
	 */
	std::shared_ptr<void> SetSubmissionContext(std::shared_ptr<void> a_context);
	/** @brief The thread finishing a ticket (the submission thread, or the submitting thread without one): that ticket's context. */
	void* SubmissionContext() const noexcept;
	/** @brief Any thread: whether it is the host's submission thread. */
	bool OnSubmissionThread() const noexcept;
	// Render owner: runs a_closure on the submission thread, in order after everything queued so far. Without a submission thread
	// it runs at once on the calling thread. A closure that throws is logged. Waits for room when the queue is full.
	void EnqueueOnSubmitThread(std::function<void()> a_closure);
	// The same without the wait: false, with nothing queued, when the queue is full.
	bool TryEnqueueOnSubmitThread(std::function<void()> a_closure);
	// Render owner: holds back what this thread hands the submission thread (tickets, closures) until the matching
	// ReleaseSubmissions, then hands it over in one push. Tickets that arrive together are finished as one group, so their queue
	// submissions can share one vkQueueSubmit. Calls nest; the outermost release pushes. A drain or a SubmittedPoint on this
	// thread pushes what is held first, so this thread never waits for an entry it still holds. So does an ExternalClient submission
	// on this thread that goes behind held or queued work: its values must reach the thread in order, so it is not held, and it splits
	// the group. Hold only across work that ends soon and never waits for the GPU work it holds back.
	void HoldSubmissions();
	void ReleaseSubmissions();
	// HoldSubmissions for a scope.
	struct SubmissionGroup {
		explicit SubmissionGroup(GraphHost& host) : m_host(host) { m_host.HoldSubmissions(); }
		~SubmissionGroup() { m_host.ReleaseSubmissions(); }
		SubmissionGroup(const SubmissionGroup&) = delete;
		SubmissionGroup& operator=(const SubmissionGroup&) = delete;
	private:
		GraphHost& m_host;
	};
	// Any thread, for a failure message only: the host's thread's state (each async epoch's pause and ticket, the run leases in
	// flight and what each waits for, the queued requests, the wake), read racily.
	// a_pollTimelines false: no RHI call and no blocking lock. Use it where the caller may hold an RHI lock, such as inside a
	// queue submission hook (completed values then read "?").
	std::string DescribeAsyncState(bool a_pollTimelines = true) const;
	// A thread waiting for recording requests: wakes the host's thread when it sleeps with one queued (a lost wake, logged once).
	// True when it did.
	bool NudgeHostThread();
	// For a profiler that samples the host's own threads: their native handles (std::thread::native_handle, a HANDLE on
	// Windows). Null when the thread does not run. Read them after the host's threads started; the host keeps them.
	void* SubmitThreadNativeHandle() noexcept;
	void* HostThreadNativeHandle() noexcept;

	// The frame-wait timeline (RenderGraph::SetFrameWaitTimeline): a host producer of per-frame values signals it once per frame,
	// after the values it wrote for that frame, and every batch submitted from then on waits for SetFrameWaitValue's value. Set
	// once, before the frames that wait; set on built graphs, they are built again (packets prepared before cannot wait).
	void SetFrameWaitTimeline(std::shared_ptr<rhi::TimelinePtr> timeline);
	// Submitting thread: what every batch submitted from now on waits for (0: nothing). The producer must signal it: the waits
	// are on the GPU, and a value never signalled stalls the queue.
	void SetFrameWaitValue(uint64_t value) noexcept;
	uint64_t FrameWaitValue() const noexcept;
	// Desc::framesInFlight (at least 1): the frames the CPU runs ahead, and a revision-driven epoch's published copies.
	uint32_t FramesInFlight() const noexcept;

	using FrameTimings = org::HostFrameTimings;
	// The calling thread's CPU time in the last ExecuteFrame, by phase. Diagnostics only.
	const FrameTimings& LastFrameTimings() const noexcept;

	/**
	 * @brief Kept recordings for synchronous epochs (ExecuteFrame). Owner thread, without async epochs.
	 *
	 * Each kept epoch has framesInFlight + 1 kept copies. A copy is a run lease whose LatchBlock regions stay at its index
	 * (RunRef::Copy), and its runs follow each other in turn: by then the copy's last run is complete (frame pacing waits for the
	 * epoch's run framesInFlight back). Each run still calls beforePrepare and the passes' Update. Then the graph binds the
	 * frame (versions, rebindings, the publication's bindings) and checks the copy's kept recording. It is current while the
	 * placements, the publication, every versioned slot's version, the bindings, the descriptor heaps, every backing it bound,
	 * every pass's revision and skip answer, and the timelines it waits on are unchanged. A current recording is admitted and
	 * submitted: nothing is prepared or recorded. Passes recorded at execution are recorded inline at each submission
	 * (SetInlineAtExecution). Otherwise the run prepares and records as before, and keeps its recording for the copy when it is
	 * replayable: every pass reports a revision (RenderGraphPass::Revision), no per-frame version is bound, and no pass has a
	 * lifecycle effect. A rebuilt graph starts with no kept recordings, unless RecordStagedCopies recorded them ahead.
	 * An epoch that leaves the set drops its graph's kept recordings. Kept recordings carry no profiler GPU zones; their per-pass
	 * timestamps need SetRecordingTimestamps.
	 */
	void SetKeptEpochs(std::vector<uint32_t> epochs);
	const std::vector<uint32_t>& KeptEpochs() const noexcept;
	using KeptStats = org::HostKeptStats;
	// What the kept epoch's runs did since the last call. Owner thread.
	KeptStats TakeKeptStats(uint32_t epoch);
	/**
	 * @brief Staged recordings (O-M6-4): records a built graph's kept copies before it is staged or attached, on the thread that
	 * built it (or holds it unattached), so its first runs submit kept recordings instead of recording on the host's thread.
	 *
	 * For a kept epoch (SetKeptEpochs) whose kept copies exist (the epoch ran), each copy is recorded for its own lease, as its
	 * first run would be, and kept in the graph (RenderGraph::RecordStagedCopy). frame stands for the frame the graph's first
	 * runs prepare: its host data (and owned host data) and resolver capture context, typically the application's frame inputs
	 * for the build. The passes' TakeFrameValues run with it, then their Prepare and Record; their Update does not, and nothing is
	 * uploaded, admitted against the ledgers or submitted. The attach adopts the recordings with the graph. Each copy's first run
	 * checks its recording as any kept recording's and, in addition, prepares the passes and compares their frame data with the
	 * staged ones: frame data the staging's host data made differently records the copy again (KeptStats::stagedRecorded, a reason
	 * "staged: frame data of <pass>"), so a staged recording is never submitted for other frame data than the run's own.
	 *
	 * Nothing is recorded (StagedRecordings::why) for an epoch that keeps nothing, has no copies yet, or whose graph has a pass
	 * without a revision, its alias placement left to the attach, or a recording that cannot be kept. Without async epochs. The
	 * host must outlive the call; the graph must not be staged or attached meanwhile.
	 */
	using StagedRecordings = org::StagedRecordings;
	StagedRecordings RecordStagedCopies(EpochGraph& graph, const UpdateExecutionContext& frame);
	/**
	 * @brief Staged recordings by run: runs[i] stands for the frame of the graph's run i after its attach (0: its first), for frames
	 * that differ by run (a history the new graph does not have at its first run). Copy i is recorded for runs[i], for at most the
	 * epoch's copies; the copies after runs.size() are not recorded, and their first runs record as a rebuilt graph's do.
	 *
	 * The graph's first run then takes copy 0, its second copy 1, and so on, when the copies are free at that run (their last runs
	 * complete, as after a device drain). Otherwise its runs take the copies in turn as before: each staged copy is still confirmed
	 * at its first use, so a copy whose run is not the one it was recorded for records again, named.
	 */
	StagedRecordings RecordStagedCopies(EpochGraph& graph, std::span<const UpdateExecutionContext> runs);
	// Owner thread: the revision audit of kept recordings on every epoch's graph that ExecuteFrame runs
	// (RenderGraph::SetKeptRecordingAudit): every everyN-th reuse of a kept copy prepares anyway and compares. 0: off (the
	// default). Diagnostic.
	void SetKeptRecordingAudit(uint32_t everyN) noexcept;
	// Owner thread: batch reuse of kept recordings on every epoch's graph that ExecuteFrame runs (RenderGraph::SetKeptBatchReuse, O-M6-6):
	// a kept recording's current batches are submitted again and only its stale batches recorded. Off by default.
	void SetKeptBatchReuse(bool on) noexcept;
	const Desc& GetDesc() const noexcept;

	// The submission thread (Desc::submissionThread).
	// Any thread: whether the host has one.
	bool SubmissionThreadOn() const noexcept;
	// Blocks until every submission handed to the thread so far is on its queue. Call it before work that must reach the GPU after
	// those submissions: another queue user's submission, a present, a host wait on the GPU. why names the caller in the
	// statistics. It returns at once when nothing is queued, without the thread, and on the thread itself. Returns whether it blocked.
	bool DrainSubmissions(const char* why = "unnamed");
	using SubmitThreadStats = org::HostSubmitThreadStats;
	// Diagnostics since the last call. Any thread.
	SubmitThreadStats TakeSubmitThreadStats();
	// Any thread: whether ExecuteFrame hands its executions to the submission thread (Desc::executeOnSubmissionThread).
	bool ExecutionsOnSubmissionThread() const noexcept;
	using SubmittedExecution = org::HostSubmittedExecution;
	// Any thread: the executions the thread finished since the last call, oldest first (the last 256 at most).
	std::vector<SubmittedExecution> TakeSubmittedExecutions();
	// Owner thread: waits until the epoch's last ExecuteFrame has gone through the submission thread (no wait without one, or
	// once it has). For caller state that the epoch's passes read when they record at execution and the caller changes before
	// that epoch's next ExecuteFrame. ExecuteFrame makes the same wait itself before the epoch's Update. why names the wait in
	// SubmitThreadStats::epochWaitsByReason.
	void WaitForEpochExecution(uint32_t epoch, const char* why);

private:
	KeptStateStore& KeptStates() const noexcept;
	// The host's state and what works on it (src/Host/GraphHostImpl.h).
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

}  // namespace org
