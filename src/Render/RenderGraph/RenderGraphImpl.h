#pragma once

// RenderGraph's state, and the calls that drive it. Private to ORG's sources and its tests.
//
// GraphHost and GraphInstance drive a graph through RenderGraph::Internals(): epochs, tickets, kept recordings and the settings they
// run under. An application drives graphs through them, never through this.

#include "Render/RenderGraph/RenderGraph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <BasicTelemetry/Tracy.h>
#include <rhi.h>
#include <spdlog/spdlog.h>

#include "Interfaces/IPassBuilder.h"
#include "Interfaces/IResourceProvider.h"
#include "Interfaces/IResourceResolver.h"
#include "OpenRenderGraph/ExecutionHandle.h"
#include "Render/CommandListPool.h"
#include "Render/DeviceRegistry.h"
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/QueueRegistry.h"
#include "Render/RecordingTags.h"
#include "Render/RenderGraph/Aliasing/RenderGraphAliasingSubsystem.h"
#include "Render/RenderGraph/ExternalEpochExecution.h"
#include "Render/RenderGraph/FrameAliasArena.h"
#include "Render/RenderGraph/FramePlacement.h"
#include "Render/ResourceRegistry.h"
#include "Render/RunRef.h"
#include "Render/Runtime/IRenderGraphSettingsService.h"
#include "Render/Runtime/ITaskService.h"
#include "Render/Runtime/StagedUploadBatch.h"
#include "Render/Runtime/TaskServiceAccess.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include "Resources/ResourceStateTracker.h"
#include "Resources/TrackedAllocation.h"

namespace org::compiler { struct ExecutionTimelinePoint; struct PreparedTimelineBinding; }

namespace org {

class AliasHeapGeneration;
class IVersionedResource;
class PersistentAliasArena;

namespace persistent { class GraphEditTransaction; class SelectedPublication; struct ExecutableGeneration; }
namespace relocation { class Keepers; }

struct RenderGraph::Impl {
	Impl(RenderGraph& graph, std::shared_ptr<Runtime> runtime);
	~Impl();
	Impl(const Impl&) = delete;
	Impl& operator=(const Impl&) = delete;

	// The graph this is the state of.
	RenderGraph& m_graph;

	// Persistent execution's state (RenderGraphPersistentState.h): the instance, the layout and the executions.
	struct PersistentInstanceState;
	struct PersistentLayoutState;
	struct PersistentExecutionsState;
	struct PersistentExecutionState;

	// Tickets (GraphHost's async epochs) and their recordings, which the host's calls below take and return.
	struct PersistentTicket;
	struct PersistentTicketSubmission {
		bool submitted = false;
		std::vector<uint64_t> signals;  // per batch of every segment, in order: the value it signalled
		// The handoff and release lists the submission recorded: the host keeps them until its slot completes.
		std::vector<std::shared_ptr<const void>> leases;
		// An external epoch's ticket (SetExternalPersistentEpochs): its graphics batches were not submitted; they are the host's
		// to execute, segment by segment, with their waits and signals (the values above among them).
		std::shared_ptr<ExternalEpochExecution> external;
	};

	// Host epochs (persistent execution). A host that submits the graph at several
	// points of its own frame tags each pass with its epoch (ExternalPassDesc::Epoch)
	// and names the execution order once. The graph compiles over the whole frame, so
	// scheduling and transient alias placement see every lifetime; each execution then
	// prepares, admits, records and submits only the current epoch's passes (and the
	// untagged ones). Changing the order is structural.
	void SetPersistentEpochOrder(std::vector<uint32_t> order) { m_persistentEpochOrder = std::move(order); }
	// External home states (persistent::SynchronousAdmission::SetExternalHomeStates), an interop option: every execution gives
	// each host-owned texture it touches (Resource::HostOwned) back in its home state on the graphics queue. Set before the first
	// frame.
	void SetPersistentExternalHomeStates(bool externalHome) noexcept { m_persistentExternalHomeStates = externalHome; }
	bool PersistentExternalHomeStates() const noexcept { return m_persistentExternalHomeStates; }
	// The alias pools the graph places its transients into (PersistentAliasArena), shared with the other graphs given the same
	// arena. Without one the graph has pools of its own. Set before the first frame.
	void SetPersistentAliasArena(std::shared_ptr<PersistentAliasArena> arena) noexcept { m_persistentAliasArena = std::move(arena); }
	// The graph's transients go in ranges of a frame alias arena reserved for span (FrameAliasArena), one range per pool, instead
	// of the persistent alias arena's pools. lane: the graph's epoch, so its builds may share bytes. Set before the first frame.
	void SetFrameAliasRegion(std::shared_ptr<FrameAliasArena> arena, AliasSpan span, uint32_t lane) noexcept {
		m_frameAliasArena = std::move(arena);
		m_frameAliasSpan = span;
		m_frameAliasLane = lane;
	}
	// Frame transients (GraphHost::AddFrameTransients): called at each alias plan with every resource the graph's passes use,
	// before the plan places or binds anything, so before the graph executes. The host derives the frame transients' spans from
	// it. It may throw: the plan fails then. Set before the first frame.
	using FrameTransientObserver = std::function<void(std::span<Resource* const>)>;
	void SetFrameTransientObserver(FrameTransientObserver observer) { m_frameTransientObserver = std::move(observer); }
	// Usage summaries: called at the end of each alias plan with the plan's candidates (PlacementSummary), on the thread that
	// plans. The host keeps the latest summary of each epoch and places transients across the frame from them. It must not
	// throw. The graph fills in epoch, ranks, uses and pooled bytes; the host fills in memory. Set before the first frame.
	using PlacementSummaryObserver = std::function<void(PlacementSummary)>;
	void SetPlacementSummaryObserver(PlacementSummaryObserver observer) { m_placementSummaryObserver = std::move(observer); }
	// Frame placement (GraphHost::FramePlacementSettings::enabled). The graph's first alias plan asks source for the host's
	// current version and keeps it until the host publishes a newer one (SetFramePlacementProbe). Each plan
	// places the candidates the version covers at its offsets in its blocks. The rest go to the graph's own pools, as without
	// it. A null source or version: the graph places on its own. Set before the first frame.
	using FramePlacementSource = std::function<std::shared_ptr<const FramePlacementVersion>()>;
	void SetFramePlacementSource(FramePlacementSource source) { m_framePlacementSource = std::move(source); }
	// The id of the version source would return now (0 for none). Each preparation compares it with the version the graph
	// placed from. When they differ, the graph places its aliases again, from the new version, in a structural edit. So every
	// graph moves to a new version before it records against it, and a resource that several epochs share never reaches a
	// graph as a plain binding change. It must be cheap: it runs once per preparation.
	using FramePlacementProbe = std::function<uint64_t()>;
	void SetFramePlacementProbe(FramePlacementProbe probe) { m_framePlacementProbe = std::move(probe); }
	// Whether the host places transients across the frame (GraphHost::FramePlacementSettings::enabled), even before its first
	// version. Only then are the current versions of versioned slots alias candidates. A versioned resource is often used by
	// several graphs, and a graph's own pools see only its own uses. So a version is placed only at a frame placement's offset,
	// and keeps the backing it has otherwise. Unset or false: versioned slots are never candidates. Set before the first frame.
	using FramePlacementEnabled = std::function<bool()>;
	void SetFramePlacementEnabled(FramePlacementEnabled enabled) { m_framePlacementEnabled = std::move(enabled); }
	// What the graph's latest alias plan took from a frame placement. Any thread.
	struct FramePlacementUse {
		bool planned = false;   // the graph has made an alias plan
		uint64_t version = 0;   // the version it placed from (FramePlacementVersion::Id), 0 for none
		uint64_t placed = 0;    // the candidates it placed from it
	};
	FramePlacementUse FramePlacementInUse() const noexcept {
		return {m_framePlacementPlanned.load(std::memory_order_acquire), m_framePlacementVersion.load(std::memory_order_acquire),
			m_framePlacementPlaced.load(std::memory_order_acquire)};
	}
	// False while some of its placements are in a pool generation another graph has replaced (the pool grew): placed again, by a
	// rebuild, they share the pool's memory again.
	bool PersistentAliasPlacementsCurrent() const;

	// Owner thread: whether RecordTakenUploads would record anything now (IUploadService::HasPendingUploads). A host that
	// gets false skips its upload lists and RecordTakenUploads for the ticket.
	bool HasPendingUploads() const;

	// Tickets (async epochs, GraphHost::EnableAsyncEpochs). The graph's owner thread prepares an
	// epoch's main execution ahead of its epoch point - Update, invocations, recording - into a ticket, for a
	// frame slot it has waited for; its body is recorded from a plan (SynchronousAdmission::PreparePlan), not an
	// admission. The host's submitting thread later checks the ticket is still current, admits it
	// (AdmitPersistentTicket: against the ledgers as they are then, under the sequencer, which it holds through
	// the submission), records the uploads queued since (RecordTakenUploads) and submits the ticket
	// (SubmitPersistentTicket: the execution's handoff and release lists, then its packets, then the commit),
	// assigning timeline values in submission order. The owner then completes the ticket (its statistics and
	// retirement). No upload pass but the host's.
	/**
	 * @brief Owner thread, while no ticket is prepared (the host's async epochs stopped): the persistent epochs whose graphics
	 * work the host executes itself, in its own command buffers (ExternalEpochExecution). Their tickets record their graphics
	 * batches into secondary lists, and a pass of theirs recorded at execution (ExternalPassDesc::recordAtExecution) is recorded by
	 * the host's execution; it must run on the graphics queue. Their batches on other queues are recorded and submitted as any
	 * other ticket's. A recording of one with a pass recorded at execution is never kept for reuse.
	 */
	void SetExternalPersistentEpochs(std::vector<uint32_t> epochs);
	bool IsExternalPersistentEpoch(uint32_t epoch) const noexcept;
	/**
	 * @brief Before CompileStructural: a pass recorded at execution (ExternalPassDesc::recordAtExecution) of an epoch that is not
	 * external is recorded inline. Its late batch is recorded when the execution submits it, on the submitting thread (a ticket's:
	 * after the run's commit), into a primary list of its queue's shared pool, with the admission's barriers before and after it,
	 * and that list is submitted in the batch's place, with the batch's waits and signals. No secondary list, no extra submission,
	 * any queue. For a host that owns its queues (no other API's stream to run external epochs in). A kept recording's late batch is
	 * recorded again at each submission (PreparedPass::RecordAgain), into the same list. A replayable late batch whose passes are
	 * all keyed by their skip answers (PreparedPass::KeyedBySkip: gated copies and clears) submits its list again while those
	 * answers are unchanged, instead of recording it. Off (the default): such a pass must be an external epoch's.
	 * GraphHost::SetInlineAtExecution sets it on every graph it builds.
	 */
	void SetInlineAtExecution(bool enabled) noexcept;
	bool InlineAtExecution() const noexcept { return m_inlineAtExecution; }
	// A queue slot the host's stream runs: the graphics queue's, or one on the same native queue (a kind the device aliases to it).
	// An external epoch's batches on it are the host's to execute, in its stream's order.
	bool InHostStream(uint32_t slot) const noexcept;
	// The secondary lists an external epoch's batches on that slot record into.
	std::shared_ptr<CommandListPool> ExternalSecondaryPool(uint32_t slot);
	// The lists of an epoch that its holders let go together.
	enum class KeptListKind : uint8_t {
		Recordings,   // its kept recordings
		Handoffs,     // its cached ticket handoffs
		InlineLists,  // the lists its kept recordings' inline late batches keep for their keys
	};
	// The kept-list group (CommandListPair::group) of one kind of an epoch's kept lists.
	uint64_t KeptListGroup(uint32_t epoch, KeptListKind kind) const noexcept;
	// Owner thread. run: the run it is prepared for (GraphHost's run lease, or a published copy's run). Its lease index is the
	// frame index of the run's statistics range, upload pages and preparation data, and the run is what its recording's
	// RecordingContext::Run names. hostFrame numbers the execution (its statistics and lifecycle). hostData: what the passes prepare for
	// (FramePreparationContext::preparationData), e.g. a scene revision; retained while it records. admissionOnly: the ticket
	// carries the admission alone, and its recording is bound before submission (BindPersistentTicketRecording) - an epoch
	// recorded ahead, for a revision (GraphHost::RequestEpochRecording).
	std::shared_ptr<PersistentTicket> PreparePersistentTicket(rhi::Device device, uint32_t epoch, RunRef run, uint64_t hostFrame,
		std::shared_ptr<const IHostExecutionData> hostData = {}, bool admissionOnly = false);
	// The ticket's recording (one segment), or null; the ticket keeps it.
	static std::shared_ptr<const PersistentRecording> PersistentTicketRecording(const PersistentTicket& ticket) noexcept;
	// Whether it may be submitted again and again (every pass replayable, recorded for resubmission).
	static bool PersistentRecordingReplayable(const PersistentRecording& recording) noexcept;
	// Any thread: whether every versioned slot it bound still has the version it was recorded with as its current one.
	static bool PersistentRecordingVersionsCurrent(const PersistentRecording& recording) noexcept;
	// Submitting thread: whether that holds for what the ticket will run. One that is not current must not run in place of one prepared
	// now: it would read and write the version the slot had.
	static bool PersistentTicketVersionsCurrent(const PersistentTicket& ticket) noexcept;
	// Any thread: the first versioned slot whose current version is not the one the recording bound, named with both version
	// numbers. Empty when every slot is current.
	static std::string PersistentRecordingStaleVersion(const PersistentRecording& recording);
	// Any thread: whether no backing the recording bound has moved since (relocation::Service). A kept recording that is not current
	// keeps the old memory alive, so it is recorded again. It may still be submitted meanwhile when the move left it a replica;
	// PersistentTicketEligible says so.
	static bool PersistentRecordingBackingsCurrent(const PersistentRecording& recording) noexcept;
	// Any thread: whether it holds memory of the past, by a backing that moved or by a version that a newer one replaced. A version that
	// waits to be adopted is not of the past.
	static bool PersistentRecordingSuperseded(const PersistentRecording& recording) noexcept;
	// The owner thread, of a ticket not handed out: whether its recordings or candidates do. It may still be submitted, and holds that
	// memory until it is.
	static bool PersistentTicketSuperseded(const PersistentTicket& ticket);
	// For a block report (relocation::ReadBlocks): the memory the graph itself keeps, a recording's and a ticket's. The owner thread, with
	// the thread that prepares the graph held still. graph: what to call it.
	void ListKept(std::string_view graph, relocation::Keepers& keepers) const;
	static void ListKept(std::string_view who, const PersistentRecording& recording, relocation::Keepers& keepers);
	static void ListKept(std::string_view who, const PersistentTicket& ticket, relocation::Keepers& keepers);
	// Any thread: the first resource whose bound backing moved, by global ID. Empty when every backing is current.
	static std::string PersistentRecordingStaleBacking(const PersistentRecording& recording);
	// Submitting thread: binds a recording made ahead (PreparePersistentTicket for the same epoch and slot) to an admission-only
	// ticket. It must have been recorded for the ticket's publication, bindings and descriptor heaps; otherwise false, with why, and the
	// ticket unchanged. A revision ticket (PrepareRevisionTicket) instead takes the candidate admitted for exactly this recording.
	static bool BindPersistentTicketRecording(PersistentTicket& ticket, std::shared_ptr<const PersistentRecording> recording,
		std::string* why = nullptr);
	// Revision-driven epochs (immutable inputs). A recording made for host data (a revision) resolves the graph's resolvers through
	// it (ResolverCaptureContext of IHostExecutionData), so its publication and bindings are the revision's own, and it holds them.
	// Owner thread: a ticket for a published copy's run that prepares nothing from live state: its admissions are its candidates',
	// one per recording it may be submitted with (AddPersistentTicketCandidate); the bind takes one, completion abandons the rest.
	// retire: release the executions the GPU has finished first. A host whose own loop retires them already passes false.
	std::shared_ptr<PersistentTicket> PrepareRevisionTicket(uint32_t epoch, RunRef run, uint64_t hostFrame, bool retire = true);
	// Owner thread: admits the recording's publication as a candidate of the revision ticket. Lock-free against a bind on the
	// submitting thread (an append-only list); a recording published to that thread after this call is always found.
	void AddPersistentTicketCandidate(PersistentTicket& ticket, std::shared_ptr<const PersistentRecording> recording);
	// Replayable recordings. A ticket's recording, when every pass of it is replayable (PreparedPass::IsReplayable) and its
	// execution has nothing late-bound, is recorded for resubmission. Only a recording made for host data (a revision's
	// published copy, GraphHost::RequestEpochRecording) is submitted again. A live ticket's recording is used once, and nothing
	// keeps it. Replayable recordings have no profiler GPU zones, and no GPU statistics queries in the shared pool (recreated
	// as passes register, and indexed by run): with SetPersistentRecordingTimestamps, each records into queries of its own.
	void SetPersistentRecordingReuse(bool reuse) noexcept { m_persistentRecordingReuse = reuse; }
	bool PersistentRecordingReuse() const noexcept { return m_persistentRecordingReuse; }
	// Pass and barrier-batch timestamps in recordings kept for resubmission (off by default): each such list records into
	// queries it owns (IStatisticsService::CreateOwnedTimestamps), resolved by every submission and read when its frame slot
	// completes (IStatisticsService::GetCompletedTimestamps). Read when a list is recorded: set it before the graph records
	// (GraphHost::SetRecordingTimestamps rebuilds the graph for it).
	// Lists: one range per kept list (its entry barriers to its exit), no pass or barrier ranges: a stage's GPU time at about
	// one drain per list instead of one per range.
	void SetPersistentRecordingTimestamps(bool enabled) noexcept {
		m_persistentRecordingTimestamps = enabled ? RecordingTimestampMode::Passes : RecordingTimestampMode::Off;
	}
	void SetPersistentRecordingTimestampMode(RecordingTimestampMode mode) noexcept { m_persistentRecordingTimestamps = mode; }
	bool PersistentRecordingTimestamps() const noexcept { return m_persistentRecordingTimestamps != RecordingTimestampMode::Off; }
	RecordingTimestampMode PersistentRecordingTimestampMode() const noexcept { return m_persistentRecordingTimestamps; }
	struct PersistentRecordingStats {
		uint64_t recorded = 0;    // tickets recorded (owner thread)
		// Tickets admitted at submission with their prediction's plan (the ledger held what the executable found last), and those
		// planned against the ledger (SynchronousAdmission::TakePredictionCounts).
		uint64_t predicted = 0, planned = 0;
	};
	// Since the last call (any thread).
	PersistentRecordingStats TakePersistentRecordingStats() noexcept;
	// Returns the last value the submission signals on each queue slot it used (empty when abandoned).
	std::vector<std::pair<uint32_t, uint64_t>> CompletePersistentTicket(PersistentTicket& ticket, const PersistentTicketSubmission& submission);
	// GPU completion values for one pass of retirement over several graphs. Each value is read once per timeline, because
	// each read is a driver call and the host's graphs share their queue timelines. Clear it before each pass.
	class CompletedTimelineValues {
	public:
		uint64_t Of(rhi::Timeline& timeline) {
			for (const auto& [known, value] : m_values)
				if (known == &timeline) return value;
			const uint64_t value = timeline.GetCompletedValue();
			m_values.emplace_back(&timeline, value);
			return value;
		}
		void Clear() noexcept { m_values.clear(); }
	private:
		std::vector<std::pair<const rhi::Timeline*, uint64_t>> m_values;
	};
	// Owner thread: releases executions the GPU has finished (the retirement Execute does before submitting). A graph none of
	// whose executions the GPU has reached returns at once. completed: the values read already in this pass, or null.
	void RetirePersistentExecutions(CompletedTimelineValues* completed = nullptr);
	// Submitting thread; they touch nothing the owner thread uses.
	static uint32_t PersistentTicketEpoch(const PersistentTicket& ticket) noexcept;
	// The run it was prepared for (PreparePersistentTicket, PrepareRevisionTicket).
	static RunRef PersistentTicketRun(const PersistentTicket& ticket) noexcept;
	static uint64_t PersistentTicketHostFrame(const PersistentTicket& ticket) noexcept;
	// The execution the ticket prepared. It is submitted, or poisoned, when the ticket completes (CompletePersistentTicket).
	static ExecutionHandle PersistentTicketExecution(const PersistentTicket& ticket) noexcept;
	// After RecordTakenUploads planned the ticket's uploads by queue: its batches off the graphics queue that will not wait for
	// the graphics queue's uploads (statistics); 0 when not planned.
	static uint32_t PersistentTicketSparedUploadWaits(const PersistentTicket& ticket) noexcept;
	// Whether any batch of the ticket's segments runs on queue slot `queue`.
	static bool PersistentTicketUsesQueue(const PersistentTicket& ticket, uint32_t queue) noexcept;
	// After RecordTakenUploads planned the ticket's uploads by queue (statistics; zeros when not planned):
	// - lateRouted, lateWaits: its destinations that are a late-bound version's backing (VersionedBuffer::CreateLateBound) that went to a
	//   declaring batch's queue, and those a batch off the graphics queue waits for;
	// - undeclared: its destinations no batch declares. Each one made every batch off the graphics queue wait.
	struct TicketUploadStats {
		uint32_t lateRouted = 0, lateWaits = 0, undeclared = 0;
	};
	static TicketUploadStats PersistentTicketUploadStats(const PersistentTicket& ticket) noexcept;
	// Every pass it prepared would still prepare the same invocation (RenderGraphPass::RevisionHash).
	static bool PersistentTicketCurrent(const PersistentTicket& ticket);
	// Submitting thread, once the ticket has its recording: whether every version that recording bound may be submitted
	// (BackingVersion::MaySubmit). Holding a version keeps its memory, and says nothing about whether its contents are still the
	// resource's. One load while no version was prepared, revoked or abandoned since the recording was last checked. why: the first
	// one that may not.
	static bool PersistentTicketEligible(const PersistentTicket& ticket, std::string* why = nullptr);
	// Why a ticket is not current (diagnostics): the first unchecked pass, or the first pass whose revision changed.
	static std::string PersistentTicketStaleReason(const PersistentTicket& ticket);
	// Submits the packets with values from nextQueueValues (the last value assigned per queue slot, advanced
	// here). Returns false when a packet failed.
	// Consecutive batches on one queue go to that queue in one submission, which waits for all their waits and signals the last
	// batch's value. Their order and the barriers between them are unchanged. A ticket that is not external puts the entry
	// barriers of a submission's batches in one handoff list ahead of its first batch. Barriers for a queue-family transfer, and
	// those that discard or start from Undefined, stay ahead of their own batch.
	// uploadsDone: the queue slot and value that signal the uploads recorded ahead of the ticket (RecordTakenUploads), when
	// there are any. They precede the ticket on their own queue only, so a batch on another queue waits for them: every such
	// batch, unless RecordTakenUploads planned the ticket's uploads by queue (queueLists), and then only a batch that uses
	// what they write. The uploads it recorded on another queue go to that queue just ahead of its first batch there.
	// frameWait: the frame-wait timeline's value (SetFrameWaitTimeline) every batch waits for; 0 for none.
	// An external epoch's ticket (out.external) submits its batches off the graphics queue here and gives the rest to its host
	// (ExternalEpochExecution). streamUploads: its graphics-queue uploads were recorded for the host's stream, ahead of its first
	// segment. A batch off the graphics queue that uses them waits for a segment of their own (the first).
	// carry: several tickets submitted back to back, holding the sequencer across them, share queue submissions. This
	// ticket's first group of batches joins the group the carry holds when both are on one queue and the new group
	// waits for nothing the held one does not. Any other submission of this ticket submits the held group first. carryOut: this
	// ticket's last group is held in the carry instead of submitted, for the next ticket to join. FlushSubmitCarry submits it.
	struct SubmitCarry;
	// The ticket's upload lists, recorded by the caller, for SubmitPersistentTicket to submit before its batches. They signal `signal`
	// on their queue's timeline. They go in the ticket's first queue submission when they can; otherwise in a submission of their
	// own, before anything else of the ticket.
	struct TicketUploads {
		std::span<const rhi::CommandList> lists;
		rhi::Queue queue{};
		uint32_t queueSlot = UINT32_MAX;
		rhi::TimelinePoint signal{};
		bool withBatches = false;  // set when they went in the ticket's first submission
	};
	// After the ticket's commit, on the thread that committed it, before the ticket goes to the submitting thread: records its inline
	// late batches (SetInlineAtExecution). For each segment with one it asks the passes' skip answers once, finds the untouched
	// resources from the ticket's own backings (its publication's and its frame rebindings: no ledger), keeps both for
	// SubmitPersistentTicket, and records each inline batch's list (PreparedRhiExecutionBatch::RecordAhead). So the submitting
	// thread admits, records the handoff barriers and submits, and records no pass. Not for an external epoch's ticket.
	void RecordPersistentTicketLate(PersistentTicket& ticket);
	bool SubmitPersistentTicket(PersistentTicket& ticket, std::span<uint64_t> nextQueueValues, PersistentTicketSubmission& out,
		std::pair<uint32_t, uint64_t> uploadsDone = {UINT32_MAX, 0}, uint64_t frameWait = 0, bool streamUploads = false,
		SubmitCarry* carry = nullptr, bool carryOut = false, TicketUploads* uploads = nullptr);
	// A carry for SubmitPersistentTicket, and its submission. FlushSubmitCarry submits the group the carry holds (nothing when it
	// holds none). Its batches were committed as submitted when they were held. False when the queue refused it. merged: how many
	// tickets' groups it held.
	static std::shared_ptr<SubmitCarry> MakeSubmitCarry();
	static bool FlushSubmitCarry(SubmitCarry& carry, uint32_t* merged = nullptr);
	// The tickets whose held group the next ticket's joined, since the last call.
	static uint64_t TakeSubmitCarryJoins(SubmitCarry& carry) noexcept;
	// Submitting thread, holding the sequencer (HoldPersistentSequencer) until the ticket is submitted: admits each of the
	// ticket's segments against the ledgers as they are now. queueValues: what the host has submitted on each queue slot.
	void AdmitPersistentTicket(PersistentTicket& ticket, std::span<const uint64_t> queueValues);
	// An admitted ticket that will not be submitted: its admissions go (holding the sequencer).
	void AbandonPersistentTicketAdmission(PersistentTicket& ticket);
	std::unique_lock<std::recursive_mutex> HoldPersistentSequencer() const;
	// Ticket uploads, in two parts, for a host whose submissions run on another thread than the commits that queue uploads.
	// TakePendingUploads runs on the upload service's owner thread, right after the commit: it takes everything the service holds
	// for the next submission. Uploads queued later wait for the next take.
	// RecordTakenUploads then records what was taken, later and on any thread, into `list` as plain buffer copies, without the
	// graph's registry or admission: a full barrier (against the work before them), then the copies, whose destinations are left
	// for the next execution's entry barrier. The list ends with a full barrier, so the execution after it on its queue sees the
	// copies. keepAlive owns the staging they read until the GPU is done with the slot. False when an upload is not a
	// pointer-targeted buffer copy: the host fails the ticket.
	// Queue-scoped uploads (ticket and queueLists given): queueLists holds, per queue slot, an open list of that queue (an empty
	// handle for none; the graphics slot's is ignored). A staged upload whose destination the ticket first uses on another queue -
	// with every batch that uses it ordered after that queue's first batch, and nothing in `list` touching it - is recorded into
	// that queue's list instead (after a full barrier against the work before it on that queue), which SubmitPersistentTicket
	// submits just ahead of the queue's first batch, with the waits a write into the destination needs against earlier
	// executions. The plan also records which batches on other queues use what `list` writes: only they wait for uploadsDone.
	// `recorded` then means that `list` itself took a copy; queueCopies, when given, receives the copies recorded into
	// queueLists. Without a ticket or queueLists, everything goes into `list` and every batch on another queue waits.
	struct TakenUploads {
		std::vector<rhi::ResourceHandle> graphicsBuffers;  // what the upload pass's copies write
		std::function<void(rhi::CommandList&)> recordCopies;  // records the upload pass's copies; null when it queued none
		std::shared_ptr<void> keepAlive;                      // the staging those copies read
		std::vector<std::shared_ptr<runtime::StagedUploadBatch>> staged;  // the staged batches, in order
		runtime::StagedOwners owners;  // theirs: for StagedUploadBatch::RetireOwners once the ticket was submitted, else dropped
		bool supported = true;  // false: an upload is not a pointer-targeted buffer copy
		bool Any() const noexcept { return recordCopies || !staged.empty(); }
	};
	TakenUploads TakePendingUploads(rhi::Device device, uint32_t slot);
	bool RecordTakenUploads(TakenUploads& taken, rhi::CommandList& list, std::shared_ptr<void>& keepAlive, bool& recorded,
		PersistentTicket* ticket = nullptr, std::span<rhi::CommandList> queueLists = {}, size_t* queueCopies = nullptr);
	// Submitting thread, holding the sequencer, before AdmitPersistentTicket: each texture the staged uploads write gets its
	// ledger state, Common on the graphics queue, as its copies leave it (StagedUploadBatch::RecordCopies). The ticket's own
	// entry barriers then start from there. Throws when a queue has used one of the textures already.
	void SeedTakenTextureUploads(const TakenUploads& taken, uint32_t graphicsSlot);
	// The epoch the next Update/Execute runs; persistent::AllEpochs runs every pass.
	void SetPersistentEpoch(uint32_t epoch) noexcept { m_persistentEpoch = epoch; }
	uint32_t PersistentEpoch() const noexcept { return m_persistentEpoch; }
	// Whether a pass of that epoch takes part in the current execution.
	bool RunsInPersistentEpoch(uint32_t passEpoch) const noexcept {
		return m_persistentEpoch == UINT32_MAX || passEpoch == UINT32_MAX || passEpoch == m_persistentEpoch;
	}

	// An external client on this graph's queue slots and queue boundary. Under m_externalClientMutex.
	std::unique_ptr<ExternalClient> MakeExternalClient(const char* name, size_t capacity) const;
	// The executable of the selected publication. Null before the first preparation. Owner thread.
	std::shared_ptr<const persistent::ExecutableGeneration> SelectedExecutable() const;
	void CompileStructural();
	void ResetForFrame();
	void ResetForRebuild();
	void Setup();
	// Builds off the owner thread (GraphHost::BuildEpochGraph). Setup leaves out the steps that touch objects other graphs share
	// while those graphs run:
	// - sizing the shared statistics query heap,
	// - setting up the named passes, whose pass objects every graph of the runtime shares (the host's upload pass).
	// FinishSharedSetup runs them later, on the owner thread, while nothing else uses those objects. Call before Setup.
	void DeferSharedSetup(std::vector<std::string> sharedPasses) {
		m_sharedSetupDeferred = true;
		m_sharedSetupPasses = std::move(sharedPasses);
	}
	void FinishSharedSetup();
	// The work the first preparation would otherwise do inline: lower every pass, request its pipelines and wait for them, and
	// build and install the first publication (its schedule). After Setup, before the first preparation. Any thread that owns the
	// graph alone. A graph already prepared is left as it is.
	// The alias placement is left to the first preparation (PlaceDeferredPersistentAliases): placing re-materializes the transients,
	// and those resource objects are shared with the graph the epoch still runs (and with any other build of it in flight), whose
	// next preparation would then find its bindings moved under it.
	void PrepareFirstPersistentBuild();
	// The alias placement PrepareFirstPersistentBuild left to the first preparation, run now. Owner thread, once the graph is
	// attached and before its first preparation. Nothing when the graph has placed already. GraphHost calls it at a synchronous
	// host's attach, so the graphs attached together place in epoch order before any of them records.
	void PlaceDeferredAliasesNow();
	// Before CompileStructural, on a graph built detached: the context its passes' resolvers are captured with and its first
	// publication binds versions with. Each preparation replaces it with its own (UpdateExecutionContext::resolverCaptureContext).
	// GraphHost::BuildEpochGraph gives one that names each texture's reshaped version (array-size versions, VersionedResource).
	void SetBuildCaptureContext(std::shared_ptr<const ResolverCaptureContext> context) noexcept { m_resolverCaptureContext = std::move(context); }
	// How the next execution runs (RenderGraphPersistentState.h, PersistentExecution::Options). Plain executions use the
	// defaults; a ticket's set its ticket.
	struct PersistentExecutionOptions {
		PersistentTicket* ticket = nullptr;
		bool admissionOnly = false;
		bool hostData = false;
		// What the recording's RecordingContext::Run names. Without one: UpdateExecutionContext::run, else the execution's frame
		// index outside a lease (RunRef::Unleased).
		std::optional<RunRef> run;
	};
	void Update(const UpdateExecutionContext& context, rhi::Device device) { Update(context, device, PersistentExecutionOptions{}); }
	void Update(const UpdateExecutionContext& context, rhi::Device device, const PersistentExecutionOptions& options);
	void Execute(PassExecutionContext& context);
	GpuPassRangeBegin m_gpuPassRangeBegin;
	GpuPassRangeEnd m_gpuPassRangeEnd;
	// Update: the passes' own updates, then the next execution's preparation (PreparePersistentFrame).
	void UpdateOnPreparationOwner(const UpdateExecutionContext& context, rhi::Device device,
		const PersistentExecutionOptions& options);
	std::string GetTechniquePathForPassName(std::string_view passName) const;

	struct AnyPassAndResources {
		PassType type = PassType::Unknown;
		std::variant<std::monostate, RenderPassAndResources> pass;
		std::string name;

		AnyPassAndResources() = default;

		explicit AnyPassAndResources(RenderPassAndResources const& rp)
			: type(PassType::Render), pass(rp) {}
		explicit AnyPassAndResources(RenderPassAndResources&& rp)
			: type(PassType::Render), pass(std::move(rp)) {}

	};
	// Sets up one render pass: its runtime services, its registry view, then its own Setup.
	void SetupRenderPass(AnyPassAndResources& pass);

	// Compiler implementation data deliberately lives outside this public header.
	// This keeps compiler algorithm/layout changes from rebuilding all ORG clients.
	struct Node;
	struct CompilerState;
	// Preparation, on the owner thread: BindPersistentFrame polls the passes' declarations and backings and installs the
	// edits they make (a structural one builds on a worker); PreparePersistentExecution then prepares an execution
	// against the selected publication.
	struct PersistentExecution;
	void PreparePersistentFrame(rhi::Device device, uint32_t frameIndex, const IHostExecutionData* hostData, float deltaTime,
		const PersistentExecutionOptions& options);
	void BootstrapPersistentGraph();
	// bootstrap: the first, whose passes were all just declared.
	void BindPersistentFrame(bool bootstrap);
	PersistentExecution PreparePersistentExecution(rhi::Device device, uint32_t frameIndex, const IHostExecutionData* hostData,
		float deltaTime, const PersistentExecutionOptions& options);
	// Execution of the prepared one: its uploads, then its main segment's admission, recording and submission.
	void ExecutePersistentFrame(PassExecutionContext& context);
	void SubmitPersistentUploads(PersistentExecution& execution);
	// One execution of the prepared segment, in phases (RenderGraphPersistentExecute.cpp). Admit returns false when the
	// segment needs nothing more: it was empty, admission-only, or took a kept recording.
	struct PersistentSegmentRun;
	// The execution's waits with those on another device's timelines relayed to the batch's device (docs/pipelines.md, "When pipelines build").
	std::vector<std::vector<compiler::ExecutionTimelinePoint>> RelayCrossDeviceWaits(PersistentSegmentRun& run,
		const std::vector<std::vector<compiler::ExecutionTimelinePoint>>& waits, std::vector<compiler::PreparedTimelineBinding>& extraTimelines);
	bool AdmitPersistentSegment(PersistentSegmentRun& run);
	void RecordPersistentSegment(PersistentSegmentRun& run);
	void SubmitPersistentSegment(PersistentSegmentRun& run);
	// skipAliasCandidates leaves alias-eligible transients unmaterialized so the
	// structural build can place them (see PlanPersistentAliasPlacement).
	void MaterializePersistentStandalone(std::span<Resource* const> resources, bool skipAliasCandidates = false);
	// A resource a pass on another device uses: one shared D3D12 allocation, imported into Vulkan, as its representation on
	// every device (the primary's included). Its descriptors on each device name that device's representation. Kept while
	// the backing lives; the resource's next materialization clears them and the next binding makes new ones.
	void EnsurePersistentRepresentations(Resource& resource);
	// A multi-device resource placed in a shared alias pool (SharedAliasHeaps): its representations are resources placed at
	// `offset` of the pool's D3D12 heap and of its Vulkan import, published with the placement so bindings treat them as aliased.
	void PlaceSharedRepresentations(Resource& concrete, const std::shared_ptr<const AliasHeapGeneration>& heap, uint64_t poolID,
		uint64_t offset, uint64_t size);
	// Whether a multi-device resource can be placed in a shared alias pool: a buffer, or a 2D texture without render target or
	// depth use whose format the Vulkan device can place in an imported D3D12 heap.
	bool IsSharedAliasEligible(Resource* concrete) const;
	// A shared candidate's allocation size and alignment: the larger of the two devices'.
	rhi::ResourceAllocationInfo SharedAliasAllocationInfo(Resource* concrete) const;
	bool IsPersistentAliasCandidate(Resource* concrete) const;
	// Returns true when the edit changed (placement edges or bindings) and needs
	// another build before installation.
	// The memory widget's frame-graph timeline over the selected persistent executable: per batch, the bytes its passes touch
	// (memory: resource ID -> bytes and category) and the live bytes with and without the alias pools.
	void BuildPersistentFrameGraphSnapshot(ui::FrameGraphSnapshot& out,
		const std::unordered_map<uint64_t, std::pair<uint64_t, std::string>>& memory) const;
	// Frees the alias pools no structural plan has placed into for autoAliasPoolRetireIdleFrames frames.
	void RetireIdlePersistentAliasPools(PersistentExecutionState& state);
	bool PlanPersistentAliasPlacement(persistent::GraphEditTransaction& edit, const persistent::SelectedPublication& scheduled);
	// Gives the frame transient observer (SetFrameTransientObserver) every resource the schedule's passes use.
	void ReportFrameTransientUses(const persistent::SelectedPublication& scheduled);
	// The sealed-write check at a graph's plan: a pass that writes a Static (sealed) resource is reported
	// (relocation::ReportSealedWrite).
	void CheckSealedWrites(const persistent::SelectedPublication& scheduled);
	// The first preparation of a graph PrepareFirstPersistentBuild built: its alias placement, planned against the installed
	// schedule, built and installed (a structural edit). Nothing otherwise.
	void PlaceDeferredPersistentAliases();
	void BindUnboundPersistentEntries(persistent::GraphEditTransaction& edit);
	// Structural build: bind, schedule, plan alias placement, rebuild if needed.
	std::shared_ptr<const persistent::SelectedPublication> BuildPersistentStructural(persistent::GraphEditTransaction& edit);
	// Worker-side structural builds: the transaction is prepared on the owner,
	// its schedule/placed builds run on a task worker while frames keep the
	// selected publication; binding edits made meanwhile are replayed onto the
	// result before a rebased install.
	void SubmitPersistentStructuralBuild(const std::vector<uint32_t>& structural, const std::vector<uint32_t>& growGroups, rhi::Backend primaryBackend,
		bool forceInline = false);
	void AdvancePersistentStructuralBuild(std::vector<uint32_t>& structural);
	// Blocks until the pending structural build is installed (a relower that cannot be prepared against the live publication).
	void DrainPersistentStructuralBuild(std::vector<uint32_t>& structural);
	void RunPersistentStructuralBuildPhase(bool validated);
	// Compile-dump mode for the persistent graph: written once per selected executable.
	void WritePersistentGraphDebugDump(const persistent::SelectedPublication& selected) const;
	// Schedule introspection, owner thread. Traces the selected executable and its epochs' when it is not the traced one.
	void RefreshPersistentScheduleTraces(const persistent::SelectedPublication& selected);
	// Records the submission waits filled into the persistent state's scratch for one execution of `executable` (a segment
	// labelled segmentLabel), and publishes a snapshot once per round of executions.
	void RecordPersistentScheduleSubmission(const persistent::ExecutableGeneration& executable, uint64_t frame);
	void RecordPersistentTicketScheduleSubmissions(const PersistentTicket& ticket);
	void PublishPersistentScheduleSnapshot();
	std::atomic<bool> m_scheduleTraceEnabled{false};
	std::atomic<std::shared_ptr<const PersistentScheduleSnapshot>> m_scheduleSnapshot;
	// PersistentDeclaredVersions. PublishDeclaredVersions refreshes it on the preparing thread when the versioned slots changed.
	std::shared_ptr<DeclaredVersions> m_declaredVersions = std::make_shared<DeclaredVersions>();
	void PublishDeclaredVersions();
	std::vector<uint32_t> m_persistentEpochOrder;
	bool m_persistentExternalHomeStates = false;
	std::shared_ptr<PersistentAliasArena> m_persistentAliasArena;
	std::shared_ptr<FrameAliasArena> m_frameAliasArena;  // SetFrameAliasRegion
	AliasSpan m_frameAliasSpan{};
	uint32_t m_frameAliasLane = 0;
	FrameTransientObserver m_frameTransientObserver;  // SetFrameTransientObserver
	PlacementSummaryObserver m_placementSummaryObserver;  // SetPlacementSummaryObserver
	FramePlacementProbe m_framePlacementProbe;            // SetFramePlacementProbe
	FramePlacementSource m_framePlacementSource;          // SetFramePlacementSource
	FramePlacementEnabled m_framePlacementEnabled;        // SetFramePlacementEnabled
	// FramePlacementInUse, written by each alias plan.
	std::atomic<bool> m_framePlacementPlanned{false};
	std::atomic<uint64_t> m_framePlacementVersion{0}, m_framePlacementPlaced{0};
	// SetExternalPersistentEpochs; and the secondary lists their tickets record into, per queue slot in the host's stream (graphics
	// lists, made at their first ticket).
	std::vector<uint32_t> m_externalPersistentEpochs;
	bool m_inlineAtExecution = false;  // SetInlineAtExecution
	std::shared_ptr<const org::RecordingTags> m_recordingTags;  // SetRecordingTag
	std::mutex m_externalSecondaryPoolsMutex;
	std::vector<std::shared_ptr<CommandListPool>> m_externalSecondaryPools;
	bool m_persistentRecordingReuse = false;
	SharingChangePolicy m_sharingChangePolicy = SharingChangePolicy::Inline;
	RecordingTimestampMode m_persistentRecordingTimestamps = RecordingTimestampMode::Off;
	std::atomic<uint64_t> m_recordingsRecorded{0};
	uint32_t m_persistentEpoch = UINT32_MAX;
	PersistentExecuteTimings m_lastPersistentExecuteTimings{};
	ExternalQueueBoundary m_externalQueueBoundary{};
	std::unique_ptr<CompilerState> m_compilerState;
    std::shared_ptr<const ResolverCaptureContext> m_resolverCaptureContext;
    std::shared_ptr<const IHostExecutionData> m_asyncUpdateHostData;

	std::vector<IResourceProvider*> _providers;
	ResourceRegistry _registry;
	struct ResolverHandleCacheEntry {
		std::shared_ptr<const void> dependencyIdentity;
		ResolverResourceSetIdentity resourceSetIdentity{};
		uint64_t registryGeneration = 0;
		std::shared_ptr<const std::vector<ResourceHandleAndRange>> handles;
	};
	std::unordered_map<const void*, ResolverHandleCacheEntry> m_resolverHandleCache;
	uint64_t m_resourceRegistryGeneration = 1;
	uint64_t m_resolverHandleCacheHitsThisFrame = 0;
	uint64_t m_resolverHandleCacheMissesThisFrame = 0;
	std::unordered_map<ResourceIdentifier, IResourceProvider*, ResourceIdentifier::Hasher> _providerMap;
	std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> m_resolvedResourceAliases;
	// The names looked up (LookedUp). Locked: a pass may resolve a name while its graph is prepared on the host's thread.
	void NoteLookup(ResourceIdentifier const& rid);
	mutable std::mutex m_lookupMutex;
	std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> m_lookedUp;

	std::vector<IPassBuilder*> m_passBuilderOrder;
	std::unordered_map<std::string, std::unique_ptr<IPassBuilder>> m_passBuildersByName;
	std::unordered_set<std::string> m_passNamesSeenThisReset;

	std::vector<AnyPassAndResources> m_masterPassList;
	std::vector<std::pair<std::string, std::string>> m_structuralExplicitAfterByName;
	std::shared_ptr<Runtime> m_runtime;
	bool m_drivesFrameServices = true;  // SetDrivesFrameServices
	bool m_sharedSetupDeferred = false;  // DeferSharedSetup, until FinishSharedSetup
	bool m_deferFirstAliasPlacement = false;  // PrepareFirstPersistentBuild: its bootstrap leaves the alias placement to the first preparation
	std::vector<std::string> m_sharedSetupPasses;
	DeviceRegistry m_backendDevices;
	std::array<uint8_t, static_cast<size_t>(QueueKind::Count)> m_minAutomaticSchedulingQueuesByKind = { 1, 1, 1 };
	std::unordered_map<std::string, std::shared_ptr<RenderPass>> renderPassesByName;
	std::unordered_map<std::string, std::string> m_passTechniquePathsByName;
	std::unordered_map<std::string, std::shared_ptr<Resource>> resourcesByName;
	std::unordered_map<uint64_t, std::shared_ptr<Resource>> resourcesByID;
	std::unordered_map<uint64_t, std::shared_ptr<Resource>> m_transientFrameResourcesByID;
	std::unordered_map<uint64_t, std::shared_ptr<Resource>> m_dynamicResourcesByStableID;
	std::unordered_map<std::string, std::shared_ptr<Resource>> m_transientFrameResourcesByName;
	org::memory::SnapshotProvider m_memorySnapshotProvider;
	std::shared_ptr<org::runtime::IStatisticsService> m_statisticsService;
	std::shared_ptr<org::runtime::IUploadService> m_uploadService;
	std::shared_ptr<org::runtime::IDescriptorService> m_descriptorService;
	std::shared_ptr<org::runtime::IRenderGraphSettingsService> m_renderGraphSettingsService;
	std::shared_ptr<org::runtime::ITaskService> m_taskService;
	QueueRegistry m_queueRegistry;
	// Declared after the queue registry, so it is destroyed before the queues it submits to.
	std::mutex m_externalClientMutex;
	std::unique_ptr<ExternalClient> m_externalClient;
	std::unique_ptr<ExternalClient> m_relocationClient;
	std::shared_ptr<rhi::TimelinePtr> m_frameWaitTimeline;  // SetFrameWaitTimeline
	std::vector<SharedQueueTimeline> m_sharedQueueTimelines;  // SetSharedQueueTimelines
	uint32_t m_passEpochFilter = UINT32_MAX;  // SetPassEpochFilter (persistent::AllEpochs)
	uint64_t m_frameWaitValue = 0;
	bool m_scopedFrameWait = false;  // SetScopedFrameWait
	std::optional<PresentDependency> m_lastPresentDependency;
	std::string m_presentPass;              // SetPresentPass
	std::shared_ptr<Resource> m_swapchain;  // SetSwapchainResource
	std::shared_ptr<const IVersionedResource> m_swapchainVersions;

	void EnsureMinimumAutomaticSchedulingQueues();

	org::imm::ImmediateDispatch m_immediateDispatch{};

	std::vector<std::unique_ptr<IRenderGraphExtension>> m_extensions;
    std::vector<std::string> m_extensionRegistrationIds;

	UINT64 GetNextQueueFenceValue(size_t queueSlotIndex) {
		return m_queueRegistry.GetNextFenceValue(static_cast<QueueSlotIndex>(static_cast<uint8_t>(queueSlotIndex)));
	}

	void AddResource(std::shared_ptr<Resource> resource, bool transition = false);
	void TrackTransientFrameResource(const std::shared_ptr<Resource>& resource);
	// Lets go of the transient pins of resources no execution binds any more (PersistentInstanceState::retiredPins).
	void ReleaseRetiredPins(std::span<const compiler::ExecutionTimelinePoint> reached);
	// Moves the passes' declarations of a versioned resource off a replaced version, so the graph holds it no more.
	// Owner thread, in BindPersistentFrame.
	void ReleaseReplacedVersionDeclarations();
	void TrackTransientFrameResource(Resource* resource);
	void ShutdownOwnedState();

	/// Dispatches to the injected ITaskService when available, otherwise runs a serial loop.
	void ParallelForOptional(std::string_view taskName, size_t itemCount, std::function<void(size_t)> func, bool override = false) {
		const auto telemetryContext = basic_telemetry::CaptureCurrentContext();
		if (m_taskService && !override) {
			m_taskService->ParallelFor(taskName, itemCount, [telemetryContext, func = std::move(func)](size_t index) mutable {
				basic_telemetry::ContextBinding scopedContext(telemetryContext);
				func(index);
			});
		} else {
			for (size_t i = 0; i < itemCount; ++i) {
				basic_telemetry::ContextBinding scopedContext(telemetryContext);
				func(i);
			}
		}
	}

	void ParallelForOptionalLimited(std::string_view taskName, size_t itemCount, size_t maximumConcurrency,
		std::function<void(size_t)> func) {
		const auto telemetryContext = basic_telemetry::CaptureCurrentContext();
		if (m_taskService) {
			m_taskService->ParallelForLimited(taskName, itemCount, maximumConcurrency,
				[telemetryContext, func = std::move(func)](size_t index) mutable {
					basic_telemetry::ContextBinding scopedContext(telemetryContext);
					func(index);
				});
		} else {
			for (size_t i = 0; i < itemCount; ++i) {
				basic_telemetry::ContextBinding scopedContext(telemetryContext);
				func(i);
			}
		}
	}

	void MaterializeUnmaterializedResources();
	void MaterializeReferencedResources(
		const std::vector<ResourceRequirement>& resourceRequirements,
		const std::vector<std::pair<ResourceHandleAndRange, ResourceState>>& internalTransitions,
		std::string_view debugPassName = {});
	std::vector<std::shared_ptr<Resource>> CaptureRetainedAnonymousKeepAlive(
		const std::vector<ResourceRequirement>& resourceRequirements,
		const std::vector<std::pair<ResourceHandleAndRange, ResourceState>>& internalTransitions) const;
	void ResetStructuralBuildState();

	// Re-runs the pass's declaration against current per-frame state: requirements, transitions, waits, resolver
	// snapshots, referenced resources and (when they depend on it) its registry view and Setup. Persistent execution
	// lowers from this directly; the old compiler's RefreshRetainedDeclarationsForFrame also updates its declaration cache.
	void RedeclarePass(PassAndResources& p, PassType type);
	void WriteVramUsageDebugDump(uint32_t frameIndex) const;
	AnyPassAndResources MaterializeExternalPass(const ExternalPassDesc& desc);
	void RegisterExternalPassName(const ExternalPassDesc& desc, AnyPassAndResources& any);

	struct PassView {
		bool isCompute = false;
		std::span<const ResourceRequirement> reqs{};
		const std::vector<std::pair<ResourceHandleAndRange, ResourceState>>* internalTransitions = nullptr;
	};

	using AutoAliasPlannerStats = org::alias::AutoAliasPlannerStats;

	static PassView GetPassView(const AnyPassAndResources& pr);
	std::vector<AutoAliasReasonCount> autoAliasExclusionReasonSummary;
	std::vector<AutoAliasExcludedResourceDebug> autoAliasExcludedResources;
	std::vector<AutoAliasPoolDebug> autoAliasPoolDebug;
	AutoAliasPlannerStats autoAliasPlannerStats;
	AutoAliasMode autoAliasModeLastFrame = AutoAliasMode::Off;
	AutoAliasPackingStrategy autoAliasPackingStrategyLastFrame = AutoAliasPackingStrategy::GreedySweepLine;
	std::function<AutoAliasMode()> m_getAutoAliasMode;
	std::function<AutoAliasPackingStrategy()> m_getAutoAliasPackingStrategy;
	std::function<bool()> m_getRenderGraphCompileDumpEnabled;
	std::function<bool()> m_getRenderGraphVramDumpEnabled;
	std::function<bool()> m_getRenderGraphBatchTraceEnabled;
	std::function<bool()> m_getAutoAliasEnableLogging;
	std::function<bool()> m_getAutoAliasLogExclusionReasons;
	std::function<bool()> m_getAutoAliasBuildDebugData;
	std::function<uint32_t()> m_getAutoAliasPoolRetireIdleFrames;
	std::function<float()> m_getAutoAliasPoolGrowthHeadroom;
	std::function<void(std::string_view)> m_structuralMaterializeCheckpointCallback;
	std::function<void(std::string_view, std::string_view)> m_structuralMaterializeResourceCheckpointCallback;
};

} // namespace org
