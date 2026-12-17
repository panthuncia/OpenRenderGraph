#pragma once

// What a GraphHost is made with.
// GraphHost keeps its names for these as aliases.

#include <cstdint>
#include <memory>
#include <vector>

#include "Render/RenderGraph/RenderGraphTypes.h"

namespace org {

class Runtime;

// What a GraphHost runs on and how (GraphHost::Desc).
struct HostDesc {
	// The runtime the host's graphs run on (their device, task service and services).
	std::shared_ptr<Runtime> runtime;
	ExternalQueueBoundary queueBoundary{};
	// Frames the CPU may run ahead of the GPU. ExecuteFrame waits for its run of framesInFlight frames back (a frame is each
	// epoch of epochOrder once). A revision-driven epoch's recordings are published as framesInFlight copies.
	uint32_t framesInFlight = 3;
	// Host epochs: the order the host runs them in within its own frame. Each is a graph of its own. Passes declare
	// theirs with ExternalPassDesc::Epoch (untagged ones run in every epoch); ExecuteFrame and SubmitEpoch name the one
	// to run.
	std::vector<uint32_t> epochOrder;
	// RenderGraph::Impl::SetPersistentExternalHomeStates, an interop option: every execution gives each host-owned texture it
	// touches (ExternalTextureResource) back in its home state on the graphics queue, so the host finds its own resources
	// where it left them. Everything else flows through the ledgers.
	bool externalHomeStates = false;
	// One alias arena for every epoch's graph (RenderGraph::Impl::SetPersistentAliasArena): their transients share the same pools,
	// ordered by the runtime's alias ledger. Off: each graph has pools of its own.
	bool sharedAliasArena = true;
	// Async epochs: tickets record replayable recordings (RenderGraph::Impl::SetPersistentRecordingReuse), which revision-driven
	// epochs need: their published copies are submitted again and again. A live ticket's recording is used once and
	// nothing keeps it. Replayable recordings carry no profiler GPU zones.
	bool reuseRecordings = false;
	// With reuseRecordings, async live epochs keep their recordings. Each run of a live epoch takes one of the epoch's kept
	// copies: a lease whose LatchBlock regions stay at its index, like a published copy's. A copy keeps the last replayable
	// recording made for it. While that recording is current, the next ticket of the copy binds it: nothing is prepared or
	// recorded. Current means every pass's revision is unchanged, every versioned slot still has the version it bound, and
	// the epoch's graph was not built again. Otherwise the ticket is prepared and recorded, and its recording is
	// kept if it is replayable. Each reuse clears the copy's latch regions first, whatever their blocks' policy
	// (LatchBlock::ZeroStableRun), and its run gates' open bits (RunGate::ClearOpenAll), so a block the run's commit does not
	// write reads zeros, as in a new lease. Passes recorded at execution are still recorded at every submission.
	// The most kept copies a live epoch makes. When every copy holds a run that is neither done nor sealed, the run takes a
	// lease of its own and records (AsyncStats::liveSpilled).
	uint32_t liveCopiesMost = 64;
	// Async epochs: a ticket's staged uploads whose destination it first uses on another queue than graphics (async compute)
	// are recorded on that queue, just ahead of the ticket's first batch there, instead of on the graphics queue; and a batch
	// on another queue waits for the graphics queue's uploads only when it uses what they write (RenderGraph::
	// RecordTakenUploads' queue-scoped uploads). Off: every upload on the graphics queue, and every batch on another queue
	// waits for them.
	bool queueScopedUploads = true;
	// A batch waits for the frame wait (SetFrameWaitValue) only when one of its passes declares a late-bound buffer whose
	// versions are ready at the frame wait (VersionedBuffer::LateReady::FrameWait). Off: every batch waits for it.
	bool scopedFrameWait = false;
	// Alias placements that are no longer current (another graph's build grew a pool they are in) are reported by
	// StaleAliasPlacementEpochs instead of being rebuilt at the next build point. For an application that builds its epochs'
	// graphs itself (BuildEpochGraph, AttachEpochGraph). Off: the build point rebuilds those graphs.
	bool reportStaleAliasPlacements = false;
	// Async epochs: SubmitEpoch runs the caller's commit and the revision check on the calling thread, then hands the rest of
	// the submission to a submission thread of the host's, in order. That rest is the upload lists, the admission, the passes
	// recorded at execution and the queue submissions. An external epoch's execution is handed out at once (TakeExternalExecution)
	// and filled in on the thread (ExternalEpochExecution::WaitFinished). A queue user that must come after the epochs submitted so
	// far drains the thread first (DrainSubmissions).
	bool submissionThread = false;
	// With a submission thread: the tickets queued together are finished as one group, and a
	// ticket's first queue submission joins the one the ticket before it left held, when both are on one queue and it waits
	// for nothing new (RenderGraph::Impl::SubmitCarry). Only what is already queued is grouped: the thread never waits for more.
	bool mergeTicketSubmissions = false;
	// With mergeTicketSubmissions: the thread keeps a group open for further tickets while every queue the group submits to still
	// has work ahead on the GPU, so no queue runs dry for it. The group also ends when anything else is queued behind the
	// tickets (a present, a seal, a closure), and when a thread waits for the submission thread or for a ticket. A few long
	// submissions cost the GPU less than many short ones.
	bool holdTicketSubmissions = false;
	// With a submission thread: SealSubmitted does not drain the thread. It queues the seal behind the tickets queued so far,
	// and the thread passes it in order. Until then SealedPoint has a pending part (GpuPoint::Pending), and Seals counts the
	// seal already. Off: SealSubmitted drains the thread first.
	bool queuedSeals = false;
	// With a submission thread: synchronous epochs submit on it too (O-M7-1). ExecuteFrame runs on the calling thread up to the
	// end of the epoch's Update: frame pacing, the run's lease, beforePrepare, the passes' updates and the preparation. Then it
	// hands the execution to the thread and returns. The thread does the rest, in order: the uploads, the admission, the
	// recording of stale batches and of passes recorded at execution, the queue submission and the commit. See
	// docs/persistent-epochs.md, "Synchronous epochs on the submission thread", for what that asks of the caller. Off: ExecuteFrame
	// does everything on the calling thread.
	bool executeOnSubmissionThread = false;
	// A retired graph (replaced by an attach) is destroyed on the runtime's deleter thread once its work completes
	// (ReleaseRetiredGraphs), instead of on the owner thread. Its extensions and task workers are shut down, and its alias
	// placements given back (RenderGraph::ReleaseAliasPlacements), on the owner thread first. For a host whose passes,
	// extensions and resources may be destroyed on any thread. Async epochs always do this: there the host's thread gives back
	// the alias placements (it places transients itself) and hands the graph to the deleter thread, which shuts down its task
	// workers. The owner thread does none of it.
	bool destroyRetiredGraphsDetached = false;
	// The first half of the relocation batch's queue fence (relocation::CommitContext::fencePoints): it waits for every
	// registered queue's latest submission. A host whose queues may wait for work it has not submitted yet (a guest's
	// off-stream queues waiting for stream points) turns it off: there the batch could wait on itself. The second half, each
	// graph queue waiting for the batch before its next work, is always on.
	bool relocationFence = true;
	// With a submission thread: relocation batches are queued on it and switch at a later commit. A host whose graphics work may only
	// be submitted by the owner thread (a guest, which puts it in another API's stream) turns it off: each commit then drains the
	// thread, submits its copies itself and switches.
	bool queuedRelocations = true;
};

}  // namespace org
