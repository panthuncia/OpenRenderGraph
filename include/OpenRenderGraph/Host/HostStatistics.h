#pragma once

// What a GraphHost counts and times.
// GraphHost keeps its names for these as aliases.

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "Render/FrameArena.h"
#include "Render/RenderGraph/RenderGraphTypes.h"

namespace org {

// SubmitEpoch counters (GraphHost::TakeAsyncStats).
struct HostAsyncStats {
	uint64_t submitted = 0;
	uint64_t waited = 0;   // the ticket was not ready yet
	uint64_t stale = 0;    // prepared again after beforeSubmit
	uint64_t uploads = 0;  // submissions that carried uploads
	// Desc::queueScopedUploads: staged copies recorded on another queue than graphics, ahead of the batch that first uses them;
	// and batches off the graphics queue spared the wait for the graphics queue's uploads (they use nothing those write).
	uint64_t queueUploadCopies = 0, sparedUploadWaits = 0;
	// Of the staged destinations that are a late-bound version's backing (VersionedBuffer::CreateLateBound): those recorded on a declaring
	// batch's queue, and those a batch off the graphics queue waited for.
	uint64_t lateRoutedUploads = 0, lateUploadWaits = 0;
	// Upload destinations no batch declared. Each made every batch of its ticket off the graphics queue wait for the uploads.
	uint64_t undeclaredUploads = 0;
	uint64_t wakesSkipped = 0;  // submissions whose completion the host's thread took at a GPU wake-up instead of a signal
	uint64_t staleBacking = 0;  // tickets prepared again only because a new version was published since their preparation
	uint64_t rebuilds = 0;      // epoch graphs built again (an epoch's rebuild, or every graph's)
	uint64_t recorded = 0;      // tickets recorded
	// Tickets admitted with their prediction's plan, and those planned against the ledgers (PersistentRecordingStats).
	uint64_t predicted = 0, planned = 0;
	// Revision-driven epochs: copies recorded for requests (RequestEpochRecording), requests completed, and submissions of a
	// revision's recording.
	uint64_t revisionCopiesRecorded = 0, revisionRecordings = 0, revisionSubmissions = 0;
	// Revision-driven tickets held for the next seal because every copy (or the one SetEpochCopy named) held an unsealed run
	// (EpochCopiesBusyError), and copy
	// waits: a ticket whose copy's last run was sealed but not done, put off on the host's thread until the run completes.
	uint64_t copiesBusy = 0, copyWaits = 0;
	// Revision-driven tickets given back at submission because they held another copy than the one the caller named
	// (SetEpochCopy), each replaced by a ticket for the named copy.
	uint64_t copyRepins = 0;
	// Tickets prepared ahead (SetEpochTicketsAhead) dropped before their submission, because one before them was stale.
	uint64_t staleAhead = 0;
	// Live epochs with reuseRecordings: live tickets that bound a kept recording (nothing prepared or recorded), live recordings
	// kept for a copy, live recordings made for a copy that were not replayable, and live runs that found no copy free.
	uint64_t liveReused = 0, liveKept = 0, liveUnkeepable = 0, liveSpilled = 0;
};

// What the runs in flight hold (GraphHost::TakeRunMemoryStats).
struct HostRunMemoryStats {
	uint32_t leasesInFlight = 0;  // open or submitted, not retired (published copies' leases while in use)
	uint32_t leasesPeak = 0;      // the most in flight since the last call
	uint32_t leaseIndices = 0;    // lease indices made (the high water of runs in flight, plus the published copies)
	uint32_t externalRuns = 0;    // of leasesInFlight, external runs (BeginExternalRun)
	uint32_t copyLeases = 0;      // published copies' leases (revision-driven epochs times framesInFlight)
	uint32_t statisticsRanges = 0;  // statistics query ranges held (IStatisticsService::FrameCapacity)
	FrameArena::Stats arena{};
};

// The calling thread's CPU time in an ExecuteFrame, by phase (GraphHost::LastFrameTimings). Diagnostics only.
struct HostFrameTimings {
	double buildUs = 0.0;          // a requested rebuild
	double waitUs = 0.0;           // the frame-pacing wait for the run framesInFlight frames back, and its retirement
	double releaseUs = 0.0;        // deferred upload and descriptor releases
	double beforePrepareUs = 0.0;  // the host's callback (its uploads and inputs)
	double updateUs = 0.0;         // RenderGraph::Impl::Update: pass updates and frame preparation
	double executeUs = 0.0;        // RenderGraph::Impl::Execute: admission, recording, submission
	double signalUs = 0.0;         // recording the frame's completion points
	// SubmitEpoch (async epochs) fills these instead.
	bool async = false;
	double ticketWaitUs = 0.0;     // waiting for the ticket (zero when it was ready)
	double checkUs = 0.0;          // checking it is current, and preparing it again when not
	double uploadsUs = 0.0;        // admitting the ticket and recording the queued uploads
	double submitUs = 0.0;         // handing the uploads and the ticket to the queue, and committing it
	double postUs = 0.0;           // handing the submitted ticket back to the host's thread (its completion)
	PersistentExecuteTimings execute{};
	PersistentUpdateTimings update{};  // updateUs by phase
	// A kept epoch's run (GraphHost::SetKeptEpochs): whether it submitted its copy's kept recording, or recorded and kept it, or
	// recorded a recording that cannot be kept. None for an epoch that keeps nothing.
	KeptRunOutcome kept = KeptRunOutcome::None;
};

// The submission thread's work (GraphHost::TakeSubmitThreadStats).
struct HostSubmitThreadStats {
	uint64_t tickets = 0;             // tickets the thread finished
	uint64_t groups = 0;              // groups of tickets finished together (those queued at once)
	uint64_t joined = 0;              // tickets whose last queue submission the next ticket's first joined
	uint64_t holds = 0;               // groups kept open for further tickets (holdTicketSubmissions)
	uint64_t holdsCaughtUp = 0;       // those the GPU ended: a queue had no more work ahead
	uint64_t discarded = 0;           // tickets it gave back unsubmitted after a failure
	uint64_t peakDepth = 0;           // the most entries queued or in progress at once
	uint64_t backpressureWaits = 0;   // pushes that waited for room
	double backpressureUs = 0.0;      // the time those waited
	uint64_t drains = 0;              // drains that had to wait for the thread
	double drainUs = 0.0;             // the time those waited
	double busyUs = 0.0;              // the thread's time on entries
	std::vector<std::pair<std::string, std::pair<uint64_t, double>>> drainsByCaller;  // why -> (waits, us)
	// Desc::executeOnSubmissionThread: synchronous executions the thread finished, and those that failed there.
	uint64_t executions = 0;
	uint64_t failedExecutions = 0;
	// ExecuteFrame's waits for an execution still queued: the epoch's previous one before its next Update, or a run that frame
	// pacing or a kept copy waits for. Counted only when they had to wait. epochWaitsByReason: why -> (waits, us).
	uint64_t epochWaits = 0;
	double epochWaitUs = 0.0;
	std::vector<std::pair<std::string, std::pair<uint64_t, double>>> epochWaitsByReason;
	// External client submissions made off the thread and queued behind it (ExternalSubmitRouter).
	uint64_t externalQueued = 0;
};

// What the submission thread did with a synchronous execution (Desc::executeOnSubmissionThread). ExecuteFrame's own timings
// (LastFrameTimings) then cover only the calling thread's part: their executeUs is the hand-over, and execute and kept are
// empty.
struct HostSubmittedExecution {
	uint32_t epoch = 0;
	uint64_t hostFrame = 0;   // LastHostFrame of its ExecuteFrame
	double executeUs = 0.0;   // RenderGraph's part of the execution on the thread
	double signalUs = 0.0;    // the run's completion points, its descriptor retirement and statistics
	PersistentExecuteTimings execute{};
	KeptRunOutcome kept = KeptRunOutcome::None;
	bool failed = false;
};

// What the kept epoch's runs did since the last call, and why the ones that recorded did (RenderGraph::KeptRun::reason, counted
// by reason). (GraphHost::TakeKeptStats.)
struct HostKeptStats {
	uint64_t runs = 0, reused = 0, kept = 0, unkeepable = 0;
	std::map<std::string, uint64_t> reasons;
	// Batch reuse (SetKeptBatchReuse): runs that submitted some batches of the kept recording and recorded the rest, the
	// batches submitted again and recorded over all runs, and why the recorded batches recorded, by reason.
	uint64_t partial = 0, batchesReused = 0, batchesRecorded = 0;
	std::map<std::string, uint64_t> batchReasons;
	// The revision audit (SetKeptRecordingAudit): reused runs audited, passes compared, passes whose frame data cannot be
	// compared, and the passes that prepared other frame data while their revision was the same, counted by name.
	uint64_t audited = 0, auditCompared = 0, auditUncomparable = 0, auditMismatches = 0;
	std::map<std::string, uint64_t> mismatches;
	// Staged recordings (RecordStagedCopies) at their first use: submitted, or recorded again (their reasons start "staged: ").
	uint64_t stagedReused = 0, stagedRecorded = 0;
};

}  // namespace org
