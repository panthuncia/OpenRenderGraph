#pragma once

// What a graph and its hosts share without either class: the recording timestamps' mode, the queue boundary with another API,
// the profiler's pass ranges and the timings of an execution. RenderGraph keeps each under its old nested name.

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <rhi.h>

namespace org {

class RenderGraph;
// A segment's recorded packets and what they were recorded for (the publication, bindings, heaps, host tag and every pass's
// revision). Shared, immutable once made. Opaque to applications.
struct PersistentRecording;

// Timestamps in recordings kept for resubmission (GraphHost::SetRecordingTimestampMode).
enum class RecordingTimestampMode : uint8_t { Off, Passes, Lists };
// How a change of that mode reaches the recordings made before it.
enum class RecordingTimestampSwitch : uint8_t {
	Rebuild,      // every graph is built again, which drops them
	RecordAgain,  // the graphs stay: synchronous kept copies record again by themselves, and the caller asks for its own again
};

// GPU ranges around every pass a graph records (a GPU profiler's, e.g. Telemetry/NvPerfCapture).
using GpuPassRangeBegin = std::function<void(rhi::CommandList, rhi::Queue, const char* queueName, const char* passName)>;
using GpuPassRangeEnd = std::function<void(rhi::CommandList, rhi::Queue)>;

// Hosts that share a queue with another API (a queue it
// adopted, with that API's work submitted before and after the graph)
// order that work against the graph with full memory barriers: `entry` at the
// start of each queue's first batch in the frame, `exit` at the end of each
// queue's last batch. Barrier scopes span submissions on the same queue, so no
// semaphores or per-resource transitions are needed. Honored by persistent
// execution. A graph queue the host does not share (an async compute queue)
// is the host's to order: its first submission of an execution after the
// host's work before the execution, and the host's later work after its last
// submission's signals.
struct ExternalQueueBoundary {
	bool entry = false;
	bool exit = false;
};

// The calling thread's CPU time in the last persistent Execute, by phase. Diagnostics: a host that
// reports where an epoch's time goes reads it after Execute returns.
struct PersistentExecuteTimings {
	double retireUs = 0.0;     // retirement of completed executions
	double admissionUs = 0.0;  // admission, seal and recording-job setup
	double acquireUs = 0.0;    // command-list acquisition
	double recordUs = 0.0;     // batch recording (the calling thread joins the task service)
	double submitUs = 0.0;     // queue submission of the recorded batches
	double commitUs = 0.0;     // admission commit, statistics publication, fence bookkeeping
	uint32_t segments = 0;
	uint32_t batches = 0;
};

// The calling thread's CPU time in the last Update, by phase. Diagnostics.
struct PersistentUpdateTimings {
	double passUpdatesUs = 0.0;    // the passes' Update calls
	double beforeCompileUs = 0.0;  // UpdateExecutionContext::beforeCompileFrame
	double prepareUs = 0.0;        // the frame's preparation (PrepareFrame of every pass, bindings, versions, uploads)
};

// Kept recordings of synchronous executions (GraphHost::SetKeptEpochs). A run that names a kept copy
// (PersistentExecutionOptions::keptCopy) checks the copy's kept recording after the passes' Update calls and the frame's
// bindings. When it is current, the run submits it: nothing is prepared or recorded. Otherwise the run prepares and records
// as before, and keeps its recording for the copy when it is replayable. What the last run did, and why it recorded. Owner
// thread.
enum class KeptRunOutcome : uint8_t {
	None,        // the run named no kept copy
	Reused,      // the copy's kept recording was submitted
	Kept,        // recorded, and the recording is kept for the copy
	Unkeepable,  // recorded, and the recording cannot be kept (reason says why)
	// Batch reuse (SetKeptBatchReuse): the current batches of the copy's kept recording were submitted again, and only the
	// stale ones were prepared and recorded (reason names the first stale batch's). The merged recording is kept.
	Partial,
};
struct KeptRun {
	KeptRunOutcome outcome = KeptRunOutcome::None;
	// Kept: why the run recorded, the first condition of the copy's kept recording that failed ("revision: <pass>",
	// "version: <resource>", "frame placement", "binding: <resource>", ...), or "first run" when the copy had none.
	// Unkeepable: why the new recording cannot be kept ("uncheckable: <pass> (no revision hash)"). The copy's next run then
	// records for "not kept: <that reason>".
	std::string reason;
	// The revision audit (SetKeptRecordingAudit), on a reused run it audited: the passes whose frame data was compared, the
	// ones whose frame data cannot be compared, and the passes that prepared other frame data than the kept recording's
	// while their revision was the same (a revision that misses an input).
	bool audited = false;
	uint32_t auditCompared = 0;
	uint32_t auditUncomparable = 0;
	std::vector<std::string> auditMismatches;
	// The copy's kept recording was a staged one (RecordStagedCopy) at its first use: Reused when its frame data matched this
	// run's preparation, else Kept with reason "staged: ...".
	bool staged = false;
	// Batch reuse (SetKeptBatchReuse): the batches submitted from the kept recording and the batches recorded by this run, and
	// why each recorded batch recorded or cannot be kept, by reason (the first pass of the batch that failed its check, or has
	// no revision). A run that records every batch counts them all as recorded.
	uint32_t batchesReused = 0, batchesRecorded = 0;
	std::vector<std::pair<std::string, uint32_t>> batchReasons;
};

// The build's render extent: the size the host renders this graph's frames at, which modules size their Frame exports from
// (ModuleBindings.h, ResourceLifetime::Frame). 0 x 0 when the host gave none. GraphHost sets it (GraphHost::SetRenderExtent)
// before the extensions are made; it is fixed for the graph's life, so another extent is another graph.
struct RenderExtent {
	uint32_t width = 0;
	uint32_t height = 0;
	bool operator==(const RenderExtent&) const = default;
	explicit operator bool() const noexcept { return width != 0 && height != 0; }
};

} // namespace org
