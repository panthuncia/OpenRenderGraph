#pragma once

// What a graph and its hosts share without either class: the recording timestamps' mode, the queue boundary with another API,
// the profiler's pass ranges and the timings of an execution. RenderGraph keeps each under its old nested name.

#include <cstdint>
#include <functional>

#include <rhi.h>

namespace org {

class RenderGraph;
// A segment's recorded packets and what they were recorded for (the publication, bindings, heaps, host tag and every pass's
// revision). Shared, immutable once made. Opaque to applications.
struct PersistentRecording;

// Timestamps in recordings kept for resubmission (GraphHost::SetRecordingTimestampMode).
enum class RecordingTimestampMode : uint8_t { Off, Passes, Lists };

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

} // namespace org
