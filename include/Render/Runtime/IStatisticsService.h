#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/StatisticsTypes.h"

namespace org::runtime {

enum class TimestampRangeKind : uint8_t {
    Pass,
    Barrier,  // a barrier batch recorded around a pass (OwnedRecordingBarrierRangeName's "cs.org.barrier.<where>.<pass>")
    Sub,      // a range a pass recorded inside itself (BeginRecordingSubRange), nested in its pass's
    List,     // a whole kept list, in list mode (OwnedTimestampQueries::listOnly)
};

// The pass names with their indices (GetPassNames order), as of one moment. Passes register on build threads while recordings
// look their indices up on others, so a recording takes one of these instead of reading GetPassNames.
struct PassIndexTable {
    std::vector<std::string> names;
    std::unordered_map<std::string_view, unsigned> indices;  // views into names
    PassIndexTable() = default;
    PassIndexTable(const PassIndexTable&) = delete;
    PassIndexTable& operator=(const PassIndexTable&) = delete;
};

// The timestamp queries of one recording that is kept for resubmission (CreateOwnedTimestamps).
// A kept recording replays the same commands at every submission. So it cannot use the frame-indexed slots of the
// shared pool. That pool is also recreated as passes register, while recordings can outlive it. Instead, a kept
// recording owns its pool and readback buffer. Its list does the following:
// - resets the queries,
// - writes a begin/end pair per range,
// - resolves them into the buffer.
// A recording belongs to one frame slot. Each submission on that slot starts only after the previous one completed.
// So when the slot completes, the buffer holds the last submission's values. OnFrameComplete reads them then.
// The queries are recorded once, on the recording's thread. They are read after submissions, by the completion.
// The pool and buffer are usually a slice of a larger pool and buffer shared by many recordings (`slice` holds it; `first`
// is its first query and the buffer offset is first * stride). Without a slice they are the recording's own.
struct OwnedTimestampQueries {
    struct Entry {
        std::string name;
        int passIndex = -1;  // index into GetPassNames(), or -1 for a barrier batch
        TimestampRangeKind kind = TimestampRangeKind::Pass;
        uint32_t occurrence = 0;  // number of ranges with this name before it in the list
    };
    rhi::QueryPoolPtr pool;            // without a slice: the recording's own
    rhi::ResourcePtr readback;         // without a slice: the recording's own
    std::shared_ptr<void> slice;       // a slice of a shared pool and buffer, given back when the recording goes
    rhi::QueryPoolHandle poolHandle{}; // the pool the queries are in (the slice's, or pool's)
    rhi::Resource readbackBuffer{};    // the buffer they resolve into (the slice's, or readback's)
    uint32_t first = 0;                // the first query of the recording's in the pool
    rhi::QueueKind queueKind = rhi::QueueKind::Graphics;
    double ticksToMilliseconds = 0.0;  // the queue's timestamp calibration
    uint64_t stride = 0;               // bytes per query result
    uint32_t capacity = 0;             // ranges; each takes queries 2i (begin) and 2i + 1 (end)
    std::vector<Entry> entries;        // the ranges recorded, in recording order
    std::vector<int> open;             // recording: the ranges begun and not yet ended, innermost last
    bool resolved = false;             // recording: the resolve is recorded, and nothing more can be
    uint32_t overflow = 0;             // ranges past capacity, not timed
    bool listOnly = false;             // list mode: one List range around the whole list, nothing else timed

    OwnedTimestampQueries() = default;
    OwnedTimestampQueries(const OwnedTimestampQueries&) = delete;
    OwnedTimestampQueries& operator=(const OwnedTimestampQueries&) = delete;
    ~OwnedTimestampQueries();  // the slice goes back (or its own pool and buffer go to deferred deletion)
};

// One timestamp pair read back by OnFrameComplete. It is one of:
// - a pass's pair, from the shared pool or from a kept recording's own queries,
// - a barrier batch's pair, from kept recordings only.
// Pairs come from every queue. A consumer that computes time along a queue must keep the queues apart.
struct CompletedTimestamp {
    std::string_view name;  // valid until the next OnFrameComplete or RegisterPass
    int passIndex = -1;     // index into GetPassNames(), or -1
    uint32_t occurrence = 0;
    rhi::QueueKind queueKind = rhi::QueueKind::Graphics;
    TimestampRangeKind kind = TimestampRangeKind::Pass;
    bool replayed = false;  // from a kept recording's own queries
    uint64_t beginTick = 0, endTick = 0;  // the queue's ticks (comparable within one queue)
    double milliseconds = 0.0;            // end - begin at the queue's calibration
};

class IStatisticsService {
public:
    virtual ~IStatisticsService() = default;

    virtual void Initialize() = 0;
    virtual void BeginFrame() = 0;
    virtual void ClearAll() = 0;

    virtual unsigned RegisterPass(const std::string& passName, bool isGeometryPass, std::string_view techniquePath = {}) = 0;
    virtual void RegisterQueue(rhi::QueueKind queueKind) = 0;
    virtual void SetupQueryHeap() = 0;
    // Whether the shared, frame-indexed pools and their readback buffers exist. They hold two queries per pass per run lease
    // (hundreds of thousands in a large host), so a host that reads no pass timings for a while can free them. On by default.
    virtual void SetSharedTimestamps(bool wanted) { (void)wanted; }
    // Query ranges for frame indices 0 .. frames - 1 (a host's run leases, by index): grown when there are fewer. The
    // ranges held now.
    virtual void EnsureFrameCapacity(unsigned frames) { (void)frames; }
    virtual unsigned FrameCapacity() const { return 0; }

    virtual void BeginQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) = 0;
    virtual void EndQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) = 0;
    virtual void ResolveQueries(unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) = 0;
    virtual void OnFrameComplete(unsigned frameIndex, rhi::Queue& queue) = 0;
    virtual void RecordCpuUpdateTime(unsigned passIndex, double milliseconds) = 0;
    virtual void RecordCpuExecuteTime(unsigned passIndex, double milliseconds) = 0;

    // Thread-safe overloads that write to a per-task context instead of shared state.
    virtual void BeginQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) = 0;
    virtual void EndQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) = 0;
    virtual void ResolveQueries(unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) = 0;
    virtual void MergePendingResolves(rhi::QueueKind queueKind, unsigned frameIndex, QueryRecordingContext& ctx) = 0;

    virtual const std::vector<std::string>& GetPassNames() const = 0;
    // The pass names and indices now (PassIndexTable): safe while passes register on other threads.
    virtual std::shared_ptr<const PassIndexTable> PassIndices() const {
        auto table = std::make_shared<PassIndexTable>();
        table->names = GetPassNames();
        for (unsigned i = 0; i < table->names.size(); ++i) table->indices.emplace(table->names[i], i);
        return table;
    }
    virtual const std::vector<std::string>& GetPassTechniquePaths() const = 0;
    virtual const std::vector<PassStats>& GetPassStats() const = 0;
    // The pass names, technique paths, stats and geometry flags as of one moment. GetPassNames, GetPassStats and the others return
    // the live vectors, which a pass registered on a build thread reallocates: a reader on another thread takes this copy.
    struct PassStatsSnapshot {
        std::vector<std::string> names;
        std::vector<std::string> techniquePaths;
        std::vector<PassStats> stats;
        std::vector<bool> isGeometryPass;
    };
    virtual PassStatsSnapshot SnapshotPassStats() const {
        return { GetPassNames(), GetPassTechniquePaths(), GetPassStats(), GetIsGeometryPassVector() };
    }
    virtual const std::vector<MeshPipelineStats>& GetMeshStats() const = 0;
    virtual MemoryBudgetStats GetMemoryBudgetStats() const = 0;
    virtual const std::vector<bool>& GetIsGeometryPassVector() const = 0;
    virtual const std::vector<unsigned>& GetVisiblePassIndices(uint64_t maxStaleFrames) const = 0;
    // Passes read back by the latest OnFrameComplete carry this value as their gpuSampleSerial.
    virtual uint64_t GetFrameSerial() const = 0;
    virtual double GetGpuTicksToMilliseconds() const = 0;

    // Creates the queries of a recording that is kept for resubmission, for this many ranges on that queue
    // (QueryRecordingContext::owned). Then:
    // - the context's BeginQuery, EndQuery and ResolveQueries use them,
    // - BeginRangeQuery and EndRangeQuery time the recording's barrier batches,
    // - each MergePendingResolves (a submission) makes the frame slot's OnFrameComplete read them.
    // Returns null when they are not collected.
    virtual std::shared_ptr<OwnedTimestampQueries> CreateOwnedTimestamps(rhi::QueueKind queueKind, uint32_t ranges) {
        (void)queueKind; (void)ranges;
        return nullptr;
    }
    // A named range (a barrier batch) in a context with owned queries; no-op without.
    virtual void BeginRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
        (void)name; (void)cmdList; (void)ctx;
    }
    virtual void EndRangeQuery(rhi::CommandList& cmdList, QueryRecordingContext& ctx) { (void)cmdList; (void)ctx; }
    // List mode: opens the list's one range; the resolve at the list's end closes it.
    virtual void BeginListRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
        (void)name; (void)cmdList; (void)ctx;
    }
    // A named range that a pass records inside itself, nested in the pass's range, in a context with owned queries.
    // Returns false when the range is not timed: there are no owned queries, or they are past capacity.
    // End only a range that returned true.
    virtual bool BeginSubRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
        (void)name; (void)cmdList; (void)ctx;
        return false;
    }
    // Queues a publication for the frame slot's next OnFrameComplete. It runs before that call reads the slot's queries,
    // on the thread that calls both. This is for MergePendingResolves and the CPU samples of a recording made after its
    // submission, such as a late batch of an external epoch.
    virtual void PublishAtCompletion(unsigned frameIndex, std::function<void()> publish) { (void)frameIndex; (void)publish; }
    // Every timestamp pair the latest OnFrameComplete read, in reading order.
    virtual const std::vector<CompletedTimestamp>& GetCompletedTimestamps() const {
        static const std::vector<CompletedTimestamp> none;
        return none;
    }
};

std::shared_ptr<IStatisticsService> CreateDefaultStatisticsService();

// The queries of the kept recording that a pass is being recorded into. The persistent graph's recorder sets them
// around the pass's Record (RecordingRangeScope), on the recording thread, while timestamps are collected for it.
// A pass times parts of itself through BeginRecordingSubRange and EndRecordingSubRange, for example a draw pass's
// views or draw groups. The pass needs no access of its own to the recording's statistics.
struct RecordingRanges {
    IStatisticsService* service = nullptr;
    QueryRecordingContext* context = nullptr;
    rhi::CommandList* commands = nullptr;
    // A profiler's GPU ranges around each pass (RenderGraph::SetGpuPassRangeCallbacks), when it has them. A sub-range
    // then closes the pass's range, opens "<pass>/<sub-range>" and reopens the pass's range after it: the profiler's
    // ranges do not nest, so the pass's own range covers only its commands outside its sub-ranges.
    const std::function<void(rhi::CommandList, rhi::Queue, const char*, const char*)>* gpuRangeBegin = nullptr;
    const std::function<void(rhi::CommandList, rhi::Queue)>* gpuRangeEnd = nullptr;
    rhi::Queue queue{};
    const char* queueName = nullptr;
    const char* passName = nullptr;
    // The open sub-range (one at a time): whether it is timed, and whether it is a profiler range.
    bool subRangeTimed = false;
    bool subRangeProfiled = false;
};
inline thread_local RecordingRanges* t_recordingRanges = nullptr;

class RecordingRangeScope {
public:
    explicit RecordingRangeScope(RecordingRanges* ranges) : m_previous(std::exchange(t_recordingRanges, ranges)) {}
    ~RecordingRangeScope() { t_recordingRanges = m_previous; }
    RecordingRangeScope(const RecordingRangeScope&) = delete;
    RecordingRangeScope& operator=(const RecordingRangeScope&) = delete;

private:
    RecordingRanges* m_previous;
};

// "<pass>/<sub-range>", interned for the process: profilers keep range names past the recording.
inline const char* RecordingSubRangeName(std::string_view pass, std::string_view name) {
    static std::mutex mutex;
    static std::set<std::string, std::less<>> names;
    std::string full(pass);
    full.push_back('/');
    full.append(name);
    std::lock_guard lock(mutex);
    return names.insert(std::move(full)).first->c_str();
}

// Whether the pass being recorded on this thread can time or profile sub-ranges.
inline bool RecordingSubRangesActive() noexcept { return t_recordingRanges != nullptr; }
// Begins a sub-range of the pass being recorded on this thread, in its own command list. Sub-ranges do not nest.
// Returns false when the range is neither timed nor profiled. End only a range that returned true.
inline bool BeginRecordingSubRange(std::string_view name) {
    auto* ranges = t_recordingRanges;
    if (!ranges || ranges->subRangeTimed || ranges->subRangeProfiled) return false;
    ranges->subRangeTimed = ranges->service && ranges->context &&
        ranges->service->BeginSubRangeQuery(name, *ranges->commands, *ranges->context);
    if (ranges->gpuRangeBegin && ranges->gpuRangeEnd) {
        (*ranges->gpuRangeEnd)(*ranges->commands, ranges->queue);
        (*ranges->gpuRangeBegin)(*ranges->commands, ranges->queue, ranges->queueName,
            RecordingSubRangeName(ranges->passName ? ranges->passName : "<unnamed>", name));
        ranges->subRangeProfiled = true;
    }
    return ranges->subRangeTimed || ranges->subRangeProfiled;
}
inline void EndRecordingSubRange() {
    auto* ranges = t_recordingRanges;
    if (!ranges) return;
    if (ranges->subRangeTimed) {
        ranges->service->EndRangeQuery(*ranges->commands, *ranges->context);
        ranges->subRangeTimed = false;
    }
    if (ranges->subRangeProfiled) {
        (*ranges->gpuRangeEnd)(*ranges->commands, ranges->queue);
        (*ranges->gpuRangeBegin)(*ranges->commands, ranges->queue, ranges->queueName,
            ranges->passName ? ranges->passName : "<unnamed>");
        ranges->subRangeProfiled = false;
    }
}

// A sub-range for a scope (BeginRecordingSubRange).
class RecordingSubRangeScope {
public:
    explicit RecordingSubRangeScope(std::string_view name) : m_open(BeginRecordingSubRange(name)) {}
    ~RecordingSubRangeScope() { if (m_open) EndRecordingSubRange(); }
    RecordingSubRangeScope(const RecordingSubRangeScope&) = delete;
    RecordingSubRangeScope& operator=(const RecordingSubRangeScope&) = delete;

private:
    bool m_open;
};

}
