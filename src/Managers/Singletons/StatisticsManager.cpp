#include "Managers/Singletons/StatisticsManager.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <rhi_feature_info.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeviceManager.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Render/Runtime/OpenRenderGraphSettings.h"


namespace org {

namespace {
// The frame serial, for the threads that release slices (StatisticsManager::TimestampSlice). It outlives the manager.
std::atomic<uint64_t> g_recycleFrame{0};
}

// A shared timestamp pool and its readback buffer, sliced per kept recording (CreateOwnedTimestamps). The free ranges are its
// own, under its mutex: a slice may be released on any thread, after the manager is gone too.
// The blocks the manager slices. A slice's block names it weakly, so a slice released after the manager is gone frees only
// its block.
struct StatisticsManager::TimestampBlocks {
    std::mutex mutex;  // taken before a block's
    std::vector<std::shared_ptr<TimestampBlock>> blocks;
    uint64_t made = 0, slices = 0, dropped = 0;
    // Drops a block that no slice holds. Under this mutex no slice can be taken from it, so it stays empty.
    void DropIfEmpty(const TimestampBlock* block);
};

struct StatisticsManager::TimestampBlock {
    std::weak_ptr<TimestampBlocks> owner;
    rhi::QueryPoolPtr pool;
    rhi::ResourcePtr readback;
    rhi::QueueKind queueKind = rhi::QueueKind::Graphics;
    uint32_t queries = 0;
    uint64_t stride = 0;
    struct Range {
        uint32_t first = 0, count = 0;
        uint64_t released = 0;  // the frame serial at its release; 0: ready
    };
    std::mutex mutex;
    std::vector<Range> free;  // by first query
    uint64_t sliced = 0;      // queries in slices held now

    ~TimestampBlock() {
        // The last slice is released once its recording's submissions are complete. Deferred deletion still waits past what
        // ORG's queues were given meanwhile.
        auto& deletion = org::DeletionManager::GetInstance();
        if (pool) deletion.MarkForDelete(std::move(pool));
        if (readback) deletion.MarkForDelete(std::move(readback));
    }
    // A free range of `count` queries, released at least kRecycleFrames frames before `frame`. Ripe ranges merge with their
    // ready neighbours first.
    bool Take(uint32_t count, uint64_t frame, uint32_t& first) {
        std::lock_guard lock(mutex);
        for (auto& range : free)
            if (range.released && frame >= range.released + kRecycleFrames) range.released = 0;
        for (size_t i = 0; i + 1 < free.size();) {
            auto& range = free[i];
            const auto& next = free[i + 1];
            if (!range.released && !next.released && range.first + range.count == next.first) {
                range.count += next.count;
                free.erase(free.begin() + static_cast<std::ptrdiff_t>(i + 1));
            } else {
                ++i;
            }
        }
        for (size_t i = 0; i < free.size(); ++i) {
            auto& range = free[i];
            if (range.released || range.count < count) continue;
            first = range.first;
            range.first += count;
            range.count -= count;
            if (!range.count) free.erase(free.begin() + static_cast<std::ptrdiff_t>(i));
            sliced += count;
            return true;
        }
        return false;
    }
    // True when no slice is left.
    bool Give(uint32_t first, uint32_t count, uint64_t frame) {
        std::lock_guard lock(mutex);
        const auto at = std::lower_bound(free.begin(), free.end(), first, [](const Range& range, uint32_t value) { return range.first < value; });
        free.insert(at, Range{first, count, (std::max)(frame, uint64_t{1})});
        sliced -= (std::min)(sliced, uint64_t{count});
        return sliced == 0;
    }
};

void StatisticsManager::TimestampBlocks::DropIfEmpty(const TimestampBlock* block) {
    std::shared_ptr<TimestampBlock> last;  // destroyed outside the locks: it hands its pool and buffer to deferred deletion
    std::lock_guard lock(mutex);
    const auto it = std::find_if(blocks.begin(), blocks.end(), [&](const auto& held) { return held.get() == block; });
    if (it == blocks.end()) return;
    {
        std::lock_guard blockLock((*it)->mutex);
        if ((*it)->sliced) return;
    }
    last = std::move(*it);
    blocks.erase(it);
    ++dropped;
}

// One recording's queries in a block: given back when the recording goes.
struct StatisticsManager::TimestampSlice {
    std::shared_ptr<TimestampBlock> block;
    uint32_t first = 0, count = 0;
    ~TimestampSlice() {
        if (!block || !block->Give(first, count, g_recycleFrame.load(std::memory_order_acquire))) return;
        if (const auto owner = block->owner.lock()) {
            const auto* emptied = block.get();
            block.reset();
            owner->DropIfEmpty(emptied);
        }
    }
};

StatisticsManager& StatisticsManager::GetInstance() {
    static StatisticsManager inst;
    return inst;
}

StatisticsManager::~StatisticsManager() {
    // Blocks still sliced go once their last slice does.
    if (!m_timestampBlocks) return;
    std::lock_guard lock(m_timestampBlocks->mutex);
    m_timestampBlocks->blocks.clear();
}

StatisticsManager::OwnedTimestampPoolStats StatisticsManager::GetOwnedTimestampPoolStats() {
    OwnedTimestampPoolStats stats;
    if (!m_timestampBlocks) return stats;
    std::lock_guard lock(m_timestampBlocks->mutex);
    stats.blocks = static_cast<uint32_t>(m_timestampBlocks->blocks.size());
    for (const auto& block : m_timestampBlocks->blocks) {
        stats.queries += block->queries;
        std::lock_guard blockLock(block->mutex);
        stats.sliced += block->sliced;
    }
    stats.blocksMade = m_timestampBlocks->made;
    stats.slicesMade = m_timestampBlocks->slices;
    stats.blocksDropped = m_timestampBlocks->dropped;
    return stats;
}

std::shared_ptr<const org::runtime::PassIndexTable> StatisticsManager::PassIndices() {
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_passIndexTable) {
        auto table = std::make_shared<org::runtime::PassIndexTable>();
        table->names = m_passNames;
        for (unsigned i = 0; i < table->names.size(); ++i) table->indices.emplace(table->names[i], i);
        m_passIndexTable = std::move(table);
    }
    return m_passIndexTable;
}

org::runtime::IStatisticsService::PassStatsSnapshot StatisticsManager::SnapshotPassStats() {
    // RegisterPass takes both: the GPU samples are written under the query lock, the CPU samples under the stats lock.
    std::scoped_lock locks(m_queryMutex, m_cpuStatsMutex);
    return { m_passNames, m_passTechniquePaths, m_stats, m_isGeometryPass };
}

StatisticsManager::SharedQueryObjects::~SharedQueryObjects() {
    // The last list that named these objects is released, so its submissions are complete. The deletion queue still
    // defers them past what ORG's own queues were given meanwhile.
    auto& deletion = DeletionManager::GetInstance();
    for (auto& object : replaced) deletion.MarkForDelete(std::move(object));
}

namespace {
// A list's queries go to one set of shared query objects: the one current at its first query, which its context holds
// from then on. When passes registered since and the set was replaced, the list writes and resolves nothing more: its
// queries would mix two pools, and a resolve (which waits for availability) of queries the new pool never wrote would
// wait on the GPU forever.
bool UseSharedQueries(QueryRecordingContext& ctx, std::shared_ptr<const void> current) {
    if (!current) return false;
    if (!ctx.sharedQueries) {
        ctx.sharedQueries = std::move(current);
        return true;
    }
    return ctx.sharedQueries == current;
}

void UpdateEma(double& value, double sample) {
    value = value * (1.0 - PassStats::alpha) + sample * PassStats::alpha;
}

bool MemoryIntrospectionLoggingEnabled() {
    return org::runtime::DiagnosticLogEnabled(org::runtime::DiagnosticLog::MemoryIntrospection);
}

void LogMemoryIntrospectionAccounting(
    uint64_t frameSerial,
    const rhi::ma::Budget& localBudget)
{
    // Keep the benchmark log readable while still sampling growth during loading.
    if (!MemoryIntrospectionLoggingEnabled() || (frameSerial != 1 && frameSerial % 120 != 0)) {
        return;
    }

    spdlog::info(
        "Memory diagnostics allocator: frame={} dxgi_usage={} dxgi_budget={} "
        "allocator_blocks={} allocator_allocations={} dxgi_minus_allocator_blocks={} "
        "allocator_block_count={} allocator_allocation_count={}",
        frameSerial,
        localBudget.usageBytes,
        localBudget.budgetBytes,
        localBudget.stats.blockBytes,
        localBudget.stats.allocationBytes,
        localBudget.usageBytes > localBudget.stats.blockBytes
            ? localBudget.usageBytes - localBudget.stats.blockBytes
            : 0,
        localBudget.stats.blockCount,
        localBudget.stats.allocationCount);
}
}

void StatisticsManager::Initialize() {
    m_numFramesInFlight = org::runtime::GetOpenRenderGraphSettings().numFramesInFlight;
	auto device = DeviceManager::GetInstance().GetDevice();
	m_gpuTimestampFreq = device.GetTimestampCalibration(rhi::QueueKind::Graphics).ticksPerSecond;
	AdapterFeatureInfo adapter{};
	constexpr uint32_t kAmd = 0x1002;
	m_waitAtRangeEnd = device.QueryFeatureInfo(&adapter.header) != rhi::Result::Ok || adapter.vendorId != kAmd;
    m_getCollectPassStatistics = []() {
        return org::runtime::GetOpenRenderGraphSettings().collectPassStatistics;
    };
    m_getCollectPipelineStatistics = []() {
        return org::runtime::GetOpenRenderGraphSettings().collectPipelineStatistics;
    };
    m_collectPassStatistics = m_getCollectPassStatistics();
    m_collectPipelineStatistics = m_getCollectPipelineStatistics();
}

void StatisticsManager::RegisterPasses(const std::vector<std::string>& passNames) {
    // Recordings on other threads read the names (BeginQuery, PassIndices) and the CPU samples the stats.
    std::scoped_lock locks(m_queryMutex, m_cpuStatsMutex);
    m_passIndexTable.reset();
    m_passNames = passNames;
    m_numPasses = static_cast<unsigned>(passNames.size());
    m_passTechniquePaths.assign(m_numPasses, {});
    m_stats.assign(m_numPasses, {});
    m_isGeometryPass.assign(m_numPasses, false);
    m_meshStatsEma.assign(m_numPasses, {});
    m_passLastExecutionFrame.assign(m_numPasses, kNeverSeenFrame);
    m_passNameToIndex.clear();
    for (unsigned i = 0; i < m_numPasses; ++i) {
        if (!m_passNames[i].empty()) {
            m_passNameToIndex.emplace(m_passNames[i], i);
        }
    }
}

unsigned StatisticsManager::RegisterPass(const std::string& passName, bool isGeometryPass, std::string_view techniquePath) {
    // Builds register their passes on build threads, while recordings on other threads read the names (BeginQuery,
    // PassIndices) and the CPU samples the stats.
    std::scoped_lock locks(m_queryMutex, m_cpuStatsMutex);
    if (!passName.empty()) {
        auto it = m_passNameToIndex.find(passName);
        if (it != m_passNameToIndex.end()) {
            if (isGeometryPass) {
                m_isGeometryPass[it->second] = true;
            }
            if (!techniquePath.empty()) {
                auto& existingTechniquePath = m_passTechniquePaths[it->second];
                if (existingTechniquePath.empty()) {
                    existingTechniquePath.assign(techniquePath);
                }
                else if (existingTechniquePath != techniquePath) {
                    spdlog::warn(
                        "Pass '{}' was registered with conflicting technique paths '{}' and '{}'. Keeping the first one.",
                        passName,
                        existingTechniquePath,
                        techniquePath);
                }
            }
            return it->second;
        }
    }

    std::string resolvedName = passName;
    if (resolvedName.empty()) {
        resolvedName = "UnnamedPass#" + std::to_string(m_unnamedPassCounter++);
    }

    const unsigned index = static_cast<unsigned>(m_passNames.size());
    m_passIndexTable.reset();
    m_passNames.push_back(resolvedName);
    m_passNameToIndex[resolvedName] = index;

    m_numPasses = static_cast<unsigned>(m_passNames.size());
    m_passTechniquePaths.emplace_back(techniquePath);
    m_stats.emplace_back();
    m_isGeometryPass.push_back(isGeometryPass);
    m_meshStatsEma.emplace_back();
    m_passLastExecutionFrame.push_back(kNeverSeenFrame);
    return index;
}

void StatisticsManager::BeginFrame() {
    ++m_frameSerial;
    g_recycleFrame.store(m_frameSerial, std::memory_order_release);

    org::runtime::MemoryBudgetStats memoryBudgetStats{};
    memoryBudgetStats.sampleFrameSerial = m_frameSerial;
    if (auto* allocator = DeviceManager::GetInstance().GetAllocator()) {
        rhi::ma::Budget localBudget{};
        rhi::ma::Budget nonLocalBudget{};
        allocator->GetBudget(&localBudget, &nonLocalBudget);
        memoryBudgetStats.usageBytes = localBudget.usageBytes;
        memoryBudgetStats.budgetBytes = localBudget.budgetBytes;
        memoryBudgetStats.localBlockBytes = localBudget.stats.blockBytes;
        memoryBudgetStats.localAllocationBytes = localBudget.stats.allocationBytes;
        memoryBudgetStats.localBlockCount = localBudget.stats.blockCount;
        memoryBudgetStats.localAllocationCount = localBudget.stats.allocationCount;
        memoryBudgetStats.nonLocalBlockBytes = nonLocalBudget.stats.blockBytes;
        memoryBudgetStats.nonLocalAllocationBytes = nonLocalBudget.stats.allocationBytes;
        memoryBudgetStats.valid = true;
        LogMemoryIntrospectionAccounting(m_frameSerial, localBudget);
    }
    m_memoryBudgetStats = memoryBudgetStats;
}

void StatisticsManager::RecordCpuUpdateTime(unsigned passIndex, double milliseconds) {
    RecordCpuTimeSample(passIndex, milliseconds, true);
}

void StatisticsManager::RecordCpuExecuteTime(unsigned passIndex, double milliseconds) {
    RecordCpuTimeSample(passIndex, milliseconds, false);
}

void StatisticsManager::RecordCpuTimeSample(unsigned passIndex, double milliseconds, bool isUpdate) {
    if (!m_collectPassStatistics) {
        return;
    }

    std::scoped_lock lock(m_cpuStatsMutex);
    if (passIndex >= m_stats.size()) {
        return;
    }

    auto& passStats = m_stats[passIndex];
    if (isUpdate) {
        UpdateEma(passStats.cpuUpdateTimeEma, milliseconds);
    }
    else {
        UpdateEma(passStats.cpuExecuteTimeEma, milliseconds);
        if (passIndex < m_passLastExecutionFrame.size()) {
            m_passLastExecutionFrame[passIndex] = m_frameSerial;
        }
    }
}

void StatisticsManager::RebuildVisiblePassIndices(uint64_t maxStaleFrames, std::vector<unsigned>& out) const {
    out.clear();
    out.reserve(m_passNames.size());

    const bool includeNeverSeen = (maxStaleFrames == (std::numeric_limits<uint64_t>::max)());

    for (unsigned i = 0; i < m_passNames.size(); ++i) {
        const uint64_t lastExecution = (i < m_passLastExecutionFrame.size()) ? m_passLastExecutionFrame[i] : kNeverSeenFrame;
        if (lastExecution == kNeverSeenFrame) {
            if (includeNeverSeen) {
                out.push_back(i);
            }
            continue;
        }

        const uint64_t missingFrames = (m_frameSerial >= lastExecution) ? (m_frameSerial - lastExecution) : 0;
        if (missingFrames <= maxStaleFrames) {
            out.push_back(i);
        }
    }
}

const std::vector<unsigned>& StatisticsManager::GetVisiblePassIndices() const {
    if (m_getCollectPassStatistics && !m_getCollectPassStatistics()) {
        m_visiblePassIndices.clear();
        return m_visiblePassIndices;
    }

    RebuildVisiblePassIndices(m_defaultMaxStaleFrames, m_visiblePassIndices);
    return m_visiblePassIndices;
}

const std::vector<unsigned>& StatisticsManager::GetVisiblePassIndices(uint64_t maxStaleFrames) const {
    if (m_getCollectPassStatistics && !m_getCollectPassStatistics()) {
        m_visiblePassIndices.clear();
        return m_visiblePassIndices;
    }

    RebuildVisiblePassIndices(maxStaleFrames, m_visiblePassIndices);
    return m_visiblePassIndices;
}

void StatisticsManager::MarkGeometryPass(const std::string& passName) {
    auto it = std::find(m_passNames.begin(), m_passNames.end(), passName);
    if (it != m_passNames.end()) {
        m_isGeometryPass[it - m_passNames.begin()] = true;
    }
}

void StatisticsManager::RegisterQueue(rhi::QueueKind queueKind) {
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    m_timestampBuffers[queueKind];
    m_meshStatsBuffers[queueKind];
    m_recordedQueries[queueKind];
    m_pendingResolves[queueKind];
    if (m_timestampPool && m_pipelineStatsPool) {
        EnsureQueueBuffers(queueKind);
    }
}

void StatisticsManager::EnsureQueueBuffers(rhi::QueueKind queueKind) {
    if (!m_timestampPool) {
        return;
    }

    auto device = DeviceManager::GetInstance().GetDevice();

    rhi::ResourceDesc tsRb = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient,
        static_cast<uint64_t>(m_timestampQueryInfo.elementSize) * m_timestampQueryInfo.count,
        rhi::HeapType::Readback);
    auto result = device.CreateCommittedResource(tsRb, m_timestampBuffers[queueKind]);
    if (m_pipelineStatsPool) {
        rhi::ResourceDesc psRb = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient,
            static_cast<uint64_t>(m_pipelineStatsQueryInfo.elementSize) * m_pipelineStatsQueryInfo.count,
            rhi::HeapType::Readback);
        result = device.CreateCommittedResource(psRb, m_meshStatsBuffers[queueKind]);
    }
    (void)result;
}

void StatisticsManager::EnsureFrameCapacity(unsigned frames) {
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (frames <= m_numFramesInFlight) return;
    // Doubled, so a host whose runs in flight climb makes a few pools, not one per run.
    unsigned grown = (std::max)(m_numFramesInFlight, 1u);
    while (grown < frames) grown *= 2;
    spdlog::info("StatisticsManager: query ranges for {} runs in flight (was {})", grown, m_numFramesInFlight);
    m_numFramesInFlight = grown;
    // Made again at the new size, the old ones handed to the lists that still name them (SetupQueryHeap). Without pools yet,
    // the first SetupQueryHeap makes them at this size.
    if (!m_timestampPool) return;
    m_queryPoolPassCapacity = 0;
    SetupQueryHeap();
}

void StatisticsManager::RetireSharedQueries() {
    // The old pools and buffers go to the set the lists recorded with them hold. Lists recorded ahead (another epoch's
    // ticket) or in a host's stream that has not reached the GPU yet still name them. The set hands them to the
    // deletion queue when the last of those lists is released, after its submissions completed. A new set takes the
    // new objects.
    auto replaced = m_sharedQueries.exchange(std::make_shared<SharedQueryObjects>(), std::memory_order_acq_rel);
    if (m_timestampPool) replaced->replaced.emplace_back(std::move(m_timestampPool));
    if (m_pipelineStatsPool) replaced->replaced.emplace_back(std::move(m_pipelineStatsPool));
    for (auto& kv : m_timestampBuffers)
        if (kv.second) replaced->replaced.emplace_back(std::move(kv.second));
    for (auto& kv : m_meshStatsBuffers)
        if (kv.second) replaced->replaced.emplace_back(std::move(kv.second));
}

void StatisticsManager::SetSharedTimestamps(bool wanted) {
    std::scoped_lock queryLock(m_queryMutex);
    if (m_sharedTimestamps == wanted) return;
    m_sharedTimestamps = wanted;
    if (wanted) {
        SetupQueryHeap();
        return;
    }
    if (!m_timestampPool) return;
    // The ranges already resolved into the retired buffers are not read: the next completions find no pool.
    const auto queries = m_timestampQueryInfo.count;
    RetireSharedQueries();
    m_queryPoolPassCapacity = 0;
    for (auto& kv : m_recordedQueries) kv.second.clear();
    for (auto& kv : m_pendingResolves) kv.second.clear();
    spdlog::info("StatisticsManager: shared query pools freed ({} timestamps): nothing collects pass timings", queries);
}

void StatisticsManager::SetupQueryHeap() {
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    auto device = DeviceManager::GetInstance().GetDevice();
    if (!m_collectPassStatistics || !m_sharedTimestamps) {
        return;
    }

    if (m_numPasses == 0) {
        return;
    }

    if (m_queryPoolPassCapacity >= m_numPasses && m_timestampPool && (m_pipelineStatsPool || !m_collectPipelineStatistics)) {
        return;
    }

    m_queryPoolPassCapacity = m_numPasses;
    RetireSharedQueries();

    // The timestamp heap holds 2 queries per pass per frame. The pass timings need nothing else.
    rhi::QueryPoolDesc tq;
    tq.type = rhi::QueryType::Timestamp;
    tq.count = m_queryPoolPassCapacity * 2 * m_numFramesInFlight;
    if (device.CreateQueryPool(tq, m_timestampPool) != rhi::Result::Ok || !m_timestampPool) {
        spdlog::warn("StatisticsManager: could not create a timestamp query pool for {} passes; pass GPU timings are off", m_queryPoolPassCapacity);
        m_timestampPool = {};
        m_collectPassStatistics = false;
        return;
    }

    // Mesh-shader pipeline statistics are optional. Creating this pool fails on a device without mesh-shader
    // queries, or on an adopted device that did not enable them. Older code dereferenced the null pool right
    // after that. A failure here must not turn off the timestamps too.
    if (m_collectPipelineStatistics) {
        rhi::QueryPoolDesc sq;
        sq.type = rhi::QueryType::PipelineStatistics;
        sq.count = m_queryPoolPassCapacity * m_numFramesInFlight;
        sq.statsMask = rhi::PipelineStatBits::PS_MeshInvocations | rhi::PipelineStatBits::PS_MeshPrimitives;
        if (device.CreateQueryPool(sq, m_pipelineStatsPool) != rhi::Result::Ok || !m_pipelineStatsPool) {
            spdlog::info("StatisticsManager: mesh pipeline statistics unavailable on this device; collecting pass timestamps only");
            m_pipelineStatsPool = {};
            m_collectPipelineStatistics = false;
        }
    }

    spdlog::info("StatisticsManager: shared query pools made for {} passes and {} runs in flight: {} timestamps, {} pipeline statistics",
        m_queryPoolPassCapacity, m_numFramesInFlight, tq.count, m_pipelineStatsPool ? m_queryPoolPassCapacity * m_numFramesInFlight : 0u);
    m_timestampQueryInfo = m_timestampPool->GetQueryResultInfo();
    if (m_pipelineStatsPool) {
        m_pipelineStatsQueryInfo = m_pipelineStatsPool->GetQueryResultInfo();
        m_pipelineStatsFields.resize(2);
        m_pipelineStatsFields[0].field = rhi::PipelineStatTypes::MeshInvocations;
        m_pipelineStatsFields[1].field = rhi::PipelineStatTypes::MeshPrimitives;
        m_pipelineStatsLayout = m_pipelineStatsPool->GetPipelineStatsLayout(m_pipelineStatsFields.data(), static_cast<uint32_t>(m_pipelineStatsFields.size()));
    }

    // Readback buffers for each registered queue.
    for (auto& kv : m_timestampBuffers) {
        EnsureQueueBuffers(kv.first);
    }

    m_recordedQueries.clear();
    m_pendingResolves.clear();
    for (auto& kv : m_timestampBuffers) {
        const auto qk = kv.first;
        m_recordedQueries[qk];
        m_pendingResolves[qk];
    }
}

void StatisticsManager::BeginQuery(
    unsigned passIndex,
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (!m_timestampPool || passIndex >= m_numPasses || passIndex >= m_queryPoolPassCapacity) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;

    // Timestamp "begin" marker = write a timestamp at index 2*N
    const uint32_t tsIdx = (frameBase + passIndex) * 2u;
    cmd.ResetQueries(m_timestampPool->GetHandle(), tsIdx, 1);
    cmd.WriteTimestamp(m_timestampPool->GetHandle(), tsIdx, rhi::Stage::Top); // RHI: EndQuery on a Timestamp pool writes a timestamp

    // Begin pipeline stats for geometry passes
    if (m_collectPipelineStatistics && m_isGeometryPass[passIndex]) {
        const uint32_t psIdx = frameBase + passIndex;
        cmd.ResetQueries(m_pipelineStatsPool->GetHandle(), psIdx, 1);
        cmd.BeginQuery(m_pipelineStatsPool->GetHandle(), psIdx);
    }
    m_recordedQueries[queueKind][frameIndex].push_back(tsIdx);
}

void StatisticsManager::EndQuery(
    unsigned passIndex,
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (!m_timestampPool || passIndex >= m_numPasses || passIndex >= m_queryPoolPassCapacity) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;

    // Timestamp "end" marker = write a timestamp at index 2*N + 1
    const uint32_t tsIdx = (frameBase + passIndex) * 2u + 1u;
    cmd.ResetQueries(m_timestampPool->GetHandle(), tsIdx, 1);
    cmd.WriteTimestamp(m_timestampPool->GetHandle(), tsIdx, rhi::Stage::Bottom); // RHI: EndQuery on a Timestamp pool writes a timestamp

    // End pipeline stats for geometry passes
    if (m_collectPipelineStatistics && m_isGeometryPass[passIndex]) {
        const uint32_t psIdx = frameBase + passIndex;
        cmd.EndQuery(m_pipelineStatsPool->GetHandle(), psIdx);
    }
    m_recordedQueries[queueKind][frameIndex].push_back(tsIdx);
}

void StatisticsManager::ResolveQueries(
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (!m_timestampPool || m_timestampQueryInfo.elementSize == 0) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;
    auto psIt = m_meshStatsBuffers.find(queueKind);
    const bool havePipelineStats = m_collectPipelineStatistics && psIt != m_meshStatsBuffers.end() && psIt->second;

    auto& rec = m_recordedQueries[queueKind][frameIndex];
    if (rec.empty()) return;

    // Collapse timestamp indices into contiguous ranges
    std::sort(rec.begin(), rec.end());
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    uint32_t start = rec[0], prev = rec[0];
    for (size_t i = 1; i < rec.size(); ++i) {
        if (rec[i] == prev + 1) {
            prev = rec[i];
        }
        else {
            ranges.emplace_back(start, prev - start + 1);
            start = rec[i];
            prev = rec[i];
        }
    }
    ranges.emplace_back(start, prev - start + 1);

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;
    const uint64_t tsStride = m_timestampQueryInfo.elementSize; // usually 8
    const uint64_t psStride = m_pipelineStatsQueryInfo.elementSize; // backend-dependent

    auto& tsBuf = tsIt->second;   // rhi::ResourcePtr

    // Resolve timestamp data and remember what to read on frame complete
    for (auto& r : ranges) {
        // Write timestamp results starting at byte offset = stride * firstIndex
        cmd.ResolveQueryData(
            m_timestampPool->GetHandle(),
            r.first, r.second,
            tsBuf->GetHandle(),
            tsStride * uint64_t(r.first)
        );

        m_pendingResolves[queueKind][frameIndex].push_back(r);

        if (!havePipelineStats) continue;

        // For each stamped pass in this range, resolve pipeline stats if it's a geometry pass
        for (uint32_t idx = r.first; idx < r.first + r.second; idx += 2) {
            const uint32_t encoded = idx / 2; // frameBase + passIndex
            if (encoded < frameBase) {
                continue;
            }
            const uint32_t pi = encoded - frameBase;
            if (pi >= m_numPasses) {
                continue;
            }
            if (!m_isGeometryPass[pi]) continue;

            const uint32_t psIdx = frameBase + pi;

            cmd.ResolveQueryData(
                m_pipelineStatsPool->GetHandle(),
                psIdx, 1,
                psIt->second->GetHandle(),
                psStride * uint64_t(psIdx)
            );
        }
    }

    rec.clear();
}

void StatisticsManager::BeginQuery(
    unsigned passIndex,
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd,
    QueryRecordingContext& ctx)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (ctx.owned) {
        if (passIndex < m_passNames.size())
            BeginOwnedRange(*ctx.owned, m_passNames[passIndex], static_cast<int>(passIndex), org::runtime::TimestampRangeKind::Pass, cmd);
        return;
    }
    if (!m_timestampPool || passIndex >= m_numPasses || passIndex >= m_queryPoolPassCapacity) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;
    if (!UseSharedQueries(ctx, CurrentSharedQueries())) return;

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;
    const uint32_t tsIdx = (frameBase + passIndex) * 2u;
    cmd.ResetQueries(m_timestampPool->GetHandle(), tsIdx, 1);
    cmd.WriteTimestamp(m_timestampPool->GetHandle(), tsIdx, rhi::Stage::Top);

    if (m_collectPipelineStatistics && m_isGeometryPass[passIndex]) {
        const uint32_t psIdx = frameBase + passIndex;
        cmd.ResetQueries(m_pipelineStatsPool->GetHandle(), psIdx, 1);
        cmd.BeginQuery(m_pipelineStatsPool->GetHandle(), psIdx);
    }
    ctx.recordedIndices.push_back(tsIdx);
}

void StatisticsManager::EndQuery(
    unsigned passIndex,
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd,
    QueryRecordingContext& ctx)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (ctx.owned) {
        EndOwnedRange(*ctx.owned, cmd);
        return;
    }
    if (!m_timestampPool || passIndex >= m_numPasses || passIndex >= m_queryPoolPassCapacity) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;
    if (!UseSharedQueries(ctx, CurrentSharedQueries())) return;

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;
    const uint32_t tsIdx = (frameBase + passIndex) * 2u + 1u;
    cmd.ResetQueries(m_timestampPool->GetHandle(), tsIdx, 1);
    cmd.WriteTimestamp(m_timestampPool->GetHandle(), tsIdx, rhi::Stage::Bottom);

    if (m_collectPipelineStatistics && m_isGeometryPass[passIndex]) {
        const uint32_t psIdx = frameBase + passIndex;
        cmd.EndQuery(m_pipelineStatsPool->GetHandle(), psIdx);
    }
    ctx.recordedIndices.push_back(tsIdx);
}

void StatisticsManager::ResolveQueries(
    unsigned frameIndex,
    rhi::Queue& queue,
    rhi::CommandList& cmd,
    QueryRecordingContext& ctx)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (!m_collectPassStatistics) return;
    if (ctx.owned) {
        // Resolve every range the list recorded into the recording's own buffer. Each submission resolves them again.
        auto& owned = *ctx.owned;
        EndOwnedRange(owned, cmd, true);
        if (!owned.resolved && !owned.entries.empty())
            cmd.ResolveQueryData(owned.poolHandle, owned.first, static_cast<uint32_t>(owned.entries.size() * 2u), owned.readbackBuffer.GetHandle(),
                owned.stride * owned.first);
        owned.resolved = true;
        return;
    }
    if (!m_timestampPool || m_timestampQueryInfo.elementSize == 0) return;

    auto queueKind = queue.GetKind();
    auto tsIt = m_timestampBuffers.find(queueKind);
    if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;
    if (!UseSharedQueries(ctx, CurrentSharedQueries())) return;
    auto psIt = m_meshStatsBuffers.find(queueKind);
    const bool havePipelineStats = m_collectPipelineStatistics && psIt != m_meshStatsBuffers.end() && psIt->second;

    auto& rec = ctx.recordedIndices;
    if (rec.empty()) return;

    std::sort(rec.begin(), rec.end());
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    uint32_t start = rec[0], prev = rec[0];
    for (size_t i = 1; i < rec.size(); ++i) {
        if (rec[i] == prev + 1) {
            prev = rec[i];
        } else {
            ranges.emplace_back(start, prev - start + 1);
            start = rec[i];
            prev = rec[i];
        }
    }
    ranges.emplace_back(start, prev - start + 1);

    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;
    const uint64_t tsStride = m_timestampQueryInfo.elementSize;
    const uint64_t psStride = m_pipelineStatsQueryInfo.elementSize;

    auto& tsBuf = tsIt->second;

    for (auto& r : ranges) {
        cmd.ResolveQueryData(
            m_timestampPool->GetHandle(),
            r.first, r.second,
            tsBuf->GetHandle(),
            tsStride * uint64_t(r.first)
        );

        ctx.pendingRanges.push_back(r);

        if (!havePipelineStats) continue;

        for (uint32_t idx = r.first; idx < r.first + r.second; idx += 2) {
            const uint32_t encoded = idx / 2;
            if (encoded < frameBase) continue;
            const uint32_t pi = encoded - frameBase;
            if (pi >= m_numPasses) continue;
            if (!m_isGeometryPass[pi]) continue;

            const uint32_t psIdx = frameBase + pi;
            cmd.ResolveQueryData(
                m_pipelineStatsPool->GetHandle(),
                psIdx, 1,
                psIt->second->GetHandle(),
                psStride * uint64_t(psIdx)
            );
        }
    }

    rec.clear();
}

void StatisticsManager::MergePendingResolves(
    rhi::QueueKind queueKind,
    unsigned frameIndex,
    QueryRecordingContext& ctx)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    if (ctx.owned) {
        // This is a submission of a kept recording. The completion of its frame slot reads what this submission
        // wrote. The recording is never cleared from the context. Each slot's pending list has a size limit, in case
        // a build stopped the slot's completion from ever arriving.
        if (ctx.owned->resolved && !ctx.owned->entries.empty()) {
            auto& pending = m_pendingOwned[frameIndex];
            if (std::ranges::find(pending, ctx.owned) == pending.end() && pending.size() < 256)
                pending.push_back(ctx.owned);
        }
        return;
    }
    // Resolved into a readback buffer replaced since: the completion reads the current one, which holds none of them.
    if (ctx.sharedQueries && ctx.sharedQueries != CurrentSharedQueries()) {
        ctx.pendingRanges.clear();
        return;
    }
    auto& dest = m_pendingResolves[queueKind][frameIndex];
    dest.insert(dest.end(), ctx.pendingRanges.begin(), ctx.pendingRanges.end());
    ctx.pendingRanges.clear();
}

void StatisticsManager::PublishAtCompletion(unsigned frameIndex, std::function<void()> publish) {
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    auto& pending = m_publishAtCompletion[frameIndex];
    if (publish && pending.size() < 256) pending.push_back(std::move(publish));
}

void StatisticsManager::OnFrameComplete(
    unsigned frameIndex,
    rhi::Queue& queue)
{
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    // Some of the slot's recordings were made after their submission, for late batches. They merge their queries
    // first, before the slot's queries are read.
    if (const auto found = m_publishAtCompletion.find(frameIndex); found != m_publishAtCompletion.end()) {
        auto publications = std::move(found->second);
        m_publishAtCompletion.erase(found);
        for (auto& publish : publications) publish();
    }
    m_completedTimestamps.clear();
    m_completedOwned.clear();
    ReadOwnedTimestamps(frameIndex);
	if (!m_timestampPool || m_timestampQueryInfo.elementSize == 0) return;

	if (!m_collectPassStatistics) return;
	auto queueKind = queue.GetKind();
	auto tsIt = m_timestampBuffers.find(queueKind);
	auto psIt = m_meshStatsBuffers.find(queueKind);
	if (tsIt == m_timestampBuffers.end() || !tsIt->second) return;
	const bool havePipelineStats = m_collectPipelineStatistics && psIt != m_meshStatsBuffers.end() && psIt->second;

    auto& tsBuf = tsIt->second;
    auto& pending = m_pendingResolves[queueKind][frameIndex];
    if (pending.empty()) return;

    const uint64_t tsStride = m_timestampQueryInfo.elementSize; // usually 8
    const uint64_t psStride = m_pipelineStatsQueryInfo.elementSize; // backend-specific
    const uint32_t frameBase = (frameIndex % (std::max)(1u, m_numFramesInFlight)) * m_queryPoolPassCapacity;
    const double   toMs = 1000.0 / double(m_gpuTimestampFreq);

    auto readU64At = [](const uint8_t* base, uint64_t byteOffset) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, base + byteOffset, sizeof(uint64_t));
        return v;
        };

	// TODO: Avoid searching the field list every time
    auto findFieldOffset = [&](rhi::PipelineStatTypes f, uint32_t& off) -> bool {
        for (const auto& fd : m_pipelineStatsFields) {
            if (fd.field == f && fd.supported) { off = fd.byteOffset; return true; }
        }
        return false;
        };

    for (const auto& r : pending) {
        if (r.second < 2u) {
            continue;
        }

        // Map just the timestamp byte range we resolved this frame
        const uint64_t tsMapOffset = tsStride * uint64_t(r.first);
        const uint64_t tsMapSize = tsStride * uint64_t(r.second);

        void* tsPtrVoid = nullptr;
        tsBuf->Map(&tsPtrVoid, tsMapOffset, tsMapSize);
        if (tsPtrVoid == nullptr) {
            spdlog::warn(
                "StatisticsManager::OnFrameComplete: timestamp readback Map returned null queue={} frameIndex={} firstQuery={} queryCount={}",
                static_cast<int>(queueKind),
                frameIndex,
                r.first,
                r.second);
            continue;
        }
        const uint8_t* tsBase = static_cast<const uint8_t*>(tsPtrVoid);

        for (uint32_t idx = r.first; idx < r.first + r.second; idx += 2) {
            const uint32_t local0 = (idx - r.first);
            const uint32_t local1 = local0 + 1;
            if (local1 >= r.second) {
                spdlog::warn(
                    "StatisticsManager::OnFrameComplete: skipping incomplete timestamp pair queue={} frameIndex={} firstQuery={} queryCount={} localBegin={}",
                    static_cast<int>(queueKind),
                    frameIndex,
                    r.first,
                    r.second,
                    local0);
                break;
            }

            // Read the two timestamps (each element starts at localIndex * tsStride)
            const uint64_t t0 = readU64At(tsBase, uint64_t(local0) * tsStride);
            const uint64_t t1 = readU64At(tsBase, uint64_t(local1) * tsStride);
            const double   ms = double(t1 - t0) * toMs;

            const uint32_t encoded = idx / 2; // frameBase + passIndex
            if (encoded < frameBase) {
                continue;
            }
            const uint32_t pi = encoded - frameBase;
            if (pi >= m_numPasses) {
                continue;
            }

            UpdateEma(m_stats[pi].gpuTimeEma, ms);
            m_stats[pi].gpuTimeMs = ms;
            m_stats[pi].gpuSampleSerial = m_frameSerial;
            m_stats[pi].gpuBeginTick = t0;
            m_stats[pi].gpuEndTick = t1;
            if (pi < m_passLastExecutionFrame.size()) {
                m_passLastExecutionFrame[pi] = m_frameSerial;
            }
            m_completedTimestamps.push_back({m_passNames[pi], static_cast<int>(pi), 0, queueKind,
                org::runtime::TimestampRangeKind::Pass, false, t0, t1, ms});

            if (!havePipelineStats || !m_isGeometryPass[pi]) continue;
            auto& psBuf = psIt->second;

            // Map just this pass's pipeline stat element
            const uint32_t psIdx = frameBase + pi;
            const uint64_t psOffset = psStride * uint64_t(psIdx);
            void* psPtrVoid = nullptr;
            psBuf->Map(&psPtrVoid, psOffset, psStride);
            if (psPtrVoid == nullptr) {
                spdlog::warn(
                    "StatisticsManager::OnFrameComplete: pipeline-stat readback Map returned null queue={} frameIndex={} passIndex={} queryIndex={}",
                    static_cast<int>(queueKind),
                    frameIndex,
                    pi,
                    psIdx);
                continue;
            }

            const uint8_t* psBase = static_cast<const uint8_t*>(psPtrVoid);

            uint64_t inv = 0, prim = 0;
            uint32_t offInv = 0, offPrim = 0;

            if (findFieldOffset(rhi::PipelineStatTypes::MeshInvocations, offInv))
                inv = readU64At(psBase, offInv);
            if (findFieldOffset(rhi::PipelineStatTypes::MeshPrimitives, offPrim))
                prim = readU64At(psBase, offPrim);

            psBuf->Unmap(0, 0);

            auto& mps = m_meshStatsEma[pi];
            UpdateEma(mps.invocationsEma, double(inv));
            UpdateEma(mps.primitivesEma, double(prim));
        }

        tsBuf->Unmap(0, 0);
    }

    pending.clear();
    m_pendingResolves[queueKind].erase(frameIndex);
}

std::shared_ptr<OwnedTimestampQueries> StatisticsManager::CreateOwnedTimestamps(rhi::QueueKind queueKind, uint32_t ranges) {
    if (!m_collectPassStatistics || ranges == 0) return nullptr;
    auto device = DeviceManager::GetInstance().GetDevice();
    const uint32_t count = ranges * 2u;
    const uint64_t frame = g_recycleFrame.load(std::memory_order_acquire);
    auto slice = std::make_shared<TimestampSlice>();
    slice->count = count;
    {
        // A slice of a block of the queue's (TimestampBlock), or of a new block when none has room.
        if (!m_timestampBlocks) m_timestampBlocks = std::make_shared<TimestampBlocks>();
        auto& blocks = *m_timestampBlocks;
        std::lock_guard lock(blocks.mutex);
        for (const auto& block : blocks.blocks)
            if (block->queueKind == queueKind && block->Take(count, frame, slice->first)) {
                slice->block = block;
                break;
            }
        if (!slice->block) {
            BT_ZONE_SCOPE("ORG.Statistics.MakeTimestampBlock");
            const auto start = std::chrono::steady_clock::now();
            auto block = std::make_shared<TimestampBlock>();
            block->owner = m_timestampBlocks;
            block->queueKind = queueKind;
            block->queries = (std::max)(kBlockQueries, count);
            rhi::QueryPoolDesc desc;
            desc.type = rhi::QueryType::Timestamp;
            desc.count = block->queries;
            if (device.CreateQueryPool(desc, block->pool) != rhi::Result::Ok || !block->pool) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true))
                    spdlog::warn("StatisticsManager: could not create a timestamp pool of {} queries for kept recordings; their passes are not timed",
                        block->queries);
                return nullptr;
            }
            block->stride = block->pool->GetQueryResultInfo().elementSize;
            const auto readback = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, block->stride * block->queries, rhi::HeapType::Readback);
            if (block->stride == 0 || device.CreateCommittedResource(readback, block->readback) != rhi::Result::Ok || !block->readback)
                return nullptr;
            block->readback->SetName("ORG.Statistics.KeptTimestamps");
            block->free.push_back({0, block->queries, 0});
            if (!block->Take(count, frame, slice->first)) return nullptr;
            slice->block = block;
            blocks.blocks.push_back(std::move(block));
            ++blocks.made;
            spdlog::info("StatisticsManager: timestamp pool {} for kept recordings made ({} queries, {:.2f} ms; {} slices so far; {} pools held, {} dropped empty)",
                blocks.made, blocks.blocks.back()->queries, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                blocks.slices + 1, blocks.blocks.size(), blocks.dropped);
        }
        ++blocks.slices;
    }
    auto owned = std::make_shared<OwnedTimestampQueries>();
    const auto& block = *slice->block;
    owned->poolHandle = block.pool->GetHandle();
    owned->readbackBuffer = block.readback.Get();
    owned->first = slice->first;
    owned->stride = block.stride;
    owned->slice = std::move(slice);
    const auto ticksPerSecond = device.GetTimestampCalibration(queueKind).ticksPerSecond;
    owned->ticksToMilliseconds = ticksPerSecond ? 1000.0 / double(ticksPerSecond) : GetGpuTicksToMilliseconds();
    owned->queueKind = queueKind;
    owned->capacity = ranges;
    owned->entries.reserve(ranges);
    return owned;
}

bool StatisticsManager::BeginOwnedRange(OwnedTimestampQueries& owned, std::string_view name, int passIndex,
    org::runtime::TimestampRangeKind kind, rhi::CommandList& cmd) {
    // Ranges nest. A pass's sub-ranges sit inside the pass range. A pass range or barrier range opens only at the
    // top level.
    if (owned.resolved || (kind != org::runtime::TimestampRangeKind::Sub && !owned.open.empty())) return false;
    // List mode times the list alone.
    if (owned.listOnly != (kind == org::runtime::TimestampRangeKind::List)) return false;
    if (owned.entries.size() >= owned.capacity) {
        ++owned.overflow;
        return false;
    }
    // The list's first range resets all the queries. That gives one reset per submission, outside any render pass.
    if (owned.entries.empty()) cmd.ResetQueries(owned.poolHandle, owned.first, owned.capacity * 2u);
    uint32_t occurrence = 0;
    for (const auto& entry : owned.entries) occurrence += entry.name == name;
    owned.entries.push_back({std::string(name), passIndex, kind, occurrence});
    const auto index = static_cast<uint32_t>(owned.entries.size() - 1);
    cmd.WriteTimestamp(owned.poolHandle, owned.first + index * 2u, rhi::Stage::Top);
    owned.open.push_back(static_cast<int>(index));
    return true;
}

void StatisticsManager::EndOwnedRange(OwnedTimestampQueries& owned, rhi::CommandList& cmd, bool closingList) {
    if (owned.open.empty()) return;
    // In list mode a pass's or barrier batch's end has no range of its own: only the resolve closes the list's range.
    if (owned.listOnly && !closingList) return;
    // The end of a pass range or barrier-batch range waits for that work to finish. The reasons:
    // - NVIDIA's Blackwell driver writes a bottom-of-pipe or all-commands timestamp before a preceding
    //   generated-commands execution (ExecuteIndirect) has run.
    // - An execution-only or writes-only barrier does not wait for that execution either.
    // - A barrier whose second scope reads indirect arguments does wait for it.
    // Without this barrier, the time of that work lands in a later range.
    // The wait costs about 4 us per range, and the epoch loses its overlap between passes. So only the own queries of
    // kept recordings use it, and not on AMD, where a bottom-of-pipe timestamp is written after generated commands too. The
    // waits would drain the GPU after every pass and show time between passes that an untimed frame does not have.
    // Sub-ranges get no barrier. A sub-range may be inside a render pass, and a barrier would end that render pass.
    if (m_waitAtRangeEnd && owned.entries[static_cast<size_t>(owned.open.back())].kind != org::runtime::TimestampRangeKind::Sub) {
        const rhi::GlobalBarrier wait{ rhi::ResourceSyncState::All, rhi::ResourceSyncState::All, rhi::FullMemoryBarrier().beforeAccess,
            rhi::ResourceAccessType::IndirectArgument };
        cmd.Barriers(rhi::BarrierBatch{ {}, {}, { &wait, 1u } });
    }
    cmd.WriteTimestamp(owned.poolHandle, owned.first + static_cast<uint32_t>(owned.open.back()) * 2u + 1u, rhi::Stage::Bottom);
    owned.open.pop_back();
}

void StatisticsManager::BeginRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
    if (m_collectPassStatistics && ctx.owned)
        BeginOwnedRange(*ctx.owned, name, -1, org::runtime::TimestampRangeKind::Barrier, cmdList);
}

bool StatisticsManager::BeginSubRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
    return m_collectPassStatistics && ctx.owned && !ctx.owned->open.empty() &&
           BeginOwnedRange(*ctx.owned, name, -1, org::runtime::TimestampRangeKind::Sub, cmdList);
}

void StatisticsManager::BeginListRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
    if (m_collectPassStatistics && ctx.owned && ctx.owned->listOnly)
        BeginOwnedRange(*ctx.owned, name, -1, org::runtime::TimestampRangeKind::List, cmdList);
}

void StatisticsManager::EndRangeQuery(rhi::CommandList& cmdList, QueryRecordingContext& ctx) {
    if (ctx.owned) EndOwnedRange(*ctx.owned, cmdList);
}

void StatisticsManager::ReadOwnedTimestamps(unsigned frameIndex) {
    const auto found = m_pendingOwned.find(frameIndex);
    if (found == m_pendingOwned.end()) return;
    auto submitted = std::move(found->second);
    m_pendingOwned.erase(found);
    for (auto& owned : submitted) {
        const auto queries = static_cast<uint64_t>(owned->entries.size()) * 2u;
        void* mapped = nullptr;
        auto buffer = owned->readbackBuffer;
        buffer.Map(&mapped, owned->stride * owned->first, owned->stride * queries);
        if (!mapped) continue;
        const auto* base = static_cast<const uint8_t*>(mapped);
        for (size_t i = 0; i < owned->entries.size(); ++i) {
            uint64_t t0 = 0, t1 = 0;
            std::memcpy(&t0, base + owned->stride * (2u * i), sizeof(uint64_t));
            std::memcpy(&t1, base + owned->stride * (2u * i + 1u), sizeof(uint64_t));
            if (!t0 || t1 < t0) continue;
            const auto& entry = owned->entries[i];
            const double ms = double(t1 - t0) * owned->ticksToMilliseconds;
            m_completedTimestamps.push_back({entry.name, entry.passIndex, entry.occurrence, owned->queueKind, entry.kind, true, t0, t1, ms});
            if (entry.passIndex < 0 || static_cast<size_t>(entry.passIndex) >= m_stats.size()) continue;
            auto& stats = m_stats[entry.passIndex];
            UpdateEma(stats.gpuTimeEma, ms);
            stats.gpuTimeMs = ms;
            stats.gpuSampleSerial = m_frameSerial;
            stats.gpuBeginTick = t0;
            stats.gpuEndTick = t1;
            if (static_cast<size_t>(entry.passIndex) < m_passLastExecutionFrame.size())
                m_passLastExecutionFrame[entry.passIndex] = m_frameSerial;
        }
        buffer.Unmap(0, 0);
        m_completedOwned.push_back(std::move(owned));
    }
}

void StatisticsManager::ClearAll() {
    // Shared with the thread that submits (MergePendingResolves) and the one that retires runs (OnFrameComplete), which
    // are not one thread with a host's submission thread. Recursive: a completion runs publications that merge.
    std::scoped_lock queryLock(m_queryMutex);
    m_timestampPool.Reset();
    m_pipelineStatsPool.Reset();
    for (auto& kv:m_timestampBuffers) kv.second.Reset();
    for (auto& kv:m_meshStatsBuffers) kv.second.Reset();
    m_timestampBuffers.clear();
    m_meshStatsBuffers.clear();
    m_passNames.clear();
    m_passTechniquePaths.clear();
    m_stats.clear();
    m_isGeometryPass.clear();
    m_meshStatsEma.clear();
    m_passNameToIndex.clear();
    m_passLastExecutionFrame.clear();
    m_visiblePassIndices.clear();
    m_recordedQueries.clear();
    m_pendingResolves.clear();
    m_pendingOwned.clear();
    m_publishAtCompletion.clear();
    m_completedOwned.clear();
    m_completedTimestamps.clear();
    m_numPasses=0;
    m_queryPoolPassCapacity = 0;
    m_unnamedPassCounter = 0;
    m_frameSerial = 0;
    m_collectPassStatistics = true;
    m_getCollectPassStatistics = {};
    m_collectPipelineStatistics = false;
    m_getCollectPipelineStatistics = {};
    m_memoryBudgetStats = {};
}


} // namespace org

namespace org::runtime {

OwnedTimestampQueries::~OwnedTimestampQueries() {
    // A recording is released once its submissions are complete. Its slice goes back to its block for another kept recording
    // (StatisticsManager::TimestampSlice). A pool and buffer of its own go to deferred deletion, which keeps the destruction
    // off the thread that drops the recording.
    slice.reset();
    auto& deletion = org::DeletionManager::GetInstance();
    if (pool) deletion.MarkForDelete(std::move(pool));
    if (readback) deletion.MarkForDelete(std::move(readback));
}

} // namespace org::runtime
