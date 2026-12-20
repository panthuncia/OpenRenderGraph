#include "Render/Runtime/IStatisticsService.h"

#include "Managers/Singletons/StatisticsManager.h"

namespace org::runtime {

namespace {
class DefaultStatisticsService final : public IStatisticsService {
public:
    void Initialize() override {
        StatisticsManager::GetInstance().Initialize();
    }

    void BeginFrame() override {
        StatisticsManager::GetInstance().BeginFrame();
    }

    void ClearAll() override {
        StatisticsManager::GetInstance().ClearAll();
    }

    unsigned RegisterPass(const std::string& passName, bool isGeometryPass, std::string_view techniquePath = {}) override {
        return StatisticsManager::GetInstance().RegisterPass(passName, isGeometryPass, techniquePath);
    }

    void RegisterQueue(rhi::QueueKind queueKind) override {
        StatisticsManager::GetInstance().RegisterQueue(queueKind);
    }

    void SetSharedTimestamps(bool wanted) override { StatisticsManager::GetInstance().SetSharedTimestamps(wanted); }
    void SetupQueryHeap() override {
        StatisticsManager::GetInstance().SetupQueryHeap();
    }

    void EnsureFrameCapacity(unsigned frames) override {
        StatisticsManager::GetInstance().EnsureFrameCapacity(frames);
    }

    unsigned FrameCapacity() const override {
        return StatisticsManager::GetInstance().FrameCapacity();
    }

    void BeginQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) override {
        StatisticsManager::GetInstance().BeginQuery(passIndex, frameIndex, queue, cmdList);
    }

    void EndQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) override {
        StatisticsManager::GetInstance().EndQuery(passIndex, frameIndex, queue, cmdList);
    }

    void ResolveQueries(unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList) override {
        StatisticsManager::GetInstance().ResolveQueries(frameIndex, queue, cmdList);
    }

    void BeginQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().BeginQuery(passIndex, frameIndex, queue, cmdList, ctx);
    }

    void EndQuery(unsigned passIndex, unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().EndQuery(passIndex, frameIndex, queue, cmdList, ctx);
    }

    void ResolveQueries(unsigned frameIndex, rhi::Queue& queue, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().ResolveQueries(frameIndex, queue, cmdList, ctx);
    }

    void MergePendingResolves(rhi::QueueKind queueKind, unsigned frameIndex, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().MergePendingResolves(queueKind, frameIndex, ctx);
    }

    void PublishAtCompletion(unsigned frameIndex, std::function<void()> publish) override {
        StatisticsManager::GetInstance().PublishAtCompletion(frameIndex, std::move(publish));
    }

    void OnFrameComplete(unsigned frameIndex, rhi::Queue& queue) override {
        StatisticsManager::GetInstance().OnFrameComplete(frameIndex, queue);
    }

    void RecordCpuUpdateTime(unsigned passIndex, double milliseconds) override {
        StatisticsManager::GetInstance().RecordCpuUpdateTime(passIndex, milliseconds);
    }

    void RecordCpuExecuteTime(unsigned passIndex, double milliseconds) override {
        StatisticsManager::GetInstance().RecordCpuExecuteTime(passIndex, milliseconds);
    }

    const std::vector<std::string>& GetPassNames() const override {
        return StatisticsManager::GetInstance().GetPassNames();
    }

    std::shared_ptr<const PassIndexTable> PassIndices() const override {
        return StatisticsManager::GetInstance().PassIndices();
    }

    const std::vector<std::string>& GetPassTechniquePaths() const override {
        return StatisticsManager::GetInstance().GetPassTechniquePaths();
    }

    const std::vector<PassStats>& GetPassStats() const override {
        return StatisticsManager::GetInstance().GetPassStats();
    }

    PassStatsSnapshot SnapshotPassStats() const override {
        return StatisticsManager::GetInstance().SnapshotPassStats();
    }

    const std::vector<MeshPipelineStats>& GetMeshStats() const override {
        return StatisticsManager::GetInstance().GetMeshStats();
    }

    MemoryBudgetStats GetMemoryBudgetStats() const override {
        return StatisticsManager::GetInstance().GetMemoryBudgetStats();
    }

    const std::vector<bool>& GetIsGeometryPassVector() const override {
        return StatisticsManager::GetInstance().GetIsGeometryPassVector();
    }

    const std::vector<unsigned>& GetVisiblePassIndices(uint64_t maxStaleFrames) const override {
        return StatisticsManager::GetInstance().GetVisiblePassIndices(maxStaleFrames);
    }

    uint64_t GetFrameSerial() const override {
        return StatisticsManager::GetInstance().GetFrameSerial();
    }

    double GetGpuTicksToMilliseconds() const override {
        return StatisticsManager::GetInstance().GetGpuTicksToMilliseconds();
    }

    std::shared_ptr<OwnedTimestampQueries> CreateOwnedTimestamps(rhi::QueueKind queueKind, uint32_t ranges) override {
        return StatisticsManager::GetInstance().CreateOwnedTimestamps(queueKind, ranges);
    }

    void BeginRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().BeginRangeQuery(name, cmdList, ctx);
    }

    bool BeginSubRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        return StatisticsManager::GetInstance().BeginSubRangeQuery(name, cmdList, ctx);
    }

    void BeginListRangeQuery(std::string_view name, rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().BeginListRangeQuery(name, cmdList, ctx);
    }
    void EndRangeQuery(rhi::CommandList& cmdList, QueryRecordingContext& ctx) override {
        StatisticsManager::GetInstance().EndRangeQuery(cmdList, ctx);
    }

    const std::vector<CompletedTimestamp>& GetCompletedTimestamps() const override {
        return StatisticsManager::GetInstance().GetCompletedTimestamps();
    }
};
}

std::shared_ptr<IStatisticsService> CreateDefaultStatisticsService() {
    return std::make_shared<DefaultStatisticsService>();
}

}
