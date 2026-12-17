#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace org::runtime {

enum class TransitionPlacementMode : uint8_t {
    InlineEarlyPlacement = 0,
    CanonicalThenOptimize,
};

enum class QueueSchedulingSelectionPolicy : uint8_t {
    FirstFit = 0,
    Scored = 1,
};

// Diagnostic logs a host can switch on (BasicRenderer maps its SARP_* environment switches onto these).
enum class DiagnosticLog : uint32_t {
    MemoryIntrospection = 1u << 0, // per-frame memory accounting against the device budget
    UploadTelemetry = 1u << 1,     // upload pages, staging and texture-streaming transitions
    KeepAliveLifetime = 1u << 2,   // immediate-execution keep-alive bags: creation and release
};

enum class PassOrder : uint8_t {
    // As the host adds them. Transient memory is what the host's order makes of it.
    Authored,
    // Passes that can run at once follow each other, whatever kind of work they do. They share their waits, so they overlap on the
    // GPU. This gains where a graph holds several chains of passes, and changes nothing where it is one chain. Transients can take
    // up to a twentieth more memory. A use that no pass declares may run at another time than in authored order: look for those
    // with passShuffleSeed first.
    ByLevel,
};

struct OpenRenderGraphSettings {
    uint32_t numFramesInFlight = 3;
    bool collectPassStatistics = true;
    bool collectPipelineStatistics = false;

    // Passes that prefer the compute queue run there. Off: they run on the graphics queue, in their authored place. Work on a second
    // queue costs waits and shorter submissions on both, so whether the overlap pays depends on the GPU. Read when a graph is built.
    bool useAsyncCompute = true;
    // A check of the passes' declarations. 0: off. Otherwise each graph runs the passes that nothing orders in an order shuffled by
    // this seed (GraphCompileStructure::shuffleSeed). An image that changes with the seed, or a synchronization error that appears
    // with one, names a pass that uses something it does not declare. Read when a graph is built.
    uint64_t passShuffleSeed = 0;
    // The order of passes that nothing orders. Either way passes that conflict on a resource keep their authored order. Read when a
    // graph is built.
    PassOrder passOrder = PassOrder::Authored;
    // Every pass in a command list of its own, in the same order. Memory write validation (rhi_memcheck.h) needs it to check
    // between passes. It costs a submission per pass. Read when a graph is built.
    bool onePassPerBatch = false;
    bool renderGraphCompileDumpEnabled = false;
    bool renderGraphVramDumpEnabled = false;
    bool renderGraphBatchTraceEnabled = false;
    bool renderGraphLightweightCompileSummaryEnabled = false;
    bool readOnlyUniformTransitionElisionEnabled = false;
    uint8_t autoAliasMode = 2;
    uint8_t autoAliasPackingStrategy = 0;
    bool autoAliasEnableLogging = false;
    bool autoAliasLogExclusionReasons = false;
    bool autoAliasBuildDebugData = false;
    bool queueSchedulingEnableLogging = false;
    QueueSchedulingSelectionPolicy queueSchedulingSelectionPolicy = QueueSchedulingSelectionPolicy::FirstFit;
    float queueSchedulingWidthScale = 1.0f;
    float queueSchedulingPenaltyBias = 0.0f;
    float queueSchedulingMinPenalty = 1.0f;
    float queueSchedulingResourcePressureWeight = 1.0f;
    float queueSchedulingUavPressureWeight = 0.5f;
    float queueSchedulingAutoGraphicsBias = 2.5f;
    float queueSchedulingAsyncOverlapBonus = 3.0f;
    float queueSchedulingCrossQueueHandoffPenalty = 2.0f;
    uint32_t autoAliasPoolRetireIdleFrames = 120u;
    float autoAliasPoolGrowthHeadroom = 1.5f;
    TransitionPlacementMode transitionPlacementMode = TransitionPlacementMode::InlineEarlyPlacement;
    bool heavyDebug = false;
    uint32_t diagnosticLogs = 0; // DiagnosticLog bits
};

namespace detail {
struct OpenRenderGraphSettingsState {
    std::mutex mutex;
    OpenRenderGraphSettings settings;
    std::atomic<uint32_t> diagnosticLogs{0}; // read on hot paths without the mutex
};

inline OpenRenderGraphSettingsState& GetOpenRenderGraphSettingsState() {
    static OpenRenderGraphSettingsState state;
    return state;
}
}

inline void SetOpenRenderGraphSettings(const OpenRenderGraphSettings& settings) {
    auto& state = detail::GetOpenRenderGraphSettingsState();
    std::scoped_lock lock(state.mutex);
    state.settings = settings;
    state.settings.numFramesInFlight = (std::max)(uint32_t{ 1 }, state.settings.numFramesInFlight);
    state.settings.queueSchedulingWidthScale = (std::max)(0.0f, state.settings.queueSchedulingWidthScale);
    if (static_cast<uint8_t>(state.settings.queueSchedulingSelectionPolicy) > static_cast<uint8_t>(QueueSchedulingSelectionPolicy::Scored)) {
        state.settings.queueSchedulingSelectionPolicy = QueueSchedulingSelectionPolicy::FirstFit;
    }
    state.settings.queueSchedulingMinPenalty = (std::max)(0.0f, state.settings.queueSchedulingMinPenalty);
    state.settings.queueSchedulingResourcePressureWeight = (std::max)(0.0f, state.settings.queueSchedulingResourcePressureWeight);
    state.settings.queueSchedulingUavPressureWeight = (std::max)(0.0f, state.settings.queueSchedulingUavPressureWeight);
    state.settings.queueSchedulingAutoGraphicsBias = (std::max)(0.0f, state.settings.queueSchedulingAutoGraphicsBias);
    state.settings.queueSchedulingAsyncOverlapBonus = (std::max)(0.0f, state.settings.queueSchedulingAsyncOverlapBonus);
    state.settings.queueSchedulingCrossQueueHandoffPenalty = (std::max)(0.0f, state.settings.queueSchedulingCrossQueueHandoffPenalty);
    state.settings.autoAliasPoolRetireIdleFrames = (std::max)(1u, state.settings.autoAliasPoolRetireIdleFrames);
    state.settings.autoAliasPoolGrowthHeadroom = (std::max)(1.0f, state.settings.autoAliasPoolGrowthHeadroom);
    state.diagnosticLogs.store(state.settings.diagnosticLogs, std::memory_order_relaxed);
}

inline bool DiagnosticLogEnabled(DiagnosticLog log) noexcept {
    return (detail::GetOpenRenderGraphSettingsState().diagnosticLogs.load(std::memory_order_relaxed)
        & static_cast<uint32_t>(log)) != 0;
}

inline OpenRenderGraphSettings GetOpenRenderGraphSettings() {
    auto& state = detail::GetOpenRenderGraphSettingsState();
    std::scoped_lock lock(state.mutex);
    return state.settings;
}

}
