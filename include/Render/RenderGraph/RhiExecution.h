#pragma once

#include <atomic>
#include "OpenRenderGraph/Switches.h"
#include "Render/RenderGraph/GraphCompiler.h"
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/LateRecording.h"
#include "Render/RenderGraph/RecordFrameStats.h"
#include "Render/PreparedPass.h"
#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/BufferBarrierHelpers.h"
#include "Render/CommandListPool.h"
#include "Render/Capture/Contents.h"
#include "Render/Capture/Journal.h"
#include "Render/PassNotes.h"
#include "Render/Runtime/IStatisticsService.h"
#include "Render/Validation/Memcheck.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <span>
#include <mutex>
#include <set>
#include <map>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include <string_view>
#include <rhi.h>
#include <rhi_colors.h>
#include <rhi_debug.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>

namespace org::compiler {

// Immutable realization selected with a compiled structural plan. Compilation
// never dereferences this object; recording and retirement retain it so backing
// replacement cannot invalidate a selected frame.
struct RealizedResourceBundle {
    std::vector<uint64_t> backingGenerations;
    std::vector<std::string> resourceKeys;
    // Frame-bound slots (swapchain images and equivalent dynamic imports) are
    // rebound from the admission frame. Other slots stay owned by the request.
    // Zero means fixed in the captured realization; non-zero is the
    // ExternalBindingKey resolved during ordered admission.
    std::vector<uint32_t> admissionBoundResources;
    std::shared_ptr<const FrozenExecutionBindings> bindings;
    std::shared_ptr<const std::vector<PreparedBackingState>> initialStates;
    std::vector<std::shared_ptr<const void>> leases;
};

// Immutable frame publication consumed by recording/admission. Fresh pass
// packets are deliberately separate from the reusable compiled layout.
struct RenderFrameSnapshot {
    RenderFrameSnapshot() = default;
    RenderFrameSnapshot(const RenderFrameSnapshot&) = delete;
    RenderFrameSnapshot& operator=(const RenderFrameSnapshot&) = delete;
    ~RenderFrameSnapshot() {
        // Recording workers and submitted batches retain this packet. Its
        // final owner disappears only after their CPU/GPU terminal conditions.
        // Submitted/completed effects are guarded by PreparedPass itself.
        if (publication) for (const auto& pass : passes) {
            try { pass.Abandon(AbandonReason::AdmissionFailed); }
            catch (...) { basic_telemetry::AddCounter("ORG.Persistent.AbandonLifecycleFailures"); }
        }
    }
    std::shared_ptr<const persistent::SelectedPublication> publication;
    std::vector<std::vector<ExecutionTimelinePoint>> incomingWaits;
    uint64_t frameNumber = 0;
    uint32_t preparationSlot = 0;
    std::shared_ptr<const GraphExecutionLayout> layout;
    std::vector<PreparedPass> passes;
    std::shared_ptr<const FrozenExecutionBindings> bindings;
    std::shared_ptr<const std::vector<PreparedBackingState>> initialStates;
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass;
    std::shared_ptr<const PreparedExecutionBarrierPlan> barrierPlan;
    std::vector<std::shared_ptr<const void>> leases;
    std::shared_ptr<const RealizedResourceBundle> resources;
    std::shared_ptr<const IHostExecutionData> frameData;
};

// Async sealing is an explicit ownership operation. Synchronous preparation
// need not allocate this packet or construct a compile request/candidate.
// absent: per prepared pass, 1 where the pass was not prepared because its batch is submitted from a kept recording (batch reuse,
// RenderGraph::SetKeptBatchReuse). No recording list is built for such a batch. Empty: every active pass is prepared.
inline std::shared_ptr<const RenderFrameSnapshot> SealPersistentFrame(
    uint64_t frameNumber, const persistent::FrameAdmission& admission,
    std::vector<PreparedPass> invocations, std::span<const uint8_t> absent = {}) {
    const auto selected = admission.publication;
    // A plan (SynchronousAdmission::PreparePlan, a ticket's body) has no sequence: it is sealed the same way.
    if (!frameNumber || !admission.domain || !selected || !selected->executable
        || !selected->executable->executionLayout)
        throw std::invalid_argument("Incomplete persistent frame seal");
    const auto layout = selected->executable->executionLayout;
    const auto& barriers = admission.Barriers();
    if (invocations.size() != layout->placements.size()
        || barriers.batches.size() != selected->executable->graph->batches.size()
        || admission.incomingWaits.size() != barriers.batches.size())
        throw std::invalid_argument("Persistent frame seal dimensions mismatch");
    const auto& slots = selected->executable->resourceSlots;
    if (admission.backings.size() != slots.size())
        throw std::invalid_argument("Persistent frame seal backing count mismatch");
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& expected = selected->bindings.At(slots[i]).admission;
        const auto& actual = admission.backings[i];
        if (std::find(admission.rebound.begin(), admission.rebound.end(), static_cast<uint32_t>(i)) != admission.rebound.end()) {
            // Frame-supplied backing: the contract (shape/heap) is checked by
            // admission; the physical identity is deliberately not the publication's.
            if (!expected || !actual.resource.valid() || !actual.regions || actual.shape != expected->shape)
                throw std::invalid_argument("Persistent frame seal has an invalid rebound backing");
            continue;
        }
        if (!expected || actual.resource.index != expected->resource.index
            || actual.resource.generation != expected->resource.generation
            || actual.graphResourceID != expected->graphResourceID || actual.shape != expected->shape
            || !actual.regions || actual.aliasHeapIdentity != expected->aliasHeapIdentity
            || actual.aliasOffset != expected->aliasOffset || actual.aliasSize != expected->aliasSize
            || actual.aliasPoolID != expected->aliasPoolID || actual.heapType != expected->heapType
            || actual.aliasHeap.get() != expected->aliasHeap.get()
            || actual.aliasHeap.owner_before(expected->aliasHeap) || expected->aliasHeap.owner_before(actual.aliasHeap))
            throw std::invalid_argument("Persistent frame seal lost selected backing metadata");
    }
    for (size_t i = 0; i < invocations.size(); ++i) {
        const bool active = layout->placements[i].preparedPass != UINT32_MAX;
        if (active && !invocations[i] && i < absent.size() && absent[i]) continue;
        if (active != bool(invocations[i]) || (active && (invocations[i].IsConsumed() || !invocations[i].IsWorkerSafe())))
            throw std::invalid_argument("Persistent frame seal requires fresh active invocations");
    }
    auto result = std::make_shared<RenderFrameSnapshot>();
    result->frameNumber = frameNumber;
    result->incomingWaits = admission.incomingWaits;
    result->layout = layout;
    result->passes = std::move(invocations);
    result->initialStates = admission.backings.Shared();
    // A shared plan (a prediction's, or a ticket body's: SynchronousAdmission::CachedBody) is immutable, so it is kept, not copied.
    result->barrierPlan = admission.sharedBarriers ? admission.sharedBarriers
        : std::make_shared<const PreparedExecutionBarrierPlan>(admission.barriers);
    // Arm lifecycle ownership only after every fallible allocation succeeds.
    // A pending packet still owns these handles if sealing fails partway through.
    result->publication = selected;
    return result;
}

// Owned asynchronous preparation before ordered admission. CPU tasks retain the
// packet until they join; final release abandons untransferred invocation effects.
// Seal is called only by the ordered owner, after preparation consumers join.
// The synchronous path continues to borrow tables directly and needs no packet.
class PendingPersistentFrame {
public:
    PendingPersistentFrame(uint64_t frameNumber,
        std::shared_ptr<const persistent::SelectedPublication> selected,
        std::vector<PreparedPass> invocations)
        : m_frameNumber(frameNumber), m_publication(std::move(selected)), m_passes(std::move(invocations)) {
        try {
            if (!m_frameNumber || !m_publication || !m_publication->executable
                || !m_publication->executable->executionLayout)
                throw std::invalid_argument("Incomplete pending persistent frame");
            const auto& placements = m_publication->executable->executionLayout->placements;
            if (placements.size() != m_passes.size())
                throw std::invalid_argument("Pending persistent invocation dimensions mismatch");
            for (size_t i = 0; i < placements.size(); ++i) {
                const bool active = placements[i].preparedPass != UINT32_MAX;
                if (active != bool(m_passes[i]) || (active && (m_passes[i].IsConsumed() || !m_passes[i].IsWorkerSafe())))
                    throw std::invalid_argument("Pending persistent frame requires fresh invocations");
            }
        } catch (...) { Abandon(); throw; }
    }
    PendingPersistentFrame(const PendingPersistentFrame&) = delete;
    PendingPersistentFrame& operator=(const PendingPersistentFrame&) = delete;
    ~PendingPersistentFrame() { Abandon(); }
    const std::shared_ptr<const persistent::SelectedPublication>& Publication() const noexcept { return m_publication; }
    std::shared_ptr<const RenderFrameSnapshot> Seal(const persistent::FrameAdmission& admission) {
        if (m_transferred) throw std::logic_error("Pending persistent frame already transferred");
        if (admission.publication != m_publication)
            throw std::invalid_argument("Pending persistent frame admission changed publication");
        // Copy the small handles so failed validation retains the pending effects.
        auto result = SealPersistentFrame(m_frameNumber,admission,m_passes);
        m_transferred = true;
        m_passes.clear();
        return result;
    }
private:
    void Abandon() noexcept {
        if (m_transferred) return;
        for (const auto& pass : m_passes) {
            try { pass.Abandon(AbandonReason::AdmissionFailed); }
            catch (...) { basic_telemetry::AddCounter("ORG.Persistent.AbandonLifecycleFailures"); }
        }
    }
    uint64_t m_frameNumber;
    const std::shared_ptr<const persistent::SelectedPublication> m_publication;
    std::vector<PreparedPass> m_passes;
    bool m_transferred = false;
};

struct PreparedFramePayload final : IFramePayloadLifecycle {
    uint64_t frameNumber = 0;
    uint32_t preparationSlot = 0;
    std::vector<PreparedPass> passes;
    std::shared_ptr<const FrozenExecutionBindings> bindings;
    std::shared_ptr<const std::vector<PreparedBackingState>> initialStates;
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass;
    std::vector<std::shared_ptr<const void>> leases;
    std::shared_ptr<const RealizedResourceBundle> resources;
    std::shared_ptr<const IHostExecutionData> frameData;
    void Abandon(uint8_t reason) const noexcept override {
        if (abandoned.exchange(true)) return;
        for (const auto& pass : passes)
            pass.Abandon(static_cast<AbandonReason>(reason));
    }
private:
    mutable std::atomic_bool abandoned{false};
};

// Captured during Update alongside the structural request. Frame-varying typed
// pass data is prepared later at ordered admission, while immediate one-shot
// work is reserved here so a delayed/cancelled compile cannot silently consume
// it from a newer live pass container.
struct FramePreparationBasis {
    std::shared_ptr<const RealizedResourceBundle> resources;
    // Execution-time synchronization is deliberately excluded from the
    // structural compiler key and remapped to batches after graph selection.
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass;
    // Indexed by the source frame-pass slot. Empty entries are ordinary typed
    // passes prepared fresh at admission.
    std::vector<PreparedPass> reservedImmediatePasses;
    std::vector<uint8_t> immediatePassSlots;
    std::shared_ptr<const IHostExecutionData> updateData;
};

struct PreparedBatchRecording {
    uint32_t queueSlot = 0;
    std::vector<PreparedPass> passes;
};

// Converts the immutable compiler layout into the exact recording batches.
// This is deliberately independent of command allocator creation so admission
// can reserve an execution slot before any backend object is mutated.
inline std::vector<PreparedBatchRecording> BuildPreparedBatchRecordings(
    const RenderFrameSnapshot& frame) {
    BT_ZONE_SCOPE("ORG.Execution.BuildRecordingPlan");
    if (!frame.layout || !frame.layout->bundle || !frame.layout->bundle->graph
        || frame.passes.size() != frame.layout->placements.size())
        throw std::invalid_argument("Incomplete async recording plan input");
    const auto& batches = frame.layout->bundle->graph->batches;
    const auto& structure = *frame.layout->bundle->graph->structure;
    std::vector<PreparedBatchRecording> result(batches.size());
    std::vector<uint8_t> assigned(frame.passes.size());
    for (uint32_t batch = 0; batch < batches.size(); ++batch) {
        result[batch].queueSlot = batches[batch].queue;
        for (const auto compilerPass : batches[batch].passes) {
            if (compilerPass >= structure.passes.size())
                throw std::invalid_argument("Invalid compiler pass in recording plan");
            const auto prepared = structure.passes[compilerPass].preparedPassIndex;
            if (prepared >= frame.layout->placements.size())
                throw std::invalid_argument("Invalid prepared pass in recording plan");
            const auto placement = frame.layout->placements[prepared];
            if (placement.preparedPass != prepared || placement.batch != batch
                || placement.queue != batches[batch].queue || assigned[prepared])
                throw std::invalid_argument("Invalid async pass placement");
            result[batch].passes.push_back(frame.passes[prepared]);
            assigned[prepared] = 1;
        }
    }
    for (uint32_t batch = 0; batch < result.size(); ++batch) {
        if (result[batch].passes.empty())
            throw std::invalid_argument("Compiled batch has no prepared recording packet");
    }
    return result;
}

inline std::shared_ptr<const PreparedFramePayload> BuildPreparedFramePayload(
    uint64_t frameNumber, std::vector<PreparedPass> passes,
    std::shared_ptr<const FrozenExecutionBindings> bindings,
    std::vector<PreparedBackingState> initialStates,
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass = {},
    std::vector<std::shared_ptr<const void>> leases = {},
    uint32_t preparationSlot = 0) {
    if (!frameNumber || !bindings || passes.empty() || initialStates.empty())
        throw std::invalid_argument("Incomplete prepared frame payload");
    for (const auto& pass : passes)
        if (!pass) throw std::invalid_argument("Legacy pass prevents async frame preparation");
    auto result = std::make_shared<PreparedFramePayload>();
    result->frameNumber = frameNumber;
    result->preparationSlot = preparationSlot;
    result->passes = std::move(passes);
    result->bindings = std::move(bindings);
    result->initialStates = std::make_shared<const std::vector<PreparedBackingState>>(
        std::move(initialStates));
    result->externalWaitsByPreparedPass = std::move(externalWaitsByPreparedPass);
    result->leases = std::move(leases);
    return result;
}

inline std::shared_ptr<const PreparedFramePayload> BuildPreparedFramePayloadWithInitialStates(
    uint64_t frameNumber, std::vector<PreparedPass> passes,
    std::shared_ptr<const RealizedResourceBundle> resources,
    std::vector<PreparedBackingState> initialStates,
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass = {},
    uint32_t preparationSlot = 0,
    std::shared_ptr<const IHostExecutionData> frameData = {}) {
    if (!resources || !frameNumber || !resources->bindings || passes.empty() || initialStates.empty())
        throw std::invalid_argument("Incomplete realized frame payload");
    for (const auto& pass : passes)
        if (!pass) throw std::invalid_argument("Legacy pass prevents async frame preparation");
    auto result = std::make_shared<PreparedFramePayload>();
    result->frameNumber = frameNumber;
    result->preparationSlot = preparationSlot;
    result->passes = std::move(passes);
    result->bindings = resources->bindings;
    result->initialStates = std::make_shared<const std::vector<PreparedBackingState>>(
        std::move(initialStates));
    result->externalWaitsByPreparedPass = std::move(externalWaitsByPreparedPass);
    result->leases = resources->leases;
    result->resources = std::move(resources);
    result->frameData = std::move(frameData);
    return result;
}

inline std::shared_ptr<const PreparedFramePayload> BuildPreparedFramePayload(
    uint64_t frameNumber, std::vector<PreparedPass> passes,
    std::shared_ptr<const RealizedResourceBundle> resources,
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass = {},
    uint32_t preparationSlot = 0,
    std::shared_ptr<const IHostExecutionData> frameData = {}) {
    if (!resources || !frameNumber || !resources->bindings || passes.empty()
        || !resources->initialStates || resources->initialStates->empty())
        throw std::invalid_argument("Incomplete realized frame payload");
    for (const auto& pass : passes)
        if (!pass) throw std::invalid_argument("Legacy pass prevents async frame preparation");
    auto result = std::make_shared<PreparedFramePayload>();
    result->frameNumber = frameNumber;
    result->preparationSlot = preparationSlot;
    result->passes = std::move(passes);
    result->bindings = resources->bindings;
    result->initialStates = resources->initialStates;
    result->externalWaitsByPreparedPass = std::move(externalWaitsByPreparedPass);
    result->leases = resources->leases;
    result->resources = std::move(resources);
    result->frameData = std::move(frameData);
    return result;
}

inline std::shared_ptr<const RenderFrameSnapshot> BuildRenderFrameSnapshot(
    uint64_t frameNumber,
    std::shared_ptr<const GraphExecutionLayout> layout,
    std::vector<PreparedPass> passes,
    std::shared_ptr<const FrozenExecutionBindings> bindings,
    std::shared_ptr<const std::vector<PreparedBackingState>> initialStates,
    std::shared_ptr<const PreparedExecutionBarrierPlan> barrierPlan,
    std::vector<std::shared_ptr<const void>> leases = {},
    std::vector<std::vector<ExternalTimelinePoint>> externalWaitsByPreparedPass = {},
    std::shared_ptr<const RealizedResourceBundle> resources = {},
    uint32_t preparationSlot = 0,
    std::shared_ptr<const IHostExecutionData> frameData = {}) {
    BT_ZONE_SCOPE("ORG.Execution.BuildFrameSnapshot");
    if (!frameNumber || !layout || !layout->bundle || !bindings
        || passes.size() != layout->placements.size() || !initialStates
        || initialStates->empty() || !barrierPlan
        || (!externalWaitsByPreparedPass.empty() && externalWaitsByPreparedPass.size() != passes.size())
        || barrierPlan->batches.size() != layout->bundle->graph->batches.size())
        throw std::invalid_argument("Incomplete async render-frame snapshot");
    for (const auto& pass : passes)
        if (!pass) throw std::invalid_argument("Legacy pass prevents async frame publication");
    auto result = std::make_shared<RenderFrameSnapshot>();
    result->frameNumber = frameNumber;
    result->preparationSlot = preparationSlot;
    result->layout = std::move(layout);
    result->passes = std::move(passes);
    result->bindings = std::move(bindings);
    result->initialStates = std::move(initialStates);
    if (externalWaitsByPreparedPass.empty()) externalWaitsByPreparedPass.resize(result->passes.size());
    result->externalWaitsByPreparedPass = std::move(externalWaitsByPreparedPass);
    result->barrierPlan = std::move(barrierPlan);
    result->leases = std::move(leases);
    result->resources = std::move(resources);
    result->frameData = std::move(frameData);
    return result;
}

inline std::shared_ptr<const RenderFrameSnapshot> BuildRenderFrameSnapshot(
    std::shared_ptr<const GraphExecutionLayout> layout,
    std::shared_ptr<const PreparedFramePayload> payload,
    BackingStateAdmissionLedger& stateLedger) {
    if (!payload) throw std::invalid_argument("Missing prepared frame payload");
    if (!layout || !layout->bundle || !layout->bundle->graph)
        throw std::invalid_argument("Missing compiled layout for state admission");
    auto barrierPlan = std::make_shared<const PreparedExecutionBarrierPlan>(
        stateLedger.Prepare(*layout->bundle->graph, *payload->initialStates));
    return BuildRenderFrameSnapshot(payload->frameNumber, std::move(layout),
        payload->passes, payload->bindings, payload->initialStates,
        std::move(barrierPlan), payload->leases, payload->externalWaitsByPreparedPass,
        payload->resources, payload->preparationSlot, payload->frameData);
}

// Preparation records barriers and pass commands before closing these lists.
// The lease must own their allocators, concrete backing/descriptor versions,
// queue/device and timelines until retirement. A shared Resource alone is NOT
// such a lease: mutable backing may be replaced while that object remains alive.
// This adapter is not yet used by legacy passes or the benchmark renderer.
struct OwnedRecordingList;
struct FrameCommandAllocation;

class PreparedRhiExecutionBatch final : public IPreparedExecutionBatch {
public:
    // replayable: every pass is replayable (PreparedPass::IsReplayable), and the lists were recorded for resubmission.
    // Such a packet has no submission effects. Each submission, after the previous one completed, submits the same lists.
    // Its lists go back to their pool when its last owner releases it, not at a completion.
    PreparedRhiExecutionBatch(uint32_t queueSlot, rhi::Queue queue, std::vector<rhi::CommandList> lists,
        std::vector<PreparedTimelineBinding> timelines, std::shared_ptr<const void> lease,
        std::vector<PreparedPass> submissionEffects = {}, std::function<void()> retireCommandLists = {}, bool replayable = false)
        : m_queueSlot(queueSlot), m_queue(queue), m_lists(std::move(lists)), m_timelines(std::move(timelines)),
          m_lease(std::move(lease)), m_submissionEffects(std::move(submissionEffects)),
          m_retireCommandLists(std::move(retireCommandLists)), m_replayable(replayable) {
        if (!m_queue || m_lists.empty() || !m_lease || m_lists.size() > UINT32_MAX)
            throw std::invalid_argument("Incomplete prepared RHI packet");
        if (m_replayable && !m_submissionEffects.empty())
            throw std::invalid_argument("A replayable packet has no submission effects");
        for (auto list : m_lists) if (!list) throw std::invalid_argument("Invalid command list");
        for (size_t i = 0; i < m_timelines.size(); ++i) {
            if (!m_timelines[i].identity) throw std::invalid_argument("Invalid timeline identity");
            for (size_t j = 0; j < i; ++j)
                if (m_timelines[i].identity == m_timelines[j].identity)
                    throw std::invalid_argument("Duplicate timeline identity");
        }
    }
    // Makes a late batch, whose passes are recorded at execution (CompilePass::recordAtExecution). It has no lists yet.
    // - Of an external epoch: its recording is kept for RecordDeferred, which the host's execution calls once, into the
    //   host's list. The graph never submits it.
    // - Inline (OwnedRecordingList::inlineAtExecution, RenderGraph::Impl::SetInlineAtExecution): the thread that commits its run records
    //   it into a primary list of the recording's pool (RecordAhead, RenderGraph::Impl::RecordPersistentTicketLate), and Submit submits
    //   that list as it submits any other batch's.
    PreparedRhiExecutionBatch(uint32_t queueSlot, rhi::Queue queue, OwnedRecordingList deferred,
        std::vector<PreparedTimelineBinding> timelines, std::shared_ptr<const void> lease);
    ~PreparedRhiExecutionBatch() override { Abandon(); }
    // Its lists, for a host that executes them, such as an external epoch's secondaries. A deferred batch has none.
    std::span<rhi::CommandList> Lists() const noexcept { return {m_lists.data(), m_lists.size()}; }
    // A late batch: an external epoch's (its host records it) or an inline one (Submit records it).
    bool Deferred() const noexcept { return static_cast<bool>(m_deferred); }
    // A late batch recorded after its run's commit into a primary list of its own (RenderGraph::Impl::SetInlineAtExecution).
    bool Inline() const noexcept { return m_inline; }
    // An inline late batch, on the thread that committed its run, before its ticket goes to the submitting thread: takes the kept
    // list these answers and untouched resources match, or records one. Gather submits it. A_skips are the passes' answers for this
    // run (AskSkips), a_untouched the execution's untouched resources (null: none). False when the recording failed; Gather then
    // abandons the batch.
    bool RecordAhead(std::span<const uint8_t> a_skips, const UntouchedResources* a_untouched) const noexcept {
        if (ResolveAhead(a_skips, a_untouched)) RecordResolved();
        return m_aheadState.load(std::memory_order_relaxed) == AheadState::Recorded;
    }
    // RecordAhead's first half, on the thread that committed the run: asks the passes' record keys, takes the kept list they
    // match, or picks the list to record into. True when a list is to be recorded (RecordResolved, on any thread, once); the
    // batch is then pending until it is. False when the batch has its list (a kept one) or failed. A_untouched must stay
    // unchanged until RecordResolved returns.
    bool ResolveAhead(std::span<const uint8_t> a_skips, const UntouchedResources* a_untouched) const noexcept;
    // RecordAhead's second half: records the list ResolveAhead picked and ends it. Any thread, one at a time per batch. Its
    // last store makes the batch's list visible to a thread that sees the batch no longer pending (AwaitAhead).
    void RecordResolved() const noexcept;
    // Whether every pass of this inline late batch may be recorded on a thread other than the one that committed its run
    // (PreparedPass::RecordsOnWorker).
    bool WorkerRecordable() const noexcept { return m_workerRecordable; }
    // a_what, then the batch's first pass and, for a batch that is not worker recordable, its first pass that does not opt in.
    std::string InlineFallbackText(std::string_view a_what) const;
    // On the committing thread, before a_job is armed: a gate on a_job for each of the batch's passes whose recording needs
    // inputs the commit started (PreparedPass::WhenRecordable), opened when they are in.
    void AddRecordGates(const std::shared_ptr<LateRecordingJob>& a_job) const;
    // A pending batch's recording job (ResolveAhead returned true and another thread records it): the job that records it.
    // Set before the job is handed out; cleared by Gather.
    void SetAheadJob(LateRecordingJob* a_job) const noexcept { m_aheadJob.store(a_job, std::memory_order_release); }
    // Waits while the batch is pending: joins its job (JoinLateRecording) if it has one.
    void AwaitAhead() const noexcept {
        if (m_aheadState.load(std::memory_order_acquire) != AheadState::Pending) return;
        if (auto* job = m_aheadJob.load(std::memory_order_acquire)) JoinLateRecording(*job);
        for (auto state = m_aheadState.load(std::memory_order_acquire); state == AheadState::Pending; state = m_aheadState.load(std::memory_order_acquire))
            m_aheadState.wait(state, std::memory_order_acquire);
    }
    // An inline late batch: its passes' answers to SkipsAtExecution for this run (SkipsAgain once recorded; 1 for a pass skipped
    // ahead), asked before its list is begun. Its submission asks them once and passes them on (ExecutionBatchTimeline::skips).
    void AskSkips(std::vector<uint8_t>& a_out) const;
    // The timeline an identity binds (a null handle: none).
    rhi::TimelineHandle ResolveTimeline(uint64_t identity) const noexcept {
        for (const auto& item : m_timelines) if (item.identity == identity) return item.handle;
        return {};
    }
    // For an external epoch. The host executes the packet in its own submission (ExternalEpochExecution). That submission
    // waits for and signals what the batch would have. This call:
    // - consumes the packet, as Submit does,
    // - commits its passes as submitted with a_signal. For a deferred batch, this happens once RecordDeferred records them.
    // - adds the passes' external signals to a_signals.
    // Returns false when the packet was already consumed, or when a pass's external signal is invalid.
    bool CommitExternal(uint64_t a_signal, std::vector<rhi::TimelinePoint>& a_signals) const noexcept {
        if (!m_replayable && m_consumed.exchange(true)) return false;
        for (const auto& pass : m_submissionEffects)
            for (const auto& external : pass.ExternalSignalsAfterCompletion()) {
                if (!external.timeline || !external.value) {
                    AbandonEffects();
                    return false;
                }
                a_signals.push_back({external.timeline.GetHandle(), external.value});
            }
        if (m_deferred) {
            m_deferredSignal = a_signal;
            return true;
        }
        return CommitEffectsSubmitted(a_signal);
    }
    // Records an external epoch's late batch into the host's list, outside any pass. Call it once, on the host's thread.
    void RecordDeferred(rhi::CommandList a_list) const;
    uint32_t QueueSlot() const noexcept override { return m_queueSlot; }
    bool Replayable() const noexcept override { return m_replayable; }
    const PreparedRhiExecutionBatch* AsRhi() const noexcept override { return this; }
    // Whether a timeline identity resolves through this packet's bindings. Only such an identity can be a wait for
    // SubmitLeading.
    bool BindsTimeline(uint64_t identity) const noexcept {
        return std::any_of(m_timelines.begin(), m_timelines.end(), [&](const auto& item) { return item.identity == identity; });
    }
    // Submits `lists` on this packet's queue, ahead of the packet. It waits for `waits`, which must be identities the
    // packet binds, and signals nothing. This is for work a host orders before the batch on its queue, such as
    // RenderGraph's queue-scoped ticket uploads. The batch's own Submit follows in queue order, so the batch's signal
    // covers this work too. It consumes nothing. The packet is submitted as usual afterwards.
    SubmissionReceipt SubmitLeading(std::span<rhi::CommandList> lists, std::span<const ExecutionTimelinePoint> waits) const noexcept {
        if (lists.empty()) return {SubmissionState::Signaled};
        std::vector<rhi::TimelinePoint> points;
        points.reserve(waits.size());
        for (const auto wait : waits) {
            if (!wait.value) continue;
            const auto found = std::find_if(m_timelines.begin(), m_timelines.end(), [&](const auto& item) { return item.identity == wait.timeline; });
            if (found == m_timelines.end()) return {SubmissionState::NotSubmitted, SubmissionFailureStage::Validation};
            points.push_back({found->handle, wait.value});
        }
        const auto submitted = m_queue.Submit({lists.data(), static_cast<uint32_t>(lists.size())},
            {{points.data(), static_cast<uint32_t>(points.size())}, {}});
        if (submitted != rhi::Result::Ok)
            return {SubmissionState::SubmissionUncertain, SubmissionFailureStage::Submit, static_cast<uint32_t>(submitted)};
        return {SubmissionState::Signaled};
    }
    // What one queue submission of one or more batches holds. Gather adds a batch's part to it; the caller submits it on the
    // batches' queue and then calls CommitGathered for each batch, in order.
    struct GatheredSubmission {
        std::vector<rhi::TimelinePoint> waits;
        std::vector<rhi::CommandList> lists;
        std::vector<rhi::TimelinePoint> signals;
        void Clear() noexcept {
            waits.clear();
            lists.clear();
            signals.clear();
        }
    };
    // Adds this batch's waits, lists (its leading lists first) and signals to a_into, without submitting. An inline late batch
    // is recorded here. On failure the batch's effects are abandoned, as Submit's would be, and a_into is unchanged.
    SubmissionReceipt Gather(const ExecutionBatchTimeline& batch, GatheredSubmission& a_into) const noexcept {
        // An external epoch's late batch has no lists: only its host's execution records it.
        if (m_deferred && !m_inline) return {SubmissionState::NotSubmitted, SubmissionFailureStage::Validation};
        // The packet is consumed once, even after a failure, because uploads and readbacks cannot replay.
        // A replayable packet has neither.
        if (!m_replayable && m_consumed.exchange(true)) return {SubmissionState::NotSubmitted, SubmissionFailureStage::Replay};
        auto find = [&](uint64_t identity) -> const PreparedTimelineBinding* {
            for (const auto& item : m_timelines) if (item.identity == identity) return &item;
            for (const auto& item : batch.extraTimelines) if (item.identity == identity) return &item;
            return nullptr;
        };
        const auto* signal = find(batch.signal.timeline);
        if (!signal || !batch.signal.value || batch.signal.value == UINT64_MAX) {
            AbandonEffects();
            return {SubmissionState::NotSubmitted, SubmissionFailureStage::Validation};
        }
        for (auto wait : batch.waits) if (!find(wait.timeline)) {
            AbandonEffects();
            return {SubmissionState::NotSubmitted, SubmissionFailureStage::Validation};
        }
        // One queue submission holds the waits, the lists, the passes' external signals and the batch's
        // own signal. The external signals are fixed at preparation, so they can travel with the lists.
        // A host that orders submissions in its own stream then takes one entry per batch, instead
        // of one per wait and one per signal.
        std::vector<rhi::TimelinePoint> signals;
        for (const auto& pass : m_submissionEffects)
            for (const auto& external : pass.ExternalSignalsAfterCompletion()) {
                if (!external.timeline || !external.value) {
                    AbandonEffects();
                    return {SubmissionState::NotSubmitted, SubmissionFailureStage::Validation};
                }
                signals.push_back({external.timeline.GetHandle(), external.value});
            }
        signals.push_back({signal->handle, batch.signal.value});
        // An inline late batch's list was recorded after its run's commit (RecordAhead), usually by a late recording job, which this
        // waits for. Its barriers are the admission's, as any batch's, and it is submitted where a batch recorded ahead would be. A
        // ticket that reaches here without one was never resolved after its commit: a logic error, fatal under strict late recording
        // (SetLateRecordingStrict). Otherwise it is recorded now. So is a synchronous execution's, always: it has no step between its
        // commit and its submission. ORG.Execution.InlineRecordedAtSubmission counts both.
        rhi::CommandList recorded{};
        if (m_inline) {
            AwaitAhead();
            m_aheadJob.store(nullptr, std::memory_order_relaxed);
            if (m_aheadState.load(std::memory_order_acquire) != AheadState::None) {
                recorded = std::exchange(m_ahead, rhi::CommandList{});
                m_aheadState.store(AheadState::None, std::memory_order_relaxed);
            } else {
                basic_telemetry::AddCounter("ORG.Execution.InlineRecordedAtSubmission");
                if (batch.ticket) NoteLateRecordingFallback(InlineFallbackText("an inline late batch reached its submission unrecorded and was recorded there"));
                diagnostics::RecordFrameStats::ThreadScope kind(diagnostics::RecordThread::AtSubmission);
                recorded = RecordInline(batch.skips, batch.untouched);
            }
            if (!recorded) {
                AbandonEffects();
                return {SubmissionState::NotSubmitted, SubmissionFailureStage::Lifecycle};
            }
        }
        for (auto wait : batch.waits) a_into.waits.push_back({find(wait.timeline)->handle, wait.value});
        a_into.lists.insert(a_into.lists.end(), batch.leading.begin(), batch.leading.end());
        if (capture::Armed()) NoteLists(recorded, batch.index);
        if (m_inline) a_into.lists.push_back(recorded);
        else a_into.lists.insert(a_into.lists.end(), m_lists.begin(), m_lists.end());
        a_into.signals.insert(a_into.signals.end(), signals.begin(), signals.end());
        if (m_inline) {
            m_lastSignalTimeline = signal->handle;
            m_lastSignalValue = batch.signal.value;
        }
        return {SubmissionState::Signaled};
    }
    // The queue this packet submits on.
    rhi::Queue SubmitQueue() const noexcept { return m_queue; }
    // After the submission that held this batch (Gather) was accepted: commits its passes as submitted with the batch's signal.
    SubmissionReceipt CommitGathered(const ExecutionBatchTimeline& batch) const noexcept {
        bool lifecycleFailed = false;
        for (const auto& pass : m_submissionEffects) {
            try { pass.CommitSubmitted({batch.signal.value}); }
            catch (...) {
                lifecycleFailed = true;
                basic_telemetry::AddCounter("ORG.Execution.SubmissionLifecycleFailures");
            }
        }
        // The signal is already queued; a failed lifecycle is still reported, conservatively, as unsignaled.
        if (lifecycleFailed)
            return {SubmissionState::SubmittedWithoutSignal, SubmissionFailureStage::Lifecycle};
        return {SubmissionState::Signaled};
    }
    SubmissionReceipt Submit(const ExecutionBatchTimeline& batch) const noexcept override {
        GatheredSubmission gathered;
        if (const auto receipt = Gather(batch, gathered); !receipt) return receipt;
        const auto submitted = m_queue.Submit({gathered.lists.data(), static_cast<uint32_t>(gathered.lists.size())},
            {{gathered.waits.data(), static_cast<uint32_t>(gathered.waits.size())},
             {gathered.signals.data(), static_cast<uint32_t>(gathered.signals.size())}});
        if (submitted != rhi::Result::Ok)
            return {SubmissionState::SubmissionUncertain, SubmissionFailureStage::Submit, static_cast<uint32_t>(submitted)};
        return CommitGathered(batch);
    }
    void Complete(uint64_t submission) const noexcept override {
        if (m_replayable) return;  // the lists are reused. They are released when the last owner releases the packet.
        // A deferred batch that its host never recorded, because its execution was signalled unexecuted.
        // Its passes did nothing.
        if (m_deferred && !m_deferredRecorded.load(std::memory_order_acquire)) {
            AbandonEffects();
            return;
        }
        for (const auto& pass : m_submissionEffects) {
            try { pass.CommitCompleted({submission}); }
            catch (...) { basic_telemetry::AddCounter("ORG.Execution.InvalidCompletionTransition"); }
        }
        // Admission has observed every queue completion for this execution.
        // Return command allocators immediately instead of waiting for the
        // retired execution's diagnostic/resource garbage to be destroyed.
        if (!m_commandListsRetired.exchange(true)) {
            if (m_retireCommandLists) {
                try { m_retireCommandLists(); }
                catch (...) { basic_telemetry::AddCounter("ORG.CommandListPool.RetirementFailures"); }
            }
            if (m_inline) RetireInlineList();
        }
    }
    void Abandon() const noexcept override {
        if (m_inline) AwaitAhead();
        if (m_replayable || m_consumed.exchange(true)) return;
        AbandonEffects();
    }
    // Its lists recorded ahead, null for a batch recorded at execution.
    const std::vector<OwnedRecordingList>* RecordedLists() const noexcept { return m_recordings; }
private:
    // While a capture runs: tells it the packet's lists of this submission, with their logs and passes. recorded: an inline batch's list.
    void NoteLists(rhi::CommandList recorded, uint32_t batch) const;
    // Records the late batch's barriers and passes into a_list (again, for a replayable packet). Commits nothing. Returns the
    // passes recorded (not skipped).
    size_t RecordDeferredCommands(rhi::CommandList a_list, std::span<const uint8_t> a_skips = {}, const UntouchedResources* a_untouched = nullptr,
        bool a_keptList = false) const;
    // An inline late batch: begins its own list (again, for a replayable packet), records it and closes it. A null list
    // when that failed.
    rhi::CommandList RecordInline(std::span<const uint8_t> a_skips, const UntouchedResources* a_untouched) const noexcept;
    // An inline late batch's list goes back to its pool, once its submission completed.
    void RetireInlineList() const noexcept;
    bool CommitEffectsSubmitted(uint64_t a_signal) const noexcept {
        bool lifecycleFailed = false;
        for (const auto& pass : m_submissionEffects) {
            try { pass.CommitSubmitted({a_signal}); }
            catch (...) {
                lifecycleFailed = true;
                basic_telemetry::AddCounter("ORG.Execution.SubmissionLifecycleFailures");
            }
        }
        return !lifecycleFailed;
    }
    void AbandonEffects() const noexcept {
        // A worker may still record the passes: their data goes with the abandon.
        if (m_inline) AwaitAhead();
        for (const auto& pass : m_submissionEffects) {
            try { pass.Abandon(AbandonReason::AdmissionFailed); }
            catch (...) { basic_telemetry::AddCounter("ORG.Execution.AbandonLifecycleFailures"); }
        }
    }
    uint32_t m_queueSlot;
    mutable rhi::Queue m_queue;
    mutable std::vector<rhi::CommandList> m_lists; // RHI Span uses non-const handles.
    std::vector<PreparedTimelineBinding> m_timelines;
    std::shared_ptr<const void> m_lease;
    std::vector<PreparedPass> m_submissionEffects;
    mutable std::function<void()> m_retireCommandLists;
    mutable std::atomic_bool m_consumed{false};
    mutable std::atomic_bool m_commandListsRetired{false};
    bool m_replayable = false;
    // The recordings of m_lists, in order, which m_lease holds. Null for a deferred batch.
    const std::vector<OwnedRecordingList>* m_recordings = nullptr;
    friend std::shared_ptr<const PreparedRhiExecutionBatch> RecordPreparedRhiExecutionBatch(uint32_t, rhi::Queue, std::vector<OwnedRecordingList>,
        std::vector<PreparedTimelineBinding>, std::shared_ptr<const void>);
    std::shared_ptr<OwnedRecordingList> m_deferred;
    bool m_inline = false;  // m_deferred->inlineAtExecution
    // An inline replayable batch on a stable run, keyed by its passes' skip answers. It keeps up to kKeptLists lists, each with the
    // key it was recorded for: the skip answers, the passes' record keys (PreparedPass::RecordKey) and the untouched resources'
    // signature. A run whose key one of them has submits that list again; otherwise the least recently used one is recorded
    // again (a cubemap face, a ping-pong step, each has its own). Each pass must be keyed by its skip answer
    // (PreparedPass::KeyedBySkip) or skipped: a skipped pass records nothing, and its answer is in the key. Every list belongs to
    // the run's copy, whose runs follow each other's completion, so each is idle when the copy's next run records or submits it.
    // The thread that commits the run picks the list (ResolveAhead); one thread then records it (RecordResolved). One run at a
    // time: the copy's next run is resolved only after the last one's list was submitted.
    static constexpr size_t kKeptLists = 6;
    struct KeptList {
        std::shared_ptr<FrameCommandAllocation> allocation;
        std::shared_ptr<RecordingRetention> retention;  // what its recording retained, released when it is recorded again
        capture::LogRef log;  // its recording's
        std::vector<uint8_t> skips;
        std::vector<uint64_t> keys;
        uint64_t untouched = 0;
        uint64_t lastUse = 0;
        bool kept = false;      // holds a recording for its key
        bool recorded = false;  // recorded at least once
    };
    bool m_keyedBySkips = false;
    std::vector<uint32_t> m_unkeyedPasses;  // the passes that are not keyed by their skip answer
    // Consecutive passes that name the same skip group (PassSkipGroup), asked once by AskSkips.
    struct SkipGroupRun {
        std::shared_ptr<const PassSkipGroup> group;
        uint32_t first = 0;
        uint32_t count = 0;
    };
    std::vector<SkipGroupRun> m_skipGroupRuns;
    mutable std::vector<KeptList> m_kept;   // [0] is the recording's own allocation and retention
    mutable uint64_t m_keptClock = 0;
    // RecordAhead's list for the next Gather. Pending from ResolveAhead's pick of a list to RecordResolved's end of it.
    enum class AheadState : uint8_t { None, Recorded, Failed, Pending };
    mutable std::atomic<AheadState> m_aheadState{AheadState::None};
    mutable rhi::CommandList m_ahead{};
    // What ResolveAhead picked for RecordResolved: the list (an index into m_kept), whether the run is keyed, the untouched
    // resources. The skips and keys are in the list's KeptList.
    mutable uint32_t m_aheadTarget = 0;
    mutable bool m_aheadKeyed = false;
    // Why ResolveAhead's run records (diagnostics::RecordFrameStats, while it is on).
    mutable diagnostics::RecordMiss m_aheadMiss = diagnostics::RecordMiss::Other;
    mutable const UntouchedResources* m_aheadUntouched = nullptr;
    mutable std::atomic<LateRecordingJob*> m_aheadJob{nullptr};
    bool m_workerRecordable = false;
    mutable std::atomic_bool m_deferredRecorded{false};
    mutable uint64_t m_deferredSignal = 0;  // set by CommitExternal. RecordDeferred commits its passes with it.
    // An inline late batch: the signal of the submission that last held its list (Gather). BASICRHI_LIST_LIFETIME checks it
    // is reached before the list is submitted again or begun (CheckInlineListIdle).
    mutable rhi::TimelineHandle m_lastSignalTimeline{};
    mutable uint64_t m_lastSignalValue = 0;
    // Logs (and with BASICRHI_LIST_LIFETIME=2 ends the process) when the inline list's last submission is not reached.
    void CheckInlineListIdle(const char* a_use) const noexcept;
    // Why a run records rather than submitting a kept list again, and the pass the reason is about (SIZE_MAX: none). Kept: a
    // kept list matches.
    struct InlineMissResult {
        bool kept = false;
        diagnostics::RecordMiss reason = diagnostics::RecordMiss::Other;
        size_t named = SIZE_MAX;
    };
    InlineMissResult InlineMiss(const std::vector<uint8_t>& a_skips, uint64_t a_untouched, bool a_keyed, const std::vector<uint64_t>& a_keys) const;
    // For RecordInline's zone: "<reason> <first pass> +<other passes> [<pass the reason names>]". The reason is kept or one of
    // diagnostics::kRecordMissNames. The text is kept per thread until the next call.
    const std::string& InlineReason(const std::vector<uint8_t>& a_skips, uint64_t a_untouched, bool a_keyed, const std::vector<uint64_t>& a_keys) const;
    // "<first pass> +<other passes>".
    std::string InlineBatchName() const;
};

// One owned recording packet. The binding table transitively owns descriptor
// snapshots and backing versions; pass data owns immutable pipeline references.
// A recording allocation returns its queue-scoped pair only after frame
// ownership proves GPU completion. Member order retires command lists before
// their allocators and bindings.
struct FrameCommandAllocation {
    std::shared_ptr<CommandListPool> pool;
    CommandListPair pair;
    bool closed = false;
    // Call once the list is closed. It gives up the list's allocator claim (CommandListPool's threading rule).
    void Close() noexcept {
        closed = true;
        pair.EndRecording();
    }
    void RecycleAfterCompletion() noexcept {
        if (!pool) return;
        try { pool->RecycleForNextRequest(std::move(pair)); }
        catch (...) { pool->Discard(std::move(pair)); }
        pool.reset();
    }
    ~FrameCommandAllocation() {
        if (!pool) return;
        if (!closed) { pool->Discard(std::move(pair)); return; }
        RecycleAfterCompletion();
    }
};

// Framework service state for one recording job. Workers produce query ranges
// and CPU samples locally. The submission owner publishes them after success.
// A late batch is different. It belongs to an external epoch's pass that is recorded at execution (atCompletion), so
// it is recorded after the submission. Its publication is left to its frame slot's completion
// (IStatisticsService::PublishAtCompletion), once the execution that records it has run on the GPU. The publication
// is dropped when the execution did not record it, because the execution was signalled unexecuted.
struct OwnedRecordingStatistics : std::enable_shared_from_this<OwnedRecordingStatistics> {
    std::shared_ptr<runtime::IStatisticsService> service;
    unsigned frameIndex = 0;
    rhi::QueueKind queueKind = rhi::QueueKind::Graphics;
    bool gpuQueries = true;
    bool atCompletion = false;
    std::atomic<bool> recorded{false};  // a late batch's: set (release) by each recording, taken (acquire) by its publication
    std::vector<int> passIndices;
    std::vector<double> cpuMilliseconds;
    runtime::QueryRecordingContext queries;

    void Publish() {
        if (!atCompletion) return PublishRecorded();
        // Taken by this completion: a kept recording's late batch is recorded, and published, once per execution.
        service->PublishAtCompletion(frameIndex, [self = shared_from_this()] {
            if (self->recorded.exchange(false, std::memory_order_acq_rel)) self->PublishRecorded();
        });
    }

private:
    void PublishRecorded() {
        if (gpuQueries) service->MergePendingResolves(queueKind, frameIndex, queries);
        for (size_t i = 0; i < passIndices.size(); ++i)
            if (passIndices[i] >= 0)
                service->RecordCpuExecuteTime(static_cast<unsigned>(passIndices[i]), cpuMilliseconds.at(i));
    }
};

// A profiler's GPU range around each pass of a list (RenderGraph::SetGpuPassRangeCallbacks), named by the pass.
struct OwnedRecordingGpuRanges {
    std::function<void(rhi::CommandList, rhi::Queue, const char* queueName, const char* passName)> begin;
    std::function<void(rhi::CommandList, rhi::Queue)> end;
    const char* queueName = "Graphics";
};

// A range name for the barriers recorded around a pass ("cs.org.barrier.<where>.<pass>"), interned for the process.
// The pass ranges cover only a pass's own commands. So a profiler sees a list's barrier batches only through these.
inline const char* OwnedRecordingBarrierRangeName(std::string_view where, std::string_view pass) {
    static std::mutex mutex;
    static std::set<std::string, std::less<>> names;
    // Built in a buffer kept per thread and looked up by view: a name seen before allocates nothing.
    thread_local std::string name;
    name.assign("cs.org.barrier.");
    name.append(where);
    if (!pass.empty()) { name.push_back('.'); name.append(pass); }
    std::lock_guard lock(mutex);
    if (const auto found = names.find(std::string_view(name)); found != names.end()) return found->c_str();
    return names.insert(name).first->c_str();
}

// A recording's barriers with those of its skipped passes folded (FoldBarriersOfSkipped), for one set of skip answers and
// untouched backings. Immutable once made: a recording keeps the last one and hands it out shared.
struct FoldedPassBarriers {
    std::vector<uint8_t> skips;
    std::vector<uint64_t> untouched;  // UntouchedResources::keys
    std::vector<PreparedBatchBarriers::BeforePass> before, after;
    size_t removed = 0;
    bool asPlanned = false;  // nothing changed: the recording's own barriers apply
};

// The last folds of a recording's barriers (FoldedBarriersOf), most recent first. Late batches skip the same few patterns run
// after run (a UI or a periodic pass that alternates), so a fold is made again only for a pattern none of them holds.
struct FoldedPassBarriersCache {
    static constexpr size_t kFolds = 4;
    std::mutex mutex;
    std::array<std::shared_ptr<const FoldedPassBarriers>, kFolds> folds;
};

struct OwnedRecordingList {
    OwnedRecordingList() = default;
    OwnedRecordingList(OwnedRecordingList&&) = default;
    OwnedRecordingList& operator=(OwnedRecordingList&&) = default;
    OwnedRecordingList(const OwnedRecordingList&) = delete;
    OwnedRecordingList& operator=(const OwnedRecordingList&) = delete;
    std::shared_ptr<const FrozenExecutionBindings> bindings;
    // Exact selected version, rooted through CPU recording and GPU retirement.
    // Persistent-only packets need no legacy frozen leaf table.
    std::shared_ptr<const persistent::SelectedPublication> publication;
    std::shared_ptr<const std::vector<ExternalDescriptorBindingValue>> externalBindings;
    // Keep invocation lifecycle ownership until CPU recording and batch
    // retirement finish, even if the caller drops its sealed frame handle.
    std::shared_ptr<const RenderFrameSnapshot> frame;
    // Admission-captured defaults for passes using directly-indexed root
    // signatures. Individual passes may rebind a compatible snapshot.
    rhi::DescriptorHeapHandle resourceDescriptorHeap{};
    rhi::DescriptorHeapHandle samplerDescriptorHeap{};
    std::vector<rhi::TextureBarrier> textureBarriers;
    std::vector<rhi::BufferBarrier> bufferBarriers;
    std::vector<rhi::TextureBarrier> acquiredBarriers;  // PreparedBatchBarriers::acquired
    std::vector<PreparedBatchBarriers::BeforePass> barriersBeforePass;
    std::vector<PreparedBatchBarriers::BeforePass> barriersAfterPass;
    // The queue's CompileQueue::orderRenderTargets, for folding the barriers.
    bool orderRenderTargets = false;
    std::vector<PreparedPass> passes;
    std::shared_ptr<OwnedRecordingStatistics> statistics;
    std::shared_ptr<const OwnedRecordingGpuRanges> gpuPassRanges;
    std::shared_ptr<FrameCommandAllocation> allocation = std::make_shared<FrameCommandAllocation>();
    // What the passes' commands name at record time (RecordingContext::Retain): released with the list's lease, after
    // its last submission retires.
    std::shared_ptr<RecordingRetention> retention = std::make_shared<RecordingRetention>();
    // What the list was given, set when it is recorded (capture::ListRecording). Null when it was not logged.
    mutable capture::LogRef log;
    // Copies of what its passes write (capture::ContentsRun). Null for every list but those of the one recording that takes them.
    std::shared_ptr<const capture::ContentsList> contents;
    // The last fold of barriersBeforePass and barriersAfterPass for skipped passes (FoldedBarriersOf).
    std::shared_ptr<FoldedPassBarriersCache> foldedBarriers = std::make_shared<FoldedPassBarriersCache>();
    // What the list's passes declare, for memory write validation (rhi_memcheck.h). Null when it is off.
    std::shared_ptr<const rhi::memcheck::ListAnnotation> memcheck;
    // RecordingContext::Run for the passes of this list.
    RunRef run{};
    // RecordingContext::Tag for the passes of this list: the graph's tags (RenderGraph::RecordingTagSet). Held as long as
    // the list.
    std::shared_ptr<const RecordingTags> tags;
    // RenderGraph::ExternalQueueBoundary: full memory barrier before the first
    // pass / after the last pass of this command list.
    bool externalEntryBarrier = false;
    bool externalExitBarrier = false;
    // Set for an external epoch (RenderGraph::Impl::SetExternalPersistentEpochs). The list is recorded into a secondary list
    // from its pool, or at execution into the host's list (a late batch). The graph never submits it. It has no Tracy
    // GPU zones, because their state is queue-scoped.
    bool external = false;
    // A late batch of an epoch that is not external, under RenderGraph::Impl::SetInlineAtExecution. Its packet records it at
    // submission, on the submitting thread, into a primary list from allocation->pool, and submits that list in the
    // batch's place. It has no Tracy GPU zones: the submitting thread records it while the recording workers may record
    // other lists for the same queue. A replayable packet whose passes are all keyed by their skip answers
    // (PreparedPass::KeyedBySkip) submits its list again, without recording, while the answers are unchanged.
    bool inlineAtExecution = false;
    // The group (CommandListPair::group) of the lists an inline batch keeps for its keys: they live with the recording, so
    // they record apart from the per-frame lists, with the epoch's other kept inline lists (CommandListLifetime::Kept).
    uint64_t keptGroup = 0;
    // Record for resubmission, when every pass of the packet is replayable (PreparedRhiExecutionBatch's replayable
    // packets). The list then has no profiler GPU zones or ranges, because a resubmission would write their queries
    // again. Nothing a list records may name a resource its recording does not own. Its statistics queries, if any, are
    // its own (QueryRecordingContext::owned).
    bool replayable = false;
};

} // namespace org::compiler

// Diagnostic switches for timing runs: they leave out parts of every recording, unsafe for ordinary rendering.
namespace org::diagnostics {

// Diagnostics. While set, recordings skip the descriptor heap bind at the start of a list that holds only latched
// copies. Those copies read no descriptor. Use it only to time the cost of the bind.
inline std::atomic<bool>& DiagnosticSkipListHeapBinds() {
    static std::atomic<bool> skip{false};
    return skip;
}

// Diagnostics. While set, recordings leave out:
// - 1: their full external entry and exit barriers, including the closed execution's,
// - 2: every barrier batch.
// Unsafe. Use it only for timing runs whose lists access nothing.
inline std::atomic<int>& DiagnosticSkipListBarriers() {
    static std::atomic<int> skip{0};
    return skip;
}

// Diagnostics: lists recorded while set have no pass timestamp queries (nor their resets and resolve) and no Tracy GPU zones.
inline std::atomic<bool>& DiagnosticSkipPassQueries() {
    static std::atomic<bool> skip{false};
    return skip;
}

// Diagnostics: lists built while set keep the barriers of the passes their host turned off ahead where the plan put them
// (FoldSkippedPassBarriers is not applied). For A/B timing runs.
inline std::atomic<bool>& DiagnosticKeepSkippedPassBarriers() {
    static std::atomic<bool> keep{false};
    return keep;
}

// Barriers a late batch left out at execution: those of passes that skipped the run (PreparedPass::SkipsAtExecution),
// folded into the next pass that ran (FoldBarriersOfSkipped). A running count; readers take differences.
inline std::atomic<uint64_t>& FoldedAtExecutionBarriers() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Entry barriers (and releases) an execution's submission left out because no running pass touched their resource
// (compiler::UntouchedResources). A running count; readers take differences.
inline std::atomic<uint64_t>& UntouchedEntryBarriers() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Diagnostics (ORG_INLINE_RECORD_TIMING=1): the CPU time of each inline late batch's recording (PreparedRhiExecutionBatch::
// RecordInline: begin, barriers, passes, end) and of each of its passes' Record, logged per batch every 600 recordings.
inline bool InlineRecordTimingEnabled() {
    static const bool enabled = ::org::runtime::SwitchOn("ORG_INLINE_RECORD_TIMING");
    return enabled;
}
// The pass times of the inline recording on this thread, by pass index (RecordOwnedRecordingCommands writes them).
inline std::vector<double>& InlineRecordPassTimes() {
    thread_local std::vector<double> times;
    return times;
}
inline void NoteInlineRecordTiming(const std::string& a_key, std::span<const std::string_view> a_passes, double a_totalMs,
    std::span<const double> a_passMs) {
    struct Entry { double total = 0; std::vector<double> passes; uint32_t count = 0; };
    static std::mutex mutex;
    static std::map<std::string, Entry, std::less<>> entries;
    std::scoped_lock lock(mutex);
    auto& entry = entries[a_key];
    entry.total += a_totalMs;
    entry.passes.resize(a_passMs.size());
    for (size_t i = 0; i < a_passMs.size(); ++i) entry.passes[i] += a_passMs[i];
    if (++entry.count < 600) return;
    std::string passes;
    for (size_t i = 0; i < a_passes.size() && i < entry.passes.size(); ++i)
        passes += (i ? ", " : "") + std::string(a_passes[i]) + " " + std::to_string(entry.passes[i] / entry.count).substr(0, 6);
    spdlog::info("ORG inline record timing over {}: batch of {} passes, mean {:.4f} ms; passes' Record means (ms): {}", entry.count,
        a_passes.size(), entry.total / entry.count, passes);
    entry = {};
}

} // namespace org::diagnostics

namespace org::compiler {

// Folds the barriers of the passes skipped[i] marks into the next pass that runs, writing the result to outBefore and
// outAfter (one batch per pass, as before and after hold them).
// A run of skipped passes does no work, so the transitions it plans on one subresource compose into one: from the state
// before the run to the state after it. They go into the before batch of the next pass that runs, composed with that
// pass's own where they name the same subresource. A run at the end of the list goes into the last pass's after batch.
// A run also ends at a pass whose barriers take over memory from another resource (a discard, or a buffer's first use after the
// memory's previous occupant). The run may hold that occupant's last transition, which has to come first, so it stays ahead in the
// before batch of the run's last skipped pass.
// Acquires (BeforePass::acquires) are not folded: each repeats a release that another batch makes, so it stays at its pass.
// A composed transition between equal states is dropped, unless it orders two writes. Each backing ends in the state the plan
// gives it, so the ledger's commits stay true.
// False, with the outputs unspecified, when a skipped pass's barrier transfers ownership, or when two barriers of one batch
// would name overlapping but different ranges of a resource (barriers of one batch are unordered against each other): the
// caller keeps the barriers as they are (DropUntouchedBarriers still applies). removed gets the barriers the fold took out.
// untouched: resources no running pass of the execution touches. Their barriers are left out, not composed: they stay in
// the state the execution found them in, and the ledger keeps that state (UntouchedResources).
// orderRenderTargets: the queue's (CompileQueue::orderRenderTargets).
inline bool FoldBarriersOfSkipped(const std::vector<PreparedBatchBarriers::BeforePass>& before,
    const std::vector<PreparedBatchBarriers::BeforePass>& after, const std::vector<uint8_t>& skipped,
    std::vector<PreparedBatchBarriers::BeforePass>& outBefore, std::vector<PreparedBatchBarriers::BeforePass>& outAfter, size_t& removed,
    const UntouchedResources* untouched = nullptr, bool orderRenderTargets = false) {
    removed = 0;
    if (untouched && untouched->Empty()) untouched = nullptr;
    const size_t count = skipped.size();
    if (!count || before.size() != count || after.size() != count) return false;
    const auto sameHandle = [](rhi::ResourceHandle a, rhi::ResourceHandle b) { return a.index == b.index && a.generation == b.generation; };
    const auto sameRange = [](const rhi::TextureSubresourceRange& a, const rhi::TextureSubresourceRange& b) {
        return a.baseMip == b.baseMip && a.mipCount == b.mipCount && a.baseLayer == b.baseLayer && a.layerCount == b.layerCount
            && a.basePlane == b.basePlane && a.planeCount == b.planeCount;
    };
    const auto overlaps = [](uint32_t a, uint32_t an, uint32_t b, uint32_t bn) {
        const uint64_t ae = an == ~0u ? ~0ull : uint64_t{a} + an, be = bn == ~0u ? ~0ull : uint64_t{b} + bn;
        return a < be && b < ae;
    };
    const auto rangesOverlap = [&](const rhi::TextureSubresourceRange& a, const rhi::TextureSubresourceRange& b) {
        return overlaps(a.baseMip, a.mipCount, b.baseMip, b.mipCount) && overlaps(a.baseLayer, a.layerCount, b.baseLayer, b.layerCount)
            && overlaps(a.basePlane, a.planeCount, b.basePlane, b.planeCount);
    };
    const auto transfers = [](const auto& barrier) {
        return barrier.queueOwnership != rhi::QueueOwnership::None
            || barrier.externalOwnership != std::remove_cvref_t<decltype(barrier)>::ExternalOwnership::None;
    };
    using Batch = PreparedBatchBarriers::BeforePass;
    // Folds a_barriers into a_into, in order. False when one cannot be folded.
    const auto fold = [&](Batch& into, const Batch& barriers) {
        for (const auto& barrier : barriers.textures) {
            if (untouched && untouched->Holds(barrier.texture)) continue;
            bool placed = false;
            for (auto& held : into.textures) {
                if (!sameHandle(held.texture, barrier.texture)) continue;
                if (sameRange(held.range, barrier.range) && !transfers(held) && !transfers(barrier)) {
                    held.afterSync = barrier.afterSync;
                    held.afterAccess = barrier.afterAccess;
                    held.afterLayout = barrier.afterLayout;
                    placed = true;
                    break;
                }
                if (rangesOverlap(held.range, barrier.range)) return false;
            }
            if (!placed) into.textures.push_back(barrier);
        }
        for (const auto& barrier : barriers.buffers) {
            if (untouched && untouched->Holds(barrier.buffer)) continue;
            bool placed = false;
            for (auto& held : into.buffers) {
                if (!sameHandle(held.buffer, barrier.buffer)) continue;
                if (held.offset == barrier.offset && held.size == barrier.size && !transfers(held) && !transfers(barrier)) {
                    held.afterSync = barrier.afterSync;
                    held.afterAccess = barrier.afterAccess;
                    placed = true;
                    break;
                }
                const uint64_t heldEnd = held.size == ~0ull ? ~0ull : held.offset + held.size;
                const uint64_t end = barrier.size == ~0ull ? ~0ull : barrier.offset + barrier.size;
                if (held.offset < end && barrier.offset < heldEnd) return false;
            }
            if (!placed) into.buffers.push_back(barrier);
        }
        return true;
    };
    // The outputs keep their batches' storage, and the pending run is a per-thread buffer: a caller that reuses its outputs
    // allocates nothing once they have grown.
    const auto clear = [](Batch& batch) {
        batch.textures.clear();
        batch.buffers.clear();
    };
    const auto copyAcquires = [&](Batch& into, const Batch& from) {
        into.acquires.assign(from.acquires.begin(), from.acquires.end());
        if (untouched) std::erase_if(into.acquires, [&](const rhi::TextureBarrier& b) { return untouched->Holds(b.texture); });
    };
    const auto copy = [&](Batch& into, const Batch& from) {
        into.textures.assign(from.textures.begin(), from.textures.end());
        into.buffers.assign(from.buffers.begin(), from.buffers.end());
        if (untouched) {
            std::erase_if(into.textures, [&](const rhi::TextureBarrier& b) { return untouched->Holds(b.texture); });
            std::erase_if(into.buffers, [&](const rhi::BufferBarrier& b) { return untouched->Holds(b.buffer); });
        }
    };
    outBefore.resize(count);
    outAfter.resize(count);
    for (size_t i = 0; i < count; ++i) {
        clear(outBefore[i]);
        clear(outAfter[i]);
        copyAcquires(outBefore[i], before[i]);
        outAfter[i].acquires.clear();
    }
    const auto takesOverMemory = [](const Batch& batch) {
        return std::ranges::any_of(batch.textures, [](const rhi::TextureBarrier& b) { return b.discard || b.beforeLayout == rhi::ResourceLayout::Undefined; })
            || std::ranges::any_of(batch.buffers, [&](const rhi::BufferBarrier& b) {
                return b.queueOwnership == rhi::QueueOwnership::None && b.externalOwnership == rhi::BufferBarrier::ExternalOwnership::None
                    && b.beforeAccess == rhi::ResourceAccessType::Common;
            });
    };
    thread_local Batch pending;
    clear(pending);
    for (size_t i = 0; i < count; ++i) {
        // A run is pending only after a skipped pass, whose own batch is empty so far.
        if ((!pending.textures.empty() || !pending.buffers.empty()) && takesOverMemory(before[i])) {
            copy(outBefore[i - 1], pending);
            clear(pending);
        }
        if (skipped[i]) {
            if (!fold(pending, before[i]) || !fold(pending, after[i])) return false;
            continue;
        }
        if (!fold(pending, before[i])) return false;
        copy(outBefore[i], pending);
        clear(pending);
        copy(outAfter[i], after[i]);
    }
    // The list ends in skipped passes: the last one's after batch holds the run.
    if (!pending.textures.empty() || !pending.buffers.empty()) copy(outAfter[count - 1], pending);
    // A composed transition between equal states orders nothing but writes.
    const auto drop = [&](Batch& batch) {
        std::erase_if(batch.textures, [&](const rhi::TextureBarrier& b) {
            return !transfers(b) && b.beforeLayout == b.afterLayout && !org::NeedsWholeBufferBarrier(b.beforeAccess, b.afterAccess, b.beforeSync, b.afterSync)
                && !org::RepeatedWriteNeedsBarrier(b.afterAccess, orderRenderTargets);
        });
        std::erase_if(batch.buffers, [&](const rhi::BufferBarrier& b) {
            return !transfers(b) && !org::NeedsWholeBufferBarrier(b.beforeAccess, b.afterAccess, b.beforeSync, b.afterSync)
                && !org::RepeatedWriteNeedsBarrier(b.afterAccess, false);
        });
    };
    size_t was = 0, now = 0;
    for (size_t i = 0; i < count; ++i) {
        was += before[i].acquires.size() + before[i].textures.size() + before[i].buffers.size() + after[i].textures.size() + after[i].buffers.size();
        drop(outBefore[i]);
        drop(outAfter[i]);
        now += outBefore[i].acquires.size() + outBefore[i].textures.size() + outBefore[i].buffers.size() + outAfter[i].textures.size() + outAfter[i].buffers.size();
    }
    removed = was > now ? was - now : 0;
    return true;
}

// Leaves out every barrier on a resource no running pass touches (UntouchedResources). Returns the barriers removed.
inline size_t DropUntouchedBarriers(std::vector<PreparedBatchBarriers::BeforePass>& batches, const UntouchedResources& untouched) {
    if (untouched.Empty()) return 0;
    size_t removed = 0;
    for (auto& batch : batches) {
        removed += std::erase_if(batch.acquires, [&](const rhi::TextureBarrier& b) { return untouched.Holds(b.texture); });
        removed += std::erase_if(batch.textures, [&](const rhi::TextureBarrier& b) { return untouched.Holds(b.texture); });
        removed += std::erase_if(batch.buffers, [&](const rhi::BufferBarrier& b) { return untouched.Holds(b.buffer); });
    }
    return removed;
}

// Folds the barriers of the passes its host turned off ahead (PreparedPass::SkippedAhead) into the next pass that runs
// (FoldBarriersOfSkipped). ahead: the resources every use of which in the execution was skipped ahead. Their barriers go
// (UntouchedResources), even where the rest cannot be folded. Returns the barriers removed.
inline size_t FoldSkippedPassBarriers(OwnedRecordingList& recording, const UntouchedResources* ahead = nullptr) {
    const size_t count = recording.passes.size();
    if (!count || recording.barriersBeforePass.size() != count || recording.barriersAfterPass.size() != count) return 0;
    if (ahead && ahead->Empty()) ahead = nullptr;
    if (std::none_of(recording.passes.begin(), recording.passes.end(), [](const PreparedPass& p) { return p.SkippedAhead(); })) return 0;
    std::vector<uint8_t> skipped(count);
    for (size_t i = 0; i < count; ++i) skipped[i] = recording.passes[i].SkippedAhead() ? 1 : 0;
    std::vector<PreparedBatchBarriers::BeforePass> before, after;
    size_t removed = 0;
    if (!FoldBarriersOfSkipped(recording.barriersBeforePass, recording.barriersAfterPass, skipped, before, after, removed, ahead,
            recording.orderRenderTargets)) {
        if (!ahead) return 0;
        return DropUntouchedBarriers(recording.barriersBeforePass, *ahead) + DropUntouchedBarriers(recording.barriersAfterPass, *ahead);
    }
    recording.barriersBeforePass = std::move(before);
    recording.barriersAfterPass = std::move(after);
    return removed;
}

// The recording's barriers with those of the passes skips marks folded into the next pass that runs, and those on untouched
// resources left out (FoldBarriersOfSkipped; where that cannot fold, DropUntouchedBarriers alone). The recording's barriers
// are fixed once it is built, so the result is kept and made again only when skips or the untouched backings change.
inline std::shared_ptr<const FoldedPassBarriers> FoldedBarriersOf(const OwnedRecordingList& recording, const std::vector<uint8_t>& skips,
    const UntouchedResources* untouched) {
    if (untouched && untouched->Empty()) untouched = nullptr;
    const std::span<const uint64_t> keys = untouched ? std::span<const uint64_t>(untouched->keys) : std::span<const uint64_t>{};
    auto& cache = *recording.foldedBarriers;
    {
        std::scoped_lock lock(cache.mutex);
        for (size_t i = 0; i < cache.folds.size() && cache.folds[i]; ++i) {
            const auto& fold = cache.folds[i];
            if (fold->skips != skips || !std::ranges::equal(fold->untouched, keys)) continue;
            std::rotate(cache.folds.begin(), cache.folds.begin() + static_cast<ptrdiff_t>(i), cache.folds.begin() + static_cast<ptrdiff_t>(i) + 1);
            return cache.folds.front();
        }
    }
    auto folded = std::make_shared<FoldedPassBarriers>();
    folded->skips = skips;
    folded->untouched.assign(keys.begin(), keys.end());
    if (!FoldBarriersOfSkipped(recording.barriersBeforePass, recording.barriersAfterPass, skips, folded->before, folded->after,
            folded->removed, untouched, recording.orderRenderTargets)) {
        if (untouched) {
            // Not folded: the barriers stay where the plan put them, but those on the untouched resources go all the same.
            folded->before = recording.barriersBeforePass;
            folded->after = recording.barriersAfterPass;
            folded->removed = DropUntouchedBarriers(folded->before, *untouched) + DropUntouchedBarriers(folded->after, *untouched);
        } else {
            folded->before.clear();
            folded->after.clear();
            folded->removed = 0;
            folded->asPlanned = true;
        }
    }
    std::scoped_lock lock(cache.mutex);
    std::rotate(cache.folds.begin(), cache.folds.end() - 1, cache.folds.end());
    cache.folds.front() = folded;
    return folded;
}

// ahead: the resources every use of which in the execution is skipped ahead (FindUntouched over the passes' SkippedAhead). The
// list leaves out their barriers, and every execution of it must leave them unmoved (FrameAdmission::unmoved).
inline OwnedRecordingList BuildPersistentRecordingList(std::shared_ptr<const RenderFrameSnapshot> sealed, uint32_t batch,
    const UntouchedResources* ahead = nullptr) {
    if (!sealed) throw std::invalid_argument("Missing persistent frame seal");
    const auto& frame = *sealed;
    if (!frame.publication || !frame.barrierPlan
        || frame.layout != frame.publication->executable->executionLayout)
        throw std::invalid_argument("Recording list requires an exact persistent frame seal");
    const auto& graph = *frame.publication->executable->graph;
    const auto& compiled = graph.batches.at(batch);
    const auto& barriers = frame.barrierPlan->batches.at(batch);
    OwnedRecordingList result;
    result.frame = std::move(sealed);
    result.publication = frame.publication;
    result.textureBarriers = barriers.textures;
    result.bufferBarriers = barriers.buffers;
    result.acquiredBarriers = barriers.acquired;
    result.barriersBeforePass = barriers.beforePass;
    result.barriersAfterPass = barriers.afterPass;
    const auto& queues = graph.structure->queues;
    result.orderRenderTargets = compiled.queue < queues.size() && queues[compiled.queue].orderRenderTargets;
    for (auto pass : compiled.passes) {
        const auto& invocation = frame.passes.at(graph.structure->passes.at(pass).preparedPassIndex);
        if (!invocation || invocation.IsConsumed() || !invocation.IsWorkerSafe())
            throw std::invalid_argument("Persistent recording list requires fresh worker-safe invocations");
        result.passes.push_back(invocation);
    }
#if ORG_ENABLE_MEMCHECK
    if (rhi::memcheck::Active()) result.memcheck = org::memcheck::AnnotateBatch(*result.frame, batch);
#endif
    if (!diagnostics::DiagnosticKeepSkippedPassBarriers().load(std::memory_order_relaxed)) {
        const auto folded = FoldSkippedPassBarriers(result, ahead);
        if (folded) basic_telemetry::AddCounter("ORG.Execution.FoldedSkippedBarriers", static_cast<int64_t>(folded));
    }
    return result;
}

// The recording context of one owned recording, on `list`: its bindings (legacy, persistent, or both) and frame slot.
inline RecordingContext MakeOwnedRecordingContext(rhi::CommandList list, const OwnedRecordingList& recording) {
    auto context = recording.bindings
        ? RecordingContext(list, recording.bindings, recording.externalBindings)
        : RecordingContext::FromPersistentBindings(list, recording.publication);
    if (recording.bindings && recording.publication)
        context = context.WithPersistentBindings(recording.publication);
    context.SetRun(recording.run);
    context.SetTags(recording.tags);
    context.SetRetention(recording.retention);
    context.SetDescriptorHeaps(recording.resourceDescriptorHeap, recording.samplerDescriptorHeap);
    return context;
}

// Records one owned recording's commands into the context's list:
// - its heaps,
// - its entry, per-pass and exit barriers,
// - its passes,
// - the resolve of its queries.
// It does not begin or end the list. RecordPreparedRhiExecutionBatch does that for its own lists. A late batch of an
// external epoch records into the host's list (PreparedRhiExecutionBatch::RecordDeferred), and the host ends it.
// a_again records a replayable recording's passes again (PreparedPass::RecordAgain). This is for a late batch of a
// kept recording. a_atExecution: a late batch, recorded after its run's commit, whose passes may skip the run
// (PreparedPass::SkipsAtExecution). Returns the passes recorded, not counting the skipped ones.
// a_skips: with a_atExecution, the passes' answers, asked by the submission already (empty: asked here). a_untouched: with
// a_atExecution, the resources no running pass of the execution touches; their barriers are left out (UntouchedResources).
inline size_t RecordOwnedRecordingCommands(RecordingContext& context, const OwnedRecordingList& recording, rhi::Queue queue, bool replayable,
    bool a_again = false, bool a_atExecution = false, std::span<const uint8_t> a_skips = {}, const UntouchedResources* a_untouched = nullptr,
    bool a_keptList = true) {
    struct TracyGpuZoneScope {
        rhi::CommandList& commands;
        bool open = false;
        TracyGpuZoneScope(rhi::CommandList& commandList, const rhi::Queue& queue, const char* name)
            : commands(commandList) {
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.TracyBegin");
            const auto result = commands.BeginTracyGpuZone(queue, name);
            open = result == rhi::Result::Ok;
            if (open) basic_telemetry::AddCounter("ORG.TracyGpuZones.BeginAccepted");
            else if (result != rhi::Result::Unsupported)
                basic_telemetry::AddCounter("ORG.TracyGpuZones.BeginFailures");
        }
        TracyGpuZoneScope(const TracyGpuZoneScope&) = delete;
        TracyGpuZoneScope& operator=(const TracyGpuZoneScope&) = delete;
        ~TracyGpuZoneScope() { Close(); }
        void Close() noexcept {
            if (!open) return;
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.TracyEnd");
            commands.EndTracyGpuZone();
            open = false;
        }
    };
    size_t recordedPasses = 0;
    capture::ListRecording log(context.Commands().GetHandle(), recording.run, a_atExecution ? a_keptList : replayable);
#if ORG_ENABLE_MEMCHECK
    const auto* const memcheck = recording.memcheck ? rhi::memcheck::Active() : nullptr;
    if (memcheck) memcheck->annotate(context.Commands(), recording.memcheck);
#endif
    auto* statistics = recording.statistics.get();
    if (statistics) statistics->cpuMilliseconds.resize(recording.passes.size());
    const bool skipQueries = diagnostics::DiagnosticSkipPassQueries().load(std::memory_order_relaxed);
    if (skipQueries && statistics) statistics->gpuQueries = false;
    // The diagnostic skips it only for lists of copies alone (the latched copies'), which read no descriptor.
    const auto copiesOnly = [&] {
        return std::all_of(recording.passes.begin(), recording.passes.end(),
            [](const PreparedPass& p) { return p.DebugName().ends_with("latched-copies"); });
    };
    if (recording.resourceDescriptorHeap.valid() && !(diagnostics::DiagnosticSkipListHeapBinds().load(std::memory_order_relaxed) && copiesOnly())) {
        context.Commands().SetDescriptorHeaps(recording.resourceDescriptorHeap,
            recording.samplerDescriptorHeap.valid()
                ? std::optional<rhi::DescriptorHeapHandle>{recording.samplerDescriptorHeap}
                : std::nullopt);
    }
    const auto* barrierRanges = recording.gpuPassRanges.get();
    const auto firstPass = recording.passes.empty() ? std::string_view{} : std::string_view(recording.passes.front().DebugName());
    // A kept recording's own queries (OwnedTimestampQueries) time its barrier batches too, under the profiler's range names.
    auto* const ownedQueries = statistics && statistics->gpuQueries && statistics->queries.owned ? &statistics->queries : nullptr;
    // BasicRHI's command census (rhi::census) labels the list with its first pass.
    if (rhi::census::Enabled()) rhi::census::SetLabel(firstPass.empty() ? "<unnamed>" : std::string(firstPass).c_str());
    // List mode: one range for the whole list, from before its entry barriers to after its exit barrier (the resolve).
    if (ownedQueries && ownedQueries->owned->listOnly) {
        thread_local std::string listName;
        listName.assign("list: ").append(firstPass.empty() ? std::string_view("<unnamed>") : firstPass);
        // With BasicRHI's submission trace on, the name carries the list's handle, so a reader can match the range to its submission.
        if (rhi::submittrace::Enabled()) {
            const auto handle = context.Commands().GetHandle();
            listName.append(" #").append(std::to_string(uint64_t{handle.index} | (uint64_t{handle.generation} << 32)));
        }
        statistics->service->BeginListRangeQuery(listName, context.Commands(), *ownedQueries);
    }
    const int skipBarriers = diagnostics::DiagnosticSkipListBarriers().load(std::memory_order_relaxed);
    const auto recordBarriers = [&](const char* where, std::string_view pass, const rhi::BarrierBatch& barriers) {
        if (skipBarriers >= 2 || (skipBarriers == 1 && barriers.globals.size != 0))
            return;
        const char* name = barrierRanges || ownedQueries ? OwnedRecordingBarrierRangeName(where, pass) : nullptr;
        if (barrierRanges) barrierRanges->begin(context.Commands(), queue, barrierRanges->queueName, name);
        if (ownedQueries) statistics->service->BeginRangeQuery(name, context.Commands(), *ownedQueries);
        context.Commands().Barriers(barriers);
        if (ownedQueries) statistics->service->EndRangeQuery(context.Commands(), *ownedQueries);
        if (barrierRanges) barrierRanges->end(context.Commands(), queue);
    };
    if (recording.externalEntryBarrier) {
        auto full = rhi::FullMemoryBarrier();
        rhi::BarrierBatch barriers{};
        barriers.globals = {&full, 1u};
        recordBarriers("external-entry", firstPass, barriers);
    }
    if (!recording.textureBarriers.empty() || !recording.bufferBarriers.empty()) {
        rhi::BarrierBatch barriers{};
        barriers.textures = {recording.textureBarriers.data(), static_cast<uint32_t>(recording.textureBarriers.size())};
        barriers.buffers = {recording.bufferBarriers.data(), static_cast<uint32_t>(recording.bufferBarriers.size())};
        recordBarriers("entry", firstPass, barriers);
    }
    if (!recording.acquiredBarriers.empty()) {
        rhi::BarrierBatch barriers{};
        barriers.textures = {recording.acquiredBarriers.data(), static_cast<uint32_t>(recording.acquiredBarriers.size())};
        recordBarriers("entry", firstPass, barriers);
    }
    // A late batch asks each pass first whether it skips this run. The barriers of the passes that skip fold into the next
    // pass that runs, as a list built with passes skipped ahead does (FoldSkippedPassBarriers): a pass with nothing to do
    // costs no barrier batch of its own. Every backing still ends in the state the plan gives it.
    // The skip answers are kept per thread, so a late batch allocates nothing for them once they have grown. A recording
    // recorded inside another one's pass on the same thread (none does today) takes its own. The fold is kept by the
    // recording (FoldedBarriersOf).
    struct FoldScratch {
        std::vector<uint8_t> skips;
        bool busy = false;
    };
    thread_local FoldScratch kept;
    FoldScratch own;
    FoldScratch& scratch = kept.busy ? own : kept;
    scratch.busy = true;
    struct Release {
        FoldScratch& scratch;
        ~Release() { scratch.busy = false; }
    } release{scratch};
    auto& skips = scratch.skips;
    std::shared_ptr<const FoldedPassBarriers> folded;
    skips.clear();
    const auto* beforeBatches = &recording.barriersBeforePass;
    const auto* afterBatches = &recording.barriersAfterPass;
    if (a_atExecution) {
        bool late = false;
        if (a_skips.size() == recording.passes.size()) {
            skips.assign(a_skips.begin(), a_skips.end());
            for (size_t i = 0; i < recording.passes.size(); ++i) late = late || (skips[i] && !recording.passes[i].SkippedAhead());
        } else {
            skips.assign(recording.passes.size(), 0);
            for (size_t i = 0; i < recording.passes.size(); ++i) {
                const auto& pass = recording.passes[i];
                const bool ahead = pass.SkippedAhead();
                skips[i] = static_cast<uint8_t>(ahead || (a_again ? pass.SkipsAgain(context) : pass.SkipsAtExecution(context)));
                late = late || (skips[i] && !ahead);
            }
        }
        const bool keep = diagnostics::DiagnosticKeepSkippedPassBarriers().load(std::memory_order_relaxed);
        const bool untouched = a_untouched && !a_untouched->Empty();
        if ((late || untouched) && !keep) {
            folded = FoldedBarriersOf(recording, skips, a_untouched);
            if (!folded->asPlanned) {
                beforeBatches = &folded->before;
                afterBatches = &folded->after;
            }
            if (folded->removed) diagnostics::FoldedAtExecutionBarriers().fetch_add(folded->removed, std::memory_order_relaxed);
        }
    }
    const auto recordAcquires = [&](const PreparedBatchBarriers::BeforePass& batch, const char* where, std::string_view pass) {
        if (batch.acquires.empty()) return;
        rhi::BarrierBatch barriers{};
        barriers.textures = {batch.acquires.data(), static_cast<uint32_t>(batch.acquires.size())};
        recordBarriers(where, pass, barriers);
    };
    const auto recordPassBarriers = [&](const std::vector<PreparedBatchBarriers::BeforePass>& all, size_t passIndex, const char* where,
        std::string_view pass) {
        if (all.empty()) return;
        const auto& batch = all[passIndex];
        recordAcquires(batch, where, pass);
        if (batch.textures.empty() && batch.buffers.empty()) return;
        rhi::BarrierBatch barriers{};
        barriers.textures = {batch.textures.data(), static_cast<uint32_t>(batch.textures.size())};
        barriers.buffers = {batch.buffers.data(), static_cast<uint32_t>(batch.buffers.size())};
        recordBarriers(where, pass, barriers);
    };
    for (size_t passIndex = 0; passIndex < recording.passes.size(); ++passIndex) {
        // Recorded at execution, a pass with nothing to do this run (PreparedPass::SkipsAtExecution) records only its barriers:
        // the states the admission planned still change. No label, timestamps or GPU zone for it. A kept recording's pass
        // recorded again asks the same for its new run (SkipsAgain).
        // A pass its host turned off for this execution (PreparedPass::SkippedAhead) is skipped the same way, recorded ahead or not.
        const auto& pass = recording.passes[passIndex];
        if (a_atExecution ? skips[passIndex] != 0 : pass.SkippedAhead()) {
            // No zone: most passes of a late batch skip (every UI instance is declared), and a zone each would cost more than the pass.
            // The name is read only for the barrier ranges: it is in the pass's storage, a cache miss per skipped pass otherwise.
            const auto passLabel = barrierRanges || ownedQueries ? pass.DebugName() : std::string_view{};
#if ORG_ENABLE_MEMCHECK
            if (memcheck) memcheck->passBegin(context.Commands(), static_cast<uint32_t>(passIndex), true);
#endif
            if (log.Log()) log.Log()->SkipPass(static_cast<uint32_t>(passIndex));
            if (recording.contents) recording.contents->Skip(static_cast<uint32_t>(passIndex));
            recordPassBarriers(*beforeBatches, passIndex, "before", passLabel);
            if (!a_again) pass.RecordNothing();
            recordPassBarriers(*afterBatches, passIndex, "after", passLabel);
            if (log.Log()) log.Log()->FinishPass();
#if ORG_ENABLE_MEMCHECK
            if (memcheck) memcheck->passEnd(context.Commands(), static_cast<uint32_t>(passIndex));
#endif
            continue;
        }
        BT_ZONE_SCOPE("ORG.Execution.RecordOwned.Pass");
        ++recordedPasses;
        // A capture tool's region for the pass (PIX / VK_EXT_debug_utils), opened before the pass's entry
        // barriers so that a wait on the previous pass's output shows up inside the pass that needed it.
        // The legacy recorder labels its passes; without this, persistent graphs recorded none at all.
        const auto passLabel = recording.passes[passIndex].DebugName();
        BT_ZONE_TEXT(passLabel.data(), passLabel.size());
        rhi::debug::Scope captureScope(context.Commands(), rhi::colors::Mint, passLabel.empty() ? "<unnamed>" : passLabel.data());
        if (log.Log()) log.Log()->BeginPass(static_cast<uint32_t>(passIndex));
#if ORG_ENABLE_MEMCHECK
        if (memcheck) memcheck->passBegin(context.Commands(), static_cast<uint32_t>(passIndex), false);
#endif
        if (!beforeBatches->empty()) {
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.BeforeBarriers");
            const auto& before = (*beforeBatches)[passIndex];
            recordAcquires(before, "before", passLabel);
            if (!before.textures.empty() || !before.buffers.empty()) {
                rhi::BarrierBatch barriers{};
                barriers.textures = {before.textures.data(), static_cast<uint32_t>(before.textures.size())};
                barriers.buffers = {before.buffers.data(), static_cast<uint32_t>(before.buffers.size())};
                recordBarriers("before", passLabel, barriers);
            }
        }
        if (recording.contents) recording.contents->RecordInputs(context.Commands(), static_cast<uint32_t>(passIndex));
        const int statisticsIndex = statistics ? statistics->passIndices[passIndex] : -1;
        const auto debugName = recording.passes[passIndex].DebugName();
        // Copy batches are recorded concurrently and already have explicit
        // CPU/statistics attribution. Injecting a Tracy timestamp pair and
        // ResolveQueryData for every tiny copy pass makes the profiler's
        // queue-wide query/readback state another concurrent writer. DX12
        // can report that earlier instrumentation error only when a later
        // command list closes, obscuring the actual pass. Keep GPU zones on
        // graphics/compute queues and leave copy lists instrumentation-free.
        const bool allowTracyGpuZone = !replayable && !skipQueries && !recording.external && !recording.inlineAtExecution && (!statistics ||
            statistics->queueKind != rhi::QueueKind::Copy);
        TracyGpuZoneScope tracyGpuZone(context.Commands(), queue,
            allowTracyGpuZone
                ? (debugName.empty() ? "<unnamed>" : debugName.data())
                : nullptr);
        if (statisticsIndex >= 0 && statistics->gpuQueries)
            statistics->service->BeginQuery(static_cast<unsigned>(statisticsIndex), statistics->frameIndex,
                queue, context.Commands(), statistics->queries);
        const auto cpuStart = statisticsIndex >= 0 ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        // A replayable list carries its ranges too. The callbacks push a range only while a capture is armed. A host
        // that keeps lists across frames records them again when a capture arms and when it ends. So no range outlives
        // its session.
        const auto* ranges = recording.gpuPassRanges.get();
        if (ranges) ranges->begin(context.Commands(), queue, ranges->queueName, debugName.empty() ? "<unnamed>" : debugName.data());
        {
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.Record");
            BT_ZONE_TEXT(passLabel.data(), passLabel.size());
            // The pass may time parts of itself (BeginRecordingSubRange) under its own range, with the recording's queries.
            // ...and profile them under the profiler's ranges.
            runtime::RecordingRanges subRanges{ ownedQueries ? statistics->service.get() : nullptr, ownedQueries, &context.Commands() };
            if (ranges) {
                subRanges.gpuRangeBegin = &ranges->begin;
                subRanges.gpuRangeEnd = &ranges->end;
                subRanges.queue = queue;
                subRanges.queueName = ranges->queueName;
                subRanges.passName = debugName.empty() ? "<unnamed>" : debugName.data();
            }
            runtime::RecordingRangeScope subRangeScope(ownedQueries || ranges ? &subRanges : nullptr);
            const bool timed = recording.inlineAtExecution && diagnostics::InlineRecordTimingEnabled();
            const auto timedStart = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const PassNotes::Scope notes(context.Commands(), passLabel, a_atExecution, a_keptList);
            if (a_again) recording.passes[passIndex].RecordAgain(context);
            else recording.passes[passIndex].Record(context);
            if (timed) {
                auto& times = diagnostics::InlineRecordPassTimes();
                if (times.size() < recording.passes.size()) times.resize(recording.passes.size());
                times[passIndex] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - timedStart).count();
            }
        }
        if (ranges) ranges->end(context.Commands(), queue);
        if (statisticsIndex >= 0) {
            statistics->cpuMilliseconds[passIndex] = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - cpuStart).count();
            if (statistics->gpuQueries)
                statistics->service->EndQuery(static_cast<unsigned>(statisticsIndex), statistics->frameIndex,
                    queue, context.Commands(), statistics->queries);
        }
        // Before the after-barriers: every resource is in the state the pass leaves it in, and an aliased one still owns its memory.
        if (recording.contents) recording.contents->Record(context.Commands(), static_cast<uint32_t>(passIndex));
        if (!afterBatches->empty()) {
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.AfterBarriers");
            const auto& after = (*afterBatches)[passIndex];
            if (!after.textures.empty() || !after.buffers.empty()) {
                rhi::BarrierBatch barriers{};
                barriers.textures = {after.textures.data(), static_cast<uint32_t>(after.textures.size())};
                barriers.buffers = {after.buffers.data(), static_cast<uint32_t>(after.buffers.size())};
                recordBarriers("after", passLabel, barriers);
            }
        }
        if (log.Log()) log.Log()->FinishPass();
#if ORG_ENABLE_MEMCHECK
        if (memcheck) memcheck->passEnd(context.Commands(), static_cast<uint32_t>(passIndex));
#endif
        tracyGpuZone.Close();
    }
    if (recording.externalExitBarrier) {
        auto full = rhi::FullMemoryBarrier();
        rhi::BarrierBatch barriers{};
        barriers.globals = {&full, 1u};
        recordBarriers("external-exit", firstPass, barriers);
    }
    // After the exit barrier, so a kept recording's own queries time it too.
    if (statistics && statistics->gpuQueries)
        statistics->service->ResolveQueries(statistics->frameIndex, queue, context.Commands(), statistics->queries);
    recording.log = log.Finish();
    return recordedPasses;
}

inline PreparedRhiExecutionBatch::PreparedRhiExecutionBatch(uint32_t queueSlot, rhi::Queue queue, OwnedRecordingList deferred,
    std::vector<PreparedTimelineBinding> timelines, std::shared_ptr<const void> lease)
    : m_queueSlot(queueSlot), m_queue(queue), m_timelines(std::move(timelines)), m_lease(std::move(lease)),
      m_deferred(std::make_shared<OwnedRecordingList>(std::move(deferred))) {
    if (!m_queue || !m_lease || m_deferred->passes.empty())
        throw std::invalid_argument("Incomplete deferred RHI packet");
    m_inline = m_deferred->inlineAtExecution;
    if (m_inline && (!m_deferred->allocation || !m_deferred->allocation->pool || m_deferred->allocation->pool->Secondary()))
        throw std::invalid_argument("An inline late batch needs a pool of primary command lists");
    // A kept recording's late batch, whose passes are replayable. Every execution that takes the recording records it.
    // There are no effects to commit.
    m_replayable = m_deferred->replayable
        && std::all_of(m_deferred->passes.begin(), m_deferred->passes.end(), [](const PreparedPass& pass) { return pass.IsReplayable(); });
    if (!m_replayable) m_submissionEffects = m_deferred->passes;
    // Only on a stable run, whose latch regions are pinned: a pass keyed by its skips may record a latch region's address.
    m_keyedBySkips = m_inline && m_replayable && m_deferred->run.Stable();
    m_workerRecordable = m_inline
        && std::all_of(m_deferred->passes.begin(), m_deferred->passes.end(), [](const PreparedPass& pass) { return pass.RecordsOnWorker(); });
    for (uint32_t pass = 0; pass < m_deferred->passes.size(); ++pass) {
        if (!m_deferred->passes[pass].KeyedBySkip()) m_unkeyedPasses.push_back(pass);
        auto group = m_deferred->passes[pass].SkipGroup();
        if (!group) continue;
        if (!m_skipGroupRuns.empty() && m_skipGroupRuns.back().group == group && m_skipGroupRuns.back().first + m_skipGroupRuns.back().count == pass)
            ++m_skipGroupRuns.back().count;
        else
            m_skipGroupRuns.push_back({std::move(group), pass, 1});
    }
}

inline void PreparedRhiExecutionBatch::AskSkips(std::vector<uint8_t>& a_out) const {
    a_out.clear();
    if (!m_deferred) return;
    const auto context = RecordingContext::ForSkipQuestions(m_deferred->run);
    const bool again = m_deferredRecorded.load(std::memory_order_relaxed);
    const auto& passes = m_deferred->passes;
    a_out.resize(passes.size());
    const auto ask = [&](uint32_t a_first, uint32_t a_end) {
        for (uint32_t i = a_first; i < a_end; ++i) {
            const auto& pass = passes[i];
            a_out[i] = static_cast<uint8_t>(pass.SkippedAhead() || (again ? pass.SkipsAgain(context) : pass.SkipsAtExecution(context)));
        }
    };
    // A group that skips answers for its members, which are not asked.
    uint32_t next = 0;
    for (const auto& run : m_skipGroupRuns) {
        ask(next, run.first);
        if (run.group->Skips(m_deferred->run))
            std::fill_n(a_out.begin() + run.first, run.count, uint8_t{1});
        else
            ask(run.first, run.first + run.count);
        next = run.first + run.count;
    }
    ask(next, static_cast<uint32_t>(passes.size()));
}

inline size_t PreparedRhiExecutionBatch::RecordDeferredCommands(rhi::CommandList a_list, std::span<const uint8_t> a_skips,
    const UntouchedResources* a_untouched, bool a_keptList) const {
    const bool again = m_deferredRecorded.exchange(true);
    if (again && !m_replayable) throw std::logic_error("A deferred packet is recorded once, unless it is replayable");
    // A kept recording's own queries start over in each list that records it. The last execution's queries were read
    // at its completion.
    if (auto* statistics = m_deferred->statistics.get(); again && statistics && statistics->queries.owned) {
        auto& owned = *statistics->queries.owned;
        owned.entries.clear();
        owned.open.clear();
        owned.resolved = false;
        owned.overflow = 0;
    }
    auto context = MakeOwnedRecordingContext(a_list, *m_deferred);
    const size_t recorded = RecordOwnedRecordingCommands(context, *m_deferred, m_queue, false, again, true, a_skips, a_untouched, a_keptList);
    // Its queries are in a_list now. Its frame slot's completion publishes them (OwnedRecordingStatistics::atCompletion).
    if (m_deferred->statistics) m_deferred->statistics->recorded.store(true, std::memory_order_release);
    return recorded;
}

inline void PreparedRhiExecutionBatch::RecordDeferred(rhi::CommandList a_list) const {
    if (!m_deferred) throw std::logic_error("Not a deferred packet");
    if (m_inline) throw std::logic_error("An inline late batch is recorded by its own submission");
    // Recorded again, the batch runs on a copy whose last run is done, so what that recording retained goes, as RecordInline does.
    if (m_deferredRecorded.load(std::memory_order_relaxed) && m_deferred->retention) m_deferred->retention->Release();
    RecordDeferredCommands(a_list);
    if (!m_replayable && !CommitEffectsSubmitted(m_deferredSignal)) throw std::logic_error("A deferred packet's passes could not be committed as submitted");
}

inline void PreparedRhiExecutionBatch::AddRecordGates(const std::shared_ptr<LateRecordingJob>& a_job) const {
    if (!m_deferred) return;
    const auto context = RecordingContext::ForSkipQuestions(m_deferred->run);
    for (const auto& pass : m_deferred->passes) {
        if (pass.SkippedAhead() || !pass.HasRecordGate()) continue;
        a_job->AddGate();
        pass.WhenRecordable(context, [a_job] { a_job->OpenGate(); });
    }
}

inline std::string PreparedRhiExecutionBatch::InlineFallbackText(std::string_view a_what) const {
    std::string text(a_what);
    if (!m_deferred || m_deferred->passes.empty()) return text;
    text.append(" (first pass ").append(m_deferred->passes.front().DebugName()).append(")");
    for (const auto& pass : m_deferred->passes)
        if (!pass.RecordsOnWorker()) {
            text.append("; not on workers: ").append(pass.DebugName());
            break;
        }
    return text;
}

inline rhi::CommandList PreparedRhiExecutionBatch::RecordInline(std::span<const uint8_t> a_skips, const UntouchedResources* a_untouched) const noexcept {
    if (ResolveAhead(a_skips, a_untouched)) RecordResolved();
    m_aheadState.store(AheadState::None, std::memory_order_relaxed);
    return std::exchange(m_ahead, rhi::CommandList{});
}

inline bool PreparedRhiExecutionBatch::ResolveAhead(std::span<const uint8_t> a_skips, const UntouchedResources* a_untouched) const noexcept {
    BT_ZONE_SCOPE("ORG.Execution.ResolveInline");
    // The packet's last recording is done: its run's copy is committed again only after its last submission completed, and
    // that submission waited for the recording (Gather).
    if (m_aheadState.load(std::memory_order_acquire) == AheadState::Pending) {
        basic_telemetry::AddCounter("ORG.Execution.ResolvedWhilePending");
        AwaitAhead();
    }
    // A job of an earlier run that never reached Gather (an abandoned ticket) is done; this run names its own, if any.
    m_aheadJob.store(nullptr, std::memory_order_relaxed);
    m_ahead = {};
    m_aheadUntouched = a_untouched;
    try {
        // A batch keyed by its passes' skip answers: a list recorded for the same key is submitted again as it is. Its last
        // submission is done (see m_kept), and nothing else in it depends on the run.
        // The answers are asked before the passes are recorded: SkipsAtExecution only before a pass's first recording,
        // SkipsAgain after it.
        // The answers the caller asked, or asked here once. A kept list also depends on the untouched resources, whose
        // barriers it leaves out.
        thread_local std::vector<uint8_t> skips;
        skips.assign(a_skips.begin(), a_skips.end());
        if (skips.size() != m_deferred->passes.size()) AskSkips(skips);
        for (auto* observer : PassNotes::Observers())
            if (observer->WantsRuns())
                for (size_t i = 0; i < skips.size(); ++i)
                    if (!skips[i]) observer->Ran(m_deferred->passes[i].DebugName());
        const uint64_t untouched = a_untouched ? a_untouched->signature : 0;
        // Keyed this run: keeping is on (ORG_INLINE_KEEP) and every pass not keyed by its answer is skipped.
        const bool keyed = m_keyedBySkips && diagnostics::InlineKeepEnabled() && std::ranges::all_of(m_unkeyedPasses, [&](uint32_t pass) { return skips[pass] != 0; });
        thread_local std::vector<uint64_t> keys;
        keys.clear();
        if (keyed) {
            const auto context = RecordingContext::ForSkipQuestions(m_deferred->run);
            keys.reserve(m_deferred->passes.size());
            for (const auto& pass : m_deferred->passes) keys.push_back(pass.RecordKey(context));
        }
        if (m_kept.empty()) m_kept.push_back({m_deferred->allocation, m_deferred->retention});
        // For the profiler: the zone's text names the batch and why its list is kept or recorded.
        if (BT_TRACY_CONNECTED()) {
            const auto& why = InlineReason(skips, untouched, keyed, keys);
            BT_ZONE_TEXT(why.data(), why.size());
        }
        const bool stats = diagnostics::RecordFrameStats::Enabled();
        if (stats) diagnostics::RecordFrameStats::Add(diagnostics::RecordFrameStats::Counter::Resolved);
        const auto usable = [](const KeptList& a_kept) {
            const auto& allocation = *a_kept.allocation;
            return a_kept.kept && allocation.closed && allocation.pool && allocation.pair.list;
        };
        if (keyed) {
            for (auto& kept : m_kept) {
                if (!usable(kept) || kept.skips != skips || kept.untouched != untouched || kept.keys != keys) continue;
                CheckInlineListIdle("kept list submitted again");
                kept.lastUse = ++m_keptClock;
                // The list resolves its own queries again at this submission, so its frame slot's completion publishes them
                // (OwnedRecordingStatistics::atCompletion), as after a recording. A keyed batch is replayable, so its queries
                // are its own or there are none.
                if (auto* statistics = m_deferred->statistics.get(); statistics && statistics->queries.owned)
                    statistics->recorded.store(true, std::memory_order_release);
                m_ahead = kept.allocation->pair.list.Get();
                m_deferred->log = kept.log;
                m_aheadState.store(AheadState::Recorded, std::memory_order_release);
                if (stats) diagnostics::RecordFrameStats::Add(diagnostics::RecordFrameStats::Counter::Kept);
                return false;
            }
        }
        // Why no kept list matched, asked before the target list's answers and keys are replaced.
        if (stats) {
            const auto miss = InlineMiss(skips, untouched, keyed, keys);
            m_aheadMiss = miss.kept ? diagnostics::RecordMiss::Other : miss.reason;
            diagnostics::RecordFrameStats::Miss(m_aheadMiss);
        }
        // The list to record: an unkeyed run records into the recording's own list. A keyed one takes a list no key holds, then a
        // new one while there are fewer than kKeptLists (each with its own allocation and retention), then the least recently used.
        // A recording that keeps its own statistics queries keeps one list: a list kept for another key would resolve into the
        // query layout of the last recording.
        const bool ownQueries = m_deferred->statistics && m_deferred->statistics->queries.owned;
        KeptList* target = &m_kept.front();
        if (keyed && !ownQueries) {
            target = nullptr;
            for (auto& kept : m_kept) if (!kept.kept) { target = &kept; break; }
            if (!target && m_kept.size() < kKeptLists) {
                auto allocation = std::make_shared<FrameCommandAllocation>();
                allocation->pool = m_kept.front().allocation->pool;
                target = &m_kept.emplace_back(KeptList{std::move(allocation), std::make_shared<RecordingRetention>()});
            }
            if (!target) target = &*std::ranges::min_element(m_kept, {}, &KeptList::lastUse);
        }
        CheckInlineListIdle(target->kept ? "kept list recorded again" : "list recorded again");
        // The list holds no recording for a key until RecordResolved ends it. The run's answers and keys go with it, for the
        // recording and, once it is kept, for the next run's match.
        target->kept = false;
        target->skips = skips;
        target->keys = keys;
        target->untouched = untouched;
        target->lastUse = ++m_keptClock;
        m_aheadTarget = static_cast<uint32_t>(target - m_kept.data());
        m_aheadKeyed = keyed;
        m_aheadState.store(AheadState::Pending, std::memory_order_release);
        return true;
    } catch (...) {
        basic_telemetry::AddCounter("ORG.Execution.InlineRecordingFailures");
        m_aheadState.store(AheadState::Failed, std::memory_order_release);
        return false;
    }
}

inline void PreparedRhiExecutionBatch::RecordResolved() const noexcept {
    BT_ZONE_SCOPE("ORG.Execution.RecordInline");
    const bool timed = diagnostics::InlineRecordTimingEnabled();
    const auto timedStart = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (timed) diagnostics::InlineRecordPassTimes().assign(m_deferred->passes.size(), 0.0);
    struct TimedReport {
        bool timed;
        std::chrono::steady_clock::time_point start;
        const OwnedRecordingList& deferred;
        ~TimedReport() {
            if (!timed) return;
            std::string key;
            std::vector<std::string_view> names;
            for (const auto& pass : deferred.passes) {
                names.push_back(pass.DebugName());
                key.append(pass.DebugName()).push_back('|');
            }
            diagnostics::NoteInlineRecordTiming(key, names,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                diagnostics::InlineRecordPassTimes());
        }
    } timedReport{timed, timedStart, *m_deferred};
    const bool stats = diagnostics::RecordFrameStats::Enabled();
    const auto statsStart = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    size_t recordedPasses = 0;
    const auto finish = [&](rhi::CommandList a_list) {
        if (stats) {
            const auto us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - statsStart).count());
            diagnostics::RecordFrameStats::Recorded(recordedPasses, us, [&] {
                return InlineBatchName() + " (" + diagnostics::kRecordMissNames[static_cast<size_t>(m_aheadMiss)] + ")";
            });
        }
        m_ahead = a_list;
        m_aheadState.store(a_list ? AheadState::Recorded : AheadState::Failed, std::memory_order_release);
        m_aheadState.notify_all();
    };
    try {
        auto* target = &m_kept.at(m_aheadTarget);
        const bool keyed = m_aheadKeyed;
        auto& allocation = *target->allocation;
        // A new list at the first submission. A replayable packet records again at each one, into one of its lists: that list's last
        // submission is done by then (a list is never pending twice; GraphHost submits a kept recording's copy only once that copy's
        // last run completed), so Begin resets it.
        // A list kept for its key is submitted again for many frames: a kept list (CommandListLifetime). A list recorded at
        // each submission is a per-frame one.
        allocation.pair.lifetime = keyed && m_deferred->keptGroup ? CommandListLifetime::Kept : CommandListLifetime::Frame;
        allocation.pair.group = allocation.pair.lifetime == CommandListLifetime::Kept ? m_deferred->keptGroup : 0;
        allocation.pool->Begin(allocation.pair);
        allocation.closed = false;
        // Recorded before: the list's last submission is done (above), so what that recording retained is no longer named
        // by pending work. It goes now; the new recording retains its own, through the recording's retention.
        if (target->recorded && target->retention) target->retention->Release();
        m_deferred->retention = target->retention;
        auto list = allocation.pair.list.Get();
        recordedPasses = RecordDeferredCommands(list, target->skips, m_aheadUntouched, keyed);
        target->recorded = true;
        target->log = m_deferred->log;
        const auto closed = [&] {
            BT_ZONE_SCOPE("ORG.Execution.RecordInline.End");
            return list.EndChecked();
        }();
        if (closed != rhi::Result::Ok) {
            basic_telemetry::AddCounter("ORG.Execution.RecordingCloseFailures");
            finish({});
            return;
        }
        allocation.Close();
        target->kept = keyed;
        finish(list);
    } catch (...) {
        basic_telemetry::AddCounter("ORG.Execution.InlineRecordingFailures");
        finish({});
    }
}

inline PreparedRhiExecutionBatch::InlineMissResult PreparedRhiExecutionBatch::InlineMiss(const std::vector<uint8_t>& a_skips, uint64_t a_untouched,
    bool a_keyed, const std::vector<uint64_t>& a_keys) const {
    using diagnostics::RecordMiss;
    InlineMissResult out;
    const auto firstDifferent = [](const auto& a, const auto& b) {
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) if (a[i] != b[i]) return i;
        return SIZE_MAX;
    };
    // A keyed run that no kept list matches is named against the most recently used kept list.
    const KeptList* recent = nullptr;
    bool matched = false;
    for (const auto& kept : m_kept) {
        if (!kept.kept || !kept.allocation->closed || !kept.allocation->pair.list) continue;
        matched = matched || (kept.skips == a_skips && kept.untouched == a_untouched && kept.keys == a_keys);
        if (!recent || kept.lastUse > recent->lastUse) recent = &kept;
    }
    if (!m_replayable) out.reason = RecordMiss::NotReplayable;
    else if (!m_deferred->run.Stable()) out.reason = RecordMiss::UnstableRun;
    else if (!a_keyed && !diagnostics::InlineKeepEnabled()) out.reason = RecordMiss::KeepOff;
    else if (!a_keyed) {
        out.reason = RecordMiss::UnkeyedPassRuns;
        for (const auto pass : m_unkeyedPasses) if (!a_skips[pass]) { out.named = pass; break; }
    } else if (matched) out.kept = true;
    else if (!recent) out.reason = m_deferredRecorded.load(std::memory_order_relaxed) ? RecordMiss::WasUnkeyed : RecordMiss::First;
    else if (a_skips != recent->skips) {
        out.reason = RecordMiss::SkipsChanged;
        out.named = firstDifferent(a_skips, recent->skips);
    } else if (a_untouched != recent->untouched) out.reason = RecordMiss::UntouchedChanged;
    else if (a_keys != recent->keys) {
        out.reason = RecordMiss::KeyChanged;
        out.named = firstDifferent(a_keys, recent->keys);
    }
    return out;
}

inline std::string PreparedRhiExecutionBatch::InlineBatchName() const {
    const auto& passes = m_deferred->passes;
    std::string text(passes.front().DebugName());
    if (passes.size() > 1) text.append(" +").append(std::to_string(passes.size() - 1));
    return text;
}

inline const std::string& PreparedRhiExecutionBatch::InlineReason(const std::vector<uint8_t>& a_skips, uint64_t a_untouched, bool a_keyed,
    const std::vector<uint64_t>& a_keys) const {
    const auto& passes = m_deferred->passes;
    const auto miss = InlineMiss(a_skips, a_untouched, a_keyed, a_keys);
    thread_local std::string text;
    text.assign(miss.kept ? "kept" : diagnostics::kRecordMissNames[static_cast<size_t>(miss.reason)]).push_back(' ');
    text.append(InlineBatchName());
    if (miss.named < passes.size()) text.append(" [").append(passes[miss.named].DebugName()).push_back(']');
    return text;
}

inline void PreparedRhiExecutionBatch::NoteLists(rhi::CommandList recorded, uint32_t batch) const {
    const auto note = [batch](rhi::CommandListHandle list, const OwnedRecordingList& recording) {
        capture::NoteList({list, recording.log, "passes", batch, capture::PassNames(recording.passes)});
    };
    if (m_inline) note(recorded.GetHandle(), *m_deferred);
    else if (m_recordings)
        for (size_t i = 0; i < m_lists.size() && i < m_recordings->size(); ++i) note(m_lists[i].GetHandle(), (*m_recordings)[i]);
}

inline int OrgListLifetimeMode() noexcept {
    static const int mode = [] {
        const char* value = std::getenv("BASICRHI_LIST_LIFETIME");
        return value ? std::atoi(value) : 0;
    }();
    return mode;
}

inline void PreparedRhiExecutionBatch::CheckInlineListIdle(const char* a_use) const noexcept {
    if (OrgListLifetimeMode() <= 0 || !m_lastSignalValue || !m_lastSignalTimeline.valid()) return;
    try {
        // Shows the check ran: the first kept list submitted again, then every 2^k-th.
        if (std::string_view(a_use) == "kept list submitted again") {
            static std::atomic<uint64_t> resubmits{0};
            const uint64_t r = resubmits.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((r & (r - 1)) == 0 && (r == 1 || r >= 1024))
                spdlog::info("ORG list lifetime: kept inline lists submitted again {} times (checked)", r);
        }
        // The queue's progress timeline names the device; the batch's signal timeline is read through it.
        auto timeline = m_queue.Progress().timeline;
        if (!timeline) return;
        rhi::Timeline signal{m_lastSignalTimeline};
        signal.impl = timeline.impl;
        signal.vt = timeline.vt;
        const uint64_t completed = signal.GetCompletedValue();
        if (completed >= m_lastSignalValue) return;
        static std::atomic<uint64_t> count{0};
        const uint64_t n = count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 256 || (n & (n - 1)) == 0) {
            std::string passes;
            for (size_t i = 0; i < m_deferred->passes.size() && i < 8; ++i)
                passes += (i ? ", '" : "'") + std::string(m_deferred->passes[i].DebugName()) + "'";
            spdlog::critical("ORG list lifetime #{}: inline late batch {} before its last submission's signal was reached: "
                             "timeline {} signal {} completed {}; run stable {}; passes: {}",
                n, a_use, m_lastSignalTimeline.index, m_lastSignalValue, completed, m_deferred->run.Stable(), passes);
            spdlog::default_logger()->flush();
        }
        if (OrgListLifetimeMode() >= 2) {
            spdlog::critical("ORG list lifetime: BASICRHI_LIST_LIFETIME=2 ends the process");
            spdlog::default_logger()->flush();
            std::abort();
        }
    } catch (...) {
    }
}

inline void PreparedRhiExecutionBatch::RetireInlineList() const noexcept {
    auto& allocation = *m_deferred->allocation;
    // A list left open by a failed recording is discarded with the packet instead.
    if (allocation.closed) allocation.RecycleAfterCompletion();
}

// Called only after admission freezes bindings and barriers. It may run on a
// recording worker; no declaration/Setup callbacks or live registries are used.
// The runtime owner must own the queue/device and supplied timeline objects.
inline std::shared_ptr<const PreparedRhiExecutionBatch> RecordPreparedRhiExecutionBatch(
    uint32_t queueSlot, rhi::Queue queue, std::vector<OwnedRecordingList> recordings,
    std::vector<PreparedTimelineBinding> timelines, std::shared_ptr<const void> runtimeOwner) {
    BT_ZONE_SCOPE("ORG.Execution.RecordOwnedBatch");
    if (!runtimeOwner || recordings.empty()) throw std::invalid_argument("Missing recording ownership");
    struct Ownership {
        std::shared_ptr<const void> runtime;
        std::vector<OwnedRecordingList> recordings;
    };
    // Validate all packets before consuming any pass. Empty legacy preparation
    // must be selected into a synchronous route by the preparation owner.
    {
    BT_ZONE_SCOPE("ORG.Execution.RecordOwned.Validate");
    for (const auto& recording : recordings) {
        if ((!recording.bindings && !recording.publication) || !recording.allocation || !recording.allocation->pair.list
            || recording.passes.empty())
            throw std::invalid_argument("Incomplete owned recording packet");
        if (!recording.allocation->pair.list.Get().SupportsCheckedEnd())
            throw std::invalid_argument("Backend lacks checked command list close");
        if (!recording.barriersBeforePass.empty()
            && recording.barriersBeforePass.size() != recording.passes.size())
            throw std::invalid_argument("Prepared pass/barrier count mismatch");
        if (!recording.barriersAfterPass.empty()
            && recording.barriersAfterPass.size() != recording.passes.size())
            throw std::invalid_argument("Prepared post-pass/barrier count mismatch");
        if (recording.statistics && (!recording.statistics->service
            || recording.statistics->passIndices.size() != recording.passes.size()))
            throw std::invalid_argument("Prepared pass/statistics count mismatch");
        for (const auto& pass : recording.passes)
            if (!pass || pass.IsConsumed()) throw std::invalid_argument("Missing or consumed pass in owned recording batch");
    }
    }
    bool replayable = true;
    for (const auto& recording : recordings) {
        replayable &= recording.replayable;
        for (const auto& pass : recording.passes) replayable &= pass.IsReplayable();
    }
    auto ownership = std::make_shared<Ownership>(Ownership{std::move(runtimeOwner), std::move(recordings)});
    // A pool's list is begun here, on the recording thread, unless its acquirer began it already. Begin may trade the list
    // for another idle one, so the list handles are read only after it.
    // This thread records the batch's lists one after another, so each pool's lists share one allocator claim: one
    // command pool for the batch instead of one per list.
    {
        std::vector<std::pair<CommandListPool*, std::vector<CommandListPair*>>> groups;
        for (const auto& recording : ownership->recordings) {
            auto& allocation = *recording.allocation;
            if (!allocation.pool || allocation.pair.Recording()) continue;
            auto group = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == allocation.pool.get(); });
            if (group == groups.end()) group = groups.insert(groups.end(), { allocation.pool.get(), {} });
            group->second.push_back(&allocation.pair);
        }
        for (auto& [pool, pairs] : groups) pool->BeginGroup(pairs);
    }
    std::vector<rhi::CommandList> lists;
    std::vector<PreparedPass> submissionEffects;
    std::vector<std::shared_ptr<FrameCommandAllocation>> allocations;
    lists.reserve(ownership->recordings.size());
    allocations.reserve(ownership->recordings.size());
    for (const auto& recording : ownership->recordings) {
        BT_ZONE_SCOPE("ORG.Execution.RecordOwned.PacketEntries");
        lists.push_back(recording.allocation->pair.list.Get());
        allocations.push_back(recording.allocation);
        if (!replayable) submissionEffects.insert(submissionEffects.end(), recording.passes.begin(), recording.passes.end());
    }
    auto packet = std::make_shared<PreparedRhiExecutionBatch>(queueSlot, queue,
        std::move(lists), std::move(timelines), ownership, std::move(submissionEffects),
        [allocations = std::move(allocations)]() mutable {
            for (const auto& allocation : allocations) allocation->RecycleAfterCompletion();
            allocations.clear();
        }, replayable);
    packet->m_recordings = &ownership->recordings;
    for (const auto& recording : ownership->recordings) {
        BT_ZONE_SCOPE("ORG.Execution.RecordOwned.List");
        auto list = recording.allocation->pair.list.Get();
        // A list from a secondary pool (an external epoch's) is handed out recycled but not begun. Begin it here, for
        // work outside any pass.
        if (recording.allocation->pool && recording.allocation->pool->Secondary()) {
            rhi::SecondaryInheritance outside{};
            outside.insideRendering = false;
            outside.debugName = "ORG external epoch";
            // The host's command buffers run it, and a replayable one runs again in later ones. Without simultaneous use a
            // driver may chain a secondary into the buffer that executes it (AMD patches its end to jump back there): a later
            // execution or recording then breaks the host's commands that follow the earlier one.
            outside.simultaneousUse = true;
            if (list.BeginSecondary(outside) != rhi::Result::Ok)
                throw std::runtime_error("Owned secondary command list could not begin");
        }
        auto context = MakeOwnedRecordingContext(list, recording);
        RecordOwnedRecordingCommands(context, recording, queue, replayable);
        const auto closeResult = [&] {
            BT_ZONE_SCOPE("ORG.Execution.RecordOwned.EndChecked");
            return context.Commands().EndChecked();
        }();
        if (closeResult != rhi::Result::Ok) {
            basic_telemetry::AddCounter("ORG.Execution.RecordingCloseFailures");
            std::string names;
            for (const auto& pass : recording.passes) {
                if (!names.empty()) names += ", ";
                names += pass.DebugName();
            }
            size_t beforeTextures = 0, beforeBuffers = 0, afterTextures = 0, afterBuffers = 0;
            for (const auto& barriers : recording.barriersBeforePass) {
                beforeTextures += barriers.acquires.size() + barriers.textures.size();
                beforeBuffers += barriers.buffers.size();
            }
            for (const auto& barriers : recording.barriersAfterPass) {
                afterTextures += barriers.textures.size();
                afterBuffers += barriers.buffers.size();
            }
            throw std::runtime_error("Owned command list close failed before submission: queueSlot="
                + std::to_string(queueSlot) + " entryTextures=" + std::to_string(recording.textureBarriers.size())
                + " entryBuffers=" + std::to_string(recording.bufferBarriers.size())
                + " beforeTextures=" + std::to_string(beforeTextures)
                + " beforeBuffers=" + std::to_string(beforeBuffers)
                + " afterTextures=" + std::to_string(afterTextures)
                + " afterBuffers=" + std::to_string(afterBuffers) + " passes=" + names);
        }
        recording.allocation->Close();
    }
    return packet;
}

} // namespace org::compiler
