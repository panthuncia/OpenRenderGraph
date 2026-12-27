#include "Render/RenderGraph/ExecutionState.h"
#include "Render/BufferBarrierHelpers.h"
#include <rhi_helpers.h>

#include <algorithm>
#include <unordered_map>
#include <stdexcept>
#include <BasicTelemetry/Tracy.h>
#include <BasicTelemetry/Telemetry.h>

namespace {
// Whether a texture barrier changes anything: the layout, the access, the scope or the owner. Unordered access still orders writes
// (NeedsWholeBufferBarrier). Other writes in one state are the caller's to check (RepeatedWriteNeedsBarrier).
bool NeedsTextureBarrier(const rhi::TextureBarrier& barrier) noexcept {
    return barrier.queueOwnership != rhi::QueueOwnership::None || barrier.beforeLayout != barrier.afterLayout
        || org::NeedsWholeBufferBarrier(barrier.beforeAccess, barrier.afterAccess, barrier.beforeSync, barrier.afterSync);
}

// An access that writes the resource.
bool Writes(rhi::ResourceAccessType access) noexcept {
    using A = rhi::ResourceAccessType;
    constexpr uint64_t writes = uint64_t{A::RenderTarget} | A::UnorderedAccess | A::DepthReadWrite | A::CopyDest
        | A::RaytracingAccelerationStructureWrite | A::DepthStencilClear | A::RenderTargetClear | A::UnorderedAccessClear;
    return (static_cast<uint64_t>(access) & writes) != 0;
}

// An execution's entry barrier from the state an earlier execution left. Between identical states it still orders a write
// after the earlier one: two render passes on one target, or two copies into one buffer, are not ordered by queue order alone.
// Separate queue submissions hid this on some drivers; one submission of several executions does not.
bool NeedsEntryTextureBarrier(const rhi::TextureBarrier& barrier) noexcept {
    return NeedsTextureBarrier(barrier) || Writes(barrier.beforeAccess) || Writes(barrier.afterAccess);
}

// Schedule queue slots map to QueueKind the same way submission does
// (RenderGraph.cpp: 0 graphics, 1 compute, otherwise copy).
rhi::QueueKind OwnershipPeerForQueue(uint32_t queue) noexcept {
    return queue == 0 ? rhi::QueueKind::Graphics
        : queue == 1 ? rhi::QueueKind::Compute : rhi::QueueKind::Copy;
}
}

namespace org::compiler {

namespace {
bool PointCompleted(ExecutionTimelinePoint point, const std::map<uint64_t, uint64_t>& completed) {
    if (!point.timeline && !point.value) return true;
    const auto found = completed.find(point.timeline);
    return found != completed.end() && found->second >= point.value;
}
}
bool BackingAccessAdmissionLedger::RetireCompleted(rhi::ResourceHandle resource,
    const std::map<uint64_t, uint64_t>& completed) {
    const auto key = (uint64_t{resource.generation} << 32) | resource.index;
    const auto* grid = m_accesses.Find(key);
    if (!grid) return true;
    for (const auto& cell : grid->cells) {
        for (const auto& writer : cell.writers) if (!PointCompleted(PointOf(writer), completed)) return false;
        for (const auto& reader : cell.readers) if (!PointCompleted(PointOf(reader), completed)) return false;
    }
    m_accesses.Erase(key);
    ++m_changes;
    return true;
}
void BackingAccessAdmissionLedger::CollectAccesses(rhi::ResourceHandle resource, std::vector<ExecutionTimelinePoint>& out) const {
    const auto* grid = m_accesses.Find((uint64_t{resource.generation} << 32) | resource.index);
    if (!grid) return;
    const auto note = [&](const AccessRef& ref) {
        const auto point = PointOf(ref);
        if (!point.timeline) return;
        const auto found = std::ranges::find(out, point.timeline, &ExecutionTimelinePoint::timeline);
        if (found == out.end()) out.push_back(point);
        else found->value = (std::max)(found->value, point.value);
    };
    for (const auto& cell : grid->cells) {
        for (const auto& writer : cell.writers) note(writer);
        for (const auto& reader : cell.readers) note(reader);
    }
}
bool AliasAccessAdmissionLedger::RetireCompleted(const AliasHeapGeneration* heap,
    const std::weak_ptr<const AliasHeapGeneration>& owner, const std::map<uint64_t, uint64_t>& completed) {
    const auto found = m_heaps.find(heap);
    if (found == m_heaps.end()) return true;
    const auto recorded = m_heapOwners.find(heap);
    if (recorded == m_heapOwners.end() || !owner.expired()
        || owner.owner_before(recorded->second) || recorded->second.owner_before(owner)) return false;
    for (const auto& occupant : found->second.occupants)
        for (auto point : occupant.accesses) if (!PointCompleted(point, completed)) return false;
    for (const auto& [key, slot] : found->second.occupantByHandle) m_heapOf.erase(key);
    m_heaps.erase(found);
    m_heapOwners.erase(heap);
    return true;
}
void AliasAccessAdmissionLedger::Retire(rhi::ResourceHandle resource) {
    const auto key = (uint64_t{resource.generation} << 32) | resource.index;
    const auto placed = m_heapOf.find(key);
    if (placed == m_heapOf.end()) return;
    const auto found = m_heaps.find(placed->second);
    m_heapOf.erase(placed);
    if (found == m_heaps.end()) return;
    auto& heap = found->second;
    const auto entry = heap.occupantByHandle.find(key);
    if (entry == heap.occupantByHandle.end()) return;
    const auto slot = entry->second;
    heap.occupantByHandle.erase(entry);
    const auto gone = std::move(heap.occupants[slot]);
    if (slot + 1 != heap.occupants.size()) {
        heap.occupants[slot] = std::move(heap.occupants.back());
        const auto moved = heap.occupants[slot].handle;
        heap.occupantByHandle[(uint64_t{moved.generation} << 32) | moved.index] = slot;
    }
    heap.occupants.pop_back();
    if (heap.occupants.empty()) {
        m_heapOwners.erase(found->first);
        m_heaps.erase(found);
        return;
    }
    for (auto& occupant : heap.occupants)
        for (auto& range : occupant.ranges)
            for (const auto& over : gone.ranges)
                if (over.sequence > range.sequence && (std::max)(over.begin, range.begin) < (std::min)(over.end, range.end))
                    range.overwritten = true;
}
void BackingAccessAdmissionLedger::Retire(rhi::ResourceHandle resource) {
    m_accesses.Retire((uint64_t{resource.generation} << 32) | resource.index);
}
namespace {
uint64_t Key(rhi::ResourceHandle handle) {
    if (!handle.valid()) throw std::invalid_argument("Invalid prepared backing handle");
    return (uint64_t{handle.generation} << 32) | handle.index;
}
bool SameHandle(rhi::ResourceHandle lhs, rhi::ResourceHandle rhs) {
    return lhs.index == rhs.index && lhs.generation == rhs.generation;
}
size_t CellIndex(const CompileResourceShape& shape, uint32_t mip, uint32_t slice) {
    return size_t{slice} * shape.mips + mip;
}
void Visit(const CompileResourceShape& shape, CompileRange range, auto&& fn) {
    if (!range.mips || !range.slices || range.mip + range.mips > shape.mips
        || range.slice + range.slices > shape.slices)
        throw std::invalid_argument("Invalid prepared backing state range");
    for (uint32_t slice = range.slice; slice < range.slice + range.slices; ++slice)
        for (uint32_t mip = range.mip; mip < range.mip + range.mips; ++mip)
            fn(mip, slice);
}

// A state grid's fingerprint is the XOR of its cells' hashes, so a commit updates it for the cells it changes alone.
uint64_t MixBits(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}
uint64_t CellHash(size_t cell, const CompileResourceState& state, uint32_t queue) {
    uint64_t hash = MixBits(cell * 0x9E3779B97F4A7C15ull + state.access);
    hash = MixBits(hash ^ state.layout);
    hash = MixBits(hash ^ state.sync);
    return MixBits(hash ^ ((uint64_t{state.write} << 32) | queue));
}
template<class Grid>
uint64_t Fingerprint(const Grid& grid) {
    uint64_t hash = 0;
    for (size_t cell = 0; cell < grid.cells.size(); ++cell) hash ^= CellHash(cell, grid.cells[cell], grid.queues[cell]);
    return hash;
}

std::span<const PreparedBackingState> ValidatePreparedBackings(
    const GraphCompileStructure& structure, std::span<const PreparedBackingState> resources) {
    if (resources.size() != structure.resourceIDs.size())
        throw std::invalid_argument("Incomplete prepared backing input");
    for (size_t i = 0; i < resources.size(); ++i) {
        const std::string_view expectedKey = structure.resourceKeys.empty()
            ? std::string_view{} : std::string_view{structure.resourceKeys[i]};
        if (resources[i].graphResourceID != structure.resourceIDs[i]
            || resources[i].graphResourceKey != expectedKey)
            throw std::invalid_argument("Prepared backings are not in compiler resource order");
    }
    return resources;
}
}

void ValidatePreparedBackingOrder(const GraphCompileStructure& structure, std::span<const PreparedBackingState> backings) {
    (void)ValidatePreparedBackings(structure, backings);
}

PreparedExecutionBarrierPlan BackingStateAdmissionLedger::Prepare(
    const Schedule& graph, std::span<const PreparedBackingState> initial,
    std::span<const rhi::ResourceHandle> invalidated, bool entryOnly, bool validated, uint64_t backingSet,
    bool externalHome) const {
    BT_ZONE_SCOPE("ORG.Execution.ResolveBackingStates");
    if (!graph.structure || !graph.states.complete || initial.size() != graph.structure->resourceIDs.size())
        throw std::invalid_argument("Incomplete symbolic state admission input");
    const auto ordered = validated ? initial : ValidatePreparedBackings(*graph.structure, initial);
    // Each resource's grid, by its compiler index: found once for the backings' set.
    auto& resolved = m_states.Resolve(initial, backingSet);
    const auto gridOf = [&](uint32_t resource) -> const StateGrid* {
        if (resource >= resolved.size()) return nullptr;
        if (!resolved[resource] && ordered[resource].resource.valid()) resolved[resource] = const_cast<StateGrid*>(m_states.Find(Key(ordered[resource].resource)));
        return resolved[resource];
    };
    PreparedExecutionBarrierPlan result;
    result.batches.resize(graph.batches.size());
    if (graph.batchByPass.size() != graph.structure->passes.size()
        || graph.positionByPass.size() != graph.structure->passes.size()
        || graph.barrierPositionByPass.size() != graph.structure->passes.size()
        || graph.barrierCapacityByPass.size() != graph.structure->passes.size()
        || graph.reusesMemoryByPass.size() != graph.structure->passes.size()
        || graph.stateDeltaCapacityByBatch.size() != graph.batches.size()
        || graph.stateSeedCapacityByBatch.size() != graph.batches.size())
        throw std::invalid_argument("Compiled graph has no execution placement index");
    for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
        result.batches[batch].beforePass.resize(graph.batches[batch].passes.size());
        result.batches[batch].afterPass.resize(graph.batches[batch].passes.size());
        // The body's barriers: none in an entry-only plan (an aliased backing's entry, which goes there, is the body's too).
        for (uint32_t position = 0; !entryOnly && position < graph.batches[batch].passes.size(); ++position) {
            const auto pass = graph.batches[batch].passes[position];
            if (pass >= graph.batchByPass.size() || graph.batchByPass[pass] != batch
                || graph.positionByPass[pass] != position)
                throw std::invalid_argument("Invalid symbolic pass placement during admission");
            const auto& capacity = graph.barrierCapacityByPass[pass];
            result.batches[batch].beforePass[position].textures.reserve(capacity.beforeTextures);
            result.batches[batch].beforePass[position].buffers.reserve(capacity.beforeBuffers);
            result.batches[batch].afterPass[position].textures.reserve(capacity.afterTextures);
        }
        result.batches[batch].committedResources.reserve(graph.stateDeltaCapacityByBatch[batch]);
        result.batches[batch].committedStates.reserve(graph.stateDeltaCapacityByBatch[batch]);
        result.batches[batch].committedQueues.reserve(graph.stateDeltaCapacityByBatch[batch]);
        result.batches[batch].seeds.reserve(graph.stateSeedCapacityByBatch[batch]);
    }
    const auto wasInvalidated = [&](rhi::ResourceHandle handle) {
        return std::ranges::any_of(invalidated, [&](auto other) { return SameHandle(handle, other); });
    };
    // Every backing against what the ledger holds: an entry-only plan's backings were checked by the plan its body came from.
    for (size_t resource = 0; !entryOnly && resource < initial.size(); ++resource) {
        const auto& captured = ordered[resource];
        if (!captured.resource.valid()) continue; // Reserved slot: no backing this frame.
        if (captured.authoritativeIncoming) {
            if (!captured.regions || captured.regions->empty())
                throw std::invalid_argument("Authoritative incoming state has no complete regions");
            const uint64_t area = uint64_t{captured.shape.mips} * captured.shape.slices;
            uint64_t covered = 0;
            for (size_t i = 0; i < captured.regions->size(); ++i) {
                const auto& range = captured.regions->at(i).range;
                if (!range.mips || !range.slices || range.mip >= captured.shape.mips || range.slice >= captured.shape.slices
                    || range.mips > captured.shape.mips-range.mip || range.slices > captured.shape.slices-range.slice)
                    throw std::invalid_argument("Authoritative incoming state range violates backing shape");
                for (size_t j = 0; j < i; ++j) {
                    const auto& previous = captured.regions->at(j).range;
                    if (range.mip < previous.mip+previous.mips && previous.mip < range.mip+range.mips
                        && range.slice < previous.slice+previous.slices && previous.slice < range.slice+range.slices)
                        throw std::invalid_argument("Authoritative incoming state regions overlap");
                }
                covered += uint64_t{range.mips} * range.slices;
            }
            if (covered != area) throw std::invalid_argument("Authoritative incoming state regions do not cover backing");
        }
        const auto* existing = gridOf(static_cast<uint32_t>(resource));
        if (existing && !wasInvalidated(captured.resource)
            && existing->shape != captured.shape)
            throw std::invalid_argument("Backing shape changed without a new backing identity");
    }
    uint64_t entrySteps = 0, intraBatchSteps = 0, crossQueueSteps = 0;
    std::vector<rhi::ResourceHandle> authoritativeSeeded;
    // Multi-device resources: a queue's barriers name its device's representation, and a handoff between devices is an
    // external ownership transfer rather than a queue-family one.
    const auto deviceOfQueue = [&](uint32_t queue) -> uint32_t {
        return queue < graph.structure->queues.size() ? graph.structure->queues[queue].backendInstance : 0u;
    };
    const auto ordersTargets = [&](uint32_t queue) {
        return queue < graph.structure->queues.size() && graph.structure->queues[queue].orderRenderTargets;
    };
    const auto handleOn = [&](const PreparedBackingState& captured, uint32_t queue) {
        const auto device = deviceOfQueue(queue);
        return device < captured.deviceHandles.size() && captured.deviceHandles[device].valid()
            ? captured.deviceHandles[device] : captured.resource;
    };
    const auto toExternal = [](auto& barrier, rhi::QueueOwnership direction) {
        using External = std::remove_cvref_t<decltype(barrier.externalOwnership)>;
        barrier.queueOwnership = rhi::QueueOwnership::None;
        barrier.externalOwnership = direction == rhi::QueueOwnership::Release ? External::Release : External::Acquire;
    };
    // A texture an earlier execution left on another queue of this graph's: released there (result.releases) from the state it left
    // in to Common, and acquired here from Common. Not across devices
    // (the external ownership handoff covers it) or from a queue this graph does not have. The ledger names queues by slot, the same
    // native queue in every graph on the runtime.
    const auto handOff = [&](rhi::TextureBarrier& barrier, const PreparedBackingState& captured, uint32_t previousQueue,
        uint32_t consumerQueue, uint32_t batch) {
        const char* skipped = barrier.discard ? "discarded"
            : previousQueue == UINT32_MAX ? "previous-queue-unknown"
            : previousQueue == consumerQueue ? "same-queue"
            : previousQueue >= graph.structure->queues.size() ? "previous-queue-not-in-graph"
            : deviceOfQueue(previousQueue) != deviceOfQueue(consumerQueue) ? "other-device" : nullptr;
        if (skipped) return false;
        auto release = barrier;
        release.texture = handleOn(captured, previousQueue);
        release.afterAccess = rhi::ResourceAccessType::Common;
        release.afterLayout = rhi::ResourceLayout::Common;
        release.afterSync = rhi::ResourceSyncState::All;
        release.queueOwnership = rhi::QueueOwnership::Release;
        release.ownershipPeer = OwnershipPeerForQueue(consumerQueue);
        // The acquire repeats the release (Vulkan pairs them exactly), in the entry batch; the caller's barrier then takes the
        // texture on from Common, in the batch after it (PreparedBatchBarriers::acquired).
        auto acquire = release;
        acquire.texture = barrier.texture;
        acquire.queueOwnership = rhi::QueueOwnership::Acquire;
        acquire.ownershipPeer = OwnershipPeerForQueue(previousQueue);
        result.batches[batch].textures.push_back(acquire);
        barrier.beforeAccess = rhi::ResourceAccessType::Common;
        barrier.beforeLayout = rhi::ResourceLayout::Common;
        barrier.beforeSync = rhi::ResourceSyncState::All;
        auto found = std::ranges::find(result.releases, previousQueue, &PreparedExecutionBarrierPlan::Release::queue);
        if (found == result.releases.end()) {
            result.releases.push_back({});
            result.releases.back().queue = previousQueue;
            found = result.releases.end() - 1;
        }
        found->textures.push_back(release);
        if (std::ranges::find(found->consumers, batch) == found->consumers.end()) found->consumers.push_back(batch);
        return true;
    };
    const size_t stepCount = entryOnly ? graph.states.entrySteps.size() : graph.states.steps.size();
    for (size_t stepIndex = 0; stepIndex < stepCount; ++stepIndex) {
        const auto& step = graph.states.steps[entryOnly ? graph.states.entrySteps[stepIndex] : stepIndex];
        if (step.resource >= ordered.size() || step.batch >= result.batches.size())
            throw std::invalid_argument("Invalid symbolic state step");
        const auto& captured = ordered[step.resource];
        if (step.pass >= graph.batchByPass.size() || graph.batchByPass[step.pass] != step.batch)
            throw std::invalid_argument("Symbolic state step has no consuming pass placement");
        if (!captured.resource.valid()) continue; // Reserved slot: no barriers, seeds or commits.
        // Externally immutable: it rests in its shader-read state and nothing writes it, so nothing to plan.
        if (captured.exempt) continue;
        auto& output = result.batches[step.batch];
        auto& beforePass = output.beforePass[graph.barrierPositionByPass[step.pass]];
        const bool crossQueue = step.previousBatch != UINT32_MAX
            && graph.batches[step.previousBatch].queue != graph.batches[step.batch].queue;
        // A buffer state imported at the beginning of an execution has no producer
        // batch in this plan. A copy list cannot name shader access as AccessBefore,
        // so use the queue-neutral boundary access after admission has supplied the
        // inter-execution timeline ordering. Texture layouts require an explicit
        // producer-side release and are intentionally not rewritten here.
        const bool entryCopyQueueAcquire = step.previousBatch == UINT32_MAX
            && graph.batches[step.batch].queue == 2;
        PreparedBatchBarriers::BeforePass* afterProducer = nullptr;
        if (crossQueue) {
            if (step.previousPass >= graph.batchByPass.size()
                || graph.batchByPass[step.previousPass] != step.previousBatch)
                throw std::invalid_argument("Cross-queue state step has no producer pass placement");
            afterProducer = &result.batches[step.previousBatch].afterPass[graph.positionByPass[step.previousPass]];
            ++crossQueueSteps;
        }
        ++entrySteps;
        intraBatchSteps += step.previousBatch == step.batch;
        const auto handle = captured.resource;
        const auto consumerHandle = handleOn(captured, graph.batches[step.batch].queue);
        const bool multiDevice = !captured.deviceHandles.empty();
        const bool crossDevice = crossQueue
            && deviceOfQueue(graph.batches[step.previousBatch].queue) != deviceOfQueue(graph.batches[step.batch].queue);
        const auto producerHandle = crossQueue ? handleOn(captured, graph.batches[step.previousBatch].queue) : handle;
        const bool boundaryStep = step.previousBatch == UINT32_MAX;
        const bool authoritativeState = boundaryStep && captured.authoritativeIncoming;
        // An aliased (transient) backing keeps no contents across executions, and another occupant may have overwritten its
        // memory since its last: it enters every execution from Undefined, which its body barrier (before its first pass) encodes
        // without the ledger. Every other backing enters from the state the ledger hands off, in its batch's entry barriers: the
        // body's own barriers then depend on the compiled graph alone (docs/job-graphs.md, "Phase 2 investigation").
        // An aliased backing that continues from an earlier execution of the frame (PreparedBackingState::aliasContinues) enters
        // like a backing of its own. Its entry is then made at each submission, so a kept recording never bakes it. It is
        // discarded only when another occupant took its bytes since its last use (it is in `invalidated`, the alias
        // activations), or when the ledger has no state for it. That covers an earlier epoch that did not run this frame.
        const bool aliasedBacking = captured.aliasSize != 0;
        const bool continuesAlias = aliasedBacking && captured.aliasContinues;
        const bool discardsAlias = aliasedBacking && !captured.aliasContinues;
        const bool invalidatedState = boundaryStep
            && (discardsAlias || wasInvalidated(handle) || (continuesAlias && !gridOf(step.resource))) && !authoritativeState;
        auto& boundaryTextures = discardsAlias ? beforePass.textures : output.textures;
        auto& boundaryBuffers = discardsAlias ? beforePass.buffers : output.buffers;
        if (boundaryStep
            && (!gridOf(step.resource) || invalidatedState || authoritativeState)
            && std::none_of(output.seeds.begin(), output.seeds.end(),
                [&](const auto& seed) { return Key(seed.resource) == Key(handle); }))
        {
            const bool alreadySeeded = authoritativeState && std::ranges::any_of(authoritativeSeeded,
                [&](auto resource) { return SameHandle(resource,handle); });
            if (!alreadySeeded) {
                output.seeds.push_back(captured);
                if (authoritativeState) {
                    authoritativeSeeded.push_back(handle);
                    output.authoritativeSeeds.push_back(handle);
                }
            }
        }
        const StateGrid* existing = boundaryStep ? gridOf(step.resource) : nullptr;
        const bool useSubmittedState = boundaryStep
            && existing && !invalidatedState && !authoritativeState;
        // A host-owned texture under external home states that enters from its seeded (home) state is on the graphics queue.
        const bool homeSeeded = boundaryStep && externalHome && captured.hostOwned && captured.shape.hasLayout
            && !multiDevice && !useSubmittedState && !invalidatedState;
        // Intra-frame state is compiler-invariant. Encode its complete range
        // once instead of replaying one identical barrier per mip/slice cell.
        if (!boundaryStep) {
            const auto consumerQueue = graph.batches[step.batch].queue;
            const auto previousQueue = graph.batches[step.previousBatch].queue;
            if (captured.shape.hasLayout) {
                rhi::TextureBarrier barrier{};
                barrier.texture = consumerHandle;
                barrier.range = {step.range.mip, step.range.mips,
                    step.range.slice, step.range.slices};
                barrier.beforeAccess = crossQueue ? rhi::ResourceAccessType::Common
                    : static_cast<rhi::ResourceAccessType>(step.before.access);
                barrier.afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                barrier.beforeLayout = crossQueue ? rhi::ResourceLayout::Common
                    : static_cast<rhi::ResourceLayout>(step.before.layout);
                barrier.afterLayout = static_cast<rhi::ResourceLayout>(step.after.layout);
                barrier.beforeSync = crossQueue ? rhi::ResourceSyncState::All
                    : static_cast<rhi::ResourceSyncState>(step.before.sync);
                barrier.afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                barrier.discard = barrier.beforeLayout == rhi::ResourceLayout::Undefined;
                if (crossQueue) {
                    auto release = barrier;
                    release.texture = producerHandle;
                    release.beforeAccess = static_cast<rhi::ResourceAccessType>(step.before.access);
                    release.afterAccess = rhi::ResourceAccessType::Common;
                    release.beforeLayout = static_cast<rhi::ResourceLayout>(step.before.layout);
                    release.afterLayout = rhi::ResourceLayout::Common;
                    release.beforeSync = static_cast<rhi::ResourceSyncState>(step.before.sync);
                    release.afterSync = rhi::ResourceSyncState::All;
                    release.discard = release.beforeLayout == rhi::ResourceLayout::Undefined;
                    release.queueOwnership = rhi::QueueOwnership::Release;
                    release.ownershipPeer = OwnershipPeerForQueue(consumerQueue);
                    barrier.queueOwnership = rhi::QueueOwnership::Acquire;
                    barrier.ownershipPeer = OwnershipPeerForQueue(previousQueue);
                    if (crossDevice) { toExternal(release, rhi::QueueOwnership::Release); toExternal(barrier, rhi::QueueOwnership::Acquire); }
                    afterProducer->textures.push_back(release);
                    // Vulkan pairs the halves of a queue-family transfer exactly: the acquire repeats the release (to Common), and
                    // the pass's own barrier takes the texture on from Common, in the batch after it. A backend whose transfer
                    // collapses (D3D12; one family; a concurrent resource) drops the acquire. It is the body's, as its release is:
                    // a ticket's entry plan knows the entry steps alone. It stays at its pass, since another occupant may use an
                    // aliased texture's memory earlier in the batch.
                    if (!crossDevice) {
                        auto acquire = release;
                        acquire.texture = consumerHandle;
                        acquire.queueOwnership = rhi::QueueOwnership::Acquire;
                        acquire.ownershipPeer = OwnershipPeerForQueue(previousQueue);
                        beforePass.acquires.push_back(acquire);
                        barrier.queueOwnership = rhi::QueueOwnership::None;
                    }
                }
                if (NeedsTextureBarrier(barrier)
                    || RepeatedWriteNeedsBarrier(barrier.afterAccess, ordersTargets(consumerQueue)))
                    beforePass.textures.push_back(barrier);
            } else {
                const bool fixedHeapState = captured.heapType == rhi::HeapType::Upload
                    || captured.heapType == rhi::HeapType::Readback;
                const auto beforeAccess = static_cast<rhi::ResourceAccessType>(step.before.access);
                const auto beforeSync = static_cast<rhi::ResourceSyncState>(step.before.sync);
                const auto afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                const auto afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                if (!fixedHeapState && crossQueue) {
                    // Queue-family ownership handoff for exclusive buffers. The RHI
                    // drops the pair on D3D12 and on Vulkan when families match or the
                    // buffer is QueueSharing::Concurrent.
                    auto release = MakeWholeBufferBarrier(producerHandle, beforeAccess,
                        rhi::ResourceAccessType::Common, beforeSync, rhi::ResourceSyncState::All);
                    release.queueOwnership = rhi::QueueOwnership::Release;
                    release.ownershipPeer = OwnershipPeerForQueue(consumerQueue);
                    auto acquire = MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common,
                        afterAccess, rhi::ResourceSyncState::All, afterSync);
                    acquire.queueOwnership = rhi::QueueOwnership::Acquire;
                    acquire.ownershipPeer = OwnershipPeerForQueue(previousQueue);
                    if (crossDevice) { toExternal(release, rhi::QueueOwnership::Release); toExternal(acquire, rhi::QueueOwnership::Acquire); }
                    afterProducer->buffers.push_back(release);
                    beforePass.buffers.push_back(acquire);
                    const auto ownAccess = static_cast<rhi::ResourceAccessType>(step.queueBefore.access);
                    const auto ownSync = static_cast<rhi::ResourceSyncState>(step.queueBefore.sync);
                    if (step.queueBefore.sync && !crossDevice && NeedsWholeBufferBarrier(ownAccess, afterAccess, ownSync, afterSync))
                        beforePass.buffers.push_back(MakeWholeBufferBarrier(consumerHandle, ownAccess, afterAccess, ownSync, afterSync));
                }
                if (!fixedHeapState && previousQueue == consumerQueue
                    && beforeAccess != rhi::ResourceAccessType::None
                    && beforeAccess != rhi::ResourceAccessType::Common
                    && afterAccess != rhi::ResourceAccessType::None
                    && afterAccess != rhi::ResourceAccessType::Common
                    && (NeedsWholeBufferBarrier(beforeAccess, afterAccess, beforeSync, afterSync) || RepeatedWriteNeedsBarrier(afterAccess, false)))
                    beforePass.buffers.push_back(MakeWholeBufferBarrier(consumerHandle,
                        beforeAccess, afterAccess, beforeSync, afterSync));
            }
            output.committedResources.push_back(handle);
            output.committedIndices.push_back(step.resource);
            output.committedStates.push_back({step.range, step.after});
            output.committedQueues.push_back(consumerQueue);
            continue;
        }
        // A multi-device resource enters every execution released to COMMON (see the end of Prepare): its first use acquires it.
        const bool externalAcquire = multiDevice && useSubmittedState;
        std::optional<CompileResourceState> uniformBefore;
        uint32_t uniformPreviousQueue = UINT32_MAX;
        if (useSubmittedState) {
            bool uniform = true;
            Visit(captured.shape, step.range, [&](uint32_t mip, uint32_t slice) {
                const auto cell = CellIndex(captured.shape, mip, slice);
                if (!uniformBefore) {
                    uniformBefore = existing->cells[cell];
                    uniformPreviousQueue = existing->queues[cell];
                } else if (*uniformBefore != existing->cells[cell]
                    || uniformPreviousQueue != existing->queues[cell]) uniform = false;
            });
            if (!uniform) uniformBefore.reset();
        } else if (invalidatedState) {
            // The contents are discarded, but the memory may hold another occupant whose last use came just before (an aliased
            // backing: another transient of this graph, or of another graph on this queue). Sync All orders this first use after
            // that work; with None the backend's discard waits for nothing, and the GPU overlaps the two uses.
            uniformBefore = {static_cast<uint64_t>(rhi::ResourceAccessType::None),
                static_cast<uint64_t>(captured.shape.hasLayout
                    ? rhi::ResourceLayout::Undefined : rhi::ResourceLayout::Common),
                static_cast<uint64_t>(rhi::ResourceSyncState::All), false};
        } else if (captured.regions) {
            const auto rangeEndMip = step.range.mip + step.range.mips;
            const auto rangeEndSlice = step.range.slice + step.range.slices;
            for (const auto& region : *captured.regions) {
                if (region.range.mip <= step.range.mip
                    && region.range.mip + region.range.mips >= rangeEndMip
                    && region.range.slice <= step.range.slice
                    && region.range.slice + region.range.slices >= rangeEndSlice) {
                    uniformBefore = region.state;
                    break;
                }
            }
        }
        if (uniformBefore) {
            const auto consumerQueue = graph.batches[step.batch].queue;
            if (captured.shape.hasLayout) {
                rhi::TextureBarrier barrier{};
                barrier.texture = consumerHandle;
                barrier.range = {step.range.mip, step.range.mips,
                    step.range.slice, step.range.slices};
                if (externalAcquire) toExternal(barrier, rhi::QueueOwnership::Acquire);
                barrier.beforeAccess = static_cast<rhi::ResourceAccessType>(uniformBefore->access);
                barrier.afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                barrier.beforeLayout = static_cast<rhi::ResourceLayout>(uniformBefore->layout);
                barrier.afterLayout = static_cast<rhi::ResourceLayout>(step.after.layout);
                barrier.beforeSync = static_cast<rhi::ResourceSyncState>(uniformBefore->sync);
                barrier.afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                barrier.discard = barrier.beforeLayout == rhi::ResourceLayout::Undefined;
                const bool handedOff = !externalAcquire && (useSubmittedState || homeSeeded)
                    && handOff(barrier, captured, homeSeeded ? 0u : uniformPreviousQueue, consumerQueue, step.batch);
                if (NeedsEntryTextureBarrier(barrier)) (handedOff ? output.acquired : boundaryTextures).push_back(barrier);
            } else {
                const auto beforeAccess = static_cast<rhi::ResourceAccessType>(uniformBefore->access);
                const auto beforeSync = static_cast<rhi::ResourceSyncState>(uniformBefore->sync);
                const auto afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                const auto afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                const bool fixedHeapState = captured.heapType == rhi::HeapType::Upload
                    || captured.heapType == rhi::HeapType::Readback;
                const bool queueHandoff = uniformPreviousQueue != UINT32_MAX
                    && uniformPreviousQueue != consumerQueue;
                const bool copyCompatible = consumerQueue != 2
                    || beforeSync == rhi::ResourceSyncState::None
                    || beforeSync == rhi::ResourceSyncState::Copy;
                if (externalAcquire) {
                    auto acquire = MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common,
                        afterAccess, rhi::ResourceSyncState::All, afterSync);
                    toExternal(acquire, rhi::QueueOwnership::Acquire);
                    boundaryBuffers.push_back(acquire);
                } else if (!fixedHeapState && invalidatedState && aliasedBacking) {
                    // The memory's previous occupant has to be done with it: a resource of this graph (the placement orders the two, by
                    // the compiled graph alone), or one of an earlier execution.
                    const auto after = MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common, afterAccess,
                        rhi::ResourceSyncState::All, afterSync);
                    // Where submissions are not ordered by themselves (Vulkan), its own last execution as well, even if nothing took
                    // the memory in between. That barrier is always there, so it is the body's, and covers an earlier occupant too.
                    // Not for a buffer that continues: it is here only when the ledgers say so, which a recorded body cannot know.
                    const bool everyExecution = discardsAlias && ordersTargets(consumerQueue);
                    if (graph.reusesMemoryByPass[step.pass] || everyExecution) beforePass.buffers.push_back(after);
                    if (wasInvalidated(handle) && !everyExecution) output.buffers.push_back(after);
                } else if (!fixedHeapState && queueHandoff && !uniformBefore->write) {
                    // The ledger knows the last use alone, a read on another queue. It did not wait for the reads of this queue before it.
                    boundaryBuffers.push_back(MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common, afterAccess,
                        rhi::ResourceSyncState::All, afterSync));
                } else if (!fixedHeapState && copyCompatible && !queueHandoff
                    && beforeAccess != rhi::ResourceAccessType::None
                    && beforeAccess != rhi::ResourceAccessType::Common
                    && afterAccess != rhi::ResourceAccessType::None
                    && afterAccess != rhi::ResourceAccessType::Common
                    && (NeedsWholeBufferBarrier(beforeAccess, afterAccess, beforeSync, afterSync) || Writes(beforeAccess) || Writes(afterAccess)))
                    boundaryBuffers.push_back(MakeWholeBufferBarrier(consumerHandle,
                        beforeAccess, afterAccess, beforeSync, afterSync));
            }
            output.committedResources.push_back(handle);
            output.committedIndices.push_back(step.resource);
            output.committedStates.push_back({step.range, step.after});
            output.committedQueues.push_back(consumerQueue);
            continue;
        }
        Visit(captured.shape, step.range, [&](uint32_t mip, uint32_t slice) {
            const auto cellIndex = CellIndex(captured.shape, mip, slice);
            CompileResourceState before = step.before;
            uint32_t previousQueue = step.previousBatch == UINT32_MAX ? UINT32_MAX
                : graph.batches[step.previousBatch].queue;
            if (useSubmittedState) {
                before = existing->cells[cellIndex];
                previousQueue = existing->queues[cellIndex];
            } else if (boundaryStep && invalidatedState) {
                // As the uniform case above: ordered after the memory's previous occupant.
                before = {static_cast<uint64_t>(rhi::ResourceAccessType::None),
                    static_cast<uint64_t>(captured.shape.hasLayout
                        ? rhi::ResourceLayout::Undefined : rhi::ResourceLayout::Common),
                    static_cast<uint64_t>(rhi::ResourceSyncState::All), false};
            } else if (boundaryStep) {
                if (captured.regions) for (const auto& region : *captured.regions) {
                    if (mip >= region.range.mip && mip < region.range.mip + region.range.mips
                        && slice >= region.range.slice && slice < region.range.slice + region.range.slices) {
                        before = region.state;
                        break;
                    }
                }
                if (homeSeeded) previousQueue = 0;
            }
            const auto consumerQueue = graph.batches[step.batch].queue;
            const bool submittedQueueHandoff = previousQueue != UINT32_MAX
                && previousQueue != consumerQueue;
            if (captured.shape.hasLayout) {
                bool handedOff = false;
                rhi::TextureBarrier barrier{};
                barrier.texture = consumerHandle;
                barrier.range = {mip, 1, slice, 1};
                barrier.beforeAccess = crossQueue ? rhi::ResourceAccessType::Common
                    : static_cast<rhi::ResourceAccessType>(before.access);
                barrier.afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                barrier.beforeLayout = crossQueue ? rhi::ResourceLayout::Common
                    : static_cast<rhi::ResourceLayout>(before.layout);
                barrier.afterLayout = static_cast<rhi::ResourceLayout>(step.after.layout);
                barrier.beforeSync = crossQueue ? rhi::ResourceSyncState::All
                    : static_cast<rhi::ResourceSyncState>(before.sync);
                barrier.afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                barrier.discard = barrier.beforeLayout == rhi::ResourceLayout::Undefined;
                if (crossQueue) {
                    auto release = barrier;
                    release.texture = producerHandle;
                    release.beforeAccess = static_cast<rhi::ResourceAccessType>(before.access);
                    release.afterAccess = rhi::ResourceAccessType::Common;
                    release.beforeLayout = static_cast<rhi::ResourceLayout>(before.layout);
                    release.afterLayout = rhi::ResourceLayout::Common;
                    release.beforeSync = static_cast<rhi::ResourceSyncState>(before.sync);
                    release.afterSync = rhi::ResourceSyncState::All;
                    release.discard = release.beforeLayout == rhi::ResourceLayout::Undefined;
                    release.queueOwnership = rhi::QueueOwnership::Release;
                    release.ownershipPeer = OwnershipPeerForQueue(consumerQueue);
                    barrier.queueOwnership = rhi::QueueOwnership::Acquire;
                    barrier.ownershipPeer = OwnershipPeerForQueue(previousQueue);
                    if (crossDevice) { toExternal(release, rhi::QueueOwnership::Release); toExternal(barrier, rhi::QueueOwnership::Acquire); }
                    afterProducer->textures.push_back(release);
                } else if (externalAcquire) {
                    toExternal(barrier, rhi::QueueOwnership::Acquire);
                } else if (submittedQueueHandoff) {
                    handedOff = handOff(barrier, captured, previousQueue, consumerQueue, step.batch);
                    // An earlier execution left it on a queue whose release cannot be planned (handOff). Counted so these
                    // handoffs are visible; graph buffers are Concurrent.
                    if (!handedOff) basic_telemetry::AddCounter("ORG.Execution.CrossFrameTextureQueueHandoff");
                }
                if (NeedsEntryTextureBarrier(barrier)) (handedOff ? output.acquired : boundaryTextures).push_back(barrier);
            } else {
                const auto heapType = captured.heapType;
                const bool fixedHeapState = heapType == rhi::HeapType::Upload
                    || heapType == rhi::HeapType::Readback;
                const auto beforeAccess = static_cast<rhi::ResourceAccessType>(before.access);
                const auto beforeSync = static_cast<rhi::ResourceSyncState>(before.sync);
                const auto afterAccess = static_cast<rhi::ResourceAccessType>(step.after.access);
                const auto afterSync = static_cast<rhi::ResourceSyncState>(step.after.sync);
                const bool copyQueueCompatibleBefore = graph.batches[step.batch].queue != 2
                    || beforeSync == rhi::ResourceSyncState::None
                    || beforeSync == rhi::ResourceSyncState::Copy;
                // Buffers have no layout or queue ownership state in D3D12. The
                // timeline edge orders a cross-queue producer, after which the
                // consumer can express the actual producer and consumer scopes in
                // one barrier. Splitting through COMMON manufactures NO_ACCESS
                // buffer barriers, which are invalid enhanced barriers. Vulkan's
                // queue-family ownership is represented separately by the explicit
                // execution timeline/import policy rather than this layout split.
                // A newly-created buffer has no prior GPU access or layout to
                // transition. D3D12 enhanced buffer barriers have no discard
                // operation, and a NONE/NO_ACCESS before scope is not a legal
                // synchronization barrier. The first access itself establishes
                // state; subsequent and cross-queue accesses use the common
                // helper shared with the synchronous recorder.
                if (!fixedHeapState && crossQueue) {
                    auto release = MakeWholeBufferBarrier(producerHandle, beforeAccess,
                        rhi::ResourceAccessType::Common, beforeSync, rhi::ResourceSyncState::All);
                    release.queueOwnership = rhi::QueueOwnership::Release;
                    release.ownershipPeer = OwnershipPeerForQueue(graph.batches[step.batch].queue);
                    auto acquire = MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common,
                        afterAccess, rhi::ResourceSyncState::All, afterSync);
                    acquire.queueOwnership = rhi::QueueOwnership::Acquire;
                    acquire.ownershipPeer = OwnershipPeerForQueue(previousQueue);
                    if (crossDevice) { toExternal(release, rhi::QueueOwnership::Release); toExternal(acquire, rhi::QueueOwnership::Acquire); }
                    afterProducer->buffers.push_back(release);
                    boundaryBuffers.push_back(acquire);
                } else if (!fixedHeapState && externalAcquire) {
                    auto acquire = MakeWholeBufferBarrier(consumerHandle, rhi::ResourceAccessType::Common,
                        afterAccess, rhi::ResourceSyncState::All, afterSync);
                    toExternal(acquire, rhi::QueueOwnership::Acquire);
                    boundaryBuffers.push_back(acquire);
                }
                if (!fixedHeapState && !externalAcquire
                    && copyQueueCompatibleBefore
                    && !submittedQueueHandoff
                    && beforeAccess != rhi::ResourceAccessType::None
                    && beforeAccess != rhi::ResourceAccessType::Common
                    && afterAccess != rhi::ResourceAccessType::None
                    && afterAccess != rhi::ResourceAccessType::Common
                    && (NeedsWholeBufferBarrier(beforeAccess, afterAccess, beforeSync, afterSync) || Writes(beforeAccess) || Writes(afterAccess)))
                    boundaryBuffers.push_back(MakeWholeBufferBarrier(consumerHandle,
                        beforeAccess, afterAccess, beforeSync, afterSync));
            }
        });
        output.committedResources.push_back(handle);
            output.committedIndices.push_back(step.resource);
        output.committedStates.push_back({step.range, step.after});
        output.committedQueues.push_back(graph.batches[step.batch].queue);
    }
    // An entry-only plan commits each cell's last state (its exit step) after the entries: the body's steps between them change
    // nothing the ledger keeps.
    if (entryOnly) for (const auto index : graph.states.exitSteps) {
        const auto& step = graph.states.steps[index];
        if (step.previousBatch == UINT32_MAX) continue;  // an entry step, committed above
        const auto& captured = ordered[step.resource];
        // Externally immutable: it is never seeded, so never committed (as its entry steps are not).
        if (!captured.resource.valid() || captured.exempt) continue;
        auto& output = result.batches[step.batch];
        output.committedResources.push_back(captured.resource);
        output.committedIndices.push_back(step.resource);
        output.committedStates.push_back({step.range, step.after});
        output.committedQueues.push_back(graph.batches[step.batch].queue);
    }
    // What a pass left in a state of its own, over its last step's.
    for (const auto& exit : graph.states.passExits) {
        const auto& captured = ordered[exit.resource];
        if (!captured.resource.valid() || captured.exempt) continue;
        auto& output = result.batches[exit.batch];
        output.committedResources.push_back(captured.resource);
        output.committedIndices.push_back(exit.resource);
        output.committedStates.push_back({exit.range, exit.state});
        output.committedQueues.push_back(graph.batches[exit.batch].queue);
    }
    // An aliased texture taken from Undefined loses the mips and slices this execution does not use as well: another occupant may have
    // written their bytes. The execution is the memory's latest occupant from here on, so no activation tells a later epoch that uses
    // one of them (PreparedBackingState::aliasContinues); its cell has to. All scopes: the next use waits for the memory's last one.
    for (const auto& unused : graph.states.unusedRanges) {
        const auto& captured = ordered[unused.resource];
        if (!captured.aliasSize || !captured.resource.valid() || captured.exempt || captured.authoritativeIncoming
            || !captured.deviceHandles.empty()) continue;
        if (captured.aliasContinues && !wasInvalidated(captured.resource)) continue;
        auto& output = result.batches[unused.batch];
        output.committedResources.push_back(captured.resource);
        output.committedIndices.push_back(unused.resource);
        output.committedStates.push_back({unused.range, {static_cast<uint64_t>(rhi::ResourceAccessType::None),
            static_cast<uint64_t>(rhi::ResourceLayout::Undefined), static_cast<uint64_t>(rhi::ResourceSyncState::All), false}});
        output.committedQueues.push_back(UINT32_MAX);
    }
    // The state a cell's last step leaves it in.
    const auto leaves = [&](const SymbolicStateStep& last, uint32_t mip, uint32_t slice) {
        for (const auto& exit : graph.states.passExits)
            if (exit.resource == last.resource && mip >= exit.range.mip && mip < exit.range.mip + exit.range.mips
                && slice >= exit.range.slice && slice < exit.range.slice + exit.range.slices) return exit.state;
        return last.after;
    };
    {
        // A multi-device resource leaves every execution released to COMMON on the device of its last use, so the next one may
        // acquire it on any device (the timeline orders the two).
        // Per resource: the last step of each cell (a texture's mips and slices may leave in different states).
        std::unordered_map<uint32_t, std::vector<uint32_t>> lastSteps;
        for (uint32_t index = 0; index < graph.states.steps.size(); ++index) {
            const auto& step = graph.states.steps[index];
            const auto& captured = ordered[step.resource];
            if (captured.deviceHandles.empty() || !captured.resource.valid() || captured.exempt) continue;
            auto& cells = lastSteps[step.resource];
            if (cells.empty()) cells.assign(size_t{captured.shape.mips} * captured.shape.slices, UINT32_MAX);
            Visit(captured.shape, step.range, [&](uint32_t mip, uint32_t slice) { cells[CellIndex(captured.shape, mip, slice)] = index; });
        }
        const CompileResourceState common{static_cast<uint64_t>(rhi::ResourceAccessType::Common),
            static_cast<uint64_t>(rhi::ResourceLayout::Common), static_cast<uint64_t>(rhi::ResourceSyncState::All), false};
        for (const auto& [resource, cells] : lastSteps) {
            const auto& captured = ordered[resource];
            for (uint32_t mip = 0; mip < captured.shape.mips; ++mip)
                for (uint32_t slice = 0; slice < captured.shape.slices; ++slice) {
                    const auto index = cells[CellIndex(captured.shape, mip, slice)];
                    if (index == UINT32_MAX) continue;
                    // A buffer (one cell) or each texture cell, released after its own last use.
                    const auto& last = graph.states.steps[index];
                    const auto left = leaves(last, mip, slice);
                    const auto queue = graph.batches[last.lastBatch].queue;
                    auto& output = result.batches[last.lastBatch];
                    auto& after = output.afterPass[graph.positionByPass[last.lastPass]];
                    if (captured.shape.hasLayout) {
                        rhi::TextureBarrier barrier{};
                        barrier.texture = handleOn(captured, queue);
                        barrier.range = {mip, 1, slice, 1};
                        barrier.beforeAccess = static_cast<rhi::ResourceAccessType>(left.access);
                        barrier.afterAccess = rhi::ResourceAccessType::Common;
                        barrier.beforeLayout = static_cast<rhi::ResourceLayout>(left.layout);
                        barrier.afterLayout = rhi::ResourceLayout::Common;
                        barrier.beforeSync = static_cast<rhi::ResourceSyncState>(left.sync);
                        barrier.afterSync = rhi::ResourceSyncState::All;
                        toExternal(barrier, rhi::QueueOwnership::Release);
                        after.textures.push_back(barrier);
                    } else {
                        auto barrier = MakeWholeBufferBarrier(handleOn(captured, queue),
                            static_cast<rhi::ResourceAccessType>(left.access), rhi::ResourceAccessType::Common,
                            static_cast<rhi::ResourceSyncState>(left.sync), rhi::ResourceSyncState::All);
                        toExternal(barrier, rhi::QueueOwnership::Release);
                        after.buffers.push_back(barrier);
                    }
                    output.committedResources.push_back(captured.resource);
                    output.committedIndices.push_back(resource);
                    output.committedStates.push_back({CompileRange{mip, 1, slice, 1}, common});
                    output.committedQueues.push_back(queue);
                }
        }
    }
    // A host-owned texture under external home states goes home, on the graphics queue.
    const auto goesHomeExternally = [&](const PreparedBackingState& captured) {
        return externalHome && captured.hostOwned && captured.shape.hasLayout && captured.deviceHandles.empty();
    };
    if (externalHome) {
        // Per resource and cell: the first step (its entry state is home when the backing seeds nothing
        // for the cell) and the last (where the resource leaves the execution).
        //
        // A host-owned texture may be used from any queue. A cell last used on another queue than graphics is
        // released there and acquired on graphics (homeAcquires). Its body barriers (the transition and the release) are the
        // full plan's; an entry-only plan has the commits and the acquires.
        struct Cells { std::vector<uint32_t> first, last; uint32_t queue = UINT32_MAX; };
        std::unordered_map<uint32_t, Cells> byResource;
        for (uint32_t index = 0; index < graph.states.steps.size(); ++index) {
            const auto& step = graph.states.steps[index];
            const auto& captured = ordered[step.resource];
            if (!captured.resource.valid() || captured.exempt) continue;
            if (!goesHomeExternally(captured)) continue;
            auto& cells = byResource[step.resource];
            if (cells.first.empty()) {
                const size_t count = size_t{captured.shape.mips} * captured.shape.slices;
                cells.first.assign(count, UINT32_MAX);
                cells.last.assign(count, UINT32_MAX);
            }
            cells.queue = 0u;
            Visit(captured.shape, step.range, [&](uint32_t mip, uint32_t slice) {
                const auto cell = CellIndex(captured.shape, mip, slice);
                if (cells.first[cell] == UINT32_MAX) cells.first[cell] = index;
                cells.last[cell] = index;
            });
        }
        for (const auto& [resource, cells] : byResource) {
            const auto& captured = ordered[resource];
            const bool external = goesHomeExternally(captured);
            const bool fixedHeapState = captured.heapType == rhi::HeapType::Upload
                || captured.heapType == rhi::HeapType::Readback;
            // The commits of neighbouring mips of a slice that end in the same state in the same batch are one range: a texture with
            // a mip chain (a cubemap's six faces of them) would otherwise commit, and its admission ledger visit, every cell on its own.
            struct PendingCommit { bool active = false; uint32_t mip = 0, mips = 0, slice = 0, batch = 0; CompileResourceState state{}; };
            PendingCommit pending;
            const auto flush = [&] {
                if (!pending.active) return;
                auto& into = result.batches[pending.batch];
                into.committedResources.push_back(captured.resource);
                into.committedIndices.push_back(resource);
                into.committedStates.push_back({CompileRange{pending.mip, pending.mips, pending.slice, 1}, pending.state});
                into.committedQueues.push_back(cells.queue);
                pending.active = false;
            };
            for (uint32_t slice = 0; slice < captured.shape.slices; ++slice, flush())
                for (uint32_t mip = 0; mip < captured.shape.mips; ++mip) {
                    const auto cell = CellIndex(captured.shape, mip, slice);
                    if (cells.last[cell] == UINT32_MAX) {
                        flush();
                        continue;
                    }
                    const auto& last = graph.states.steps[cells.last[cell]];
                    CompileResourceState home = graph.states.steps[cells.first[cell]].before;
                    if (captured.regions) for (const auto& region : *captured.regions)
                        if (mip >= region.range.mip && mip < region.range.mip + region.range.mips
                            && slice >= region.range.slice && slice < region.range.slice + region.range.slices) {
                            home = region.state;
                            break;
                        }
                    // A texture first seen with no contents (a new graph-owned texture) has no home to go back to: Undefined is not
                    // a layout a barrier can end in. It rests in Common, as the host's other textures do between executions.
                    if (captured.shape.hasLayout && home.layout == static_cast<uint64_t>(rhi::ResourceLayout::Undefined))
                        home = {static_cast<uint64_t>(rhi::ResourceAccessType::Common), static_cast<uint64_t>(rhi::ResourceLayout::Common),
                            static_cast<uint64_t>(rhi::ResourceSyncState::All), false};
                    auto& output = result.batches[last.lastBatch];
                    const auto left = leaves(last, mip, slice);
                    const auto lastQueue = graph.batches[last.lastBatch].queue;
                    if (external && lastQueue != 0 && !fixedHeapState) {
                        // Released on its last use's queue to graphics, from where it was left to Common, and acquired on
                        // graphics, repeating it (Vulkan pairs them exactly; a backend whose transfer collapses drops the acquire),
                        // then taken to its home layout.
                        rhi::TextureBarrier barrier{};
                        barrier.texture = captured.resource;
                        barrier.range = {mip, 1, slice, 1};
                        barrier.beforeAccess = static_cast<rhi::ResourceAccessType>(left.access);
                        barrier.afterAccess = rhi::ResourceAccessType::Common;
                        barrier.beforeLayout = static_cast<rhi::ResourceLayout>(left.layout);
                        barrier.afterLayout = rhi::ResourceLayout::Common;
                        barrier.beforeSync = static_cast<rhi::ResourceSyncState>(left.sync);
                        barrier.afterSync = rhi::ResourceSyncState::All;
                        barrier.queueOwnership = rhi::QueueOwnership::Release;
                        barrier.ownershipPeer = rhi::QueueKind::Graphics;
                        if (!entryOnly) output.afterPass[graph.positionByPass[last.lastPass]].textures.push_back(barrier);
                        barrier.queueOwnership = rhi::QueueOwnership::Acquire;
                        barrier.ownershipPeer = OwnershipPeerForQueue(lastQueue);
                        result.homeAcquires.textures.push_back(barrier);
                        if (home.layout != static_cast<uint64_t>(rhi::ResourceLayout::Common)) {
                            rhi::TextureBarrier toHome{};
                            toHome.texture = captured.resource;
                            toHome.range = {mip, 1, slice, 1};
                            toHome.beforeAccess = rhi::ResourceAccessType::Common;
                            toHome.afterAccess = rhi::ResourceAccessType::Common;
                            toHome.beforeLayout = rhi::ResourceLayout::Common;
                            toHome.afterLayout = static_cast<rhi::ResourceLayout>(home.layout);
                            toHome.beforeSync = rhi::ResourceSyncState::All;
                            toHome.afterSync = rhi::ResourceSyncState::All;
                            result.homeAcquires.home.push_back(toHome);
                        }
                        if (std::ranges::find(result.homeAcquires.producers, last.lastBatch) == result.homeAcquires.producers.end())
                            result.homeAcquires.producers.push_back(last.lastBatch);
                    } else if (captured.shape.hasLayout && !fixedHeapState && home.layout != left.layout
                        && !(external && entryOnly)) {
                        rhi::TextureBarrier barrier{};
                        barrier.texture = captured.resource;
                        barrier.range = {mip, 1, slice, 1};
                        barrier.beforeAccess = static_cast<rhi::ResourceAccessType>(left.access);
                        barrier.afterAccess = rhi::ResourceAccessType::Common;
                        barrier.beforeLayout = static_cast<rhi::ResourceLayout>(left.layout);
                        barrier.afterLayout = static_cast<rhi::ResourceLayout>(home.layout);
                        barrier.beforeSync = static_cast<rhi::ResourceSyncState>(left.sync);
                        barrier.afterSync = rhi::ResourceSyncState::All;
                        output.afterPass[graph.positionByPass[last.lastPass]].textures.push_back(barrier);
                    }
                    if (pending.active && pending.batch == last.lastBatch && pending.slice == slice && pending.mip + pending.mips == mip
                        && pending.state == home) {
                        ++pending.mips;
                    } else {
                        flush();
                        pending = {true, mip, 1, slice, last.lastBatch, home};
                    }
                }
        }
    }
    // Within a batch only each cell's last commit counts (a receipt commits whole batches): a commit the batch's later ones cover
    // entirely is dropped. A cell left where the execution found it (a closed one's home, an entry-only plan's entry and then exit)
    // is then written once, and not at all when it is already there (CommitBatch).
    std::vector<std::vector<uint8_t>> covered(ordered.size());
    for (auto& output : result.batches) {
        const auto count = output.committedStates.size();
        if (count < 2) continue;
        std::vector<uint8_t> keep(count, 0);
        size_t kept = 0;
        for (auto& cells : covered) cells.clear();
        for (size_t i = count; i-- > 0;) {
            const auto resource = output.committedIndices[i];
            if (resource >= ordered.size()) {
                keep[i] = 1;
                ++kept;
                continue;
            }
            const auto& shape = ordered[resource].shape;
            auto& cells = covered[resource];
            if (cells.empty()) cells.assign(size_t{shape.mips} * shape.slices, 0);
            bool any = false;
            Visit(shape, output.committedStates[i].range, [&](uint32_t mip, uint32_t slice) {
                auto& cell = cells[CellIndex(shape, mip, slice)];
                any = any || !cell;
                cell = 1;
            });
            if (any) {
                keep[i] = 1;
                ++kept;
            }
        }
        if (kept == count) continue;
        size_t next = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!keep[i]) continue;
            output.committedResources[next] = output.committedResources[i];
            output.committedIndices[next] = output.committedIndices[i];
            output.committedStates[next] = output.committedStates[i];
            output.committedQueues[next] = output.committedQueues[i];
            ++next;
        }
        output.committedResources.resize(next);
        output.committedIndices.resize(next);
        output.committedStates.resize(next);
        output.committedQueues.resize(next);
    }
    // Across batches: per resource and cell, the nearest later batch that commits it (from the last batch back). A commit is
    // superseded from the latest of those over its cells on.
    std::vector<std::vector<uint32_t>> nextCommit(ordered.size());
    for (size_t batch = result.batches.size(); batch-- > 0;) {
        auto& output = result.batches[batch];
        const auto count = output.committedStates.size();
        output.committedSupersededAt.assign(count, UINT32_MAX);
        for (size_t i = 0; i < count; ++i) {
            const auto resource = output.committedIndices[i];
            if (resource >= ordered.size() || nextCommit[resource].empty()) continue;
            const auto& shape = ordered[resource].shape;
            uint32_t at = 0;
            Visit(shape, output.committedStates[i].range,
                [&](uint32_t mip, uint32_t slice) { at = (std::max)(at, nextCommit[resource][CellIndex(shape, mip, slice)]); });
            output.committedSupersededAt[i] = at;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto resource = output.committedIndices[i];
            if (resource >= ordered.size()) continue;
            const auto& shape = ordered[resource].shape;
            auto& cells = nextCommit[resource];
            if (cells.empty()) cells.assign(size_t{shape.mips} * shape.slices, UINT32_MAX);
            Visit(shape, output.committedStates[i].range,
                [&](uint32_t mip, uint32_t slice) { cells[CellIndex(shape, mip, slice)] = static_cast<uint32_t>(batch); });
        }
    }
    BT_PLOT("ORG.Execution.StateBarrierSteps", static_cast<int64_t>(entrySteps));
    BT_PLOT("ORG.Execution.IntraBatchStateBarrierSteps", static_cast<int64_t>(intraBatchSteps));
    BT_PLOT("ORG.Execution.CrossQueueStateBarrierSteps", static_cast<int64_t>(crossQueueSteps));
    if (intraBatchSteps)
        basic_telemetry::AddCounter("ORG.Execution.IntraBatchStateBarrierSteps",
            static_cast<int64_t>(intraBatchSteps));
    return result;
}

void BackingStateAdmissionLedger::SeedBatch(const PreparedBatchBarriers& batch) {
    for (const auto& seed : batch.seeds) {
        const auto key = Key(seed.resource);
        const bool authoritative = std::ranges::any_of(batch.authoritativeSeeds,
            [&](auto resource) { return SameHandle(resource,seed.resource); });
        if (m_states.Contains(key) && !authoritative) continue;
        auto& grid = m_states.Emplace(key);
        grid = StateGrid{};
        grid.changedIn = ++m_changes;
        grid.shape = seed.shape;
        grid.cells.resize(size_t{grid.shape.mips} * grid.shape.slices);
        grid.queues.assign(grid.cells.size(), UINT32_MAX);
        if (seed.regions) for (const auto& region : *seed.regions)
            Visit(grid.shape, region.range, [&](uint32_t mip, uint32_t slice) {
                grid.cells[CellIndex(grid.shape, mip, slice)] = region.state;
            });
        grid.fingerprint = Fingerprint(grid);
    }
}

bool BackingStateAdmissionLedger::Holds(rhi::ResourceHandle resource) const {
    return m_states.Contains(Key(resource));
}

void BackingStateAdmissionLedger::SeedUniform(rhi::ResourceHandle resource, const CompileResourceShape& shape,
    const CompileResourceState& state, uint32_t queue) {
    const auto key = Key(resource);
    if (m_states.Contains(key)) throw std::logic_error("A backing the ledger holds cannot be seeded again");
    auto& grid = m_states.Emplace(key);
    grid = StateGrid{};
    grid.changedIn = ++m_changes;
    grid.shape = shape;
    grid.cells.assign(size_t{shape.mips} * shape.slices, state);
    grid.queues.assign(grid.cells.size(), queue);
    grid.fingerprint = Fingerprint(grid);
}

void BackingStateAdmissionLedger::AppendWholeHandoff(rhi::ResourceHandle resource, const CompileResourceShape& shape,
    std::span<const PreparedStateRegion> seed, const CompileResourceState& after, uint32_t queue, uint32_t queueCount,
    WholeHandoff& out) const {
    const auto* grid = m_states.Find(Key(resource));
    if (grid && grid->shape != shape) throw std::invalid_argument("Backing shape changed without a new backing identity");
    const auto afterAccess = static_cast<rhi::ResourceAccessType>(after.access);
    const auto afterLayout = static_cast<rhi::ResourceLayout>(after.layout);
    const auto afterSync = static_cast<rhi::ResourceSyncState>(after.sync);
    const auto add = [&](const CompileRange& range, const CompileResourceState& before, uint32_t previousQueue) {
        const auto beforeAccess = static_cast<rhi::ResourceAccessType>(before.access);
        const bool otherQueue = previousQueue != queue && previousQueue < queueCount;
        if (!shape.hasLayout) {
            // Work on another queue is ordered by its timeline wait, and a buffer nothing used yet has nothing to wait for: both
            // come from Common. A buffer barrier cannot name no access (D3D12).
            const bool known = !otherQueue && beforeAccess != rhi::ResourceAccessType::None;
            out.buffers.push_back(MakeWholeBufferBarrier(resource, known ? beforeAccess : rhi::ResourceAccessType::Common, afterAccess,
                rhi::ResourceSyncState::All, afterSync));
            return;
        }
        rhi::TextureBarrier barrier{};
        barrier.texture = resource;
        barrier.range = {range.mip, range.mips, range.slice, range.slices};
        barrier.beforeAccess = beforeAccess;
        barrier.afterAccess = afterAccess;
        barrier.beforeLayout = static_cast<rhi::ResourceLayout>(before.layout);
        barrier.afterLayout = afterLayout;
        barrier.beforeSync = rhi::ResourceSyncState::All;
        barrier.afterSync = afterSync;
        barrier.discard = barrier.beforeLayout == rhi::ResourceLayout::Undefined;
        if (otherQueue && !barrier.discard) {
            // Released there to Common and acquired here, repeating it (Vulkan pairs them exactly), then taken on from Common.
            auto release = barrier;
            release.afterAccess = rhi::ResourceAccessType::Common;
            release.afterLayout = rhi::ResourceLayout::Common;
            release.beforeSync = static_cast<rhi::ResourceSyncState>(before.sync);
            release.afterSync = rhi::ResourceSyncState::All;
            release.queueOwnership = rhi::QueueOwnership::Release;
            release.ownershipPeer = OwnershipPeerForQueue(queue);
            auto acquire = release;
            acquire.queueOwnership = rhi::QueueOwnership::Acquire;
            acquire.ownershipPeer = OwnershipPeerForQueue(previousQueue);
            auto found = std::ranges::find(out.releases, previousQueue, &WholeHandoff::Release::queue);
            if (found == out.releases.end()) found = out.releases.insert(found, {previousQueue, {}});
            found->textures.push_back(release);
            out.acquires.push_back(acquire);
            barrier.beforeAccess = rhi::ResourceAccessType::Common;
            barrier.beforeLayout = rhi::ResourceLayout::Common;
        }
        out.textures.push_back(barrier);
    };
    if (!grid) {
        for (const auto& region : seed) add(region.range, region.state, UINT32_MAX);
        return;
    }
    const auto same = [&](size_t a, size_t b) { return grid->cells[a] == grid->cells[b] && grid->queues[a] == grid->queues[b]; };
    bool uniform = true;
    for (size_t cell = 1; uniform && cell < grid->cells.size(); ++cell) uniform = same(0, cell);
    if (uniform) {
        add({0, shape.mips, 0, shape.slices}, grid->cells[0], grid->queues[0]);
        return;
    }
    // Runs of mips in one state, slice by slice.
    for (uint32_t slice = 0; slice < shape.slices; ++slice)
        for (uint32_t mip = 0; mip < shape.mips;) {
            const auto first = CellIndex(shape, mip, slice);
            uint32_t count = 1;
            while (mip + count < shape.mips && same(first, first + count)) ++count;
            add({mip, count, slice, 1}, grid->cells[first], grid->queues[first]);
            mip += count;
        }
}

void BackingStateAdmissionLedger::CommitWhole(rhi::ResourceHandle resource, const CompileResourceShape& shape,
    const CompileResourceState& state, uint32_t queue) {
    auto* grid = m_states.Find(Key(resource));
    if (!grid) {
        SeedUniform(resource, shape, state, queue);
        return;
    }
    if (CommitCells(*grid, {{0, shape.mips, 0, shape.slices}, state}, queue)) grid->changedIn = ++m_changes;
}

void BackingStateAdmissionLedger::CommitBatch(const PreparedBatchBarriers& batch) {
    if (batch.committedResources.size() != batch.committedStates.size()
        || batch.committedQueues.size() != batch.committedStates.size())
        throw std::invalid_argument("Invalid backing-state commit");
    SeedBatch(batch);
    for (size_t i = 0; i < batch.committedStates.size(); ++i) {
        const auto key = Key(batch.committedResources[i]);
        auto* grid = m_states.Find(key);
        if (!grid)
            throw std::logic_error("Backing state was not seeded before commit");
        if (CommitCells(*grid, batch.committedStates[i], batch.committedQueues[i])) grid->changedIn = ++m_changes;
    }
}

bool BackingStateAdmissionLedger::CommitCells(StateGrid& grid, const PreparedStateRegion& update, uint32_t queue) {
    // A commit that leaves the cells as they were (an execution that returns what it touches to where it found it, a closed one's
    // home states) writes nothing, and the fingerprint stands.
    bool changed = false;
    Visit(grid.shape, update.range, [&](uint32_t mip, uint32_t slice) {
        const auto cell = CellIndex(grid.shape, mip, slice);
        if (grid.cells[cell] == update.state && grid.queues[cell] == queue) return;
        grid.fingerprint ^= CellHash(cell, grid.cells[cell], grid.queues[cell]) ^ CellHash(cell, update.state, queue);
        grid.cells[cell] = update.state;
        grid.queues[cell] = queue;
        changed = true;
    });
    return changed;
}

UntouchedResources FindUntouched(const Schedule& graph, std::span<const PreparedBackingState> backings,
    std::span<const std::vector<uint8_t>> skips, std::span<const uint8_t> late, const UntouchedResources* ahead,
    std::span<const std::pair<uint32_t, const PreparedBackingState*>> overrides) {
    UntouchedResources result;
    if (!graph.structure) return result;
    const auto& passes = graph.structure->passes;
    const size_t count = backings.size();
    // Per resource: 0 no pass uses it, 1 every pass that uses it skips, 2 a running pass uses it.
    thread_local std::vector<uint8_t> state;
    state.assign(count, 0);
    for (size_t batch = 0; batch < graph.batches.size(); ++batch) {
        const auto& order = graph.batches[batch].passes;
        const bool atExecution = late.empty() || (batch < late.size() && late[batch] != 0);
        const std::vector<uint8_t>* answers = batch < skips.size() ? &skips[batch] : nullptr;
        for (size_t position = 0; position < order.size(); ++position) {
            if (order[position] >= passes.size()) continue;
            const bool skipped = answers && position < answers->size() && (*answers)[position] != 0;
            const auto mark = [&](uint32_t resource) {
                if (resource >= count) return;
                // A list recorded ahead keeps its barriers on every resource but those every use of which was skipped ahead.
                const bool running = atExecution ? !skipped : !(skipped && ahead && ahead->HoldsIndex(resource));
                if (running) state[resource] = 2;
                else if (state[resource] == 0) state[resource] = 1;
            };
            const auto& pass = passes[order[position]];
            for (const auto& access : pass.accesses) mark(access.resourceIndex);
            for (const auto& use : pass.entryStates) mark(use.resource);
            for (const auto& use : pass.exitStates) mark(use.resource);
        }
    }
    uint64_t signature = 1469598103934665603ull;
    for (uint32_t resource = 0; resource < count; ++resource) {
        if (state[resource] != 1) continue;
        const auto overridden = std::ranges::find(overrides, resource, &std::pair<uint32_t, const PreparedBackingState*>::first);
        const auto& backing = overridden != overrides.end() ? *overridden->second : backings[resource];
        if (!backing.resource.valid() || backing.exempt) continue;
        result.indices.push_back(resource);
        result.keys.push_back(Key(backing.resource));
        for (const auto handle : backing.deviceHandles)
            if (handle.valid()) result.keys.push_back(Key(handle));
        signature = (signature ^ resource) * 1099511628211ull;
    }
    std::sort(result.keys.begin(), result.keys.end());
    result.keys.erase(std::unique(result.keys.begin(), result.keys.end()), result.keys.end());
    result.signature = result.indices.empty() ? 0 : signature;
    return result;
}

void BackingStateAdmissionLedger::Invalidate(std::span<const rhi::ResourceHandle> resources) {
    for (const auto resource : resources) if (resource.valid() && m_states.Erase(Key(resource))) ++m_changes;
}

void BackingStateAdmissionLedger::Retire(rhi::ResourceHandle resource) { m_states.Retire(Key(resource)); }

void BackingStateAdmissionLedger::Capture(StatePrediction& prediction, const Schedule& graph,
    std::span<const PreparedBackingState> initial, uint64_t backingSet) const {
    BT_ZONE_SCOPE("ORG.Execution.CapturePrediction");
    auto& resolved = m_states.Resolve(initial, backingSet);
    std::vector<uint8_t> taken(initial.size());
    prediction.entries.clear();
    prediction.entries.reserve(graph.states.entrySteps.size());
    for (const auto index : graph.states.entrySteps) {
        const auto resource = graph.states.steps[index].resource;
        if (taken[resource] || !initial[resource].resource.valid()) continue;
        taken[resource] = 1;
        if (!resolved[resource]) resolved[resource] = const_cast<StateGrid*>(m_states.Find(Key(initial[resource].resource)));
        const auto* grid = resolved[resource];
        prediction.entries.push_back({resource, grid != nullptr, grid ? grid->fingerprint : 0});
    }
}

bool BackingStateAdmissionLedger::Predicts(const StatePrediction& prediction, std::span<const PreparedBackingState> initial,
    uint64_t backingSet) const {
    BT_ZONE_SCOPE("ORG.Execution.CheckPrediction");
    if (!prediction.plan) return false;
    auto& resolved = m_states.Resolve(initial, backingSet);
    for (const auto& entry : prediction.entries) {
        if (entry.resource >= resolved.size()) return false;
        auto*& grid = resolved[entry.resource];
        // None then: one now (the first commit seeds it) is a change; still none is not, and costs a lookup.
        if (!grid) grid = const_cast<StateGrid*>(m_states.Find(Key(initial[entry.resource].resource)));
        if (!grid) {
            if (entry.present) return false;
            continue;
        }
        if (!entry.present || grid->fingerprint != entry.fingerprint) return false;
    }
    return true;
}

void BackingStateAdmissionLedger::CommitBatches(std::span<const PreparedBatchBarriers> batches,
    std::span<const PreparedBackingState> backings, uint64_t backingSet, std::span<const uint32_t> unmoved) {
    BT_ZONE_SCOPE("ORG.Execution.CommitStates");
    // What a batch's commit depends on besides the batch: how many batches commit with it (superseded commits), and the
    // unmoved resources.
    uint64_t key = (1469598103934665603ull ^ batches.size()) * 1099511628211ull;
    for (const auto index : unmoved) key = (key ^ index) * 1099511628211ull;
    // The same call as the last one to commit these batches (backings, key): a grid that has not changed since is as that call
    // left it, so its commits write nothing there. A grid is skipped or committed as a whole (in batch order): its commits from
    // one batch redone without a later batch's could leave a cell they share in the earlier state. Commits to different grids
    // are independent.
    uint64_t since = 0;
    if (!batches.empty() && std::ranges::all_of(batches, [&](const PreparedBatchBarriers& batch) {
            const auto& last = batch.lastCommit;
            return last.ledger == this && last.changes == batches.front().lastCommit.changes && last.backingSet == backingSet
                && last.key == key;
        }))
        since = batches.front().lastCommit.changes;
    // Nothing in the ledger changed since.
    if (since == m_changes) return;
    {
        BT_ZONE_SCOPE("ORG.Execution.CommitStateCells");
        basic_telemetry::AddCounter("ORG.Execution.StateCommitVisits");
        // Found once: a seed makes a grid without moving another's address (the table's entries stay put), and a grid the set had
        // none of when resolved is found by key below and kept.
        auto& resolved = m_states.Resolve(backings, backingSet);
        for (const auto& batch : batches) {
            if (batch.committedResources.size() != batch.committedStates.size()
                || batch.committedQueues.size() != batch.committedStates.size()
                || batch.committedIndices.size() != batch.committedStates.size()
                || (!batch.committedSupersededAt.empty() && batch.committedSupersededAt.size() != batch.committedStates.size()))
                throw std::invalid_argument("Invalid backing-state commit");
            const bool superseding = !batch.committedSupersededAt.empty();
            // Seeds first: the first executions of a backing (an existing grid stays), and authoritative states.
            if (!batch.seeds.empty()) SeedBatch(batch);
            for (size_t i = 0; i < batch.committedStates.size(); ++i) {
                // A later batch committed here commits its cells again.
                if (superseding && batch.committedSupersededAt[i] < batches.size()) continue;
                const auto index = batch.committedIndices[i];
                // No running pass touched it: it stays as the execution found it.
                if (!unmoved.empty() && std::binary_search(unmoved.begin(), unmoved.end(), index)) continue;
                StateGrid* grid = index < resolved.size() ? resolved[index] : nullptr;
                if (!grid) {
                    grid = m_states.Find(Key(batch.committedResources[i]));
                    if (!grid) throw std::logic_error("Backing state was not seeded before commit");
                    if (index < resolved.size()) resolved[index] = grid;
                }
                // Unchanged since this call last left it. A grid this call changes keeps a stamp after `since`, so its later
                // commits in this call are made too.
                if (grid->changedIn <= since) continue;
                if (CommitCells(*grid, batch.committedStates[i], batch.committedQueues[i])) grid->changedIn = ++m_changes;
            }
        }
    }
    // The ledger as this call leaves it.
    for (const auto& batch : batches) batch.lastCommit = {this, m_changes, backingSet, key};
}

namespace {
template<class Fn>
void VisitPassAccesses(const Schedule& graph, uint32_t passIndex, Fn&& fn) {
    const auto& pass = graph.structure->passes.at(passIndex);
    if (!pass.entryStates.empty()) {
        for (const auto& use : pass.entryStates) fn(use.resource, use.range, use.state.write);
        return;
    }
    // Dependency-only test inputs may omit state declarations. Treat those
    // accesses as whole-resource ranges without weakening hazard coverage.
    for (const auto& access : pass.accesses) {
        const auto shape = graph.structure->resourceShapes.at(access.resourceIndex);
        fn(access.resourceIndex, CompileRange{0, shape.mips, 0, shape.slices}, access.write);
    }
}

std::span<const PreparedBackingState> OrderBackings(
    const Schedule& graph, std::span<const PreparedBackingState> resources) {
    if (!graph.structure)
        throw std::invalid_argument("Incomplete backing access input");
    if (resources.size() != graph.structure->resourceIDs.size())
        throw std::invalid_argument("Incomplete prepared backing input");
    // BackingStateAdmissionLedger::Prepare validates the compiler order once
    // for the frame before the access and alias ledgers consume the same span.
    return resources;
}

void AppendWait(std::vector<ExecutionTimelinePoint>& waits, ExecutionTimelinePoint point,
    uint64_t consumerTimeline) {
    if (!point.timeline || !point.value || point.timeline == consumerTimeline) return;
    auto found = std::find_if(waits.begin(), waits.end(),
        [&](const auto& wait) { return wait.timeline == point.timeline; });
    if (found == waits.end()) waits.push_back(point);
    else found->value = (std::max)(found->value, point.value);
}
}

uint64_t BackingAccessAdmissionLedger::OpenStream(uint32_t batches) {
    const auto stream = m_nextStream++;
    auto& producers = m_streams[stream].producers;
    producers.reserve(batches);
    for (uint32_t batch = 0; batch < batches; ++batch) {
        uint32_t id = 0;
        if (!m_freeProducers.empty()) {
            id = m_freeProducers.back();
            m_freeProducers.pop_back();
            m_producers[id] = {};
        } else {
            id = static_cast<uint32_t>(m_producers.size());
            m_producers.emplace_back();
        }
        producers.push_back(id);
    }
    return stream;
}

void BackingAccessAdmissionLedger::CloseStream(uint64_t stream) {
    const auto found = m_streams.find(stream);
    if (found == m_streams.end()) return;
    for (const auto id : found->second.producers) m_producers[id].closed = true;
    m_closedProducers += found->second.producers.size();
    m_streams.erase(found);
    if (m_closedProducers >= 1024) FixClosedProducers();
}

bool BackingAccessAdmissionLedger::FoldClosed(std::vector<AccessRef>& refs) const {
    bool fixed = false;
    for (auto& ref : refs) {
        if (!ref.producer || !m_producers[ref.producer].closed) continue;
        ref = {0, m_producers[ref.producer].signal};
        fixed = true;
    }
    if (!fixed) return false;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (refs[i].producer) continue;
        for (size_t j = refs.size(); j-- > i + 1;)
            if (!refs[j].producer && refs[j].point.timeline == refs[i].point.timeline) {
                refs[i].point.value = (std::max)(refs[i].point.value, refs[j].point.value);
                refs.erase(refs.begin() + static_cast<std::ptrdiff_t>(j));
            }
    }
    return true;
}

void BackingAccessAdmissionLedger::FixClosedProducers() {
    uint64_t change = 0;
    m_accesses.ForEach([&](uint64_t, AccessGrid& grid) {
        bool changed = false, writersChanged = false;
        for (auto& cell : grid.cells) {
            if (FoldClosed(cell.writers)) changed = writersChanged = true;
            if (FoldClosed(cell.readers)) changed = true;
        }
        if (!changed) return;
        if (!change) change = ++m_changes;
        grid.changedIn = change;
        if (writersChanged) grid.writersChangedIn = change;
    });
    for (uint32_t id = 1; id < m_producers.size(); ++id)
        if (m_producers[id].closed) {
            m_producers[id] = {};
            m_freeProducers.push_back(id);
        }
    m_closedProducers = 0;
}

namespace {
// Adds an access to a cell's writers or readers: a producer once, a fixed point as the latest of its timeline. True when it
// changed them.
bool AddAccess(std::vector<AccessRef>& refs, const AccessRef& ref) {
    if (ref.producer) {
        if (std::ranges::find(refs, ref) != refs.end()) return false;
        refs.push_back(ref);
        return true;
    }
    const auto found = std::ranges::find_if(refs,
        [&](const AccessRef& other) { return !other.producer && other.point.timeline == ref.point.timeline; });
    if (found == refs.end()) {
        refs.push_back(ref);
        return true;
    }
    if (found->point.value >= ref.point.value) return false;
    found->point = ref.point;
    return true;
}
}

void BackingAccessAdmissionLedger::CommitWholeWrite(rhi::ResourceHandle resource, const CompileResourceShape& shape,
    ExecutionTimelinePoint point) {
    if (!point.timeline || !point.value) throw std::invalid_argument("Unsubmitted hazard point");
    bool inserted = false;
    auto& grid = m_accesses.Emplace(Key(resource), &inserted);
    if (inserted) {
        grid.shape = shape;
        grid.cells.resize(size_t{shape.mips} * shape.slices);
    } else if (grid.shape != shape) {
        throw std::invalid_argument("Backing access shape changed without identity change");
    }
    for (auto& cell : grid.cells)
        if (AddAccess(cell.writers, {0, point})) FoldClosed(cell.writers);
    grid.changedIn = grid.writersChangedIn = ++m_changes;
}

void BackingAccessAdmissionLedger::AppendIncomingWaits(const Schedule& graph,
    std::span<const PreparedBackingState> resources,
    std::span<const ExecutionTimelinePoint> queues,
    std::vector<std::vector<ExecutionTimelinePoint>>& incoming, uint64_t backingSet, AccessPrediction* capture) const {
    BT_ZONE_SCOPE("ORG.Execution.ResolveCrossFrameHazards");
    if (incoming.size() != graph.batches.size() || queues.size() != graph.structure->queues.size())
        throw std::invalid_argument("Invalid cross-frame hazard dimensions");
    const auto ordered = OrderBackings(graph, resources);
    if (graph.incomingBoundaryAccessesByBatch.size() != graph.batches.size())
        throw std::invalid_argument("Compiled graph has no boundary access stream");
    auto& resolved = m_accesses.Resolve(resources, backingSet);
    // A capture lists each resource once (taken: 1 listed, 3 also written), and each batch's sources once. A producer is found
    // listed by its mark, a fixed point by a search among the batch's fixed points (there are few).
    std::vector<uint8_t> taken;
    if (capture) {
        capture->valid = false;
        capture->generation = m_changes;
        capture->entries.clear();
        capture->consumers.resize(graph.batches.size());
        capture->waits.assign(graph.batches.size(), {});
        taken.assign(ordered.size(), 0);
    }
    if (m_producerMarks.size() < m_producers.size()) m_producerMarks.resize(m_producers.size(), 0);
    uint64_t waitsAdded = 0;
    for (uint32_t batchIndex = 0; batchIndex < graph.batches.size(); ++batchIndex) {
        const auto& batch = graph.batches[batchIndex];
        const auto consumerTimeline = queues[batch.queue].timeline;
        const auto before = incoming[batchIndex].size();
        const uint64_t mark = ++m_mark;
        if (capture) capture->consumers[batchIndex] = consumerTimeline;
        // Each producer once per batch; fixed points merge in AppendWait (the latest per timeline).
        const auto add = [&](const AccessRef& ref) {
            if (ref.producer) {
                if (m_producerMarks[ref.producer] == mark) return;
                m_producerMarks[ref.producer] = mark;
            }
            const auto point = PointOf(ref);
            AppendWait(incoming[batchIndex], point, consumerTimeline);
            if (!capture || !point.timeline || !point.value || point.timeline == consumerTimeline) return;
            auto& sources = capture->waits[batchIndex];
            if (!ref.producer && std::ranges::find(sources, ref) != sources.end()) return;
            sources.push_back(ref);
        };
        for (const auto& access : graph.incomingBoundaryAccessesByBatch[batchIndex]) {
            const auto resourceIndex = access.resource;
            const bool write = access.state.write;
            if (!ordered[resourceIndex].resource.valid()) continue;
            auto*& grid = resolved[resourceIndex];
            if (!grid) grid = const_cast<AccessGrid*>(m_accesses.Find(Key(ordered[resourceIndex].resource)));
            if (capture) {
                if (!taken[resourceIndex]) capture->entries.push_back({resourceIndex, grid != nullptr, false});
                taken[resourceIndex] |= write ? 3 : 1;
            }
            if (!grid) continue;
            if (grid->shape != ordered[resourceIndex].shape)
                throw std::invalid_argument("Backing access shape changed without identity change");
            Visit(grid->shape, access.range, [&](uint32_t mip, uint32_t slice) {
                const auto& cell = grid->cells[CellIndex(grid->shape, mip, slice)];
                for (const auto& writer : cell.writers) add(writer);
                if (write) for (const auto& reader : cell.readers) add(reader);
            });
        }
        waitsAdded += incoming[batchIndex].size() - before;
    }
    if (capture) {
        for (auto& entry : capture->entries) entry.readers = taken[entry.resource] == 3;
        capture->valid = true;
    }
    BT_PLOT("ORG.Execution.CrossFrameHazardWaits", static_cast<int64_t>(waitsAdded));
    if (waitsAdded) basic_telemetry::AddCounter(
        "ORG.Execution.CrossFrameHazardWaits", static_cast<int64_t>(waitsAdded));
}

bool BackingAccessAdmissionLedger::PredictedWaits(AccessPrediction& prediction, const Schedule& graph,
    std::span<const PreparedBackingState> resources,
    std::span<const ExecutionTimelinePoint> queues,
    std::vector<std::vector<ExecutionTimelinePoint>>& incoming, uint64_t backingSet) const {
    BT_ZONE_SCOPE("ORG.Execution.PredictedCrossFrameHazards");
    if (!prediction.valid || prediction.waits.size() != graph.batches.size() || incoming.size() != graph.batches.size()
        || queues.size() != graph.structure->queues.size())
        return false;
    for (uint32_t batchIndex = 0; batchIndex < graph.batches.size(); ++batchIndex)
        if (prediction.consumers[batchIndex] != queues[graph.batches[batchIndex].queue].timeline) return false;
    // Something changed since the capture was last checked: it holds while none of its grids did (a grid made or gone counts).
    if (prediction.generation != m_changes) {
        auto& resolved = m_accesses.Resolve(resources, backingSet);
        for (const auto& entry : prediction.entries) {
            if (entry.resource >= resolved.size()) return false;
            auto*& grid = resolved[entry.resource];
            if (!grid) grid = const_cast<AccessGrid*>(m_accesses.Find(Key(resources[entry.resource].resource)));
            if (!grid) {
                if (entry.present) return false;
                continue;
            }
            if (!entry.present || (entry.readers ? grid->changedIn : grid->writersChangedIn) > prediction.generation) return false;
        }
        prediction.generation = m_changes;
    }
    uint64_t waitsAdded = 0;
    for (uint32_t batchIndex = 0; batchIndex < graph.batches.size(); ++batchIndex) {
        const auto consumerTimeline = queues[graph.batches[batchIndex].queue].timeline;
        const auto before = incoming[batchIndex].size();
        for (const auto& ref : prediction.waits[batchIndex]) AppendWait(incoming[batchIndex], PointOf(ref), consumerTimeline);
        waitsAdded += incoming[batchIndex].size() - before;
    }
    BT_PLOT("ORG.Execution.CrossFrameHazardWaits", static_cast<int64_t>(waitsAdded));
    if (waitsAdded) basic_telemetry::AddCounter(
        "ORG.Execution.CrossFrameHazardWaits", static_cast<int64_t>(waitsAdded));
    return true;
}

void BackingAccessAdmissionLedger::AppendBoundaryAccessWaits(const Schedule& graph,
    std::span<const PreparedBackingState> resources, std::span<const uint8_t> selected, ResourceWaits& out, uint64_t backingSet) const {
    BT_ZONE_SCOPE("ORG.Execution.ResolveBoundaryAccessWaits");
    const auto ordered = OrderBackings(graph, resources);
    if (out.size() != graph.batches.size() || graph.incomingBoundaryAccessesByBatch.size() != graph.batches.size()
        || selected.size() != ordered.size())
        throw std::invalid_argument("Invalid boundary access wait dimensions");
    auto& resolved = m_accesses.Resolve(resources, backingSet);
    if (m_producerMarks.size() < m_producers.size()) m_producerMarks.resize(m_producers.size(), 0);
    for (uint32_t batchIndex = 0; batchIndex < graph.batches.size(); ++batchIndex) {
        auto& waits = out[batchIndex];
        for (const auto& access : graph.incomingBoundaryAccessesByBatch[batchIndex]) {
            const auto resourceIndex = access.resource;
            if (!selected[resourceIndex] || !ordered[resourceIndex].resource.valid()) continue;
            auto*& grid = resolved[resourceIndex];
            if (!grid) grid = const_cast<AccessGrid*>(m_accesses.Find(Key(ordered[resourceIndex].resource)));
            if (!grid || grid->shape != ordered[resourceIndex].shape) continue;
            // One entry per timeline among this access's own: another access of the resource may add the same timeline again, which
            // the reader merges (the latest value per timeline). Searching every earlier entry would cost the batch's accesses squared.
            const size_t first = waits.size();
            const uint64_t mark = ++m_mark;
            const auto append = [&](const AccessRef& ref) {
                if (ref.producer) {
                    if (m_producerMarks[ref.producer] == mark) return;
                    m_producerMarks[ref.producer] = mark;
                }
                const auto point = PointOf(ref);
                if (!point.timeline || !point.value) return;
                for (size_t i = first; i < waits.size(); ++i)
                    if (waits[i].second.timeline == point.timeline) {
                        waits[i].second.value = (std::max)(waits[i].second.value, point.value);
                        return;
                    }
                waits.push_back({resourceIndex, point});
            };
            Visit(grid->shape, access.range, [&](uint32_t mip, uint32_t slice) {
                const auto& cell = grid->cells[CellIndex(grid->shape, mip, slice)];
                for (const auto& writer : cell.writers) append(writer);
                for (const auto& reader : cell.readers) append(reader);
            });
        }
    }
}

void BackingAccessAdmissionLedger::Commit(const Schedule& graph,
    std::span<const PreparedBackingState> resources,
    const GraphExecutionTimeline& execution, uint32_t batchCount, uint64_t backingSet, uint64_t stream) {
    BT_ZONE_SCOPE("ORG.Execution.CommitCrossFrameHazards");
    if (execution.batches.size() != graph.batches.size())
        throw std::invalid_argument("Invalid submitted hazard dimensions");
    const auto ordered = OrderBackings(graph, resources);
    if (graph.boundaryAccessesByBatch.size() != graph.batches.size())
        throw std::invalid_argument("Compiled graph has no boundary access stream");
    Stream* open = nullptr;
    // A stream closed since the admission (its executable admitted again with other backings first) commits fixed points.
    if (const auto found = stream ? m_streams.find(stream) : m_streams.end(); found != m_streams.end()) {
        if (found->second.producers.size() != graph.batches.size())
            throw std::invalid_argument("Commit to an access stream of other batches");
        open = &found->second;
    }
    batchCount = (std::min)(batchCount, static_cast<uint32_t>(graph.batches.size()));
    // A stream's batch moves its producer's latest signal, which every cell the stream touched names.
    const auto moveProducer = [&](uint32_t batchIndex) {
        const auto signal = execution.batches[batchIndex].signal;
        if (!signal.timeline || !signal.value) throw std::invalid_argument("Unsubmitted hazard point");
        if (!open) return AccessRef{0, signal};
        const AccessRef ref{open->producers[batchIndex], {}};
        auto& producer = m_producers[ref.producer];
        if (producer.signal.timeline && producer.signal.timeline != signal.timeline)
            throw std::logic_error("A stream's batch signalled another timeline");
        producer.signal = signal;
        return ref;
    };
    // The stream's last walk covers this commit (Stream): its cells name its producers already, so only their signals move.
    const bool sameWalk = open && backingSet && open->graph == &graph && open->backingSet == backingSet
        && open->tableGeneration == m_accesses.Generation();
    if (sameWalk && batchCount <= open->batchCount) {
        for (uint32_t batchIndex = 0; batchIndex < batchCount; ++batchIndex) moveProducer(batchIndex);
        return;
    }
    // The walk: each access's cells take the commit's references.
    {
        BT_ZONE_SCOPE("ORG.Execution.CommitCrossFrameWalk");
        basic_telemetry::AddCounter("ORG.Execution.CrossFrameCommitWalks");
        auto& resolved = m_accesses.Resolve(resources, backingSet);
        uint64_t change = 0;  // this commit's change count, taken at its first change
        const auto changed = [&](AccessGrid& grid, bool writers) {
            if (!change) change = ++m_changes;
            grid.changedIn = change;
            if (writers) grid.writersChangedIn = change;
        };
        for (uint32_t batchIndex = 0; batchIndex < batchCount; ++batchIndex) {
            const auto ref = moveProducer(batchIndex);
            for (const auto& access : graph.boundaryAccessesByBatch[batchIndex]) {
                const auto resourceIndex = access.resource;
                const bool write = access.state.write;
                const auto& backing = ordered[resourceIndex];
                if (!backing.resource.valid()) continue;
                bool inserted = false;
                auto*& entry = resolved[resourceIndex];
                if (!entry) entry = &m_accesses.Emplace(Key(backing.resource), &inserted);
                auto& grid = *entry;
                if (inserted) {
                    grid.shape = backing.shape;
                    grid.cells.resize(size_t{grid.shape.mips} * grid.shape.slices);
                    changed(grid, true);
                } else if (grid.shape != backing.shape) {
                    throw std::invalid_argument("Backing access shape changed without identity change");
                }
                bool grew = false;
                Visit(grid.shape, access.range, [&](uint32_t mip, uint32_t slice) {
                    auto& cell = grid.cells[CellIndex(grid.shape, mip, slice)];
                    auto& refs = write ? cell.writers : cell.readers;
                    if (!AddAccess(refs, ref)) return;
                    // A new reference (a stream's first walk, after a rebuild): closed producers' references become points, so
                    // a cell holds the open producers and a point per timeline, however many streams came and went.
                    FoldClosed(refs);
                    grew = true;
                });
                if (grew) changed(grid, write);
            }
        }
        if (open) {
            open->batchCount = sameWalk ? (std::max)(open->batchCount, batchCount) : batchCount;
            open->graph = &graph;
            open->backingSet = backingSet;
            open->tableGeneration = m_accesses.Generation();
        }
    }
}

namespace {
bool Overlaps(uint64_t lhsBegin, uint64_t lhsEnd, uint64_t rhsBegin, uint64_t rhsEnd) {
    return (std::max)(lhsBegin, rhsBegin) < (std::min)(lhsEnd, rhsEnd);
}
}

const AliasAccessAdmissionLedger::OccupantRange* AliasAccessAdmissionLedger::OwnRange(
    const Heap& heap, const PreparedBackingState& resource) {
    const auto found = heap.occupantByHandle.find(Key(resource.resource));
    if (found == heap.occupantByHandle.end()) return nullptr;
    const uint64_t end = resource.aliasOffset + resource.aliasSize;
    for (const auto& range : heap.occupants[found->second].ranges)
        if (range.begin == resource.aliasOffset && range.end == end) return &range;
    return nullptr;
}

template<class Fn>
bool AliasAccessAdmissionLedger::ForEachConflict(const PreparedBackingState& resource, Fn&& fn) const {
    if (!resource.aliasHeapIdentity || !resource.aliasSize) return false;
    const auto found = m_heaps.find(resource.aliasHeapIdentity);
    if (found == m_heaps.end()) return false;
    const auto& heap = found->second;
    const auto* range = OwnRange(heap, resource);
    const uint64_t own = range ? range->sequence : 0;
    bool conflicts = range && range->overwritten;
    const uint64_t end = resource.aliasOffset + resource.aliasSize;
    for (const auto& occupant : heap.occupants) {
        if (SameHandle(occupant.handle, resource.resource)) continue;
        for (const auto& range : occupant.ranges) {
            if (range.sequence <= own || !Overlaps(resource.aliasOffset, end, range.begin, range.end)) continue;
            conflicts = true;
            fn(occupant);
            break;
        }
    }
    return conflicts;
}

std::vector<rhi::ResourceHandle> AliasAccessAdmissionLedger::Resolve(const Schedule& graph,
    std::span<const PreparedBackingState> resources,
    std::span<const ExecutionTimelinePoint> queues,
    std::vector<std::vector<ExecutionTimelinePoint>>& incoming) const {
    BT_ZONE_SCOPE("ORG.Execution.ResolveAliasHazards");
    if (incoming.size() != graph.batches.size() || queues.size() != graph.structure->queues.size())
        throw std::invalid_argument("Invalid alias hazard dimensions");
    const auto ordered = OrderBackings(graph, resources);
    if (graph.aliasFirstResourcesByBatch.size() != graph.batches.size()
        || graph.aliasFinalResourcesByBatch.size() != graph.batches.size())
        throw std::invalid_argument("Compiled graph has no alias use streams");
    // One conflict scan per resource gives both its waits and its activation.
    enum : uint8_t { kUnseen, kClear, kConflicts };
    std::vector<uint8_t> seen(ordered.size(), kUnseen);
    uint64_t waitsAdded = 0, overlapsFound = 0;
    for (uint32_t batchIndex = 0; batchIndex < graph.batches.size(); ++batchIndex) {
        const auto consumerTimeline = queues[graph.batches[batchIndex].queue].timeline;
        const auto before = incoming[batchIndex].size();
        for (const auto resourceIndex : graph.aliasFirstResourcesByBatch[batchIndex]) {
            const bool conflicts = ForEachConflict(ordered[resourceIndex], [&](const Occupant& occupant) {
                ++overlapsFound;
                for (const auto point : occupant.accesses)
                    AppendWait(incoming[batchIndex], point, consumerTimeline);
            });
            seen[resourceIndex] = conflicts ? kConflicts : kClear;
        }
        waitsAdded += incoming[batchIndex].size() - before;
    }
    std::vector<rhi::ResourceHandle> activated;
    for (size_t index = 0; index < ordered.size(); ++index) {
        const auto& resource = ordered[index];
        if (!resource.aliasHeapIdentity || !resource.aliasSize) continue;
        // A resource no batch uses first still activates when it replaces an occupant.
        if (seen[index] == kUnseen && ForEachConflict(resource, [](const Occupant&) {})) seen[index] = kConflicts;
        if (seen[index] == kConflicts) activated.push_back(resource.resource);
    }
    BT_PLOT("ORG.Execution.AliasHazardWaits", static_cast<int64_t>(waitsAdded));
    BT_PLOT("ORG.Execution.AliasOverlaps", static_cast<int64_t>(overlapsFound));
    BT_PLOT("ORG.Execution.AliasActivations", static_cast<int64_t>(activated.size()));
    if (waitsAdded) basic_telemetry::AddCounter(
        "ORG.Execution.AliasHazardWaits", static_cast<int64_t>(waitsAdded));
    if (!activated.empty()) basic_telemetry::AddCounter(
        "ORG.Execution.AliasActivations", static_cast<int64_t>(activated.size()));
    return activated;
}

void AliasAccessAdmissionLedger::Commit(const Schedule& graph,
    std::span<const PreparedBackingState> resources,
    const GraphExecutionTimeline& execution, uint32_t batchCount, std::span<const uint32_t> unmoved) {
    BT_ZONE_SCOPE("ORG.Execution.CommitAliasHazards");
    if (execution.batches.size() != graph.batches.size())
        throw std::invalid_argument("Invalid submitted alias dimensions");
    const auto ordered = OrderBackings(graph, resources);
    if (graph.aliasFinalResourcesByBatch.size() != graph.batches.size())
        throw std::invalid_argument("Compiled graph has no alias final-use stream");
    batchCount = (std::min)(batchCount, static_cast<uint32_t>(graph.batches.size()));
    for (uint32_t batchIndex = 0; batchIndex < batchCount; ++batchIndex) {
        const auto signal = execution.batches[batchIndex].signal;
        if (!signal.timeline || !signal.value) throw std::invalid_argument("Unsubmitted alias point");
        for (const auto resourceIndex : graph.aliasFinalResourcesByBatch[batchIndex]) {
            const auto& resource = ordered[resourceIndex];
            if (!resource.aliasHeapIdentity || !resource.aliasSize) continue;
            // No running pass touched it and its barriers were left out: another occupant may still hold the bytes.
            if (std::binary_search(unmoved.begin(), unmoved.end(), resourceIndex)) continue;
            if (resource.aliasHeap) m_heapOwners[resource.aliasHeapIdentity] = resource.aliasHeap;
            auto& heap = m_heaps[resource.aliasHeapIdentity];
            const auto key = Key(resource.resource);
            auto slot = heap.occupantByHandle.find(key);
            if (slot == heap.occupantByHandle.end()) {
                slot = heap.occupantByHandle.emplace(key, static_cast<uint32_t>(heap.occupants.size())).first;
                heap.occupants.push_back({resource.resource, {}, {}});
                m_heapOf[key] = resource.aliasHeapIdentity;
            }
            auto& occupant = heap.occupants[slot->second];
            const uint64_t end = resource.aliasOffset + resource.aliasSize;
            const auto sequence = ++m_sequence;
            auto range = std::find_if(occupant.ranges.begin(), occupant.ranges.end(), [&](const auto& existing) {
                return existing.begin == resource.aliasOffset && existing.end == end;
            });
            if (range == occupant.ranges.end()) occupant.ranges.push_back({resource.aliasOffset, end, sequence});
            else *range = {resource.aliasOffset, end, sequence};
            auto point = std::find_if(occupant.accesses.begin(), occupant.accesses.end(),
                [&](const auto& existing) { return existing.timeline == signal.timeline; });
            if (point == occupant.accesses.end()) occupant.accesses.push_back(signal);
            else if (point->value < signal.value) *point = signal;
        }
    }
}

} // namespace org::compiler
