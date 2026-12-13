#include "Resources/Mover.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <rhi_allocator.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeviceManager.h"
#include "OpenRenderGraph/ThreadIdentity.h"
#include "Resources/AllocationRelease.h"
#include "Resources/BackedResource.h"
#include "Resources/BlockReport.h"
#include "Resources/Buffers/DynamicBufferBase.h"
#include "Resources/GPUBacking/GPUTextureBacking.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Resources/PixelBuffer.h"
#include "Resources/Resource.h"

namespace org::relocation {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kLogSeconds = 10.0;
// The first batches are logged one by one.
constexpr uint32_t kBatchesLogged = 12;

uint64_t HeapKey(rhi::HeapHandle heap) noexcept { return (uint64_t{heap.index} << 32) | heap.generation; }

double MillisecondsSince(Clock::time_point from) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

// What VisitBlocks reports. Under the read lock, one block at a time, only the allocation pointers and sizes are copied; the records are
// read after, while the ReleaseHold keeps every free waiting. Only plain values and weak owners: a strong reference taken here could
// be the last one, and the resource would go on this thread.
struct Snapshot {
    struct Block {
        uint32_t vector = 0;
        rhi::HeapHandle heap{};
        uint64_t size = 0;
        uint32_t first = 0, count = 0;  // its allocations in `allocations`
        bool spillPool = false, draining = false;
    };
    struct Allocation {
        const rhi::ma::Allocation* allocation = nullptr;  // read only while the ReleaseHold lives
        const RelocationRecord* record = nullptr;  // identity only after the ReleaseHold ends
        std::weak_ptr<Resource> owner;
        std::weak_ptr<IReversion> reversion;  // the owner's re-version, when its record names one
        uint64_t size = 0;
        Class cls = Class::Pinned;
        bool movedAway = false;
    };
    std::vector<Block> blocks;
    std::vector<Allocation> allocations;
    bool failed = false;
};

void VisitBlock(void* context, const rhi::ma::BlockVisit& block, const rhi::ma::BlockAllocationVisit* allocations, uint32_t count) {
    auto& snapshot = *static_cast<Snapshot*>(context);
    if (snapshot.failed) return;
    try {
        snapshot.blocks.push_back({ block.vector, block.heap, block.size, static_cast<uint32_t>(snapshot.allocations.size()), count,
            block.spillPool, block.draining });
        for (uint32_t i = 0; i < count; ++i) {
            Snapshot::Allocation entry;
            entry.allocation = allocations[i].allocation;
            entry.size = allocations[i].size;
            snapshot.allocations.push_back(std::move(entry));
        }
    } catch (...) {
        snapshot.failed = true;
    }
}

// The heap a new backing's allocation lives in. Invalid for a committed allocation, which is in no block.
rhi::HeapHandle NewHeapOf(Relocation& relocation) noexcept {
    if (relocation.nextHeap.valid())
        return relocation.nextHeap;
    rhi::ma::Allocation* allocation = nullptr;
    if (relocation.nextTexture) allocation = relocation.nextTexture->GetAllocation();
    else if (relocation.nextBuffer) allocation = relocation.nextBuffer->GetAllocation();
    return allocation ? allocation->GetHeap() : rhi::HeapHandle{};
}

} // namespace

// One batch, as the worker publishes it.
struct Mover::Batch {
    std::vector<Relocation> moves;
    // What the commit drops on the owner thread: references the worker took, and moves it prepared and then dropped. No resource
    // goes on the worker.
    std::vector<std::shared_ptr<Resource>> keep;
    std::vector<std::shared_ptr<IReversion>> keepReversions;
    std::vector<Relocation> dropped;
    // The plan.
    uint32_t vectors = 0;          // block vectors compacted
    uint32_t blocks = 0;           // device-local blocks in the snapshot
    uint64_t blockBytes = 0;
    uint64_t slackBytes = 0;       // free space inside them, the ranges moves left counted as free
    uint32_t sourceBlocks = 0;
    uint64_t sourceLiveBytes = 0;
    uint32_t planned = 0;          // allocations planned
    uint32_t drainingPlanned = 0;  // of them, from the spill pool's draining blocks
    uint32_t misplaced = 0;        // new backings in a source block or a new block
    std::array<uint32_t, static_cast<size_t>(IgnoreReason::Count)> ignored{};
    uint64_t visitHoldMicros = 0;  // the longest hold of one block vector's read lock
    double planMilliseconds = 0;   // the snapshot and the choice
    double prepareMilliseconds = 0;
};

// The owner thread's figures since the last log line.
struct Mover::Totals {
    Clock::time_point since = Clock::now();
    uint64_t batches = 0, planned = 0, prepared = 0, moved = 0, movedBytes = 0, skipped = 0, misplaced = 0;
    std::array<uint64_t, static_cast<size_t>(IgnoreReason::Count)> ignored{};
    uint32_t blocksFirst = 0, blocksLast = 0;
    uint64_t slackFirst = 0, slackLast = 0;
    uint64_t visitHoldMicrosMax = 0;
    double planMillisecondsMax = 0, prepareMillisecondsMax = 0;
    uint64_t batchesLogged = 0;
};

Mover& Mover::Get() {
    // Never destroyed: the service holds it as a source.
    static auto* mover = new Mover();
    return *mover;
}

Mover::Mover() : m_totals(std::make_unique<Totals>()) {}

Mover::~Mover() { Stop(); }

void Mover::Start(const MoverSettings& settings) {
    Stop();
    m_settings = settings;
    if (!m_registered) {
        // The service holds sources by shared_ptr. The mover is never destroyed, so the pointer does not own it.
        Service::Get().AddSource(std::shared_ptr<IRelocationSource>(this, [](IRelocationSource*) {}));
        m_registered = true;
    }
    spdlog::info("ORG relocation: the mover is on: Static backings move during play, at most {} MB and {} moves a commit, looked at every {} ms, "
                 "where a block vector has over {} MB and {:.0f} % free inside its blocks{}",
        settings.maxBytesPerBatch >> 20, settings.maxMovesPerBatch, settings.periodMilliseconds, settings.minSlackBytes >> 20,
        settings.minSlackFraction * 100.0, settings.moveBuffers ? "; buffers move too" : "; textures only");
    m_worker = std::jthread([this](std::stop_token stop) { Run(stop); });
}

void Mover::Stop() {
    if (m_worker.joinable()) {
        m_worker.request_stop();
        m_worker.join();
    }
    // A batch never taken holds new backings and references: they go here, on the owner thread. So does a taken batch no commit
    // adopted, and a restarted worker plans again.
    delete m_ready.exchange(nullptr, std::memory_order_acq_rel);
    m_taken.reset();
    m_inFlight.store(false, std::memory_order_release);
}

void Mover::Run(std::stop_token stop) {
    NameCurrentThread(L"ORG relocation mover");
    SetCurrentThreadPriority(ThreadPriority::BelowNormal);
    const auto period = std::chrono::milliseconds((std::max)(m_settings.periodMilliseconds, 10u));
    auto nextLook = Clock::now() + period;
    auto restUntil = Clock::time_point{};
    uint32_t blocksAtLastBatch = 0;
    uint32_t batchesWithoutFreedBlock = 0;
    while (!stop.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto now = Clock::now();
        if (now < nextLook || now < restUntil) continue;
        nextLook = now + period;
        // One batch at a time: published and not taken, or taken and not adopted.
        if (m_ready.load(std::memory_order_acquire) || m_inFlight.load(std::memory_order_acquire)) continue;
        std::unique_ptr<Batch> batch;
        try {
            batch = Plan();
        } catch (const std::exception& error) {
            static std::atomic<uint32_t> logged{0};
            if (logged.fetch_add(1) < 8) spdlog::error("ORG relocation: the mover's plan failed: {}", error.what());
        }
        if (!batch) continue;
        if (!batch->moves.empty()) {
            // Blocks freed since the last batch: the old ranges of the last one are freed once the GPU is past it. A batch planned
            // only from the spill pool's draining blocks makes progress whatever the block count does: new allocations avoid those
            // blocks, so each move brings one nearer to empty, while streaming may add blocks elsewhere meanwhile.
            if (batch->drainingPlanned == batch->planned)
                batchesWithoutFreedBlock = 0;
            else if (blocksAtLastBatch && batch->blocks >= blocksAtLastBatch)
                ++batchesWithoutFreedBlock;
            else batchesWithoutFreedBlock = 0;
            blocksAtLastBatch = batch->blocks;
            if (batchesWithoutFreedBlock >= m_settings.batchesWithoutFreedBlock) {
                spdlog::info("ORG relocation: the mover rests {} s: {} batches in a row left {} device-local blocks", m_settings.restSeconds,
                    batchesWithoutFreedBlock, batch->blocks);
                restUntil = Clock::now() + std::chrono::seconds(m_settings.restSeconds);
                batchesWithoutFreedBlock = 0;
                blocksAtLastBatch = 0;
            }
        }
        m_ready.store(batch.release(), std::memory_order_release);
    }
}

std::unique_ptr<Mover::Batch> Mover::Plan() {
    BT_ZONE_SCOPE("ORG.Relocation.Mover.Plan");
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) return nullptr;
    const auto& settings = m_settings;
    const auto planStart = Clock::now();
    auto batch = std::make_unique<Batch>();

    // 0. The spill pool's plan: the allocator marks its sparsest blocks draining, and new allocations avoid them.
    if (settings.spillDrain) {
        rhi::ma::DrainReport d;
        if (allocator->PlanSpillDrain(*settings.spillDrain, d)) {
            m_spill.blocks.store(d.blocks, std::memory_order_relaxed);
            m_spill.blockBytes.store(d.blockBytes, std::memory_order_relaxed);
            m_spill.usedBytes.store(d.usedBytes, std::memory_order_relaxed);
            m_spill.draining.store(d.draining, std::memory_order_relaxed);
            m_spill.drainingUsedBytes.store(d.drainingUsedBytes, std::memory_order_relaxed);
            m_spill.drainedBlocks.store(d.drainedBlocks, std::memory_order_relaxed);
            m_spill.drainedBytes.store(d.drainedBytes, std::memory_order_relaxed);
            m_spill.planned.store(true, std::memory_order_release);
        }
    }

    // 1. The snapshot. The hold keeps every free waiting, so each allocation and record listed lives through it. A block vector's
    // read lock is held only while one block is listed.
    static thread_local size_t lastBlocks = 64, lastAllocations = 4096;
    Snapshot snapshot;
    snapshot.blocks.reserve(lastBlocks + lastBlocks / 4);
    snapshot.allocations.reserve(lastAllocations + lastAllocations / 4);
    {
        ReleaseHold hold;
        batch->visitHoldMicros = allocator->VisitBlocks(rhi::MemorySegmentGroup::Local, &VisitBlock, &snapshot);
        if (snapshot.failed) return nullptr;
        // Off the allocator's locks: no allocation is freed while the hold lives, and a record goes only after its allocation.
        for (auto& entry : snapshot.allocations) {
            const auto* record = entry.allocation ? entry.allocation->GetOwnerRecord<RelocationRecord>() : nullptr;
            entry.allocation = nullptr;
            if (!record) continue;
            entry.record = record;
            entry.cls = record->GetClass();
            entry.movedAway = record->MovedAway();
            entry.owner = record->OwnerWeak();
            entry.reversion = record->ReversionWeak();
        }
    }
    lastBlocks = snapshot.blocks.size();
    lastAllocations = snapshot.allocations.size();

    // 2. The choice, per block vector: the sparsest blocks whose live allocations may all move now, while the other blocks' free
    // space takes them with room to spare. Ranges a move left count as free: they are freed once the GPU is past the move.
    struct BlockPlan {
        uint32_t index = 0;
        uint64_t live = 0;
        uint32_t liveCount = 0;
        bool movable = true;
    };
    // A live allocation that may move now.
    const auto mayMove = [](const Snapshot::Allocation& allocation) {
        return allocation.record && allocation.cls == Class::ReadOnly && !allocation.owner.expired();
    };
    std::unordered_map<uint32_t, std::vector<BlockPlan>> byVector;
    std::unordered_set<uint32_t> spillVectors;
    for (uint32_t b = 0; b < snapshot.blocks.size(); ++b) {
        const auto& block = snapshot.blocks[b];
        if (block.spillPool)
            spillVectors.insert(block.vector);
        else if (settings.spillPoolOnly)
            continue;
        BlockPlan plan{b};
        for (uint32_t a = block.first; a < block.first + block.count; ++a) {
            const auto& allocation = snapshot.allocations[a];
            if (allocation.record && allocation.movedAway) continue;
            plan.live += allocation.size;
            ++plan.liveCount;
            if (!mayMove(allocation))
                plan.movable = false;
        }
        batch->blocks++;
        batch->blockBytes += block.size;
        batch->slackBytes += block.size - (std::min)(plan.live, block.size);
        byVector[block.vector].push_back(plan);
    }
    struct Chosen {
        uint32_t allocation = 0;
        uint32_t vector = 0;
    };
    std::vector<Chosen> chosen;
    std::unordered_set<uint32_t> sourceBlocks;
    // Per vector: its heaps in the snapshot, so a new backing in a block made since is told apart.
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> vectorHeaps;
    uint64_t bytes = 0;
    // The vectors with the most free space go first.
    // The spill pool, planned by the allocator: the sources are its draining blocks, and each of their allocations that may move goes,
    // whether or not the rest of its block may yet (a window becomes Static once it is shown). The other blocks took the draining
    // blocks' contents with room to spare when the plan chose them.
    if (settings.spillDrain)
        for (const auto vector : spillVectors) {
            if (bytes >= settings.maxBytesPerBatch || chosen.size() >= settings.maxMovesPerBatch)
                break;
            auto& blocks = byVector[vector];
            auto& heaps = vectorHeaps[vector];
            for (const auto& plan : blocks) heaps.insert(HeapKey(snapshot.blocks[plan.index].heap));
            std::vector<const BlockPlan*> sources;
            for (const auto& plan : blocks)
                if (snapshot.blocks[plan.index].draining && plan.liveCount)
                    sources.push_back(&plan);
            std::sort(sources.begin(), sources.end(), [](const BlockPlan* a, const BlockPlan* b) { return a->live < b->live; });
            bool any = false;
            for (const auto* source : sources) {
                const auto& block = snapshot.blocks[source->index];
                sourceBlocks.insert(source->index);
                ++batch->sourceBlocks;
                batch->sourceLiveBytes += source->live;
                for (uint32_t a = block.first; a < block.first + block.count; ++a) {
                    const auto& allocation = snapshot.allocations[a];
                    if (allocation.movedAway || !mayMove(allocation))
                        continue;
                    if (bytes >= settings.maxBytesPerBatch || chosen.size() >= settings.maxMovesPerBatch)
                        break;
                    chosen.push_back({a, vector});
                    ++batch->drainingPlanned;
                    bytes += allocation.size;
                    any = true;
                }
            }
            if (any)
                ++batch->vectors;
        }
    std::vector<std::pair<uint64_t, uint32_t>> vectors;
    for (const auto& [vector, blocks] : byVector) {
        if (settings.spillDrain && spillVectors.contains(vector))
            continue;
        uint64_t size = 0, live = 0;
        for (const auto& plan : blocks) {
            size += snapshot.blocks[plan.index].size;
            live += plan.live;
        }
        const uint64_t slack = size > live ? size - live : 0;
        if (blocks.size() < 2 || slack < settings.minSlackBytes || static_cast<double>(slack) < settings.minSlackFraction * static_cast<double>(size))
            continue;
        vectors.emplace_back(slack, vector);
    }
    std::sort(vectors.begin(), vectors.end(), std::greater<>());
    for (const auto& [slack, vector] : vectors) {
        if (bytes >= settings.maxBytesPerBatch || chosen.size() >= settings.maxMovesPerBatch) break;
        auto& blocks = byVector[vector];
        auto& heaps = vectorHeaps[vector];
        for (const auto& plan : blocks) heaps.insert(HeapKey(snapshot.blocks[plan.index].heap));
        std::vector<const BlockPlan*> sources;
        for (const auto& plan : blocks)
            if (plan.movable && plan.liveCount) sources.push_back(&plan);
        std::sort(sources.begin(), sources.end(), [](const BlockPlan* a, const BlockPlan* b) { return a->live < b->live; });
        // Free space outside the chosen sources: it shrinks as blocks become sources.
        uint64_t destinationFree = 0;
        for (const auto& plan : blocks) {
            const auto size = snapshot.blocks[plan.index].size;
            destinationFree += size - (std::min)(plan.live, size);
        }
        uint64_t vectorLive = 0;
        bool any = false;
        for (const auto* source : sources) {
            const auto& block = snapshot.blocks[source->index];
            const uint64_t blockFree = block.size - (std::min)(source->live, block.size);
            const uint64_t freeAfter = destinationFree - (std::min)(blockFree, destinationFree);
            // A quarter of the destination's free space is kept spare for fragmentation.
            if ((vectorLive + source->live) * 4 > freeAfter * 3) break;
            // The first source of a batch may go over the budget: its rest moves in the next batches.
            if (any && (bytes + source->live > settings.maxBytesPerBatch || chosen.size() + source->liveCount > settings.maxMovesPerBatch)) break;
            any = true;
            destinationFree = freeAfter;
            vectorLive += source->live;
            sourceBlocks.insert(source->index);
            ++batch->sourceBlocks;
            batch->sourceLiveBytes += source->live;
            for (uint32_t a = block.first; a < block.first + block.count; ++a) {
                const auto& allocation = snapshot.allocations[a];
                if (allocation.movedAway) continue;
                if (bytes >= settings.maxBytesPerBatch || chosen.size() >= settings.maxMovesPerBatch) break;
                chosen.push_back({a, vector});
                bytes += allocation.size;
            }
        }
        if (any) ++batch->vectors;
    }
    batch->planned = static_cast<uint32_t>(chosen.size());
    batch->planMilliseconds = MillisecondsSince(planStart);
    if (chosen.empty()) return nullptr;

    // 3. Preparation, off the owner thread: a new backing the allocator places, and the copy target. Short locks only (the
    // resource's backing mutex inside MakeGraphRelocation). Every strong reference taken here goes back with the batch.
    std::unordered_set<uint64_t> sourceHeaps;
    for (const auto index : sourceBlocks) sourceHeaps.insert(HeapKey(snapshot.blocks[index].heap));
    const auto prepareStart = Clock::now();
    batch->moves.reserve(chosen.size());
    for (const auto& entry : chosen) {
        const auto& allocation = snapshot.allocations[entry.allocation];
        auto owner = allocation.owner.lock();
        if (!owner) {
            ++batch->ignored[static_cast<size_t>(IgnoreReason::Expired)];
            continue;
        }
        batch->keep.push_back(owner);
        // The owner moves it by a re-version: its new resource and the relocation come from it.
        if (auto reversion = allocation.reversion.lock()) {
            batch->keepReversions.push_back(reversion);
            IgnoreReason why = IgnoreReason::Failed;
            auto relocation = reversion->PrepareReversion(why);
            if (!relocation) {
                ++batch->ignored[static_cast<size_t>(why)];
                continue;
            }
            relocation->source = Source::Mover;
            const auto heap = NewHeapOf(*relocation);
            const auto& heaps = vectorHeaps[entry.vector];
            if (!heap.valid() || sourceHeaps.contains(HeapKey(heap)) || !heaps.contains(HeapKey(heap))) {
                ++batch->misplaced;
                batch->dropped.push_back(std::move(*relocation));
                continue;
            }
            batch->moves.push_back(std::move(*relocation));
            continue;
        }
        auto* backed = dynamic_cast<BackedResource*>(owner.get());
        const bool texture = dynamic_cast<PixelBuffer*>(owner.get()) != nullptr;
        const bool buffer = !texture && dynamic_cast<BufferBase*>(owner.get()) != nullptr;
        if (!backed || (!texture && !(buffer && settings.moveBuffers))) {
            ++batch->ignored[static_cast<size_t>(IgnoreReason::Unsupported)];
            continue;
        }
        // The allocation the plan saw is still the resource's backing.
        if (backed->CurrentRelocationRecord() != allocation.record) {
            ++batch->ignored[static_cast<size_t>(IgnoreReason::Stale)];
            continue;
        }
        // Something holds it. The commit checks again under the lock-out.
        if (owner->Held()) {
            ++batch->ignored[static_cast<size_t>(IgnoreReason::Held)];
            continue;
        }
        IgnoreReason why = IgnoreReason::Failed;
        auto relocation = MakeGraphRelocation(owner, Source::Mover, &why);
        if (!relocation) {
            ++batch->ignored[static_cast<size_t>(why)];
            continue;
        }
        const auto heap = NewHeapOf(*relocation);
        const auto& heaps = vectorHeaps[entry.vector];
        if (!heap.valid() || sourceHeaps.contains(HeapKey(heap)) || !heaps.contains(HeapKey(heap))) {
            ++batch->misplaced;
            batch->dropped.push_back(std::move(*relocation));
            continue;
        }
        batch->moves.push_back(std::move(*relocation));
    }
    batch->prepareMilliseconds = MillisecondsSince(prepareStart);
    return batch;
}

void Mover::BeginCommit() {
    // A commit that took a batch and did not finish (it threw) never called EndCommit. Its moves went with it.
    if (m_taken) {
        m_taken.reset();
        m_inFlight.store(false, std::memory_order_release);
    }
    LogTotals(false);
}

size_t Mover::Poll(std::span<Relocation> out) {
    if (!m_taken) {
        auto* ready = m_ready.exchange(nullptr, std::memory_order_acq_rel);
        if (!ready) return 0;
        std::unique_ptr<Batch> batch(ready);
        auto& totals = *m_totals;
        ++totals.batches;
        totals.planned += batch->planned;
        totals.prepared += batch->moves.size();
        totals.misplaced += batch->misplaced;
        for (size_t i = 0; i < batch->ignored.size(); ++i) totals.ignored[i] += batch->ignored[i];
        if (!totals.blocksFirst) {
            totals.blocksFirst = batch->blocks;
            totals.slackFirst = batch->slackBytes;
        }
        totals.blocksLast = batch->blocks;
        totals.slackLast = batch->slackBytes;
        totals.visitHoldMicrosMax = (std::max)(totals.visitHoldMicrosMax, batch->visitHoldMicros);
        totals.planMillisecondsMax = (std::max)(totals.planMillisecondsMax, batch->planMilliseconds);
        totals.prepareMillisecondsMax = (std::max)(totals.prepareMillisecondsMax, batch->prepareMilliseconds);
        if (totals.batchesLogged < kBatchesLogged) {
            ++totals.batchesLogged;
            std::string ignored;
            for (size_t i = 0; i < batch->ignored.size(); ++i)
                if (batch->ignored[i])
                    ignored += fmt::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), batch->ignored[i]);
            spdlog::info("ORG relocation: mover batch: {} device-local blocks ({} MB, {} MB free in them); {} source blocks in {} vectors "
                         "holding {:.1f} MB; {} planned, {} prepared, {} in the wrong block{}{}; visit hold {} us, plan {:.2f} ms, preparation {:.2f} ms",
                batch->blocks, batch->blockBytes >> 20, batch->slackBytes >> 20, batch->sourceBlocks, batch->vectors,
                static_cast<double>(batch->sourceLiveBytes) / (1024.0 * 1024.0), batch->planned, batch->moves.size(), batch->misplaced,
                ignored.empty() ? "" : ", left: ", ignored, batch->visitHoldMicros, batch->planMilliseconds, batch->prepareMilliseconds);
        }
        // Dropped on this thread, the owner's.
        batch->dropped.clear();
        batch->keep.clear();
        batch->keepReversions.clear();
        if (batch->moves.empty()) return 0;
        m_taken = std::move(batch);
        m_takenCursor = 0;
        m_inFlight.store(true, std::memory_order_release);
    }
    size_t written = 0;
    while (written < out.size() && m_takenCursor < m_taken->moves.size()) out[written++] = std::move(m_taken->moves[m_takenCursor++]);
    return written;
}

void Mover::EndCommit(std::span<Relocation> polled) {
    auto& totals = *m_totals;
    for (const auto& relocation : polled) {
        if (relocation.skipped || !relocation.toGeneration) {
            ++totals.skipped;
            continue;
        }
        ++totals.moved;
        totals.movedBytes += relocation.sizeBytes;
    }
    m_taken.reset();
    m_inFlight.store(false, std::memory_order_release);
}

void Mover::ListKept(Keepers& keepers) {
    const auto list = [&](Batch& batch) {
        constexpr std::string_view who = "the mover's batch";
        for (auto& move : batch.moves) {
            if (move.copyTarget) keepers.Add(who, *move.copyTarget, Keep::ForAMove);
            if (auto* allocation = move.nextTexture ? move.nextTexture->GetAllocation() : move.nextBuffer ? move.nextBuffer->GetAllocation() : nullptr)
                keepers.Add(who, *allocation, Keep::ForAMove);
        }
    };
    if (m_taken) list(*m_taken);
    // Taken for a moment as Poll takes it. The worker plans and publishes nothing while a batch is in flight, so it can be put back.
    const bool inFlight = m_inFlight.exchange(true, std::memory_order_acq_rel);
    if (auto* ready = m_ready.exchange(nullptr, std::memory_order_acq_rel)) {
        list(*ready);
        m_ready.store(ready, std::memory_order_release);
    }
    m_inFlight.store(inFlight, std::memory_order_release);
}

void Mover::LogTotals(bool force) {
    auto& totals = *m_totals;
    const double seconds = std::chrono::duration<double>(Clock::now() - totals.since).count();
    if (!force && seconds < kLogSeconds) return;
    const auto timings = Service::Get().TakeCommitTimings();
    if (totals.batches || timings.commits) {
        std::string ignored;
        for (size_t i = 0; i < totals.ignored.size(); ++i)
            if (totals.ignored[i])
                ignored += fmt::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), totals.ignored[i]);
        const auto average = [](double sum, uint64_t count) { return count ? sum / static_cast<double>(count) : 0.0; };
        spdlog::info("ORG relocation: mover, last {:.0f} s: {} batches, {} planned, {} prepared, {} moved ({:.1f} MB), {} skipped at the commit, "
                     "{} in the wrong block{}{}; device-local blocks {} -> {}, free in them {} -> {} MB; visit hold max {} us, plan max {:.2f} ms, "
                     "preparation max {:.2f} ms. Commits with moves: {} ({} moves); pickup avg {:.3f} / max {:.3f} ms (polls {:.3f} / {:.3f}, drain {:.3f} / {:.3f}, "
                     "batch submission {:.3f} / {:.3f}, switch {:.3f} / {:.3f}); relocation batch GPU avg {:.3f} / max {:.3f} ms over {}",
            seconds, totals.batches, totals.planned, totals.prepared, totals.moved, static_cast<double>(totals.movedBytes) / (1024.0 * 1024.0),
            totals.skipped, totals.misplaced, ignored.empty() ? "" : "; left at preparation: ", ignored, totals.blocksFirst, totals.blocksLast,
            totals.slackFirst >> 20, totals.slackLast >> 20, totals.visitHoldMicrosMax, totals.planMillisecondsMax, totals.prepareMillisecondsMax,
            timings.commits, timings.moves, average(timings.totalMsSum, timings.commits), timings.totalMsMax, average(timings.pollMsSum, timings.commits),
            timings.pollMsMax, average(timings.drainMsSum, timings.commits),
            timings.drainMsMax, average(timings.submitMsSum, timings.commits), timings.submitMsMax, average(timings.adoptMsSum, timings.commits),
            timings.adoptMsMax, average(timings.gpuMsSum, timings.gpuSamples), timings.gpuMsMax, timings.gpuSamples);
    }
    // The spill pool, as the worker's last plan found it.
    if (m_spill.planned.load(std::memory_order_acquire) && (totals.batches || timings.commits || force)) {
        const auto mb = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
        spdlog::info("ORG relocation: spill pool {} blocks {:.0f} MB, {:.0f} MB used; draining {} blocks holding {:.0f} MB; {} draining blocks freed in all ({:.0f} MB)",
            m_spill.blocks.load(std::memory_order_relaxed), mb(m_spill.blockBytes.load(std::memory_order_relaxed)),
            mb(m_spill.usedBytes.load(std::memory_order_relaxed)), m_spill.draining.load(std::memory_order_relaxed),
            mb(m_spill.drainingUsedBytes.load(std::memory_order_relaxed)), m_spill.drainedBlocks.load(std::memory_order_relaxed),
            mb(m_spill.drainedBytes.load(std::memory_order_relaxed)));
    }
    const auto logged = totals.batchesLogged;
    totals = Totals{};
    totals.batchesLogged = logged;
}

} // namespace org::relocation
