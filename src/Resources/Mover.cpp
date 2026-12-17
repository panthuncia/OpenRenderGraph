#include "Resources/Mover.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <format>
#include <map>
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
#include "Resources/DrainPlan.h"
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
        uint64_t size = 0, used = 0;
        uint32_t first = 0, count = 0;  // its allocations in `allocations`
        const void* pool = nullptr;     // identity only
        bool spillPool = false;
    };
    struct Allocation {
        const rhi::ma::Allocation* allocation = nullptr;  // read only while the ReleaseHold lives
        const RelocationRecord* record = nullptr;  // identity only after the ReleaseHold ends
        std::weak_ptr<Resource> owner;
        std::weak_ptr<IReversion> reversion;  // the owner's re-version, when its record names one
        uint64_t size = 0;
        bool buffer = false;
        // What becomes of it when its block is to be emptied.
        enum class Leaves : uint8_t {
            Never,
            Goes,   // on its way out: a move left it, or its resource is gone
            Later,  // its owner will move it once nothing writes it any more (an unshown streaming window)
            Now,
        } leaves = Leaves::Never;
    };
    std::vector<Block> blocks;
    std::vector<Allocation> allocations;
    bool failed = false;
};

void VisitBlock(void* context, const rhi::ma::BlockVisit& block, const rhi::ma::BlockAllocationVisit* allocations, uint32_t count) {
    auto& snapshot = *static_cast<Snapshot*>(context);
    if (snapshot.failed) return;
    try {
        snapshot.blocks.push_back({ block.vector, block.heap, block.size, block.usedBytes, static_cast<uint32_t>(snapshot.allocations.size()), count,
            block.pool, block.spillPool });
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

Snapshot::Allocation::Leaves LeavesOf(const Snapshot::Allocation& allocation, const RelocationRecord& record) {
    using Leaves = Snapshot::Allocation::Leaves;
    if (record.MovedAway()) return Leaves::Goes;
    if (allocation.owner.expired()) {
        // A pointer that was never set compares equal to an empty one, and an expired one does not.
        const std::weak_ptr<Resource> never;
        return allocation.owner.owner_before(never) || never.owner_before(allocation.owner) ? Leaves::Goes : Leaves::Never;
    }
    if (record.GetClass() == Class::ReadOnly) return Leaves::Now;
    return record.GetClass() == Class::Written && !allocation.reversion.expired() ? Leaves::Later : Leaves::Never;
}

} // namespace

// One batch, as the worker publishes it.
struct Mover::Batch {
    std::vector<Relocation> moves;
    // What the commit drops on the owner thread: references the worker took, and moves it prepared and then dropped. No resource
    // goes on the worker.
    std::vector<std::shared_ptr<Resource>> keep;
    std::vector<std::shared_ptr<IReversion>> keepReversions;
    // The plan.
    uint32_t blocks = 0;           // device-local blocks in the snapshot
    uint64_t blockBytes = 0;
    uint64_t slackBytes = 0;       // free space inside them
    uint32_t draining = 0;         // blocks being emptied, in every pool
    uint32_t planned = 0;          // allocations planned
    std::array<uint32_t, static_cast<size_t>(IgnoreReason::Count)> ignored{};
    uint64_t visitHoldMicros = 0;  // the longest hold of one block vector's read lock
    double planMilliseconds = 0;   // the snapshot and the choice
    double prepareMilliseconds = 0;
};

// The owner thread's figures since the last log line.
struct Mover::Totals {
    Clock::time_point since = Clock::now();
    uint64_t batches = 0, planned = 0, prepared = 0, moved = 0, movedBytes = 0, skipped = 0;
    std::array<uint64_t, static_cast<size_t>(IgnoreReason::Count)> ignored{};
    uint32_t blocksFirst = 0, blocksLast = 0;
    uint64_t slackFirst = 0, slackLast = 0;
    uint64_t visitHoldMicrosMax = 0;
    double planMillisecondsMax = 0, prepareMillisecondsMax = 0;
    uint64_t batchesLogged = 0;
};

struct Mover::Worker {
    std::map<std::pair<const void*, uint32_t>, DrainPlan> pools;  // by pool, or by vector for the allocator's own blocks
    std::pair<const void*, uint32_t> lastPool{};                  // whose turn was last
    std::vector<rhi::HeapHandle> draining;                        // as the allocator was told
    DrainPlan::Freed freedBefore;                                 // by plans dropped since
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
    m_sharedOn.store(settings.shared.on, std::memory_order_relaxed);
    m_planned = std::make_unique<Worker>();
    if (!m_registered) {
        // The service holds sources by shared_ptr. The mover is never destroyed, so the pointer does not own it.
        Service::Get().AddSource(std::shared_ptr<IRelocationSource>(this, [](IRelocationSource*) {}));
        m_registered = true;
    }
    const auto limits = [](const MoverPoolSettings& pool) {
        return pool.on ? std::format("{} moves and {} MB a batch, from {:.0f} % free{}", pool.maxMovesPerBatch, pool.maxBytesPerBatch >> 20,
                             pool.startFreeFraction * 100.0, pool.moveBuffers ? ", buffers too" : "") : std::string("off");
    };
    spdlog::info("ORG relocation: the mover is on, a look every {} ms. Shared blocks: {}. Spill pool: {}", settings.periodMilliseconds,
        limits(settings.shared), limits(settings.spill));
    m_worker = std::jthread([this](std::stop_token stop) { Run(stop); });
}

void Mover::Stop() {
    if (m_worker.joinable()) {
        m_worker.request_stop();
        m_worker.join();
    }
    // A batch never taken holds new backings and references: they go here, on the owner thread. Moves a commit took come back through
    // EndCommit, and a worker started meanwhile plans nothing before.
    delete m_ready.exchange(nullptr, std::memory_order_acq_rel);
}

void Mover::Run(std::stop_token stop) {
    NameCurrentThread(L"ORG relocation mover");
    SetCurrentThreadPriority(ThreadPriority::BelowNormal);
    const auto period = std::chrono::milliseconds((std::max)(m_settings.periodMilliseconds, 10u));
    auto nextLook = Clock::now() + period;
    while (!stop.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto now = Clock::now();
        if (now < nextLook) continue;
        nextLook = now + period;
        // One batch at a time: published and not taken, or taken and not adopted.
        if (m_ready.load(std::memory_order_acquire) || m_inFlight.load(std::memory_order_acquire)) continue;
        auto batch = std::make_unique<Batch>();
        try {
            Plan(*batch);
        } catch (const std::exception& error) {
            static std::atomic<uint32_t> logged{0};
            if (logged.fetch_add(1) < 8) spdlog::error("ORG relocation: the mover's plan failed: {}", error.what());
        }
        // Without moves it still returns the references the worker took.
        if (!batch->moves.empty() || !batch->keep.empty()) m_ready.store(batch.release(), std::memory_order_release);
    }
    // Nobody empties the blocks any more.
    if (auto* allocator = DeviceManager::GetInstance().GetAllocator(); allocator && !m_planned->draining.empty()) allocator->SetDrainingBlocks(nullptr, 0);
}

void Mover::Plan(Batch& batch) {
    BT_ZONE_SCOPE("ORG.Relocation.Mover.Plan");
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) return;
    const auto planStart = Clock::now();

    // 1. The snapshot. The hold keeps every free waiting, so each allocation and record listed lives through it. A block vector's
    // read lock is held only while one block is listed.
    static thread_local size_t lastBlocks = 64, lastAllocations = 4096;
    Snapshot snapshot;
    snapshot.blocks.reserve(lastBlocks + lastBlocks / 4);
    snapshot.allocations.reserve(lastAllocations + lastAllocations / 4);
    {
        ReleaseHold hold;
        batch.visitHoldMicros = allocator->VisitBlocks(rhi::MemorySegmentGroup::Local, &VisitBlock, &snapshot);
        if (snapshot.failed) return;
        // Off the allocator's locks: no allocation is freed while the hold lives, and a record goes only after its allocation.
        for (auto& entry : snapshot.allocations) {
            const auto* record = entry.allocation ? entry.allocation->GetOwnerRecord<RelocationRecord>() : nullptr;
            entry.allocation = nullptr;
            if (!record) continue;
            entry.record = record;
            entry.owner = record->OwnerWeak();
            entry.reversion = record->ReversionWeak();
            entry.buffer = record->IsBuffer();
            entry.leaves = LeavesOf(entry, *record);
        }
    }
    lastBlocks = snapshot.blocks.size();
    lastAllocations = snapshot.allocations.size();

    // 2. The choice, pool by pool: which blocks drain.
    using Leaves = Snapshot::Allocation::Leaves;
    struct Pool {
        std::pair<const void*, uint32_t> key;
        const MoverPoolSettings* settings = nullptr;
        std::vector<uint32_t> blocks;  // in the snapshot
        std::vector<uint32_t> sources;  // of them, those with something to move now, the emptiest first
    };
    std::map<std::pair<const void*, uint32_t>, Pool> pools;
    const bool sharedOn = m_sharedOn.load(std::memory_order_relaxed);
    const void* const compacted = DeviceManager::GetInstance().CompactedPool();
    uint64_t spillBytes = 0, spillFree = 0;
    for (uint32_t b = 0; b < snapshot.blocks.size(); ++b) {
        const auto& block = snapshot.blocks[b];
        if (block.spillPool) {
            spillBytes += block.size;
            spillFree += block.size - block.used;
        }
        ++batch.blocks;
        batch.blockBytes += block.size;
        batch.slackBytes += block.size - block.used;
        // The other memory groups' pools hold nothing that may move.
        const auto* settings = block.spillPool ? &m_settings.spill : !block.pool || block.pool == compacted ? &m_settings.shared : nullptr;
        if (!settings || !(settings == &m_settings.shared ? sharedOn : settings->on)) continue;
        const std::pair<const void*, uint32_t> key{block.pool, block.pool ? 0 : block.vector};
        auto& pool = pools[key];
        pool.key = key;
        pool.settings = settings;
        pool.blocks.push_back(b);
    }
    m_figures.blockBytes.store(batch.blockBytes, std::memory_order_relaxed);
    m_figures.freeBytes.store(batch.slackBytes, std::memory_order_relaxed);
    m_figures.spillBlockBytes.store(spillBytes, std::memory_order_relaxed);
    m_figures.spillFreeBytes.store(spillFree, std::memory_order_relaxed);
    m_figures.looks.fetch_add(1, std::memory_order_release);
    // A plan kept while its pool is off would count every block freed meanwhile as one it drained.
    if (!sharedOn)
        std::erase_if(m_planned->pools, [&](const auto& entry) {
            if (entry.first.first && entry.first.first != compacted) return false;  // the spill pool's
            const auto freed = entry.second.FreedBlocks();
            m_planned->freedBefore.blocks += freed.blocks;
            m_planned->freedBefore.bytes += freed.bytes;
            return true;
        });
    const auto now = Clock::now();
    const auto rest = std::chrono::seconds(m_settings.restSeconds);
    std::vector<rhi::HeapHandle> draining;
    uint64_t drainingUsed = 0;
    DrainPlan::Freed freed = m_planned->freedBefore;
    for (auto& [key, pool] : pools) {
        std::vector<DrainBlock> blocks;
        blocks.reserve(pool.blocks.size());
        for (const auto b : pool.blocks) {
            const auto& block = snapshot.blocks[b];
            auto& seen = blocks.emplace_back(DrainBlock{.heap = HeapKey(block.heap), .size = block.size, .used = block.used});
            for (uint32_t a = block.first; a < block.first + block.count; ++a) {
                const auto& allocation = snapshot.allocations[a];
                if (allocation.leaves != Leaves::Goes) seen.live += allocation.size;
                if (allocation.leaves == Leaves::Now) ++seen.movable;
                if (allocation.leaves == Leaves::Never || (allocation.buffer && !pool.settings->moveBuffers && allocation.leaves != Leaves::Goes)) seen.stays = true;
            }
        }
        // What only the resources know. Once for a block that is about to drain, not for every block at every look.
        const auto check = [&](uint32_t index) -> Clock::duration {
            constexpr auto kHeld = std::chrono::seconds(2);
            const auto& block = snapshot.blocks[pool.blocks[index]];
            for (uint32_t a = block.first; a < block.first + block.count; ++a) {
                const auto& allocation = snapshot.allocations[a];
                if (allocation.leaves != Leaves::Now) continue;
                auto owner = allocation.owner.lock();
                if (!owner) continue;
                const bool held = owner->Held();
                const bool moves = !allocation.reversion.expired() || KindMayMove(*owner);
                batch.keep.push_back(std::move(owner));
                if (!moves) return rest;
                if (held) return kHeld;
            }
            return {};
        };
        auto& plan = m_planned->pools[key];
        for (const auto index : plan.Choose(blocks, *pool.settings, m_settings.batchesWithoutProgress, rest, now, check)) {
            draining.push_back(snapshot.blocks[pool.blocks[index]].heap);
            drainingUsed += blocks[index].used;
            if (blocks[index].movable) pool.sources.push_back(pool.blocks[index]);
        }
        freed.blocks += plan.FreedBlocks().blocks;
        freed.bytes += plan.FreedBlocks().bytes;
    }
    batch.draining = static_cast<uint32_t>(draining.size());
    m_drains.draining.store(batch.draining, std::memory_order_relaxed);
    m_drains.usedBytes.store(drainingUsed, std::memory_order_relaxed);
    m_drains.freedBlocks.store(freed.blocks, std::memory_order_relaxed);
    m_drains.freedBytes.store(freed.bytes, std::memory_order_relaxed);
    // Before anything is allocated, so no move lands in a block it empties.
    const auto sameHeap = [](rhi::HeapHandle a, rhi::HeapHandle b) { return HeapKey(a) == HeapKey(b); };
    if (!std::ranges::equal(draining, m_planned->draining, sameHeap)) {
        allocator->SetDrainingBlocks(draining.data(), static_cast<uint32_t>(draining.size()));
        m_planned->draining = std::move(draining);
    }

    // 3. The pool whose turn it is: the next one after the last that has something to move.
    const Pool* turn = nullptr;
    for (const auto& [key, pool] : pools) {
        if (pool.sources.empty()) continue;
        if (!turn || (key > m_planned->lastPool && turn->key <= m_planned->lastPool)) turn = &pool;
    }
    batch.planMilliseconds = MillisecondsSince(planStart);
    if (!turn) return;
    m_planned->lastPool = turn->key;
    auto& plan = m_planned->pools[turn->key];

    // 4. Preparation, off the owner thread: a new backing in a hole the allocator finds, and the copy target. Short locks only (the
    // resource's backing mutex inside MakeGraphRelocation). Every strong reference taken here goes back with the batch.
    const auto prepareStart = Clock::now();
    const auto& limits = *turn->settings;
    uint64_t bytes = 0;
    const auto full = [&] { return batch.moves.size() >= limits.maxMovesPerBatch || bytes >= limits.maxBytesPerBatch; };
    for (const auto source : turn->sources) {
        if (full()) break;
        const auto& block = snapshot.blocks[source];
        const auto heap = HeapKey(block.heap);
        std::vector<uint32_t> movers;
        for (uint32_t a = block.first; a < block.first + block.count; ++a)
            if (snapshot.allocations[a].leaves == Leaves::Now) movers.push_back(a);
        // The large ones have the fewest places to go, so a block that can't be emptied shows at its first move.
        std::ranges::stable_sort(movers, std::greater{}, [&](uint32_t a) { return snapshot.allocations[a].size; });
        // Counted even when nothing can move now: a block whose last resources wait for somebody else doesn't shrink either.
        plan.NoteBatch(heap);
        for (const auto a : movers) {
            if (full()) break;
            ++batch.planned;
            IgnoreReason why = IgnoreReason::Failed;
            auto relocation = Prepare(batch, snapshot.allocations[a].owner, snapshot.allocations[a].reversion, snapshot.allocations[a].record, why);
            if (relocation) {
                bytes += snapshot.allocations[a].size;
                batch.moves.push_back(std::move(*relocation));
                continue;
            }
            ++batch.ignored[static_cast<size_t>(why)];
            // Gone, changed, or written again: the next look sees what it is now.
            if (why == IgnoreReason::Expired || why == IgnoreReason::Stale || why == IgnoreReason::Written) continue;
            // The block can't be emptied now. A hold ends soon as a rule, and then the block is looked at closely again.
            plan.Rest(heap, now + (why == IgnoreReason::Held ? std::chrono::seconds(2) : rest));
            break;
        }
    }
    batch.prepareMilliseconds = MillisecondsSince(prepareStart);
}

std::unique_ptr<Relocation> Mover::Prepare(Batch& batch, const std::weak_ptr<Resource>& resource, const std::weak_ptr<IReversion>& owner,
    const RelocationRecord* record, IgnoreReason& why) {
    auto moving = resource.lock();
    if (!moving) {
        why = IgnoreReason::Expired;
        return nullptr;
    }
    batch.keep.push_back(moving);
    // The owner moves it by a re-version: its new resource and the relocation come from it.
    if (auto reversion = owner.lock()) {
        batch.keepReversions.push_back(reversion);
        auto relocation = reversion->PrepareReversion(why);
        if (relocation) {
            relocation->source = Source::Mover;
            // Its record is ReadOnly, or the plan would not have picked it, and the owner writes it no more (IReversion).
            relocation->unwritten = !relocation->strict;
        }
        return relocation;
    }
    auto* backed = dynamic_cast<BackedResource*>(moving.get());
    // The allocation the plan saw is still the resource's backing.
    if (!backed || backed->CurrentRelocationRecord() != record) {
        why = backed ? IgnoreReason::Stale : IgnoreReason::Unsupported;
        return nullptr;
    }
    // The commit checks again under the lock-out.
    if (moving->Held()) {
        why = IgnoreReason::Held;
        return nullptr;
    }
    return MakeGraphRelocation(moving, Source::Mover, &why);
}

Mover::BlockFigures Mover::Figures() const noexcept {
    BlockFigures figures;
    figures.looks = m_figures.looks.load(std::memory_order_acquire);
    figures.blockBytes = m_figures.blockBytes.load(std::memory_order_relaxed);
    figures.freeBytes = m_figures.freeBytes.load(std::memory_order_relaxed);
    figures.spillBlockBytes = m_figures.spillBlockBytes.load(std::memory_order_relaxed);
    figures.spillFreeBytes = m_figures.spillFreeBytes.load(std::memory_order_relaxed);
    return figures;
}

void Mover::BeginCommit() {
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
                    ignored += std::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), batch->ignored[i]);
            spdlog::info("ORG relocation: mover batch: {} device-local blocks ({} MB, {} MB free in them), {} draining; {} planned, {} prepared{}{}; "
                         "visit hold {} us, plan {:.2f} ms, preparation {:.2f} ms",
                batch->blocks, batch->blockBytes >> 20, batch->slackBytes >> 20, batch->draining, batch->planned, batch->moves.size(),
                ignored.empty() ? "" : ", left: ", ignored, batch->visitHoldMicros, batch->planMilliseconds, batch->prepareMilliseconds);
        }
        // Dropped on this thread, the owner's.
        batch->keep.clear();
        batch->keepReversions.clear();
        if (batch->moves.empty()) return 0;
        m_taken = std::move(batch);
        m_takenCursor = 0;
        m_inFlight.store(true, std::memory_order_release);
    }
    size_t written = 0;
    while (written < out.size() && m_takenCursor < m_taken->moves.size()) out[written++] = std::move(m_taken->moves[m_takenCursor++]);
    m_given += written;
    if (m_takenCursor == m_taken->moves.size()) m_taken.reset();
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
    m_given -= (std::min)(m_given, polled.size());
    if (!m_given && !m_taken) m_inFlight.store(false, std::memory_order_release);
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
                ignored += std::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), totals.ignored[i]);
        const auto part = [](const Service::CommitTimings::Part& value) { return std::format("{:.3f} / {:.3f} / {:.3f}", value.average, value.p95, value.max); };
        spdlog::info("ORG relocation: mover, last {:.0f} s: {} batches, {} planned, {} prepared, {} moved ({:.1f} MB), {} skipped at the commit{}{}; "
                     "device-local blocks {} -> {}, free in them {} -> {} MB; visit hold max {} us, plan max {:.2f} ms, "
                     "preparation max {:.2f} ms. Commits with moves: {} ({} copies queued, {} switched), {} waits for another thread; ms average / p95 / max: "
                     "commit {} (polls {}, wait {}, queueing {}, switch {}); on the submitting thread {}; on the GPU {}",
            seconds, totals.batches, totals.planned, totals.prepared, totals.moved, static_cast<double>(totals.movedBytes) / (1024.0 * 1024.0),
            totals.skipped, ignored.empty() ? "" : "; left at preparation: ", ignored, totals.blocksFirst, totals.blocksLast,
            totals.slackFirst >> 20, totals.slackLast >> 20, totals.visitHoldMicrosMax, totals.planMillisecondsMax, totals.prepareMillisecondsMax,
            timings.commits, timings.queued, timings.switched, timings.waits, part(timings.total), part(timings.poll), part(timings.wait),
            part(timings.queue), part(timings.change), part(timings.submit), part(timings.gpu));
    }
    if (totals.batches)
        spdlog::info("ORG relocation: {} blocks drain, with {:.1f} MB left in them; {} drained blocks freed in all ({} MB)",
            m_drains.draining.load(std::memory_order_relaxed), static_cast<double>(m_drains.usedBytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
            m_drains.freedBlocks.load(std::memory_order_relaxed), m_drains.freedBytes.load(std::memory_order_relaxed) >> 20);
    const auto logged = totals.batchesLogged;
    totals = Totals{};
    totals.batchesLogged = logged;
}

} // namespace org::relocation
