#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <thread>

#include <rhi_allocator.h>

#include "Resources/Relocation.h"

// The mover: compaction of device-local memory during play.
//
// A worker thread looks at the device-local blocks every period. It lists them (rhi::ma::Allocator::VisitBlocks, which holds a block
// vector's read lock only while it lists one block's allocations) and plans each pool by the same rule (DrainPlan). It picks the
// sparsest blocks whose allocations may all move, and names them to the allocator as draining (SetDrainingBlocks), so new allocations
// go elsewhere and each is freed once it is empty. A block with anything in it that stays isn't chosen: something pinned, written or
// held, or of a kind no move can copy.
//
// For the allocations of the draining blocks it prepares moves off the owner thread: a new backing and the copy target
// (MakeGraphRelocation), or for an allocation whose record names an IReversion (a texture streaming window), the owner's new resource.
// The new memory is always a hole in a block that stays (rhi::ma::AllocationFlagCompaction), so a move never opens a block. Without a
// hole the block takes allocations again. The worker opens no allocator pass, holds no backing lock across steps, and records and
// submits nothing.
//
// It publishes one batch at a time, from one pool, the pools with something to move in turn. The commit at the frame boundary takes it
// (Poll) and queues the copies of the old backings into their new ones, and a later commit switches the backings. The old ranges are freed once the GPU is past the batch.
namespace org::relocation {

// Limits of the mover in one pool.
struct MoverPoolSettings {
    bool on = true;
    // One batch: at most these moves and bytes. A single larger move is a batch of its own.
    uint32_t maxMovesPerBatch = 64;
    uint64_t maxBytesPerBatch = 32ull << 20;
    // The pool starts to empty a block while this share of its blocks is free,
    double startFreeFraction = 0.10;
    // the block is at most this full,
    double maxFill = 1.0;
    // and the blocks that stay have room for what drains, and this share of it more.
    double spare = 0.25;
    // Graph buffers move too. A moved buffer's device address and bindless indices change, and the journal names the old and new
    // addresses. The application must pin (Class::Pinned) every buffer of the pool whose address it keeps and does not rebase from the
    // journal. While it is off a block with a buffer in it stays.
    bool moveBuffers = false;
};

struct MoverSettings {
    // How often the worker looks at the blocks.
    uint32_t periodMilliseconds = 250;
    // A draining block that doesn't shrink over this many batches takes allocations again, and is left alone this long.
    uint32_t batchesWithoutProgress = 8;
    uint32_t restSeconds = 30;
    // The allocator's own blocks, MemoryGroup::Default with its textures, and the StaticTextures pool's.
    MoverPoolSettings shared;
    // The spill pool (rhi::ma::AllocationFlagSpillable).
    MoverPoolSettings spill{.maxFill = 0.5};
};

class Mover final : public IRelocationSource {
public:
    static Mover& Get();

    // Owner thread of the host. Starts the worker with these settings and registers the mover with the service on first use.
    // Called again, it restarts the worker with the new settings.
    void Start(const MoverSettings& settings);
    // Owner thread. Stops the worker. A batch not taken yet is dropped. The host calls it before the device goes.
    void Stop();
    bool Running() const noexcept { return m_worker.joinable(); }
    // Any thread. Whether the shared blocks are compacted, from the worker's next look. Start sets it to its settings' shared.on.
    // Off, the blocks it was emptying take allocations again.
    void SetSharedOn(bool on) noexcept { m_sharedOn.store(on, std::memory_order_relaxed); }
    // Owner thread. Whether the shared blocks' buffers may move, as the last Start set it.
    bool SharedBuffersMove() const noexcept { return m_settings.shared.moveBuffers; }

    // The device-local blocks at the worker's last look.
    struct BlockFigures {
        uint64_t blockBytes = 0;  // every device-local block, all pools
        uint64_t freeBytes = 0;   // free space inside them
        uint64_t spillBlockBytes = 0, spillFreeBytes = 0;  // of those, the spill pool's
        uint64_t looks = 0;  // 0: none yet, and the rest is 0
    };
    // Any thread. The figures are read one by one, so two of them may come from different looks.
    BlockFigures Figures() const noexcept;

    // IRelocationSource.
    void BeginCommit() override;
    size_t Poll(std::span<Relocation> out) override;
    void EndCommit(std::span<Relocation> polled) override;

    // Owner thread, for a report: the new memory of the moves it prepared.
    void ListKept(Keepers& keepers);

    ~Mover() override;

private:
    Mover();
    struct Batch;
    struct Totals;
    void Run(std::stop_token stop);
    // Worker thread: fills one batch. No moves when nothing should move now.
    void Plan(Batch& batch);
    // Worker thread: one move, or null with why. The references it takes go in the batch.
    std::unique_ptr<Relocation> Prepare(Batch& batch, const std::weak_ptr<Resource>& resource, const std::weak_ptr<IReversion>& owner,
        const RelocationRecord* record, IgnoreReason& why);
    // Owner thread: the figures since the last line, every kLogSeconds while anything happened.
    void LogTotals(bool force);

    MoverSettings m_settings;  // written before the worker starts
    struct Worker;
    std::unique_ptr<Worker> m_planned;  // the worker's: its plans, kept between looks
    std::jthread m_worker;
    // The batch the worker published and the commit has not taken. The worker stores it only when empty; the commit exchanges it.
    std::atomic<Batch*> m_ready{nullptr};
    // A batch is taken and not switched yet: the worker plans none meanwhile, so it never plans against moves in flight.
    std::atomic<bool> m_inFlight{false};
    std::atomic<bool> m_sharedOn{false};
    std::unique_ptr<Batch> m_taken;  // owner thread: what Poll has not given out yet
    size_t m_takenCursor = 0;        // owner thread
    size_t m_given = 0;              // owner thread: moves a commit took and EndCommit did not give back yet
    std::unique_ptr<Totals> m_totals;  // owner thread
    bool m_registered = false;         // owner thread
    // The draining blocks after the worker's last look, for the owner thread's log.
    struct DrainFigures {
        std::atomic<uint32_t> draining{0};
        std::atomic<uint64_t> usedBytes{0}, freedBlocks{0}, freedBytes{0};
    } m_drains;
    struct {
        std::atomic<uint64_t> blockBytes{0}, freeBytes{0}, spillBlockBytes{0}, spillFreeBytes{0}, looks{0};
    } m_figures;
};

} // namespace org::relocation
