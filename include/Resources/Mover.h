#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <thread>

#include <rhi_allocator.h>

#include "Resources/Relocation.h"

// The mover: compaction of device-local memory during play.
//
// A worker thread looks at the device-local blocks every period. It plans from a snapshot (rhi::ma::Allocator::VisitBlocks, which
// holds a block vector's read lock only while it lists one block's allocations) and picks the sparsest blocks whose live allocations
// are all Static (Class::ReadOnly) graph backings. For each of their allocations it prepares a move off the owner thread: a new
// backing that the allocator places, and the copy target (MakeGraphRelocation), or for an allocation whose record names an
// IReversion (a texture streaming window), the owner's new resource. A move whose new memory landed in a block it empties, or in a
// block the snapshot did not have, is dropped. The worker opens no allocator pass, holds no backing lock across steps, and records and
// submits nothing.
//
// The spill pool (rhi::ma::AllocationFlagSpillable) is planned by the allocator's own rule (MoverSettings::spillDrain): its sparsest
// blocks drain, new allocations avoid them, and the mover's sources there are the draining blocks.
//
// It publishes one batch at a time. The commit at the frame boundary takes it (Poll), copies each old backing into its new one in
// the relocation batch (one submission on the graphics queue, the old backings taken exclusively, after the queue fence), and
// switches the backings. The old ranges are freed once the GPU is past the batch, which empties the source blocks; the
// application's block trim gives empty blocks back.
namespace org::relocation {

// Limits of the mover.
struct MoverSettings {
    // One batch per commit: at most these bytes and moves.
    uint64_t maxBytesPerBatch = 32ull << 20;
    uint32_t maxMovesPerBatch = 64;
    // How often the worker looks at the blocks.
    uint32_t periodMilliseconds = 250;
    // A block vector is compacted while the free space inside its blocks is over both of these.
    uint64_t minSlackBytes = 64ull << 20;
    double minSlackFraction = 0.10;
    // Graph buffers move too. A moved buffer's device address and bindless indices change, and the journal names the old and new
    // addresses. The application must pin (Class::Pinned) every buffer whose address it keeps and does not rebase from the journal.
    bool moveBuffers = false;
    // After this many batches in a row with no block fewer, the mover rests this long before it looks again.
    uint32_t batchesWithoutFreedBlock = 8;
    uint32_t restSeconds = 30;
    // The spill pool's plan (rhi::ma::Allocator::PlanSpillDrain), made before each look. Unset: the pool is planned like any other
    // vector.
    std::optional<rhi::ma::DrainPolicy> spillDrain;
    // Only the spill pool is compacted.
    bool spillPoolOnly = false;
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
    // Worker thread: one batch, or null when nothing should move now.
    std::unique_ptr<Batch> Plan();
    // Owner thread: the figures since the last line, every kLogSeconds while anything happened.
    void LogTotals(bool force);

    MoverSettings m_settings;  // written before the worker starts
    std::jthread m_worker;
    // The batch the worker published and the commit has not taken. The worker stores it only when empty; the commit exchanges it.
    std::atomic<Batch*> m_ready{nullptr};
    // A batch is taken and not adopted yet: the worker plans none meanwhile, so it never plans against moves in flight.
    std::atomic<bool> m_inFlight{false};
    std::unique_ptr<Batch> m_taken;  // owner thread
    size_t m_takenCursor = 0;        // owner thread
    std::unique_ptr<Totals> m_totals;  // owner thread
    bool m_registered = false;         // owner thread
    // The spill pool's figures from the worker's last plan (MoverSettings::spillDrain), for the owner thread's log.
    struct SpillFigures
    {
        std::atomic<bool> planned{false};
        std::atomic<uint32_t> blocks{0}, draining{0};
        std::atomic<uint64_t> blockBytes{0}, usedBytes{0}, drainingUsedBytes{0}, drainedBlocks{0}, drainedBytes{0};
    } m_spill;
};

} // namespace org::relocation
