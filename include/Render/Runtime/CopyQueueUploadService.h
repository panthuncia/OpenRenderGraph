#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/EventQueue.h"
#include "Render/Runtime/StreamingUploadTypes.h"
#include "Resources/RelocationHold.h"

namespace org { class Resource; }

namespace org::runtime {

// A copy-queue upload service shared by every worker thread.
// - Producers stage their bytes into a persistently mapped upload page, bump
//   allocated. A producer takes an open page for itself while it stages and
//   puts it back for the next one, with no lock. So there are as many open pages
//   as threads that ever staged at the same moment. Then the producer pushes a
//   copy descriptor onto a lock-free MPSC queue.
// - One submitter thread batches the descriptors into copy lists. It submits
//   them on the copy queue with its own timeline, keeps several batches in
//   flight, and completes tickets as the timeline passes them when it next
//   wakes. It sleeps on a wake the producers give (rhi::CompletionWait), and on
//   the oldest batch's value only when it needs a completion: every batch slot
//   is taken while work waits, a producer needs a page that a batch in flight
//   holds, more pages exist than an idle service keeps, a ticket in flight has
//   a subscriber, WaitIdle waits, or Cleanup stops it.
// - A page is recycled when every region it carried has completed on the GPU.
//   When the last batch completes and nothing is queued, the pages past
//   Config::maxIdlePages are freed.
// Every backend records the same barriers: Common -> CopyDest -> Common, and
// Common -> CopySource -> Common for buffer copy sources. Correctness across
// queue families comes from QueueSharing::Concurrent destinations and sources.
class CopyQueueUploadService {
public:
    struct Config {
        size_t pageBytes = size_t{ 16 } << 20;
        size_t maxInFlightBatches = 8;
        size_t maxBatchBytes = size_t{ 16 } << 20;
        size_t maxBatchCopies = 256;
        size_t maxFreePages = 8;
        size_t maxIdlePages = 2; // what stays while nothing is queued or in flight
        std::string debugName = "CopyQueueUploads";
    };

    struct Stats {
        uint64_t pagesCreated = 0;
        uint64_t pagesRecycled = 0;
        uint64_t pagesDropped = 0;
        uint64_t batchesSubmitted = 0;
        uint64_t copiesSubmitted = 0;
        uint64_t bytesSubmitted = 0;
        uint64_t copiesCancelled = 0;
        uint64_t queuedCopies = 0;
        uint64_t inFlightBatches = 0;
        uint64_t freePages = 0;
        uint64_t closedPages = 0;
    };

    CopyQueueUploadService();
    ~CopyQueueUploadService();
    CopyQueueUploadService(const CopyQueueUploadService&) = delete;
    CopyQueueUploadService& operator=(const CopyQueueUploadService&) = delete;

    // The queue must be a copy queue of `device`. Idempotent.
    void Initialize(rhi::Device device, rhi::Queue copyQueue, Config config);
    // Not a `Config config = {}` default: GCC rejects a nested class's default member
    // initializers in a default argument of the enclosing class.
    void Initialize(rhi::Device device, rhi::Queue copyQueue) { Initialize(device, copyQueue, Config{}); }
    bool Initialized() const noexcept { return m_initialized.load(std::memory_order_acquire); }

    // Copies `totalSize` bytes gathered from `segments` to `destination` at
    // `dstOffset`. Returns a ticket. The ticket reaches Submitted when the copy
    // list is on the queue, and Completed when the timeline passes it. Returns
    // null when the service is not initialized or the arguments are invalid.
    std::shared_ptr<TrackedUploadTicket> QueueBufferUpload(
        std::span<const StreamingUploadSegment> segments, size_t totalSize,
        org::WorkerOwnedDestination destination, size_t dstOffset);

    // Copies every range to `destination` at the range's own dstOffset. It makes one entry per staging page:
    // - each page is mapped once for the ranges it takes,
    // - the call makes one intake push and one wake,
    // - one copy region is recorded per range. A range larger than a page is split the way QueueBufferUpload splits.
    // The bytes are staged before it returns. The batch gets one ticket, on the last entry, since batches complete in
    // order. Zero-sized ranges are skipped, and the others must not overlap each other. Returns null when the service is not
    // initialized, the arguments are invalid, or there is nothing to copy.
    std::shared_ptr<TrackedUploadTicket> QueueBufferUploadRanges(
        std::span<const StreamingUploadRange> ranges, org::WorkerOwnedDestination destination);

    // Copies every range from `source` to `destination` on the GPU, as one entry with no staging page. It records one
    // copy region per range. The source is held until the batch carrying it retires.
    // The copy is ordered after every entry the calling thread queued before it. One batch has no barriers between its
    // copies. So the batch ends before this copy when an earlier entry of the batch writes its source, or reads its
    // destination.
    // The source must not be written while the copy is queued. Like the destination, it must be
    // rhi::QueueSharing::Concurrent. The ranges share one ticket. Zero-sized ranges are skipped. With no ranges left, the
    // ticket rides a copy-less entry and completes with its batch, in order. Returns null when the service is not
    // initialized or the arguments are invalid (for example, the source is the destination).
    std::shared_ptr<TrackedUploadTicket> QueueBufferCopyRanges(std::shared_ptr<Resource> source,
        std::span<const StreamingCopyRange> ranges, org::WorkerOwnedDestination destination);

    // Zero-fills every mip and slice of `destination`, a colour texture no queue has used yet
    // (WorkerOwnedDestination::Ownership::FreshTexture). The copies read a zeroed buffer the service keeps, so nothing is
    // staged per fill. The texture must be rhi::QueueSharing::Concurrent, single-sampled and not a depth format.
    // The copies leave every subresource in the Common layout. This call sets the texture's state tracker to Common, so the
    // graph's first use moves it out of Common and keeps the zeros. Ordered like the other entries of the calling thread.
    // Returns null when the service is not initialized or the texture does not qualify.
    std::shared_ptr<TrackedUploadTicket> QueueTextureZeroFill(org::WorkerOwnedDestination destination);

    // QueueTextureZeroFill with contents: `writer` writes each subresource into a staging buffer made for this fill, on the
    // calling thread, before this returns. The buffer is as large as the texture's footprints and is freed with its batch.
    // The same rules and layouts as the zero fill. Returns null when the texture does not qualify or the writer failed.
    std::shared_ptr<TrackedUploadTicket> QueueTextureFill(org::WorkerOwnedDestination destination, const org::TextureFillWriter& writer);

    // Signals `timeline` to `value` from the copy queue, once every copy the calling thread queued before this call is
    // done. This works because the intake is FIFO per producer, and batches go to the one queue in order. The batch
    // carrying the signal signals it with its own timeline.
    // Another queue can wait on that value for those copies, even before it is signalled (wait-before-signal). So a
    // producer that announced a signal must always queue it. With nothing to copy, the signal goes out in a batch of its
    // own. Its ticket is Submitted once the signal is on the copy queue, or Cancelled if its batch failed. Some waiters
    // are submitted to a queue that the copy queue's submission depends on, for example through a host lock held across a
    // blocking present. Such a waiter waits for the ticket first.
    // Returns null when the service is not initialized or the arguments are invalid.
    std::shared_ptr<TrackedUploadTicket> QueueSignal(std::shared_ptr<rhi::TimelinePtr> timeline, uint64_t value);
    // Callable from any thread. The batch that holds the next uploads the calling thread queues waits on the GPU for
    // each timeline to reach its value (IUploadService::QueueStreamingWait, whose rule on sealed points applies). The submitter
    // waits for the points on its own thread before it submits the batch, outside the RHI's submission, so no lock is held while
    // the GPU works. Batches go to the queue in order, so a wait that is never reached also holds every later entry. Returns false
    // when there is no queue.
    bool QueueWait(std::span<const std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t>> points);

    // Blocks until nothing is queued or in flight (tests and shutdown).
    bool WaitIdle(uint32_t timeoutMs = UINT32_MAX);

    Stats GetStats() const;

    // Stops the submitter, cancels queued tickets, waits for in-flight batches
    // and releases every page. Idempotent.
    void Cleanup();

private:
    struct StagingPage {
        rhi::ResourcePtr buffer;
        size_t capacity = 0;
        size_t tail = 0; // whoever took the page from m_openPages
        bool dedicated = false;
        std::shared_ptr<StagingPage> self; // keeps the page while m_openPages names it
        uint64_t index = 0;
        std::atomic<uint32_t> pendingRegions{ 0 };
        std::atomic<bool> closed{ false };
    };

    // The upload buffer a texture fill copies from: the zeroed one the service keeps, written once at creation, or one
    // made for a single fill (QueueTextureFill).
    struct ZeroSource {
        rhi::ResourcePtr buffer;
        uint64_t bytes = 0;
    };

    // One copy region of an entry.
    // - For a ranges entry (QueueBufferUploadRanges), it copies page bytes at srcOffset to the destination at dstOffset.
    // - For a buffer copy entry (QueueBufferCopyRanges), it copies source bytes at srcOffset.
    struct CopyRegion {
        size_t srcOffset = 0;
        size_t dstOffset = 0;
        size_t size = 0;
    };

    struct PendingCopy {
        std::shared_ptr<StagingPage> page;
        size_t srcOffset = 0;
        std::shared_ptr<Resource> destination;
        size_t dstOffset = 0;
        size_t size = 0; // for a ranges entry, the sum of its regions
        // For a ranges entry: its regions on `page`, with srcOffset and dstOffset unused. When empty, the entry is the one
        // copy above.
        std::vector<CopyRegion> regions;
        // For a buffer copy entry (QueueBufferCopyRanges): its regions read this instead of a page, and `page` is null.
        std::shared_ptr<Resource> source;
        std::shared_ptr<TrackedUploadTicket> ticket;
        std::chrono::steady_clock::time_point queued{};
        // A signal entry (QueueSignal): no copy, the batch signals this.
        std::shared_ptr<rhi::TimelinePtr> signalTimeline;
        uint64_t signalValue = 0;
        // A wait entry (QueueWait): no copy, the batch waits for these.
        std::vector<std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t>> waits;
        // A texture zero fill (QueueTextureZeroFill): `destination` is a texture, and these copies read `zeroSource`.
        // They name no texture: the worker records them into the memory `destination` has then.
        std::vector<rhi::BufferTextureCopyFootprint> textureCopies;
        std::shared_ptr<const ZeroSource> zeroSource;
        uint32_t textureMips = 0;
        uint32_t textureSlices = 0;
        // The relocation lock-out: neither resource moves from the queueing until the batch finishes (FinishBatch drops the
        // entry). Enqueue takes them.
        relocation::Hold destinationHold, sourceHold;
    };

    // allocator is set only where lists cannot share one (D3D12). Otherwise the list records from m_listAllocator.
    struct CommandPair {
        rhi::CommandAllocatorPtr allocator;
        rhi::CommandListPtr list;
    };

    struct Batch {
        CommandPair pair;
        std::vector<PendingCopy> copies;
        uint64_t timelineValue = 0;
        size_t bytes = 0;
    };


    std::shared_ptr<const ZeroSource> AcquireZeroSource();
    std::shared_ptr<StagingPage> CreatePage(size_t capacity, bool dedicated);
    std::shared_ptr<StagingPage> AcquirePage();
    void ClosePage(std::shared_ptr<StagingPage> page);
    // Takes an open page out of m_openPages, for the caller alone. Null when there is none.
    std::shared_ptr<StagingPage> TakeOpenPage(std::atomic<StagingPage*>& slot) noexcept;
    // A page with room for `bytes`, for the caller alone until PutBackPage. Null when none can be made.
    std::shared_ptr<StagingPage> TakePage(size_t bytes);
    void PutBackPage(std::shared_ptr<StagingPage> page);
    // Nothing is queued or in flight: frees the pages past Config::maxIdlePages. The submitter's.
    void FreeIdlePages();
    bool StageChunk(std::span<const StreamingUploadSegment> segments, size_t& segmentIndex, size_t& segmentOffset,
        size_t chunkBytes, std::shared_ptr<StagingPage>& outPage, size_t& outOffset);
    void Wake() noexcept;
    // Takes the entry's relocation holds (PendingCopy::destinationHold, sourceHold) and pushes it onto the intake.
    void Enqueue(PendingCopy&& copy);
    void NotifyIdle();
    void SubmitterMain(std::stop_token stopToken);
    bool CollectBatch(Batch& batch);
    bool RecordAndSubmit(Batch& batch);
    void CompleteFinishedBatches(uint64_t completedValue);
    void FinishBatch(Batch& batch, bool cancelled);
    // Recycles closed pages the GPU is done with. Returns whether closed pages still wait for it.
    bool RetirePages();
    CommandPair AcquireCommandPair();
    void RecycleCommandPair(CommandPair&& pair);

    rhi::Device m_device{};
    rhi::Queue m_copyQueue{};
    Config m_config{};
    std::atomic<bool> m_initialized{ false };

    std::shared_ptr<rhi::TimelinePtr> m_timeline;
    std::atomic<uint64_t> m_nextTimelineValue{ 0 };
    std::atomic<uint64_t> m_lastSubmittedValue{ 0 };

    // Lock-free MPSC intake: producers push, the submitter pops.
    EventQueue<PendingCopy, 1024> m_intake;
    // Owned by the submitter. The entry that ended the last batch because of a hazard (CollectBatch). It goes first in the
    // next batch.
    std::optional<PendingCopy> m_carried;
    // For WaitIdle: set before the submitter takes an entry from the intake, cleared once it holds none, carried or in flight.
    // One flag, because an entry moves between those places and a reader of several could miss it on the way.
    std::atomic<bool> m_holdsEntries{ false };

    // The pages with room that nobody stages into now. A producer swaps one out, and back in when it is done. It looks from the
    // front, so the pages fill one after the other. With every slot taken, a page put back is closed.
    std::array<std::atomic<StagingPage*>, 32> m_openPages{};
    // The pages that exist, in use or not.
    std::atomic<size_t> m_livePages{ 0 };

    // Page lists are touched once per page (16 MB), never per upload.
    mutable std::mutex m_pageMutex;
    std::vector<std::shared_ptr<StagingPage>> m_freePages;
    std::vector<std::shared_ptr<StagingPage>> m_closedPages;
    std::vector<std::weak_ptr<StagingPage>> m_allPages;
    std::atomic<uint64_t> m_nextPageIndex{ 0 };
    // A producer found no free page while closed pages waited for the GPU: the submitter waits on the GPU until one comes back.
    std::atomic<bool> m_pageWanted{ false };
    // WaitIdle callers waiting: the submitter waits on the GPU while there are any.
    std::atomic<uint32_t> m_idleWaiters{ 0 };
    // What a ticket's subscriber wakes: the submitter, while the service lives (a ticket can outlive it).
    struct WakeHandle {
        std::mutex mutex;
        CopyQueueUploadService* service = nullptr;
    };
    std::shared_ptr<WakeHandle> m_wakeHandle = std::make_shared<WakeHandle>();
    // Submitter-owned: whether a batch in flight has a ticket someone subscribed to.
    bool AnyWatched() const;

    // Made on the first texture zero fill, released by Cleanup.
    std::mutex m_zeroMutex;
    std::shared_ptr<const ZeroSource> m_zeroSource;

    // Ends the submitter's sleep: producers and Cleanup notify it, and the oldest batch's completion ends it too.
    std::unique_ptr<rhi::CompletionWait> m_wake;
    std::jthread m_submitter;
    // WaitIdle sleeps here until the submitter finds nothing queued or in flight.
    std::mutex m_idleMutex;
    std::condition_variable m_idle;
    // Submitter-owned. The allocator every list shares, where the backend allows it. Only the submitter thread resets,
    // records and frees the lists, so no further synchronization is needed. Declared before the lists so that the lists
    // are freed first.
    rhi::CommandAllocatorPtr m_listAllocator;
    std::deque<Batch> m_inFlight;        // submitter-owned
    std::vector<CommandPair> m_freePairs; // submitter-owned
    std::atomic<uint64_t> m_inFlightCount{ 0 };

    mutable std::mutex m_statsMutex;
    Stats m_stats{};
};

} // namespace org::runtime
