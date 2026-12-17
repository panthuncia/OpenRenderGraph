#pragma once

#include <vector>
#include <memory>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>


namespace org {

struct StreamingUploadSegment {
	const void* data = nullptr;
	std::size_t size = 0;
};

// One range of a batched upload to one destination (QueueTrackedStreamingUploadRanges): `size` bytes from `data` to the
// destination at `dstOffset`.
struct StreamingUploadRange {
	const void* data = nullptr;
	std::size_t size = 0;
	std::size_t dstOffset = 0;
};

// One range of a GPU copy between two buffers on the worker path (QueueTrackedStreamingCopyRanges): `size` bytes from the source
// at `srcOffset` to the destination at `dstOffset`.
struct StreamingCopyRange {
	std::size_t srcOffset = 0;
	std::size_t dstOffset = 0;
	std::size_t size = 0;
};

class Resource;

enum class TrackedUploadTicketState : uint8_t { Queued, Claimed, Submitted, Completed, Cancelled };

struct TrackedUploadTicket {
    std::atomic<TrackedUploadTicketState> state{ TrackedUploadTicketState::Queued };
    mutable std::mutex timelineMutex;
    std::shared_ptr<const void> timelineOwner;
    uint64_t timelineValue = 0;
    std::function<bool(uint64_t)> isTimelineComplete;
    std::vector<std::function<void()>> changeCallbacks;
    // Set by the service that completes the ticket: a subscriber now waits for the completion, so the service must look for it
    // (the copy-queue uploader completes batches only when something needs them). Under timelineMutex.
    std::function<void()> onWatched;

    void SetChangeCallback(std::function<void()> callback) {
        std::function<void()> watched;
        {
            std::lock_guard lock(timelineMutex);
            if (!callback) return;
            changeCallbacks.push_back(std::move(callback));
            watched = onWatched;
        }
        if (watched) watched();
    }

    // Whether a subscriber waits for the ticket's changes.
    bool Watched() const {
        std::lock_guard lock(timelineMutex);
        return !changeCallbacks.empty();
    }

    void NotifyChanged() const noexcept {
        std::vector<std::function<void()>> callbacks;
        {
            std::lock_guard lock(timelineMutex);
            callbacks = changeCallbacks;
        }
        for (const auto& callback : callbacks) {
            try {
                callback();
            } catch (...) {
                // Completion notification is advisory; polling remains the
                // recovery path. Never let a consumer callback terminate the
                // upload executor thread.
            }
        }
    }

    bool Cancel() noexcept {
        auto current = state.load(std::memory_order_acquire);
        while (current == TrackedUploadTicketState::Queued || current == TrackedUploadTicketState::Claimed) {
            if (state.compare_exchange_weak(current, TrackedUploadTicketState::Cancelled,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                NotifyChanged();
                return true;
            }
        }
        return current == TrackedUploadTicketState::Cancelled;
    }

    [[nodiscard]] bool Complete() {
        auto current = state.load(std::memory_order_acquire);
        if (current == TrackedUploadTicketState::Completed) return true;
        if (current != TrackedUploadTicketState::Submitted) return false;
        {
            std::lock_guard lock(timelineMutex);
            if (!isTimelineComplete || !isTimelineComplete(timelineValue)) return false;
        }
        auto expected = TrackedUploadTicketState::Submitted;
        if (state.compare_exchange_strong(expected, TrackedUploadTicketState::Completed,
                std::memory_order_acq_rel, std::memory_order_acquire)) NotifyChanged();
        return state.load(std::memory_order_acquire) == TrackedUploadTicketState::Completed;
    }
};

/// Descriptor for a single copy-queue upload consumed by a graph copy pass
/// (CLod::AsyncUpload snapshots).
struct StreamingUploadDescriptor {
    std::shared_ptr<Resource> srcUploadBuffer;   // Upload-heap page
    size_t srcOffset = 0;
    std::shared_ptr<Resource> dstResource;       // GPU-local target
    size_t dstOffset = 0;
    size_t size = 0;
    std::shared_ptr<TrackedUploadTicket> ticket;
};

// Worker-side upload destination. The producer attests that no queue can
// access any byte of the resource for the whole write window. The resource is
// one of:
// - a pooled versioned backing leased from org::services::BackingPool::Acquire.
//   It is owned only by the pool, or every frame that read it released it.
// - a texture that no queue has used yet,
// - a VersionedBuffer version not yet adopted. No queue uses a version before
//   its owner adopts it, and the owner adopts it after these copies complete.
// Live, published resources never go through this path. The render thread's
// frame upload instance writes them, in the order the graph sets.
// The resource must be created with rhi::QueueSharing::Concurrent, so the copy
// queue write needs no queue-family ownership transfer on any backend.
struct WorkerOwnedDestination {
    enum class Ownership : uint8_t { PooledBackingLease, FreshTexture, PendingVersion };
    std::shared_ptr<Resource> resource;
    Ownership ownership = Ownership::PooledBackingLease;
};

/**
 * @brief Writes one subresource of a texture fill (IUploadService::QueueTrackedStreamingTextureFill) into staging memory.
 * `rowPitch` is the staging buffer's bytes per row: `depth` slices of `rows` rows of `width` texels, one slice after another
 * at rowPitch * rows. It runs on the thread that queues the fill, before the call returns. False fails the fill.
 */
using TextureFillWriter = std::function<bool(uint32_t mip, uint32_t slice, uint32_t width, uint32_t rows, uint32_t depth, uint32_t rowPitch,
    std::byte* destination)>;


} // namespace org
