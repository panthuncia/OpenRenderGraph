#pragma once

#ifdef _WIN32
// Consumers use Microsoft::WRL::ComPtr through this header.
#include <wrl/client.h>
#endif
#include <rhi.h>
#include <deque>
#include <functional>
#include <queue>
#include <stdexcept>
#include <vector>
#include <mutex>
#include <memory>
#include <string>


namespace org {

/** @brief A heap has no slot left. DescriptorHeap::WakeWhenFreed tells when to try again. */
class DescriptorHeapFull : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DescriptorHeap : public std::enable_shared_from_this<DescriptorHeap> {
public:
    DescriptorHeap(rhi::Device& device, rhi::DescriptorHeapType type, uint32_t numDescriptors, bool shaderVisible = false, std::string name = "Descriptor Heap");
    ~DescriptorHeap();

    // Non-copyable and non-movable
    DescriptorHeap(const DescriptorHeap&) = delete;
    DescriptorHeap& operator=(const DescriptorHeap&) = delete;

    rhi::DescriptorHeap GetHeap();

    /** @throws DescriptorHeapFull */
    UINT AllocateDescriptor();
    /**
     * @brief Allocates `count` consecutive fresh slots and returns the first.
     *
     * The slots come from the never-used tail of the heap, not from the free list, so they are contiguous (one
     * descriptor table can cover them). Release each slot on its own with ReleaseDescriptor; released slots go to
     * the free list like any other.
     * @throws DescriptorHeapFull when the tail has fewer than `count` slots left.
     */
    UINT AllocateDescriptorRange(UINT count);
    /**
     * @brief Adds an owner to an allocated slot, which is then free again after one more ReleaseDescriptor. False when the slot is not
     * allocated (any more). For a resource that takes the slots of the one it replaces (Resources/KeptSlots.h).
     */
    bool ShareDescriptor(UINT index);
    /** @brief Releases one owner's use of a slot. The last one frees it. `owner` is kept as long as a lease holds the slot. */
    void ReleaseDescriptor(UINT index, std::shared_ptr<const void> owner = {});
    /**
     * @brief Calls `wake` once, when a slot is freed for AllocateDescriptor. Each freed slot wakes one waiter, the oldest first. False, with
     * `wake` not kept, when a slot is free already.
     *
     * `wake` runs outside the heap's lock on the thread that frees the slot, which may hold other locks. It must not throw, and should only
     * pass the news on. A heap that is destroyed drops its waiters.
     */
    bool WakeWhenFreed(std::function<void()> wake);
    /**
     * @brief Allocates two adjacent slots and returns the first, or 0 when the heap has no room.
     *
     * A pair released with ReleaseDescriptorPair is reused as a pair before the never-used tail is touched. Its slots never go
     * to the single-slot free list, so pairs and single slots do not fragment each other.
     */
    UINT AllocateDescriptorPair() noexcept;
    /** @brief Gives back a pair from AllocateDescriptorPair. The caller guarantees no GPU work still reads it. */
    void ReleaseDescriptorPair(UINT first) noexcept;
    /**
     * @brief Makes this heap the one `device` writes buffer view ref pairs into (rhi::Device::SetBufferViewRefSlots), with slots
     * from AllocateDescriptorPair. The heap clears that when it is destroyed. One heap serves a device at a time.
     */
    void ServeBufferViewRefs(rhi::Device device);
    // CPU frames retain slots before they have submission fences. Retirement
    // requests reclamation; a retained slot cannot return to the free list.
    std::shared_ptr<const void> CaptureDescriptorLease(UINT index);

private:
    rhi::DescriptorHeapPtr m_heap;
    rhi::Device m_viewRefDevice{};  // the device this heap serves buffer view ref pairs for, if any
    UINT m_descriptorSize;
    UINT m_numDescriptorsAllocated;
    uint32_t m_totalSize;
    std::queue<UINT> m_freeIndices;
    std::deque<std::function<void()>> m_waiters;  // WakeWhenFreed
    struct SlotState {
        bool allocated = false;
        uint32_t sharers = 0;  // owners besides the first (ShareDescriptor)
        bool awaitingLease = false;
        uint64_t leaseGeneration = 0;
        std::weak_ptr<const void> lease;
        std::shared_ptr<const void> retiredOwner;
    };
    struct Lease;
    void ReleaseLease(UINT index, uint64_t generation);
    // Call these with the allocation lock.
    std::function<void()> TakeWaiter();  // empty when nobody waits
    std::string Use() const;
    void NoteTail();
    [[noreturn]] void ThrowFull(const char* wanted);
    std::string m_name;
    bool m_warnedNearlyFull = false;
    bool m_loggedFull = false;
    std::vector<SlotState> m_slots;
    std::vector<UINT> m_freePairs;  // first slots of released pairs
    rhi::DescriptorHeapType m_type;
    bool m_shaderVisible;
    std::mutex m_allocationMutex;
};


} // namespace org
