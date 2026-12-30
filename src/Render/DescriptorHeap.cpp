#include "Render/DescriptorHeap.h"

#include <spdlog/spdlog.h>
#include <mutex>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>


namespace org {

DescriptorHeap::DescriptorHeap(rhi::Device& device, rhi::DescriptorHeapType type, uint32_t numDescriptors, bool shaderVisible, std::string name)
    : m_type(type), m_shaderVisible(shaderVisible), m_numDescriptorsAllocated(0), m_name(name) {

	rhi::DescriptorHeapDesc heapDesc = {.type = type, .capacity = numDescriptors, .shaderVisible = shaderVisible, .debugName = name.c_str()};
    auto result = device.CreateDescriptorHeap(heapDesc, m_heap);
    m_heap->SetName(name.c_str());

    m_descriptorSize = device.GetDescriptorHandleIncrementSize(type);
    m_totalSize = numDescriptors;
    // A shader-visible resource heap never hands out slot 0. A buffer view ref with slot 0 is null (rhi_shader_abi.h), and a
    // shader that loads through one reads slot 0. Left as the heap was made (zeros: a null buffer on Vulkan), that load reads
    // zeros instead of some resource's descriptor, whose memory would then be taken for refs and indices.
    if (shaderVisible && type == rhi::DescriptorHeapType::CbvSrvUav && numDescriptors > 1) {
        m_numDescriptorsAllocated = 1;
        m_slots.emplace_back();
    }
}

DescriptorHeap::~DescriptorHeap() {
    // The device would call back into this heap until its deferred destruction of m_heap drops the pairs.
    if (m_viewRefDevice) (void)m_viewRefDevice.SetBufferViewRefSlots({}, {});
}

void DescriptorHeap::ServeBufferViewRefs(rhi::Device device) {
    rhi::BufferViewRefSlotSource source{};
    source.user = this;
    source.allocatePair = [](void* user) noexcept { return static_cast<DescriptorHeap*>(user)->AllocateDescriptorPair(); };
    source.releasePair = [](void* user, uint32_t first) noexcept { static_cast<DescriptorHeap*>(user)->ReleaseDescriptorPair(first); };
    const rhi::Result result = device.SetBufferViewRefSlots(m_heap->GetHandle(), source);
    if (result == rhi::Result::Ok) {
        m_viewRefDevice = device;
        spdlog::info("DescriptorHeap: buffer view ref pairs come from this heap's slots ({} descriptors)", m_totalSize);
    } else if (result != rhi::Result::Unsupported) {
        spdlog::error("DescriptorHeap: the device refused this heap for buffer view refs ({}); no buffer has a view ref", rhi::ResultName(result));
    }
}

UINT DescriptorHeap::AllocateDescriptorPair() noexcept {
    std::lock_guard lock(m_allocationMutex);
    if (!m_freePairs.empty()) {
        const UINT first = m_freePairs.back();
        m_freePairs.pop_back();
        return first;
    }
    if (m_totalSize - m_numDescriptorsAllocated < 2) {
        if (!std::exchange(m_loggedFull, true)) spdlog::error("DescriptorHeap: no room for a buffer view ref pair in {}", Use());
        return 0;
    }
    const UINT first = m_numDescriptorsAllocated;
    m_numDescriptorsAllocated += 2;
    m_slots.resize(m_numDescriptorsAllocated);
    m_slots[first].allocated = true;
    m_slots[first + 1].allocated = true;
    NoteTail();
    return first;
}

void DescriptorHeap::ReleaseDescriptorPair(UINT first) noexcept {
    std::lock_guard lock(m_allocationMutex);
    if (first == 0 || first + 1 >= m_slots.size() || !m_slots[first].allocated || !m_slots[first + 1].allocated) {
        spdlog::error("DescriptorHeap: released a descriptor pair at slot {} that is not allocated", first);
        return;
    }
    m_freePairs.push_back(first);
}

rhi::DescriptorHeap DescriptorHeap::GetHeap() {
    return m_heap.Get();
}

std::string DescriptorHeap::Use() const {
    const auto free = m_freeIndices.size() + 2 * m_freePairs.size();
    return "'" + m_name + "' (" + std::to_string(m_numDescriptorsAllocated - free) + " of " + std::to_string(m_totalSize) + " slots in use, " +
        std::to_string(m_freePairs.size()) + " pairs free)";
}

// The tail only moves on while no released slot is free, so what it has passed is the most slots used at once.
void DescriptorHeap::NoteTail() {
    if (m_warnedNearlyFull || !m_shaderVisible || m_type != rhi::DescriptorHeapType::CbvSrvUav) return;
    if (uint64_t{m_numDescriptorsAllocated} * 5 < uint64_t{m_totalSize} * 4) return;
    m_warnedNearlyFull = true;
    spdlog::warn("DescriptorHeap: {} is over 80% full; once it is full, new textures and buffers can't be made", Use());
}

void DescriptorHeap::ThrowFull(const char* wanted) {
    const auto message = std::string("Out of descriptor heap space for ") + wanted + ": " + Use();
    if (!std::exchange(m_loggedFull, true)) spdlog::error("DescriptorHeap: {} (logged once)", message);
    throw DescriptorHeapFull(message);
}

UINT DescriptorHeap::AllocateDescriptor() {
    std::lock_guard lock(m_allocationMutex);
    UINT index;
    if (!m_freeIndices.empty()) {
        index = m_freeIndices.front();
        m_freeIndices.pop();
    } else if (m_numDescriptorsAllocated < m_totalSize) {
        index = m_numDescriptorsAllocated++;
        m_slots.emplace_back();
        NoteTail();
    } else {
        ThrowFull("a slot");
    }
    m_slots[index].allocated = true;
    return index;
}

UINT DescriptorHeap::AllocateDescriptorRange(UINT count) {
    std::lock_guard lock(m_allocationMutex);
    if (count == 0)
        throw std::invalid_argument("A descriptor range needs at least one slot");
    // Only the tail is contiguous: free-list slots are scattered.
    if (m_totalSize - m_numDescriptorsAllocated < count)
        ThrowFull("a contiguous range");
    const UINT first = m_numDescriptorsAllocated;
    m_numDescriptorsAllocated += count;
    m_slots.resize(m_numDescriptorsAllocated);
    for (UINT index = first; index < m_numDescriptorsAllocated; ++index)
        m_slots[index].allocated = true;
    NoteTail();
    return first;
}

struct DescriptorHeap::Lease {
    std::shared_ptr<DescriptorHeap> heap;
    UINT index;
    uint64_t generation;
    ~Lease() { heap->ReleaseLease(index, generation); }
};

std::shared_ptr<const void> DescriptorHeap::CaptureDescriptorLease(UINT index) {
    std::lock_guard lock(m_allocationMutex);
    if (index >= m_slots.size() || !m_slots[index].allocated)
        throw std::logic_error("Cannot capture an unallocated or retired descriptor slot");
    auto& slot = m_slots[index];
    if (auto existing = slot.lease.lock()) return existing;
    // Each slot gets its own control block. Aliasing the heap's control block
    // would keep the lease alive for the whole lifetime of the heap.
    auto lease = std::make_shared<Lease>(shared_from_this(), index, ++slot.leaseGeneration);
    slot.lease = lease;
    return lease;
}

bool DescriptorHeap::ShareDescriptor(UINT index) {
    std::lock_guard lock(m_allocationMutex);
    if (index >= m_slots.size() || !m_slots[index].allocated) return false;
    ++m_slots[index].sharers;
    return true;
}

bool DescriptorHeap::WakeWhenFreed(std::function<void()> wake) {
    std::lock_guard lock(m_allocationMutex);
    if (!m_freeIndices.empty() || m_numDescriptorsAllocated < m_totalSize) return false;
    m_waiters.push_back(std::move(wake));
    return true;
}

std::function<void()> DescriptorHeap::TakeWaiter() {
    if (m_waiters.empty()) return {};
    auto wake = std::move(m_waiters.front());
    m_waiters.pop_front();
    return wake;
}

void DescriptorHeap::ReleaseDescriptor(UINT index, std::shared_ptr<const void> owner) {
    std::function<void()> wake;
    {
        std::lock_guard lock(m_allocationMutex);
        if (index >= m_slots.size() || !m_slots[index].allocated)
            throw std::logic_error("Descriptor slot released more than once or out of range");
        auto& slot = m_slots[index];
        if (slot.sharers) {
            --slot.sharers;
            return;
        }
        slot.allocated = false;
        if (slot.lease.expired()) {
            m_freeIndices.push(index);
            wake = TakeWaiter();
        } else {
            slot.awaitingLease = true;
            slot.retiredOwner = std::move(owner);
        }
    }
    if (wake) wake();
}

void DescriptorHeap::ReleaseLease(UINT index, uint64_t generation) {
    std::shared_ptr<const void> owner;
    std::function<void()> wake;
    {
        std::lock_guard lock(m_allocationMutex);
        auto& slot = m_slots[index];
        // A final-reference destructor can wait on this mutex while a new
        // capture creates another lease. The old callback cannot reclaim it.
        if (slot.leaseGeneration != generation || !slot.awaitingLease) return;
        slot.awaitingLease = false;
        owner = std::move(slot.retiredOwner);
        m_freeIndices.push(index);
        wake = TakeWaiter();
    }
    if (wake) wake();
    // Releasing an imported owner may retire other resources or descriptors.
    // Do that outside the heap lock.
}


} // namespace org
