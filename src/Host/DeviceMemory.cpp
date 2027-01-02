// org::memory: ORG's device allocator for resources a host owns itself, and the allocator's VRAM report.
#include "OpenRenderGraph/DeviceMemory.h"

#include <utility>
#include <vector>

#include "Managers/Singletons/DeviceManager.h"
#include "Resources/AllocationRelease.h"
#include "Resources/RelocationRecord.h"

namespace org::memory {

AllocatedResource::AllocatedResource(rhi::ma::AllocationPtr allocation) noexcept
    : m_allocation(std::move(allocation))
{
}

AllocatedResource::AllocatedResource(rhi::ma::AllocationPtr allocation, std::unique_ptr<relocation::RelocationRecord> record) noexcept
    : m_allocation(std::move(allocation)), m_record(std::move(record)) {
    if (m_allocation && m_record) {
        m_allocation->SetPrivateData(m_record.get());
    }
}

AllocatedResource::~AllocatedResource()
{
    // The record goes after the allocation, so the allocation never names a freed record.
    relocation::ReleaseAllocation(std::move(m_allocation), std::move(m_record));
}

rhi::HeapHandle AllocatedResource::Heap() const noexcept {
    return m_allocation ? m_allocation->GetHeap() : rhi::HeapHandle{};
}

rhi::Resource& AllocatedResource::Resource() noexcept
{
    return m_allocation->GetResource();
}

rhi::ma::AllocationPlacement AllocatedResource::Placement() const noexcept
{
    return m_allocation->GetPlacement();
}

uint64_t AllocatedResource::Size() const noexcept
{
    return m_allocation->GetSize();
}

bool AllocatedResource::InDrainingBlock() const noexcept
{
    return m_allocation && m_allocation->InDrainingBlock();
}

rhi::Result CreateAllocatedResource(const rhi::ResourceDesc& resourceDesc, const rhi::ma::AllocationDesc& allocationDesc,
    std::shared_ptr<AllocatedResource>& out, bool withRecord) noexcept {
    out.reset();
    rhi::ma::AllocationPtr allocation;
    const auto result = DeviceManager::GetInstance().CreateResourceUntracked(allocationDesc, resourceDesc, allocation);
    if (result != rhi::Result::Ok) {
        return result;
    }
    if (!allocation) {
        return rhi::Result::Failed;
    }
    try {
        if (withRecord) {
            const uint64_t size = allocation->GetSize();
            out = std::make_shared<AllocatedResource>(std::move(allocation),
                std::make_unique<relocation::RelocationRecord>(relocation::Class::Written, 0, size, resourceDesc.type == rhi::ResourceType::Buffer));
        } else {
            out = std::make_shared<AllocatedResource>(std::move(allocation));
        }
    } catch (...) {
        return rhi::Result::OutOfMemory;
    }
    return rhi::Result::Ok;
}

std::vector<rhi::ma::OwnerMemoryReport> OwnerReport()
{
    std::vector<rhi::ma::OwnerMemoryReport> rows;
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return rows;
    }
    // Owners can be added between the count and the copy: grow until the copy fits.
    uint32_t capacity = 32;
    for (;;) {
        rows.resize(capacity);
        const uint32_t count = allocator->GetOwnerReport(rows.data(), capacity);
        if (count <= capacity) {
            rows.resize(count);
            return rows;
        }
        capacity = count + 8;
    }
}

bool AllocatorBudget(rhi::ma::Budget& local, rhi::ma::Budget& nonLocal) noexcept
{
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    allocator->GetBudget(&local, &nonLocal);
    return true;
}

rhi::ma::Pool* MemoryGroupPool(MemoryGroup group, rhi::HeapType heapType) noexcept
{
    return DeviceManager::GetInstance().MemoryGroupPool(group, heapType);
}

bool MemoryGroupStatistics(MemoryGroup group, rhi::ma::Statistics& out) noexcept
{
    return DeviceManager::GetInstance().MemoryGroupStatistics(group, out);
}

void RefreshBudget() noexcept
{
    if (auto* allocator = DeviceManager::GetInstance().GetAllocator()) {
        allocator->RefreshBudget();
    }
}

void SetBudgetLimit(rhi::MemorySegmentGroup segmentGroup, uint64_t bytes) noexcept
{
    if (auto* allocator = DeviceManager::GetInstance().GetAllocator()) {
        allocator->SetBudgetLimit(segmentGroup, bytes);
    }
}

void SetSharedBlockBytes(uint64_t bytes) noexcept
{
    DeviceManager::SetSharedBlockBytes(bytes);
}

void SetLocalReserve(uint64_t bytes) noexcept
{
    if (auto* allocator = DeviceManager::GetInstance().GetAllocator()) {
        allocator->SetLocalReserve(bytes);
    }
}

bool Relieve() noexcept
{
    rhi::ma::ReleasedBlocks video{}, system{};
    (void)ReleaseEmptyBlocks(rhi::MemorySegmentGroup::Local, video);
    (void)ReleaseEmptyBlocks(rhi::MemorySegmentGroup::NonLocal, system);
    return video.blocks || system.blocks;
}

rhi::Result CreateCommittedResource(rhi::Device device, const rhi::ResourceDesc& desc, rhi::ResourcePtr& out) noexcept
{
    return WithRelief([&] { return device.CreateCommittedResource(desc, out); });
}

bool BlockCensus(rhi::ma::BlockCensus census[2]) noexcept
{
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    allocator->GetBlockCensus(census);
    return true;
}

bool MemoryGroupBlocks(GroupBlocks (&out)[kMemoryGroups]) noexcept
{
    for (auto& group : out) {
        group = {};
    }
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    // The visit holds each block's vector lock, so it only records the blocks; their groups are looked up after.
    struct Seen {
        const rhi::ma::Pool* pool;
        uint64_t size;
        uint64_t used;
    };
    std::vector<Seen> seen;
    const auto visit = [](void* context, const rhi::ma::BlockVisit& block, const rhi::ma::BlockAllocationVisit*, uint32_t) {
        static_cast<std::vector<Seen>*>(context)->push_back({block.pool, block.size, block.usedBytes});
    };
    seen.reserve(1024);
    allocator->VisitBlocks(rhi::MemorySegmentGroup::Local, visit, &seen);
    allocator->VisitBlocks(rhi::MemorySegmentGroup::NonLocal, visit, &seen);
    auto& devices = DeviceManager::GetInstance();
    for (const auto& block : seen) {
        auto& group = out[static_cast<size_t>(devices.GroupOfPool(block.pool))];
        ++group.blocks;
        group.blockBytes += block.size;
        group.usedBytes += block.used;
        if (block.used == 0) {
            ++group.emptyBlocks;
            group.emptyBytes += block.size;
        } else if (block.used < block.size) {
            ++group.partialBlocks;
        }
    }
    return true;
}

bool ReleaseEmptyBlocks(rhi::MemorySegmentGroup segmentGroup, rhi::ma::ReleasedBlocks& released) noexcept
{
    released = {};
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    released = allocator->ReleaseEmptyBlocks(segmentGroup);
    return true;
}

uint64_t MemoryCapacity(rhi::MemorySegmentGroup segmentGroup) noexcept
{
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    return allocator ? allocator->GetMemoryCapacity(segmentGroup) : 0;
}

} // namespace org::memory
