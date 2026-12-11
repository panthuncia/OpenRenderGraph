// org::memory: ORG's device allocator for resources a host owns itself, and the allocator's VRAM report.
#include "OpenRenderGraph/DeviceMemory.h"

#include <utility>

#include "Managers/Singletons/DeviceManager.h"
#include "Resources/AllocationRelease.h"
#include "Resources/Defragmenter.h"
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
                std::make_unique<relocation::RelocationRecord>(relocation::Class::Written, 0, size));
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

bool BlockCensus(rhi::ma::BlockCensus census[2]) noexcept
{
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    allocator->GetBlockCensus(census);
    return true;
}

bool ReleaseEmptyBlocks(rhi::MemorySegmentGroup segmentGroup, rhi::ma::ReleasedBlocks& released) noexcept
{
    released = {};
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) {
        return false;
    }
    // Safe during a defragmentation campaign: a block with open moves is never empty and never freed, and the campaign's
    // cursor notices removed blocks (the block-set generation).
    released = allocator->ReleaseEmptyBlocks(segmentGroup);
    return true;
}

bool PlanSpillDrain(const rhi::ma::DrainPolicy& policy, rhi::ma::DrainReport& report) noexcept
{
    report = {};
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    return allocator && allocator->PlanSpillDrain(policy, report);
}

uint64_t MemoryCapacity(rhi::MemorySegmentGroup segmentGroup) noexcept
{
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    return allocator ? allocator->GetMemoryCapacity(segmentGroup) : 0;
}

} // namespace org::memory
