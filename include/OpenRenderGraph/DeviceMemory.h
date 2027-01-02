#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <rhi.h>
#include <rhi_allocator.h>

#include "Resources/MemoryGroup.h"

namespace org::relocation {
class RelocationRecord;
}

// ORG's device allocator for a host: resources the host owns itself, and the allocator's VRAM report.
namespace org::memory {

// One resource made through ORG's allocator outside any graph resource: an image the host hands to another API, or a staging
// buffer a worker fills. The memory and the resource go with the last reference, so the host keeps it until the GPU is done.
class AllocatedResource {
public:
    explicit AllocatedResource(rhi::ma::AllocationPtr allocation) noexcept;
    // With an owner record (relocation::RecordOf), which the allocation names from here on.
    AllocatedResource(rhi::ma::AllocationPtr allocation, std::unique_ptr<relocation::RelocationRecord> record) noexcept;
    // Frees the memory through ORG's release gate, which holds frees off while the mover reads the allocator's blocks.
    ~AllocatedResource();
    AllocatedResource(const AllocatedResource&) = delete;
    AllocatedResource& operator=(const AllocatedResource&) = delete;

    // The resource. Valid while this object lives.
    rhi::Resource& Resource() noexcept;
    // Where the memory landed: video or system memory, and whether a spillable allocation spilled.
    rhi::ma::AllocationPlacement Placement() const noexcept;
    // The allocation's size in bytes.
    uint64_t Size() const noexcept;
    // Any thread. Whether the mover is emptying its block (relocation::Mover), so the owner may make it again elsewhere with
    // rhi::ma::AllocationFlagCompaction and let this one go.
    bool InDrainingBlock() const noexcept;
    // The heap the memory lives in (rhi::ma::Allocation::GetHeap): invalid for committed memory, which is in no block.
    rhi::HeapHandle Heap() const noexcept;
    // The owner record, when it was made with one (CreateAllocatedResource's withRecord), else null. It starts Written, so the mover
    // leaves the memory alone until its owner names the resource (SetOwner), the re-version (SetReversion) and the class ReadOnly.
    relocation::RelocationRecord* Record() const noexcept { return m_record.get(); }

private:
    rhi::ma::AllocationPtr m_allocation;
    std::unique_ptr<relocation::RelocationRecord> m_record;  // goes with the allocation, after it
};

// Any thread. Creates a resource through ORG's allocator. allocationDesc gives the heap, the flags (AllocationFlagSpillable) and
// the owner label for the report. InvalidCall before the allocator exists (the device is not initialized yet).
// withRecord gives the allocation an owner record (AllocatedResource::Record), so the relocation mover sees it.
rhi::Result CreateAllocatedResource(const rhi::ResourceDesc& resourceDesc, const rhi::ma::AllocationDesc& allocationDesc,
    std::shared_ptr<AllocatedResource>& out, bool withRecord = false) noexcept;

// Any thread. One row per owner label of ORG's allocator (rhi::ma::Allocator::GetOwnerReport). Empty without an allocator.
// The rows' owner strings stay valid while the allocator lives.
std::vector<rhi::ma::OwnerMemoryReport> OwnerReport();

// Any thread. The allocator's figures for video (local) and system (nonLocal) memory. False without an allocator.
bool AllocatorBudget(rhi::ma::Budget& local, rhi::ma::Budget& nonLocal) noexcept;

// Any thread. Fetches the device's usage and budget for the allocator now (rhi::ma::Allocator::RefreshBudget), so AllocatorBudget
// sees a budget that changed while nothing allocated.
void RefreshBudget() noexcept;

// Any thread. For tests: caps the budget the allocator reports for a segment group (rhi::ma::Allocator::SetBudgetLimit; 0 removes
// the cap), as on a card with less memory or with another application holding some.
void SetBudgetLimit(rhi::MemorySegmentGroup segmentGroup, uint64_t bytes) noexcept;

// Any thread. The allocator's blocks per segment group (index 0 video memory, 1 system memory). False without an allocator.
bool BlockCensus(rhi::ma::BlockCensus census[2]) noexcept;

// Before the host attaches a device. The size of the allocator's shared blocks (MemoryGroup::Default); 0 leaves its own, 64 MiB. A block
// stays while anything in it lives, so after a peak each long-lived small buffer can hold a whole one: smaller blocks leave less behind.
// What is larger than half a block gets memory of its own.
void SetSharedBlockBytes(uint64_t bytes) noexcept;

// Any thread. How much of the video memory budget spillable allocations leave free (rhi::ma::Allocator::SetLocalReserve).
void SetLocalReserve(uint64_t bytes) noexcept;

// Any thread. Frees every empty block of the segment group's pools (rhi::ma::Allocator::ReleaseEmptyBlocks), the one
// each pool keeps in reserve included. False, freeing nothing, without an allocator.
bool ReleaseEmptyBlocks(rhi::MemorySegmentGroup segmentGroup, rhi::ma::ReleasedBlocks& released) noexcept;

// Any thread, under any lock but the allocator's. What a creation does when the device refused it memory: frees the allocator's empty
// blocks. Whether it freed any, so that another try makes sense. The frees that wait in the driver queue need nothing: a refused
// allocation empties it before it fails.
bool Relieve() noexcept;

// Any thread. Runs create, which returns an rhi::Result, once more when the device was out of memory and Relieve helped. It never waits.
template <class Create>
rhi::Result WithRelief(Create&& create) noexcept {
    const auto result = create();
    return result == rhi::Result::OutOfMemory && Relieve() ? create() : result;
}

// Any thread. rhi::Device::CreateCommittedResource with relief, for a resource outside the allocator.
rhi::Result CreateCommittedResource(rhi::Device device, const rhi::ResourceDesc& desc, rhi::ResourcePtr& out) noexcept;

// Any thread. The size of the memory a segment group's heaps hold (the card's VRAM for Local). 0 without an allocator.
uint64_t MemoryCapacity(rhi::MemorySegmentGroup segmentGroup) noexcept;

// Any thread. A memory group's block pool for a heap type, for rhi::ma::AllocationDesc::customPool: made on first use. Null for
// MemoryGroup::Default, a heap type the group has no pool for, before the allocator exists, or when the pool could not be made.
rhi::ma::Pool* MemoryGroupPool(MemoryGroup group, rhi::HeapType heapType) noexcept;

// Any thread. The blocks and allocations of a memory group's own pools, all heap types together (MemoryGroup::PerFrame). False
// for MemoryGroup::Default, whose memory is the allocator's own blocks, and while the group has no pool yet.
bool MemoryGroupStatistics(MemoryGroup group, rhi::ma::Statistics& out) noexcept;

// One memory group's blocks by fill: the census of what its pools keep.
struct GroupBlocks {
    uint32_t blocks = 0;
    uint32_t emptyBlocks = 0;    // no allocation in them
    uint32_t partialBlocks = 0;  // some allocation, some free space
    uint64_t blockBytes = 0;
    uint64_t usedBytes = 0;
    uint64_t emptyBytes = 0;     // the empty blocks' size
};

// The number of memory groups, Default included: the size of MemoryGroupBlocks' array.
inline constexpr size_t kMemoryGroups = 7;

// Any thread. Each memory group's blocks in both segment groups, indexed by MemoryGroup; Default counts the allocator's own pools.
// Visits every block (rhi::ma::Allocator::VisitBlocks), so for a census on request, not every frame. False without an allocator.
bool MemoryGroupBlocks(GroupBlocks (&out)[kMemoryGroups]) noexcept;

} // namespace org::memory
