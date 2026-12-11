#pragma once

#include <memory>
#include <vector>

#include <rhi_allocator.h>

#include "Resources/RelocationRecord.h"

// The one place ORG frees allocator memory it owns: tracked allocations (TrackedHandle), resources a host owns
// (memory::AllocatedResource) and old ranges the defragmenter kept (relocation::Defragmenter).
//
// A defragmentation pass names allocations by raw pointer between BeginPass and EndPass. The allocator does not lock them in that
// time, so a free on another thread would leave the pass with a freed allocation. While a ReleaseHold is alive, frees wait in a
// list and run when the last hold ends.
namespace org::relocation {

// Any thread. Frees the allocation, then its owner record. While a hold is alive, both wait until the last hold ends.
// While poisoning is on (SetPoison), an allocation whose record a move left (RelocationRecord::MovedAway) is not freed: it waits
// for the owner thread to fill it with a pattern and keep it a while (TakePoisoned), so a late reader of the old memory reads
// the pattern instead of data that still looks right.
void ReleaseAllocation(rhi::ma::AllocationPtr allocation, std::unique_ptr<RelocationRecord> record = {}) noexcept;

// ORG_RELOCATION_POISON, a development switch (Service reads it). Any thread.
void SetPoison(bool on) noexcept;
bool PoisonEnabled() noexcept;
// Owner thread: the allocations parked for poisoning since the last call. The caller frees each one in the end
// (destroying a PoisonedRelease frees its allocation, then its record).
struct PoisonedRelease {
    // In this order, so the allocation is destroyed before its record.
    std::unique_ptr<RelocationRecord> record;
    rhi::ma::AllocationPtr allocation;
};
std::vector<PoisonedRelease> TakePoisoned() noexcept;
// Any thread: frees what TakePoisoned handed out, through the holds as ReleaseAllocation does, without parking it for poison again.
void ReleasePoisoned(PoisonedRelease release) noexcept;

// Holds frees off while it lives. Its constructor waits for frees that already started to finish, so no free runs while a hold is
// alive. Holds may nest. Do not take one inside a free.
class ReleaseHold {
public:
    ReleaseHold();
    ~ReleaseHold();
    ReleaseHold(const ReleaseHold&) = delete;
    ReleaseHold& operator=(const ReleaseHold&) = delete;
};

// Any thread: the frees waiting for the holds to end, and their bytes.
struct ParkedReleases {
    uint64_t count = 0;
    uint64_t bytes = 0;
};
ParkedReleases GetParkedReleases() noexcept;

} // namespace org::relocation
