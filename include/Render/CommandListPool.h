#pragma once

#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <span>
#include <rhi.h>
#include "Render/CommandListDemand.h"
#include "Render/Runtime/ITaskService.h"


namespace org {

// Command lists share command allocators. Each shared allocator is a shard. On Vulkan a shard is one VkCommandPool.
// Every pool costs driver memory as soon as one of its buffers is recorded (about 2 MB of VRAM each on AMD). Sharing
// keeps the number of pools near the number of lists that record at the same time, instead of the number of lists.
//
// The threading rule. Vulkan requires external synchronization of a pool for every reset, begin, recorded command, end
// and free of any buffer in it. So:
// - A thread touches a list's commands only while the list's pair holds the claim on the list's shard. A shard has one
//   claim.
// - The claim is taken when the list is begun (CommandListPool::Begin, or Request, which begins). The claim travels with
//   the pair. A list begun on one thread may be recorded on another, when the hand-over orders the two.
// - The claim is released when the list is closed (CommandListPair::EndRecording). Recycling, discarding or destroying
//   the pair also releases it.
// - Taking a claim never waits. Begin takes the list's own shard when it is free. Otherwise it takes another free shard,
//   or makes a new one. So the shard count follows the peak number of open lists.
// - A list is freed only by a thread that holds its shard's claim. A list dropped without it goes to its shard's
//   orphans. The next claimant of the shard frees it.
// - On Vulkan a shard's allocator is never reset as a whole. Each list is reset on its own when it is begun. So a kept list, or one
//   the GPU still runs, stays valid while other lists of its shard are reset. Trim runs only under a claim.
// - Submitting a closed list, or executing a closed secondary from another list, needs no claim.
//
// D3D12 allocators cannot reset one list alone (rhi::CommandAllocator::SupportsSharedLists): a list's reset adds to its
// allocator's memory, and only the allocator's reset frees it. Lists still share shards there, because the AMD driver
// removes the device once about 2048 allocators hold command memory. The D3D12 rules:
// - A list is live from its Begin until it is back in the pool's idle set or freed: until then the GPU may run its
//   recording, or its holder may submit it again. A list acquired but not begun yet is not live. Its last recording
//   is done.
// - Begin resets the whole allocator when no other list of the shard is live. The lists one acquisition takes from a
//   shard then share one allocator reset: the first Begin resets it, and the others record onto it.
// - Otherwise a new list is reset onto the allocator, which adds its commands to the allocator's memory, while every
//   recording since the reset is live and there are fewer than kRecordingsPerShard. Once a list of the shard went idle,
//   or would be begun again, its dead recording stays until the reset, and the shard takes no more: a live list there
//   would keep the dead recordings from being freed. So the lists that share a reset were begun together.
// - A shard that cannot record a list sends it to another shard when it is begun.
// - A list records only in a shard of its lifetime (CommandListLifetime). Kept lists live for many frames, and one in a
//   shard would keep the shard from resetting. Apart, the per-frame shards reset once their frames are done.
// - A kept list records only in a shard of its group (CommandListPair::group): the kept lists its holder lets go together,
//   such as an epoch's kept recordings. A group's old lists then drain from their shards as its new ones record into
//   fresh ones, and no other group's list keeps those shards from resetting.

// How long the holder of a list keeps it once it is recorded. D3D12 records the two in separate shards.
enum class CommandListLifetime : uint8_t {
    // Back in the pool, or begun again, within a few frames.
    Frame,
    // Submitted again for many frames: a kept recording, a cached ticket handoff, an inline late batch's list kept for its key.
    Kept,
};

class CommandAllocatorShard {
public:
    CommandAllocatorShard(rhi::CommandAllocatorPtr allocator, bool shared, CommandListLifetime lifetime) noexcept;
    ~CommandAllocatorShard();
    CommandAllocatorShard(const CommandAllocatorShard&) = delete;
    CommandAllocatorShard& operator=(const CommandAllocatorShard&) = delete;

    const rhi::CommandAllocator& Allocator() const noexcept { return m_allocator.Get(); }
    // Only the claimant uses the mutable allocator (reset, trim).
    rhi::CommandAllocator& Allocator() noexcept { return m_allocator.Get(); }
    // True when one list of the allocator can be reset alone (Vulkan). False on D3D12 (see the rules above).
    bool Shared() const noexcept { return m_shared; }
    // D3D12: the lifetime of the lists that record in this shard.
    CommandListLifetime Lifetime() const noexcept { return m_lifetime; }

    bool TryClaim() noexcept {
        uint32_t expected = 0;
        return m_claims.compare_exchange_strong(expected, 1, std::memory_order_acquire, std::memory_order_relaxed);
    }
    // One more claim by the thread that holds the shard (CommandListPool::BeginGroup): its lists are recorded in turn.
    void AddClaim() noexcept { m_claims.fetch_add(1, std::memory_order_relaxed); }
    void Release() noexcept { m_claims.fetch_sub(1, std::memory_order_release); }
    bool Claimed() const noexcept { return m_claims.load(std::memory_order_acquire) != 0; }

    // Frees the list now if the shard is free. Otherwise the shard's next claimant frees it.
    void Orphan(rhi::CommandListPtr&& list) noexcept;
    // Frees the orphaned lists. Only the claimant calls this.
    void DestroyOrphans() noexcept;
    bool HasOrphans() const noexcept { return m_orphanCount.load(std::memory_order_acquire) != 0; }

    // Lists alive in this shard, orphans included. A shard with none can be dropped.
    std::atomic<uint32_t> lists{0};
    // D3D12: live lists of this shard (see the rules above). Only a claimant adds to it.
    std::atomic<uint32_t> live{0};
    // D3D12: recordings since the allocator's last reset. Only the claimant uses it.
    uint32_t recordings = 0;
    // D3D12, kept lists: the group of the lists recorded since the last reset. Only the claimant uses it.
    uint64_t group = 0;

    // Unshared (D3D12) allocators alive in the process, and their peak.
    static size_t LiveUnsharedAllocators() noexcept;
    static size_t PeakUnsharedAllocators() noexcept;

private:
    rhi::CommandAllocatorPtr m_allocator;
    bool m_shared = false;
    CommandListLifetime m_lifetime = CommandListLifetime::Frame;
    // Claims held, all by one thread (TryClaim takes a free shard only).
    std::atomic<uint32_t> m_claims{0};
    std::mutex m_orphanMutex;
    std::vector<rhi::CommandListPtr> m_orphans;
    std::atomic<size_t> m_orphanCount{0};
};

// A command list and the allocator it records from. A pool's pair names the list's shard. A pair made outside a pool
// owns its allocator instead.
struct CommandListPair {
    rhi::CommandAllocatorPtr allocator;  // only for a pair made outside a pool
    rhi::CommandListPtr list;
    std::shared_ptr<CommandAllocatorShard> shard;  // only for a pool's pair
    // What its holder does with the list once it is recorded. Begin records the list in a shard of this lifetime (D3D12).
    CommandListLifetime lifetime = CommandListLifetime::Frame;
    // A kept list's group: the kept lists its holder lets go together (CommandListPool::NewGroup, or the holder's own key).
    uint64_t group = 0;

    CommandListPair() = default;
    CommandListPair(CommandListPair&& other) noexcept;
    CommandListPair& operator=(CommandListPair&& other) noexcept;
    CommandListPair(const CommandListPair&) = delete;
    CommandListPair& operator=(const CommandListPair&) = delete;
    ~CommandListPair() { ReleaseList(); }

    // True between the pool's Begin and EndRecording. The pair then holds its shard's claim.
    bool Recording() const noexcept { return m_claimed; }
    // Call after the list is closed. Gives up the shard's claim, so other lists of the shard can be begun.
    void EndRecording() noexcept {
        if (m_claimed && shard) shard->Release();
        m_claimed = false;
    }

private:
    friend class CommandListPool;
    void ReleaseList() noexcept;
    // D3D12: the list stops counting in its shard's live lists.
    void EndLive() noexcept {
        if (m_live && shard) shard->live.fetch_sub(1, std::memory_order_release);
        m_live = false;
    }
    bool m_claimed = false;
    bool m_live = false;  // D3D12: the list counts in its shard's live lists
    bool m_checkedOut = false;  // the list counts in its pool's checked-out lists
};

class CommandListPool {
public:
    struct Diagnostics {
        size_t lastRequestedCount = 0;
        size_t availableCount = 0;
        size_t checkedOutCount = 0;
        size_t inFlightCount = 0;
        size_t preparedDeficit = 0;
        size_t backgroundResetPendingCount = 0;  // always 0. Lists are reset when they are begun.
        size_t totalOwnedCount = 0;
        size_t readyTargetCount = 0;
        size_t capacityTargetCount = 0;
        size_t shardCount = 0;
        uint64_t acquisitionWaitCount = 0;
        uint64_t acquisitionWaitDurationNs = 0;
        uint64_t inlineCreateFallbackCount = 0;
        uint64_t resetsTakenOver = 0;  // acquisitions that took over a queued reset and made their lists themselves
        uint64_t startupStallCount = 0;
        uint64_t growthStallCount = 0;
        uint64_t backgroundCreatedCount = 0;
        uint64_t backgroundResetCount = 0;  // idle lists the background worker freed
        uint64_t acquiredCount = 0;
        uint64_t recycleQueuedCount = 0;
    };

    // secondary: the pool makes secondary lists (Device::CreateSecondaryCommandList). Begin resets them but does not begin
    // them. The recorder begins each one with CommandList::BeginSecondary. External epochs use these
    // (ExternalEpochExecution).
    CommandListPool(rhi::Device& device, rhi::QueueKind type, bool secondary = false);
    ~CommandListPool();
    void ShutdownBackgroundReset();

    // A pair begun on the calling thread. It holds its shard's claim (see the threading rule above). Call
    // CommandListPair::EndRecording after closing the list.
    CommandListPair Request(CommandListLifetime lifetime = CommandListLifetime::Frame, uint64_t group = 0);
    // Pairs for one recording generation, not begun, of the given lifetime. Kept pairs share the group, a new one when
    // group is 0. The recorder calls Begin on each one, then EndRecording after closing it. The background worker then
    // tops up the idle lists for the next generation. Lists are made on the calling thread only at startup, when demand
    // grows, or when no worker is available.
    std::vector<CommandListPair> AcquireBatch(size_t count, uint64_t completedFenceValue,
        CommandListLifetime lifetime = CommandListLifetime::Frame, uint64_t group = 0);
    // A group for kept lists that are acquired apart and let go together.
    static uint64_t NewGroup() noexcept;

    // Resets the pair's list, begins it and takes its shard's claim. A secondary list is reset but not begun. The GPU
    // must be done with the list. A pair that already holds its claim is reset again under it. An empty pair gets a new
    // list, which then counts as checked out until the pair goes back. The pair's list may be swapped for another idle
    // list of the pool, so read pair.list only after this call.
    void Begin(CommandListPair& pair);
    // Begin for pairs that the calling thread records one after another: they share one shard's claim where allocators
    // share lists, so a batch takes one command pool instead of one each. Each pair still calls EndRecording.
    void BeginGroup(std::span<CommandListPair* const> pairs);

    // Publish known future demand without waiting. Compilation/planning may use
    // this as soon as a recording layout is available.
    void PublishDemand(size_t requiredCount, uint64_t completedFenceValue);

    // Recycle a pair after execution. If fenceValue is 0 the pair is idle at once. Otherwise it becomes idle once
    // RecycleCompleted is called with a sufficiently large fence value.
    void Recycle(CommandListPair&& pair, uint64_t fenceValue);

    // The frame's ownership already proves that the GPU is done with the pair. It is idle at once. Its list is reset
    // when it is next begun. No work is scheduled from the retirement thread.
    void RecycleForNextRequest(CommandListPair&& pair);
    // Drops a pair whose list is in an unknown state. The list is freed under its shard's claim.
    void Discard(CommandListPair&& pair) noexcept;

    // Make any completed command lists idle.
    void RecycleCompleted(uint64_t completedFenceValue);

    bool Secondary() const noexcept { return m_secondary; }

    Diagnostics GetDiagnostics() const {
        std::lock_guard lock(m_mutex);
        return m_diagnostics;
    }

private:
    // Takes the claim on a free shard that can take a new list of the lifetime, or makes a new claimed shard. Never
    // waits. mayCreate false: returns null when no free shard can take one.
    std::shared_ptr<CommandAllocatorShard> ClaimAnyShard(CommandListLifetime lifetime, uint64_t group, bool mayCreate = true);
    // True when the pair's list may record in the shard: any shard on Vulkan, one of the pair's lifetime on D3D12.
    static bool Fits(const CommandAllocatorShard& shard, const CommandListPair& pair) noexcept {
        return shard.Shared() || shard.Lifetime() == pair.lifetime;
    }
    // A pair leaves or comes back to the checked-out lists. Under m_mutex.
    void CheckOutLocked(CommandListPair& pair) noexcept;
    void CheckInLocked(CommandListPair& pair) noexcept;
    // D3D12: true when a claimed shard can record one more list of the group. ownLive: the begun list is one of the
    // shard's live lists.
    static bool CanRecord(const CommandAllocatorShard& shard, bool ownLive, uint64_t group) noexcept;
    // Idle-set changes, under m_mutex. A list that goes idle is no longer live.
    void PushAvailableLocked(CommandListPair&& pair);
    CommandListPair PopAvailableLocked();
    std::shared_ptr<CommandAllocatorShard> CreateShard(CommandListLifetime lifetime);
    // Makes a list in a shard the caller has claimed. A primary list is closed, so Begin can reset it.
    rhi::CommandListPtr CreateList(CommandAllocatorShard& shard);
    // Resets the pair's list under the claim the pair holds.
    void ResetClaimed(CommandListPair& pair);
    // D3D12: begins the pair's own list, or an idle one, in a free shard that can record it, when the list's own shard
    // cannot. A D3D12 list can be reset onto any allocator, so the list moves instead of a new one being made. False when
    // no list's shard is free, or on Vulkan.
    bool Rehome(CommandListPair& pair);
    // Makes idle lists, for the background worker or the inline fallback.
    // mayCreateShard false: only a free shard is used, and fewer pairs (or none) are made when there is none.
    std::vector<CommandListPair> CreateIdlePairs(size_t count, bool mayCreateShard = true);
    // Frees idle lists over the targets, frees orphans and trims the shards. Then drops shards with no lists.
    void ShedIdle();
    bool SheddableLocked() const noexcept;
    void BackgroundResetDrain();
    bool ScheduleBackgroundReset();
    void UpdateDiagnosticsCountsLocked();
    size_t TotalOwnedLocked() const noexcept;

    rhi::Device m_device;
    rhi::QueueKind m_type;
    bool m_secondary = false;
    std::atomic<uint64_t> m_nextDebugNameId{ 1 };
    Diagnostics m_diagnostics{};

    mutable std::mutex m_mutex;
    std::condition_variable m_availableReady;
    std::shared_ptr<org::runtime::ITaskService> m_taskService;
    std::shared_ptr<org::runtime::ITaskScope> m_taskScope;
    // The background reset: none, queued (its task has not started), or running. A queued one is run by whoever takes it
    // first: its task, or an acquisition that needs lists now.
    enum class ResetState : uint8_t { Idle, Queued, Running };
    std::atomic<ResetState> m_resetState{ResetState::Idle};
    bool m_stopBackgroundReset = false;
    size_t m_backgroundCreateActiveCount = 0;
    size_t m_checkedOutCount = 0;
    // How many lists to have idle and to own.
    CommandListDemand m_demand;
    // Whether the device's allocators share lists. Unknown (-1) until the first shard is made.
    int m_sharedLists = -1;
    // Shards a move (Rehome) left without lists since the last shed: the background reset drops them.
    size_t m_emptiedShards = 0;
    std::exception_ptr m_backgroundFailure;

    std::string m_telemetryPrefix;

    // The shards, guarded by m_mutex. Declared before the lists so that the lists are destroyed first.
    std::vector<std::shared_ptr<CommandAllocatorShard>> m_shards;
    // Idle lists. The GPU is done with them. They are reset when begun.
    std::vector<CommandListPair> m_available;
    std::deque<std::pair<uint64_t, CommandListPair>> m_inFlight;
};


} // namespace org
