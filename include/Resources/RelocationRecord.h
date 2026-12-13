#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rhi::ma {
class Allocation;
}

namespace org {
class Resource;
}

// Owner records for relocation.
// Each tracked allocation carries a RelocationRecord. Allocation::SetPrivateData points at it, so the mover, which only
// sees allocations, can find out whether a move is allowed. The record lives as long as the allocation's TrackedHandle.
namespace org::relocation {

    struct Relocation;
    enum class IgnoreReason : uint8_t;

    // An owner that moves its resource by making a new one in new memory (a re-version), rather than by switching the resource's backing
    // in place: an import whose owner made its memory (a texture streaming window). The old resource stays valid, with its memory, until
    // its owner and its users let it go. Set on the allocation's record (RelocationRecord::SetReversion).
    class IReversion
    {
    public:
        virtual ~IReversion() = default;
        // The mover's worker: the new resource, made in new memory, and the relocation that copies the old one into it (Relocation::adopt
        // set). It allocates with rhi::ma::AllocationFlagCompaction, so the move opens no block. Null, with why, when it should not move now
        // (NoRoom: no hole takes it). Any thread: it records and submits nothing.
        virtual std::unique_ptr<Relocation> PrepareReversion(IgnoreReason& why) = 0;
    };

// When a backing may move to new memory.
enum class Class : uint8_t {
    ReadOnly,  // Any time. Nothing writes it any more (a sealed resource or version).
    Written,   // Never by the mover. Passes write it, so a copy made ahead of its users' switch could miss a write.
    Pinned,    // Never. Mapped heaps, alias heaps, shared resources, handed-out addresses.
    Count
};

// Why a relocation was not committed.
enum class IgnoreReason : uint8_t {
    NoRecord,        // The backing has no owner record, so nothing says it may move.
    Pinned,          // Its class is Pinned.
    Written,         // Its class is Written.
    Expired,         // The resource is gone.
    Stale,           // Its backing changed between the move's preparation and its commit.
    Unsupported,     // A kind of resource the follow path cannot move (multisampled, depth-stencil, exempt, ...).
    Failed,          // Making the new backing or the copy failed.
    Held,            // Something holds it (relocation::Hold).
    NoRoom,          // No block that stays has a hole for it (rhi::ma::AllocationFlagCompaction).
    Busy,            // An earlier move of it is still under way, or the host had no room to queue the copy.
    Count
};

const char* ClassName(Class value) noexcept;
const char* IgnoreReasonName(IgnoreReason value) noexcept;

// A backing asked for with rhi::ma::AllocationFlagCompaction found no hole.
struct NoRoom : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The record an allocation's private data points at.
// The class may change while the allocation lives, so it is atomic. The live counts by class follow the change.
class RelocationRecord {
public:
    RelocationRecord(Class initial, uint64_t resourceID, uint64_t sizeBytes, bool buffer = false) noexcept;
    ~RelocationRecord();
    RelocationRecord(const RelocationRecord&) = delete;
    RelocationRecord& operator=(const RelocationRecord&) = delete;

    Class GetClass() const noexcept { return m_class.load(std::memory_order_acquire); }
    void SetClass(Class value) noexcept;
    // How often the class was set to anything but ReadOnly. A queued move compares it at its switch: the backing may have been written
    // since the copy, though it is ReadOnly again.
    uint32_t TimesUnsealed() const noexcept { return m_timesUnsealed.load(std::memory_order_acquire); }
    // The global resource ID of the owning resource (Resource::GetGlobalResourceID). 0 when it has none.
    uint64_t ResourceID() const noexcept { return m_resourceID.load(std::memory_order_acquire); }
    void SetResourceID(uint64_t id) noexcept { m_resourceID.store(id, std::memory_order_release); }
    uint64_t SizeBytes() const noexcept { return m_sizeBytes; }
    bool IsBuffer() const noexcept { return m_buffer; }
    // The resource whose backing this allocation is. The mover, which only sees allocations, moves the resource through it.
    // Set by the owner (BackedResource::ApplyRelocationClass, BackedResource::NoteRelocationOwner). Null when no resource owns the
    // allocation, or when the resource is gone.
    std::shared_ptr<Resource> Owner() const;
    void SetOwner(std::weak_ptr<Resource> owner);
    // The owner without taking a reference, for a thread that must not be the one to drop the last (the mover's planner).
    std::weak_ptr<Resource> OwnerWeak() const;
    // Who moves the resource by a re-version (IReversion), when its owner is not a backed resource the mover can move itself. Any thread.
    void SetReversion(std::weak_ptr<IReversion> reversion);
    std::weak_ptr<IReversion> ReversionWeak() const;
    // The allocation is a backing its resource moved away from (Service::Commit marks it at the switch). Its free is poisoned
    // first while ORG_RELOCATION_POISON is on (ReleaseAllocation). Any thread.
    void MarkMovedAway() noexcept { m_movedAway.store(true, std::memory_order_release); }
    bool MovedAway() const noexcept { return m_movedAway.load(std::memory_order_acquire); }

private:
    std::atomic<bool> m_movedAway{false};
    std::atomic<Class> m_class;
    std::atomic<uint32_t> m_timesUnsealed{0};
    std::atomic<uint64_t> m_resourceID;
    uint64_t m_sizeBytes = 0;
    bool m_buffer = false;
    mutable std::mutex m_ownerMutex;
    std::weak_ptr<Resource> m_owner;
    std::weak_ptr<IReversion> m_reversion;  // under m_ownerMutex
};

// The record of an allocation. Null when the allocation has none (untracked allocations, placed resources).
RelocationRecord* RecordOf(const rhi::ma::Allocation* allocation) noexcept;

// Counters for the application's VRAM report. All of them count since startup, except the live ones.
struct Stats {
    uint64_t moved = 0;       // relocations committed
    uint64_t movedBytes = 0;  // their sizes
    std::array<uint64_t, static_cast<size_t>(IgnoreReason::Count)> ignored{};  // relocations not committed, by reason
    uint64_t retired = 0;       // old backings freed after their move
    uint64_t retiredBytes = 0;  // their sizes
    uint64_t awaitingRetirement = 0;       // live: old backings that moved and are not freed yet
    uint64_t awaitingRetirementBytes = 0;  // live: their sizes
    std::array<uint64_t, static_cast<size_t>(Class::Count)> records{};      // live: owner records by class
    std::array<uint64_t, static_cast<size_t>(Class::Count)> recordBytes{};  // live: their allocation sizes
    uint64_t journalHead = 0;  // entries written to the relocation journal
    // Poisoning (Service::SetPoison, development builds).
    uint64_t poisonKept = 0;       // live: freed allocations kept after their fill
    uint64_t poisonKeptBytes = 0;  // live: their sizes
};
// Any thread.
Stats GetStats() noexcept;

// The sealed-write check. A Static (sealed) resource is never written, so it may move at any time. Reported here:
// - a pass that writes one, at its graph's plan (RenderGraph::Impl::CheckSealedWrites);
// - a writable view (UAV, RTV or DSV) made on one (GloballyIndexedResource).
// Each resource is reported once. The handler decides what follows (a host ends the process in development builds); without
// one the report is logged as an error. Not covered: a write through a buffer's device address, and a copy recorded outside
// the graphs. Any thread.
using SealedWriteHandler = std::function<void(std::string_view message)>;
// Before the first frame.
void SetSealedWriteHandler(SealedWriteHandler handler);
void ReportSealedWrite(const Resource& resource, std::string_view what);

namespace detail {
// Counter updates for the relocation service. Any thread.
void NoteMoved(uint64_t bytes) noexcept;
void NoteIgnored(IgnoreReason reason) noexcept;
void NoteAwaitingRetirement(uint64_t bytes) noexcept;
void NoteRetired(uint64_t bytes) noexcept;
void NoteJournalHead(uint64_t head) noexcept;
void NotePoisonKept(int64_t count, int64_t bytes) noexcept;
}

} // namespace org::relocation
