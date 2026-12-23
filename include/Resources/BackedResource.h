#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include <rhi.h>

#include "Resources/RelocationRecord.h"


// Graph-facing contract for resources whose API handle is backed by a concrete GPU allocation.
// RenderGraph should depend on this capability instead of specific resource subclasses.
namespace org {

class AliasHeapGeneration;
class Resource;
struct BindlessResourceViews;

// Allocation ownership only: never implies descriptor-slot or alias-range
// ownership. Unsupported backings return an empty snapshot.
struct BackingAllocationSnapshot {
    uint64_t resourceID = 0, generation = 0;
    rhi::Resource resource;
    std::shared_ptr<const void> lease;
    uint64_t bufferByteSize = 0; // Zero for textures/unknown size.
    // Populated only for placed resources. This is lifetime and physical
    // identity metadata for ordered admission; it does not reserve the range.
    std::shared_ptr<const AliasHeapGeneration> aliasHeap;
    uint64_t aliasPoolID = 0;
    uint64_t aliasOffset = 0;
    uint64_t aliasSize = 0;
    explicit operator bool() const noexcept { return resource.GetHandle().valid() && lease; }
};

// What a backing's version may be used for. It only moves down this list, and the last two are final.
enum class VersionState : uint8_t {
    Prepared,   // The destination of a move that is not published. Recordings may bind it; none may be submitted.
    Current,    // What new recordings bind.
    Replica,    // A move left it behind with the same contents. A reason to record again, never a reason to refuse the work.
    Revoked,    // A strict move ended its compatibility generation. Work that reads or writes it would use lost contents.
    Abandoned,  // A destination whose move was called off. It never gets the contents it was made for.
};
const char* VersionStateName(VersionState value) noexcept;

// The versions of one logical resource that may stand in for each other: they hold the same contents, or held them when they were
// left behind. Moves hand it on, in place or to another resource. A strict move ends it and starts the next one, which refuses every
// earlier version at once, however many moves lie between.
struct CompatibilityGeneration {
    explicit CompatibilityGeneration(uint64_t value) noexcept : number(value) {}
    const uint64_t number;
    std::atomic<bool> ended{false};
};

// What a backing is read through: its bindless views, and what keeps their descriptor slots from being given to other views.
struct BackingViews {
    std::shared_ptr<const BindlessResourceViews> views;
    std::shared_ptr<const void> slots;
};

// One backing of a resource, as its users pin it: the allocation snapshot of one backing generation, immutable once made, with the
// descriptor slots, the device address and the view ref pair that go with it. A publication or recording holds it (a shared_ptr),
// which keeps all of them alive. Holding it is no permission to submit: the state says whether work that bound it may still run
// (RenderGraph::Impl::PersistentTicketEligible).
struct BackingVersion {
private:
    mutable std::shared_ptr<const void> m_lentStorage;  // before the allocation, so it goes after it
public:
    explicit BackingVersion(BackingAllocationSnapshot snapshot, VersionState state = VersionState::Current) noexcept
        : allocation(std::move(snapshot)), m_state(state) {}
    BackingAllocationSnapshot allocation;
    VersionState State() const noexcept {
        const auto state = m_state.load(std::memory_order_acquire);
        if (state != VersionState::Current && state != VersionState::Replica) return state;
        const auto* compatibility = m_compatibility.load(std::memory_order_acquire);
        return compatibility && compatibility->ended.load(std::memory_order_acquire) ? VersionState::Revoked : state;
    }
    // Another version took its place: a recording that bound it should be made again.
    bool MovedAway() const noexcept { return State() >= VersionState::Replica; }
    bool MaySubmit() const noexcept {
        const auto state = State();
        return state == VersionState::Current || state == VersionState::Replica;
    }
    // This backing's device address, and a ref into its buffer view ref pair. Both stand while the version is held: BasicRHI makes
    // the pair on the first call and frees it with the native buffer. 0 and null for a texture. Any thread.
    uint64_t DeviceAddress() const noexcept;
    rhi::BufferViewRef ViewRef(uint64_t byteOffset = 0) const noexcept;
    // The memory below a backing that another API made is lent: the native object doesn't keep it. A move of that API's hands over what
    // does, and this version holds it as it holds everything else its users read. Owner thread, once, after the move left it behind.
    void HoldLentStorage(std::shared_ptr<const void> storage) const noexcept { m_lentStorage = std::move(storage); }
    // The number of its compatibility generation.
    uint64_t Compatibility() const noexcept {
        const auto* compatibility = m_compatibility.load(std::memory_order_acquire);
        return compatibility ? compatibility->number : 0;
    }
    // Since it stopped being current or was called off. 0 while it has not, and for a version first captured after that.
    double LeftSeconds() const noexcept;
    // Moves the state on. False, and nothing changes, when the state cannot follow the one it has: a prepared version is published
    // or abandoned, and a current one becomes a replica. A version is revoked only with its whole compatibility generation.
    bool Advance(VersionState next) const noexcept;
    // Moves whenever some version that could be submitted no longer can, and whenever a prepared one is made. A check that passed
    // holds until it moves. A move to a replica leaves it alone.
    static uint64_t StrictSerial() noexcept { return s_strictSerial.load(std::memory_order_acquire); }
    // Moves whenever some version that was current no longer is (MovedAway), for any reason. A recording found current stays so until it
    // moves. A move of a resource nobody captured leaves it alone.
    static uint64_t SupersededSerial() noexcept { return s_supersededSerial.load(std::memory_order_acquire); }
private:
    friend class BackingVersionOwner;
    void Join(std::shared_ptr<const CompatibilityGeneration> compatibility) const;
    mutable std::atomic<VersionState> m_state;
    mutable std::atomic<int64_t> m_leftAt{0};  // steady clock
    mutable std::atomic<const CompatibilityGeneration*> m_compatibility{nullptr};  // held by m_held
    // The slots of every set of views this backing had. A backing gets a view it lacked by a new set, and readers of the older set
    // go on using its slots. Changed only by the owner, under its locks.
    mutable std::vector<std::shared_ptr<const void>> m_slots;
    // Every compatibility generation it was in: State may read the one before while a publication joins it to the next. Changed
    // only by the owner, under its locks.
    mutable std::vector<std::shared_ptr<const CompatibilityGeneration>> m_held;
    inline static std::atomic<uint64_t> s_strictSerial{0};
    inline static std::atomic<uint64_t> s_supersededSerial{0};
};

// The current backing of a resource as it was at one moment. Nothing in it comes from another backing.
struct CapturedBacking {
    std::shared_ptr<const BackingVersion> version;
    std::shared_ptr<const BindlessResourceViews> views;
};

// Makes the versions of a resource's backings: a resource with a backing of its own (BackedResource), or an import.
class BackingVersionOwner {
public:
    virtual ~BackingVersionOwner() = default;
    virtual uint64_t GetBackingGeneration() const = 0;
    // Borrowed synchronous callers need the immutable allocation metadata but must not manufacture an ownership lease. Async
    // publication requests the default retained form.
    virtual BackingAllocationSnapshot CaptureBackingAllocation(bool /*retain*/ = true) { return {}; }
    // The lock every change of the backing or its views holds. A capture holds it throughout: a commit moves the backing on the
    // render thread while the host's thread captures, and another graph of the arena can re-place it on its own thread.
    // Order: after an owner's allocation lock and an external client's lock. Before the publication lock and those of the descriptor
    // manager, the allocator, the deletion manager and the relocation journal: a holder of one of these must not take it. No thread
    // holds two resources' at once, and no holder waits for the GPU or for another thread's work.
    virtual std::recursive_mutex* BackingMutex() noexcept { return nullptr; }
    // The current backing's version and views, both of one backing. The version is made at the first capture of its generation, and a
    // stable backing generation returns the same version. Empty without a backing. Any thread.
    CapturedBacking CaptureBacking();
    std::shared_ptr<const BackingVersion> CaptureBackingVersion() { return CaptureBacking().version; }
    // The current backing's version if one was made, and whether this owner holds a reference to it. Makes none: for a report. Any thread.
    struct KnownVersion {
        std::shared_ptr<const BackingVersion> version;
        bool kept = false;
    };
    KnownVersion GetKnownVersion();
    // The current version's allocation snapshot, sharing the version's ownership.
    std::shared_ptr<const BackingAllocationSnapshot> CapturePublishedBackingAllocation() {
        auto version = CaptureBackingVersion();
        if (!version) return {};
        const auto* allocation = &version->allocation;
        return std::shared_ptr<const BackingAllocationSnapshot>(std::move(version), allocation);
    }
    // The current backing becomes the private destination of a move: its version starts prepared. Call it once the backing exists and
    // before anything captures it. False when it has no backing, when something may already hold it as a current version (a capture
    // that was let go since doesn't count), or for an owner that doesn't hold its version.
    bool PrepareBackingVersion();
    // This resource takes the place of `from`, another resource whose contents it was given. `from`'s version becomes a replica, and
    // so does every version captured of it later. This one's joins `from`'s compatibility generation, or with `strict` starts the
    // next one, and a prepared version becomes current. Owner thread, where nothing is being submitted (relocation::Service::Commit).
    void TakePlaceOf(BackingVersionOwner& from, bool strict);
    // The owner gives the backing new contents after a move left it behind or was called off, as a pool does when it hands the backing
    // out again. Its next version is an ordinary current one in a compatibility generation of its own. Versions captured before keep
    // the state they have, so what was refused stays refused. Nothing changes for a backing no move touched. Call it while nobody
    // uses the backing.
    void RenewBackingVersion();
    // The number of the compatibility generation its versions join. Any thread.
    uint64_t CompatibilityNumber();
protected:
    // The current backing's views. With BackingMutex held.
    virtual BackingViews CaptureBackingViews() { return {}; }
    // Whether the owner holds its current version. One that does not (the version holds the owner) gives out the version its users
    // hold, and a new one when none of them does.
    virtual bool KeepsBackingVersion() const noexcept { return true; }
    // The resource gave its backing up, other than by a relocation: its planner or its owner takes it back, or is about to give it
    // another. The version of that backing becomes a replica, so whoever bound it records again. The owner lets go of it: the version
    // holds a lease on the allocation, which would otherwise live until the next capture. Each owner calls it with BackingMutex held.
    void LeaveBacking();
    // The resource has a new backing. If it left one before (LeaveBacking), the relocation journal says that it moved, so whoever keeps
    // an index, a handle or an address follows. buffer: a buffer's new native buffer, for its address. With BackingMutex held, after the
    // backing generation moved.
    void TakeBacking(uint64_t resourceID, rhi::ResourceHandle buffer = {});
    // A relocation adopted a new backing in place of generation fromGeneration's: that generation's version, if one was made,
    // becomes a replica, and the next capture makes the new backing's. Each owner calls it with BackingMutex held.
    void MoveBackingVersion(uint64_t fromGeneration);
private:
    // With m_publicationMutex held, all three. The version of the generation, or null when there is none yet.
    std::shared_ptr<const BackingVersion> PublishedVersion(uint64_t generation) const;
    std::shared_ptr<const BackingVersion> MakeVersion(uint64_t generation, VersionState state);
    const std::shared_ptr<CompatibilityGeneration>& Compatibility();
    mutable std::mutex m_publicationMutex;
    uint64_t m_publishedGeneration = UINT64_MAX;
    std::weak_ptr<const BackingVersion> m_publishedVersion;
    std::shared_ptr<const BackingVersion> m_keptVersion;  // m_publishedVersion, with KeepsBackingVersion
    std::shared_ptr<CompatibilityGeneration> m_compatibility;  // what its versions join; made with the first one
    bool m_leftBehind = false;  // another resource took its place (TakePlaceOf)
    // The backing it left (LeaveBacking) until it takes the next one.
    struct Left {
        uint64_t generation = 0, address = 0;
        bool captured = false;  // a version of it was made, so somebody may have kept its address
    };
    std::optional<Left> m_left;
};

// The version of the resource's current backing, a dynamic resource's current one included. Null without one. Any thread.
std::shared_ptr<const BackingVersion> CaptureBackingVersion(Resource& resource);

class BackedResource : public BackingVersionOwner {
public:
    virtual bool IsMaterialized() const = 0;
    virtual void EnsureVirtualDescriptorSlotsAllocated() = 0;
    // The relocation class of this resource's backings (relocation::Class), from now on and for every later backing.
    // An owner marks a resource ReadOnly once nothing writes it any more (a sealed resource or version). Unset, each
    // backing keeps the class DeviceManager gave it. Owner thread of the resource.
    void SetRelocationClass(relocation::Class value);
    // For a native handle, device address or view ref kept outside ORG: pins the current backing and returns it. No move that had not
    // switched it before switches it any more, so what is read from the returned version stands for as long as the resource keeps the
    // backing. It stays pinned: SetRelocationClass changes nothing after this. Null without a backing. Any thread.
    std::shared_ptr<const BackingVersion> PinBacking();
    std::optional<relocation::Class> GetRelocationClass() const noexcept {
        const auto value = m_relocationClass.load(std::memory_order_acquire);
        if (value == kNoRelocationClass) return std::nullopt;
        return static_cast<relocation::Class>(value);
    }
    // The owner record of the current backing's allocation. Null without a backing, or for a placed backing.
    relocation::RelocationRecord* CurrentRelocationRecord() noexcept;
    // Points the current backing's record at this resource (RelocationRecord::Owner), so the mover can find it. A factory
    // calls it once the resource is owned by a shared_ptr, because a backing made in the constructor has no owner to point at.
    void NoteRelocationOwner();
protected:
    // The current backing's allocation. Null when there is none, or when the backing is placed in another allocation.
    // Called with BackingMutex held, when there is one.
    virtual rhi::ma::Allocation* RelocationAllocation() noexcept { return nullptr; }
    // Gives the current backing's record the class set with SetRelocationClass, if one was set, and the resource's ID.
    // Each owner calls it after it makes or adopts a backing, with BackingMutex held.
    void ApplyRelocationClass(uint64_t resourceID) noexcept;
private:
    static constexpr uint8_t kNoRelocationClass = 0xFF;
    std::atomic<uint8_t> m_relocationClass{kNoRelocationClass};
    bool m_handedOut = false;  // PinBacking was called. Under BackingMutex
};


} // namespace org
