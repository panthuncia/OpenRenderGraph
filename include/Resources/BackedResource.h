#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <rhi.h>

#include "Resources/RelocationRecord.h"


// Graph-facing contract for resources whose API handle is backed by a concrete GPU allocation.
// RenderGraph should depend on this capability instead of specific resource subclasses.
namespace org {

class AliasHeapGeneration;

// Allocation ownership only: never implies descriptor-slot or alias-range
// ownership. Unsupported/imported/aliased backings return an empty snapshot.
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
    explicit operator bool() const noexcept { return resource && lease; }
};

// What a backing's version may be used for. It only moves down this list, and the last two are final.
enum class VersionState : uint8_t {
    Prepared,   // The destination of a move that is not published. Recordings may bind it; none may be submitted.
    Current,    // What new recordings bind.
    Replica,    // A move left it behind with the same contents. A reason to record again, never a reason to refuse the work.
    Revoked,    // A strict move replaced it. Work that reads or writes it would use lost contents.
    Abandoned,  // A destination whose move was called off. It never gets the contents it was made for.
};
const char* VersionStateName(VersionState value) noexcept;

// One backing of a resource, as its users pin it: the allocation snapshot of one backing generation, immutable once made. A
// publication or recording holds it (a shared_ptr), which keeps the allocation alive. Holding it is no permission to submit: the
// state says whether work that bound it may still run (RenderGraph::PersistentTicketEligible).
struct BackingVersion {
    explicit BackingVersion(BackingAllocationSnapshot snapshot, VersionState state = VersionState::Current) noexcept
        : allocation(std::move(snapshot)), m_state(state) {}
    BackingAllocationSnapshot allocation;
    VersionState State() const noexcept { return m_state.load(std::memory_order_acquire); }
    // Another version took its place: a recording that bound it should be made again.
    bool MovedAway() const noexcept { return State() >= VersionState::Replica; }
    bool MaySubmit() const noexcept {
        const auto state = State();
        return state == VersionState::Current || state == VersionState::Replica;
    }
    // Moves the state on. False, and nothing changes, when the state cannot follow the one it has: a prepared version is published
    // or abandoned, a current one becomes a replica or is revoked, a replica is revoked.
    bool Advance(VersionState next) const noexcept;
    // Moves whenever some version that could be submitted no longer can, and whenever a prepared one is made. A check that passed
    // holds until it moves. A move to a replica leaves it alone.
    static uint64_t StrictSerial() noexcept { return s_strictSerial.load(std::memory_order_acquire); }
private:
    friend class BackedResource;
    mutable std::atomic<VersionState> m_state;
    inline static std::atomic<uint64_t> s_strictSerial{0};
};

class BackedResource {
public:
    virtual ~BackedResource() = default;

    virtual bool IsMaterialized() const = 0;
    virtual uint64_t GetBackingGeneration() const = 0;
    virtual void EnsureVirtualDescriptorSlotsAllocated() = 0;
    // Capture and backing mutation are serialized by the preparation owner.
    // Borrowed synchronous callers need the immutable allocation metadata but
    // must not manufacture an ownership lease. Async publication requests the
    // default retained form.
    virtual BackingAllocationSnapshot CaptureBackingAllocation(bool /*retain*/ = true) { return {}; }
    // The lock that (de)materialization holds. A publication capture holds it across the allocation and the descriptor
    // views, so both come from one backing: another graph of the arena can re-place this resource on its own thread.
    virtual std::recursive_mutex* BackingMutex() noexcept { return nullptr; }
    // The current backing's version (BackingVersion), made at the first capture of its generation. A stable backing generation
    // returns the same version; this is allocation ownership, not graph caching.
    std::shared_ptr<const BackingVersion> CaptureBackingVersion() {
        const auto generation = GetBackingGeneration();
        std::scoped_lock lock(m_publicationMutex);
        if (m_publishedVersion && m_publishedGeneration == generation)
            return m_publishedVersion;
        return MakeVersion(generation, VersionState::Current);
    }
    // The current backing becomes the private destination of a move: its version starts prepared. Call it once the backing exists and
    // before anything captures it. False when it has no backing, or when something may already hold it as a current version.
    bool PrepareBackingVersion();
    // The current version's allocation snapshot, sharing the version's ownership.
    std::shared_ptr<const BackingAllocationSnapshot> CapturePublishedBackingAllocation() {
        auto version = CaptureBackingVersion();
        if (!version) return {};
        const auto* allocation = &version->allocation;
        return std::shared_ptr<const BackingAllocationSnapshot>(std::move(version), allocation);
    }
    // The relocation class of this resource's backings (relocation::Class), from now on and for every later backing.
    // An owner marks a resource ReadOnly once nothing writes it any more (a sealed resource or version). Unset, each
    // backing keeps the class DeviceManager gave it. Owner thread of the resource.
    void SetRelocationClass(relocation::Class value);
    std::optional<relocation::Class> GetRelocationClass() const noexcept {
        const auto value = m_relocationClass.load(std::memory_order_acquire);
        if (value == kNoRelocationClass) return std::nullopt;
        return static_cast<relocation::Class>(value);
    }
    // The owner record of the current backing's allocation. Null without a backing, or for a placed backing.
    relocation::RelocationRecord* CurrentRelocationRecord() noexcept;
    // Points the current backing's record at this resource (RelocationRecord::Owner), so the defragmenter can find it. A factory
    // calls it once the resource is owned by a shared_ptr, because a backing made in the constructor has no owner to point at.
    void NoteRelocationOwner();
protected:
    // The current backing's allocation. Null when there is none, or when the backing is placed in another allocation.
    // Called with BackingMutex held, when there is one.
    virtual rhi::ma::Allocation* RelocationAllocation() noexcept { return nullptr; }
    // Gives the current backing's record the class set with SetRelocationClass, if one was set, and the resource's ID.
    // Each owner calls it after it makes or adopts a backing, with BackingMutex held.
    void ApplyRelocationClass(uint64_t resourceID) noexcept;
    // A dematerialized resource lets go of its cached publication snapshot. The snapshot holds a lease on the old allocation, so
    // keeping it would keep the memory of a backing given back until the next publication, which a resource no graph uses never
    // gets. Publications already captured keep their own reference.
    void ForgetPublishedAllocation() {
        std::scoped_lock lock(m_publicationMutex);
        m_publishedVersion.reset();
        m_publishedGeneration = UINT64_MAX;
    }
    // A relocation adopted a new backing in place of generation fromGeneration's: that generation's version, if one was made,
    // becomes a replica, and the next capture makes the new backing's. Each owner calls it from AdoptRelocatedBacking.
    void MoveBackingVersion(uint64_t fromGeneration) {
        std::scoped_lock lock(m_publicationMutex);
        if (m_publishedVersion && m_publishedVersion->allocation.generation == fromGeneration) m_publishedVersion->Advance(VersionState::Replica);
        m_publishedVersion.reset();
        m_publishedGeneration = UINT64_MAX;
    }
private:
    // With m_publicationMutex held.
    std::shared_ptr<const BackingVersion> MakeVersion(uint64_t generation, VersionState state) {
        m_publishedGeneration = generation;
        auto snapshot = CaptureBackingAllocation(true);
        m_publishedVersion = snapshot ? std::make_shared<const BackingVersion>(std::move(snapshot), state) : nullptr;
        return m_publishedVersion;
    }
    static constexpr uint8_t kNoRelocationClass = 0xFF;
    std::atomic<uint8_t> m_relocationClass{kNoRelocationClass};
    std::mutex m_publicationMutex;
    uint64_t m_publishedGeneration = UINT64_MAX;
    std::shared_ptr<const BackingVersion> m_publishedVersion;
};


} // namespace org
