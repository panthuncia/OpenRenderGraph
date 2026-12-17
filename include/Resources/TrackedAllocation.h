#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>
#include <stdexcept>

#include <flecs.h>
#include <rhi_allocator.h>

#include "Resources/AllocationRelease.h"
#include "Resources/GoneBackings.h"
#include "Resources/RelocationRecord.h"
#include "Resources/ResourceIdentifier.h"


namespace org {

struct EntityComponentBundle {
    std::vector<std::function<void(flecs::entity)>> ops;

    template<class T>
    EntityComponentBundle& Add() {
        ops.emplace_back([](flecs::entity e) { e.add<T>(); });
        return *this;
    }

    template<class T>
    EntityComponentBundle& Set(T value) {
        ops.emplace_back([v = std::move(value)](flecs::entity e) mutable { e.set<T>(v); });
        return *this;
    }

    // pairs/relationships
    template<class Rel>
    EntityComponentBundle& Pair(flecs::entity target) {
        ops.emplace_back([target](flecs::entity e) { e.add<Rel>(target); });
        return *this;
    }

    void ApplyTo(flecs::entity e) const {
        for (auto& op : ops) op(e);
    }
};

struct TrackedEntityToken {
    struct Hooks {
        std::function<TrackedEntityToken(flecs::entity existing)> createEntity;
        std::function<bool()> isRuntimeAlive;
        std::function<bool()> isMainThread;
        std::function<void(flecs::entity_t, EntityComponentBundle)> enqueueAttachBundle;
        std::function<void(flecs::world&, flecs::entity_t)> destroyEntity;
    };

    struct DeferredState {
        mutable std::mutex mutex;
        flecs::world* world = nullptr;
        flecs::entity_t id = 0;
        std::vector<std::function<void(flecs::entity)>> pendingOps;
        bool destroyRequested = false;
        bool destroyed = false;
    };

    static void SetHooks(Hooks hooks) {
        s_hooks = std::move(hooks);
    }

    static void ResetHooks() {
        s_hooks = {};
    }

    flecs::world* world = nullptr;
    flecs::entity_t id = 0;
    std::shared_ptr<DeferredState> deferredState;

    TrackedEntityToken() = default;
    TrackedEntityToken(flecs::world& w, flecs::entity_t e) noexcept : world(&w), id(e) {}

    static TrackedEntityToken CreateFromHooks(flecs::entity existing = {}) {
        if (s_hooks.createEntity) {
            return s_hooks.createEntity(existing);
        }
        return {};
    }

    static TrackedEntityToken CreateDeferred() {
        TrackedEntityToken token;
        token.deferredState = std::make_shared<DeferredState>();
        return token;
    }

    TrackedEntityToken(TrackedEntityToken&& o) noexcept
        : world(std::exchange(o.world, nullptr))
        , id(std::exchange(o.id, 0))
        , deferredState(std::move(o.deferredState)) {
    }

    TrackedEntityToken& operator=(TrackedEntityToken&& o) noexcept {
        if (this != &o) {
            Reset();
            world = std::exchange(o.world, nullptr);
            id = std::exchange(o.id, 0);
            deferredState = std::move(o.deferredState);
        }
        return *this;
    }

    TrackedEntityToken(const TrackedEntityToken&) = delete;
    TrackedEntityToken& operator=(const TrackedEntityToken&) = delete;

    ~TrackedEntityToken() { Reset(); }

    void ApplyAttachBundle(const EntityComponentBundle& bundle) const noexcept {
        if (deferredState) {
            flecs::world* resolvedWorld = nullptr;
            flecs::entity_t resolvedId = 0;
            bool applyImmediately = false;
            {
                std::scoped_lock lock(deferredState->mutex);
                if (deferredState->destroyRequested || deferredState->destroyed) {
                    return;
                }

                if (deferredState->world && deferredState->id) {
                    resolvedWorld = deferredState->world;
                    resolvedId = deferredState->id;
                    applyImmediately = s_hooks.isMainThread && s_hooks.isMainThread();
                }
                else {
                    deferredState->pendingOps.insert(
                        deferredState->pendingOps.end(),
                        bundle.ops.begin(),
                        bundle.ops.end());
                }
            }

            if (applyImmediately) {
                auto e = flecs::entity{ *resolvedWorld, resolvedId };
                bundle.ApplyTo(e);
            }
            else if (resolvedWorld && resolvedId && s_hooks.enqueueAttachBundle) {
                s_hooks.enqueueAttachBundle(resolvedId, bundle);
            }
            return;
        }

        if (world && id) {
			auto e = flecs::entity{ *world, id };
			bundle.ApplyTo(e);
        }
    }

    void Disarm() noexcept {
        world = nullptr;
        id = 0;
        if (deferredState) {
            std::scoped_lock lock(deferredState->mutex);
            deferredState->world = nullptr;
            deferredState->id = 0;
            deferredState->destroyed = true;
            deferredState->pendingOps.clear();
        }
    }

    bool RequestDestroy() const noexcept {
        if (!deferredState) {
            return world && id;
        }

        std::scoped_lock lock(deferredState->mutex);
        deferredState->destroyRequested = true;
        deferredState->pendingOps.clear();
        return deferredState->world && deferredState->id && !deferredState->destroyed;
    }

    bool Resolve(flecs::world& resolvedWorld, flecs::entity_t resolvedId, std::vector<std::function<void(flecs::entity)>>& outPendingOps, bool& outDestroyRequested) const noexcept {
        return ResolveDeferredState(deferredState, resolvedWorld, resolvedId, outPendingOps, outDestroyRequested);
    }

    static bool ResolveDeferredState(
        const std::shared_ptr<DeferredState>& state,
        flecs::world& resolvedWorld,
        flecs::entity_t resolvedId,
        std::vector<std::function<void(flecs::entity)>>& outPendingOps,
        bool& outDestroyRequested) noexcept {
        if (!state) {
            outPendingOps.clear();
            outDestroyRequested = false;
            return false;
        }

        std::scoped_lock lock(state->mutex);
        outPendingOps = std::move(state->pendingOps);
        state->pendingOps.clear();
        outDestroyRequested = state->destroyRequested;
        if (state->destroyed || state->destroyRequested) {
            state->world = nullptr;
            state->id = 0;
            state->destroyed = true;
            outPendingOps.clear();
            return false;
        }

        state->world = &resolvedWorld;
        state->id = resolvedId;
        return true;
    }

    bool TryGetResolved(flecs::world*& outWorld, flecs::entity_t& outId) const noexcept {
        if (world && id) {
            outWorld = world;
            outId = id;
            return true;
        }
        if (!deferredState) {
            return false;
        }

        std::scoped_lock lock(deferredState->mutex);
        if (!deferredState->world || !deferredState->id || deferredState->destroyed) {
            return false;
        }

        outWorld = deferredState->world;
        outId = deferredState->id;
        return true;
    }

    void MarkDestroyed() const noexcept {
        MarkDeferredStateDestroyed(deferredState);
    }

    static void MarkDeferredStateDestroyed(const std::shared_ptr<DeferredState>& state) noexcept {
        if (!state) {
            return;
        }

        std::scoped_lock lock(state->mutex);
        state->world = nullptr;
        state->id = 0;
        state->destroyed = true;
        state->pendingOps.clear();
    }

    void Reset() noexcept {
        if (!deferredState && !(world && id)) return;
        if (s_hooks.isRuntimeAlive && !s_hooks.isRuntimeAlive()) {
            Disarm();
            return;
        }
        // Whether the entity exists is read under the lock that requests its destruction. A creation applied before
        // that has an entity, which is destroyed here; one applied after sees the request and makes none.
        flecs::world* resolvedWorld = world;
        flecs::entity_t resolvedId = id;
        if (deferredState) {
            std::scoped_lock lock(deferredState->mutex);
            deferredState->destroyRequested = true;
            deferredState->pendingOps.clear();
            const bool resolved = deferredState->world && deferredState->id && !deferredState->destroyed;
            resolvedWorld = resolved ? deferredState->world : nullptr;
            resolvedId = resolved ? deferredState->id : 0;
        }
        if (resolvedWorld && resolvedId && s_hooks.destroyEntity) s_hooks.destroyEntity(*resolvedWorld, resolvedId);
        Disarm();
    }

private:
    inline static Hooks s_hooks{};
};

class TrackedHandle {
public:
    TrackedHandle() = default;

    static TrackedHandle FromAllocation(rhi::ma::AllocationPtr a, TrackedEntityToken t) noexcept {
        return Holding(std::move(a), std::move(t));
    }

    static TrackedHandle FromResource(rhi::ResourcePtr r, TrackedEntityToken t) noexcept {
        return Holding(std::move(r), std::move(t));
    }

    TrackedHandle(TrackedHandle&&) noexcept = default;
    TrackedHandle& operator=(TrackedHandle&& other) noexcept {
        if (this != &other) {
            Reset(); // Release native objects before their lifetime dependencies.
            leaseOwner_ = std::move(other.leaseOwner_);
            h_ = std::move(other.h_);
            record_ = std::move(other.record_);
            tok_ = std::move(other.tok_);
            lifetimeOwner_ = std::move(other.lifetimeOwner_);
        }
        return *this;
    }

    TrackedHandle(const TrackedHandle&) = delete;
    TrackedHandle& operator=(const TrackedHandle&) = delete;

    ~TrackedHandle() { Reset(); }

    // Concrete ownership (including the tracking token) lives in a stable holder from
    // construction, so logical Reset does not invalidate captured command packets. The
    // holder never changes while the handle is alive, so any thread may capture a lease or
    // read the resource; only Reset and assignment need the owner. This does not lease
    // descriptors or alias ranges.
    std::shared_ptr<const TrackedHandle> CaptureAllocationLease() {
        if (!*this) return {};
        return leaseOwner_;
    }

    // Set during realization, before publishing/capturing this backing. For a
    // placed resource this retains its heap generation, not an exclusive range.
    void RetainLifetimeOwner(std::shared_ptr<const void> owner) {
        if (!owner || !*this || leaseOwner_.use_count() != 1 || leaseOwner_->lifetimeOwner_)
            throw std::logic_error("Invalid or already published backing ownership");
        leaseOwner_->lifetimeOwner_ = std::move(owner);
    }

    void ApplyComponentBundle(const EntityComponentBundle& bundle) noexcept {
        if (leaseOwner_) { leaseOwner_->ApplyComponentBundle(bundle); return; }
        tok_.ApplyAttachBundle(bundle);
    }

    explicit operator bool() const noexcept {
        if (leaseOwner_) return static_cast<bool>(*leaseOwner_);
        return std::visit([](auto const& v) -> bool {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<V, std::monostate>) return false;
            else return static_cast<bool>(v);
            }, h_);
    }

    rhi::Resource& GetResource() noexcept {
        if (leaseOwner_) return leaseOwner_->GetResource();
        return std::visit([](auto& v) -> rhi::Resource& {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<V, rhi::ma::AllocationPtr>) return v.Get()->GetResource();
            else if constexpr (std::is_same_v<V, rhi::ResourcePtr>) return v.Get();
            else std::terminate(); // or assert
            }, h_);
    }

    // Called by DeletionManager when it's actually time to free.
    void Reset() noexcept {
        leaseOwner_.reset();
        // An allocation is freed with its record through the release gate, which holds frees off while the mover reads the allocator's blocks.
        if (auto* allocation = std::get_if<rhi::ma::AllocationPtr>(&h_); allocation && *allocation)
            relocation::ReleaseAllocation(std::move(*allocation), std::move(record_));
        if (auto* resource = std::get_if<rhi::ResourcePtr>(&h_); resource && *resource) GoneBackings::Process().Note(resource->Get());
        std::visit([](auto& v) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (!std::is_same_v<V, std::monostate>) v.Reset();
            }, h_);
        h_ = std::monostate{};
        // The record goes after the allocation, so the allocation never points at a freed record.
        record_.reset();
        tok_.Reset(); // enqueues entity deletion (main thread flush later)
        lifetimeOwner_.reset();
    }

    // Gives the allocation its owner record (relocation::RecordOf). The holder keeps the record as long as the
    // allocation. Set once, at creation, before the handle is published. Does nothing for a handle without an allocation.
    void AttachRelocationRecord(std::unique_ptr<relocation::RelocationRecord> record) noexcept {
        if (leaseOwner_) { leaseOwner_->AttachRelocationRecord(std::move(record)); return; }
        auto* allocation = GetAllocation();
        if (!allocation || !record) return;
        allocation->SetPrivateData(record.get());
        record_ = std::move(record);
    }

    // The allocation's owner record, or null.
    relocation::RelocationRecord* GetRelocationRecord() noexcept {
        if (leaseOwner_) return leaseOwner_->GetRelocationRecord();
        return record_.get();
    }

    // If you want to hand out the underlying pointer and keep the entity alive:
    rhi::ma::AllocationPtr ReleaseAllocationDisarm() {
        if (lifetimeOwner_) throw std::logic_error("Cannot disarm an allocation with lifetime dependencies");
        if (leaseOwner_) {
            if (leaseOwner_.use_count() != 1) throw std::logic_error("Cannot disarm a leased allocation");
            return leaseOwner_->ReleaseAllocationDisarm();
        }
        tok_.Disarm();
        if (auto* p = std::get_if<rhi::ma::AllocationPtr>(&h_)) {
            // The record stays with this handle. The allocation must not point at it once it leaves.
            if (p->Get()) p->Get()->SetPrivateData(nullptr);
            record_.reset();
            return std::move(*p);
        }
        return {};
    }

    rhi::ResourcePtr ReleaseResourceDisarm() {
        if (lifetimeOwner_) throw std::logic_error("Cannot disarm a resource with lifetime dependencies");
        if (leaseOwner_) {
            if (leaseOwner_.use_count() != 1) throw std::logic_error("Cannot disarm a leased resource");
            return leaseOwner_->ReleaseResourceDisarm();
        }
        tok_.Disarm();
        if (auto* p = std::get_if<rhi::ResourcePtr>(&h_)) return std::move(*p);
        return {};
    }

    rhi::ma::Allocation* GetAllocation() noexcept {
        if (leaseOwner_) return leaseOwner_->GetAllocation();
        if (auto* p = std::get_if<rhi::ma::AllocationPtr>(&h_)) {
            return p->Get();
        }
        return nullptr;
    }

private:
    template<class Native>
    static TrackedHandle Holding(Native native, TrackedEntityToken token) {
        auto holder = std::make_shared<TrackedHandle>();
        holder->h_ = std::move(native);
        holder->tok_ = std::move(token);
        TrackedHandle handle;
        handle.leaseOwner_ = std::move(holder);
        return handle;
    }

    std::shared_ptr<const void> lifetimeOwner_;
    std::shared_ptr<TrackedHandle> leaseOwner_;
    std::variant<std::monostate, rhi::ma::AllocationPtr, rhi::ResourcePtr> h_;
    std::unique_ptr<relocation::RelocationRecord> record_;
    TrackedEntityToken tok_;
};

struct AllocationTrackDesc {
    AllocationTrackDesc(const uint64_t globalResourceID)
    {
	    this->globalResourceID = globalResourceID;
    }

    uint64_t globalResourceID;
	// Optionally let caller provide an existing entity (rarely needed).
	flecs::entity existing = {};

	// Resource identifier
	std::optional<ResourceIdentifier> id;

	// Arbitrary attachments
    EntityComponentBundle attach;

    // The owner record's class (relocation::Class). Unset: DeviceManager picks the default for the allocation (see
    // DeviceManager::CreateResourceTracked).
    std::optional<relocation::Class> relocationClass;
};


} // namespace org
