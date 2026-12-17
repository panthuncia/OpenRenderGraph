#pragma once

#include <atomic>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include <resource_states.h>
#include <rhi.h>
#include <flecs.h>

#include "Resources/GoneBackings.h"
#include "Resources/ResourceStateTracker.h"
#include "Render/QueueKind.h"
#include "Resources/RelocationHold.h"

class ResourceManager;

namespace org {

class SymbolicTracker;
class BindingTableVersion;
class AliasHeapGeneration;

class Resource : public std::enable_shared_from_this<Resource> {
public:
    // Preparation-owner operation. The table names the exact descriptor
    // dependencies of this allocation's contents; consumers capture it once.
    void SetBindingTableVersion(std::shared_ptr<const BindingTableVersion> version) { m_bindingTable = std::move(version); }
    const std::shared_ptr<const BindingTableVersion>& GetBindingTableVersion() const noexcept { return m_bindingTable; }
    // Installed before publication by mutable backing pools. Allocation
    // ownership alone does not prevent reuse of the allocation's contents.
    void SetSemanticConsumerLeaseFactory(std::function<std::shared_ptr<const void>()> factory) {
        m_semanticConsumerLeaseFactory = std::move(factory);
    }
    std::shared_ptr<const void> CaptureSemanticConsumerLease() const {
        return m_semanticConsumerLeaseFactory ? m_semanticConsumerLeaseFactory() : nullptr;
    }
	class ScopedECSRegistrationSuppression {
	public:
		ScopedECSRegistrationSuppression() noexcept { ++s_ecsRegistrationSuppressionDepth; }
		~ScopedECSRegistrationSuppression() { --s_ecsRegistrationSuppressionDepth; }
		ScopedECSRegistrationSuppression(const ScopedECSRegistrationSuppression&) = delete;
		ScopedECSRegistrationSuppression& operator=(const ScopedECSRegistrationSuppression&) = delete;
	};
	enum class GraphOwnership : uint8_t {
		GraphManaged = 0,
		ExternalImmutableShaderResource,
	};
	struct ECSEntityHandle {
		struct DeferredState {
			mutable std::mutex mutex;
			flecs::world* world = nullptr;
			flecs::entity_t id = 0;
			bool destroyRequested = false;
			bool destroyed = false;
		};

		flecs::world* world = nullptr;
		flecs::entity_t id = 0;
		std::shared_ptr<DeferredState> deferredState;

		static ECSEntityHandle CreateDeferred() {
			ECSEntityHandle handle;
			handle.deferredState = std::make_shared<DeferredState>();
			return handle;
		}

		explicit operator bool() const noexcept {
			if (world != nullptr && id != 0) {
				return true;
			}
			if (!deferredState) {
				return false;
			}

			std::scoped_lock lock(deferredState->mutex);
			return deferredState->world != nullptr && deferredState->id != 0 && !deferredState->destroyed;
		}

		void Disarm() noexcept {
			world = nullptr;
			id = 0;
			if (deferredState) {
				std::scoped_lock lock(deferredState->mutex);
				deferredState->world = nullptr;
				deferredState->id = 0;
				deferredState->destroyed = true;
			}
		}

		bool RequestDestroy() const noexcept {
			if (!deferredState) {
				return world != nullptr && id != 0;
			}

			std::scoped_lock lock(deferredState->mutex);
			deferredState->destroyRequested = true;
			return deferredState->world != nullptr && deferredState->id != 0 && !deferredState->destroyed;
		}

		bool Resolve(flecs::world& resolvedWorld, flecs::entity_t resolvedId) const noexcept {
			if (!deferredState) {
				return false;
			}

			std::scoped_lock lock(deferredState->mutex);
			if (deferredState->destroyRequested || deferredState->destroyed) {
				deferredState->world = nullptr;
				deferredState->id = 0;
				deferredState->destroyed = true;
				return false;
			}

			deferredState->world = &resolvedWorld;
			deferredState->id = resolvedId;
			return true;
		}

		bool TryGetResolved(flecs::world*& outWorld, flecs::entity_t& outId) const noexcept {
			if (world != nullptr && id != 0) {
				outWorld = world;
				outId = id;
				return true;
			}
			if (!deferredState) {
				return false;
			}

			std::scoped_lock lock(deferredState->mutex);
			if (deferredState->world == nullptr || deferredState->id == 0 || deferredState->destroyed) {
				return false;
			}

			outWorld = deferredState->world;
			outId = deferredState->id;
			return true;
		}

		void MarkDestroyed() const noexcept {
			if (!deferredState) {
				return;
			}

			std::scoped_lock lock(deferredState->mutex);
			deferredState->world = nullptr;
			deferredState->id = 0;
			deferredState->destroyed = true;
		}

		flecs::entity ToEntity() const {
			flecs::world* resolvedWorld = nullptr;
			flecs::entity_t resolvedId = 0;
			if (!TryGetResolved(resolvedWorld, resolvedId)) {
				return {};
			}
			return flecs::entity{ *resolvedWorld, resolvedId };
		}
	};

    struct ECSEntityHooks {
        std::function<ECSEntityHandle()> createEntity;
		std::function<void(const ECSEntityHandle&)> destroyEntity;
        std::function<bool()> isRuntimeAlive;
    };

    static void SetEntityHooks(ECSEntityHooks hooks) {
        s_ecsEntityHooks = std::move(hooks);
    }

    static void ResetEntityHooks() {
        s_ecsEntityHooks = {};
    }

    Resource() {
        m_globalResourceID = globalResourceCount.fetch_add(1, std::memory_order_relaxed);
		if (s_ecsRegistrationSuppressionDepth == 0 && s_ecsEntityHooks.createEntity) {
			m_ecsEntity = s_ecsEntityHooks.createEntity();
		}
    }
	virtual ~Resource() {
		if (!m_ecsEntity) {
			return;
		}

		if (s_ecsEntityHooks.isRuntimeAlive && !s_ecsEntityHooks.isRuntimeAlive()) {
			m_ecsEntity.Disarm();
			return;
		}

		if (s_ecsEntityHooks.destroyEntity) {
			s_ecsEntityHooks.destroyEntity(m_ecsEntity);
			m_ecsEntity.Disarm();
			return;
		}

		// Hooks have been reset (shutdown) - the world pointer may be dangling.
		// Only attempt entity cleanup if hooks are still installed.
		m_ecsEntity.Disarm();
	}


    const std::string& GetName() const { return name; }
    virtual void SetName(const std::string& newName) { this->name = newName; OnSetName(); }
	virtual rhi::Resource GetAPIResource() = 0;
	struct APIRepresentation {
		~APIRepresentation() { if (resource) GoneBackings::Process().Note(resource.Get()); }
		// The memory a placed representation lives in. Declared first, so it outlives `resource`.
		std::shared_ptr<const void> memoryOwner;
		rhi::ResourcePtr resource;
		SymbolicTracker tracker;
		uint64_t backingGeneration = 0;
	};
	using APIRepresentationPtr = std::shared_ptr<APIRepresentation>;
	struct PendingAPIRepresentation {
		BackendInstanceId device;
		rhi::ResourcePtr resource;
		ResourceState initialState{ rhi::ResourceAccessType::None, rhi::ResourceLayout::Undefined, rhi::ResourceSyncState::None };
		std::shared_ptr<const void> memoryOwner;
	};
	// Representations placed in an alias pool shared between devices: the pool's heap generation and the range they occupy.
	struct APIRepresentationPlacement {
		std::shared_ptr<const AliasHeapGeneration> heap;
		uint64_t poolID = 0, offset = 0, size = 0;
	};
	APIRepresentationPtr AcquireAPIRepresentation(BackendInstanceId backendInstance) const {
		std::scoped_lock lock(m_representationMutex);
		const auto it = m_representations.find(static_cast<uint8_t>(backendInstance));
		return it != m_representations.end() ? it->second : APIRepresentationPtr{};
	}
	// Every device's representation as one published set, indexed by device. The same object until the next publication or
	// clear, so it identifies the allocation: bindings of one resource captured at different times share it.
	struct APIRepresentationSet {
		std::vector<APIRepresentationPtr> devices; // By backend instance.
		APIRepresentationPlacement placement;      // Empty unless placed in a shared alias pool.
	};
	std::shared_ptr<const APIRepresentationSet> AcquireAPIRepresentationSet() const {
		std::scoped_lock lock(m_representationMutex);
		return m_representationSet;
	}

	[[nodiscard]] bool HasECSEntity() const noexcept { return static_cast<bool>(m_ecsEntity); }
	// Graph-published resources are resolved from PublishedRendererState rather
	// than discovered through Flecs.  Their manager-facing journal object can
	// outlive the legacy ECS entity, so allow the owning thread to remove only
	// that discovery handle during an active cutover.
	void ReleaseECSEntity() {
		if (!m_ecsEntity) return;
		if (s_ecsEntityHooks.destroyEntity) s_ecsEntityHooks.destroyEntity(m_ecsEntity);
		m_ecsEntity.Disarm();
	}
	rhi::Resource GetAttachedAPIRepresentation(BackendInstanceId backendInstance) const {
		auto representation = AcquireAPIRepresentation(backendInstance);
		return representation && representation->resource ? representation->resource.Get() : rhi::Resource{};
	}
	virtual rhi::Resource GetAPIResource(BackendInstanceId backendInstance) {
		if (auto attached = GetAttachedAPIRepresentation(backendInstance)) return attached;
		return backendInstance == BackendInstanceId::Primary ? GetAPIResource() : rhi::Resource{};
	}
	bool AttachAPIRepresentation(BackendInstanceId backendInstance, rhi::ResourcePtr resource,
		ResourceState initialState = { rhi::ResourceAccessType::None, rhi::ResourceLayout::Undefined, rhi::ResourceSyncState::None }) {
		std::vector<PendingAPIRepresentation> pending;
		pending.push_back({ backendInstance, std::move(resource), initialState });
		return PublishAPIRepresentations(std::move(pending));
	}
	// Publishes a complete set of device-local backings as one generation. No
	// execution thread can observe only half of a cross-device resource pair.
	bool PublishAPIRepresentations(std::vector<PendingAPIRepresentation> pending) {
		return PublishAPIRepresentations(std::move(pending), APIRepresentationPlacement{});
	}
	bool PublishAPIRepresentations(std::vector<PendingAPIRepresentation> pending, APIRepresentationPlacement placement) {
		if (pending.empty()) return true;
		std::unordered_map<uint8_t, APIRepresentationPtr> replacements;
		replacements.reserve(pending.size());
		const uint64_t generation = m_nextRepresentationGeneration.fetch_add(1, std::memory_order_relaxed);
		for (auto& item : pending) {
			if (!item.resource) return false;
			auto representation = std::make_shared<APIRepresentation>();
			representation->memoryOwner = std::move(item.memoryOwner);
			representation->resource = std::move(item.resource);
			representation->tracker = SymbolicTracker(RangeSpec{}, item.initialState);
			representation->backingGeneration = generation;
			replacements[static_cast<uint8_t>(item.device)] = std::move(representation);
		}
		std::scoped_lock lock(m_representationMutex);
		for (auto& [device, representation] : replacements)
			m_representations[device] = std::move(representation);
		auto set = std::make_shared<APIRepresentationSet>();
		for (const auto& [device, representation] : m_representations) {
			if (!representation || !representation->resource) continue;
			if (set->devices.size() <= device) set->devices.resize(device + 1u);
			set->devices[device] = representation;
		}
		set->placement = std::move(placement);
		m_representationSet = std::move(set);
		m_publishedRepresentationGeneration = generation;
		return true;
	}
	uint64_t GetAPIRepresentationGeneration() const noexcept { return m_publishedRepresentationGeneration.load(std::memory_order_acquire); }
	bool HasAPIRepresentation(BackendInstanceId backendInstance) {
		if (GetAttachedAPIRepresentation(backendInstance)) return true;
		// The implicit primary backing is intentionally not counted as an explicit
		// representation. This query is used to decide whether interop
		// materialization still has work to do and must be safe for unmaterialized
		// graph resources.
		return false;
	}
	std::vector<BackendInstanceId> GetRepresentationInstances() const {
		std::vector<BackendInstanceId> result;
		std::scoped_lock lock(m_representationMutex);
		for (const auto& [id, representation] : m_representations) {
			if (representation && representation->resource) result.push_back(static_cast<BackendInstanceId>(id));
		}
		if (result.empty()) result.push_back(BackendInstanceId::Primary); // legacy implicit primary backing
		return result;
	}
	void ClearAPIRepresentations() {
		std::scoped_lock lock(m_representationMutex);
		m_representations.clear();
		m_representationSet.reset();
	}
	std::vector<APIRepresentationPtr> TakeAPIRepresentations() {
		std::vector<APIRepresentationPtr> retired;
		std::scoped_lock lock(m_representationMutex);
		retired.reserve(m_representations.size());
		for (auto& [device, representation] : m_representations) {
			(void)device;
			if (representation) retired.push_back(std::move(representation));
		}
		m_representations.clear();
		m_representationSet.reset();
		return retired;
	}
    virtual uint64_t GetGlobalResourceID() const { return m_globalResourceID; }
	// Identity used by render-graph scheduling. Dynamic wrappers override this so
	// dependency identity remains stable when their backing resource changes.
	virtual uint64_t GetSchedulingResourceID() const { return GetGlobalResourceID(); }
	// A new identity from the counter resources take theirs from. It names no resource. A versioned resource takes one for the
	// graph slot that stands for it across its versions.
	static uint64_t ReserveGlobalResourceID() noexcept { return globalResourceCount.fetch_add(1, std::memory_order_relaxed); }
	GraphOwnership GetGraphOwnership() const noexcept { return m_graphOwnership; }
	void SetGraphOwnership(GraphOwnership ownership) noexcept { m_graphOwnership = ownership; }
	bool IsRenderGraphManaged() const noexcept { return m_graphOwnership == GraphOwnership::GraphManaged; }
	virtual rhi::BarrierBatch GetEnhancedBarrierGroup(RangeSpec range, rhi::ResourceAccessType prevAccessType, rhi::ResourceAccessType newAccessType, rhi::ResourceLayout prevLayout, rhi::ResourceLayout newLayout, rhi::ResourceSyncState prevSyncState, rhi::ResourceSyncState newSyncState) = 0;
	virtual rhi::BarrierBatch GetEnhancedBarrierGroup(BackendInstanceId backendInstance, RangeSpec range,
		rhi::ResourceAccessType prevAccessType, rhi::ResourceAccessType newAccessType,
		rhi::ResourceLayout prevLayout, rhi::ResourceLayout newLayout,
		rhi::ResourceSyncState prevSyncState, rhi::ResourceSyncState newSyncState) {
		std::unique_lock lock(m_representationMutex);
		auto it = m_representations.find(static_cast<uint8_t>(backendInstance));
		if (it == m_representations.end()) {
			lock.unlock();
			return backendInstance == BackendInstanceId::Primary ? GetEnhancedBarrierGroup(
				range, prevAccessType, newAccessType, prevLayout, newLayout, prevSyncState, newSyncState) : rhi::BarrierBatch{};
		}
		auto& representation = *it->second;
		if (HasLayout()) {
			thread_local rhi::TextureBarrier textureBarrier{};
			const auto resolved = ResolveRangeSpec(range, m_mipLevels, m_arraySize);
			textureBarrier = {
				.texture = representation.resource->GetHandle(),
				.range = { resolved.firstMip, resolved.mipCount, resolved.firstSlice, resolved.sliceCount },
				.beforeSync = prevSyncState, .afterSync = newSyncState,
				.beforeAccess = prevAccessType, .afterAccess = newAccessType,
				.beforeLayout = prevLayout, .afterLayout = newLayout };
			return { .textures = { &textureBarrier, 1 } };
		}
		thread_local rhi::BufferBarrier bufferBarrier{};
		bufferBarrier = { .buffer = representation.resource->GetHandle(), .offset = 0, .size = ~0ull,
			.beforeSync = prevSyncState, .afterSync = newSyncState,
			.beforeAccess = prevAccessType, .afterAccess = newAccessType };
		return { .buffers = { &bufferBarrier, 1 } };
	}
	bool HasLayout() const { return m_hasLayout; }
	// Some textures have the simultaneous-access contract. They are shared with another API that uses them
	// between the graph's commands. Such textures stay in layout Common, and the graph changes only their
	// access and sync.
	virtual bool CommonLayoutOnly() const noexcept { return false; }
	// The host owns it: it allocated it and uses it between the graph's executions. With external home states
	// (RenderGraph::Impl::SetPersistentExternalHomeStates), every execution gives it back in its home state, on the graphics queue.
	virtual bool HostOwned() const noexcept { return false; }
	// A graph-owned resource the host still touches between the graph's executions (an interop bridge, until the host's own
	// uses become passes). With external home states it goes home as a host-owned texture does: every execution gives it back
	// in the state its tracker held when it was captured (its home), on the graphics queue. Set it before any graph captures it.
	void SetHostHome(bool hostHome) noexcept { m_hostHome = hostHome; }
	bool HostHome() const noexcept { return m_hostHome; }
	// Whether every execution gives it back in its home state under external home states: host-owned, or graph-owned with a host home.
	bool GoesHome() const noexcept { return HostOwned() || m_hostHome; }
	/**
	 * @brief Marks a transient that keeps its contents between the runs of a repeated epoch (an epoch that runs several
	 * times a frame). One run writes it and a later run of the same frame reads it.
	 *
	 * A whole-frame placement then gives it one lifetime over every run of its epochs. Each run enters it from the state the
	 * previous run left, without discarding it. The graph's own alias pools never take it, since another epoch's transients
	 * could use its bytes between two runs. Set it on the concrete resource (a dynamic resource's current one) before a graph
	 * that uses it plans its aliases.
	 */
	void SetContentAcrossRuns(bool keep) noexcept { m_contentAcrossRuns = keep; }
	/** @brief Whether the resource keeps its contents between the runs of a repeated epoch (SetContentAcrossRuns). */
	bool ContentAcrossRuns() const noexcept { return m_contentAcrossRuns; }
	/**
	 * @brief How long the resource's contents live (rhi::ContentLifetime). Every created resource states one: a texture in its
	 * TextureDescription, a buffer in its factory. Relocation reads it: what a move copies, and when the switch may happen.
	 * Sealing a resource (BackedResource::SetRelocationClass(ReadOnly)) sets Static.
	 */
	rhi::ContentLifetime GetContentLifetime() const noexcept { return m_contentLifetime.load(std::memory_order_acquire); }
	void SetContentLifetime(rhi::ContentLifetime lifetime) noexcept { m_contentLifetime.store(lifetime, std::memory_order_release); }
	void AddAliasedResource(Resource* resource) {
		m_aliasedResources.push_back(resource);
	}
	bool HasAliasedResources() const {
		return !m_aliasedResources.empty();
	}
	std::vector<Resource*> GetAliasedResources() const {
		return m_aliasedResources;
	}
	unsigned int GetMipLevels() const { return m_mipLevels; }
	unsigned int GetArraySize() const { return m_arraySize; }
	std::pair<unsigned int, unsigned int> GetSubresourceMipSlice(unsigned int subresourceIndex) const {
		unsigned int mip = subresourceIndex % m_mipLevels;
		unsigned int slice = subresourceIndex / m_mipLevels;
		return std::make_pair(mip, slice);
	}

	virtual SymbolicTracker* GetStateTracker() = 0;
	SymbolicTracker* GetAttachedStateTracker(BackendInstanceId backendInstance) {
		std::scoped_lock lock(m_representationMutex);
		const auto it = m_representations.find(static_cast<uint8_t>(backendInstance));
		return it != m_representations.end() && it->second ? &it->second->tracker : nullptr;
	}
	virtual SymbolicTracker* GetStateTracker(BackendInstanceId backendInstance) {
		if (auto* attached = GetAttachedStateTracker(backendInstance)) return attached;
		return backendInstance == BackendInstanceId::Primary ? GetStateTracker() : nullptr;
	}
	virtual bool TryGetRHIResourceDesc(rhi::ResourceDesc& outDesc) const { (void)outDesc; return false; }
	virtual void RefreshAPIRepresentationDescriptors(BackendInstanceId) {}

	// Optional capability: buffer-like resources can expose a byte size for generic readback/copy operations.
	// This avoids relying on a specific concrete C++ type (e.g. Buffer vs DynamicBuffer).
	virtual bool TryGetBufferByteSize(uint64_t& outByteSize) const { (void)outByteSize; return false; }
	flecs::entity GetECSEntity() const {
		return m_ecsEntity.ToEntity();
	}

	// The relocation lock-out. Whoever works on a resource outside the ledgers holds it (relocation::Hold), so it does not move
	// meanwhile, and must not take its native resource while a commit switches its backing. One atomic decides who came first: a count
	// of holds per reason in the low bits, and on top whether a commit queued a move of it or is switching it. Any thread.
	// A hold calls a queued move off for good, though it ends before the switch: its holder may have written the old backing after the copy.
	void AddHold(relocation::HoldReason reason) noexcept {
		if (m_relocationLockout.fetch_add(HoldUnit(reason), std::memory_order_acq_rel) & kMoveQueuedBit) CallOffMove();
	}
	void DropHold(relocation::HoldReason reason) noexcept { m_relocationLockout.fetch_sub(HoldUnit(reason), std::memory_order_acq_rel); }
	bool Held() const noexcept { return (m_relocationLockout.load(std::memory_order_acquire) & ~(kRelocatingBit | kMoveQueuedBit)) != 0; }
	uint32_t Holds(relocation::HoldReason reason) const noexcept {
		return static_cast<uint32_t>(m_relocationLockout.load(std::memory_order_acquire) / HoldUnit(reason) & kHoldMask);
	}
	bool Relocating() const noexcept { return (m_relocationLockout.load(std::memory_order_acquire) & kRelocatingBit) != 0; }
	// relocation::Service::Commit, owner thread, before it queues a move's copy. False when something holds the resource.
	bool QueueMove() noexcept {
		uint64_t expected = 0;
		return m_relocationLockout.compare_exchange_strong(expected, kMoveQueuedBit, std::memory_order_acq_rel, std::memory_order_acquire);
	}
	// Whether the move still stands, before its copy is submitted. A read-modify-write, so a hold that comes after it sees what this
	// thread stored before it.
	bool MoveQueued() noexcept { return m_relocationLockout.fetch_or(0, std::memory_order_acq_rel) == kMoveQueuedBit; }
	void CallOffMove() noexcept { m_relocationLockout.fetch_and(~kMoveQueuedBit, std::memory_order_acq_rel); }
	// Owner thread, for the switch: marks the resource relocating when nothing held it since QueueMove. False when something did.
	bool TryBeginRelocation() noexcept {
		uint64_t expected = kMoveQueuedBit;
		return m_relocationLockout.compare_exchange_strong(expected, kRelocatingBit, std::memory_order_acq_rel, std::memory_order_acquire);
	}
	// After the switch.
	void EndRelocation() noexcept { m_relocationLockout.fetch_and(~kRelocatingBit, std::memory_order_acq_rel); }
	// A holder, before it takes the native resource: waits out a commit's switch, which is short. Only for a thread that the commits'
	// thread never waits for, such as the copy-queue uploader's worker: the commit then never waits for it either.
	void WaitWhileRelocating() const noexcept {
		while (m_relocationLockout.load(std::memory_order_acquire) & kRelocatingBit) std::this_thread::yield();
	}

protected:
    virtual void OnSetName() {}

    std::string name;
	bool m_hasLayout = false; // Only textures have a layout
	std::vector<Resource*> m_aliasedResources; // Resources that are aliased with this resource

    unsigned int m_mipLevels = 1;
	unsigned int m_arraySize = 1;

private:
    std::function<std::shared_ptr<const void>()> m_semanticConsumerLeaseFactory;
    std::shared_ptr<const BindingTableVersion> m_bindingTable;
	inline static thread_local std::uint32_t s_ecsRegistrationSuppressionDepth = 0;
	mutable std::mutex m_representationMutex;
	std::unordered_map<uint8_t, APIRepresentationPtr> m_representations;
	std::shared_ptr<const APIRepresentationSet> m_representationSet; // Guarded by m_representationMutex.
	std::atomic<uint64_t> m_nextRepresentationGeneration{ 1 };
	std::atomic<uint64_t> m_publishedRepresentationGeneration{ 0 };
    bool m_uploadInProgress = false;
	static constexpr uint64_t kRelocatingBit = uint64_t{1} << 63, kMoveQueuedBit = uint64_t{1} << 62;
	static constexpr uint32_t kHoldBits = 20, kHoldMask = (1u << kHoldBits) - 1;
	// More holds than a count has room for carry into the next reason's: they are then told apart wrongly, and still keep the resource.
	static constexpr uint64_t HoldUnit(relocation::HoldReason reason) noexcept { return uint64_t{1} << (kHoldBits * static_cast<uint32_t>(reason)); }
	static_assert(kHoldBits * static_cast<uint32_t>(relocation::HoldReason::Count) < 62);
	std::atomic<uint64_t> m_relocationLockout{0};
    inline static std::atomic<uint64_t> globalResourceCount;
	inline static ECSEntityHooks s_ecsEntityHooks{};
    uint64_t m_globalResourceID;
	GraphOwnership m_graphOwnership = GraphOwnership::GraphManaged;
	bool m_hostHome = false;
	bool m_contentAcrossRuns = false;
	std::atomic<rhi::ContentLifetime> m_contentLifetime{rhi::ContentLifetime::Unspecified};
	ECSEntityHandle m_ecsEntity; // For access through ECS queries without dereferencing Flecs during teardown

    //friend class RenderGraph;
    friend class ResourceGroup;
    friend class ::ResourceManager;
    friend class DynamicResource;
    friend class DynamicBuffer;
    friend class UploadManager; // Kinda a hack, for deduplicating transition lists
};


// A resource that shaders read through a descriptor index the graph never sees (a bindless table, say) has no
// declaration: the graph neither transitions it nor orders it against its writers. Such a resource must not change
// while shaders can read it, and must already be in its shader-read state: GraphOwnership::
// ExternalImmutableShaderResource. Throws std::logic_error naming the resource when it isn't.
inline void RequireUndeclaredShaderRead(const Resource& resource) {
	if (resource.GetGraphOwnership() == Resource::GraphOwnership::ExternalImmutableShaderResource) return;
	throw std::logic_error("Resource '" + resource.GetName() + "' is graph-managed, so shaders can't read it through a "
		"descriptor the graph doesn't know about: the graph would not transition it or order its writes");
}

} // namespace org
