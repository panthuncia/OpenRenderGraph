#pragma once

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <functional>

#include <rhi.h>
#include <rhi_allocator.h>
#include "Resources/MemoryGroup.h"
#include "Resources/TrackedAllocation.h"


namespace org {

class DeviceManager {
public:
	struct TrackingHooks {
		std::function<TrackedEntityToken(flecs::entity existing)> createTrackingToken;
	};

    static DeviceManager& GetInstance();

	/** @brief org::memory::SetSharedBlockBytes. */
	static void SetSharedBlockBytes(uint64_t bytes) noexcept { s_sharedBlockBytes = bytes; }
	static void SetTrackingHooks(TrackingHooks hooks) {
		s_trackingHooks = std::move(hooks);
	}

	static void ResetTrackingHooks() {
		s_trackingHooks = {};
	}

	void Initialize(rhi::Device device);
	void Cleanup();
	rhi::Device GetDevice() {
        return m_device.Get();
    }

	rhi::Queue& GetGraphicsQueue() {
		return m_graphicsQueue;
	}

	rhi::Queue& GetComputeQueue() {
		return m_computeQueue;
	}

	rhi::Queue& GetCopyQueue() {
		return m_copyQueue;
	}

	rhi::ma::Allocator* GetAllocator() {
		return m_allocator;
	}

	// Create a resource and track its allocation with an entity.
	rhi::Result CreateResourceTracked(
		const rhi::ma::AllocationDesc& allocDesc,
		const rhi::ResourceDesc& resourceDesc,
		UINT32 numCastableFormats,
		const rhi::Format* pCastableFormats,
		TrackedHandle& outAllocation,
		std::optional<AllocationTrackDesc> trackDesc = std::nullopt
	) const noexcept;

	rhi::Result CreateAliasingResourceTracked(
		rhi::ma::Allocation& allocation,
		UINT64 allocationLocalOffset,
		const rhi::ResourceDesc& resourceDesc,
		UINT32 numCastableFormats,
		const rhi::Format* pCastableFormats,
		TrackedHandle& out,
		std::optional<AllocationTrackDesc> trackDesc) const noexcept;

	// Create a buffer without memory (rhi::Device::CreateReservedBuffer) and track it with an entity.
	rhi::Result CreateReservedBufferTracked(const rhi::ResourceDesc& desc, TrackedHandle& out, const AllocationTrackDesc& track) const noexcept;

	// Create a resource the caller owns outright, with no tracking entity (org::memory::CreateAllocatedResource). Any thread.
	rhi::Result CreateResourceUntracked(
		const rhi::ma::AllocationDesc& allocDesc,
		const rhi::ResourceDesc& resourceDesc,
		rhi::ma::AllocationPtr& outAllocation) const noexcept;

	rhi::Result AllocateMemoryTracked(
		const rhi::ma::AllocationDesc& allocDesc,
		const rhi::ResourceAllocationInfo& allocationInfo,
		TrackedHandle& outAllocation,
		std::optional<AllocationTrackDesc> trackDesc = std::nullopt) const noexcept;

	// Over the OS budget, video memory demotes lower priorities to system memory first. A placed allocation takes the
	// priority of the heap it shares.
	void SetResidencyPriority(TrackedHandle& allocation, rhi::ResidencyPriority priority) const noexcept;

	// The block size of a memory group's pools, and the largest buffer that goes there. Default allocations use the allocator's own blocks.
	// 0: the group takes any size. MappedLarge has no blocks, StaticTextures has blocks of the allocator's own size, and
	// EngineTextures 32 MB blocks (two of the largest textures it takes, 16 MB). PinnedBuffers blocks are one range page each, so a page the range pool
	// empties and drops frees its memory. With several pages to a block, a page that outlives a load keeps its block and the
	// empty space beside it.
	static constexpr uint64_t MemoryGroupBlockBytes(MemoryGroup group) noexcept {
		return group == MemoryGroup::MappedLarge || group == MemoryGroup::StaticTextures ? 0
			: group == MemoryGroup::EngineTextures ? 32ull << 20
			: group == MemoryGroup::PinnedBuffers ? 16ull << 20 : 32ull << 20;
	}
	static constexpr bool MemoryGroupTakes(MemoryGroup group, uint64_t bytes) noexcept {
		const auto blockBytes = MemoryGroupBlockBytes(group);
		return blockBytes == 0 || bytes <= blockBytes;
	}

	/**
	 * @brief The block pool for a memory group and heap type, made on first use. Any thread.
	 * @return Null for MemoryGroup::Default (the allocator's own blocks), for a heap type the group has no pool for, before the
	 * allocator exists, or when the pool could not be made. The caller then allocates from the allocator's own blocks.
	 */
	rhi::ma::Pool* MemoryGroupPool(MemoryGroup group, rhi::HeapType heapType) noexcept;

	/** @brief The one group pool the mover compacts (MemoryGroup::StaticTextures), or null while there is none. Any thread. */
	const rhi::ma::Pool* CompactedPool() noexcept;

	/**
	 * @brief Adds up the block statistics of a memory group's pools. Any thread.
	 * @return False for MemoryGroup::Default or when the group has no pool yet; out is zero then.
	 */
	bool MemoryGroupStatistics(MemoryGroup group, rhi::ma::Statistics& out) noexcept;
	// The group a pool belongs to, or Default for a pool that is none of the groups' (the allocator's own pools pass null).
	MemoryGroup GroupOfPool(const rhi::ma::Pool* pool) noexcept;

	/** @brief Like MemoryGroupStatistics, for one heap type only. */
	bool MemoryGroupStatistics(MemoryGroup group, rhi::HeapType heapType, rhi::ma::Statistics& out) noexcept;

private:
	// One pool per group with pools (PerFrame, Mapped, MappedLarge, StaticTextures, EngineTextures, PinnedBuffers) and heap type
	// (indexed by the rhi::HeapType value).
	static constexpr size_t kPoolHeapTypes = 8;
	static constexpr size_t kPoolGroups = 6;
	mutable std::mutex m_poolMutex;
	std::array<std::array<rhi::ma::Pool*, kPoolHeapTypes>, kPoolGroups> m_groupPools{};
	std::array<std::array<bool, kPoolHeapTypes>, kPoolGroups> m_groupPoolFailed{};
	void ReleasePools() noexcept;

    DeviceManager() = default;
	rhi::DevicePtr m_device;
	rhi::Queue m_graphicsQueue;
	rhi::Queue m_computeQueue;
	rhi::Queue m_copyQueue;
	rhi::ma::Allocator* m_allocator = nullptr;
	mutable std::mutex m_resourceCreationMutex;
	inline static uint64_t s_sharedBlockBytes = 0;
	inline static TrackingHooks s_trackingHooks{};

};

inline DeviceManager& DeviceManager::GetInstance() {
	static DeviceManager instance;
	return instance;
}


} // namespace org
