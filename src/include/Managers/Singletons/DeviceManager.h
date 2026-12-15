#pragma once

#include <array>
#include <atomic>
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
	// 0: the group has no blocks, and each buffer of any size gets an allocation of its own.
	static constexpr uint64_t MemoryGroupBlockBytes(MemoryGroup group) noexcept {
		return group == MemoryGroup::MappedLarge ? 0 : 32ull << 20;
	}
	// Fixed takes up to half a block: a larger allocation that never moves wastes less in memory of its own than at a block's end.
	static constexpr bool MemoryGroupTakes(MemoryGroup group, uint64_t bytes) noexcept {
		const auto blockBytes = MemoryGroupBlockBytes(group);
		return blockBytes == 0 || bytes <= (group == MemoryGroup::Fixed ? blockBytes / 2 : blockBytes);
	}

	/**
	 * @brief The block pool for a memory group and heap type, made on first use. Any thread.
	 * @return Null for MemoryGroup::Default (the allocator's own blocks), for a heap type the group has no pool for, before the
	 * allocator exists, or when the pool could not be made. The caller then allocates from the allocator's own blocks.
	 */
	rhi::ma::Pool* MemoryGroupPool(MemoryGroup group, rhi::HeapType heapType, bool textures = false) noexcept;

	// Any thread. Whether device-local buffers with no group chosen go to MemoryGroup::Fixed: for a host whose mover leaves buffers
	// where they are, so that they never keep a shared block. Set it before the first buffer; a backing made earlier keeps its memory.
	void SetBuffersFixed(bool fixed) noexcept { m_buffersFixed.store(fixed, std::memory_order_relaxed); }
	bool BuffersFixed() const noexcept { return m_buffersFixed.load(std::memory_order_relaxed); }

	/**
	 * @brief Adds up the block statistics of a memory group's pools. Any thread.
	 * @return False for MemoryGroup::Default or when the group has no pool yet; out is zero then.
	 */
	bool MemoryGroupStatistics(MemoryGroup group, rhi::ma::Statistics& out) noexcept;

	/** @brief Like MemoryGroupStatistics, for one heap type only. */
	bool MemoryGroupStatistics(MemoryGroup group, rhi::HeapType heapType, rhi::ma::Statistics& out) noexcept;

private:
	// One pool per group with pools (PerFrame, Mapped, MappedLarge, Fixed's buffers, Fixed's textures) and heap type (indexed by
	// the rhi::HeapType value).
	static constexpr size_t kPoolHeapTypes = 8;
	static constexpr size_t kPoolGroups = 5;
	std::atomic<bool> m_buffersFixed{false};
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
	inline static TrackingHooks s_trackingHooks{};

};

inline DeviceManager& DeviceManager::GetInstance() {
	static DeviceManager instance;
	return instance;
}


} // namespace org
