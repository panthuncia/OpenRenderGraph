#pragma once

#include <stdint.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include <rhi.h>
#include <resource_states.h>

#include "Resources/AliasingPlacement.h"
#include "Resources/MemoryGroup.h"
#include "Resources/TrackedAllocation.h"


// Represents the GPU-side backing storage for a buffer resource.
// Should only be owned by logical resources (Resource or derived classes).
namespace org {

class GpuBufferBacking {
public:
	// lifetime: how long the buffer's contents live (rhi::ResourceDesc::contentLifetime). BasicRHI refuses Unspecified.
	static std::unique_ptr<GpuBufferBacking> CreateUnique(
		rhi::ContentLifetime lifetime,
		rhi::HeapType accessType,
		uint64_t bufferSize,
		uint64_t owningResourceID,
		bool unorderedAccess = false,
		const char* name = nullptr,
		bool shared = false,
		rhi::ResourceFlags extraFlags = rhi::RF_None,
		MemoryGroup group = MemoryGroup::Default) {
		auto sp = std::unique_ptr<GpuBufferBacking>(new GpuBufferBacking(lifetime, accessType, bufferSize, owningResourceID, unorderedAccess, name, nullptr, shared, extraFlags, group));
		return sp;
	}

	static std::unique_ptr<GpuBufferBacking> CreateUnique(
		rhi::ContentLifetime lifetime,
		rhi::HeapType accessType,
		uint64_t bufferSize,
		uint64_t owningResourceID,
		const BufferAliasPlacement& placement,
		bool unorderedAccess = false,
		const char* name = nullptr,
		rhi::ResourceFlags extraFlags = rhi::RF_None) {
		auto sp = std::unique_ptr<GpuBufferBacking>(new GpuBufferBacking(lifetime, accessType, bufferSize, owningResourceID, unorderedAccess, name, &placement, false, extraFlags));
		return sp;
	}

	~GpuBufferBacking();
	rhi::HeapType m_accessType;
	TrackedHandle m_bufferAllocation;
	//rhi::ResourcePtr m_buffer;
	rhi::BarrierBatch GetEnhancedBarrierGroup(RangeSpec range, rhi::ResourceAccessType prevAccessType, rhi::ResourceAccessType newAccessType, rhi::ResourceLayout prevLayout, rhi::ResourceLayout newLayout, rhi::ResourceSyncState prevSyncState, rhi::ResourceSyncState newSyncState);
	size_t GetSize() const { return m_size; }

	rhi::Resource GetAPIResource() { return m_bufferAllocation.GetResource(); }
    std::shared_ptr<const TrackedHandle> CaptureAllocationLease() {
        return m_bufferAllocation.CaptureAllocationLease();
    }
	// The memory group the backing was allocated for. A placed or shared backing, or one whose group pool could not be used, is
	// Default whatever was asked.
	MemoryGroup GetMemoryGroup() const noexcept { return m_memoryGroup; }
	// The backing's own allocation. Null for a buffer placed in an alias heap.
	rhi::ma::Allocation* GetAllocation() noexcept { return m_bufferAllocation.GetAllocation(); }
	// Defragmentation. Creates this buffer's resource again, with the same description, at the start of destination. Its GPU
	// address differs from the old one's. The caller owns the result.
	rhi::Result CreateResourceAt(rhi::ma::Allocation& destination, const char* name, rhi::ResourcePtr& out) const;
	void SetName(const char* name);
	// Debug helper: dumps any live buffers that haven't been destroyed yet.
	static unsigned int DumpLiveBuffers();

	void ApplyMetadataComponentBundle(const EntityComponentBundle& bundle) {
		m_bufferAllocation.ApplyComponentBundle(bundle);
	}

	SymbolicTracker* GetStateTracker() {
		return &m_stateTracker;
	}

private:
	size_t m_size = 0;
	// The description the buffer was created with. A buffer's description holds no pointers.
	rhi::ResourceDesc m_resourceDesc{};
	rhi::BufferBarrier m_barrier = {};

	SymbolicTracker m_stateTracker;
	std::shared_ptr<const AliasHeapGeneration> m_aliasHeap;
	uint64_t m_aliasPoolID = 0;
	uint64_t m_aliasOffset = 0;
	uint64_t m_aliasSize = 0;
	MemoryGroup m_memoryGroup = MemoryGroup::Default;

public:
	std::shared_ptr<const AliasHeapGeneration> GetAliasHeap() const { return m_aliasHeap; }
	uint64_t GetAliasPoolID() const { return m_aliasPoolID; }
	uint64_t GetAliasOffset() const { return m_aliasOffset; }
	uint64_t GetAliasSize() const { return m_aliasSize; }

private:

	GpuBufferBacking(
		rhi::ContentLifetime lifetime,
		rhi::HeapType accessType,
		uint64_t bufferSize,
		uint64_t owningResourceID,
		bool unorderedAccess = false,
		const char* name = nullptr,
		const BufferAliasPlacement* aliasPlacement = nullptr,
		bool shared = false,
		rhi::ResourceFlags extraFlags = rhi::RF_None,
		MemoryGroup group = MemoryGroup::Default);

	struct LiveAllocInfo {
		size_t size = 0;
		std::string name;
	};

	void RegisterLiveAlloc();
	// Returns the name it was tracked with, for the deletion it goes to.
	std::string UnregisterLiveAlloc();
	void UpdateLiveAllocName(const char* name);
	static std::mutex& LiveAllocMutex();
	static std::unordered_map<const GpuBufferBacking*, LiveAllocInfo>& LiveAllocs();
};


} // namespace org
