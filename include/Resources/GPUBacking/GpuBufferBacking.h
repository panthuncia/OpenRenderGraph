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
	// compaction: only a hole in a block that stays will do (rhi::ma::AllocationFlagCompaction). Throws relocation::NoRoom without one.
	// ownMemory: a memory allocation of its own, in no block.
	static std::unique_ptr<GpuBufferBacking> CreateUnique(
		rhi::ContentLifetime lifetime,
		rhi::HeapType accessType,
		uint64_t bufferSize,
		uint64_t owningResourceID,
		bool unorderedAccess = false,
		const char* name = nullptr,
		bool shared = false,
		rhi::ResourceFlags extraFlags = rhi::RF_None,
		MemoryGroup group = MemoryGroup::Default,
		bool compaction = false,
		bool ownMemory = false) {
		auto sp = std::unique_ptr<GpuBufferBacking>(new GpuBufferBacking(lifetime, accessType, bufferSize, owningResourceID, unorderedAccess, name, nullptr, shared, extraFlags, group, compaction, ownMemory));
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

	// A device-local buffer without memory (BufferBase::SetReservedMemory).
	static std::unique_ptr<GpuBufferBacking> CreateReserved(rhi::ContentLifetime lifetime, uint64_t bufferSize, uint64_t owningResourceID, bool unorderedAccess,
		rhi::ResourceFlags extraFlags, std::shared_ptr<const void> heaps);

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
	void SetName(const char* name);
	// Whether SetName gave it this name. Naming costs about a microsecond, and a new backing is named before it is switched in.
	bool NamedAs(std::string_view name) const noexcept { return name.empty() ? !m_nameHash : m_nameHash == std::hash<std::string_view>{}(name); }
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
	rhi::BufferBarrier m_barrier = {};

	SymbolicTracker m_stateTracker;
	std::shared_ptr<const AliasHeapGeneration> m_aliasHeap;
	uint64_t m_aliasPoolID = 0;
	uint64_t m_aliasOffset = 0;
	uint64_t m_aliasSize = 0;
	MemoryGroup m_memoryGroup = MemoryGroup::Default;
	size_t m_nameHash = 0;

public:
	std::shared_ptr<const AliasHeapGeneration> GetAliasHeap() const { return m_aliasHeap; }
	uint64_t GetAliasPoolID() const { return m_aliasPoolID; }
	uint64_t GetAliasOffset() const { return m_aliasOffset; }
	uint64_t GetAliasSize() const { return m_aliasSize; }

private:
	GpuBufferBacking() = default;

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
		MemoryGroup group = MemoryGroup::Default,
		bool compaction = false,
		bool ownMemory = false);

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
