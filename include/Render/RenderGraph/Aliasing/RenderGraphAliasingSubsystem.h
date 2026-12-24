#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <rhi.h>
#include <rhi_allocator.h>

namespace org {
enum class AutoAliasMode : uint8_t {
	Off = 0,
	Conservative = 1,
	Balanced = 2,
	Aggressive = 3
};

enum class AutoAliasPackingStrategy : uint8_t {
	GreedySweepLine = 0,
	BranchAndBound = 1,
};
struct TextureDescription;
}

namespace org::alias {

struct AutoAliasReasonCount {
	std::string reason;
	size_t count = 0;
};

struct AutoAliasExcludedResourceDebug {
	uint64_t resourceID = 0;
	std::string resourceName;
	uint64_t sizeBytes = 0;
	std::string reason;
};

struct AutoAliasPoolRangeDebug {
	uint64_t resourceID = 0;
	std::string resourceName;
	uint64_t startByte = 0;
	uint64_t endByte = 0;
	uint64_t sizeBytes = 0;
	size_t firstUse = 0;
	size_t lastUse = 0;
	bool overlapsByteRange = false;
};

struct AutoAliasPoolDebug {
	uint64_t poolID = 0;
	uint64_t requiredBytes = 0;
	uint64_t reservedBytes = 0;
	std::vector<AutoAliasPoolRangeDebug> ranges;
};

struct AutoAliasPlannerStats {
	size_t candidatesSeen = 0;
	size_t manuallyAssigned = 0;
	size_t autoAssigned = 0;
	size_t excluded = 0;
	uint64_t candidateBytes = 0;
	uint64_t autoAssignedBytes = 0;
	uint64_t pooledIndependentBytes = 0;
	uint64_t pooledActualBytes = 0;
	uint64_t pooledSavedBytes = 0;
	size_t planCacheHits = 0;
	size_t planCacheMisses = 0;
	const char* primaryPlanCacheMissReason = nullptr;
};

struct AutoAliasDebugSnapshot {
	AutoAliasMode mode{};
	AutoAliasPackingStrategy packingStrategy{};
	size_t candidatesSeen = 0;
	size_t manuallyAssigned = 0;
	size_t autoAssigned = 0;
	size_t excluded = 0;
	uint64_t candidateBytes = 0;
	uint64_t autoAssignedBytes = 0;
	uint64_t pooledIndependentBytes = 0;
	uint64_t pooledActualBytes = 0;
	uint64_t pooledSavedBytes = 0;
	size_t planCacheHits = 0;
	size_t planCacheMisses = 0;
	std::string primaryPlanCacheMissReason;
	std::vector<AutoAliasReasonCount> exclusionReasons;
	std::vector<AutoAliasExcludedResourceDebug> excludedResources;
	std::vector<AutoAliasPoolDebug> poolDebug;
};

// Resource descriptions of alias-placed textures and buffers (the persistent alias planner sizes candidates with them).
rhi::ResourceDesc AliasTextureResourceDesc(const TextureDescription& desc);
rhi::ResourceDesc AliasBufferResourceDesc(uint64_t sizeBytes, bool unorderedAccess, rhi::HeapType heapType);

// The heap flags for an alias memory class (1 buffers, 2 render-target or depth textures, 3 other textures). D3D12 resource
// heap tier 1 heaps hold one class only, so each class gets its own heaps. None for any other value.
rhi::HeapFlags AliasClassHeapFlags(uint8_t memoryClass);

// Memory classes also tell apart textures that no one system memory type can hold: NVIDIA cards before Turing have a type for colour
// images and one for each depth format, and a block may be put in system memory when the card is full. The low two bits are the
// kind above, the rest number the sets of system memory types seen. One set everywhere (D3D12, newer cards) leaves the kind alone.
constexpr uint8_t AliasClassKind(uint8_t memoryClass) { return memoryClass & 3u; }
uint8_t AliasTextureClass(uint8_t kind, const rhi::ResourceDesc& desc);
// ResourceAllocationInfo::systemMemoryTypes for a block of the class.
uint32_t AliasClassSystemMemoryTypes(uint8_t memoryClass);

// The allocation flags of an alias block: a frame placement block, a frame alias arena block or a graph's alias pool. With the
// ORG_ALIAS_CLASS_HEAPS switch on, each block is a heap of its own that holds only its class. Otherwise, on D3D12 resource heap
// tier 2, a block is a range of a heap the allocator shares with other memory, buffers included.
rhi::ma::AllocationFlags AliasBlockAllocationFlags();

} // namespace org::alias
