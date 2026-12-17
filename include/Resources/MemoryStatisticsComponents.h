#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "rhi.h"
#include "Resources/MemoryGroup.h"


namespace org {

namespace MemoryStatisticsComponents
{
	struct MemSizeBytes {
		uint64_t size;
	};

	struct ResourceType {
		rhi::ResourceType type;
	};

	struct ResourceID {
		uint64_t id;
	};

	struct ResourceName {
		std::string name;
	};

	struct AliasingPool {
		std::optional<uint64_t> poolID;
	};

	struct ResourceUsage {
		std::string usage;
	};

	// Who the memory is for (a host's subsystem or feature); '/' nests levels.
	struct ResourceOwner {
		std::string owner;
	};

	// The allocation is placed in an aliasing pool's memory, which the pool's own entity counts.
	struct PlacedInAliasPool {
		uint64_t poolID = 0;
	};

	// The heap an allocation was made in, which is a buffer's access type. An allocation without one is device-local,
	// as textures are.
	struct HeapKind {
		rhi::HeapType type = rhi::HeapType::DeviceLocal;
	};

	// The memory group of a buffer or texture allocated from a group pool of its own (MemoryGroup::PerFrame). Absent: Default.
	struct AllocationGroup {
		::org::MemoryGroup group = ::org::MemoryGroup::Default;
	};

	struct TextureShape {
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t mipLevels = 0;
		uint32_t arraySize = 0;
		rhi::Format format = rhi::Format::Unknown;
		bool aliased = false;
	};
}


} // namespace org
