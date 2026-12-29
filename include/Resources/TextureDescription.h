#pragma once

#include <optional>
#include <vector>

#include <rhi.h>

#include "Resources/MemoryGroup.h"


namespace org {

struct ImageDimensions {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t rowPitch = 0;
    uint64_t slicePitch = 0;
};

struct TextureDescription {
	// Required: how long the texture's contents live. Creation refuses Unspecified (rhi::ResourceDesc::contentLifetime).
	rhi::ContentLifetime contentLifetime = rhi::ContentLifetime::Unspecified;
	rhi::ResourceType type = rhi::ResourceType::Texture2D;
    // If you only have base level dimensions/pitches, you may provide a single entry
    // If you provide per-subresource dimensions/pitches, order is [slice0 mip0..mipN-1, slice1 ...]
	std::vector<ImageDimensions> imageDimensions;

    unsigned short channels = 0; // Number of channels in the data (e.g., 3 for RGB, 4 for RGBA)
    rhi::Format format = rhi::Format::Unknown;

    bool isCubemap = false;
    bool isArray = false;
	uint32_t arraySize = 1; // Number of slices, or number of cubemaps if isCubemap is true
	uint32_t depth = 1; // Texture3D depth; arrays use arraySize instead
	uint8_t sampleCount = 1;

    bool hasRTV = false;
    rhi::Format rtvFormat = rhi::Format::Unknown;
    bool hasDSV = false;
    rhi::Format dsvFormat = rhi::Format::Unknown;
    bool hasUAV = false;
    rhi::Format uavFormat = rhi::Format::Unknown;
	bool hasSRV = false;
    rhi::Format srvFormat = rhi::Format::Unknown;
	// Every reader takes the whole mip chain, so each SRV kind and slice gets the view of mip 0 alone instead of one per mip: one
	// descriptor slot for a plain 2D texture. Asking for another mip's SRV throws. For an imported texture (ExternalTextureResource).
	bool wholeChainSrvOnly = false;
	// Formats views of the texture may use besides its own (D3D12 castable formats). A block-compressed texture listing an
	// uncompressed format of its block size (BC7 and R32G32B32A32_UINT) can be written through a UAV of one texel per block,
	// where rhi::EnhancedBarriersFeatureInfo::relaxedFormatCasting allows it.
	std::vector<rhi::Format> castableFormats;
	bool hasNonShaderVisibleUAV = false;
	// Unset: high for a texture the GPU writes (render targets, depth, UAVs), which over the OS budget are the costliest to
	// leave in system memory, and normal otherwise. Placed in an alias pool, it has the pool's priority.
	std::optional<rhi::ResidencyPriority> residencyPriority;

	// StaticTextures, EngineTextures or Default. The other groups are for buffers. A texture its pool refuses, or that is larger than its
	// blocks, takes the allocator's own blocks.
	MemoryGroup memoryGroup = MemoryGroup::Default;

	bool generateMipMaps = false;
	bool allowAlias = false;
    std::optional<uint64_t> aliasingPoolID;
	rhi::ResourceLayout initialLayout = rhi::ResourceLayout::Undefined;
	// Concurrent: written by the worker upload service on the copy queue and
	// read by the graph without a queue-family ownership transfer. Textures stay
	// exclusive by default because concurrent images may lose compression.
	rhi::QueueSharing queueSharing = rhi::QueueSharing::Exclusive;

	float clearColor[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; // default RGBA clear color
	float depthClearValue = 1.0f; // default depth clear value

    bool padInternalResolution = false; // If true, the texture will be padded to the next power of two resolution
};


} // namespace org

