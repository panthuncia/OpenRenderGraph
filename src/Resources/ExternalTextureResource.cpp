#include "Resources/ExternalTextureResource.h"

#include "Resources/GoneBackings.h"

#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Utilities/ORGUtilities.h"
#include <rhi_interop_dx12.h>

#include <algorithm>

namespace org {

bool ExternalTextureResource::TryGetRHIResourceDesc(rhi::ResourceDesc& outDesc) const
{
	if (m_description.imageDimensions.empty()) return false;
	outDesc = {};
	const bool volume = m_description.type == rhi::ResourceType::Texture3D;
	outDesc.type = m_description.type;
	outDesc.heapType = rhi::HeapType::DeviceLocal;
	outDesc.texture.format = m_description.format;
	outDesc.texture.width = m_width;
	outDesc.texture.height = m_height;
	outDesc.texture.depthOrLayers = static_cast<uint16_t>(volume ? m_description.depth : m_arraySize);
	outDesc.texture.mipLevels = m_mipLevels;
	outDesc.texture.sampleCount = (std::max)(1u, static_cast<uint32_t>(m_description.sampleCount));
	// The description asks for exactly the views the imported image supports. Persistent
	// graphs validate each declared view against these flags.
	auto flags = static_cast<uint32_t>(rhi::ResourceFlags::RF_None);
	if (m_description.hasRTV) flags |= rhi::ResourceFlags::RF_AllowRenderTarget;
	if (m_description.hasDSV) flags |= rhi::ResourceFlags::RF_AllowDepthStencil;
	if (m_description.hasUAV || m_description.hasNonShaderVisibleUAV) flags |= rhi::ResourceFlags::RF_AllowUnorderedAccess;
	if (m_commonLayoutOnly) flags |= rhi::ResourceFlags::RF_AllowSimultaneousAccess;
	outDesc.resourceFlags = static_cast<rhi::ResourceFlags>(flags);
	// What the importer says the image was created with: a concurrent one may be used from any queue without ownership transfers.
	outDesc.queueSharing = m_description.queueSharing;
	return outDesc.texture.format != rhi::Format::Unknown;
}

namespace {
DescriptorHeapManager::ViewRequirements BuildExternalTextureViews(
	const TextureDescription& description, uint32_t mipLevels, uint32_t arraySize)
{
	DescriptorHeapManager::ViewRequirements requirements{};
	DescriptorHeapManager::ViewRequirements::TextureViews views{};
	views.mipLevels = mipLevels;
	views.isCubemap = description.isCubemap;
	views.isArray = description.isArray;
	views.is3D = description.type == rhi::ResourceType::Texture3D;
	views.depth = description.depth;
	views.arraySize = description.arraySize;
	views.totalArraySlices = arraySize;
	views.sampleCount = (std::max)(1u, static_cast<uint32_t>(description.sampleCount));
	views.baseFormat = description.format;
	views.srvFormat = description.srvFormat;
	views.uavFormat = description.uavFormat;
	views.rtvFormat = description.rtvFormat;
	views.dsvFormat = description.dsvFormat;
	views.createSRV = description.hasSRV;
	views.wholeChainSrvOnly = description.wholeChainSrvOnly;
	views.createUAV = description.hasUAV;
	views.createNonShaderVisibleUAV = description.hasNonShaderVisibleUAV;
	views.createRTV = description.hasRTV;
	views.createDSV = description.hasDSV;
	views.createCubemapAsArraySRV = description.isCubemap && description.hasSRV;
	requirements.views = views;
	return requirements;
}
}

std::shared_ptr<ExternalTextureResource> ExternalTextureResource::CreateShared(
    rhi::ResourcePtr resource, const TextureDescription& description, bool commonLayoutOnly)
{
	if (!resource || description.imageDimensions.empty())
		return {};
    auto result = std::shared_ptr<ExternalTextureResource>(new ExternalTextureResource(
        resource.Get().GetHandle(), description.imageDimensions[0].width, description.imageDimensions[0].height));
    result->m_resource = ShareResource(std::move(resource));
	result->m_description = description;
	// The importer may state the lifetime; otherwise an import's contents are owned outside the graph and persist.
	if (description.contentLifetime != rhi::ContentLifetime::Unspecified)
		result->SetContentLifetime(description.contentLifetime);
    result->m_mipLevels = static_cast<uint16_t>((std::max)(size_t{ 1 }, description.imageDimensions.size()));
    result->m_arraySize = static_cast<uint16_t>(description.isCubemap ? 6u * description.arraySize :
        (description.isArray ? description.arraySize : 1u));
    // CreateShared is the cross-API import path, and it retains the imported
    // resource. Such resources always allow simultaneous access. This holds even
    // on proxy devices whose GetDesc() does not report every native creation
    // flag. The legacy constructor is still available for ordinary external
    // textures.
	result->m_commonLayoutOnly = commonLayoutOnly;
	auto views = BuildExternalTextureViews(description, result->m_mipLevels, result->m_arraySize);
	auto apiResource = result->m_resource->Get();
	DescriptorHeapManager::GetInstance().AssignDescriptorSlots(*result, apiResource, views);
    result->SeedInitialLayout(description.initialLayout);
    return result;
}

bool ExternalTextureResource::IsStructurallyCompatible(const TextureDescription& description) const noexcept
{
	if (description.imageDimensions.empty() || m_description.imageDimensions.size() != description.imageDimensions.size())
		return false;
	if (m_description.type != description.type ||
		(description.type == rhi::ResourceType::Texture3D && m_description.depth != description.depth))
		return false;
	if (m_description.format != description.format || m_description.channels != description.channels ||
		m_description.isCubemap != description.isCubemap || m_description.isArray != description.isArray ||
		m_description.arraySize != description.arraySize || m_description.hasRTV != description.hasRTV ||
		m_description.rtvFormat != description.rtvFormat || m_description.hasDSV != description.hasDSV ||
		m_description.dsvFormat != description.dsvFormat || m_description.hasUAV != description.hasUAV ||
		m_description.uavFormat != description.uavFormat || m_description.hasSRV != description.hasSRV ||
		m_description.srvFormat != description.srvFormat || m_description.wholeChainSrvOnly != description.wholeChainSrvOnly ||
		m_description.sampleCount != description.sampleCount ||
		m_description.hasNonShaderVisibleUAV != description.hasNonShaderVisibleUAV)
		return false;
	for (size_t i = 0; i < description.imageDimensions.size(); ++i) {
		if (m_description.imageDimensions[i].width != description.imageDimensions[i].width ||
			m_description.imageDimensions[i].height != description.imageDimensions[i].height)
			return false;
	}
	return true;
}

bool ExternalTextureResource::RefreshShared(
	rhi::ResourcePtr resource, const TextureDescription& description, bool commonLayoutOnly)
{
	if (!resource || !IsStructurallyCompatible(description))
		return false;
	std::scoped_lock lock(m_backingMutex);
	const auto from = GetBackingGeneration();
	auto previous = std::move(m_resource);
	RotateDescriptorSlotsForPublication();
	m_resource = ShareResource(std::move(resource));
	m_handle = m_resource->Get().GetHandle();
	m_commonLayoutOnly = commonLayoutOnly;
	m_description = description;
	SeedInitialLayout(description.initialLayout);
	auto views = BuildExternalTextureViews(description, m_mipLevels, m_arraySize);
	auto apiResource = m_resource->Get();
	DescriptorHeapManager::GetInstance().AssignDescriptorSlots(*this, apiResource, views);
	DescriptorHeapManager::GetInstance().RetireRelocated(std::move(previous));
	MoveBackingVersion(from);
	return true;
}

BackingAllocationSnapshot ExternalTextureResource::CaptureBackingAllocation(bool retain)
{
	std::scoped_lock lock(m_backingMutex);
	if (!m_handle.valid()) return {};
	std::shared_ptr<const void> lease;
	if (retain) {
		auto self = weak_from_this().lock();
		if (!self) return {};
		lease = std::make_shared<const std::pair<std::shared_ptr<Resource>, std::shared_ptr<rhi::ResourcePtr>>>(std::move(self), m_resource);
	}
	return {GetGlobalResourceID(), GetBackingGeneration(), GetAPIResource(), std::move(lease)};
}

rhi::BarrierBatch ExternalTextureResource::GetEnhancedBarrierGroup(
    RangeSpec range,
    rhi::ResourceAccessType previousAccess,
    rhi::ResourceAccessType nextAccess,
    rhi::ResourceLayout previousLayout,
    rhi::ResourceLayout nextLayout,
    rhi::ResourceSyncState previousSync,
    rhi::ResourceSyncState nextSync)
{
    const auto resolved = ResolveRangeSpec(range, m_mipLevels, m_arraySize);
    thread_local rhi::TextureBarrier barrier{};
    barrier.beforeAccess = previousAccess;
    barrier.afterAccess = nextAccess;
    barrier.beforeLayout = m_commonLayoutOnly ? rhi::ResourceLayout::Common : previousLayout;
    barrier.afterLayout = m_commonLayoutOnly ? rhi::ResourceLayout::Common : nextLayout;
    barrier.beforeSync = previousSync;
    barrier.afterSync = nextSync;
    barrier.discard = false;
    barrier.range = { resolved.firstMip, resolved.mipCount, resolved.firstSlice, resolved.sliceCount };
    barrier.texture = m_handle;
    rhi::BarrierBatch batch{};
    batch.textures = { &barrier };
    return batch;
}

void ExternalTextureResource::ResetToUndefined()
{
    RangeSpec wholeRange{};
    wholeRange.mipLower = { BoundType::All, 0 };
    wholeRange.mipUpper = { BoundType::All, 0 };
    wholeRange.sliceLower = { BoundType::All, 0 };
    wholeRange.sliceUpper = { BoundType::All, 0 };
    m_stateTracker = SymbolicTracker(wholeRange, ResourceState{
        rhi::ResourceAccessType::None, rhi::ResourceLayout::Undefined, rhi::ResourceSyncState::None });
}

void ExternalTextureResource::SeedInitialLayout(rhi::ResourceLayout layout)
{
	// The layout the host keeps the image in: the state the graph finds it in, and with external home states the one each
	// execution gives it back in. Undefined only when the host says its contents do not matter.
	if (layout == rhi::ResourceLayout::Undefined) {
		ResetToUndefined();
		return;
	}
	if (layout == rhi::ResourceLayout::Common) {
		ResetToCommon();
		return;
	}
	RangeSpec wholeRange{};
	wholeRange.mipLower = { BoundType::All, 0 };
	wholeRange.mipUpper = { BoundType::All, 0 };
	wholeRange.sliceLower = { BoundType::All, 0 };
	wholeRange.sliceUpper = { BoundType::All, 0 };
	m_stateTracker = SymbolicTracker(wholeRange, ResourceState{
		rhi::ResourceAccessType::Common, layout, rhi::ResourceSyncState::All });
}

void ExternalTextureResource::ResetToCommon()
{
    m_stateTracker = SymbolicTracker{};
}

void ExternalTextureResource::ResetState(ResourceState state)
{
	RangeSpec wholeRange{};
	m_stateTracker = SymbolicTracker(wholeRange, state);
}

} // namespace org
