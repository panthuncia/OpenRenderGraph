#include "Resources/GPUBacking/GPUTextureBacking.h"
#include <string>
#include <stdexcept>

#include "Managers/Singletons/DeviceManager.h"
#include <BasicTelemetry/Tracy.h>
#include "Utilities/ORGUtilities.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Managers/Singletons/UploadManager.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Resources/MemoryStatisticsComponents.h"
#include "Resources/OutOfMemory.h"
#include "Resources/RelocationRecord.h"
#include <rhi_interop.h>


namespace org {

uint16_t ResolveTextureMipLevels(const TextureDescription& desc)
{
	if (desc.imageDimensions.empty()) {
		return 1;
	}

	const uint32_t totalArraySlices = desc.isCubemap
		? 6u * desc.arraySize
		: (desc.isArray ? desc.arraySize : 1u);

	if (totalArraySlices > 0 &&
		desc.imageDimensions.size() > totalArraySlices &&
		(desc.imageDimensions.size() % totalArraySlices) == 0)
	{
		return static_cast<uint16_t>(desc.imageDimensions.size() / totalArraySlices);
	}

	if (desc.generateMipMaps) {
		return org::util::CalculateMipLevels(desc.imageDimensions[0].width, desc.imageDimensions[0].height);
	}

	return 1;
}

rhi::ResourceDesc TextureResourceDesc(const TextureDescription& desc)
{
	uint32_t arraySize = desc.arraySize;
	if (!desc.isArray && !desc.isCubemap) {
		arraySize = 1;
	}
	auto width = desc.imageDimensions[0].width;
	auto height = desc.imageDimensions[0].height;
	if (desc.type == rhi::ResourceType::Texture1D) height = 1;
	if (desc.padInternalResolution) { // Pad the width and height to the next power of two
		width = std::max(1u, static_cast<unsigned int>(std::pow(2, std::ceil(std::log2(width)))));
		height = std::max(1u, static_cast<unsigned int>(std::pow(2, std::ceil(std::log2(height)))));
	}
	rhi::ResourceDesc textureDesc{
		.type = desc.type,
		.queueSharing = desc.queueSharing,
		.contentLifetime = desc.contentLifetime,
		.texture = {
			.format = desc.format,
			.width = static_cast<uint32_t>(width),
			.height = static_cast<uint32_t>(height),
			.depthOrLayers = static_cast<uint16_t>(desc.type == rhi::ResourceType::Texture3D ?
				desc.depth : (desc.isCubemap ? 6 * arraySize : arraySize)),
			.mipLevels = ResolveTextureMipLevels(desc),
			.sampleCount = desc.sampleCount,
			.initialLayout = desc.initialLayout,
			.optimizedClear = nullptr
		}
	};
	if (desc.isCubemap) {
		textureDesc.resourceFlags |= rhi::ResourceFlags::RF_TextureCubeCompatible;
	}
	if (desc.hasRTV) {
		textureDesc.resourceFlags |= rhi::ResourceFlags::RF_AllowRenderTarget;
	}
	if (desc.hasDSV) {
		textureDesc.resourceFlags |= rhi::ResourceFlags::RF_AllowDepthStencil;
	}
	if (desc.hasUAV) {
		textureDesc.resourceFlags |= rhi::ResourceFlags::RF_AllowUnorderedAccess;
	}
	// The span points into desc: the caller uses the description while desc is alive.
	const auto castableCount = static_cast<uint32_t>(desc.castableFormats.size());
	const rhi::Format* castable = castableCount ? desc.castableFormats.data() : nullptr;
	textureDesc.castableFormats = rhi::Span<rhi::Format>(castable, castableCount);
	return textureDesc;
}

namespace {
// From this size on a texture that the GPU writes has memory of its own.
constexpr uint64_t kOwnMemoryBytes = 1ull << 20;

// The clear value a texture of this description is created with. False when it has none (no RTV or DSV).
bool ClearValueOf(const TextureDescription& desc, rhi::ClearValue& out)
{
	out = {};
	if (desc.hasDSV) {
		out.type = rhi::ClearValueType::DepthStencil;
		out.format = desc.dsvFormat == rhi::Format::Unknown ? desc.format : desc.dsvFormat;
		out.depthStencil.depth = desc.depthClearValue;
		out.depthStencil.stencil = 0;
		return true;
	}
	if (desc.hasRTV) {
		out.type = rhi::ClearValueType::Color;
		out.format = desc.rtvFormat == rhi::Format::Unknown ? desc.format : desc.rtvFormat;
		out.rgba[0] = desc.clearColor[0];
		out.rgba[1] = desc.clearColor[1];
		out.rgba[2] = desc.clearColor[2];
		out.rgba[3] = desc.clearColor[3];
		return true;
	}
	return false;
}
}

GpuTextureBacking::GpuTextureBacking(CreateTag)
{

}

GpuTextureBacking::~GpuTextureBacking()
{
	auto name = UnregisterLiveAlloc();
	DeletionManager::GetInstance().MarkForDelete(std::move(m_textureHandle), std::move(name));
}

std::unique_ptr<GpuTextureBacking>
GpuTextureBacking::CreateUnique(const TextureDescription& desc,
	uint64_t owningResourceID,
	const char* name,
	bool compaction)
{
	auto pb = std::make_unique<GpuTextureBacking>(CreateTag{});
	pb->initialize(desc, owningResourceID, nullptr, name, compaction);
	return std::move(pb);
}

std::unique_ptr<GpuTextureBacking>
GpuTextureBacking::CreateUnique(const TextureDescription& desc,
	uint64_t owningResourceID,
	const TextureAliasPlacement& placement,
	const char* name)
{
	auto pb = std::make_unique<GpuTextureBacking>(CreateTag{});
	pb->initialize(desc, owningResourceID, &placement, name);
	return std::move(pb);
}

void GpuTextureBacking::initialize(const TextureDescription& desc,
	uint64_t owningResourceID,
	const char* name)
{
	initialize(desc, owningResourceID, nullptr, name);
}

void GpuTextureBacking::initialize(const TextureDescription& desc,
	uint64_t owningResourceID,
	const TextureAliasPlacement* placement,
	const char* name,
	bool compaction)
{
	m_desc = desc;
    if (placement && !placement->heap) throw std::invalid_argument("Missing alias heap owner");
	DescriptorHeapManager& rm = DescriptorHeapManager::GetInstance();

	// Handle clear values for RTV and DSV
	rhi::ClearValue clearStorage{};
	rhi::ClearValue* clearValue = ClearValueOf(desc, clearStorage) ? &clearStorage : nullptr;

	rhi::ResourceDesc textureDesc = TextureResourceDesc(desc);
	textureDesc.texture.optimizedClear = clearValue;
	const auto castableCount = static_cast<UINT32>(desc.castableFormats.size());
	const rhi::Format* castable = castableCount ? desc.castableFormats.data() : nullptr;
	// Create the texture resource

	AllocationTrackDesc trackDesc(static_cast<int>(owningResourceID));
	EntityComponentBundle allocationBundle;
	if (name != nullptr) {
		allocationBundle.Set<MemoryStatisticsComponents::ResourceName>({ name });
	}

	auto device = DeviceManager::GetInstance().GetDevice();
	// Vulkan images start in UNDEFINED. The only other legal initial layout is
	// PREINITIALIZED, for linear images that the host writes. ResourceLayout::Common
	// is a useful creation state on D3D12. But if Vulkan's symbolic tracker treats it
	// as GENERAL, the tracker skips the first real layout transition. Uploads then
	// submit an image that validation still knows is UNDEFINED.
	rhi::VulkanDeviceInfo vulkanDeviceInfo{};
	const bool vulkanInitialUndefined = rhi::QueryNativeDevice(
		device,
		rhi::RHI_IID_VK_DEVICE,
		&vulkanDeviceInfo,
		sizeof(vulkanDeviceInfo));
	if (vulkanInitialUndefined) {
		textureDesc.texture.initialLayout = rhi::ResourceLayout::Undefined;
	}

	rhi::ResourceAllocationInfo allocInfo;
	if (rhi::Failed(device.GetResourceAllocationInfo(&textureDesc, 1, &allocInfo)))
		throw std::runtime_error(std::string("The device gives no size for texture '") + (name ? name : "(unnamed)") + "'");
	if (placement) {
		m_aliasHeap = placement->heap;
		m_aliasPoolID = placement->poolID.value_or(0);
		m_aliasOffset = placement->offset;
		m_aliasSize = allocInfo.sizeInBytes;
	}

	allocationBundle
		.Set<MemoryStatisticsComponents::MemSizeBytes>({ allocInfo.sizeInBytes })
		.Set<MemoryStatisticsComponents::ResourceType>({ desc.type })
		.Set<MemoryStatisticsComponents::ResourceID>({ owningResourceID })
		.Set<MemoryStatisticsComponents::TextureShape>({
			desc.imageDimensions[0].width,
			desc.imageDimensions[0].height,
			ResolveTextureMipLevels(desc),
			desc.isCubemap ? 6u * desc.arraySize : (desc.isArray ? desc.arraySize : 1u),
			desc.format,
			placement != nullptr });
	if (desc.aliasingPoolID.has_value()) {
		allocationBundle.Set<MemoryStatisticsComponents::AliasingPool>({ desc.aliasingPoolID });
	}
	trackDesc.attach = allocationBundle;

	if (placement) {
		if (placement->poolID.has_value()) {
			allocationBundle.Set<MemoryStatisticsComponents::AliasingPool>({ placement->poolID });
		}
		allocationBundle.Set<MemoryStatisticsComponents::PlacedInAliasPool>({ placement->poolID.value_or(0) });
		trackDesc.attach = allocationBundle;

		const auto result = DeviceManager::GetInstance().CreateAliasingResourceTracked(
			placement->heap->Allocation(),
			placement->offset,
			textureDesc,
			castableCount,
			castable,
			m_textureHandle,
			trackDesc);
		if (!rhi::IsOk(result)) {
			throw std::runtime_error("Failed to create aliased texture resource backing");
		}
		m_textureHandle.RetainLifetimeOwner(placement->heap);
	}
	else {

		rhi::ma::AllocationDesc allocationDesc;
		allocationDesc.heapType = rhi::HeapType::DeviceLocal;
		// On D3D12 a placed render target or depth texture must be initialized by a clear, a discard or a copy before any
		// other use, and the upload service's copy-queue fills (banded copies after a copy-queue discard) do not count. A
		// committed texture in zeroed memory needs no initialization, so these textures are committed on D3D12.
		if (!vulkanInitialUndefined && (desc.hasRTV || desc.hasDSV)) {
			allocationDesc.flags |= rhi::ma::AllocationFlagCommitted;
		}
		// Written textures never move. In shared blocks the space one leaves, at a change of the render size or when a feature goes off,
		// stays with the block for as long as anything else in it lives, and the mover can't empty a block that holds one. Large ones are
		// few and live long, so an allocation of their own costs nothing in play and gives all of it back.
		const bool written = desc.hasRTV || desc.hasDSV || desc.hasUAV || desc.hasNonShaderVisibleUAV;
		if (written && !compaction && allocInfo.sizeInBytes >= kOwnMemoryBytes) {
			allocationDesc.flags |= rhi::ma::AllocationFlagCommitted;
		}

		if (compaction) allocationDesc.flags |= rhi::ma::AllocationFlagCompaction;
		BT_ZONE_SCOPE("GPUTextureBacking::CreateResource");
		// The pool takes plain sampled textures only (DeviceManager::MemoryGroupPool's heap flags).
		const bool plain = !desc.hasRTV && !desc.hasDSV && !desc.hasUAV && !desc.hasNonShaderVisibleUAV && desc.sampleCount <= 1;
		if ((desc.memoryGroup == MemoryGroup::StaticTextures || desc.memoryGroup == MemoryGroup::EngineTextures) && plain
			&& DeviceManager::MemoryGroupTakes(desc.memoryGroup, allocInfo.sizeInBytes))
			allocationDesc.customPool = DeviceManager::GetInstance().MemoryGroupPool(desc.memoryGroup, allocationDesc.heapType);
		if (allocationDesc.customPool) {
			allocationBundle.Set<MemoryStatisticsComponents::AllocationGroup>({ desc.memoryGroup });
			trackDesc.attach = allocationBundle;
		}
		auto result = DeviceManager::GetInstance().CreateResourceTracked(
			allocationDesc,
			textureDesc,
			castableCount,
			castable,
			m_textureHandle,
			trackDesc);
		if (!rhi::IsOk(result) && allocationDesc.customPool && !compaction) {
			spdlog::warn("GpuTextureBacking: the {} pool refused a texture ({}); it goes to the shared blocks", MemoryGroupName(desc.memoryGroup),
				rhi::ResultName(result));
			allocationDesc.customPool = nullptr;
			allocationBundle.Set<MemoryStatisticsComponents::AllocationGroup>({ MemoryGroup::Default });
			trackDesc.attach = allocationBundle;
			result = DeviceManager::GetInstance().CreateResourceTracked(allocationDesc, textureDesc, castableCount, castable, m_textureHandle, trackDesc);
		}
		if (!rhi::IsOk(result)) {
			if (compaction) throw relocation::NoRoom("no hole for the texture");
			const auto what = std::string("Failed to create committed texture resource backing: ") + rhi::ResultName(result);
			if (result == rhi::Result::OutOfMemory) throw OutOfMemory(what);
			throw std::runtime_error(what);
		}
		const rhi::ResidencyPriority priority = desc.residencyPriority.value_or(
			desc.hasRTV || desc.hasDSV || desc.hasUAV ? rhi::ResidencyPriorityHigh : rhi::ResidencyPriorityNormal);
		if (priority != rhi::ResidencyPriorityNormal) DeviceManager::GetInstance().SetResidencyPriority(m_textureHandle, priority);

		//auto result = device.CreateCommittedResource(textureDesc, textureResource);
	}

	//m_placedResourceHeap = aliasTarget ? aliasTarget->GetPlacedResourceHeap() : rhi::HeapHandle();

	m_width = desc.imageDimensions[0].width;
	m_height = desc.imageDimensions[0].height;
	m_mipLevels = ResolveTextureMipLevels(desc);
	m_arraySize = desc.type == rhi::ResourceType::Texture3D ? 1u :
		(desc.isCubemap ? 6 * desc.arraySize : (desc.isArray ? desc.arraySize : 1));
	m_format = desc.format;
	RangeSpec wholeRange;
	wholeRange.mipLower = { BoundType::All, 0 };
	wholeRange.mipUpper = { BoundType::All, 0 };
	wholeRange.sliceLower = { BoundType::All, 0 };
	wholeRange.sliceUpper = { BoundType::All, 0 };
	const bool startsInCommon =
		desc.initialLayout == rhi::ResourceLayout::Common && !vulkanInitialUndefined;
	const rhi::ResourceLayout trackedInitialLayout = vulkanInitialUndefined
		? rhi::ResourceLayout::Undefined
		: desc.initialLayout;
	m_stateTracker = SymbolicTracker(
		wholeRange,
		ResourceState{
			startsInCommon ? rhi::ResourceAccessType::Common : rhi::ResourceAccessType::None,
			trackedInitialLayout,
			startsInCommon ? rhi::ResourceSyncState::All : rhi::ResourceSyncState::None });

	size_t subCount = m_mipLevels * m_arraySize;

	if (name && HasValidResource()) {
		m_textureHandle.GetResource().SetName(name);
	}

	RegisterLiveAlloc();
	UpdateLiveAllocName(name);

}

void GpuTextureBacking::SetName(const char* newName)
{
	if (!newName || !HasValidResource()) {
		return;
	}
	m_textureHandle.ApplyComponentBundle(EntityComponentBundle().Set<MemoryStatisticsComponents::ResourceName>({ newName }));
	m_textureHandle.GetResource().SetName(newName);
	UpdateLiveAllocName(newName);
}

bool GpuTextureBacking::HasValidResource() const
{
	if (!m_textureHandle) {
		return false;
	}

	auto& resource = const_cast<TrackedHandle&>(m_textureHandle).GetResource();
	if (!resource.IsValid()) {
		return false;
	}

	rhi::D3D12ResourceInfo resourceInfo{};
	if (rhi::QueryNativeResource(resource, rhi::RHI_IID_D3D12_RESOURCE, &resourceInfo, sizeof(resourceInfo)) &&
		resourceInfo.resource != nullptr) {
		return true;
	}

	rhi::VulkanResourceInfo vkResourceInfo{};
	return rhi::QueryNativeResource(resource, rhi::RHI_IID_VK_RESOURCE, &vkResourceInfo, sizeof(vkResourceInfo)) &&
		vkResourceInfo.resource != nullptr;
}

std::mutex& GpuTextureBacking::LiveAllocMutex() {
	static auto* mutex = new std::mutex();
	return *mutex;
}

std::unordered_map<const GpuTextureBacking*, GpuTextureBacking::LiveAllocInfo>& GpuTextureBacking::LiveAllocs() {
	static auto* liveAllocs = new std::unordered_map<const GpuTextureBacking*, LiveAllocInfo>();
	return *liveAllocs;
}

rhi::BarrierBatch GpuTextureBacking::GetEnhancedBarrierGroup(RangeSpec range, rhi::ResourceAccessType prevAccessType, rhi::ResourceAccessType newAccessType, rhi::ResourceLayout prevLayout, rhi::ResourceLayout newLayout, rhi::ResourceSyncState prevSyncState, rhi::ResourceSyncState newSyncState) {

	rhi::BarrierBatch batch = {};

	auto resolvedRange = ResolveRangeSpec(range, m_mipLevels, m_arraySize);

	thread_local rhi::TextureBarrier barrier{};
	barrier.afterAccess = newAccessType;
	barrier.beforeAccess = prevAccessType;
	barrier.afterLayout = newLayout;
	barrier.beforeLayout = prevLayout;
	barrier.afterSync = newSyncState;
	barrier.beforeSync = prevSyncState;
	barrier.discard = false;
	barrier.range = { resolvedRange.firstMip, resolvedRange.mipCount, resolvedRange.firstSlice, resolvedRange.sliceCount };
	barrier.texture = m_textureHandle.GetResource().GetHandle();

	batch.textures = { &barrier };

	return batch;
}

void GpuTextureBacking::RegisterLiveAlloc() {
	auto& liveAllocs = LiveAllocs();
	std::scoped_lock lock(LiveAllocMutex());
	LiveAllocInfo info{};
	liveAllocs[this] = info;
}

std::string GpuTextureBacking::UnregisterLiveAlloc() {
	auto& liveAllocs = LiveAllocs();
	std::scoped_lock lock(LiveAllocMutex());
	std::string name;
	if (auto it = liveAllocs.find(this); it != liveAllocs.end()) {
		name = std::move(it->second.name);
		liveAllocs.erase(it);
	}
	return name;
}

void GpuTextureBacking::UpdateLiveAllocName(const char* name) {
	auto& liveAllocs = LiveAllocs();
	std::scoped_lock lock(LiveAllocMutex());
	auto it = liveAllocs.find(this);
	if (it != liveAllocs.end()) {
		it->second.name = name ? name : "";
	}
}

unsigned int GpuTextureBacking::DumpLiveTextures() {
	auto& liveAllocs = LiveAllocs();
	std::scoped_lock lock(LiveAllocMutex());
	for (const auto& [ptr, info] : liveAllocs) {
		spdlog::warn("Live texture still tracked: name='{}'", info.name);
	}
	return static_cast<unsigned int>(liveAllocs.size());
}


} // namespace org
