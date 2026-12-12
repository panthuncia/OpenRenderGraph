#include "Resources/ExternalBufferResource.h"

#include <cstring>

#include "Managers/Singletons/DescriptorHeapManager.h"

namespace org {

ExternalBufferResource::ExternalBufferResource(
	rhi::ResourcePtr resource, uint64_t byteSize, ViewRequirements views)
	: m_resource(std::make_shared<rhi::ResourcePtr>(std::move(resource))), m_byteSize(byteSize), m_views(std::move(views))
{
	m_hasLayout = false;
	m_mipLevels = 1;
	m_arraySize = 1;
	// An import's contents are owned outside the graph and outlive any frame.
	SetContentLifetime(rhi::ContentLifetime::Persistent);
}

std::shared_ptr<ExternalBufferResource> ExternalBufferResource::CreateShared(
	rhi::ResourcePtr resource, uint64_t byteSize, ViewRequirements views)
{
	if (!resource || !byteSize) return {};
	auto result = std::shared_ptr<ExternalBufferResource>(
		new ExternalBufferResource(std::move(resource), byteSize, std::move(views)));
	runtime::DescriptorViewRequirements requirements{};
	requirements.views = result->m_views;
	auto apiResource = result->m_resource->Get();
	DescriptorHeapManager::GetInstance().AssignDescriptorSlots(*result, apiResource, requirements);
	return result;
}

namespace {
	// Compare field by field. The descriptors contain unions and padding, and
	// member-wise copies do not preserve those bytes. So memcmp would reject
	// identical views.
	bool SameBufferViews(const ExternalBufferResource::ViewRequirements& a, const ExternalBufferResource::ViewRequirements& b) {
		const auto sameSrv = [](const rhi::SrvDesc& x, const rhi::SrvDesc& y) {
			return x.dimension == y.dimension && x.formatOverride == y.formatOverride && x.componentMapping == y.componentMapping
				&& x.buffer.kind == y.buffer.kind && x.buffer.firstElement == y.buffer.firstElement
				&& x.buffer.numElements == y.buffer.numElements && x.buffer.structureByteStride == y.buffer.structureByteStride;
		};
		const auto sameUav = [](const rhi::UavDesc& x, const rhi::UavDesc& y) {
			return x.dimension == y.dimension && x.formatOverride == y.formatOverride
				&& x.buffer.kind == y.buffer.kind && x.buffer.firstElement == y.buffer.firstElement
				&& x.buffer.numElements == y.buffer.numElements && x.buffer.structureByteStride == y.buffer.structureByteStride
				&& x.buffer.counterOffsetInBytes == y.buffer.counterOffsetInBytes;
		};
		return a.createCBV == b.createCBV && a.createSRV == b.createSRV && a.createUAV == b.createUAV
			&& a.createNonShaderVisibleUAV == b.createNonShaderVisibleUAV && a.uavCounterOffset == b.uavCounterOffset
			&& (!a.createCBV || (a.cbvDesc.byteOffset == b.cbvDesc.byteOffset && a.cbvDesc.byteSize == b.cbvDesc.byteSize))
			&& (!a.createSRV || sameSrv(a.srvDesc, b.srvDesc))
			&& (!(a.createUAV || a.createNonShaderVisibleUAV) || sameUav(a.uavDesc, b.uavDesc));
	}
}

bool ExternalBufferResource::RefreshShared(
	rhi::ResourcePtr resource, uint64_t byteSize, const ViewRequirements& views)
{
	if (!resource || byteSize != m_byteSize || !SameBufferViews(views, m_views)) return false;
	std::scoped_lock lock(m_backingMutex);
	const auto from = GetBackingGeneration();
	auto previous = std::move(m_resource);
	RotateDescriptorSlotsForPublication();
	m_resource = std::make_shared<rhi::ResourcePtr>(std::move(resource));
	m_stateTracker = SymbolicTracker{};
	runtime::DescriptorViewRequirements requirements{};
	requirements.views = m_views;
	auto apiResource = m_resource->Get();
	DescriptorHeapManager::GetInstance().AssignDescriptorSlots(*this, apiResource, requirements);
	DescriptorHeapManager::GetInstance().RetireRelocated(std::move(previous));
	MoveBackingVersion(from);
	return true;
}

BackingAllocationSnapshot ExternalBufferResource::CaptureBackingAllocation(bool retain)
{
	std::scoped_lock lock(m_backingMutex);
	std::shared_ptr<const void> lease;
	if (retain) {
		auto self = weak_from_this().lock();
		if (!self) return {};
		lease = std::make_shared<const std::pair<std::shared_ptr<Resource>, std::shared_ptr<rhi::ResourcePtr>>>(std::move(self), m_resource);
	}
	return {GetGlobalResourceID(), GetBackingGeneration(), GetAPIResource(), std::move(lease), m_byteSize};
}

void ExternalBufferResource::ResetState(ResourceState state)
{
	RangeSpec wholeRange{};
	m_stateTracker = SymbolicTracker(wholeRange, state);
}

rhi::BarrierBatch ExternalBufferResource::GetEnhancedBarrierGroup(RangeSpec,
	rhi::ResourceAccessType previousAccess, rhi::ResourceAccessType nextAccess,
	rhi::ResourceLayout, rhi::ResourceLayout,
	rhi::ResourceSyncState previousSync, rhi::ResourceSyncState nextSync)
{
	thread_local rhi::BufferBarrier barrier{};
	barrier = {
		.buffer = m_resource->Get().GetHandle(),
		.offset = 0,
		.size = UINT64_MAX,
		.beforeSync = previousSync,
		.afterSync = nextSync,
		.beforeAccess = previousAccess,
		.afterAccess = nextAccess
	};
	rhi::BarrierBatch result{};
	result.buffers = { &barrier };
	return result;
}

} // namespace org
