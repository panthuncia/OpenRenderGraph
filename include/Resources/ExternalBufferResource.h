#pragma once

#include <memory>
#include <rhi.h>

#include "Resources/BackedResource.h"
#include "Resources/GloballyIndexedResource.h"
#include "Resources/ResourceStateTracker.h"
#include "Render/Runtime/DescriptorServiceTypes.h"

namespace org {

// Retained wrapper for externally allocated buffers. Structural size changes
// require a graph rebuild; native identity can be refreshed in place.
// Its versions name the native resource by its handle, and hold it and this wrapper.
class ExternalBufferResource final : public GloballyIndexedResource, public BackingVersionOwner {
public:
	using ViewRequirements = runtime::DescriptorViewRequirements::BufferViews;
	static std::shared_ptr<ExternalBufferResource> CreateShared(
		rhi::ResourcePtr resource, uint64_t byteSize, ViewRequirements views = {});
	bool RefreshShared(rhi::ResourcePtr resource, uint64_t byteSize, const ViewRequirements& views);
	void ResetState(ResourceState state);

	rhi::Resource GetAPIResource() override { return m_resource->Get(); }
	uint64_t GetBackingGeneration() const override {
		const auto handle = m_resource->Get().GetHandle();
		return (uint64_t{handle.generation} << 32) | handle.index;
	}
	BackingAllocationSnapshot CaptureBackingAllocation(bool retain = true) override;
	std::recursive_mutex* BackingMutex() noexcept override { return &m_backingMutex; }
	rhi::BarrierBatch GetEnhancedBarrierGroup(RangeSpec,
		rhi::ResourceAccessType, rhi::ResourceAccessType,
		rhi::ResourceLayout, rhi::ResourceLayout,
		rhi::ResourceSyncState, rhi::ResourceSyncState) override;
	SymbolicTracker* GetStateTracker() override { return &m_stateTracker; }
	bool TryGetBufferByteSize(uint64_t& out) const override { out = m_byteSize; return true; }
	uint64_t GetByteSize() const noexcept { return m_byteSize; }
	// The views it was imported with (CreateShared, RefreshShared).
	const ViewRequirements& GetViews() const noexcept { return m_views; }

protected:
	BackingViews CaptureBackingViews() override { return {CaptureBindlessViews(), CaptureDescriptorOwnership()}; }
	bool KeepsBackingVersion() const noexcept override { return false; }

private:
	ExternalBufferResource(rhi::ResourcePtr resource, uint64_t byteSize, ViewRequirements views);
	std::recursive_mutex m_backingMutex;
	std::shared_ptr<rhi::ResourcePtr> m_resource;  // shared with the versions that name it
	uint64_t m_byteSize{};
	ViewRequirements m_views{};
	rhi::BufferBarrier m_barrier{};
	SymbolicTracker m_stateTracker{};
};

} // namespace org
