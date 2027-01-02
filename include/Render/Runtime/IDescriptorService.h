#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/DescriptorServiceTypes.h"
#include "Render/Runtime/NullViews.h"
#include "Render/OwnedDescriptorBinding.h"
#include "Render/Runtime/ResourceCleanupQueue.h"

namespace org { class GloballyIndexedResource; }

namespace org::runtime {

class IDescriptorService {
public:
    virtual ~IDescriptorService() = default;

    // Unique in the process: a service made later at a destroyed one's address has another.
    uint64_t InstanceId() const noexcept { return m_instanceId; }

    virtual void Initialize() = 0;
    virtual void Cleanup() = 0;

    virtual void AssignDescriptorSlots(
        GloballyIndexedResource& target,
        rhi::Resource& apiResource,
        const DescriptorViewRequirements& req) = 0;

    virtual void ReserveDescriptorSlots(
        GloballyIndexedResource& target,
        const DescriptorViewRequirements& req) = 0;

    virtual void UpdateDescriptorContents(
        GloballyIndexedResource& target,
        rhi::Resource& apiResource,
        const DescriptorViewRequirements& req) = 0;

    virtual rhi::DescriptorHeap GetSRVDescriptorHeap() const = 0;
    virtual rhi::DescriptorHeap GetSamplerDescriptorHeap() const = 0;
	virtual rhi::DescriptorHeap GetRTVDescriptorHeap() const = 0;
	virtual rhi::DescriptorHeap GetDSVDescriptorHeap() const = 0;
	virtual rhi::DescriptorHeap GetNonShaderVisibleDescriptorHeap() const = 0;
	// Extension-owned exact views still allocate from ORG's global arenas and
	// retire against ORG's queue-fence snapshot.
	virtual rhi::DescriptorSlot AllocateDescriptorSlot(rhi::DescriptorHeapType type, bool shaderVisible) = 0;
	/**
	 * @brief Allocates `count` contiguous slots in the heap AllocateDescriptorSlot uses, in slot order.
	 *
	 * For views one descriptor table covers. Each slot is retired on its own (RetireDescriptorSlot or
	 * RetireDescriptorSlotWithOwner). Empty when the service cannot allocate ranges.
	 */
	virtual std::vector<rhi::DescriptorSlot> AllocateDescriptorSlotRange(rhi::DescriptorHeapType, bool /*shaderVisible*/, uint32_t /*count*/) {
		return {};
	}
	/**
	 * @brief DescriptorHeap::WakeWhenFreed for the heap of the shader resource views. False, with `wake` not kept, when it has a free slot, or
	 * when the service cannot tell.
	 */
	virtual bool WakeWhenSlotFreed(std::function<void()> /*wake*/) { return false; }
	virtual void RetireDescriptorSlot(rhi::DescriptorSlot slot) = 0;
	// Retire an extension-owned view and its backing at the same GPU completion
	// point as its descriptor. Outstanding CPU descriptor leases also retain the
	// owner; its final release runs outside descriptor locks.
	virtual void RetireDescriptorSlotWithOwner(rhi::DescriptorSlot slot, std::shared_ptr<const void> owner) = 0;
    virtual UINT CreateIndexedSampler(const rhi::SamplerDesc& samplerDesc) = 0;
    // New owned path. Compatibility services may reject it without changing
    // their existing raw-slot behavior. The host supplies real device ownership.
    virtual OwnedDescriptorBinding CreateOwnedShaderResourceView(std::shared_ptr<const void>,
        rhi::Resource, std::shared_ptr<const void>, const rhi::SrvDesc&) { return {}; }
    virtual OwnedDescriptorBinding CreateOwnedSampler(std::shared_ptr<const void>, const rhi::SamplerDesc&) { return {}; }
    // The one sampler of a description, made on first use and kept while the service lives: equal descriptions give the same
    // descriptor. Any thread; a lookup takes no lock. Empty when it cannot be made, which the next call tries again.
    virtual OwnedDescriptorBinding SharedSampler(std::shared_ptr<const void> /*deviceOwner*/, const rhi::SamplerDesc&) { return {}; }
    // A null descriptor of `kind` (NullSrvDesc): shaders that read it get zeros. Each call makes a new descriptor, so keep
    // the binding. Empty when the service has no owned views, or when the device cannot make null descriptors (Vulkan
    // without VK_EXT_robustness2's nullDescriptor).
    virtual OwnedDescriptorBinding Null(std::shared_ptr<const void> deviceOwner, NullViewKind kind) {
        return CreateOwnedShaderResourceView(std::move(deviceOwner), {}, {}, NullSrvDesc(kind));
    }
    virtual std::shared_ptr<ResourceCleanupQueue> GetResourceCleanupQueue() const { return {}; }

private:
    static uint64_t NextInstanceId() noexcept {
        static std::atomic<uint64_t> last{ 0 };
        return last.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    const uint64_t m_instanceId = NextInstanceId();
};

std::shared_ptr<IDescriptorService> CreateDefaultDescriptorService();

} // namespace org::runtime
