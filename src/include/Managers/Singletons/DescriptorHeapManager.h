#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include <rhi.h>

#include "Render/DescriptorHeap.h"
#include "Render/Runtime/ResourceCleanupQueue.h"
#include "Render/Runtime/SubmissionFrontier.h"
#include "Render/QueueKind.h"
#include "Render/Runtime/DescriptorServiceTypes.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Render/Runtime/ResourceCleanupQueue.h"


namespace org {

class GloballyIndexedResource;
class Resource;

class DescriptorHeapManager {
public:
	using ViewRequirements = org::runtime::DescriptorViewRequirements;

	static DescriptorHeapManager& GetInstance() {
		static DescriptorHeapManager instance;
		return instance;
	}

	void Initialize();
	void RegisterBackend(BackendInstanceId backendInstance, rhi::Device device);
	void Cleanup();
    std::shared_ptr<runtime::ResourceCleanupQueue> GetResourceCleanupQueue() const { return m_resourceCleanup; }
    uint64_t DeviceGeneration() const noexcept { return m_deviceGeneration; }

	void AssignDescriptorSlots(
		GloballyIndexedResource& target,
		rhi::Resource& apiResource,
		const ViewRequirements& req);

	void ReserveDescriptorSlots(
		GloballyIndexedResource& target,
		const ViewRequirements& req);

	void UpdateDescriptorContents(
		GloballyIndexedResource& target,
		rhi::Resource& apiResource,
		const ViewRequirements& req,
		BackendInstanceId backendInstance = BackendInstanceId::Primary);

	void RetireDescriptorSlots(std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots);
	void RetireResource(std::shared_ptr<Resource> resource);
	void RetireBufferBacking(std::unique_ptr<GpuBufferBacking> backing);
	// Relocation (relocation::Service) and refreshed imports: keeps the old backing of a moved resource until every queue reaches the
	// frontier taken now, behind the assignment gate. Call it after the relocation batch was submitted, so the frontier covers its copy.
	void RetireRelocated(std::shared_ptr<const void> retired);
    void RetireExecutionLease(std::shared_ptr<const void> lease);
	struct QueueFenceSnapshotPoint {
		rhi::Timeline timeline;
		uint64_t value = 0;
	};
    void RetireExecutionLease(std::shared_ptr<const void> lease,
        std::vector<QueueFenceSnapshotPoint> completion);
	struct DeferredReleaseStats {
		uint64_t releaseCount = 0;
		uint64_t descriptorSlotCount = 0;
		uint64_t bufferBackingCount = 0;
		uint64_t resourceCount = 0;
		uint64_t relocatedBackingCount = 0;
		uint64_t blockedReleaseCount = 0;
		uint64_t invalidTimelineCount = 0;
		uint64_t deviceErrorTimelineCount = 0;
		uint64_t incompleteTimelineCount = 0;
		uint64_t oldestSerial = 0;  // the oldest waiting release's serial, 0 with none: one that stays the oldest is stuck
		std::vector<uint64_t> resourceIDs;
	};
	// Installs the runtime's frontier, which every release waits for. PublishQueueFenceSnapshot adds more points for work
	// submitted outside the runtime's queues. The frontier is called under the descriptor mutation lock.
	// gate tells when a frontier is complete: a release made while an assignment scope is open (values handed out but not yet
	// published, a submission still queued on a host's submission thread) takes the frontier at the first processing after
	// every scope open at it has closed (runtime::AssignmentGate). Without a gate, the frontier always is complete.
	void SetFrontier(std::function<runtime::SubmissionFrontier()> frontier, runtime::PointReached reached,
		runtime::AssignmentGate gate = {});
	void PublishQueueFenceSnapshot(std::vector<QueueFenceSnapshotPoint> fenceSnapshot);
	std::vector<QueueFenceSnapshotPoint> GetQueueFenceSnapshot() const;
	void ProcessDeferredReleases(uint32_t frameIndex);
	// ProcessDeferredReleases, with the released objects handed back instead of destroyed: their destruction can free driver
	// objects, which the caller may want on another thread. The descriptor slots are released here. Null when none is ready.
	std::shared_ptr<void> ProcessDeferredReleasesElsewhere();
	DeferredReleaseStats GetDeferredReleaseStats();
	// The caller must have waited for the device to become idle. Releases every
	// pending object and forgets queue-fence snapshots before their owning queue
	// registry destroys and recreates its timelines. Returns how many releases it processed.
	uint64_t DrainDeferredReleasesAfterDeviceIdle();

	rhi::DescriptorHeap GetSRVDescriptorHeap(BackendInstanceId backendInstance = BackendInstanceId::Primary) const;
	rhi::DescriptorHeap GetSamplerDescriptorHeap(BackendInstanceId backendInstance = BackendInstanceId::Primary) const;
	rhi::DescriptorHeap GetRTVDescriptorHeap(BackendInstanceId backendInstance = BackendInstanceId::Primary) const;
	rhi::DescriptorHeap GetDSVDescriptorHeap(BackendInstanceId backendInstance = BackendInstanceId::Primary) const;
	rhi::DescriptorHeap GetNonShaderVisibleDescriptorHeap(BackendInstanceId backendInstance = BackendInstanceId::Primary) const;
	rhi::DescriptorSlot ResolveDescriptorSlot(BackendInstanceId backendInstance, rhi::DescriptorHeapType type,
		bool shaderVisible, uint32_t logicalIndex) const;
	// Translates a slot in a primary heap to the same logical slot in another backend instance's heap of the same kind.
	// This works because descriptor indices are shared across devices. Returns the slot unchanged for the primary
	// instance, or when the slot is in no primary heap.
	rhi::DescriptorSlot TranslateDescriptorSlot(rhi::DescriptorSlot slot, BackendInstanceId backendInstance) const;
	UINT CreateIndexedSampler(const rhi::SamplerDesc& samplerDesc);
	rhi::DescriptorSlot AllocateDescriptorSlot(rhi::DescriptorHeapType type, bool shaderVisible);
	/**
	 * @brief Allocates `count` contiguous slots in the heap AllocateDescriptorSlot would use (DescriptorHeap::AllocateDescriptorRange).
	 *
	 * Each slot is retired on its own (RetireDescriptorSlot). Returned in slot order.
	 */
	std::vector<rhi::DescriptorSlot> AllocateDescriptorRange(rhi::DescriptorHeapType type, bool shaderVisible, uint32_t count);
	void RetireDescriptorSlot(rhi::DescriptorSlot slot);
	void RetireDescriptorSlotWithOwner(rhi::DescriptorSlot slot, std::shared_ptr<const void> owner);

	const std::shared_ptr<DescriptorHeap>& GetCBVSRVUAVHeap() const { return m_cbvSrvUavHeap; }
	const std::shared_ptr<DescriptorHeap>& GetSamplerHeap() const { return m_samplerHeap; }
	const std::shared_ptr<DescriptorHeap>& GetRTVHeap() const { return m_rtvHeap; }
	const std::shared_ptr<DescriptorHeap>& GetDSVHeap() const { return m_dsvHeap; }
	const std::shared_ptr<DescriptorHeap>& GetNonShaderVisibleHeap() const { return m_nonShaderVisibleHeap; }

private:
	// The heap AllocateDescriptorSlot and AllocateDescriptorRange take slots from. Caller holds m_descriptorMutationMutex.
	std::shared_ptr<DescriptorHeap> AllocationHeap(rhi::DescriptorHeapType type, bool shaderVisible) const;
	DescriptorHeapManager() = default;
    std::shared_ptr<runtime::ResourceCleanupQueue> m_resourceCleanup;
    uint64_t m_deviceGeneration = 0;

	void ReserveDescriptorSlotsUnlocked(
		GloballyIndexedResource& target,
		const ViewRequirements& req);

	void UpdateDescriptorContentsUnlocked(
		GloballyIndexedResource& target,
		rhi::Resource& apiResource,
		const ViewRequirements& req,
		BackendInstanceId backendInstance);

	struct BackendHeaps {
		rhi::Device device{};
		std::shared_ptr<DescriptorHeap> cbvSrvUav;
		std::shared_ptr<DescriptorHeap> sampler;
		std::shared_ptr<DescriptorHeap> rtv;
		std::shared_ptr<DescriptorHeap> dsv;
		std::shared_ptr<DescriptorHeap> nonShaderVisible;
	};
	BackendHeaps* FindBackendHeaps(BackendInstanceId backendInstance);
	const BackendHeaps* FindBackendHeaps(BackendInstanceId backendInstance) const;

	std::shared_ptr<DescriptorHeap> m_cbvSrvUavHeap;
	std::shared_ptr<DescriptorHeap> m_samplerHeap;
	std::shared_ptr<DescriptorHeap> m_rtvHeap;
	std::shared_ptr<DescriptorHeap> m_dsvHeap;
	std::shared_ptr<DescriptorHeap> m_nonShaderVisibleHeap;
	std::unordered_map<uint8_t, BackendHeaps> m_backendHeaps;
	// Logical sampler indices are part of shader ABI. Retain recipes so a
	// backend registered after renderer startup receives identical contents.
	std::unordered_map<UINT, rhi::SamplerDesc> m_indexedSamplerDescriptions;
	struct DeferredRelease {
		std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> descriptorSlots;
		std::shared_ptr<const void> descriptorOwner;
		std::vector<std::unique_ptr<GpuBufferBacking>> bufferBackings;
		std::vector<std::shared_ptr<Resource>> resources;
        std::vector<std::shared_ptr<const void>> executionLeases;
		std::vector<std::shared_ptr<const void>> relocatedBackings;
		std::vector<QueueFenceSnapshotPoint> requiredFences;
		bool open = false;  // made while an assignment scope was open: requiredFences is not taken yet
		uint64_t mark = 0;  // the gate's mark when made, for an open one
		uint64_t serial = NextReleaseSerial();
	};
	static uint64_t NextReleaseSerial() noexcept {
		static std::atomic<uint64_t> serial{0};
		return serial.fetch_add(1, std::memory_order_relaxed) + 1;
	}
	std::vector<DeferredRelease> m_deferredReleases;
	std::unordered_set<const Resource*> m_deferredResourcePointers;
	std::vector<QueueFenceSnapshotPoint> m_latestQueueFenceSnapshot;
	std::function<runtime::SubmissionFrontier()> m_frontier;
	runtime::PointReached m_reached;
	runtime::AssignmentGate m_gate;
	std::vector<QueueFenceSnapshotPoint> ReleaseFencesUnlocked() const;
	// Takes the release's frontier now, or leaves it open while the frontier is not settled. With the lock held.
	void CaptureFencesUnlocked(DeferredRelease& release) const;
	mutable std::mutex m_descriptorMutationMutex;
};


} // namespace org
