#include "Resources/GPUBacking/GpuBufferBacking.h"

#include <rhi_helpers.h>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>

#include "Managers/Singletons/DeviceManager.h"
#include <BasicTelemetry/Tracy.h>
#include "Managers/Singletons/DeletionManager.h"
#include "Resources/MemoryStatisticsComponents.h"
#include "Resources/OutOfMemory.h"
#include "Resources/RelocationRecord.h"


namespace org {

GpuBufferBacking::GpuBufferBacking(
	const rhi::ContentLifetime lifetime,
	const rhi::HeapType accessType,
	const uint64_t bufferSize,
	uint64_t owningResourceID,
	const bool unorderedAccess,
    const char* name,
    const BufferAliasPlacement* aliasPlacement,
    const bool shared,
    const rhi::ResourceFlags extraFlags,
    const MemoryGroup group,
    const bool compaction,
    const bool ownMemory) {
    m_accessType = accessType;
    if (aliasPlacement && !aliasPlacement->heap) throw std::invalid_argument("Missing alias heap owner");

    rhi::ResourceDesc desc = rhi::helpers::ResourceDesc::Buffer(lifetime, bufferSize);
    // Buffers are often used from more than one queue, for example by frame
    // uploads, copy-queue streaming and readbacks. They carry no compression
    // metadata that concurrent sharing could cost. So every graph buffer is
    // concurrent, and buffers need no Vulkan queue-family ownership transfers.
    // D3D12 ignores the flag.
    desc.queueSharing = rhi::QueueSharing::Concurrent;
    if (unorderedAccess) {
        desc.resourceFlags |= rhi::ResourceFlags::RF_AllowUnorderedAccess;
    }
    desc.resourceFlags |= extraFlags;
    desc.heapType = accessType;
	if (shared) {
		desc.heapFlags = rhi::HeapFlags::Shared;
	}
    auto device = DeviceManager::GetInstance().GetDevice();

    rhi::ResourceAllocationInfo allocInfo;
    if (rhi::Failed(device.GetResourceAllocationInfo(&desc, 1, &allocInfo)))
        throw std::runtime_error(std::string("The device gives no size for buffer '") + (name ? name : "(unnamed)") + "'");

    AllocationTrackDesc trackDesc(owningResourceID);
    EntityComponentBundle allocationBundle;
    if (name != nullptr) {
        allocationBundle.Set<MemoryStatisticsComponents::ResourceName>({ name });
    }

    allocationBundle
        .Set<MemoryStatisticsComponents::MemSizeBytes>({ allocInfo.sizeInBytes })
        .Set<MemoryStatisticsComponents::ResourceType>({ rhi::ResourceType::Buffer })
        .Set<MemoryStatisticsComponents::HeapKind>({ accessType })
        .Set<MemoryStatisticsComponents::ResourceID>({ owningResourceID });
    if (aliasPlacement && aliasPlacement->poolID.has_value()) {
        allocationBundle.Set<MemoryStatisticsComponents::AliasingPool>({ aliasPlacement->poolID });
    }
    if (aliasPlacement) {
        allocationBundle.Set<MemoryStatisticsComponents::PlacedInAliasPool>({ aliasPlacement->poolID.value_or(0) });
    }
    trackDesc.attach = allocationBundle;

    if (aliasPlacement) {
		m_aliasHeap = aliasPlacement->heap;
		m_aliasPoolID = aliasPlacement->poolID.value_or(0);
		m_aliasOffset = aliasPlacement->offset;
		m_aliasSize = allocInfo.sizeInBytes;
        const auto result = DeviceManager::GetInstance().CreateAliasingResourceTracked(
            aliasPlacement->heap->Allocation(),
            aliasPlacement->offset,
            desc,
            0,
            nullptr,
            m_bufferAllocation,
            trackDesc);
        if (!rhi::IsOk(result)) {
            throw std::runtime_error("Failed to create aliased buffer resource backing");
        }
        m_bufferAllocation.RetainLifetimeOwner(aliasPlacement->heap);
    }
    else {
        rhi::ma::AllocationDesc allocationDesc;
        allocationDesc.heapType = accessType;
        // A group of its own: the group's pool, and an owner label that names the group in the allocator's owner report. A buffer
        // larger than the pool's blocks takes the allocator's own blocks; its owner still pins it by its group.
        std::string groupOwner;
        if (group != MemoryGroup::Default && !shared && DeviceManager::MemoryGroupTakes(group, bufferSize)) {
            if (auto* pool = DeviceManager::GetInstance().MemoryGroupPool(group, accessType)) {
                allocationDesc.customPool = pool;
                const char* scope = rhi::ma::CurrentAllocationOwner();
                groupOwner = scope && scope[0] ? std::string(scope) + " [" + MemoryGroupName(group) + "]"
                                               : std::string("[") + MemoryGroupName(group) + "]";
                allocationDesc.owner = groupOwner.c_str();
            }
        }
		if (shared) {
			// D3D12 can only create a cross-process/API handle for committed resources
			// (or heaps), not for an individual placed resource. D3D11 needs a resource
			// handle, so shared graph buffers must not come from the allocator's pools.
			allocationDesc.flags |= rhi::ma::AllocationFlagCommitted;
			allocationDesc.extraHeapFlags = rhi::HeapFlags::Shared;
		}
        if (ownMemory) allocationDesc.flags |= rhi::ma::AllocationFlagCommitted;
        if (compaction) allocationDesc.flags |= rhi::ma::AllocationFlagCompaction;
        BT_ZONE_SCOPE("GpuBufferBacking::CreateResource");
        BT_ZONE_VALUE(static_cast<int64_t>(bufferSize));
        if (allocationDesc.customPool) {
            trackDesc.attach.Set<MemoryStatisticsComponents::AllocationGroup>({ group });
        }
        auto result = DeviceManager::GetInstance().CreateResourceTracked(
            allocationDesc,
            desc,
            0,
            nullptr,
            m_bufferAllocation,
            trackDesc);
        if (!rhi::IsOk(result) && compaction) throw relocation::NoRoom("no hole for the buffer");
        if (!rhi::IsOk(result) && allocationDesc.customPool) {
            // The group's pool refused it (a heap the device lacks, or no memory for a new block). The allocator's own blocks
            // take it, as a Default allocation.
            spdlog::warn("GpuBufferBacking: the {} pool refused a {}-byte buffer ({}); it goes to the shared blocks", MemoryGroupName(group),
                bufferSize, rhi::ResultName(result));
            allocationDesc.customPool = nullptr;
            allocationDesc.owner = nullptr;
            trackDesc.attach.Set<MemoryStatisticsComponents::AllocationGroup>({ MemoryGroup::Default });
            result = DeviceManager::GetInstance().CreateResourceTracked(allocationDesc, desc, 0, nullptr, m_bufferAllocation, trackDesc);
        } else if (allocationDesc.customPool) {
            m_memoryGroup = group;
        }
        if (!rhi::IsOk(result)) {
            const auto what = std::string("Failed to create committed buffer resource backing '") + (name ? name : "") + "' (" +
                std::to_string(bufferSize) + " bytes, heap " + std::to_string(static_cast<int>(accessType)) +
                (unorderedAccess ? ", unordered access" : "") + "): " + rhi::ResultName(result);
            if (result == rhi::Result::OutOfMemory) throw OutOfMemory(what);
            throw std::runtime_error(what);
        }
    }

    m_size = bufferSize;

    RegisterLiveAlloc();
    UpdateLiveAllocName(name);
}

std::unique_ptr<GpuBufferBacking> GpuBufferBacking::CreateReserved(rhi::ContentLifetime lifetime, uint64_t bufferSize, uint64_t owningResourceID,
    bool unorderedAccess, rhi::ResourceFlags extraFlags, std::shared_ptr<const void> heaps) {
    std::unique_ptr<GpuBufferBacking> backing(new GpuBufferBacking());
    backing->m_accessType = rhi::HeapType::DeviceLocal;
    rhi::ResourceDesc desc = rhi::helpers::ResourceDesc::Buffer(lifetime, bufferSize);
    desc.queueSharing = rhi::QueueSharing::Concurrent;
    desc.resourceFlags |= extraFlags;
    if (unorderedAccess) desc.resourceFlags |= rhi::ResourceFlags::RF_AllowUnorderedAccess;
    desc.heapType = rhi::HeapType::DeviceLocal;
    AllocationTrackDesc trackDesc(owningResourceID);
    // No bytes yet: BufferBase::NoteHeldBytes says when that changes.
    trackDesc.attach.Set<MemoryStatisticsComponents::ResourceType>({ rhi::ResourceType::Buffer })
        .Set<MemoryStatisticsComponents::HeapKind>({ rhi::HeapType::DeviceLocal })
        .Set<MemoryStatisticsComponents::ResourceID>({ owningResourceID });
    const auto result = DeviceManager::GetInstance().CreateReservedBufferTracked(desc, backing->m_bufferAllocation, trackDesc);
    if (!rhi::IsOk(result)) throw std::runtime_error(std::string("Failed to create a reserved buffer (") + std::to_string(bufferSize) + " bytes): " + rhi::ResultName(result));
    backing->m_bufferAllocation.RetainLifetimeOwner(std::move(heaps));
    backing->m_size = bufferSize;
    backing->RegisterLiveAlloc();
    return backing;
}

GpuBufferBacking::~GpuBufferBacking() {
    auto name = UnregisterLiveAlloc();
    if (m_bufferAllocation) {
        DeletionManager::GetInstance().MarkForDelete(std::move(m_bufferAllocation), std::move(name));
    }
}

void GpuBufferBacking::SetName(const char* name)
{
	m_bufferAllocation.ApplyComponentBundle(EntityComponentBundle().Set<MemoryStatisticsComponents::ResourceName>({ name }));
	m_bufferAllocation.GetResource().SetName(name);
	m_nameHash = std::hash<std::string_view>{}(name);
    UpdateLiveAllocName(name);
}

rhi::BarrierBatch GpuBufferBacking::GetEnhancedBarrierGroup(RangeSpec range, rhi::ResourceAccessType prevAccessType, rhi::ResourceAccessType newAccessType, rhi::ResourceLayout prevLayout, rhi::ResourceLayout newLayout, rhi::ResourceSyncState prevSyncState, rhi::ResourceSyncState newSyncState) {

	rhi::BarrierBatch batch = {};
	thread_local rhi::BufferBarrier barrier{};
	barrier = rhi::BufferBarrier{
	   .buffer = GetAPIResource().GetHandle(),
	   .offset = 0,
	   .size = UINT64_MAX,
	   .beforeSync = prevSyncState,
	   .afterSync = newSyncState,
	   .beforeAccess = prevAccessType,
	   .afterAccess = newAccessType
	};
	batch.buffers = { &barrier };

	return batch;
}

std::mutex& GpuBufferBacking::LiveAllocMutex() {
	static auto* mutex = new std::mutex();
	return *mutex;
}

std::unordered_map<const GpuBufferBacking*, GpuBufferBacking::LiveAllocInfo>& GpuBufferBacking::LiveAllocs() {
	static auto* liveAllocs = new std::unordered_map<const GpuBufferBacking*, LiveAllocInfo>();
	return *liveAllocs;
}

void GpuBufferBacking::RegisterLiveAlloc() {
    auto& liveAllocs = LiveAllocs();
    std::scoped_lock lock(LiveAllocMutex());
    LiveAllocInfo info{};
    info.size = m_size;
    //info.uav = m_bufferAllocation.GetResource().IsValid() && m_bufferAllocation.GetResource().GetDesc().resourceFlags & rhi::ResourceFlags::RF_AllowUnorderedAccess;
    liveAllocs[this] = info;
}

std::string GpuBufferBacking::UnregisterLiveAlloc() {
    auto& liveAllocs = LiveAllocs();
    std::scoped_lock lock(LiveAllocMutex());
    std::string name;
    if (auto it = liveAllocs.find(this); it != liveAllocs.end()) {
        name = std::move(it->second.name);
        liveAllocs.erase(it);
    }
    return name;
}

void GpuBufferBacking::UpdateLiveAllocName(const char* name) {
    auto& liveAllocs = LiveAllocs();
    std::scoped_lock lock(LiveAllocMutex());
    auto it = liveAllocs.find(this);
    if (it != liveAllocs.end()) {
        it->second.name = name ? name : "";
    }
}

unsigned int GpuBufferBacking::DumpLiveBuffers() {
    auto& liveAllocs = LiveAllocs();
    std::scoped_lock lock(LiveAllocMutex());
    for (const auto& [ptr, info] : liveAllocs) {
        spdlog::warn("Live buffer still tracked: size={} bytes, name='{}'", info.size, info.name);
    }
	return static_cast<unsigned int>(liveAllocs.size());
}


} // namespace org
