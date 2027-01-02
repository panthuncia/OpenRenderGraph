#include "Managers/Singletons/DeviceManager.h"

#include <cstdlib>

#include <spdlog/spdlog.h>
#include <flecs.h>
#include <rhi_interop_dx12.h>
#include <rhi_memcheck.h>

#include "Resources/MemoryStatisticsComponents.h"
#include "Managers/Singletons/ECSManager.h"
#include "Resources/ResourceIdentifier.h"
#include "Utilities/ORGUtilities.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Resources/GPUBacking/GPUTextureBacking.h"
#include "OpenRenderGraph/DeviceMemory.h"
#include "OpenRenderGraph/GpuLedger.h"
#include "Render/Runtime/OpenRenderGraphSettings.h"


namespace org {

namespace {

// The class a resource allocation starts with, when the caller names none:
// - memory the CPU maps (upload, readback, ReBAR) never moves,
// - shared resources never move: another API or process holds them,
// - any other device-local resource is Written until its owner says it is sealed (BackedResource::SetRelocationClass).
relocation::Class DefaultResourceClass(const rhi::ma::AllocationDesc& allocDesc, const rhi::ResourceDesc& resourceDesc) noexcept {
    if (allocDesc.heapType != rhi::HeapType::DeviceLocal) return relocation::Class::Pinned;
    const auto shared = static_cast<uint32_t>(rhi::HeapFlags::Shared) | static_cast<uint32_t>(rhi::HeapFlags::SharedCrossAdapter);
    if ((static_cast<uint32_t>(allocDesc.extraHeapFlags) & shared) != 0u) return relocation::Class::Pinned;
    if ((static_cast<uint32_t>(resourceDesc.heapFlags) & shared) != 0u) return relocation::Class::Pinned;
    return relocation::Class::Written;
}

void AttachRecord(TrackedHandle& handle, relocation::Class cls, uint64_t resourceID, bool buffer = false) {
    auto* allocation = handle.GetAllocation();
    if (!allocation) return;
    handle.AttachRelocationRecord(std::make_unique<relocation::RelocationRecord>(cls, resourceID, allocation->GetSize(), buffer));
}

// A move that finds no hole is not a refusal: it takes no new memory.
bool MayRelieve(const rhi::ma::AllocationDesc& allocDesc) noexcept {
    return (allocDesc.flags & (rhi::ma::AllocationFlagCompaction | rhi::ma::AllocationFlagNeverAllocate)) == 0;
}

} // namespace

rhi::Result DeviceManager::CreateResourceTracked(
    const rhi::ma::AllocationDesc& allocDesc,
    const rhi::ResourceDesc& resourceDesc,
    UINT32 numCastableFormats,
    const rhi::Format* pCastableFormats,
    TrackedHandle& outAllocation,
    std::optional<AllocationTrackDesc> trackDesc) const noexcept
{
    rhi::ma::AllocationPtr alloc;
    const auto create = [&] {
        std::scoped_lock lock(m_resourceCreationMutex);
        return m_allocator->CreateResource(
            &allocDesc,
            &resourceDesc,
            numCastableFormats,
            pCastableFormats,
            alloc);
    };
    const auto result = MayRelieve(allocDesc) ? memory::WithRelief(create) : create();

    // Nothing to track. A move that finds no hole ends here often, off the owner thread.
    if (!rhi::IsOk(result)) {
        outAllocation = {};
        return result;
    }

    std::scoped_lock lock(m_resourceCreationMutex);
    // Create or reuse entity
    AllocationTrackDesc track(-1);
    if (trackDesc.has_value()) {
        track = trackDesc.value();
    }

    TrackedEntityToken tok;
    if (s_trackingHooks.createTrackingToken) {
        tok = s_trackingHooks.createTrackingToken(track.existing);
    }

    EntityComponentBundle baseBundle;
    baseBundle.Set<MemoryStatisticsComponents::ResourceID>({ track.globalResourceID });
	const uint64_t sizeBytes = 0;
    baseBundle.Set<MemoryStatisticsComponents::MemSizeBytes>({ sizeBytes });
    if (track.id) {
        baseBundle.Set<ResourceIdentifier>(track.id.value());
    }
    tok.ApplyAttachBundle(baseBundle);

    tok.ApplyAttachBundle(track.attach);

    outAllocation = TrackedHandle::FromAllocation(std::move(alloc), std::move(tok));
    // A resource ID of -1 (no owner) is stored as 0.
    const uint64_t owner = track.globalResourceID == static_cast<uint64_t>(-1) ? 0 : track.globalResourceID;
    AttachRecord(outAllocation, track.relocationClass.value_or(DefaultResourceClass(allocDesc, resourceDesc)), owner,
        resourceDesc.type == rhi::ResourceType::Buffer);
    return result;
}

rhi::Result DeviceManager::CreateAliasingResourceTracked(
    rhi::ma::Allocation& allocation,
    UINT64 allocationLocalOffset,
    const rhi::ResourceDesc& resourceDesc,
    UINT32 numCastableFormats,
    const rhi::Format* pCastableFormats,
    TrackedHandle& outResource,
    std::optional<AllocationTrackDesc> trackDesc) const noexcept
{
    std::scoped_lock lock(m_resourceCreationMutex);

    rhi::ResourcePtr res;
    const auto result = m_allocator->CreateAliasingResource(
        &allocation,
        allocationLocalOffset,
        &resourceDesc,
        numCastableFormats,
        pCastableFormats,
        res);

    AllocationTrackDesc track(-1);
    if (trackDesc.has_value()) {
        track = trackDesc.value();
    }

    TrackedEntityToken tok;
    if (s_trackingHooks.createTrackingToken) {
        tok = s_trackingHooks.createTrackingToken(track.existing);
    }

    EntityComponentBundle baseBundle;
	const uint64_t sizeBytes = 0;
    baseBundle.Set<MemoryStatisticsComponents::MemSizeBytes>({ sizeBytes });
    if (track.id) {
        baseBundle.Set<ResourceIdentifier>(track.id.value());
    }
    tok.ApplyAttachBundle(baseBundle);

    tok.ApplyAttachBundle(track.attach);

    outResource = TrackedHandle::FromResource(std::move(res), std::move(tok));
    return result;
}

rhi::Result DeviceManager::CreateReservedBufferTracked(const rhi::ResourceDesc& desc, TrackedHandle& out, const AllocationTrackDesc& track) const noexcept {
    std::scoped_lock lock(m_resourceCreationMutex);
    rhi::ResourcePtr resource;
    auto device = m_device.Get();
    const auto result = device.CreateReservedBuffer(desc, resource);
    if (!rhi::IsOk(result)) {
        out = {};
        return result;
    }
    TrackedEntityToken token;
    if (s_trackingHooks.createTrackingToken) token = s_trackingHooks.createTrackingToken(track.existing);
    token.ApplyAttachBundle(EntityComponentBundle().Set<MemoryStatisticsComponents::MemSizeBytes>({ uint64_t{ 0 } }));
    token.ApplyAttachBundle(track.attach);
    out = TrackedHandle::FromResource(std::move(resource), std::move(token));
    return result;
}

void DeviceManager::SetResidencyPriority(TrackedHandle& allocation, rhi::ResidencyPriority priority) const noexcept {
    if (!m_device) return;
    rhi::HeapHandle heap{};
    if (auto* placed = allocation.GetAllocation()) heap = placed->GetHeap();
    if (heap.valid()) {
        rhi::PageableRef pageable(heap);
        (void)m_device.Get().SetResidencyPriority(rhi::Span<rhi::PageableRef>{ &pageable, 1u }, priority);
        return;
    }
    auto& resource = allocation.GetResource();
    if (!resource) return;
    rhi::PageableRef pageable(resource.GetHandle());
    (void)m_device.Get().SetResidencyPriority(rhi::Span<rhi::PageableRef>{ &pageable, 1u }, priority);
}

namespace {

// The heap types a memory group gets a pool for: the allocator's standard heaps for PerFrame, the host-visible ones for Mapped and MappedLarge.
// StaticTextures, EngineTextures and PinnedBuffers are video memory only. Others keep the allocator's own blocks.
const char* GroupPoolName(MemoryGroup group, rhi::HeapType heapType) noexcept {
    if (group == MemoryGroup::PerFrame) {
        switch (heapType) {
        case rhi::HeapType::DeviceLocal: return "ORG PerFrame (DeviceLocal)";
        case rhi::HeapType::Upload: return "ORG PerFrame (Upload)";
        case rhi::HeapType::Readback: return "ORG PerFrame (Readback)";
        case rhi::HeapType::GPUUpload: return "ORG PerFrame (GPUUpload)";
        default: return nullptr;
        }
    }
    if (group == MemoryGroup::Mapped) {
        switch (heapType) {
        case rhi::HeapType::Upload: return "ORG Mapped (Upload)";
        case rhi::HeapType::Readback: return "ORG Mapped (Readback)";
        case rhi::HeapType::GPUUpload: return "ORG Mapped (GPUUpload)";
        default: return nullptr;
        }
    }
    if (group == MemoryGroup::MappedLarge) {
        switch (heapType) {
        case rhi::HeapType::Upload: return "ORG MappedLarge (Upload)";
        case rhi::HeapType::Readback: return "ORG MappedLarge (Readback)";
        case rhi::HeapType::GPUUpload: return "ORG MappedLarge (GPUUpload)";
        default: return nullptr;
        }
    }
    if (group == MemoryGroup::StaticTextures) return heapType == rhi::HeapType::DeviceLocal ? "ORG StaticTextures (DeviceLocal)" : nullptr;
    if (group == MemoryGroup::EngineTextures) return heapType == rhi::HeapType::DeviceLocal ? "ORG EngineTextures (DeviceLocal)" : nullptr;
    if (group == MemoryGroup::PinnedBuffers) return heapType == rhi::HeapType::DeviceLocal ? "ORG PinnedBuffers (DeviceLocal)" : nullptr;
    return nullptr;
}

// The group's row in the pool arrays, or -1 for a group without pools.
int PoolRow(MemoryGroup group) noexcept {
    switch (group) {
    case MemoryGroup::PerFrame: return 0;
    case MemoryGroup::Mapped: return 1;
    case MemoryGroup::MappedLarge: return 2;
    case MemoryGroup::StaticTextures: return 3;
    case MemoryGroup::EngineTextures: return 4;
    case MemoryGroup::PinnedBuffers: return 5;
    default: return -1;
    }
}

} // namespace

rhi::ma::Pool* DeviceManager::MemoryGroupPool(MemoryGroup group, rhi::HeapType heapType) noexcept {
    const int row = PoolRow(group);
    const char* name = GroupPoolName(group, heapType);
    const auto index = static_cast<size_t>(heapType);
    if (row < 0 || !name || index >= kPoolHeapTypes) return nullptr;
    std::scoped_lock lock(m_poolMutex);
    if (!m_allocator) return nullptr;
    if (auto* pool = m_groupPools[row][index]) return pool;
    if (m_groupPoolFailed[row][index]) return nullptr;
    rhi::ma::PoolDesc desc{};
    desc.heapType = heapType;
    desc.blockSize = MemoryGroupBlockBytes(group);
    if (group == MemoryGroup::MappedLarge) desc.flags = rhi::ma::PoolFlagsAlwaysCommitted;
    // A range page's block is the page, so an empty one kept would be a page kept. The arena keeps the mapped chunks it reuses
    // itself, and an empty mapped block kept behind that holds memory nothing asks for.
    if (group == MemoryGroup::PinnedBuffers || group == MemoryGroup::Mapped) desc.keptEmptyBlocks = 0;
    // One kind of resource only, which D3D12 resource heap tier 1 needs and tier 2 allows.
    const bool textures = group == MemoryGroup::StaticTextures || group == MemoryGroup::EngineTextures;
    desc.heapFlags = textures ? rhi::HeapFlags::DenyBuffers | rhi::HeapFlags::DenyRtDsTextures :
                                rhi::HeapFlags::DenyRtDsTextures | rhi::HeapFlags::DenyNonRtDsTextures;
    desc.debugName = name;
    rhi::ma::Pool* pool = nullptr;
    const auto result = m_allocator->CreatePool(&desc, &pool);
    if (!rhi::IsOk(result) || !pool) {
        // Tried once. Its resources go to the allocator's own blocks.
        m_groupPoolFailed[row][index] = true;
        spdlog::warn("ORG memory: the pool '{}' could not be made ({}); its resources share the allocator's blocks", name, rhi::ResultName(result));
        return nullptr;
    }
    pool->SetName(name);
    m_groupPools[row][index] = pool;
    if (desc.blockSize) spdlog::info("ORG memory: pool '{}' made, {} MB blocks", name, desc.blockSize >> 20);
    else if (group == MemoryGroup::MappedLarge) spdlog::info("ORG memory: pool '{}' made, one allocation per buffer", name);
    else spdlog::info("ORG memory: pool '{}' made", name);
    return pool;
}

const rhi::ma::Pool* DeviceManager::CompactedPool() noexcept {
    std::scoped_lock lock(m_poolMutex);
    return m_groupPools[PoolRow(MemoryGroup::StaticTextures)][static_cast<size_t>(rhi::HeapType::DeviceLocal)];
}

bool DeviceManager::MemoryGroupStatistics(MemoryGroup group, rhi::HeapType heapType, rhi::ma::Statistics& out) noexcept {
    out = {};
    const int row = PoolRow(group);
    const auto index = static_cast<size_t>(heapType);
    if (row < 0 || index >= kPoolHeapTypes) return false;
    std::scoped_lock lock(m_poolMutex);
    auto* pool = m_groupPools[row][index];
    if (!pool) return false;
    pool->GetStatistics(&out);
    return true;
}

bool DeviceManager::MemoryGroupStatistics(MemoryGroup group, rhi::ma::Statistics& out) noexcept {
    out = {};
    const int row = PoolRow(group);
    if (row < 0) return false;
    std::scoped_lock lock(m_poolMutex);
    bool any = false;
    for (auto* pool : m_groupPools[row]) {
        if (!pool) continue;
        rhi::ma::Statistics stats{};
        pool->GetStatistics(&stats);
        out.blockCount += stats.blockCount;
        out.allocationCount += stats.allocationCount;
        out.blockBytes += stats.blockBytes;
        out.allocationBytes += stats.allocationBytes;
        any = true;
    }
    return any;
}

MemoryGroup DeviceManager::GroupOfPool(const rhi::ma::Pool* pool) noexcept {
    if (!pool) return MemoryGroup::Default;
    constexpr MemoryGroup kGroups[] = {MemoryGroup::PerFrame, MemoryGroup::Mapped, MemoryGroup::MappedLarge,
        MemoryGroup::StaticTextures, MemoryGroup::EngineTextures, MemoryGroup::PinnedBuffers};
    std::scoped_lock lock(m_poolMutex);
    for (const auto group : kGroups) {
        for (const auto* groupPool : m_groupPools[PoolRow(group)]) {
            if (groupPool == pool) return group;
        }
    }
    return MemoryGroup::Default;
}

void DeviceManager::ReleasePools() noexcept {
    std::scoped_lock lock(m_poolMutex);
    for (auto& row : m_groupPools) {
        for (auto*& pool : row) {
            if (pool) pool->ReleaseThis();
            pool = nullptr;
        }
    }
    m_groupPoolFailed = {};
}

rhi::Result DeviceManager::CreateResourceUntracked(
    const rhi::ma::AllocationDesc& allocDesc,
    const rhi::ResourceDesc& resourceDesc,
    rhi::ma::AllocationPtr& outAllocation) const noexcept
{
    const auto create = [&] {
        std::scoped_lock lock(m_resourceCreationMutex);
        return m_allocator ? m_allocator->CreateResource(&allocDesc, &resourceDesc, 0, nullptr, outAllocation) : rhi::Result::InvalidCall;
    };
    return MayRelieve(allocDesc) ? memory::WithRelief(create) : create();
}

rhi::Result DeviceManager::AllocateMemoryTracked(
    const rhi::ma::AllocationDesc& allocDesc,
    const rhi::ResourceAllocationInfo& allocationInfo,
    TrackedHandle& outAllocation,
    std::optional<AllocationTrackDesc> trackDesc) const noexcept
{
    rhi::ma::AllocationPtr alloc;
    const auto create = [&] {
        std::scoped_lock lock(m_resourceCreationMutex);
        return m_allocator->AllocateMemory(allocDesc, allocationInfo, alloc);
    };
    const auto result = MayRelieve(allocDesc) ? memory::WithRelief(create) : create();
    if (!rhi::IsOk(result)) {
        outAllocation = {};
        return result;
    }

    std::scoped_lock lock(m_resourceCreationMutex);
    AllocationTrackDesc track(-1);
    if (trackDesc.has_value()) {
        track = trackDesc.value();
    }

    TrackedEntityToken tok;
    if (s_trackingHooks.createTrackingToken) {
        tok = s_trackingHooks.createTrackingToken(track.existing);
    }

    EntityComponentBundle baseBundle;
    baseBundle.Set<MemoryStatisticsComponents::ResourceID>({ track.globalResourceID });
    baseBundle.Set<MemoryStatisticsComponents::MemSizeBytes>({ allocationInfo.sizeInBytes });
    if (track.id) {
        baseBundle.Set<ResourceIdentifier>(track.id.value());
    }
    tok.ApplyAttachBundle(baseBundle);

    tok.ApplyAttachBundle(track.attach);
    outAllocation = TrackedHandle::FromAllocation(std::move(alloc), std::move(tok));
    // Raw memory is an alias heap or a frame arena chunk. Placed resources live in it, so it never moves.
    if (rhi::IsOk(result)) {
        const uint64_t owner = track.globalResourceID == static_cast<uint64_t>(-1) ? 0 : track.globalResourceID;
        AttachRecord(outAllocation, track.relocationClass.value_or(relocation::Class::Pinned), owner);
    }
    return result;
}

void DeviceManager::Initialize(rhi::Device device) {
    if (!s_trackingHooks.createTrackingToken) {
        s_trackingHooks.createTrackingToken = [](flecs::entity existing) {
            if (auto token = TrackedEntityToken::CreateFromHooks(existing); token.world || token.id || token.deferredState) {
                return token;
            }

            // Never create the entity in the world directly. The world has one owner at a time (see ECSManager).
            return ECSManager::GetInstance().CreateTrackedToken(existing.id());
        };
    }

    if (m_allocator && m_device && m_device.Get().impl == device.impl) {
        m_graphicsQueue = m_device->GetQueue(rhi::QueueKind::Graphics);
        m_computeQueue = m_device->GetQueue(rhi::QueueKind::Compute);
        m_copyQueue = m_device->GetQueue(rhi::QueueKind::Copy);
        return;
    }

    if (m_allocator) {
        spdlog::warn("OpenRenderGraph DeviceManager was reinitialized with a different device before cleanup; cleaning up the previous allocator first.");
        Cleanup();
    }

    m_device = rhi::DevicePtr(device, nullptr, nullptr);
    m_graphicsQueue = m_device->GetQueue(rhi::QueueKind::Graphics);
    m_computeQueue = m_device->GetQueue(rhi::QueueKind::Compute);
    m_copyQueue = m_device->GetQueue(rhi::QueueKind::Copy);
    m_graphicsQueue.SetName("ORG Primary Graphics Queue");
    m_computeQueue.SetName("ORG Primary Compute Queue");
    m_copyQueue.SetName("ORG Primary Copy Queue");
    gpu_ledger::SelfTestIfAsked(m_device.Get());

    rhi::ma::AllocatorDesc desc;
    desc.device = m_device.Get();
    desc.preferredBlockSize = s_sharedBlockBytes;
    // Memory write validation pads every allocation in a block and is told where each one goes.
    if (const auto* memcheck = rhi::memcheck::Active()) {
        desc.guard.margin = memcheck->allocatorMargin;
        desc.guard.observer = memcheck->allocatorObserver;
    }
    rhi::ma::CreateAllocator(&desc, &m_allocator);
}

void DeviceManager::Cleanup() {
    if (!m_allocator) {
        m_graphicsQueue.Reset();
        m_computeQueue.Reset();
        m_copyQueue.Reset();
        m_device.Reset();
        return;
    }

    char* json = nullptr;
    m_allocator->BuildStatsString(&json, FALSE);
	spdlog::debug("Allocator Stats: {}", json);
    auto numLiveBuffers = GpuBufferBacking::DumpLiveBuffers();
    auto numLiveTextures = GpuTextureBacking::DumpLiveTextures();
    m_allocator->FreeStatsString(json);
    bool releaseAllocator = true;
    if (numLiveBuffers != 0) { // If buffers are alive, allocator cannot be released. The kernel will have to clean up.
        spdlog::error("DeviceManager Cleanup: {} live buffers were not destroyed before allocator cleanup! Allocator could not be freed.", numLiveBuffers);
		releaseAllocator = false;
    }
    if (numLiveTextures != 0) {
        spdlog::error("DeviceManager Cleanup: {} live textures were not destroyed before allocator cleanup! Allocator could not be freed.", numLiveTextures);
		releaseAllocator = false;
    }
    if (releaseAllocator){
        ReleasePools();
        m_allocator->ReleaseThis();
        m_allocator = nullptr;
    }

    m_graphicsQueue.Reset();
    m_computeQueue.Reset();
    m_copyQueue.Reset();
    if (m_device) {
        m_device.Reset();
    }
}

#if BASICRHI_ENABLE_D3D12
static std::string AutoBreadcrumbOpToString(D3D12_AUTO_BREADCRUMB_OP op) {
    switch (op) {
    case D3D12_AUTO_BREADCRUMB_OP_SETMARKER: return "SetMarker";
    case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT: return "BeginEvent";
    case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT: return "EndEvent";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED: return "DrawInstanced";
    case D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED: return "DrawIndexedInstanced";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT: return "ExecuteIndirect";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCH: return "Dispatch";
    case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION: return "CopyBufferRegion";
    case D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION: return "CopyTextureRegion";
    case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE: return "CopyResource";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE: return "ResolveSubresource";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW: return "ClearRenderTargetView";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW: return "ClearDepthStencilView";
    case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER: return "ResourceBarrier";
    case D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE: return "ExecuteBundle";
    case D3D12_AUTO_BREADCRUMB_OP_PRESENT: return "Present";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA: return "ResolveQueryData";
    case D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION: return "BeginSubmission";
    case D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION: return "EndSubmission";
    case D3D12_AUTO_BREADCRUMB_OP_DECODEFRAME: return "DecodeFrame";
    case D3D12_AUTO_BREADCRUMB_OP_PROCESSFRAMES: return "ProcessFrames";
    case D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT: return "AtomicCopyBufferUINT";
    case D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT64: return "AtomicCopyBufferUINT64";
    case D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCEREGION: return "ResolveSubresourceRegion";
    case D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE: return "WriteBufferImmediate";
    case D3D12_AUTO_BREADCRUMB_OP_DECODEFRAME1: return "DecodeFrame1";
    case D3D12_AUTO_BREADCRUMB_OP_SETPROTECTEDRESOURCESESSION: return "SetProtectedResourceSession";
    case D3D12_AUTO_BREADCRUMB_OP_DECODEFRAME2: return "DecodeFrame2";
    case D3D12_AUTO_BREADCRUMB_OP_PROCESSFRAMES1: return "ProcessFrames1";
    case D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE: return "BuildRaytracingAccelerationStructure";
    case D3D12_AUTO_BREADCRUMB_OP_EMITRAYTRACINGACCELERATIONSTRUCTUREPOSTBUILDINFO: return "EmitRaytracingAccelerationStructurePostBuildInfo";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS: return "DispatchRays";
    case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW: return "ClearUnorderedAccessView";
    case D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH: return "DispatchMesh";
    case D3D12_AUTO_BREADCRUMB_OP_BARRIER: return "Barrier";
    default: return "UnknownOp";
    }
}
static const char* DredAllocationTypeToString(D3D12_DRED_ALLOCATION_TYPE type) {
    switch (type) {
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE: return "COMMAND_QUEUE";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR: return "COMMAND_ALLOCATOR";
    case D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE: return "PIPELINE_STATE";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST: return "COMMAND_LIST";
    case D3D12_DRED_ALLOCATION_TYPE_FENCE: return "FENCE";
    case D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP: return "DESCRIPTOR_HEAP";
    case D3D12_DRED_ALLOCATION_TYPE_HEAP: return "HEAP";
    case D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP: return "QUERY_HEAP";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE: return "COMMAND_SIGNATURE";
    case D3D12_DRED_ALLOCATION_TYPE_PIPELINE_LIBRARY: return "PIPELINE_LIBRARY";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_DECODER: return "VIDEO_DECODER";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_PROCESSOR: return "VIDEO_PROCESSOR";
    case D3D12_DRED_ALLOCATION_TYPE_RESOURCE: return "RESOURCE";
    case D3D12_DRED_ALLOCATION_TYPE_PASS: return "PASS";
    case D3D12_DRED_ALLOCATION_TYPE_PROTECTEDRESOURCESESSION: return "PROTECTEDRESOURCESESSION";
    case D3D12_DRED_ALLOCATION_TYPE_CRYPTOSESSION: return "CRYPTOSESSION";
    case D3D12_DRED_ALLOCATION_TYPE_CRYPTOSESSIONPOLICY: return "CRYPTOSESSIONPOLICY";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_POOL: return "COMMAND_POOL";
    case D3D12_DRED_ALLOCATION_TYPE_STATE_OBJECT: return "STATE_OBJECT";
    case D3D12_DRED_ALLOCATION_TYPE_METACOMMAND: return "METACOMMAND";
    case D3D12_DRED_ALLOCATION_TYPE_SCHEDULINGGROUP: return "SCHEDULINGGROUP";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_MOTION_ESTIMATOR: return "VIDEO_MOTION_ESTIMATOR";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_MOTION_VECTOR_HEAP: return "VIDEO_MOTION_VECTOR_HEAP";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_EXTENSION_COMMAND: return "VIDEO_EXTENSION_COMMAND";
    case D3D12_DRED_ALLOCATION_TYPE_VIDEO_DECODER_HEAP: return "VIDEO_DECODER_HEAP";
    case D3D12_DRED_ALLOCATION_TYPE_COMMAND_RECORDER: return "COMMAND_RECORDER";
    default: return "UNKNOWN";
    }
}
void LogBreadcrumbs(const D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT& breadcrumbs) {
    const D3D12_AUTO_BREADCRUMB_NODE* pNode = breadcrumbs.pHeadAutoBreadcrumbNode;
    while (pNode) {
        std::wstring commandListName = pNode->pCommandListDebugNameW ? pNode->pCommandListDebugNameW : L"<unnamed>";
        std::wstring commandQueueName = pNode->pCommandQueueDebugNameW ? pNode->pCommandQueueDebugNameW : L"<unnamed>";

        spdlog::info("--- AutoBreadcrumb Node ---");
        spdlog::info("Command List: {}", org::util::ws2s(commandListName));
        spdlog::info("Command Queue: {}", org::util::ws2s(commandQueueName));
        spdlog::info("Breadcrumb Count: {}", pNode->BreadcrumbCount);
        spdlog::info("Operations:");

        for (UINT i = 0; i < pNode->BreadcrumbCount; ++i) {
            D3D12_AUTO_BREADCRUMB_OP op = pNode->pCommandHistory[i];
            spdlog::info("  [{}]: {}", i, AutoBreadcrumbOpToString(op));
        }

        pNode = pNode->pNext;
    }
}

void LogPageFaults(const D3D12_DRED_PAGE_FAULT_OUTPUT& pageFault) {
    if (pageFault.PageFaultVA == 0 &&
        pageFault.pHeadExistingAllocationNode == nullptr &&
        pageFault.pHeadRecentFreedAllocationNode == nullptr)
    {
        spdlog::info("No page fault details available.");
        return;
    }

    spdlog::info("--- Page Fault Details ---");
    // Use spdlog's format specifiers instead of << operators
    spdlog::info("PageFault VA: 0x{:X}", pageFault.PageFaultVA);

    auto LogAllocationNodes = [&](const D3D12_DRED_ALLOCATION_NODE* pNode, const char* nodeType) {
        const D3D12_DRED_ALLOCATION_NODE* current = pNode;
        while (current) {
            std::wstring objName = current->ObjectNameW ? current->ObjectNameW : L"<unnamed>";

            const char* allocTypeStr = DredAllocationTypeToString(current->AllocationType);
            spdlog::info("[{}] ObjectName: {}, AllocationType: {}",
                nodeType,
                org::util::ws2s(objName),
                allocTypeStr
            );
            current = current->pNext;
        }
        };

    LogAllocationNodes(pageFault.pHeadExistingAllocationNode, "ExistingAllocation");
    LogAllocationNodes(pageFault.pHeadRecentFreedAllocationNode, "RecentFreedAllocation");
}
#endif // BASICRHI_ENABLE_D3D12


} // namespace org
