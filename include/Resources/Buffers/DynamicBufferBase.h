#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <rhi.h>

#include "Resources/AliasingPlacement.h"
#include "Resources/BackedResource.h"
#include "Resources/GloballyIndexedResource.h"
#include "Resources/MemoryGroup.h"
#include "Resources/TrackedAllocation.h"
#include "Render/Runtime/BufferUploadPolicy.h"
#include "Render/Runtime/IUploadPolicyService.h"


namespace org {

class GpuBufferBacking;

class BufferView;

struct AsyncBufferBackingResizeRequest {
    uint64_t resourceID = 0;
    rhi::ContentLifetime contentLifetime = rhi::ContentLifetime::Unspecified;
    rhi::HeapType heapType = rhi::HeapType::DeviceLocal;
    uint64_t byteSize = 0;
    bool unorderedAccess = false;
    std::string debugName;
    // Extra resource flags for the new backing, e.g. rhi::RF_OwnResource for a structured buffer whose stride does not
    // divide the packed-buffer alignment.
    rhi::ResourceFlags extraFlags = rhi::RF_None;
};

struct AsyncBufferBackingResizeResult {
    std::unique_ptr<GpuBufferBacking> backing;
    uint64_t byteSize = 0;
    uint64_t requestToken = 0;
    std::exception_ptr exception;
};

// Returns true only when the task has been accepted for execution.  A rejected
// resize must remain retryable; otherwise its state would be left permanently
// in-flight without any producer capable of completing it.
using AsyncBufferBackingResizeScheduler = std::function<bool(std::string, std::function<void()>&&)>;

void SetAsyncBufferBackingResizeScheduler(AsyncBufferBackingResizeScheduler scheduler);

class AsyncBufferBackingResizeState {
public:
    AsyncBufferBackingResizeState();
    ~AsyncBufferBackingResizeState();

    AsyncBufferBackingResizeState(const AsyncBufferBackingResizeState&) = delete;
    AsyncBufferBackingResizeState& operator=(const AsyncBufferBackingResizeState&) = delete;
    AsyncBufferBackingResizeState(AsyncBufferBackingResizeState&&) noexcept = default;
    AsyncBufferBackingResizeState& operator=(AsyncBufferBackingResizeState&&) noexcept = default;

    void Request(const AsyncBufferBackingResizeRequest& request);
    std::optional<AsyncBufferBackingResizeResult> ConsumeReady(bool wait);
    bool HasPending() const;
    uint64_t DesiredByteSize() const;

private:
    struct SharedState;

    static void Schedule(std::shared_ptr<SharedState> state, AsyncBufferBackingResizeRequest request, uint64_t token);

    std::shared_ptr<SharedState> m_state;
};

class IDeferredBackingResizeClient {
public:
    virtual ~IDeferredBackingResizeClient() = default;
    virtual bool PublishPendingBackingResize(bool wait) = 0;
    virtual bool HasPendingBackingResize() const = 0;
    virtual std::string GetDeferredBackingResizeDebugName() const = 0;
};

void RegisterDeferredBackingResizeClient(IDeferredBackingResizeClient* client);
void UnregisterDeferredBackingResizeClient(IDeferredBackingResizeClient* client);
uint32_t PublishReadyDeferredBackingResizes(bool wait = false);

class BufferBase : public GloballyIndexedResource, public BackedResource, public org::runtime::IUploadPolicyClient {
public:
    class ScopedBackingMutation {
    public:
        ScopedBackingMutation();
        ~ScopedBackingMutation();

        ScopedBackingMutation(const ScopedBackingMutation&) = delete;
        ScopedBackingMutation& operator=(const ScopedBackingMutation&) = delete;

    private:
        bool m_active = false;
    };

    struct MaterializeOptions {
        std::optional<BufferAliasPlacement> aliasPlacement;
    };

    struct DescriptorRequirements {
        bool createCBV = false;
        bool createSRV = false;
        bool createUAV = false;
        bool createNonShaderVisibleUAV = false;

        rhi::CbvDesc cbvDesc{};
        rhi::SrvDesc srvDesc{};
        rhi::UavDesc uavDesc{};

        uint64_t uavCounterOffset = 0;
    };

    BufferBase();

    // lifetime: how long the buffer's contents live (Resource::GetContentLifetime). Required: a backing refuses Unspecified.
    BufferBase(
        rhi::ContentLifetime lifetime,
        rhi::HeapType accessType,
        uint64_t bufferSize,
        bool unorderedAccess = false,
        bool materialize = true);

    rhi::Resource GetAPIResource() override;

    SymbolicTracker* GetStateTracker() override;

    rhi::BarrierBatch GetEnhancedBarrierGroup(
        RangeSpec range,
        rhi::ResourceAccessType prevAccessType,
        rhi::ResourceAccessType newAccessType,
        rhi::ResourceLayout prevLayout,
        rhi::ResourceLayout newLayout,
        rhi::ResourceSyncState prevSyncState,
        rhi::ResourceSyncState newSyncState) override;

    bool TryGetBufferByteSize(uint64_t& outByteSize) const override;
	bool TryGetRHIResourceDesc(rhi::ResourceDesc& outDesc) const override;
	void RefreshAPIRepresentationDescriptors(BackendInstanceId backendInstance) override;

    void ConfigureBacking(
        rhi::HeapType accessType,
        uint64_t bufferSize,
        bool unorderedAccess = false)
    ;

    bool IsMaterialized() const override;

    uint64_t GetBufferSize() const;

    rhi::HeapType GetAccessType() const;

    bool IsUnorderedAccessEnabled() const;

    uint64_t GetBackingGeneration() const override;
    BackingAllocationSnapshot CaptureBackingAllocation(bool retain = true) override;
    BackingViews CaptureBackingViews() override { return {CaptureBindlessViews(), CaptureDescriptorOwnership()}; }
    std::recursive_mutex* BackingMutex() noexcept override { return &m_materializationMutex; }

    void Materialize(const MaterializeOptions* options = nullptr);

    void Dematerialize();

    // Relocation (relocation::Service). A standalone backing like the current one, for the current backing to move into.
    // Null without a backing of its own. compaction: in a hole of a block that stays, or relocation::NoRoom is thrown.
    std::unique_ptr<GpuBufferBacking> MakeRelocationBacking(bool compaction = false);
    // The buffer's content lifetime, for a new backing. Throws, naming the buffer, when it has none.
    rhi::ContentLifetime RequiredContentLifetime() const;
    // Relocation. Switches to a new backing of the same size while the buffer keeps its identity, as
    // PixelBuffer::AdoptRelocatedBacking does for textures. On success `next` holds the old backing. False when nothing changed.
    // A buffer with a buffer view ref pair (rhi::Device::HasBufferViewRef) gets one for the new backing, and stays where it is when
    // the heap has no room for it. Refs already handed out go on naming the old backing, whose version keeps them readable.
    bool AdoptRelocatedBacking(std::unique_ptr<GpuBufferBacking>& next, uint64_t fromGeneration);

    /**
     * @brief Chooses the block pool for this buffer's backings (MemoryGroup). Call it before Materialize: a backing made earlier
     * keeps its memory, and later backings (a resize, a relocation) use the new group. A PerFrame buffer never shares a block with
     * Default allocations and never moves. Alias placements and shared buffers ignore it.
     */
    void SetMemoryGroup(MemoryGroup group) noexcept { m_memoryGroup = group; }
    // The buffer's backings are memory allocations of their own, in no block. Call it before Materialize. For a few large buffers
    // whose memory should go back as soon as they go.
    void SetOwnMemory(bool own) noexcept { m_ownMemory = own; }
    // The buffer's backing is address space only (rhi::Device::CreateReservedBuffer). Whoever sets this gives its tiles memory and takes it
    // away (SlabBuffer). The backing keeps `heaps` until the GPU is done with it. Call it before Materialize. Such a buffer never
    // moves and is never placed over another.
    void SetReservedMemory(std::shared_ptr<const void> heaps) noexcept { m_reservedHeaps = std::move(heaps); }
    // Any thread. How much memory a reserved buffer holds now, for the memory statistics.
    void NoteHeldBytes(uint64_t bytes);
    /**
     * @brief The group SetMemoryGroup chose. Unset, it is Mapped for a buffer on a host-visible heap (Upload, Readback, GPUUpload),
     * which the CPU maps and which therefore never moves, and Default otherwise.
     */
    MemoryGroup GetMemoryGroup() const noexcept {
        if (m_memoryGroup != MemoryGroup::Default) return m_memoryGroup;
        const bool hostVisible = m_accessType == rhi::HeapType::Upload || m_accessType == rhi::HeapType::Readback
            || m_accessType == rhi::HeapType::GPUUpload;
        return hostVisible ? MemoryGroup::Mapped : MemoryGroup::Default;
    }

    void SetDescriptorRequirements(const DescriptorRequirements& requirements);

    bool HasDescriptorRequirements() const;

    void EnsureVirtualDescriptorSlotsAllocated() override;

    void RefreshDescriptorContents();

    void SetAliasingPool(uint64_t poolID);

    void ClearAliasingPoolHint();

    std::optional<uint64_t> GetAliasingPoolHint() const;

    void SetAllowAlias(bool allowAlias);

    bool IsAliasingAllowed() const;

    // Storage for ray tracing acceleration structures (RF_RaytracingAccelerationStructure): passes then reach it only
    // through PassBuilder::AccelerationStructureBuild or AccelerationStructureRead. Set before it materializes.
    void SetAccelerationStructureStorage(bool storage) {
        m_extraResourceFlags = storage ? rhi::RF_RaytracingAccelerationStructure : rhi::RF_None;
    }
    bool IsAccelerationStructureStorage() const { return (m_extraResourceFlags & rhi::RF_RaytracingAccelerationStructure) != 0u; }
    // Residency priority of the buffer's own allocation, set when it materializes (alias placements take their pool's).
    void SetResidencyPriority(rhi::ResidencyPriority priority) { m_residencyPriority = priority; }

    void SetUploadPolicyTag(org::runtime::UploadPolicyTag tag);
    // Sends this buffer's uploads to `service`, whatever upload service the upload policy configures (the frame
    // graph's). A buffer that a job graph owns uploads through that graph, whose upload pass lands them ahead of its
    // passes. Pair it with an Immediate tag, so that writes are not held for the policy's flush. The pin expires with the
    // service.
    void PinUploadService(const std::shared_ptr<org::runtime::IUploadService>& service) { m_pinnedUploadService = service; }

    org::runtime::UploadPolicyTag GetUploadPolicyTag() const;

    bool IsUploadPolicyImmediate() const;
    static bool IsBackingMutationAllowedOnThisThread();
    // The ScopedBackingMutation depth of this thread, for scopes that cannot hold one (GraphHost::BackingMutation).
    static void EnterBackingMutation();
    static void LeaveBackingMutation();
    // An owner that captures backings on its own thread while other threads run (GraphHost's async epochs) registers
    // for as long as it does so. While it is registered, a buffer's backing may change (ResizeBytes, ResizeStructured)
    // only inside a ScopedBackingMutation. The owner serializes these scopes against its captures (BackedResource).
    // Backing changes anywhere else throw.
    static void RegisterConcurrentBackingCapture();
    static void UnregisterConcurrentBackingCapture();
    // Throws when a concurrent capture owner is registered and this thread is outside a backing mutation scope.
    void RequireBackingMutationAllowed(const char* operation, uint64_t newSize) const;

    virtual ~BufferBase();

    void OnUploadPolicyBeginFrame() override {}
    void OnUploadPolicyFlush() override {}
    bool HasPendingUploadPolicyWork() const override { return false; }
    std::string GetUploadPolicyDebugName() const override { return GetName(); }

protected:
    std::shared_ptr<org::runtime::IUploadService> RetainBufferUploadService() const;
    void UploadBufferData(const void* data, size_t size, org::runtime::UploadTarget target, size_t offset,
        const char* file = nullptr, int line = 0) const;
    // Replaces the backing in place. Deprecated for a buffer a graph declares: make a new version of a VersionedBuffer
    // instead, which old work keeps using until it retires (docs/persistent-epochs.md, "Versioned resources").
    void SetBacking(std::unique_ptr<GpuBufferBacking> backing, uint64_t bufferSize);
    void CreateAndSetBacking(rhi::HeapType accessType, uint64_t bufferSize, bool unorderedAccess);
    // The resource flags a backing is made with: the extra flags, and RF_OwnResource when a view this buffer declares cannot
    // start inside a shared D3D12 resource (a structured stride that does not divide 512, a typed format likewise, or a UAV
    // counter).
    rhi::ResourceFlags BackingResourceFlags() const;
    void SetBackingName(const std::string& baseName, const std::string& suffix);
    void QueueResourceCopyFromOldBacking(uint64_t bytesToCopy);

    void ApplyMetadataToBacking(const EntityComponentBundle& bundle);

    void EnsureUploadPolicyRegistration();
    void MarkUploadPolicyDirty();
    void RefreshUploadPolicyRegistration();
    void UnregisterUploadPolicyClient();

    virtual void OnBackingMaterialized() {}

    rhi::ma::Allocation* RelocationAllocation() noexcept override;

	// Engine representation of a GPU buffer- owns a handle to the actual GPU resource.
    std::unique_ptr<GpuBufferBacking> m_dataBuffer;
    rhi::HeapType m_accessType = rhi::HeapType::DeviceLocal;
    uint64_t m_bufferSize = 0;
    bool m_unorderedAccess = false;
    std::optional<DescriptorRequirements> m_descriptorRequirements;
    bool m_allowAlias = false;
    std::optional<uint64_t> m_aliasingPoolID;
    rhi::ResourceFlags m_extraResourceFlags = rhi::RF_None;
    std::optional<rhi::ResidencyPriority> m_residencyPriority;
    MemoryGroup m_memoryGroup = MemoryGroup::Default;
    bool m_ownMemory = false;
    std::shared_ptr<const void> m_reservedHeaps;  // SetReservedMemory

private:
    // Two graphs that share a buffer may materialize it at the same time (RenderGraph::Impl::MaterializeUnmaterializedResources).
    // This mutex makes sure the buffer gets only one backing.
    std::recursive_mutex m_materializationMutex;
    uint64_t m_backingGeneration = 0;
    std::weak_ptr<org::runtime::IUploadService> m_pinnedUploadService;  // PinUploadService
    org::runtime::UploadPolicyTag m_uploadPolicyTag = org::runtime::UploadPolicyTag::Immediate;
    bool m_uploadPolicyRegistered = false;
};

class ViewedDynamicBufferBase : public BufferBase {
public:
    ViewedDynamicBufferBase() {}

    void MarkViewDirty(BufferView* view) {
        m_dirtyViews.push_back(view);
    }

	void ClearDirtyViews() {
		m_dirtyViews.clear();
	}

    const std::vector<BufferView*>& GetDirtyViews() {
        return m_dirtyViews;
    }

    virtual void UpdateView(BufferView* view, const void* data) = 0;

protected:
    std::vector<BufferView*> m_dirtyViews;
};


} // namespace org
