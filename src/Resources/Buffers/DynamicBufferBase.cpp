#include "Resources/Buffers/DynamicBufferBase.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <stdexcept>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeviceManager.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Resources/MemoryStatisticsComponents.h"
#include "Resources/ExternalBackingResource.h"
#include "Render/Runtime/IUploadService.h"
#include "Render/Runtime/UploadPolicyServiceAccess.h"


namespace org {

namespace {
    thread_local uint32_t g_backingMutationScopeDepth = 0;
    // The number of owners that capture backings on their own threads. See BufferBase::RegisterConcurrentBackingCapture.
    std::atomic<uint32_t> g_concurrentBackingCaptures{0};
    std::mutex g_deferredBackingResizeClientsMutex;
    // Held while the clients are called (PublishReadyDeferredBackingResizes). Unregistering takes it too, so a client
    // destroyed on another thread (a retired graph's buffers, on the runtime's deleter thread) is never called during or
    // after its destructor, which unregisters first. Registering does not wait for it. Recursive: a client called may drop
    // another on this thread.
    std::recursive_mutex g_deferredBackingResizeCallsMutex;
    std::vector<IDeferredBackingResizeClient*> g_deferredBackingResizeClients;
    std::mutex g_asyncResizeSchedulerMutex;
    AsyncBufferBackingResizeScheduler g_asyncResizeScheduler;

    const char* HeapTypeToString(rhi::HeapType heapType) {
        switch (heapType) {
        case rhi::HeapType::DeviceLocal:
            return "DeviceLocal";
        case rhi::HeapType::Upload:
            return "Upload";
        case rhi::HeapType::Readback:
            return "Readback";
        case rhi::HeapType::Custom:
            return "Custom";
        default:
            return "Unknown";
        }
    }

    const char* BufferViewKindToString(rhi::BufferViewKind kind) {
        switch (kind) {
        case rhi::BufferViewKind::Raw:
            return "Raw";
        case rhi::BufferViewKind::Structured:
            return "Structured";
        case rhi::BufferViewKind::Typed:
            return "Typed";
        default:
            return "Unknown";
        }
    }

    bool ShouldProbeVirtualShadowBuffer(std::string_view bufferName) {
        return bufferName.starts_with("CLod[Shadow] Virtual Shadow ");
    }

    void ProbeGraphicsCommandListCreation(std::string_view phase) {
        (void)phase;
    }

    void ProbeVirtualShadowBufferStep(std::string_view bufferName, std::string_view step) {
        if (!ShouldProbeVirtualShadowBuffer(bufferName)) {
            return;
        }

        std::string phase = "BufferBase::Materialize ";
        phase += step;
        phase += " :: ";
        phase += bufferName;
        ProbeGraphicsCommandListCreation(phase);
    }
}

struct AsyncBufferBackingResizeState::SharedState {
    mutable std::mutex mutex;
    std::condition_variable cv;
    AsyncBufferBackingResizeRequest lastRequest;
    AsyncBufferBackingResizeResult readyResult;
    uint64_t desiredByteSize = 0;
    uint64_t inFlightByteSize = 0;
    uint64_t inFlightToken = 0;
    uint64_t nextToken = 0;
    bool inFlight = false;
    bool readyValid = false;
};

void SetAsyncBufferBackingResizeScheduler(AsyncBufferBackingResizeScheduler scheduler) {
    std::lock_guard<std::mutex> lock(g_asyncResizeSchedulerMutex);
    g_asyncResizeScheduler = std::move(scheduler);
}

AsyncBufferBackingResizeState::AsyncBufferBackingResizeState()
    : m_state(std::make_shared<SharedState>())
{
}

AsyncBufferBackingResizeState::~AsyncBufferBackingResizeState() = default;

void AsyncBufferBackingResizeState::Request(const AsyncBufferBackingResizeRequest& request) {
    BT_ZONE_SCOPE("AsyncBufferBackingResizeState::Request");
    if (request.byteSize == 0) {
        return;
    }

    auto state = m_state;
    AsyncBufferBackingResizeRequest scheduleRequest;
    uint64_t scheduleToken = 0;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (request.byteSize > state->desiredByteSize) {
            state->desiredByteSize = request.byteSize;
        }

        state->lastRequest = request;
        state->lastRequest.byteSize = state->desiredByteSize;

        if (state->readyValid) {
            const bool readyFailed = static_cast<bool>(state->readyResult.exception);
            const bool readyTooSmall = !readyFailed && state->readyResult.byteSize < state->desiredByteSize;
            if (readyFailed || readyTooSmall) {
                BT_PLOT("AsyncBufferBackingResize.StaleReadyBytes", static_cast<int64_t>(state->readyResult.byteSize));
                state->readyResult = {};
                state->readyValid = false;
            }
        }

        if (state->inFlight || state->readyValid) {
            BT_PLOT("AsyncBufferBackingResize.CoalescedDesiredBytes", static_cast<int64_t>(state->desiredByteSize));
            return;
        }

        scheduleToken = ++state->nextToken;
        state->inFlight = true;
        state->inFlightToken = scheduleToken;
        state->inFlightByteSize = state->desiredByteSize;
        scheduleRequest = state->lastRequest;
        scheduleRequest.byteSize = state->desiredByteSize;
    }

    Schedule(std::move(state), std::move(scheduleRequest), scheduleToken);
}

std::optional<AsyncBufferBackingResizeResult> AsyncBufferBackingResizeState::ConsumeReady(bool wait) {
    BT_ZONE_SCOPE("AsyncBufferBackingResizeState::ConsumeReady");
    auto state = m_state;

    for (;;) {
        AsyncBufferBackingResizeRequest scheduleRequest;
        uint64_t scheduleToken = 0;
        {
            std::unique_lock<std::mutex> lock(state->mutex);
            if (wait) {
                BT_ZONE_SCOPE("AsyncBufferBackingResizeState::ConsumeReady::Wait");
                state->cv.wait(lock, [&]() {
                    return state->readyValid || !state->inFlight;
                });
            } else if (!state->readyValid) {
                BT_PLOT("AsyncBufferBackingResize.Ready", int64_t{ 0 });
                return std::nullopt;
            }

            if (!state->readyValid) {
                BT_PLOT("AsyncBufferBackingResize.Ready", int64_t{ 0 });
                return std::nullopt;
            }

            auto result = std::move(state->readyResult);
            state->readyResult = {};
            state->readyValid = false;
            BT_PLOT("AsyncBufferBackingResize.Ready", int64_t{ 1 });

            if (result.exception) {
                state->desiredByteSize = 0;
                state->inFlightByteSize = 0;
                return result;
            }

            if (result.byteSize >= state->desiredByteSize) {
                state->desiredByteSize = result.byteSize;
                state->inFlightByteSize = 0;
                return result;
            }

            BT_PLOT("AsyncBufferBackingResize.StaleResultBytes", static_cast<int64_t>(result.byteSize));
            if (!state->inFlight) {
                scheduleToken = ++state->nextToken;
                state->inFlight = true;
                state->inFlightToken = scheduleToken;
                state->inFlightByteSize = state->desiredByteSize;
                scheduleRequest = state->lastRequest;
                scheduleRequest.byteSize = state->desiredByteSize;
            }
        }

        if (scheduleToken != 0) {
            Schedule(std::move(state), std::move(scheduleRequest), scheduleToken);
            state = m_state;
        }

        if (!wait) {
            return std::nullopt;
        }
    }
}

bool AsyncBufferBackingResizeState::HasPending() const {
    auto state = m_state;
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->inFlight || state->readyValid;
}

uint64_t AsyncBufferBackingResizeState::DesiredByteSize() const {
    auto state = m_state;
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->desiredByteSize;
}

void AsyncBufferBackingResizeState::Schedule(
    std::shared_ptr<SharedState> state,
    AsyncBufferBackingResizeRequest request,
    uint64_t token)
{
    BT_ZONE_SCOPE("AsyncBufferBackingResizeState::Schedule");
    BT_PLOT("AsyncBufferBackingResize.ScheduledBytes", static_cast<int64_t>(request.byteSize));

    auto task = [state = std::move(state), request = std::move(request), token]() mutable {
        BT_ZONE_SCOPE("AsyncBufferBackingResizeState::WorkerCreateBacking");
        AsyncBufferBackingResizeResult result;
        result.byteSize = request.byteSize;
        result.requestToken = token;
        try {
            spdlog::debug(
                "Async buffer backing resize '{}' id={} create begin bytes={} token={}",
                request.debugName,
                request.resourceID,
                request.byteSize,
                token);
            result.backing = GpuBufferBacking::CreateUnique(
                request.contentLifetime,
                request.heapType,
                request.byteSize,
                request.resourceID,
                request.unorderedAccess,
                request.debugName.empty() ? nullptr : request.debugName.c_str(),
                false,
                request.extraFlags);
            spdlog::debug(
                "Async buffer backing resize '{}' id={} create complete bytes={} token={}",
                request.debugName,
                request.resourceID,
                request.byteSize,
                token);
        }
        catch (...) {
            result.exception = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (token == state->inFlightToken) {
                state->readyResult = std::move(result);
                state->readyValid = true;
                state->inFlight = false;
                state->inFlightByteSize = 0;
            }
        }
        state->cv.notify_all();
    };

    AsyncBufferBackingResizeScheduler scheduler;
    {
        std::lock_guard<std::mutex> lock(g_asyncResizeSchedulerMutex);
        scheduler = g_asyncResizeScheduler;
    }

    const auto taskName = request.debugName.empty()
        ? std::string("AsyncBufferBackingResize")
        : std::string("AsyncBufferBackingResize::") + request.debugName;
    if (scheduler) {
        if (scheduler(taskName, std::move(task))) {
            return;
        }

        // Submission can fail for a moment while a task domain is at capacity. Undo only this request's in-flight
        // marker, so the next reserve request can submit it again. Reserve requests are level-triggered. The desired
        // byte size and the request recipe stay intact.
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (token == state->inFlightToken && !state->readyValid) {
                state->inFlight = false;
                state->inFlightByteSize = 0;
            }
        }
        state->cv.notify_all();
        BT_PLOT("AsyncBufferBackingResize.ScheduleRejected", int64_t{ 1 });
        return;
    }

    // The renderer installs the unified scheduler before deferred resize clients become active. During startup and
    // shutdown there is no safe way to run the request detached. So complete it inline, which keeps its state owned and
    // observable.
    spdlog::warn("Unified task scheduler unavailable for '{}'; executing safe backing creation inline", taskName);
    task();
}

void RegisterDeferredBackingResizeClient(IDeferredBackingResizeClient* client) {
    if (client == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_deferredBackingResizeClientsMutex);
    if (std::find(g_deferredBackingResizeClients.begin(), g_deferredBackingResizeClients.end(), client) == g_deferredBackingResizeClients.end()) {
        g_deferredBackingResizeClients.push_back(client);
    }
}

void UnregisterDeferredBackingResizeClient(IDeferredBackingResizeClient* client) {
    if (client == nullptr) {
        return;
    }

    std::lock_guard calls(g_deferredBackingResizeCallsMutex);
    std::lock_guard<std::mutex> lock(g_deferredBackingResizeClientsMutex);
    g_deferredBackingResizeClients.erase(
        std::remove(g_deferredBackingResizeClients.begin(), g_deferredBackingResizeClients.end(), client),
        g_deferredBackingResizeClients.end());
}

uint32_t PublishReadyDeferredBackingResizes(bool wait) {
    if (!BufferBase::IsBackingMutationAllowedOnThisThread()) {
        return 0u;
    }

    std::lock_guard calls(g_deferredBackingResizeCallsMutex);
    std::vector<IDeferredBackingResizeClient*> clients;
    {
        std::lock_guard<std::mutex> lock(g_deferredBackingResizeClientsMutex);
        clients = g_deferredBackingResizeClients;
    }

    uint32_t published = 0u;
    for (auto* client : clients) {
        if (client == nullptr || !client->HasPendingBackingResize()) {
            continue;
        }
        if (client->PublishPendingBackingResize(wait)) {
            ++published;
        }
    }
    return published;
}

BufferBase::BufferBase() = default;

BufferBase::ScopedBackingMutation::ScopedBackingMutation()
    : m_active(true)
{
    ++g_backingMutationScopeDepth;
}

BufferBase::ScopedBackingMutation::~ScopedBackingMutation() {
    if (m_active && g_backingMutationScopeDepth > 0u) {
        --g_backingMutationScopeDepth;
    }
}

bool BufferBase::IsBackingMutationAllowedOnThisThread() {
    return g_backingMutationScopeDepth > 0u;
}

void BufferBase::EnterBackingMutation() {
    ++g_backingMutationScopeDepth;
}

void BufferBase::LeaveBackingMutation() {
    if (g_backingMutationScopeDepth > 0u) {
        --g_backingMutationScopeDepth;
    }
}

void BufferBase::RegisterConcurrentBackingCapture() {
    g_concurrentBackingCaptures.fetch_add(1u, std::memory_order_acq_rel);
}

void BufferBase::UnregisterConcurrentBackingCapture() {
    g_concurrentBackingCaptures.fetch_sub(1u, std::memory_order_acq_rel);
}

void BufferBase::RequireBackingMutationAllowed(const char* operation, uint64_t newSize) const {
    // A buffer without a backing has nothing a capture could see. One example is a new VersionedBuffer version that is
    // still being sized.
    if (g_concurrentBackingCaptures.load(std::memory_order_acquire) == 0u || IsBackingMutationAllowedOnThisThread() || !IsMaterialized()) {
        return;
    }
    std::ostringstream threadId;
    threadId << std::this_thread::get_id();
    std::ostringstream message;
    message
        << "GPU buffer backing change (" << operation << ") outside a backing mutation scope while a concurrent capture owner"
        << " prepares: resource='" << GetName() << "' id=" << GetGlobalResourceID() << " oldSize=" << m_bufferSize
        << " newSize=" << newSize << " backingGeneration=" << m_backingGeneration << " thread=" << threadId.str();
    spdlog::critical("{}", message.str());
    throw std::runtime_error(message.str());
}

BufferBase::BufferBase(
    rhi::ContentLifetime lifetime,
    rhi::HeapType accessType,
    uint64_t bufferSize,
    bool unorderedAccess,
    bool materialize)
    : m_accessType(accessType)
    , m_bufferSize(bufferSize)
    , m_unorderedAccess(unorderedAccess)
{
    SetContentLifetime(lifetime);
    if (materialize && bufferSize > 0) {
        Materialize();
    }
}

BufferBase::~BufferBase() {
    UnregisterUploadPolicyClient();
}

rhi::Resource BufferBase::GetAPIResource() {
    if (auto attached = GetAttachedAPIRepresentation(BackendInstanceId::Primary)) return attached;
    if (!m_dataBuffer) {
		std::ostringstream err = std::ostringstream() << "Buffer resource '" << GetName() << "' is not materialized";
        throw std::runtime_error(err.str());
    }
    return m_dataBuffer->GetAPIResource();
}

SymbolicTracker* BufferBase::GetStateTracker() {
    if (auto* attached = GetAttachedStateTracker(BackendInstanceId::Primary)) return attached;
    if (!m_dataBuffer) {
        std::ostringstream err = std::ostringstream() << "Buffer resource '" << GetName() << "' is not materialized";
        throw std::runtime_error(err.str());
    }
    return m_dataBuffer->GetStateTracker();
}

rhi::BarrierBatch BufferBase::GetEnhancedBarrierGroup(
    RangeSpec range,
    rhi::ResourceAccessType prevAccessType,
    rhi::ResourceAccessType newAccessType,
    rhi::ResourceLayout prevLayout,
    rhi::ResourceLayout newLayout,
    rhi::ResourceSyncState prevSyncState,
    rhi::ResourceSyncState newSyncState)
{
	if (GetAttachedAPIRepresentation(BackendInstanceId::Primary)) {
		return Resource::GetEnhancedBarrierGroup(BackendInstanceId::Primary, range,
			prevAccessType, newAccessType, prevLayout, newLayout, prevSyncState, newSyncState);
	}
    if (!m_dataBuffer) {
        std::ostringstream err = std::ostringstream() << "Buffer resource '" << GetName() << "' is not materialized";
        throw std::runtime_error(err.str());
    }
    return m_dataBuffer->GetEnhancedBarrierGroup(
        range,
        prevAccessType,
        newAccessType,
        prevLayout,
        newLayout,
        prevSyncState,
        newSyncState);
}

bool BufferBase::TryGetBufferByteSize(uint64_t& outByteSize) const {
    if (!m_dataBuffer) return false;
    outByteSize = static_cast<uint64_t>(m_dataBuffer->GetSize());
    return true;
}

bool BufferBase::TryGetRHIResourceDesc(rhi::ResourceDesc& outDesc) const {
	outDesc = rhi::helpers::ResourceDesc::Buffer(GetContentLifetime(), m_bufferSize, m_accessType);
	// Match how GpuBufferBacking creates the buffer. Every graph buffer is shared concurrently by all queue families.
	outDesc.queueSharing = rhi::QueueSharing::Concurrent;
	// Some dynamic-buffer implementations install a pre-created backing through SetBacking instead of
	// ConfigureBacking. Their descriptor requirements count too. Otherwise peer materialization can leave out the UAV
	// flag but still recreate a UAV descriptor for that representation.
	if (m_unorderedAccess || (m_descriptorRequirements && m_descriptorRequirements->createUAV)) {
		outDesc.resourceFlags |= rhi::ResourceFlags::RF_AllowUnorderedAccess;
	}
	outDesc.resourceFlags |= BackingResourceFlags();
	return m_bufferSize != 0;
}

void BufferBase::RefreshAPIRepresentationDescriptors(BackendInstanceId backendInstance) {
	// In multi-RHI mode, an explicit primary representation replaces the resource's original backing. Textures work
	// the same way. Refresh the primary arena too, so descriptor accesses and graph-resolved resource handles agree.
	if (!m_descriptorRequirements.has_value()) return;
	auto resource = Resource::GetAPIResource(backendInstance);
	if (!resource) return;
	EnsureVirtualDescriptorSlotsAllocated();
	DescriptorHeapManager::ViewRequirements req{};
	DescriptorHeapManager::ViewRequirements::BufferViews views{};
	views.createCBV = m_descriptorRequirements->createCBV;
	views.createSRV = m_descriptorRequirements->createSRV;
	views.createUAV = m_descriptorRequirements->createUAV;
	views.createNonShaderVisibleUAV = m_descriptorRequirements->createNonShaderVisibleUAV;
	views.cbvDesc = m_descriptorRequirements->cbvDesc;
	views.srvDesc = m_descriptorRequirements->srvDesc;
	views.uavDesc = m_descriptorRequirements->uavDesc;
	views.uavCounterOffset = m_descriptorRequirements->uavCounterOffset;
	req.views = views;
	DescriptorHeapManager::GetInstance().UpdateDescriptorContents(*this, resource, req, backendInstance);
}

void BufferBase::ConfigureBacking(
    rhi::HeapType accessType,
    uint64_t bufferSize,
    bool unorderedAccess)
{
	ClearAPIRepresentations();
    m_accessType = accessType;
    m_bufferSize = bufferSize;
    m_unorderedAccess = unorderedAccess;
}

bool BufferBase::IsMaterialized() const {
    return m_dataBuffer != nullptr || GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid();
}

uint64_t BufferBase::GetBufferSize() const {
    return m_bufferSize;
}

rhi::HeapType BufferBase::GetAccessType() const {
    return m_accessType;
}

bool BufferBase::IsUnorderedAccessEnabled() const {
    return m_unorderedAccess;
}

uint64_t BufferBase::GetBackingGeneration() const {
    return m_backingGeneration;
}

void BufferBase::Materialize(const MaterializeOptions* options) {
	ClearAPIRepresentations();
    std::scoped_lock lock(m_materializationMutex);
    if (m_dataBuffer) {
        return;
    }
    if (m_bufferSize == 0) {
        throw std::runtime_error("Cannot materialize a zero-sized buffer");
    }

    if (options && options->aliasPlacement.has_value()) {
        m_dataBuffer = GpuBufferBacking::CreateUnique(
            RequiredContentLifetime(),
            m_accessType,
            m_bufferSize,
            GetGlobalResourceID(),
            options->aliasPlacement.value(),
            m_unorderedAccess,
            nullptr,
            BackingResourceFlags());
    }
    else if (m_reservedHeaps) {
        m_dataBuffer = GpuBufferBacking::CreateReserved(RequiredContentLifetime(), m_bufferSize, GetGlobalResourceID(), m_unorderedAccess,
            BackingResourceFlags(), m_reservedHeaps);
    }
    else {
        m_dataBuffer = GpuBufferBacking::CreateUnique(
            RequiredContentLifetime(),
            m_accessType,
            m_bufferSize,
            GetGlobalResourceID(),
            m_unorderedAccess,
            nullptr,
            false,
            BackingResourceFlags(),
            GetMemoryGroup(),
            false,
            m_ownMemory);
        if (m_residencyPriority) DeviceManager::GetInstance().SetResidencyPriority(m_dataBuffer->m_bufferAllocation, *m_residencyPriority);
    }

    ProbeVirtualShadowBufferStep(GetName(), "after backing create");

    RefreshDescriptorContents();
    ProbeVirtualShadowBufferStep(GetName(), "after descriptor refresh");
    ApplyRelocationClass(GetGlobalResourceID());
    ++m_backingGeneration;
    TakeBacking(GetGlobalResourceID(), m_dataBuffer->GetAPIResource().GetHandle());
    OnBackingMaterialized();
}

rhi::ContentLifetime BufferBase::RequiredContentLifetime() const {
    const auto lifetime = GetContentLifetime();
    if (lifetime == rhi::ContentLifetime::Unspecified)
        throw std::invalid_argument("Buffer '" + GetName() + "' has no content lifetime (Resource::SetContentLifetime, or its factory)");
    return lifetime;
}

std::unique_ptr<GpuBufferBacking> BufferBase::MakeRelocationBacking(bool compaction) {
    // Only the description is read under the lock: whoever asks for the buffer's memory must not wait for an allocation. A backing
    // that changed meanwhile has another generation, so this one is never taken.
    std::unique_lock lock(m_materializationMutex);
    if (!m_dataBuffer || m_dataBuffer->GetAliasHeap() || m_reservedHeaps) return {};
    const auto lifetime = RequiredContentLifetime();
    const auto accessType = m_accessType;
    const auto size = m_bufferSize;
    const auto unorderedAccess = m_unorderedAccess;
    const auto flags = BackingResourceFlags();
    const auto group = GetMemoryGroup();
    const auto residencyPriority = m_residencyPriority;
    const auto named = name;
    const bool ownMemory = m_ownMemory;
    lock.unlock();
    auto backing = GpuBufferBacking::CreateUnique(lifetime, accessType, size, GetGlobalResourceID(), unorderedAccess, nullptr, false, flags,
        group, compaction, ownMemory);
    if (residencyPriority) DeviceManager::GetInstance().SetResidencyPriority(backing->m_bufferAllocation, *residencyPriority);
    // Named here, so the switch has no name to set (Buffer::OnSetName).
    if (!named.empty()) backing->SetName(named.c_str());
    return backing;
}

bool BufferBase::AdoptRelocatedBacking(std::unique_ptr<GpuBufferBacking>& next, uint64_t fromGeneration) {
    // The swap is a backing change that concurrent captures must not see half done. The backing lock below orders it
    // against them, and the scope tells the buffer checks that it is allowed here.
    ScopedBackingMutation mutation;
    std::scoped_lock lock(m_materializationMutex);
    if (!next || !m_dataBuffer || m_backingGeneration != fromGeneration || GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid())
        return false;
    if (next->GetSize() != m_dataBuffer->GetSize()) return false;
    // A pair stays with the memory it was made for, so a buffer that has one needs one of its own for the new memory. Made here,
    // because the old one may be younger than the move's preparation.
    auto device = DeviceManager::GetInstance().GetDevice();
    if (device.HasBufferViewRef(m_dataBuffer->GetAPIResource().GetHandle()) && !device.GetBufferViewRef({next->GetAPIResource().GetHandle(), 0}))
        return false;
    RotateDescriptorSlotsForPublication();
    std::swap(m_dataBuffer, next);
    RefreshDescriptorContents();
    ApplyRelocationClass(GetGlobalResourceID());
    ++m_backingGeneration;
    MoveBackingVersion(fromGeneration);
    OnBackingMaterialized();
    return true;
}

rhi::ma::Allocation* BufferBase::RelocationAllocation() noexcept {
    std::scoped_lock lock(m_materializationMutex);
    return m_dataBuffer ? m_dataBuffer->GetAllocation() : nullptr;
}

BackingAllocationSnapshot BufferBase::CaptureBackingAllocation(bool retain) {
    std::scoped_lock lock(m_materializationMutex);
    if (!m_dataBuffer || GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid()) return {};
    auto lease = retain ? m_dataBuffer->CaptureAllocationLease() : std::shared_ptr<const void>{};
    if (retain && !lease) return {};
    BackingAllocationSnapshot snapshot{
        GetGlobalResourceID(), m_backingGeneration, m_dataBuffer->GetAPIResource(), std::move(lease), m_bufferSize};
    snapshot.aliasHeap = m_dataBuffer->GetAliasHeap();
    snapshot.aliasPoolID = m_dataBuffer->GetAliasPoolID();
    snapshot.aliasOffset = m_dataBuffer->GetAliasOffset();
    snapshot.aliasSize = m_dataBuffer->GetAliasSize();
    return snapshot;
}

void BufferBase::Dematerialize() {
	const bool hadAttachedPrimary = GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid();
	ClearAPIRepresentations();
    std::scoped_lock lock(m_materializationMutex);
    if (!m_dataBuffer) {
		if (hadAttachedPrimary) {
			RotateDescriptorSlotsForPublication();
			++m_backingGeneration;
		}
        return;
    }
	RotateDescriptorSlotsForPublication();
    m_dataBuffer.reset();
    ++m_backingGeneration;
    LeaveBacking();
}

void BufferBase::SetDescriptorRequirements(const DescriptorRequirements& requirements) {
    std::scoped_lock lock(m_materializationMutex);
    m_descriptorRequirements = requirements;

    EnsureVirtualDescriptorSlotsAllocated();
    if (m_dataBuffer) {
        RefreshDescriptorContents();
    }
}

bool BufferBase::HasDescriptorRequirements() const {
    return m_descriptorRequirements.has_value();
}

void BufferBase::EnsureVirtualDescriptorSlotsAllocated() {
    // A graph built on another thread calls this for a buffer that a running graph captures: a capture between two view setters
    // would keep an incomplete set of views, or none.
    std::scoped_lock lock(m_materializationMutex);
    if (!m_descriptorRequirements.has_value() || HasAnyDescriptorSlots()) {
        return;
    }

    DescriptorHeapManager::ViewRequirements req{};
    DescriptorHeapManager::ViewRequirements::BufferViews views{};

    views.createCBV = m_descriptorRequirements->createCBV;
    views.createSRV = m_descriptorRequirements->createSRV;
    views.createUAV = m_descriptorRequirements->createUAV;
    views.createNonShaderVisibleUAV = m_descriptorRequirements->createNonShaderVisibleUAV;
    views.cbvDesc = m_descriptorRequirements->cbvDesc;
    views.srvDesc = m_descriptorRequirements->srvDesc;
    views.uavDesc = m_descriptorRequirements->uavDesc;
    views.uavCounterOffset = m_descriptorRequirements->uavCounterOffset;

    req.views = views;
    DescriptorHeapManager::GetInstance().ReserveDescriptorSlots(*this, req);
}

void BufferBase::RefreshDescriptorContents() {
    std::scoped_lock lock(m_materializationMutex);
    if (!m_descriptorRequirements.has_value() || !m_dataBuffer) {
        return;
    }

    EnsureVirtualDescriptorSlotsAllocated();

    DescriptorHeapManager::ViewRequirements req{};
    DescriptorHeapManager::ViewRequirements::BufferViews views{};

    views.createCBV = m_descriptorRequirements->createCBV;
    views.createSRV = m_descriptorRequirements->createSRV;
    views.createUAV = m_descriptorRequirements->createUAV;
    views.createNonShaderVisibleUAV = m_descriptorRequirements->createNonShaderVisibleUAV;
    views.cbvDesc = m_descriptorRequirements->cbvDesc;
    views.srvDesc = m_descriptorRequirements->srvDesc;
    views.uavDesc = m_descriptorRequirements->uavDesc;
    views.uavCounterOffset = m_descriptorRequirements->uavCounterOffset;

    req.views = views;
    auto resource = m_dataBuffer->GetAPIResource();
    DescriptorHeapManager::GetInstance().UpdateDescriptorContents(*this, resource, req);
}

void BufferBase::SetAliasingPool(uint64_t poolID) {
    m_aliasingPoolID = poolID;
    m_allowAlias = true;
}

void BufferBase::ClearAliasingPoolHint() {
    m_aliasingPoolID.reset();
}

std::optional<uint64_t> BufferBase::GetAliasingPoolHint() const {
    return m_aliasingPoolID;
}

void BufferBase::SetAllowAlias(bool allowAlias) {
    m_allowAlias = allowAlias;
}

bool BufferBase::IsAliasingAllowed() const {
    return m_allowAlias;
}

void BufferBase::SetUploadPolicyTag(org::runtime::UploadPolicyTag tag) {
    m_uploadPolicyTag = tag;
    RefreshUploadPolicyRegistration();
}

org::runtime::UploadPolicyTag BufferBase::GetUploadPolicyTag() const {
    return m_uploadPolicyTag;
}

bool BufferBase::IsUploadPolicyImmediate() const {
    return m_uploadPolicyTag == org::runtime::UploadPolicyTag::Immediate;
}

void BufferBase::EnsureUploadPolicyRegistration() {
    if (m_uploadPolicyRegistered) {
        return;
    }

    if (!org::runtime::GetActiveUploadPolicyService()) {
        return;
    }

    org::runtime::RegisterUploadPolicyClient(this);
    m_uploadPolicyRegistered = true;
}

void BufferBase::MarkUploadPolicyDirty() {
    EnsureUploadPolicyRegistration();
    org::runtime::MarkUploadPolicyClientDirty(this);
}

void BufferBase::RefreshUploadPolicyRegistration() {
    EnsureUploadPolicyRegistration();
}

void BufferBase::UnregisterUploadPolicyClient() {
    if (!m_uploadPolicyRegistered) {
        return;
    }

    org::runtime::UnregisterUploadPolicyClient(this);
    m_uploadPolicyRegistered = false;
}

void BufferBase::SetBacking(std::unique_ptr<GpuBufferBacking> backing, uint64_t bufferSize) {
	ClearAPIRepresentations();
    // A graph built on another thread may capture the buffer meanwhile: it sees the old backing with its views, or the new one.
    std::scoped_lock lock(m_materializationMutex);
    if (m_dataBuffer && !IsBackingMutationAllowedOnThisThread()) {
        std::ostringstream threadId;
        threadId << std::this_thread::get_id();
        std::ostringstream message;
        message
            << "GPU buffer backing replacement outside frame-boundary mutation scope: resource='"
            << GetName()
            << "' id=" << GetGlobalResourceID()
            << " oldSize=" << m_bufferSize
            << " newSize=" << bufferSize
            << " backingGeneration=" << m_backingGeneration
            << " thread=" << threadId.str();
        spdlog::critical("{}", message.str());
        spdlog::apply_all([](const std::shared_ptr<spdlog::logger>& logger) {
            logger->flush();
        });
        throw std::runtime_error(message.str());
    }

    // Swapped, so a reader that takes no lock (GetAPIResource, IsMaterialized) never finds the buffer without a backing.
    std::swap(m_dataBuffer, backing);
    m_bufferSize = bufferSize;
    if (backing) {
        if (HasAnyDescriptorSlots()) {
            DescriptorHeapManager::GetInstance().RetireDescriptorSlots(DetachDescriptorSlotsForDeferredRelease());
        }
        DescriptorHeapManager::GetInstance().RetireBufferBacking(std::move(backing));
    }
    RefreshDescriptorContents();
    ApplyRelocationClass(GetGlobalResourceID());
    ++m_backingGeneration;
    LeaveBacking();
    if (m_dataBuffer) {
        TakeBacking(GetGlobalResourceID(), m_dataBuffer->GetAPIResource().GetHandle());
        OnBackingMaterialized();
    }
}

void BufferBase::CreateAndSetBacking(rhi::HeapType accessType, uint64_t bufferSize, bool unorderedAccess) {
    auto newBacking = GpuBufferBacking::CreateUnique(
        RequiredContentLifetime(),
        accessType,
        bufferSize,
        GetGlobalResourceID(),
        unorderedAccess,
        nullptr,
        false,
        BackingResourceFlags(),
        GetMemoryGroup());
    SetBacking(std::move(newBacking), bufferSize);
}

namespace {
    // D3D12 packs small buffers at 512-byte starts in a shared resource. A view counts its start in elements, so its element
    // size must divide 512.
    bool StartsOnPackedBuffer(rhi::BufferViewKind kind, uint32_t stride, rhi::Format format) {
        uint32_t unit = 4;
        if (kind == rhi::BufferViewKind::Structured) unit = stride;
        else if (kind == rhi::BufferViewKind::Typed) unit = rhi::FormatByteSize(format);
        return unit != 0 && 512u % unit == 0;
    }
}

rhi::ResourceFlags BufferBase::BackingResourceFlags() const {
    rhi::ResourceFlags flags = m_extraResourceFlags;
    if (!m_descriptorRequirements) return flags;
    const auto& r = *m_descriptorRequirements;
    bool own = false;
    if (r.createSRV && r.srvDesc.dimension == rhi::SrvDim::Buffer)
        own = own || !StartsOnPackedBuffer(r.srvDesc.buffer.kind, r.srvDesc.buffer.structureByteStride, r.srvDesc.formatOverride);
    if ((r.createUAV || r.createNonShaderVisibleUAV) && r.uavDesc.dimension == rhi::UavDim::Buffer) {
        own = own || !StartsOnPackedBuffer(r.uavDesc.buffer.kind, r.uavDesc.buffer.structureByteStride, r.uavDesc.formatOverride);
        own = own || r.uavCounterOffset != 0 || r.uavDesc.buffer.counterOffsetInBytes != 0;
    }
    if (own) flags |= rhi::RF_OwnResource;
    return flags;
}

void BufferBase::SetBackingName(const std::string& baseName, const std::string& suffix) {
    if (!m_dataBuffer) {
        return;
    }

    if (!suffix.empty()) {
        m_dataBuffer->SetName((baseName + ": " + suffix).c_str());
    }
    else {
        m_dataBuffer->SetName(baseName.c_str());
    }
}

void BufferBase::QueueResourceCopyFromOldBacking(uint64_t bytesToCopy) {
    if (!m_dataBuffer) {
        return;
    }

    auto oldBackingResource = ExternalBackingResource::CreateShared(std::move(m_dataBuffer));
    auto uploadService = RetainBufferUploadService();
    uploadService->QueueResourceCopy(shared_from_this(), oldBackingResource, bytesToCopy);
}

std::shared_ptr<org::runtime::IUploadService> BufferBase::RetainBufferUploadService() const {
    if (auto pinned = m_pinnedUploadService.lock()) return pinned;
    auto service = RetainUploadService();
    if (!service) throw std::runtime_error("Buffer upload service generation is unavailable");
    return service;
}

void BufferBase::UploadBufferData(const void* data, size_t size, org::runtime::UploadTarget target,
    size_t offset, const char* file, int line) const {
    RetainBufferUploadService()->UploadData(data, size, std::move(target), offset, file, line);
}

void BufferBase::NoteHeldBytes(uint64_t bytes) {
    std::scoped_lock lock(m_materializationMutex);
    ApplyMetadataToBacking(EntityComponentBundle().Set<MemoryStatisticsComponents::MemSizeBytes>({ bytes }));
}

void BufferBase::ApplyMetadataToBacking(const EntityComponentBundle& bundle) {
    if (m_dataBuffer) {
        m_dataBuffer->ApplyMetadataComponentBundle(bundle);
    }
}


} // namespace org
