#include <algorithm>
#include "OpenRenderGraph/Switches.h"
#include <format>

#include "RenderGraphInternal.h"
#include "RenderGraphPersistentState.h"
#include "Render/Runtime/RuntimeDevice.h"
#include "OpenRenderGraph/Runtime.h"
#include "OpenRenderGraph/ExternalClient.h"
#include "Resources/VersionedResource.h"

namespace org {

using namespace graph_internal;

namespace {
thread_local ResolverCaptureScope* t_resolverCaptures = nullptr;

struct UpdateProfile {
	std::map<std::string, std::pair<double, uint64_t>, std::less<>> rows;
	uint64_t updates = 0;
};
thread_local std::map<uint32_t, UpdateProfile>* t_updateProfiles = nullptr;
thread_local UpdateProfile* t_updateProfile = nullptr;
uint32_t UpdateProfileEvery() noexcept {
	static const uint32_t every = static_cast<uint32_t>(::org::runtime::SwitchNumber("ORG_UPDATE_PROFILE").value_or(0));
	return every;
}
}

bool UpdateProfileOn() noexcept { return UpdateProfileEvery() != 0 && t_updateProfile; }

void UpdateProfileAdd(const char* phase, std::string_view name, double microseconds) {
	if (!t_updateProfile) return;
	std::string key = phase;
	key += ' ';
	key += name;
	auto& row = t_updateProfile->rows[key];
	row.first += microseconds;
	++row.second;
}

ResolverCaptureScope::ResolverCaptureScope() : m_previous(t_resolverCaptures) { t_resolverCaptures = this; }
ResolverCaptureScope::~ResolverCaptureScope() { t_resolverCaptures = m_previous; }

std::shared_ptr<const ResolverDeclarationState> RenderGraph::CaptureResolverDeclarationState(const IResourceResolver& resolver) const {
	auto state = m_impl->m_resolverCaptureContext ? resolver.CaptureDeclarationState(*m_impl->m_resolverCaptureContext)
		: resolver.CaptureDeclarationState();
	auto* scope = t_resolverCaptures;
	if (!scope || !state || !state->dependencyIdentity) return state;
	for (const auto& captured : scope->m_captures)
		if (captured->dependencyIdentity == state->dependencyIdentity) return captured;
	scope->m_captures.push_back(state);
	return state;
}

namespace {
std::atomic_bool g_loggedLegacyPacketRecording{false};

}

namespace {
	constexpr uint64_t kFrameDAGResourceIndexEmptyKey = std::numeric_limits<uint64_t>::max();

	uint64_t MixFrameDAGResourceID(uint64_t value) noexcept {
		value ^= value >> 33;
		value *= 0xff51afd7ed558ccdull;
		value ^= value >> 33;
		value *= 0xc4ceb9fe1a85ec53ull;
		value ^= value >> 33;
		return value;
	}

	Resource* UnwrapDynamicResource(Resource* resource) noexcept {
		auto* current = resource;
		while (auto* dynamicResource = dynamic_cast<DynamicResource*>(current)) {
			auto backing = dynamicResource->GetResource();
			current = backing.get();
			if (!current) {
				break;
			}
		}
		return current;
	}

	BackedResource* TryGetBackedResource(Resource* resource) noexcept {
		return dynamic_cast<BackedResource*>(UnwrapDynamicResource(resource));
	}

	rhi::DescriptorSlot ResolveRTVSlot(Resource* resource, uint32_t mip, uint32_t slice) noexcept {
		if (!resource) {
			spdlog::error("RG RTV resolve: resource pointer is null");
			return {};
		}

		Resource* originalResource = resource;
		resource = UnwrapDynamicResource(resource);
		if (!resource) {
			spdlog::error(
				"RG RTV resolve: dynamic resource '{}' id={} unwrapped to null backing",
				originalResource->GetName(),
				originalResource->GetGlobalResourceID());
			return {};
		}

		if (auto* gir = dynamic_cast<GloballyIndexedResource*>(resource)) {
			if (!gir->HasRTV()) {
				spdlog::error(
					"RG RTV resolve: resource '{}' id={} has no RTV descriptors",
					resource->GetName(),
					resource->GetGlobalResourceID());
				return {};
			}
			return gir->GetRTVInfo(mip, slice).slot;
		}

		if (auto* externalTexture = dynamic_cast<ExternalTextureResource*>(resource)) {
			if (!externalTexture->HasHandle() || !externalTexture->HasRTVSlot()) {
				const auto handle = externalTexture->GetHandle();
				const auto rtvSlot = externalTexture->GetRTVSlot();
				spdlog::error(
					"RG RTV resolve: external texture '{}' id={} invalid backbuffer binding. handle=({}, {}) rtv=({}, {})",
					resource->GetName(),
					resource->GetGlobalResourceID(),
					handle.index,
					handle.generation,
					rtvSlot.heap.index,
					rtvSlot.index);
			}
			return externalTexture->GetRTVSlot();
		}

		spdlog::error(
			"RG RTV resolve: resource '{}' id={} type does not expose RTV descriptors",
			resource->GetName(),
			resource->GetGlobalResourceID());

		return {};
	}

	constexpr size_t QueueIndex(QueueKind queue) noexcept {
		return static_cast<size_t>(queue);
	}

	bool StatesExactlyEqual(const ResourceState& lhs, const ResourceState& rhs);
	bool IsWholeResourceRange(const RangeSpec& range, ResourceRegistry::RegistryHandle resource);
	bool TryGetWholeResourceTrackerState(const SymbolicTracker& tracker, ResourceState& outState);

	uint64_t HashCombine64(uint64_t seed, uint64_t value) noexcept {
		seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
		return seed;
	}

	uint64_t HashString64(std::string_view value) noexcept {
		uint64_t hash = 0xcbf29ce484222325ull;
		for (char c : value) {
			hash ^= static_cast<uint8_t>(c);
			hash *= 0x100000001b3ull;
		}
		return hash;
	}

	const char* AutoAliasModeToString(AutoAliasMode mode) noexcept {
		switch (mode) {
		case AutoAliasMode::Off: return "Off";
		case AutoAliasMode::Conservative: return "Conservative";
		case AutoAliasMode::Balanced: return "Balanced";
		case AutoAliasMode::Aggressive: return "Aggressive";
		default: return "Unknown";
		}
	}

	std::string PassRunMaskToString(PassRunMask mask) {
		switch (mask) {
		case PassRunMask::None: return "None";
		case PassRunMask::Immediate: return "Immediate";
		case PassRunMask::Retained: return "Retained";
		case PassRunMask::Both: return "Both";
		default: return std::to_string(static_cast<unsigned int>(to_u8(mask)));
		}
	}

	std::string FormatRangeSpec(const RangeSpec& range) {
		std::ostringstream oss;
		oss << "mip=[" << range.mipLower.ToString() << ".." << range.mipUpper.ToString()
			<< "] slice=[" << range.sliceLower.ToString() << ".." << range.sliceUpper.ToString() << "]";
		return oss.str();
	}
}


RenderGraph::Impl::PassView RenderGraph::Impl::GetPassView(const AnyPassAndResources& pr) {
	PassView v{};
	if (pr.type == PassType::Render) {
		const auto& p = std::get<RenderPassAndResources>(pr.pass);
		v.reqs = GetFrameRequirementsSpan(p.resources);
		v.internalTransitions = &p.resources.internalTransitions;
	}
	return v;
}


bool ResolveFirstMipSlice(ResourceRegistry::RegistryHandle r, RangeSpec range, uint32_t& outMip, uint32_t& outSlice) noexcept
{
	const uint32_t totalMips = r.GetNumMipLevels();
	const uint32_t totalSlices = r.GetArraySize();
	if (totalMips == 0 || totalSlices == 0) return false;

	SubresourceRange sr = ResolveRangeSpec(range, totalMips, totalSlices);
	if (sr.isEmpty()) return false;

	outMip = sr.firstMip;
	outSlice = sr.firstSlice;
	return true;
}

RenderGraph::Impl::Impl(RenderGraph& graph, std::shared_ptr<Runtime> runtime)
	: m_graph(graph), m_compilerState(std::make_unique<CompilerState>()), m_runtime(std::move(runtime)) {}

RenderGraph::Impl::~Impl() = default;

Runtime& RenderGraph::GetRuntime() const noexcept { return *m_impl->m_runtime; }
const DeviceRegistry& RenderGraph::GetDeviceRegistry() const noexcept { return m_impl->m_backendDevices; }
DeviceInstanceId RenderGraph::GetPrimaryDeviceInstance() const noexcept { return m_impl->m_backendDevices.PrimaryId(); }
void RenderGraph::SetGpuPassRangeCallbacks(GpuPassRangeBegin begin, GpuPassRangeEnd end) {
	m_impl->m_gpuPassRangeBegin = std::move(begin);
	m_impl->m_gpuPassRangeEnd = std::move(end);
}
const PersistentExecuteTimings& RenderGraph::LastPersistentExecuteTimings() const noexcept { return m_impl->m_lastPersistentExecuteTimings; }
const PersistentUpdateTimings& RenderGraph::LastPersistentUpdateTimings() const noexcept { return m_impl->m_lastPersistentUpdateTimings; }
const KeptRun& RenderGraph::LastKeptRun() const noexcept { return m_impl->m_lastKeptRun; }
void RenderGraph::SetKeptRecordingAudit(uint32_t everyN) noexcept { m_impl->m_keptAuditEvery = everyN; }
uint32_t RenderGraph::KeptRecordingAudit() const noexcept { return m_impl->m_keptAuditEvery; }
void RenderGraph::SetKeptBatchReuse(bool on) noexcept { m_impl->m_keptBatchReuse = on; }
bool RenderGraph::KeptBatchReuse() const noexcept { return m_impl->m_keptBatchReuse; }
void RenderGraph::SetKeptStateStore(std::shared_ptr<KeptStateStore> store) { if (store) m_impl->m_keptState = std::move(store); }
const std::shared_ptr<KeptStateStore>& RenderGraph::GetKeptStateStore() const noexcept { return m_impl->m_keptState; }
void RenderGraph::SetRenderExtent(RenderExtent extent) noexcept { m_impl->m_renderExtent = extent; }
RenderGraph::RenderExtent RenderGraph::GetRenderExtent() const noexcept { return m_impl->m_renderExtent; }
void RenderGraph::SetSharingChangePolicy(SharingChangePolicy policy) noexcept { m_impl->m_sharingChangePolicy = policy; }
RenderGraph::SharingChangePolicy RenderGraph::GetSharingChangePolicy() const noexcept { return m_impl->m_sharingChangePolicy; }
void RenderGraph::SetFrameWaitTimeline(std::shared_ptr<rhi::TimelinePtr> timeline) { m_impl->m_frameWaitTimeline = std::move(timeline); }
bool RenderGraph::HasFrameWaitTimeline() const noexcept { return m_impl->m_frameWaitTimeline && *m_impl->m_frameWaitTimeline; }
void RenderGraph::SetFrameWaitValue(uint64_t value) noexcept { m_impl->m_frameWaitValue = value; }
void RenderGraph::SetScopedFrameWait(bool scoped) noexcept { m_impl->m_scopedFrameWait = scoped; }
bool RenderGraph::ScopedFrameWait() const noexcept { return m_impl->m_scopedFrameWait; }
std::shared_ptr<const RenderGraph::DeclaredVersions> RenderGraph::PersistentDeclaredVersions() const noexcept { return m_impl->m_declaredVersions; }
void RenderGraph::SetExternalQueueBoundary(ExternalQueueBoundary boundary) noexcept { m_impl->m_externalQueueBoundary = boundary; }
ExternalQueueBoundary RenderGraph::GetExternalQueueBoundary() const noexcept { return m_impl->m_externalQueueBoundary; }
std::optional<RenderGraph::PresentDependency> RenderGraph::GetLastPresentDependency() const noexcept { return m_impl->m_lastPresentDependency; }
void RenderGraph::SetPresentPass(std::string name) { m_impl->m_presentPass = std::move(name); }
const std::string& RenderGraph::GetPresentPass() const noexcept { return m_impl->m_presentPass; }
bool RenderGraph::IsSwapchainResource(const Resource* resource) const noexcept { return resource && resource == m_impl->m_swapchain.get(); }
const std::shared_ptr<const IVersionedResource>& RenderGraph::SwapchainVersions() const noexcept { return m_impl->m_swapchainVersions; }
org::memory::SnapshotProvider& RenderGraph::GetMemorySnapshotProvider() { return m_impl->m_memorySnapshotProvider; }
const org::memory::SnapshotProvider& RenderGraph::GetMemorySnapshotProvider() const { return m_impl->m_memorySnapshotProvider; }
void RenderGraph::WriteVramUsageDebugDumpNow(uint32_t frameIndex) const { m_impl->WriteVramUsageDebugDump(frameIndex); }
void RenderGraph::SetStatisticsService(std::shared_ptr<org::runtime::IStatisticsService> service) { m_impl->m_statisticsService = std::move(service); }
void RenderGraph::SetDrivesFrameServices(bool drives) {
	m_impl->m_drivesFrameServices = drives;
	if (!drives) m_impl->m_statisticsService.reset();
}
bool RenderGraph::DrivesFrameServices() const noexcept { return m_impl->m_drivesFrameServices; }
org::runtime::IStatisticsService* RenderGraph::GetStatisticsService() { return m_impl->m_statisticsService.get(); }
const org::runtime::IStatisticsService* RenderGraph::GetStatisticsService() const { return m_impl->m_statisticsService.get(); }
void RenderGraph::SetUploadService(std::shared_ptr<org::runtime::IUploadService> service) { m_impl->m_uploadService = std::move(service); }
org::runtime::IUploadService* RenderGraph::GetUploadService() { return m_impl->m_uploadService.get(); }
const org::runtime::IUploadService* RenderGraph::GetUploadService() const { return m_impl->m_uploadService.get(); }
std::shared_ptr<org::runtime::IUploadService> RenderGraph::RetainUploadService() const { return m_impl->m_uploadService; }
void RenderGraph::SetDescriptorService(std::shared_ptr<org::runtime::IDescriptorService> service) { m_impl->m_descriptorService = std::move(service); }
org::runtime::IDescriptorService* RenderGraph::GetDescriptorService() { return m_impl->m_descriptorService.get(); }
const org::runtime::IDescriptorService* RenderGraph::GetDescriptorService() const { return m_impl->m_descriptorService.get(); }
std::shared_ptr<org::runtime::IDescriptorService> RenderGraph::RetainDescriptorService() const { return m_impl->m_descriptorService; }
void RenderGraph::SetRenderGraphSettingsService(std::shared_ptr<org::runtime::IRenderGraphSettingsService> service) { m_impl->m_renderGraphSettingsService = std::move(service); }
org::runtime::IRenderGraphSettingsService* RenderGraph::GetRenderGraphSettingsService() { return m_impl->m_renderGraphSettingsService.get(); }
const org::runtime::IRenderGraphSettingsService* RenderGraph::GetRenderGraphSettingsService() const { return m_impl->m_renderGraphSettingsService.get(); }
void RenderGraph::SetTaskService(std::shared_ptr<org::runtime::ITaskService> service) {
	m_impl->m_taskService = std::move(service);
}
org::runtime::ITaskService* RenderGraph::GetTaskService() { return m_impl->m_taskService.get(); }
const org::runtime::ITaskService* RenderGraph::GetTaskService() const { return m_impl->m_taskService.get(); }
void RenderGraph::SetStructuralMaterializeCheckpointCallback(std::function<void(std::string_view)> callback) {
	m_impl->m_structuralMaterializeCheckpointCallback = std::move(callback);
}
void RenderGraph::SetStructuralMaterializeResourceCheckpointCallback(std::function<void(std::string_view, std::string_view)> callback) {
	m_impl->m_structuralMaterializeResourceCheckpointCallback = std::move(callback);
}
std::shared_ptr<Resource> RenderGraph::RegisteredResource(ResourceIdentifier const& rid) const { return m_impl->_registry.RequestShared(m_impl->ToHostIdentifier(rid)); }
ResourceRegistry& RenderGraph::GetResourceRegistry() noexcept { return m_impl->_registry; }
size_t RenderGraph::PassBuilderCount() const noexcept { return m_impl->m_passBuilderOrder.size(); }
uint8_t RenderGraph::GetMinimumAutomaticSchedulingQueues(QueueKind kind) const noexcept {
	return m_impl->m_minAutomaticSchedulingQueuesByKind[static_cast<size_t>(kind)];
}
const QueueRegistry& RenderGraph::GetQueueRegistry() const noexcept { return m_impl->m_queueRegistry; }
QueueRegistry& RenderGraph::GetQueueRegistry() noexcept { return m_impl->m_queueRegistry; }
void RenderGraph::SetSharedQueueTimelines(std::vector<SharedQueueTimeline> timelines) { m_impl->m_sharedQueueTimelines = std::move(timelines); }
void RenderGraph::SetPassEpochFilter(uint32_t epoch) noexcept { m_impl->m_passEpochFilter = epoch; }
uint32_t RenderGraph::PassEpochFilter() const noexcept { return m_impl->m_passEpochFilter; }
void RenderGraph::SetRecordingTag(const RecordingTagKey& key, std::shared_ptr<const void> tag) {
	const org::RecordingTags& now = m_impl->m_recordingTags ? *m_impl->m_recordingTags : org::RecordingTags{};
	m_impl->m_recordingTags = std::make_shared<const org::RecordingTags>(now.With(key, std::move(tag)));
}
const void* RenderGraph::RecordingTag(const RecordingTagKey& key) const noexcept { return m_impl->m_recordingTags ? m_impl->m_recordingTags->Find(key) : nullptr; }
const std::shared_ptr<const org::RecordingTags>& RenderGraph::RecordingTagSet() const noexcept { return m_impl->m_recordingTags; }
bool RenderGraph::PassEpochInHostStream() const noexcept { return m_impl->IsExternalPersistentEpoch(m_impl->m_passEpochFilter); }
bool RenderGraph::PassEpochRecordsAtExecution() const noexcept { return PassEpochInHostStream() || m_impl->m_inlineAtExecution; }

RenderGraph::RenderGraph(std::shared_ptr<Runtime> runtime) : m_impl(std::make_unique<Impl>(*this, std::move(runtime))) {
	if (!m_impl->m_runtime) throw std::invalid_argument("RenderGraph requires a runtime");
	m_impl->m_compilerState->synchronousCompileWorkspace.SetScheduleCache(m_impl->m_runtime->Schedules());
	m_impl->m_backendDevices.RegisterPrimary(m_impl->m_runtime->Backend(), m_impl->m_runtime->Device());

	auto MakeDefaultImmediateDispatch = [&]() noexcept -> org::imm::ImmediateDispatch
		{
			org::imm::ImmediateDispatch d{};
			d.user = this;

			d.GetResourceHandle = [](RenderGraph* user, ResourceRegistry::RegistryHandle r) noexcept -> rhi::ResourceHandle {
				Resource* ptr;
				if (r.IsEphemeral()) {
					ptr = r.GetEphemeralPtr();
				}
				else {
					ptr = user->Internals()._registry.Resolve(r);
				}
				return ptr ? ptr->GetAPIResource().GetHandle() : rhi::ResourceHandle{};
				};

			d.GetRTV = +[](RenderGraph* user, ResourceRegistry::RegistryHandle r, RangeSpec range) noexcept -> rhi::DescriptorSlot {
				Resource* resource = r.IsEphemeral() ? r.GetEphemeralPtr() : user->Internals()._registry.Resolve(r);

				uint32_t mip = 0, slice = 0;
				if (!ResolveFirstMipSlice(r, range, mip, slice)) return {};

				return ResolveRTVSlot(resource, mip, slice);
				};

			d.GetDSV = +[](RenderGraph* user, ResourceRegistry::RegistryHandle r, RangeSpec range) noexcept -> rhi::DescriptorSlot {
				Resource* resource = r.IsEphemeral() ? r.GetEphemeralPtr() : user->Internals()._registry.Resolve(r);
				auto* gir = dynamic_cast<GloballyIndexedResource*>(resource);
				if (!gir || !gir->HasDSV()) return {};

				uint32_t mip = 0, slice = 0;
				if (!ResolveFirstMipSlice(r, range, mip, slice)) return {};

				return gir->GetDSVInfo(mip, slice).slot;
				};

			d.GetUavClearInfo = +[](RenderGraph* user, ResourceRegistry::RegistryHandle r, RangeSpec range, rhi::UavClearInfo& out) noexcept -> bool {
				Resource* resource = r.IsEphemeral() ? r.GetEphemeralPtr() : user->Internals()._registry.Resolve(r);
				auto* gir = dynamic_cast<GloballyIndexedResource*>(resource);

				// DX12 path requires both a shader-visible and CPU-visible UAV descriptor.
				if (!gir || !gir->HasUAVShaderVisible() || !gir->HasUAVNonShaderVisible()) return false;

				uint32_t mip = 0, slice = 0;
				if (!ResolveFirstMipSlice(r, range, mip, slice)) return false;

				out.shaderVisible = gir->GetUAVShaderVisibleInfo(mip, slice).slot;
				out.cpuVisible = gir->GetUAVNonShaderVisibleInfo(mip, slice).slot;

				out.resource = gir->GetAPIResource();

				return true;
				};

			return d;
		};

	m_impl->m_immediateDispatch = MakeDefaultImmediateDispatch();
	UseRuntimeServices();
	for (auto& entry : m_impl->m_masterPassList) {
		std::visit([&](auto& obj) {
			using T = std::decay_t<decltype(obj)>;
			if constexpr (!std::is_same_v<T, std::monostate>) {
				if (obj.pass) obj.pass->ConfigureRuntimeServices(m_impl->m_uploadService, m_impl->m_descriptorService);
			}
		}, entry.pass);
	}
}

DeviceInstanceId RenderGraph::RegisterBackendDevice(rhi::Backend backend, rhi::Device device) {
	if (!device || backend == rhi::Backend::Null) {
		throw std::invalid_argument("RegisterBackendDevice requires a valid backend device");
	}
	const auto id = m_impl->m_backendDevices.Register(backend, device);
	DescriptorHeapManager::GetInstance().RegisterBackend(id, device);
	m_impl->m_runtime->RegisterDevice(device, backend);
	return id;
}

RenderGraph::~RenderGraph() {
	m_impl->ShutdownOwnedState();
}

void RenderGraph::StopFrameProduction() {
    BT_ZONE_SCOPE("ORG.Frame.StopProduction");
    CancelFrameProduction();
    if (m_impl->m_compilerState->persistentBuildScope) m_impl->m_compilerState->persistentBuildScope->Wait();
    m_impl->m_compilerState->persistentBuildScope.reset();
    if (m_impl->m_compilerState->frameWorkerScope) m_impl->m_compilerState->frameWorkerScope->Wait();
    m_impl->m_compilerState->frameWorkerScope.reset();
    if (m_impl->m_compilerState->ownershipRetirementScope) m_impl->m_compilerState->ownershipRetirementScope->Wait();
    m_impl->m_compilerState->ownershipRetirementScope.reset();
}

void RenderGraph::CancelFrameProduction() noexcept {
    auto& compiler = *m_impl->m_compilerState;
    compiler.frameProductionStopped = true;
    // A structural build already running stops at its next check.
    if (compiler.persistent && compiler.persistent->pending) compiler.persistent->pending->cancelled.store(true, std::memory_order_relaxed);
    if (compiler.persistentBuildScope) compiler.persistentBuildScope->Cancel();
    if (compiler.frameWorkerScope) compiler.frameWorkerScope->Cancel();
    // The retirements are never dropped: each releases what a finished frame owned.
}

uint32_t RenderGraph::FrameProductionBusy() const noexcept {
    const auto& compiler = *m_impl->m_compilerState;
    uint32_t busy = 0;
    if (compiler.persistentBuildScope && !compiler.persistentBuildScope->Idle()) busy |= kFrameProductionBuild;
    if (compiler.frameWorkerScope && !compiler.frameWorkerScope->Idle()) busy |= kFrameProductionWorker;
    if (compiler.ownershipRetirementScope && !compiler.ownershipRetirementScope->Idle()) busy |= kFrameProductionRetirement;
    return busy;
}

void RenderGraph::ShutdownTaskWorkers() {
    StopFrameProduction();
	if (m_impl->m_externalClient) m_impl->m_externalClient->ShutdownTaskWorkers();
	if (m_impl->m_relocationClient) m_impl->m_relocationClient->ShutdownTaskWorkers();
	m_impl->m_queueRegistry.ShutdownTaskWorkers();
	m_impl->m_taskService.reset();
}

void RenderGraph::UseRuntimeServices() {
	if (!m_impl->m_statisticsService && m_impl->m_drivesFrameServices) m_impl->m_statisticsService = m_impl->m_runtime->Statistics();
	if (!m_impl->m_uploadService) m_impl->m_uploadService = m_impl->m_runtime->Uploads();
	if (!m_impl->m_descriptorService) m_impl->m_descriptorService = m_impl->m_runtime->Descriptors();
	if (!m_impl->m_renderGraphSettingsService) m_impl->m_renderGraphSettingsService = m_impl->m_runtime->Settings();
	if (!m_impl->m_taskService) m_impl->m_taskService = m_impl->m_runtime->Tasks();
}

namespace {
// The swapchain wrapper as a versioned resource. Its version for a preparation is the image the wrapper points at then. It
// keeps no image itself, so the host can release the images when it resizes the swapchain.
class SwapchainImageVersions final : public IVersionedResource {
public:
	explicit SwapchainImageVersions(std::shared_ptr<DynamicResource> wrapper) : m_wrapper(std::move(wrapper)) {}
	const void* Key() const noexcept override { return m_wrapper.get(); }
	uint64_t SlotID() const noexcept override { return m_wrapper->GetSchedulingResourceID(); }
	std::shared_ptr<const ResourceVersion> SelectVersion(const ResolverCaptureContext*) const override {
		auto image = m_wrapper->GetResource();
		if (!image) return nullptr;
		auto version = std::make_shared<ResourceVersion>();
		version->resource = std::move(image);
		return version;
	}
	bool PerFrame() const noexcept override { return true; }
private:
	std::shared_ptr<DynamicResource> m_wrapper;
};
}

void RenderGraph::SetSwapchainResource(std::shared_ptr<Resource> resource) {
	auto wrapper = std::dynamic_pointer_cast<DynamicResource>(resource);
	if (resource && !wrapper) throw std::invalid_argument("The swapchain resource must be a DynamicResource");
	m_impl->m_swapchainVersions = wrapper ? std::make_shared<const SwapchainImageVersions>(std::move(wrapper)) : nullptr;
	m_impl->m_swapchain = std::move(resource);
}

std::unique_ptr<ExternalClient> RenderGraph::Impl::MakeExternalClient(const char* name, size_t capacity) const {
	ExternalClient::Desc desc;
	desc.runtime = m_runtime;
	desc.name = name;
	desc.capacity = capacity;
	desc.entryFullBarrier = m_externalQueueBoundary.entry;
	for (size_t slot = 0; slot < m_queueRegistry.SlotCount(); ++slot) {
		const auto index = static_cast<QueueSlotIndex>(static_cast<uint32_t>(slot));
		const auto kind = m_queueRegistry.GetKind(index);
		desc.queues.push_back({m_queueRegistry.GetQueue(index), kind == QueueKind::Graphics ? rhi::QueueKind::Graphics
			: kind == QueueKind::Compute ? rhi::QueueKind::Compute : rhi::QueueKind::Copy});
	}
	return std::make_unique<ExternalClient>(std::move(desc));
}

uint32_t RenderGraph::Impl::ExternalClientSlots() {
	ExternalClient* client = nullptr;
	{
		std::lock_guard lock(m_externalClientMutex);
		client = m_externalClient.get();
	}
	return client ? client->UsedSlots() : 0;
}

void RenderGraph::Impl::SetExternalSubmitRouter(std::shared_ptr<ExternalSubmitRouter> router) {
	std::lock_guard lock(m_externalClientMutex);
	m_externalRouter = std::move(router);
	if (m_externalClient) m_externalClient->SetRouter(m_externalRouter);
}

ExternalClient& RenderGraph::GetExternalClient() {
	std::lock_guard lock(m_impl->m_externalClientMutex);
	if (!m_impl->m_externalClient) {
		if (!m_impl->m_queueRegistry.SlotCount()) throw std::logic_error("RenderGraph::GetExternalClient called before Setup");
		m_impl->m_externalClient = m_impl->MakeExternalClient("ORG.External", 64);
		if (m_impl->m_externalRouter) m_impl->m_externalClient->SetRouter(m_impl->m_externalRouter);
	}
	return *m_impl->m_externalClient;
}

ExternalClient& RenderGraph::GetRelocationClient() {
	std::lock_guard lock(m_impl->m_externalClientMutex);
	if (!m_impl->m_relocationClient) {
		if (!m_impl->m_queueRegistry.SlotCount()) throw std::logic_error("RenderGraph::GetRelocationClient called before Setup");
		m_impl->m_relocationClient = m_impl->MakeExternalClient("ORG.Relocation", 256);
	}
	return *m_impl->m_relocationClient;
}

void RenderGraph::Impl::ShutdownOwnedState() {
	m_graph.ShutdownTaskWorkers();
	// It waits for its submissions and retires its timelines.
	m_externalClient.reset();
	m_relocationClient.reset();
    m_resolverCaptureContext.reset();
	m_masterPassList.clear();
	renderPassesByName.clear();
	resourcesByID.clear();
	resourcesByName.clear();
	m_transientFrameResourcesByID.clear();
	m_dynamicResourcesByStableID.clear();
	m_transientFrameResourcesByName.clear();

	m_passBuilderOrder.clear();
	m_passNamesSeenThisReset.clear();
	m_passBuildersByName.clear();
	m_extensions.clear();
    m_extensionRegistrationIds.clear();
	m_extensionBindingScopes.clear();
	m_moduleBindingsActive = false;
	m_moduleSlotAliasesByHost.clear();
	_providerMap.clear();
	m_providerKeysByHostName.clear();
	_providers.clear();
	m_graph._resolverMap.clear();
	_registry = ResourceRegistry();
	++m_resourceRegistryGeneration;
	m_resolverHandleCache.clear();

	// Its queue timelines go with it: what was submitted on them completes first, and the runtime's ledgers stop waiting on them.
	for (size_t i = 0; i < m_queueRegistry.SlotCount(); ++i) {
		const auto slot = static_cast<QueueSlotIndex>(static_cast<uint8_t>(i));
		const auto fence = m_queueRegistry.GetFenceOwner(slot);
		if (!fence || !fence->Get() || m_queueRegistry.SharesTimeline(slot)) continue;
		if (const auto next = m_queueRegistry.GetCurrentFenceValue(slot); next > 1) fence->Get().HostWait(next - 1);
		m_runtime->Sequencer()->RetireTimeline(m_runtime->TimelineIdentity(fence->Get()));
		m_runtime->NoteTimelineDestroyed(fence->Get());
	}
	// The queues the graph made go with it: the runtime's frontier stops covering them.
	for (size_t i = 0; i < m_queueRegistry.SlotCount(); ++i) {
		const auto slot = static_cast<QueueSlotIndex>(static_cast<uint8_t>(i));
		if (m_queueRegistry.OwnsQueue(slot)) m_runtime->UnregisterQueue(m_queueRegistry.GetQueue(slot));
	}
	m_queueRegistry.Clear();

	m_statisticsService.reset();
	// Keep service generations alive across graph rebuilds; existing pass
	// objects may still be initialized before the successor setup boundary.
	m_renderGraphSettingsService.reset();
}

void RenderGraph::Impl::MaterializeReferencedResources(
	const std::vector<ResourceRequirement>& resourceRequirements,
	const std::vector<std::pair<ResourceHandleAndRange, ResourceState>>& internalTransitions,
	std::string_view debugPassName)
{
	auto materializeIfNeeded = [&](const ResourceRegistry::RegistryHandle& handle) {
		if (handle.IsEphemeral()) {
			return;
		}

		auto resource = _registry.Resolve(handle);
		if (!resource) {
			return;
		}
		resource = UnwrapDynamicResource(resource);
		if (!resource) {
			return;
		}

		auto texture = dynamic_cast<PixelBuffer*>(resource);
		if (texture) {
			if (texture->IsMaterialized()) {
				return;
			}

			if (texture->GetDescription().allowAlias) {
				// Alias placement is frame-dependent and produced later in CompileFrame.
				// Defer materialization until RenderGraph::Impl::MaterializeUnmaterializedResources,
				// after BuildAliasPlanAfterDag has produced placement options.
				return;
			}

			texture->Materialize();
			if (m_structuralMaterializeResourceCheckpointCallback && !debugPassName.empty()) {
				m_structuralMaterializeResourceCheckpointCallback(debugPassName, texture->GetName());
			}
			return;
		}

		auto buffer = dynamic_cast<BufferBase*>(resource);
		if (buffer) {
			if (buffer->IsMaterialized()) {
				return;
			}

			if (buffer->IsAliasingAllowed()) {
				return;
			}

			buffer->Materialize();
			if (m_structuralMaterializeResourceCheckpointCallback && !debugPassName.empty()) {
				m_structuralMaterializeResourceCheckpointCallback(debugPassName, buffer->GetName());
			}
		}
	};

	for (auto const& req : resourceRequirements) {
		materializeIfNeeded(req.resourceHandleAndRange.resource);
	}

	for (auto const& transition : internalTransitions) {
		materializeIfNeeded(transition.first.resource);
	}
}

std::vector<std::shared_ptr<Resource>> RenderGraph::Impl::CaptureRetainedAnonymousKeepAlive(
	const std::vector<ResourceRequirement>& resourceRequirements,
	const std::vector<std::pair<ResourceHandleAndRange, ResourceState>>& internalTransitions) const
{
	std::vector<std::shared_ptr<Resource>> keepAlive;
	std::unordered_set<uint64_t> seenResourceIDs;
	seenResourceIDs.reserve(resourceRequirements.size() + internalTransitions.size());

	auto maybeCapture = [&](const ResourceRegistry::RegistryHandle& handle) {
		if (handle.IsEphemeral() || !_registry.IsAnonymous(handle)) {
			return;
		}

		const Resource* resource = _registry.Resolve(handle);
		if (!resource) {
			return;
		}

		auto shared = std::const_pointer_cast<Resource>(resource->weak_from_this().lock());
		if (!shared) {
			return;
		}

		if (!seenResourceIDs.insert(shared->GetGlobalResourceID()).second) {
			return;
		}

		keepAlive.push_back(std::move(shared));
	};

	for (const auto& req : resourceRequirements) {
		maybeCapture(req.resourceHandleAndRange.resource);
	}

	for (const auto& transition : internalTransitions) {
		maybeCapture(transition.first.resource);
	}

	return keepAlive;
}


void RenderGraph::RegisterExtension(std::unique_ptr<IRenderGraphExtension> ext, std::optional<std::string_view> id, ModuleBindings bindings) {
	if (!ext) return;

    auto* extPtr = ext.get();
	const auto& incomingType = typeid(*extPtr);
    const std::string registrationId = id.has_value()
        ? std::string(*id)
        : std::string(incomingType.name());

	for (const auto& existingId : m_impl->m_extensionRegistrationIds) {
		if (existingId == registrationId) {
			spdlog::error("Duplicate RenderGraph extension registration: {}", registrationId);
			throw std::runtime_error("Duplicate RenderGraph extension registration");
		}
	}

	// A module's manifest and bindings become one scope, which the extension's passes share. An extension with neither gets
	// none, and its names are used as they are.
	std::shared_ptr<const ModuleBindingScope> scope;
	const ModuleManifest* manifest = ext->GetManifest();
	if (manifest) ValidateModuleManifest(*manifest);
	ValidateSuppliedExports(manifest, bindings, registrationId);
	if (manifest || !bindings.Empty()) {
		scope = std::make_shared<const ModuleBindingScope>(registrationId, std::move(bindings),
			manifest ? std::optional<ModuleManifest>(*manifest) : std::nullopt);
	}
	if (scope) m_impl->NoteModuleExports(scope);

	// Let the extension see the current registry immediately.
	ext->OnRegistryReset(&m_impl->_registry);
	m_impl->m_extensions.push_back(std::move(ext));
    try {
        m_impl->m_extensionRegistrationIds.push_back(registrationId);
		try {
			m_impl->m_extensionBindingScopes.push_back(scope);
		}
		catch (...) {
			m_impl->m_extensionRegistrationIds.pop_back();
			throw;
		}
    }
    catch (...) {
        m_impl->m_extensions.pop_back();
        throw;
    }
	if (scope && scope->Translates()) {
		m_impl->m_moduleBindingsActive = true;
		m_impl->AddShaderSlotAliases(scope->Bindings());
	}
	// A module with exports needs its scope applied while it registers, so the graph knows who registers an export.
	if (scope && scope->Manifest() && !scope->Manifest()->exports.empty()) m_impl->m_moduleBindingsActive = true;
}

void RenderGraph::Impl::NoteModuleExports(const std::shared_ptr<const ModuleBindingScope>& scope) {
	const auto* manifest = scope->Manifest();
	if (!manifest) return;
	for (const auto& entry : manifest->exports) {
		const std::string hostName = scope->ExportHostName(entry);
		// Bound to nothing: the host does not want it under any name.
		if (hostName.empty()) continue;
		const ResourceIdentifier hostId{ hostName };
		if (const auto found = m_exportOwners.find(hostId); found != m_exportOwners.end()) {
			const std::string message = scope->Describe() + ": export '" + entry.logical + "' is host resource '" + hostName
				+ "', which " + found->second.scope->Describe() + " exports too (as '" + found->second.logical
				+ "'). Bind one of them to another host name.";
			spdlog::error("{}", message);
			throw std::runtime_error(message);
		}
		m_exportOwners.emplace(hostId, ExportOwner{ scope, entry.logical, scope->IsSupplied(entry.logical) });
	}
}

void RenderGraph::Impl::CheckExportRegistrant(ResourceIdentifier const& hostId) const {
	if (m_exportOwners.empty()) return;
	const auto found = m_exportOwners.find(hostId);
	if (found == m_exportOwners.end()) return;
	const auto& owner = found->second;
	const auto* active = detail::ActiveModuleBindingScope(&m_graph);
	const bool byOwner = active && active->ExtensionId() == owner.scope->ExtensionId();
	if (owner.supplied == !byOwner) return;
	const std::string registrant = active ? active->Describe() : std::string("the host (no module scope applied)");
	const std::string message = owner.supplied
		? owner.scope->Describe() + " registers its export '" + owner.logical + "' (host resource '" + hostId.ToString()
			+ "'), but the host supplies it (ModuleBindings::supplied). Only the host registers a supplied export."
		: registrant + " registers host resource '" + hostId.ToString() + "', which is export '" + owner.logical + "' of "
			+ owner.scope->Describe() + ". The module makes it. To make it in the host instead, list it in the module's "
			+ "ModuleBindings::supplied.";
	spdlog::error("{}", message);
	throw std::runtime_error(message);
}

std::string RenderGraph::Impl::MissingExportMessage(ResourceIdentifier const& hostId) const {
	if (m_exportOwners.empty()) return {};
	const auto found = m_exportOwners.find(hostId);
	if (found == m_exportOwners.end()) return {};
	const auto& owner = found->second;
	return owner.scope->Describe() + ": export '" + owner.logical + "' (host resource '" + hostId.ToString() + "') is not registered. "
		+ (owner.supplied ? "The host supplies it (ModuleBindings::supplied), so the host must register it."
			: "The module makes it: the extension provides it as an IResourceProvider, or registers it itself.");
}

void RenderGraph::Impl::ValidateModuleExports() const {
	for (const auto& [hostId, owner] : m_exportOwners) {
		if (owner.supplied || HostNameAvailable(hostId)) continue;
		const std::string message = MissingExportMessage(hostId);
		spdlog::error("{}", message);
		throw std::runtime_error(message);
	}
}

const std::string& RenderGraph::ExtensionRegistrationId(const IRenderGraphExtension& extension) const {
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index)
		if (m_impl->m_extensions[index].get() == &extension && index < m_impl->m_extensionRegistrationIds.size()) return m_impl->m_extensionRegistrationIds[index];
	// An extension a host wraps asks from inside a call the graph makes into the wrapper.
	if (const auto* active = detail::ActiveModuleBindingScope(this)) return active->ExtensionId();
	throw std::logic_error("RenderGraph::ExtensionRegistrationId: the graph does not hold this extension");
}

void RenderGraph::Impl::AddShaderSlotAliases(const ModuleBindings& bindings) {
	for (const auto& [logical, host] : bindings.resources) {
		if (host.empty() || host == logical) continue;
		auto& aliases = m_moduleSlotAliasesByHost[ResourceIdentifier{ host }.hash];
		const size_t logicalHash = ResourceIdentifier{ logical }.hash;
		if (std::find(aliases.begin(), aliases.end(), logicalHash) == aliases.end()) aliases.push_back(logicalHash);
	}
}

std::vector<size_t> RenderGraph::Impl::ShaderSlotAliases(const ResourceIdentifier& id) const {
	std::vector<size_t> aliases;
	if (!m_moduleBindingsActive && m_moduleSlotAliasesByHost.empty()) return aliases;
	if (const auto* scope = detail::ActiveModuleBindingScope(&m_graph))
		if (const auto host = scope->MappedHostName(id.name); host && !host->empty() && *host != id.name)
			aliases.push_back(ResourceIdentifier{ *host }.hash);
	if (const auto found = m_moduleSlotAliasesByHost.find(id.hash); found != m_moduleSlotAliasesByHost.end())
		for (const size_t alias : found->second)
			if (alias != id.hash && std::find(aliases.begin(), aliases.end(), alias) == aliases.end()) aliases.push_back(alias);
	return aliases;
}

std::shared_ptr<const ModuleBindingScope> RenderGraph::ModuleBindingScopeOf(const IRenderGraphExtension& extension) const {
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index)
		if (m_impl->m_extensions[index].get() == &extension) return index < m_impl->m_extensionBindingScopes.size() ? m_impl->m_extensionBindingScopes[index] : nullptr;
	if (const auto* active = detail::ActiveModuleBindingScope(this)) {
		for (const auto& scope : m_impl->m_extensionBindingScopes)
			if (scope.get() == active) return scope;
	}
	return nullptr;
}

bool RenderGraph::IsModuleImportBound(const IRenderGraphExtension& extension, std::string_view logical) const {
	const auto bound = [&](const ModuleBindingScope* scope) {
		std::string hostName(logical);
		if (scope) {
			if (const auto mapped = scope->MappedHostName(logical)) hostName = std::string(*mapped);
			else if (scope->Bindings().strict && !scope->PassesUnmapped(logical)) return false;
		}
		return !hostName.empty() && m_impl->HostNameAvailable(ResourceIdentifier{ hostName });
	};
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index)
		if (m_impl->m_extensions[index].get() == &extension) return bound(m_impl->ExtensionBindingScope(index));
	// An extension a host wraps (the wrapper is what the graph registered) asks from inside a call the graph makes into the
	// wrapper: the scope applied on this thread is the module's.
	if (const auto* active = detail::ActiveModuleBindingScope(this)) return bound(active);
	return false;
}

bool RenderGraph::Impl::HostNameAvailable(ResourceIdentifier const& hostId) const {
	return _registry.GetHandleFor(hostId).has_value() || _providerMap.contains(hostId) || m_graph._resolverMap.contains(hostId);
}

namespace {
	// The kind and format of a registered resource, for a module import's shape check. Empty when it is neither a buffer
	// nor a texture the graph knows.
	struct ImportShape {
		std::optional<ResourceKind> kind;
		std::optional<rhi::Format> format;
	};

	ImportShape ShapeOf(Resource* resource) {
		resource = UnwrapDynamicResource(resource);
		if (auto* texture = dynamic_cast<PixelBuffer*>(resource)) return { ResourceKind::Texture, texture->GetFormat() };
		if (auto* texture = dynamic_cast<ExternalTextureResource*>(resource)) return { ResourceKind::Texture, texture->GetFormat() };
		if (dynamic_cast<BufferBase*>(resource)) return { ResourceKind::Buffer, std::nullopt };
		uint64_t bytes = 0;
		if (resource && resource->TryGetBufferByteSize(bytes)) return { ResourceKind::Buffer, std::nullopt };
		return {};
	}

	const char* ResourceKindName(ResourceKind kind) noexcept {
		return kind == ResourceKind::Texture ? "texture" : "buffer";
	}
} // namespace

void RenderGraph::Impl::ValidateModuleImports(const ModuleBindingScope& scope, std::string_view passName) const {
	const auto* manifest = scope.Manifest();
	if (!manifest) return;
	const auto prefix = [&] {
		return "Module '" + scope.ModuleName() + "' (extension '" + scope.ExtensionId() + "'), pass '" + std::string(passName) + "': ";
	};
	for (const auto& import : manifest->imports) {
		const auto mapped = scope.MappedHostName(import.logical);
		const bool strictUnbound = !mapped && scope.Bindings().strict && !scope.PassesUnmapped(import.logical);
		const std::string hostName = mapped ? std::string(*mapped) : import.logical;
		if (strictUnbound || hostName.empty()) {
			if (!import.required) continue;
			const std::string message = prefix() + "required import '" + import.logical + "' is "
				+ (strictUnbound ? "not mapped by the strict bindings" : "bound to nothing");
			spdlog::error("{}", message);
			throw std::runtime_error(message);
		}
		const ResourceIdentifier hostId{ hostName };
		if (!HostNameAvailable(hostId)) {
			if (!import.required) continue;
			const std::string message = prefix() + "required import '" + import.logical + "' resolves to host resource '" + hostName
				+ "', which is not registered (no resource, provider or resolver) when the module's passes are declared";
			spdlog::error("{}", message);
			throw std::runtime_error(message);
		}
		if (!import.kind && !import.format) continue;
		// Only a registered resource has a shape to check. A provider's or resolver's resource is checked when it exists.
		const auto resource = _registry.RequestShared(hostId);
		if (!resource) continue;
		const auto shape = ShapeOf(resource.get());
		if (import.kind && shape.kind && *import.kind != *shape.kind) {
			const std::string message = prefix() + "import '" + import.logical + "' expects a " + ResourceKindName(*import.kind)
				+ ", but host resource '" + hostName + "' is a " + ResourceKindName(*shape.kind);
			spdlog::error("{}", message);
			throw std::runtime_error(message);
		}
		if (import.format && shape.format && *import.format != *shape.format) {
			const std::string message = prefix() + "import '" + import.logical + "' expects format "
				+ std::to_string(static_cast<uint32_t>(*import.format)) + ", but host resource '" + hostName + "' has format "
				+ std::to_string(static_cast<uint32_t>(*shape.format));
			spdlog::error("{}", message);
			throw std::runtime_error(message);
		}
	}
}

void RenderGraph::PrepareExtensionsForBuild() {
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index) {
		if (auto& ext = m_impl->m_extensions[index]) {
			const auto* scope = m_impl->ExtensionBindingScope(index);
			const auto bindingScope = m_impl->ApplyBindingScope(scope);
			ext->PrepareForBuild(*this);
			// The module provides its exports: the graph registers it as their provider, under their host names. Its supplied
			// exports are skipped (EnsureProviderRegistered). A module that registered itself as provider already is left as is.
			if (scope && scope->Manifest() && !scope->Manifest()->exports.empty())
				if (auto* provider = ext->GetExportProvider() ? ext->GetExportProvider() : dynamic_cast<IResourceProvider*>(ext.get()))
					EnsureProviderRegistered(provider);
		}
	}
}

void RenderGraph::FinishExtensionsBuild() {
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index) {
		if (auto& ext = m_impl->m_extensions[index]) {
			const auto bindingScope = m_impl->ApplyBindingScope(m_impl->ExtensionBindingScope(index));
			ext->FinishBuild(*this);
		}
	}
}

void RenderGraph::ShutdownExtensions() {
	for (size_t index = 0; index < m_impl->m_extensions.size(); ++index) {
		if (auto& ext = m_impl->m_extensions[index]) {
			const auto bindingScope = m_impl->ApplyBindingScope(m_impl->ExtensionBindingScope(index));
			ext->Shutdown(*this);
		}
	}
}

void RenderGraph::ClearExtensions() {
	ShutdownExtensions();
	m_impl->m_extensions.clear();
	m_impl->m_extensionRegistrationIds.clear();
	m_impl->m_extensionBindingScopes.clear();
	// m_moduleBindingsActive stays set: passes the graph still holds may keep their extension's bindings.
}

void RenderGraph::Impl::ResetForRebuild()
{
	// A structural replacement is a generation boundary for every accepted frame. The caller has already made all devices
	// idle: join CPU users, then drop the persistent program with its executions, bindings and alias pools. The next frame
	// bootstraps a new one over the rebuilt pass list.
	m_graph.StopFrameProduction();
	m_compilerState->persistent.reset();
	m_compilerState->invocationArenas.clear();
	m_compilerState->frameProductionStopped = false;
	basic_telemetry::AddCounter("ORG.Frame.GenerationBoundaryResets");

	m_masterPassList.clear();
	ResetStructuralBuildState();

	resourcesByID.clear();
	resourcesByName.clear();
	m_transientFrameResourcesByID.clear();
	m_dynamicResourcesByStableID.clear();
	m_transientFrameResourcesByName.clear();
	// Queue slots, their command-list pools, and timelines are runtime-owned and
	// survive structural graph generations. They are released only at shutdown.
	renderPassesByName.clear();

	_providerMap.clear();
	m_providerKeysByHostName.clear();
	_providers.clear();
	m_graph._resolverMap.clear();
	_registry = ResourceRegistry();
	++m_resourceRegistryGeneration;
	m_resolverHandleCache.clear();

	// Notify extensions that the registry was replaced
	for (auto& ext : m_extensions) {
		if (ext) ext->OnRegistryReset(&_registry);
	}
}

void RenderGraph::Impl::ResetStructuralBuildState() {
	// Full rebuilds must drop cached pass instances before clearing resources.
	// Builders reuse pass objects across frames, and many passes capture
	// resource-owning shared_ptrs through constructor arguments.
	for (auto& [name, builder] : m_passBuildersByName) {
		(void)name;
		if (builder) {
			builder->Reset();
		}
	}

	m_passBuilderOrder.clear();
	m_passNamesSeenThisReset.clear();
}

void RenderGraph::Impl::ResetForFrame() {
	BT_ZONE_SCOPE("RenderGraph::ResetForFrame::ReclaimExpiredAnonymous");
	_registry.ReclaimExpiredAnonymous();
}

void RenderGraph::Impl::MaterializeUnmaterializedResources() {
	BT_ZONE_SCOPE("RenderGraph::MaterializeUnmaterializedResources");
	m_graph.UseRuntimeServices();
	// Every registered and transient resource; an alias-eligible one waits for the persistent alias plan, which places it.
	auto materialize = [](Resource* resource) {
		resource = UnwrapDynamicResource(resource);
		if (auto* texture = dynamic_cast<PixelBuffer*>(resource)) {
			if (!texture->IsMaterialized() && !texture->GetDescription().allowAlias) texture->Materialize();
		} else if (auto* buffer = dynamic_cast<BufferBase*>(resource)) {
			if (!buffer->IsMaterialized() && !buffer->IsAliasingAllowed()) buffer->Materialize();
		}
	};
	for (auto& [id, resource] : resourcesByID)
		if (resource) materialize(resource.get());
	for (auto& [id, resource] : m_transientFrameResourcesByID)
		if (resource && !resourcesByID.contains(id)) materialize(resource.get());
}

void RenderGraph::Impl::EnsureMinimumAutomaticSchedulingQueues() {
	auto autoAssignableCountForKind = [this](QueueKind kind) {
		uint8_t count = 0;
		for (size_t i = 0; i < m_queueRegistry.SlotCount(); ++i) {
			const auto slotIndex = static_cast<QueueSlotIndex>(static_cast<uint8_t>(i));
			if (m_queueRegistry.GetKind(slotIndex) == kind && m_queueRegistry.IsAutoAssignable(slotIndex)) {
				++count;
			}
		}
		return count;
	};

	auto queueNamePrefix = [](QueueKind kind) -> const char* {
		switch (kind) {
		case QueueKind::Graphics: return "AutoGraphics";
		case QueueKind::Compute: return "AutoCompute";
		case QueueKind::Copy: return "AutoCopy";
		default: return "AutoQueue";
		}
	};

	for (size_t kindIndex = 0; kindIndex < static_cast<size_t>(QueueKind::Count); ++kindIndex) {
		const QueueKind kind = static_cast<QueueKind>(kindIndex);
		const uint8_t minimumQueueCount = m_minAutomaticSchedulingQueuesByKind[kindIndex];
		uint8_t currentAutoQueueCount = autoAssignableCountForKind(kind);
		while (currentAutoQueueCount < minimumQueueCount) {
			std::string queueName = std::string(queueNamePrefix(kind)) + std::to_string(currentAutoQueueCount);
			const uint8_t previousAutoQueueCount = currentAutoQueueCount;
			m_graph.CreateQueue(kind, queueName.c_str(), QueueAutoAssignmentPolicy::AllowAutomaticScheduling);
			currentAutoQueueCount = autoAssignableCountForKind(kind);
			if (currentAutoQueueCount <= previousAutoQueueCount) {
				spdlog::warn(
					"RenderGraph: requested {} automatic queues for kind {}, but the RHI did not provide a distinct native queue; using {} queue(s).",
					minimumQueueCount,
					static_cast<int>(kind),
					currentAutoQueueCount);
				break;
			}
		}
	}
}

void RenderGraph::Impl::Setup() {
	// The runtime's services, unless replaced; the runtime initialized them. Rebuilds may have dropped the graph's references.
	m_graph.UseRuntimeServices();
	org::runtime::ScopedActiveGraphServices activeServices(m_uploadService.get(), m_descriptorService.get());

	// Statistics are shared by every graph on the runtime: register this graph's passes (by name) and size the query heap
	// for them, without dropping the others'. A graph compiled before Setup (the persistent host: CompileStructural, then
	// Setup) registers its passes here.
	if (m_statisticsService) {
		for (auto& any : m_masterPassList)
			std::visit([](auto& pass) { if constexpr (!std::is_same_v<std::decay_t<decltype(pass)>, std::monostate>) pass.statisticsIndex = -1; }, any.pass);
		// Another graph may be recording with the shared query heap now: FinishSharedSetup sizes it.
		if (!m_sharedSetupDeferred) m_statisticsService->SetupQueryHeap();
	}

	auto device = m_runtime->Device();

	// Populate the queue registry with the 3 primary queues.
	// Each Register() call creates a CommandListPool and Timeline for the slot.
	{
		auto& gfxQ = DeviceManager::GetInstance().GetGraphicsQueue();
		auto& compQ = DeviceManager::GetInstance().GetComputeQueue();
		auto& copyQ = DeviceManager::GetInstance().GetCopyQueue();
		const auto primaryBackend = m_backendDevices.empty() ? rhi::Backend::Null : m_backendDevices.front().backend;
		if (!m_sharedQueueTimelines.empty() && (m_sharedQueueTimelines.size() != 3 || m_backendDevices.size() > 1))
			throw std::invalid_argument("Shared queue timelines are the three primary queues' of a single-device graph");
		const QueueSlot primary[] = {{ QueueKind::Graphics, 0, BackendInstanceId::Primary, primaryBackend },
			{ QueueKind::Compute, 0, BackendInstanceId::Primary, primaryBackend }, { QueueKind::Copy, 0, BackendInstanceId::Primary, primaryBackend }};
		rhi::Queue primaryQueues[] = {gfxQ, compQ, copyQ};
		// Slots survive structural rebuilds, and Setup runs again on each: register them once.
		if (m_queueRegistry.SlotCount() == 0) {
			for (size_t i = 0; i < 3; ++i) {
				if (m_sharedQueueTimelines.empty()) m_queueRegistry.Register(primary[i], primaryQueues[i], device);
				else m_queueRegistry.Register(primary[i], primaryQueues[i], m_sharedQueueTimelines[i], device);
			}
			for (size_t i = 1; i < m_backendDevices.size(); ++i) {
				const auto& peer = m_backendDevices[i];
				auto peerDevice = peer.device;
				m_queueRegistry.Register({ QueueKind::Graphics, 0, peer.id, peer.backend }, peerDevice.GetQueue(rhi::QueueKind::Graphics), peerDevice);
				m_queueRegistry.Register({ QueueKind::Compute, 0, peer.id, peer.backend }, peerDevice.GetQueue(rhi::QueueKind::Compute), peerDevice);
				m_queueRegistry.Register({ QueueKind::Copy, 0, peer.id, peer.backend }, peerDevice.GetQueue(rhi::QueueKind::Copy), peerDevice);
			}
		}
	}
	EnsureMinimumAutomaticSchedulingQueues();

	// Notify extensions that the render graph is set up.
	// Extensions may create additional queues or allocate resources here.
	for (size_t index = 0; index < m_extensions.size(); ++index) {
		if (auto& ext = m_extensions[index]) {
			const auto bindingScope = ApplyBindingScope(ExtensionBindingScope(index));
			ext->Initialize(m_graph);
		}
	}

	// Queue extensions and the automatic scheduler can add slots after the
	// primary queues. Every slot must receive a destination-local imported
	// timeline before any cross-device dependency is compiled.
	if (m_backendDevices.size() > 1) {
		rhi::Device d3d12Device{};
		rhi::Device vulkanDevice{};
		for (const auto& entry : m_backendDevices) {
			if (entry.backend == rhi::Backend::D3D12) d3d12Device = entry.device;
			if (entry.backend == rhi::Backend::Vulkan) vulkanDevice = entry.device;
		}
		const auto interopResult = m_queueRegistry.EnableD3D12VulkanInterop(d3d12Device, vulkanDevice);
		if (rhi::Failed(interopResult)) {
			throw std::runtime_error(std::string("RenderGraph failed to initialize multi-RHI queue timelines: ") + rhi::ResultName(interopResult));
		}
	}

	// Settings the persistent compiler and its diagnostics read, live from the settings service.
	auto& settings = m_renderGraphSettingsService;
	m_getRenderGraphCompileDumpEnabled = [&settings] { return settings ? settings->GetRenderGraphCompileDumpEnabled() : false; };
	m_getRenderGraphVramDumpEnabled = [&settings] { return settings ? settings->GetRenderGraphVramDumpEnabled() : false; };
	m_getRenderGraphBatchTraceEnabled = [&settings] { return settings ? settings->GetRenderGraphBatchTraceEnabled() : false; };
	m_getAutoAliasMode = [&settings] {
		return static_cast<AutoAliasMode>(settings ? settings->GetAutoAliasMode() : static_cast<uint8_t>(AutoAliasMode::Off));
	};
	m_getAutoAliasPackingStrategy = [&settings] {
		return static_cast<AutoAliasPackingStrategy>(settings
			? settings->GetAutoAliasPackingStrategy() : static_cast<uint8_t>(AutoAliasPackingStrategy::GreedySweepLine));
	};
	m_getAutoAliasEnableLogging = [&settings] { return settings ? settings->GetAutoAliasEnableLogging() : false; };
	m_getAutoAliasLogExclusionReasons = [&settings] { return settings ? settings->GetAutoAliasLogExclusionReasons() : false; };
	m_getAutoAliasBuildDebugData = [&settings] { return settings ? settings->GetAutoAliasBuildDebugData() : false; };
	m_getAutoAliasPoolRetireIdleFrames = [&settings] { return settings ? settings->GetAutoAliasPoolRetireIdleFrames() : 120u; };
	m_getAutoAliasPoolGrowthHeadroom = [&settings] { return settings ? settings->GetAutoAliasPoolGrowthHeadroom() : 1.5f; };
	MaterializeUnmaterializedResources();
	// Pass setup is intentionally serial. Many passes touch shared ECS/flecs world state
	// and singleton managers during Setup(), and iterating flecs queries from our task
	// worker threads can corrupt flecs iterator stack state.
	ParallelForOptional("PassSetup", m_masterPassList.size(), [this](size_t i) {
		auto& pass = m_masterPassList[i];
		// A pass object other graphs share is set up by FinishSharedSetup.
		if (m_sharedSetupDeferred && std::ranges::find(m_sharedSetupPasses, pass.name) != m_sharedSetupPasses.end()) return;
		SetupRenderPass(pass);
	}, true);
}

void RenderGraph::Impl::SetupRenderPass(AnyPassAndResources& pass) {
	if (pass.type != PassType::Render) return;
	const bool traceLifecycle = m_getRenderGraphBatchTraceEnabled && m_getRenderGraphBatchTraceEnabled();
	auto& renderPass = std::get<RenderPassAndResources>(pass.pass);
	// A module's pass sets up under its extension's bindings, so lookups it makes through the graph translate.
	const auto bindingScope = ApplyBindingScope(renderPass.resources.moduleBindings.get());
	renderPass.pass->ConfigureRuntimeServices(m_uploadService, m_descriptorService);
	if (traceLifecycle) spdlog::info("RG setup render pass '{}' begin", renderPass.name);
	renderPass.pass->ConfigureResourceRegistryView(MakePassResourceRegistryView(_registry, renderPass.resources), renderPass.resources);
	renderPass.pass->Setup();
	if (traceLifecycle) spdlog::info("RG setup render pass '{}' complete", renderPass.name);
}

void RenderGraph::Impl::FinishSharedSetup() {
	if (!m_sharedSetupDeferred) return;
	m_sharedSetupDeferred = false;
	org::runtime::ScopedActiveGraphServices activeServices(m_uploadService.get(), m_descriptorService.get());
	if (m_statisticsService) m_statisticsService->SetupQueryHeap();
	for (auto& pass : m_masterPassList)
		if (std::ranges::find(m_sharedSetupPasses, pass.name) != m_sharedSetupPasses.end()) SetupRenderPass(pass);
	m_sharedSetupPasses.clear();
}

void RenderGraph::AddRenderPass(std::shared_ptr<RenderPass> pass, RenderPassParameters& resources, std::string name, std::vector<ResolverSnapshot> resolverSnapshots) {
	RenderPassAndResources passAndResources;
	passAndResources.pass = pass;
	passAndResources.resources = resources;
	passAndResources.name = name;
	passAndResources.techniquePath = m_impl->GetTechniquePathForPassName(name);
	passAndResources.retainedAnonymousKeepAlive = m_impl->CaptureRetainedAnonymousKeepAlive(
		passAndResources.resources.staticResourceRequirements,
		passAndResources.resources.internalTransitions);
	passAndResources.resolverSnapshots = std::move(resolverSnapshots);
	passAndResources.explicitExternalWaitsBeforeTransitions = resources.externalWaitsBeforeTransitions;
	MergeResolverWaits(passAndResources.resources.externalWaitsBeforeTransitions, passAndResources.resolverSnapshots);
	passAndResources.resolverGroupPlan = lowering::PlanResolverGroups(passAndResources);
	Impl::AnyPassAndResources passAndResourcesAny;
	passAndResourcesAny.type = PassType::Render;
	passAndResourcesAny.pass = std::move(passAndResources);
	passAndResourcesAny.name = name;
	m_impl->m_masterPassList.push_back(std::move(passAndResourcesAny));
	if (name != "") {
		m_impl->renderPassesByName[name] = std::move(pass);
	}
}

void RenderGraph::SetPassTechnique(std::string passName, std::string techniquePath) {
	if (passName.empty()) {
		return;
	}

	if (techniquePath.empty()) {
		m_impl->m_passTechniquePathsByName.erase(passName);
		return;
	}

	m_impl->m_passTechniquePathsByName[std::move(passName)] = std::move(techniquePath);
}

void RenderGraph::AddExplicitPassDependency(std::string beforePass, std::string afterPass) {
	if (beforePass.empty() || afterPass.empty() || beforePass == afterPass) {
		return;
	}
	m_impl->m_structuralExplicitAfterByName.emplace_back(std::move(beforePass), std::move(afterPass));
}

std::string RenderGraph::Impl::GetTechniquePathForPassName(std::string_view passName) const {
	if (passName.empty()) {
		return {};
	}

	auto it = m_passTechniquePathsByName.find(std::string(passName));
	if (it == m_passTechniquePathsByName.end()) {
		return {};
	}

	return it->second;
}

void RenderGraph::Impl::AddResource(std::shared_ptr<Resource> resource, bool transition) {
	if (!resource) {
		throw std::invalid_argument("RenderGraph::AddResource received a null resource");
	}
	// An externally immutable shader resource (GraphOwnership::ExternalImmutableShaderResource) is accepted so that passes can name
	// it and read it through its views, but the graph does not track it: admission plans no barriers, seeds or commits for it
	// (PreparedBackingState::exempt), and a pass may only read it (RenderPassBuilder's DeclareResourceUse refuses a write).
	const uint64_t resourceID = resource->GetGlobalResourceID();
	if (auto dynamicResource = std::dynamic_pointer_cast<DynamicResource>(resource)) {
		m_dynamicResourcesByStableID[dynamicResource->GetDynamicWrapperGlobalResourceID()] = resource;
	}
	if (resourcesByID.contains(resourceID)) {
		return; // Resource already added
	}
	auto& name = resource->GetName();
	const bool traceLifecycle = m_getRenderGraphBatchTraceEnabled && m_getRenderGraphBatchTraceEnabled();

#ifdef _DEBUG
	//if (name == L"") {
	//	throw std::runtime_error("Resource name cannot be empty");
	//}
	//else if (resourcesByName.find(name) != resourcesByName.end()) {
	//	throw std::runtime_error("Resource with name " + ws2s(name) + " already exists");
	//}
#endif

	resourcesByName[name] = resource;
	resourcesByID[resourceID] = resource;
	if (traceLifecycle) {
		const char* resourceType = "Resource";
		if (std::dynamic_pointer_cast<PixelBuffer>(resource)) {
			resourceType = "PixelBuffer";
		}
		else if (std::dynamic_pointer_cast<BufferBase>(resource)) {
			resourceType = "Buffer";
		}
		spdlog::info(
			"RenderGraph::AddResource type={} name='{}' id={} transition={}",
			resourceType,
			name,
			resourceID,
			transition);
	}

	if (auto* backedResource = TryGetBackedResource(resource.get())) {
		backedResource->EnsureVirtualDescriptorSlotsAllocated();
	}
}

void RenderGraph::Impl::TrackTransientFrameResource(const std::shared_ptr<Resource>& resource) {
	if (!resource) {
		return;
	}

	const uint64_t resourceID = resource->GetGlobalResourceID();
	if (auto dynamicResource = std::dynamic_pointer_cast<DynamicResource>(resource)) {
		m_dynamicResourcesByStableID[dynamicResource->GetDynamicWrapperGlobalResourceID()] = resource;
	}
	if (resourcesByID.contains(resourceID)) {
		return;
	}

	m_transientFrameResourcesByID[resourceID] = resource;
	const auto& resourceName = resource->GetName();
	if (!resourceName.empty()) {
		m_transientFrameResourcesByName[resourceName] = resource;
	}
}

void RenderGraph::Impl::TrackTransientFrameResource(Resource* resource) {
	if (!resource) {
		return;
	}

	if (auto shared = resource->weak_from_this().lock()) {
		TrackTransientFrameResource(shared);
	}
}

std::shared_ptr<Resource> RenderGraph::GetResourceByName(const std::string& name) {
	auto transientIt = m_impl->m_transientFrameResourcesByName.find(name);
	if (transientIt != m_impl->m_transientFrameResourcesByName.end()) {
		return transientIt->second;
	}
	auto it = m_impl->resourcesByName.find(name);
	if (it != m_impl->resourcesByName.end()) {
		return it->second;
	}
	return nullptr;
}

std::shared_ptr<Resource> RenderGraph::GetResourceByID(const uint64_t id) {
	auto transientIt = m_impl->m_transientFrameResourcesByID.find(id);
	if (transientIt != m_impl->m_transientFrameResourcesByID.end()) {
		return transientIt->second;
	}
	auto dynamicIt = m_impl->m_dynamicResourcesByStableID.find(id);
	if (dynamicIt != m_impl->m_dynamicResourcesByStableID.end()) {
		return dynamicIt->second;
	}
	auto it = m_impl->resourcesByID.find(id);
	if (it != m_impl->resourcesByID.end()) {
		return it->second;
	}
	return nullptr;
}
std::shared_ptr<RenderPass> RenderGraph::GetRenderPassByName(const std::string& name) {
	if (m_impl->renderPassesByName.find(name) != m_impl->renderPassesByName.end()) {
		return m_impl->renderPassesByName[name];
	}
	else {
		return nullptr;
	}
}

void RenderGraph::Impl::Update(const UpdateExecutionContext& context, rhi::Device device, const PersistentExecutionOptions& options) {
    // A task service without a settings service is a structural/unit host: it admits no executable frames.
    if (m_taskService && !m_renderGraphSettingsService) return;
    if (!options.run && context.run) {
        auto withRun = options;
        withRun.run = context.run;
        UpdateOnPreparationOwner(context, device, withRun);
        return;
    }
    UpdateOnPreparationOwner(context, device, options);
}

void RenderGraph::Impl::UpdateOnPreparationOwner(const UpdateExecutionContext& context, rhi::Device device,
	const PersistentExecutionOptions& options) {
	BT_ZONE_SCOPE("RenderGraph::Update");
    if (m_compilerState->frameProductionStopped)
        throw std::logic_error("Frame production has stopped");
    m_resolverCaptureContext = context.resolverCaptureContext;
	m_asyncUpdateHostData = context.ownedHostData;
	// The services are the runtime's (or ones set on the graph), taken at Setup; passes were configured with them there.
	m_graph.UseRuntimeServices();
	org::runtime::ScopedActiveGraphServices activeServices(m_uploadService.get(), m_descriptorService.get());
	const bool traceLifecycle = m_getRenderGraphBatchTraceEnabled && m_getRenderGraphBatchTraceEnabled();
	{
		BT_ZONE_SCOPE("RenderGraph::Update::ResetForFrame");
		ResetForFrame();
	}


	if (m_statisticsService) {
		BT_ZONE_SCOPE("RenderGraph::Update::BeginStatisticsFrame");
		m_statisticsService->BeginFrame();
	}

	auto toMilliseconds = [](auto duration) {
		return std::chrono::duration<double, std::milli>(duration).count();
	};
	// Where a slow update's time went outside the preparation (a new graph's first ones): its passes' Update calls.
	const auto updateBegin = std::chrono::steady_clock::now();
	if (UpdateProfileEvery()) {
		if (!t_updateProfiles) t_updateProfiles = new std::map<uint32_t, UpdateProfile>();
		t_updateProfile = &(*t_updateProfiles)[m_passEpochFilter];
	}
	struct ProfileScope {
		~ProfileScope() { t_updateProfile = nullptr; }
	} profileScope;
	std::vector<std::pair<double, std::string>> slowestUpdates;
	const auto noteUpdate = [&](double ms, const std::string& name) {
		if (ms < 0.05) return;
		slowestUpdates.emplace_back(ms, name);
		std::sort(slowestUpdates.begin(), slowestUpdates.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		if (slowestUpdates.size() > 4) slowestUpdates.pop_back();
	};

	{
		BT_ZONE_SCOPE("RenderGraph::Update::PassUpdates");
		for (auto& pr : m_masterPassList) {	
			// Resolve into type and update
			std::visit([&](auto& obj) {
				using T = std::decay_t<decltype(obj)>;
				if constexpr (std::is_same_v<T, std::monostate>) {
					// no-op
				}
				else if (RunsInPersistentEpoch(obj.epoch)) {
					BT_ZONE_SCOPE("RenderGraph::Update::PassUpdate");
					if (!obj.name.empty()) {
						BT_ZONE_TEXT(obj.name.data(), obj.name.size());
					}
					if (traceLifecycle) {
						spdlog::info("RG frame {} pass update '{}' begin", context.frameIndex, obj.name);
					}

					if (!obj.collectStatistics) {
						obj.statisticsIndex = -1;
					}
					else if (m_statisticsService && obj.statisticsIndex < 0) {
						if constexpr (std::is_same_v<T, RenderPassAndResources>) {
							obj.statisticsIndex = static_cast<int>(m_statisticsService->RegisterPass(obj.name, obj.resources.isGeometryPass, obj.techniquePath));
						}
						else {
							obj.statisticsIndex = static_cast<int>(m_statisticsService->RegisterPass(obj.name, false, obj.techniquePath));
						}
					}

					const auto start = std::chrono::steady_clock::now();
					obj.pass->TakeFrameValues(context);
					obj.pass->Update(context);
					noteUpdate(toMilliseconds(std::chrono::steady_clock::now() - start), obj.name);
					if (t_updateProfile) UpdateProfileAdd("update", obj.name, toMilliseconds(std::chrono::steady_clock::now() - start) * 1000.0);
					if (traceLifecycle) {
						spdlog::info("RG frame {} pass update '{}' complete", context.frameIndex, obj.name);
					}
					if (m_statisticsService && obj.statisticsIndex >= 0) {
						m_statisticsService->RecordCpuUpdateTime(
							static_cast<unsigned>(obj.statisticsIndex),
							toMilliseconds(std::chrono::steady_clock::now() - start));
					}
				}
				}, pr.pass);
		}
		// Registration above may have added passes. The persistent recorder only looks passes up by name, so
		// this is the one place its query heap gets sized: before it, every lookup found a pass with no query
		// slots, and no persistent graph ever recorded a timestamp. A no-op when the capacity already fits.
		if (m_statisticsService)
			m_statisticsService->SetupQueryHeap();
	}

	const auto passUpdatesEnd = std::chrono::steady_clock::now();
	if (context.beforeCompileFrame) {
		BT_ZONE_SCOPE("RenderGraph::Update::BeforeCompileFrame");
		context.beforeCompileFrame();
	}
	const auto beforeCompileEnd = std::chrono::steady_clock::now();

	{
		BT_ZONE_SCOPE("RenderGraph::Update::CompileFrame");
		PreparePersistentFrame(device, static_cast<uint32_t>(context.preparationSlot), context.hostData, 0.0f, options);
	}
	const double passUpdatesMs = toMilliseconds(passUpdatesEnd - updateBegin);
	const double beforeCompileMs = toMilliseconds(beforeCompileEnd - passUpdatesEnd);
	const auto preparationEnd = std::chrono::steady_clock::now();
	m_lastPersistentUpdateTimings = {passUpdatesMs * 1000.0, beforeCompileMs * 1000.0, toMilliseconds(preparationEnd - beforeCompileEnd) * 1000.0};
	if (auto* profile = t_updateProfile) {
		UpdateProfileAdd("total", "pass updates", passUpdatesMs * 1000.0);
		UpdateProfileAdd("total", "before compile", beforeCompileMs * 1000.0);
		UpdateProfileAdd("total", "preparation", toMilliseconds(preparationEnd - beforeCompileEnd) * 1000.0);
		if (++profile->updates >= UpdateProfileEvery()) {
			std::vector<std::pair<double, std::string>> rows;
			for (const auto& [key, row] : profile->rows) rows.emplace_back(row.first / static_cast<double>(profile->updates), key);
			std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
			std::string text;
			for (size_t i = 0; i < rows.size() && i < 40; ++i) {
				if (rows[i].first < 0.5) break;
				text += std::format("{}{} {:.1f}", text.empty() ? "" : "; ", rows[i].second, rows[i].first);
			}
			spdlog::info("Update profile: epoch {} over {} updates (us per update): {}", m_passEpochFilter, profile->updates, text);
			profile->rows.clear();
			profile->updates = 0;
		}
	}
	const auto preparations = m_compilerState ? m_compilerState->asyncPreparationFrameNumber : 0;
	if (preparations <= 2 || passUpdatesMs + beforeCompileMs > 1.5) {
		std::string slowest;
		for (const auto& [ms, name] : slowestUpdates) slowest += std::format("{}{} {:.2f}", slowest.empty() ? "" : ", ", name, ms);
		spdlog::info("Graph update timing: epoch {} preparation {}: pass updates {:.2f} ms (slowest: {}), before compile {:.2f} ms, preparation {:.2f} ms",
			m_passEpochFilter, preparations, passUpdatesMs, slowest.empty() ? "none" : slowest, beforeCompileMs,
			toMilliseconds(std::chrono::steady_clock::now() - beforeCompileEnd));
	}
}


void RenderGraph::Impl::Execute(PassExecutionContext& context) {
	if (!context.beginGpuPassRange && !context.endGpuPassRange && m_gpuPassRangeBegin && m_gpuPassRangeEnd) {
		context.beginGpuPassRange = m_gpuPassRangeBegin;
		context.endGpuPassRange = m_gpuPassRangeEnd;
	}
	if (m_compilerState->frameProductionStopped)
		throw std::logic_error("Frame production has stopped");
	if (!m_compilerState->persistent) throw std::logic_error("RenderGraph::Execute before a persistent frame was prepared");
	try { ExecutePersistentFrame(context); }
	catch (...) { m_graph.StopFrameProduction(); throw; }
}

std::optional<uint32_t> RenderGraph::GetLastExecutedPreparationSlot() const noexcept {
    return m_impl->m_compilerState ? m_impl->m_compilerState->lastExecutedPreparationSlot : std::nullopt;
}

std::shared_ptr<const IHostExecutionData> RenderGraph::GetLastSubmittedFrameData() const noexcept {
    return m_impl->m_compilerState ? m_impl->m_compilerState->lastSubmittedFrameData : nullptr;
}

void RenderGraph::RegisterProvider(IResourceProvider* prov) {
	EnsureProviderRegistered(prov);
}

void RenderGraph::EnsureProviderRegistered(IResourceProvider* prov) {
	if (!prov) {
		return;
	}

	// A module's provider advertises its own keys. They are registered under the host names its bindings give them, and the
	// provider is still asked with its own key (ProviderKeyFor).
	// Returns `key` itself, or the scope's identifier for it: no copy for a provider without bindings.
	const auto hostKeyFor = [&](const ResourceIdentifier& key) -> const ResourceIdentifier& {
		const auto& host = m_impl->ToHostIdentifier(key);
		if (&host != &key && host != key) m_impl->m_providerKeysByHostName.insert_or_assign(host, key);
		return host;
	};

	// A module's provider is not asked for the exports its host supplies.
	const auto* activeScope = m_impl->m_exportOwners.empty() ? nullptr : detail::ActiveModuleBindingScope(this);
	const auto suppliedByHost = [&](const ResourceIdentifier& key) {
		return activeScope && activeScope->IsSupplied(key.name.empty() ? key.ToString() : key.name);
	};
	auto keys = prov->GetSupportedKeys();
	std::erase_if(keys, suppliedByHost);
	for (const auto& key : keys) {
		const auto& hostKey = hostKeyFor(key);
		m_impl->CheckExportRegistrant(hostKey);
		auto existing = m_impl->_providerMap.find(hostKey);
		if (existing != m_impl->_providerMap.end()) {
			if (existing->second == prov) {
				continue;
			}
			std::string name = hostKey.ToString();
			throw std::runtime_error("Resource provider already registered for key: " + name);
		}
		m_impl->_providerMap[hostKey] = prov;
	}
	if (std::find(m_impl->_providers.begin(), m_impl->_providers.end(), prov) == m_impl->_providers.end()) {
		m_impl->_providers.push_back(prov);
	}

	for (const auto& key : keys) {
		const auto& hostKey = hostKeyFor(key);
		if (m_impl->_registry.GetHandleFor(hostKey).has_value()) {
			continue;
		}

		auto resource = prov->ProvideResource(key);
		if (resource) {
			m_impl->RegisterHostResource(hostKey, resource, prov);
		}
		else {
			spdlog::warn("Provider returned null for advertised key: {}", key.ToString());
		}
	}

	// Register resolvers from this provider
	auto resolverKeys = prov->GetSupportedResolverKeys();
	std::erase_if(resolverKeys, suppliedByHost);
	for (const auto& key : resolverKeys) {
		const auto& hostKey = hostKeyFor(key);
		if (_resolverMap.contains(hostKey)) {
			continue;
		}

		if (const auto resolver = prov->ProvideResolver(key); resolver) {
			m_impl->RegisterHostResolver(hostKey, resolver);
		}
		else {
			spdlog::warn("Provider returned null resolver for advertised key: {}", key.ToString());
		}
	}
}

void RenderGraph::RegisterResolver(ResourceIdentifier id, const std::shared_ptr<IResourceResolver>& resolver) {
	m_impl->RegisterHostResolver(m_impl->ToHostIdentifier(id), resolver);
}

void RenderGraph::Impl::RegisterHostResolver(ResourceIdentifier const& id, const std::shared_ptr<IResourceResolver>& resolver) {
	CheckExportRegistrant(id);
	if (m_graph._resolverMap.contains(id)) {
		throw std::runtime_error("Resolver already registered for key: " + id.ToString());
	}
	// Resolve it and register its resources. A versioned resource's current version is not registered: the graph would hold
	// it for its life, after newer versions replaced it. Each declaration and each preparation takes the version it uses.
	// A late-bound resource's stand-in and a per-frame resource's versions (the swapchain's) are registered as before.
	const auto* versioned = dynamic_cast<const IVersionedResource*>(resolver.get());
	const bool registersVersions = !versioned || versioned->LateBound() || versioned->PerFrame();
	if (registersVersions) for (const auto& resource : resolver->Resolve()) {
		if (resource) {
			resourcesByID[resource->GetGlobalResourceID()] = resource;
			if (auto dynamicResource = std::dynamic_pointer_cast<DynamicResource>(resource)) {
				m_dynamicResourcesByStableID[dynamicResource->GetDynamicWrapperGlobalResourceID()] = resource;
			}
			// Anonymous registration
			_registry.RegisterAnonymous(resource);
		}
	}
	m_graph._resolverMap[id] = resolver;
	_registry.RegisterResolver(id, resolver);
}

std::shared_ptr<IResourceResolver> RenderGraph::RequestResolver(ResourceIdentifier const& rid, bool allowFailure) {
	return m_impl->RequestHostResolver(m_impl->ToHostIdentifier(rid), allowFailure);
}

std::shared_ptr<IResourceResolver> RenderGraph::Impl::RequestHostResolver(ResourceIdentifier const& rid, bool allowFailure) {
	if (auto it = m_graph._resolverMap.find(rid); it != m_graph._resolverMap.end()) {
		return it->second;
	}

	if (allowFailure) return nullptr;
	throw std::runtime_error("No resolver registered for key: " + rid.ToString());
}

void RenderGraph::RegisterResource(ResourceIdentifier id, std::shared_ptr<Resource> resource,
	IResourceProvider* provider) {
	const auto& hostId = m_impl->ToHostIdentifier(id);
	// A provider registered under a translated name is asked with the name its code knows.
	if (provider && &hostId != &id && hostId != id) m_impl->m_providerKeysByHostName.insert_or_assign(hostId, id);
	m_impl->RegisterHostResource(hostId, std::move(resource), provider);
}

void RenderGraph::Impl::RegisterHostResource(ResourceIdentifier const& id, std::shared_ptr<Resource> resource,
	IResourceProvider* provider) {
	const bool traceLifecycle = m_getRenderGraphBatchTraceEnabled && m_getRenderGraphBatchTraceEnabled();
	if (traceLifecycle) {
		spdlog::info(
			"RenderGraph::RegisterResource key='{}' id={} name='{}' provider={}",
			id.ToString(),
			resource ? resource->GetGlobalResourceID() : 0ull,
			resource ? resource->GetName() : std::string{},
			static_cast<const void*>(provider));
	}

	CheckExportRegistrant(id);
	auto key = _registry.RegisterOrUpdate(id, resource);
	AddResource(resource);
	if (provider) {
		_providerMap[id] = provider;
	}

	// If resource can be cast to IHasMemoryMetadata, tag it with this ResouceIdentifier
	if (const auto hasMemoryMetadata = std::dynamic_pointer_cast<IHasMemoryMetadata>(resource); hasMemoryMetadata) {
		hasMemoryMetadata->ApplyMetadataComponentBundle(EntityComponentBundle().Set<ResourceIdentifier>(id));
	}
}

void RenderGraph::RegisterResolvedResourceAlias(
	ResourceIdentifier const& logicalId, std::shared_ptr<Resource> resource) {
	if (!resource) return;

	const auto& id = m_impl->ToHostIdentifier(logicalId);
	const auto existing = m_impl->RequestHostResourcePtr(id, true);
	const bool dynamicAlias = dynamic_cast<DynamicResource*>(existing.get()) != nullptr;
	if (dynamicAlias) {
		m_impl->m_resolvedResourceAliases.insert(id);
		spdlog::info(
			"RenderGraph: enabled dynamic resolver alias '{}' resource={} name='{}'",
			id.ToString(), resource->GetGlobalResourceID(), resource->GetName());
	}
	if (dynamicAlias || m_impl->m_resolvedResourceAliases.contains(id)) {
		m_impl->RegisterHostResource(id, std::move(resource), nullptr);
	}
}

void RenderGraph::Impl::NoteLookup(ResourceIdentifier const& rid) {
	std::scoped_lock lock(m_lookupMutex);
	m_lookedUp.insert(rid);
}

std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> RenderGraph::Impl::TakeLookups() {
	std::scoped_lock lock(m_lookupMutex);
	return std::exchange(m_lookedUp, {});
}

bool RenderGraph::LookedUp(ResourceIdentifier const& rid) const {
	std::scoped_lock lock(m_impl->m_lookupMutex);
	return m_impl->m_lookedUp.contains(rid);
}

std::shared_ptr<Resource> RenderGraph::RequestResourcePtr(ResourceIdentifier const& rid, bool allowFailure) {
	return m_impl->RequestHostResourcePtr(m_impl->ToHostIdentifier(rid), allowFailure);
}

std::shared_ptr<Resource> RenderGraph::RequestCurrentResource(ResourceIdentifier const& rid, bool allowFailure) {
	if (const auto resolver = RequestResolver(rid, true)) {
		auto resources = resolver->Resolve();
		if (!resources.empty() && resources.front()) return std::move(resources.front());
	}
	return RequestResourcePtr(rid, allowFailure);
}

std::shared_ptr<Resource> RenderGraph::Impl::RequestHostResourcePtr(ResourceIdentifier const& rid, bool allowFailure) {
	NoteLookup(rid);
	// If it's already in our registry, return it
	auto cached = _registry.RequestShared(rid);
	if (cached) {
		return cached;
	}

	// We don't have it in our registry, check if we have a provider for it
	auto providerIt = _providerMap.find(rid);
	if (providerIt != _providerMap.end()) {
		// If we have a provider for this key, use it to provide the resource
		auto provider = providerIt->second;
		if (provider) {
			auto resource = provider->ProvideResource(ProviderKeyFor(rid));
			if (resource) {
				// Register the resource in our registry
				_registry.RegisterOrUpdate(rid, resource);
				AddResource(resource);
				return resource;
			}
			else {
				throw std::runtime_error("Provider returned null for key: " + rid.ToString());
			}
		}
	}

	// No provider registered for this key
	if (allowFailure) {
		// If we are allowed to fail, return nullptr
		return nullptr;
	}
	if (auto message = MissingExportMessage(rid); !message.empty()) throw std::runtime_error(message);
	throw std::runtime_error("No resource provider registered for key: " + rid.ToString());
}

ResourceRegistry::RegistryHandle RenderGraph::RequestResourceHandle(ResourceIdentifier const& rid, bool allowFailure) {
	return m_impl->RequestHostResourceHandle(m_impl->ToHostIdentifier(rid), allowFailure);
}

ResourceRegistry::RegistryHandle RenderGraph::Impl::RequestHostResourceHandle(ResourceIdentifier const& rid, bool allowFailure) {
	NoteLookup(rid);
	// If it's already in our registry, return it
	auto cached = _registry.GetHandleFor(rid);
	if (cached.has_value()) {
		return cached.value();
	}

	// We don't have it in our registry, check if we have a provider for it
	auto providerIt = _providerMap.find(rid);
	if (providerIt != _providerMap.end()) {
		// If we have a provider for this key, use it to provide the resource
		auto provider = providerIt->second;
		if (provider) {
			auto resource = provider->ProvideResource(ProviderKeyFor(rid));
			if (resource) {
				// Register the resource in our registry
				_registry.RegisterOrUpdate(rid, resource);
				AddResource(resource);
				return _registry.GetHandleFor(rid).value();
			}
			else {
				throw std::runtime_error("Provider returned null for key: " + rid.ToString());
			}
		}
	}

	// No provider registered for this key
	if (allowFailure) {
		// If we are allowed to fail, return nullptr
		return {};
	}
	if (auto message = MissingExportMessage(rid); !message.empty()) throw std::runtime_error(message);
	throw std::runtime_error("No resource provider registered for key: " + rid.ToString());
}

ResourceRegistry::RegistryHandle RenderGraph::RequestResourceHandle(Resource* const& pResource, bool allowFailure) {
	if (!pResource) {
		if (allowFailure) {
			return {};
		}
		throw std::runtime_error("Null resource pointer passed to RequestResourceHandle(Resource*)");
	}

	auto pinTransientForFrame = [&]() {
		const uint64_t resourceID = pResource->GetGlobalResourceID();
		if (m_impl->resourcesByID.contains(resourceID) || m_impl->m_transientFrameResourcesByID.contains(resourceID)) {
			return;
		}

		m_impl->TrackTransientFrameResource(pResource);
	};

	// If it's already in our registry, return it
	auto cached = m_impl->_registry.GetHandleFor(pResource);
	if (cached.has_value()) {
		if (m_impl->_registry.IsValid(cached.value())) {
			pinTransientForFrame();
			return cached.value();
		}

		//spdlog::warn(
		//	"Stale cached registry handle for resource '{}' (id={}) detected; reminting anonymous handle.",
		//	pResource ? pResource->GetName() : std::string("<null>"),
		//	pResource ? pResource->GetGlobalResourceID() : 0ull);

		// Fall through and remint a fresh handle for this live resource pointer.
		// This can happen if a resource was replaced but an old reverse-map entry remained.
		const auto reminted = m_impl->_registry.RegisterAnonymousWeak(pResource->weak_from_this());
		pinTransientForFrame();
		return reminted;
	}

	if (allowFailure) {
		return {};
	}

	// Register anonymous resource
	const auto handle = m_impl->_registry.RegisterAnonymousWeak(pResource->weak_from_this());
	pinTransientForFrame();

	return handle;
}

std::shared_ptr<const std::vector<ResourceHandleAndRange>>
RenderGraph::RequestResolverResourceHandles(const ResolverDeclarationState& state) {
	BT_ZONE_SCOPE("RenderGraph::RequestResolverResourceHandles");
	const auto identity = state.dependencyIdentity.get();
	if (identity) {
		const auto found = m_impl->m_resolverHandleCache.find(identity);
		if (found != m_impl->m_resolverHandleCache.end() &&
			found->second.registryGeneration == m_impl->m_resourceRegistryGeneration &&
			found->second.resourceSetIdentity == state.resourceSetIdentity) {
			++m_impl->m_resolverHandleCacheHitsThisFrame;
			return found->second.handles;
		}
	}

	++m_impl->m_resolverHandleCacheMissesThisFrame;
	auto handles = std::make_shared<std::vector<ResourceHandleAndRange>>();
	if (state.resources) {
		handles->reserve(state.resources->size());
		for (const auto& resource : *state.resources) {
			// Resolver declarations, like direct pointer declarations, are authorized
			// by their concrete registry handles.  Do not promote them into graph-owned
			// resources: published resolver sets may legitimately contain externally
			// managed immutable resources.
			handles->push_back(ResourceHandleAndRange{ RequestResourceHandle(resource.get()), {} });
		}
	}

	if (identity) {
		m_impl->m_resolverHandleCache.insert_or_assign(identity, Impl::ResolverHandleCacheEntry{
			.dependencyIdentity = state.dependencyIdentity,
			.resourceSetIdentity = state.resourceSetIdentity,
			.registryGeneration = m_impl->m_resourceRegistryGeneration,
			.handles = handles
		});
	}
	return handles;
}


RenderPassBuilder* RenderGraph::FindPassBuilder(std::string const& name) {
	const auto it = m_impl->m_passBuildersByName.find(name);
	if (it == m_impl->m_passBuildersByName.end() || it->second->Kind() != PassBuilderKind::Render) return nullptr;
	// Built since the reset: a builder kept from an earlier build joins the order again when its pass is built again.
	if (std::ranges::find(m_impl->m_passBuilderOrder, it->second.get()) == m_impl->m_passBuilderOrder.end()) return nullptr;
	return static_cast<RenderPassBuilder*>(it->second.get());
}

std::vector<std::string> RenderGraph::PassBuilderNamesFrom(size_t first) const {
	std::vector<std::string> names;
	for (size_t index = first; index < m_impl->m_passBuilderOrder.size(); ++index) {
		for (const auto& [name, builder] : m_impl->m_passBuildersByName) {
			if (builder.get() != m_impl->m_passBuilderOrder[index]) continue;
			names.push_back(name);
			break;
		}
	}
	return names;
}

RenderPassBuilder& RenderGraph::GetOrCreateRenderPassBuilder(std::string const& name) {
	if (auto it = m_impl->m_passBuildersByName.find(name); it != m_impl->m_passBuildersByName.end()) {
		if (m_impl->m_passNamesSeenThisReset.contains(name)) {
			throw std::runtime_error("Pass names must be unique.");
		}
		if (it->second->Kind() != PassBuilderKind::Render) {
			throw std::runtime_error("Pass builder name collision (render/compute/copy): " + name);
		}
		// A builder kept from an earlier build: its name is taken for the rest of this one.
		m_impl->m_passNamesSeenThisReset.insert(name);
		m_impl->m_passBuilderOrder.push_back(it->second.get());
		return static_cast<RenderPassBuilder&>(*(it->second));
	}
	m_impl->m_passNamesSeenThisReset.insert(name);
	auto ptr = std::unique_ptr<RenderPassBuilder>(new RenderPassBuilder(this, name));
	m_impl->m_passBuilderOrder.push_back(ptr.get());
	m_impl->m_passBuildersByName.emplace(name, std::move(ptr));
	return static_cast<RenderPassBuilder&>(*(m_impl->m_passBuildersByName[name]));
}

QueueSlotIndex RenderGraph::CreateQueue(QueueKind kind, const char* name, QueueAutoAssignmentPolicy autoAssignmentPolicy) {
	const char* logicalName = name ? name : "UserQueue";
	const auto existing = m_impl->m_queueRegistry.FindNamedOwnedSlot(kind, logicalName);
	if (ToUnderlying(existing) != 0xFF) {
		if (m_impl->m_queueRegistry.GetAutoAssignmentPolicy(existing) != autoAssignmentPolicy) {
			throw std::runtime_error(std::format(
				"Queue '{}' was recreated with a different automatic scheduling policy",
				logicalName));
		}
		return existing;
	}
	auto& deviceManager = DeviceManager::GetInstance();
	auto device = deviceManager.GetDevice();
	const rhi::Backend backend = m_impl->m_backendDevices.empty()
		? rhi::Backend::Null
		: m_impl->m_backendDevices.front().backend;
	rhi::Queue queue;
	auto result = device.CreateQueue(static_cast<rhi::QueueKind>(kind), logicalName, queue);
	if (result == rhi::Result::Unsupported) {
		// The device has no further queue of this kind (a Vulkan family's queue count): share the last one of the kind, so the
		// work serializes there instead of failing the graph.
		for (size_t i = m_impl->m_queueRegistry.SlotCount(); i-- > 0;) {
			const auto slot = static_cast<QueueSlotIndex>(static_cast<uint8_t>(i));
			if (m_impl->m_queueRegistry.GetKind(slot) != kind) continue;
			if (m_impl->m_queueRegistry.GetBackendInstance(slot) != BackendInstanceId::Primary) continue; // This queue is the primary device's.
			spdlog::warn("Queue '{}' (kind {}): the device has no further queue of this kind; sharing queue slot {}",
				logicalName, static_cast<int>(kind), i);
			return slot;
		}
	}
	if (result != rhi::Result::Ok) {
		throw std::runtime_error(std::format(
			"Failed to create queue '{}' for kind {}: {}",
			name ? name : "UserQueue",
			static_cast<int>(kind),
			rhi::ResultName(result)));
	}

	m_impl->m_runtime->RegisterQueue(queue);

	// Determine instance number: count existing slots of this kind.
	uint8_t instance = 0;
	for (size_t i = 0; i < m_impl->m_queueRegistry.SlotCount(); ++i) {
		if (m_impl->m_queueRegistry.GetKind(static_cast<QueueSlotIndex>(static_cast<uint8_t>(i))) == kind)
			++instance;
	}
	return m_impl->m_queueRegistry.Register(
		{ kind, instance, BackendInstanceId::Primary, backend },
		queue,
		device,
		autoAssignmentPolicy,
		true,
		logicalName);
}

void RenderGraph::SetMinimumAutomaticSchedulingQueues(QueueKind kind, uint8_t count) {
	const size_t kindIndex = static_cast<size_t>(kind);
	const uint8_t clampedCount = kind == QueueKind::Graphics ? (std::max)(uint8_t(1), count) : (std::max)(uint8_t(1), count);
	m_impl->m_minAutomaticSchedulingQueuesByKind[kindIndex] = clampedCount;

	if (m_impl->m_queueRegistry.SlotCount() > 0) {
		m_impl->EnsureMinimumAutomaticSchedulingQueues();
	}
}


} // namespace org
