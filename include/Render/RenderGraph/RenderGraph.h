#pragma once

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <string_view>
#include <memory>
#include <optional>
#include <functional>
#include <span>
#include <utility>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <typeinfo>
#include <rhi.h>

#include "RenderPasses/Base/RenderPass.h"
#include "Interfaces/IResourceProvider.h"
#include "Render/ResourceRegistry.h"
#include "Render/RecordingTags.h"
#include "Render/Runtime/IStatisticsService.h"
#include "Render/Runtime/IUploadService.h"
#include "Render/Runtime/IDescriptorService.h"
#include "OpenRenderGraph/ExecutionHandle.h"
#include "Render/QueueKind.h"
#include "Render/QueueRegistry.h"
#include "Render/DeviceRegistry.h"
#include "Render/RenderGraph/Aliasing/RenderGraphAliasingSubsystem.h"
#include "Render/RenderGraph/ScheduleTrace.h"
#include "Interfaces/IResourceResolver.h"
#include "Render/RenderGraph/RenderGraphExtension.h"
#include "Render/RenderGraph/RenderGraphTypes.h"
#include "Render/RenderGraph/ModuleBindings.h"
#include "Render/RenderGraph/KeptStateStore.h"

namespace org::memory { class SnapshotProvider; struct ResourceMemoryRecord; }
namespace org::runtime { class IRenderGraphSettingsService; class ITaskService; }

namespace org {

class Runtime;
class Resource;
class RenderPassBuilder;
class ExternalClient;
class IVersionedResource;
struct IHostExecutionData;

namespace ui {
	struct FrameGraphSnapshot;
}

template<typename T>
concept DerivedResource = std::derived_from<T, Resource>;

enum class PassRunMask : uint8_t;
[[nodiscard]] constexpr PassRunMask operator|(PassRunMask a, PassRunMask b) noexcept;

enum class PassRunMask : uint8_t {
	None = 0,
	Immediate = 1u << 0,
	Retained = 1u << 1,
	Both = Immediate | Retained
};

constexpr uint8_t to_u8(PassRunMask v) noexcept {
	return static_cast<uint8_t>(v);
}

[[nodiscard]] constexpr PassRunMask operator&(PassRunMask a, PassRunMask b) noexcept {
	return static_cast<PassRunMask>(to_u8(a) & to_u8(b));
}

[[nodiscard]] constexpr PassRunMask operator|(PassRunMask a, PassRunMask b) noexcept {
	return static_cast<PassRunMask>(to_u8(a) | to_u8(b));
}

[[nodiscard]] constexpr PassRunMask operator^(PassRunMask a, PassRunMask b) noexcept {
	return static_cast<PassRunMask>(to_u8(a) ^ to_u8(b));
}

[[nodiscard]] constexpr PassRunMask operator~(PassRunMask a) noexcept {
	return static_cast<PassRunMask>(~to_u8(a));
}

constexpr PassRunMask& operator&=(PassRunMask& a, PassRunMask b) noexcept { return a = (a & b); }
constexpr PassRunMask& operator|=(PassRunMask& a, PassRunMask b) noexcept { return a = (a | b); }
constexpr PassRunMask& operator^=(PassRunMask& a, PassRunMask b) noexcept { return a = (a ^ b); }

class RenderGraph {
public:
	// Declared at namespace scope (RenderGraphTypes.h, RenderGraphExtension.h), so host and extension headers need not include the
	// graph.
	using RecordingTimestampMode = org::RecordingTimestampMode;
	using GpuPassRangeBegin = org::GpuPassRangeBegin;
	using GpuPassRangeEnd = org::GpuPassRangeEnd;
	using PersistentExecuteTimings = org::PersistentExecuteTimings;
	using PersistentUpdateTimings = org::PersistentUpdateTimings;
	using KeptRunOutcome = org::KeptRunOutcome;
	using KeptRun = org::KeptRun;
	using RenderExtent = org::RenderExtent;
	using ExternalQueueBoundary = org::ExternalQueueBoundary;
	using PersistentRecording = org::PersistentRecording;
	using ExternalInsertKind = org::ExternalInsertKind;
	using ExternalInsertPoint = org::ExternalInsertPoint;
	using PassType = org::PassType;
	using ExternalPassDesc = org::ExternalPassDesc;
	using IRenderGraphExtension = org::IRenderGraphExtension;

	inline bool Has(PassRunMask m, PassRunMask f) {
		return (uint8_t(m) & uint8_t(f)) != 0;
	}

	// How a pass's resolvers lower as persistent groups, decided when the pass declares (while its resolver snapshots
	// still list their declared members): one requirement template list per resolver snapshot, and the declared members
	// the groups cover. Absent when one of the resolvers is not patchable; they then lower as direct entries.
	struct ResolverGroupPlan {
		std::vector<std::vector<ResolverSnapshot::RequirementTemplate>> templates;
		std::unordered_set<uint64_t> memberIDs;
	};

	struct PassAndResources {
		std::shared_ptr<RenderGraphPass> pass;
		bool unifiedDeclaration = false;
		PassParameters resources;
		std::string name;
		std::string techniquePath;
		int statisticsIndex = -1;
		bool collectStatistics = true;
		uint32_t epoch = UINT32_MAX; // persistent::AllEpochs
		bool recordAtExecution = false; // ExternalPassDesc::recordAtExecution

		PassRunMask run = PassRunMask::Both; // default behavior
		std::vector<std::byte> immediateBytecode; // Stores the immediate execution bytecode
		std::shared_ptr<org::imm::KeepAliveBag> immediateKeepAlive = nullptr; // Keeps alive resources used by immediate execution bytecode
		std::vector<std::shared_ptr<Resource>> retainedAnonymousKeepAlive; // Keeps retained anonymous handles alive across frames
		std::vector<ResolverSnapshot> resolverSnapshots; // Versioned resolver snapshots for auto-invalidation
		std::vector<ExternalTimelinePoint> explicitExternalWaitsBeforeTransitions;
		std::optional<ResolverGroupPlan> resolverGroupPlan;
		std::shared_ptr<const org::imm::PreparedBufferCopies> preparedBufferCopies;
	};

	// Transitional tags preserve the current compiler variant while all three
	// ingestion paths now share one queue-agnostic stored representation.
	struct RenderPassAndResources : PassAndResources {};

	struct PresentDependency {
		rhi::Queue queue;
		rhi::TimelinePoint wait{};
		QueueSlotIndex queueSlot{};
		uint64_t batchIndex = 0;
		bool valid = false;
	};

	// A graph on `runtime`'s device, using its services (until replaced with the Set*Service calls).
	explicit RenderGraph(std::shared_ptr<Runtime> runtime);
	Runtime& GetRuntime() const noexcept;
	DeviceInstanceId RegisterBackendDevice(rhi::Backend backend, rhi::Device device);
	const DeviceRegistry& GetDeviceRegistry() const noexcept;
	DeviceInstanceId GetPrimaryDeviceInstance() const noexcept;
	~RenderGraph();
	using AutoAliasReasonCount = org::alias::AutoAliasReasonCount;
	using AutoAliasExcludedResourceDebug = org::alias::AutoAliasExcludedResourceDebug;
	using AutoAliasPoolRangeDebug = org::alias::AutoAliasPoolRangeDebug;
	using AutoAliasPoolDebug = org::alias::AutoAliasPoolDebug;
	using AutoAliasDebugSnapshot = org::alias::AutoAliasDebugSnapshot;
	AutoAliasDebugSnapshot GetAutoAliasDebugSnapshot() const;
	void BuildMemoryIntrospectionFrameGraphSnapshot(
		ui::FrameGraphSnapshot& out,
		const std::vector<org::memory::ResourceMemoryRecord>& memoryRecords) const;
	void AddRenderPass(std::shared_ptr<RenderPass> pass, RenderPassParameters& resources, std::string name = "", std::vector<ResolverSnapshot> resolverSnapshots = {});
	// GPU ranges around every pass this graph records (a GPU profiler's, e.g. Telemetry/NvPerfCapture): used by an
	// execution whose context brings none of its own, which is how a host that builds the context itself
	// (GraphHost, persistent tickets) gets them. Set before executions that should carry them.
	void SetGpuPassRangeCallbacks(GpuPassRangeBegin begin, GpuPassRangeEnd end);
	// Persistent execution: the graph runs from a selected persistent publication, rebuilt only by structural edits.
	// Upload passes (immediate-mode commands) are submitted through the external client before it.
	// The calling thread's CPU time in the last persistent Execute, by phase. Diagnostics: a host that
	// reports where an epoch's time goes reads it after Execute returns.
	const PersistentExecuteTimings& LastPersistentExecuteTimings() const noexcept;
	// The same of the last Update. Diagnostics.
	const PersistentUpdateTimings& LastPersistentUpdateTimings() const noexcept;
	// What the last run of a kept copy did (GraphHost::SetKeptEpochs), and why it recorded. Owner thread.
	const KeptRun& LastKeptRun() const noexcept;
	/**
	 * @brief The revision audit of kept recordings (O-M6-7), off by default (0). Every everyN-th reuse of a kept copy also prepares
	 * the epoch's passes, compares each pass's frame data with the kept recording's (PreparedPass::AuditFrameData), and reports
	 * the passes that differ while their revision says equal (KeptRun::auditMismatches, a warning per pass the first time). The
	 * prepared result is discarded (abandoned): the run still submits the kept recording. Frame data is kept with a recording
	 * only while the audit is on, so a recording kept before it was turned on is not compared. It sees only frame data: what a
	 * pass's Record reads from elsewhere (a manager's state, a pipeline's payload) is outside it. Owner thread.
	 */
	void SetKeptRecordingAudit(uint32_t everyN) noexcept;
	uint32_t KeptRecordingAudit() const noexcept;
	/**
	 * @brief Batch reuse of kept recordings (O-M6-6), off by default. A kept recording is then checked per batch: a batch whose
	 * passes all report revisions that still hold, and whose packet is replayable, is submitted again from the kept recording; the
	 * other batches' passes are prepared and recorded, and the merged recording is kept (KeptRunOutcome::Partial). A batch body
	 * depends only on its own passes and the compiled graph (entry barriers are recorded at submission), so an epoch with passes
	 * that cannot report revisions still reuses the batches without them. What every batch shares is still checked for the whole
	 * recording first, and a failure there records every batch: the build, frame placement, publication, versions, bindings,
	 * descriptor heaps, backings and foreign timelines. The audit (SetKeptRecordingAudit) compares the reused batches' passes. A
	 * staged recording (RecordStagedCopy) is confirmed whole, as before. Owner thread.
	 */
	void SetKeptBatchReuse(bool on) noexcept;
	bool KeptBatchReuse() const noexcept;
	// Schedule introspection (ScheduleTrace.h), off by default. While on, the owner thread traces each executable it selects
	// (the whole-frame one and each epoch's, once per executable: a steady frame builds nothing) and records what each execution
	// waits for at submission beyond its batches' own waits, publishing snapshots of both. Off costs one relaxed load per
	// preparation, execution and ticket completion. Any thread.
	void SetScheduleTraceEnabled(bool enabled) noexcept;
	bool ScheduleTraceEnabled() const noexcept;
	// Any thread: the latest published snapshot; null while off, or before anything executed with it on.
	std::shared_ptr<const PersistentScheduleSnapshot> GetPersistentScheduleSnapshot() const;
	// The schedule of one epoch of the selected executable (UINT32_MAX: the whole frame's), traced now whether introspection is on
	// or not: its passes in order with what each reads and writes. Null before the graph selected an executable, or for an epoch it
	// has no split for. For an application that checks what its graphs read and write against each other once a graph is built
	// (a graph from GraphHost::BuildEpochGraph has its first schedule). Any thread that owns the graph or holds it unattached.
	std::shared_ptr<const ScheduleTrace> TraceSelectedSchedule(uint32_t epoch) const;
	// What happens when a frame's binding edits change which slots share a backing (a resource swapped onto a backing
	// another slot already uses, say). The compiler treats slots that share a backing as one resource, so this needs a
	// new schedule, with the passes of both slots ordered and transitioned against each other.
	// - Inline (default): the frame builds the new schedule before it prepares. The swap takes effect this frame.
	// - Deferred: the frame keeps those slots' current bindings, and a worker builds the new schedule with the new ones.
	//   They take effect when it installs, a frame or more later. Until then the graph still binds and orders the old
	//   backings: a pass that reads its resources through declared views sees the old ones, consistently. A pass that
	//   reads a resource's live descriptors directly would see the new backing without its barriers, and data written
	//   into the new backing on the CPU isn't read until the install.
	// Either way, edits replayed onto a worker build at its install that change these sets build inline.
	enum class SharingChangePolicy : uint8_t { Inline, Deferred };
	void SetSharingChangePolicy(SharingChangePolicy policy) noexcept;
	SharingChangePolicy GetSharingChangePolicy() const noexcept;
	// The frame-wait timeline: a timeline a host's producer of per-frame values signals, once per frame, after the values it
	// wrote for that frame; every batch of an execution waits for the value set for it (SetFrameWaitValue here, or
	// SubmitPersistentTicket's frameWait), so a late producer costs GPU idle, never a CPU wait. Set before the first execution:
	// every packet prepared from then on can wait on it.
	static constexpr uint64_t kFrameWaitTimelineIdentity = UINT64_MAX - 1;
	void SetFrameWaitTimeline(std::shared_ptr<rhi::TimelinePtr> timeline);
	bool HasFrameWaitTimeline() const noexcept;
	// The synchronous executions' wait (Execute): until changed. 0: none.
	void SetFrameWaitValue(uint64_t value) noexcept;
	// Only the batches that declare a late-bound buffer ready at the frame wait (VersionedBuffer::LateReady::FrameWait) wait for
	// it (GraphHost::Desc::scopedFrameWait). Off: every batch does.
	void SetScopedFrameWait(bool scoped) noexcept;
	bool ScopedFrameWait() const noexcept;

	// From now on the graph keeps the backings it bound for the transients it placed, even when a resource now points at another backing.
	// For a graph about to be replaced while its successor is recorded (GraphHost::StageEpochGraph): the successor's alias placement
	// may move those transients, and this graph's kept recordings still bind the old backings. Its new preparations would read the
	// moved resources' descriptors, so it records nothing new after this. Any thread that does not prepare the graph meanwhile.
	void FreezeAliasedBindings();
	// The versioned resources the graph's passes declare, by IVersionedResource::Key, sorted. The graph's first build sets them
	// and each preparation keeps them current. Any thread may read them. Keys only: nothing is kept alive.
	class DeclaredVersions {
	public:
		std::shared_ptr<const std::vector<const void*>> Keys() const noexcept { return m_keys.load(std::memory_order_acquire); }
		bool Declares(const void* key) const noexcept;
		// Whether a slot of `key` was lowered for another slice count than `slices` (array-size versions, VersionedResource).
		bool DeclaresOtherSlices(const void* key, uint32_t slices) const noexcept;
	private:
		friend class RenderGraph;
		std::atomic<std::shared_ptr<const std::vector<const void*>>> m_keys;
		// Each versioned slot's key and slice count, sorted. A key has more than one entry when slots of two counts are declared.
		std::atomic<std::shared_ptr<const std::vector<std::pair<const void*, uint32_t>>>> m_slices;
	};
	// Any thread. The same object for the graph's life. Hosts and tests read what a built graph declares.
	std::shared_ptr<const DeclaredVersions> PersistentDeclaredVersions() const noexcept;

	// The group held for the next ticket, submitted now if this thread is recording an inline late batch while one is held (else
	// nothing). Whatever submits on a queue while a pass records at execution calls it first: the held batches are committed as
	// submitted, so nothing may come ahead of them on the queue (a wait on a value they signal would never end).
	static bool FlushRecordingSubmitCarry();
	// The barriers against another API's work on a queue the graph shares with it. Honored by persistent execution.
	void SetExternalQueueBoundary(ExternalQueueBoundary boundary) noexcept;
	ExternalQueueBoundary GetExternalQueueBoundary() const noexcept;
	std::optional<uint32_t> GetLastExecutedPreparationSlot() const noexcept;
	std::shared_ptr<const IHostExecutionData> GetLastSubmittedFrameData() const noexcept;
	void PrepareExtensionsForBuild();
	// Ends what PrepareExtensionsForBuild began (IRenderGraphExtension::FinishBuild), on the same thread.
	void FinishExtensionsBuild();
	void ShutdownExtensions();
	// Serialized producer boundary. Joins CPU frame work without releasing
	// submitted ownership; the caller can then wait for every device to idle.
	void StopFrameProduction();
	// Owner thread, never blocks: frame production stops, and the queued builds and frame-worker tasks are dropped. Tasks
	// already running and the ownership retirements finish on their own (FrameProductionBusy). For a graph an attach replaces.
	void CancelFrameProduction() noexcept;
	// The scopes whose tasks are still queued or running, as FrameProductionScope bits. None once CancelFrameProduction's
	// work has drained. Never blocks.
	enum FrameProductionScope : uint32_t { kFrameProductionBuild = 1, kFrameProductionWorker = 2, kFrameProductionRetirement = 4 };
	uint32_t FrameProductionBusy() const noexcept;
	// Requires GPU idle. Releases frame ownership after CPU production stopped.
	void ShutdownTaskWorkers();
	// Once its frame production has drained (ShutdownTaskWorkers, or FrameProductionBusy clear), on the thread that places the
	// other graphs' transients: gives back the alias placements the graph made and its requirements in the shared alias arena,
	// as its destruction would. Then the graph may be destroyed on another thread (GraphHost::Desc::destroyRetiredGraphsDetached):
	// nothing else it holds is placed into, or used, by the graphs still running.
	void ReleaseAliasPlacements();
	// The runtime's services for those this graph has none of (never set, or dropped by a rebuild).
	void UseRuntimeServices();
	void ClearExtensions();
	// bindings: how the extension's own names map to this graph's (ModuleBindings.h). Empty: its names are used as they are.
	// The graph reads the extension's manifest (GetManifest) here and throws std::invalid_argument when it is not valid.
	void RegisterExtension(std::unique_ptr<IRenderGraphExtension> ext, std::optional<std::string_view> id = std::nullopt,
		ModuleBindings bindings = {});
	/**
	 * @brief Building thread: whether a module's logical resource name resolves in this graph now. The name is translated
	 * through the extension's bindings, or used as it is without a mapping. It is bound when the result is a registered
	 * resource, a provider key or a resolver. A name bound to "", and in strict bindings a name neither mapped nor owned, is
	 * unbound. An extension asks this for an optional import (ModuleImport::required false) in GatherStructuralPasses and skips
	 * the passes that need it. A shader slot of the name read through OptionalResourceDescriptorIndex then binds UINT32_MAX.
	 * False for an extension this graph does not hold.
	 */
	bool IsModuleImportBound(const IRenderGraphExtension& extension, std::string_view logical) const;
	// The binding scope an extension's names translate through in this graph; null for an extension this graph does not hold.
	// For an extension a host wraps (the wrapper is what the graph registered), the scope applied on this thread: ask from inside
	// a call the graph makes into the extension (PrepareForBuild, GatherStructuralPasses), not from inside another extension's.
	// An extension whose passes another extension gathers (a shadow writer's passes, gathered by the shadow map) sets it on
	// them (ExternalPassDesc::bindingScope), so they keep resolving its names.
	std::shared_ptr<const ModuleBindingScope> ModuleBindingScopeOf(const IRenderGraphExtension& extension) const;
	std::optional<PresentDependency> GetLastPresentDependency() const noexcept;
	// The latest execution (Execute, or the one a ticket prepared). Empty before the first. Owner thread.
	ExecutionHandle LastExecution() const;
	// The pass that leaves the swapchain image ready to present. The signal of its batch is the present dependency
	// (GetLastPresentDependency). Passes that must run after it anchor on GetPresentPass(). Work after the graph that
	// reads its output (a presentation copy) submits through GetExternalClient(), which orders it after the frame.
	void SetPresentPass(std::string name);
	const std::string& GetPresentPass() const noexcept;
	// The swapchain image. It must be a DynamicResource that points at the image being rendered. The graph treats it as a
	// versioned resource whose version for each preparation is the image the wrapper points at then (SwapchainVersions).
	// Recordings that bind it are never kept for reuse (IVersionedResource::PerFrame).
	void SetSwapchainResource(std::shared_ptr<Resource> resource);
	bool IsSwapchainResource(const Resource* resource) const noexcept;
	// The swapchain as a versioned resource. Null without one.
	const std::shared_ptr<const IVersionedResource>& SwapchainVersions() const noexcept;
	org::memory::SnapshotProvider& GetMemorySnapshotProvider();
	const org::memory::SnapshotProvider& GetMemorySnapshotProvider() const;
	void WriteVramUsageDebugDumpNow(uint32_t frameIndex) const;
	void SetStatisticsService(std::shared_ptr<org::runtime::IStatisticsService> service);
	// Whether the graph drives the runtime's frame-indexed services: statistics query slots. One graph on a runtime does
	// (the per-frame one) until those services are per execution (docs/job-graphs.md, Phase 3); a graph executing alongside
	// it (a job graph, on another thread) does not: it records no statistics. Set before Setup.
	void SetDrivesFrameServices(bool drives);
	bool DrivesFrameServices() const noexcept;
	org::runtime::IStatisticsService* GetStatisticsService();
	const org::runtime::IStatisticsService* GetStatisticsService() const;
	void SetUploadService(std::shared_ptr<org::runtime::IUploadService> service);
	org::runtime::IUploadService* GetUploadService();
	const org::runtime::IUploadService* GetUploadService() const;
	std::shared_ptr<org::runtime::IUploadService> RetainUploadService() const;
	void SetDescriptorService(std::shared_ptr<org::runtime::IDescriptorService> service);
	org::runtime::IDescriptorService* GetDescriptorService();
	const org::runtime::IDescriptorService* GetDescriptorService() const;
	// Host shutdown retains the service beyond graph/manager resource owners.
	std::shared_ptr<org::runtime::IDescriptorService> RetainDescriptorService() const;
	void SetRenderGraphSettingsService(std::shared_ptr<org::runtime::IRenderGraphSettingsService> service);
	org::runtime::IRenderGraphSettingsService* GetRenderGraphSettingsService();
	const org::runtime::IRenderGraphSettingsService* GetRenderGraphSettingsService() const;
	void SetTaskService(std::shared_ptr<org::runtime::ITaskService> service);
	org::runtime::ITaskService* GetTaskService();
	const org::runtime::ITaskService* GetTaskService() const;
	void SetStructuralMaterializeCheckpointCallback(std::function<void(std::string_view)> callback);
	void SetStructuralMaterializeResourceCheckpointCallback(std::function<void(std::string_view, std::string_view)> callback);
	//void AllocateResources(PassExecutionContext& context);
	//void CreateResource(std::wstring name);
	std::shared_ptr<Resource> GetResourceByName(const std::string& name);
	std::shared_ptr<Resource> GetResourceByID(const uint64_t id);
	std::shared_ptr<RenderPass> GetRenderPassByName(const std::string& name);

	// Kept state (KeptStateStore.h): what an extension keeps across graph builds, keyed by its registration id. Made with T's
	// default constructor the first time the id asks. Throws for an extension this graph does not hold, or when the id's state
	// has another type. GraphHost's graphs share the host's store (GraphHost::KeptState, DropKeptState).
	template<class T>
	std::shared_ptr<T> KeptState(const IRenderGraphExtension& extension) {
		return GetKeptStateStore()->Get<T>(ExtensionRegistrationId(extension));
	}
	// The store this graph's KeptState reads. GraphHost sets its own before it registers the extensions.
	void SetKeptStateStore(std::shared_ptr<KeptStateStore> store);
	const std::shared_ptr<KeptStateStore>& GetKeptStateStore() const noexcept;

	// The build's render extent (RenderExtent): GraphHost sets it (GraphHost::SetRenderExtent) before the extensions are made.
	// It is fixed for the graph's life, so another extent is another graph. 0 x 0 when the host gave none.
	void SetRenderExtent(RenderExtent extent) noexcept;
	RenderExtent GetRenderExtent() const noexcept;
	// The id the extension was registered under (RegisterExtension). For an extension a host wraps, the id of the binding scope
	// applied on this thread. Throws when the graph does not hold it.
	const std::string& ExtensionRegistrationId(const IRenderGraphExtension& extension) const;
	void RegisterProvider(IResourceProvider* prov);
	void EnsureProviderRegistered(IResourceProvider* prov);
	void RegisterResource(ResourceIdentifier id, std::shared_ptr<Resource> resource, IResourceProvider* provider = nullptr);
	// Replace a symbolic resource only when that identifier was originally
	// registered as a dynamic wrapper.  This preserves the alias across later
	// resolver revisions without changing the handle shape of ordinary
	// resolver-backed resources (for example terrain resource sets).
	void RegisterResolvedResourceAlias(ResourceIdentifier const& id, std::shared_ptr<Resource> resource);

	std::unordered_map<ResourceIdentifier, std::shared_ptr<IResourceResolver>, ResourceIdentifier::Hasher> _resolverMap;

	void RegisterResolver(ResourceIdentifier id, const std::shared_ptr<IResourceResolver>& resolver);
	std::shared_ptr<IResourceResolver> RequestResolver(ResourceIdentifier const& rid, bool allowFailure = false);
	void SetPassTechnique(std::string passName, std::string techniquePath);
	// Adds a structural ordering edge from `beforePass` to `afterPass`.
	// Both passes must exist when the graph is compiled.
	void AddExplicitPassDependency(std::string beforePass, std::string afterPass);

	// The resource registered under rid (RegisterResource), or null. Unlike RequestResourcePtr it asks no provider and is not
	// a lookup (WasLookedUp), so a host can check a registration before it adds its own. The building thread only.
	std::shared_ptr<Resource> RegisteredResource(ResourceIdentifier const& rid) const;
	// The graph's registry: what its passes' registry handles resolve in. A host of several graphs points the shared upload
	// service at the registry of the graph it prepares (GraphHost::ExecuteFrame).
	ResourceRegistry& GetResourceRegistry() noexcept;
	std::shared_ptr<Resource> RequestResourcePtr(ResourceIdentifier const& rid, bool allowFailure = false);
	/**
	 * @brief The resource rid names now: a resolver's first resource (a versioned resource's current version), or else
	 * RequestResourcePtr's. For a host that looks at a resource once, such as a capture. A pass declares the name instead.
	 */
	std::shared_ptr<Resource> RequestCurrentResource(ResourceIdentifier const& rid, bool allowFailure = false);
	ResourceRegistry::RegistryHandle RequestResourceHandle(ResourceIdentifier const& rid, bool allowFailure = false);
	ResourceRegistry::RegistryHandle RequestResourceHandle(Resource* const& pResource, bool allowFailure = false);
	/**
	 * @brief Any thread: whether this graph looked rid up by name (RequestResourcePtr, RequestResourceHandle), found or not. A host
	 * that changes what a name means rebuilds only the graphs that looked it up (GraphHost::RequestRebuildFor).
	 */
	bool LookedUp(ResourceIdentifier const& rid) const;
	// Intern the concrete resources from one coherent resolver snapshot once per
	// resource set.  Retained passes commonly share the same resolver and would
	// otherwise repeat thousands of registry lookups during a loading frame.
	std::shared_ptr<const std::vector<ResourceHandleAndRange>>
		RequestResolverResourceHandles(const ResolverDeclarationState& state);
    // Within a ResolverCaptureScope, every capture of one resolver (by dependency identity) returns the scope's first.
    std::shared_ptr<const ResolverDeclarationState> CaptureResolverDeclarationState(const IResourceResolver& resolver) const;
    using ResolverCaptureScope = org::ResolverCaptureScope;

	//void RegisterECSRenderPhaseEntities(const std::unordered_map<RenderPhase, flecs::entity, RenderPhase::Hasher>& phaseEntities);

	template<DerivedResource T>
	std::shared_ptr<T> RequestResourcePtr(ResourceIdentifier const& rid, bool allowFailure = false) {
		auto basePtr = RequestResourcePtr(rid, allowFailure);

		if (!basePtr) {
			if (allowFailure) {
				return nullptr;
			}

			throw std::runtime_error(
				"RequestResource<" + std::string(typeid(T).name()) +
				">: underlying Resource* is null (rid = " + rid.ToString() + ")"
			);
		}

		auto derivedPtr = std::dynamic_pointer_cast<T>(basePtr);
		if (!derivedPtr) {
			throw std::runtime_error(
				"Requested resource is not a " + std::string(typeid(T).name()) +
				": " + rid.ToString()
			);
		}

		return derivedPtr;
	}

	template<typename PassT, org::PassInputs InputsT, typename... StableCtorArgs>
	RenderPassBuilder& BuildRenderPass(std::string const& name, InputsT&& inputs, StableCtorArgs&&... ctorArgs);

	template<typename PassT, typename... StableCtorArgs>
	RenderPassBuilder& BuildRenderPass(std::string const& name, StableCtorArgs&&... ctorArgs);

	// Unified author-facing path. Queue class is a declaration property, not a
	// C++ base-class choice; typed passes select it through PassBuilder.
	template<typename PassT, org::PassInputs InputsT, typename... StableCtorArgs>
	RenderPassBuilder& BuildPass(std::string const& name, InputsT&& inputs, StableCtorArgs&&... ctorArgs) {
		return BuildRenderPass<PassT>(name, std::forward<InputsT>(inputs),
			std::forward<StableCtorArgs>(ctorArgs)...);
	}

	template<typename PassT, typename... StableCtorArgs>
	RenderPassBuilder& BuildPass(std::string const& name, StableCtorArgs&&... ctorArgs) {
		return BuildRenderPass<PassT>(name, std::forward<StableCtorArgs>(ctorArgs)...);
	}
	// The builder of a pass built since the last reset, for settings applied after the fact (placement). Null if none.
	RenderPassBuilder* FindPassBuilder(std::string const& name);
	// The passes built since the last reset, in build order: how many, and the names of those from `first` on. A host
	// that labels the passes a declaration builds (its own epoch tags, say) reads the count before it and the names after.
	size_t PassBuilderCount() const noexcept;
	std::vector<std::string> PassBuilderNamesFrom(size_t first) const;

	/// Create a new queue of the given kind and register it with the render graph.
	/// Must be called after Setup() and before the first Execute().
	QueueSlotIndex CreateQueue(
		QueueKind kind,
		const char* name,
		QueueAutoAssignmentPolicy autoAssignmentPolicy = QueueAutoAssignmentPolicy::AllowAutomaticScheduling);
	void SetMinimumAutomaticSchedulingQueues(QueueKind kind, uint8_t count);
	uint8_t GetMinimumAutomaticSchedulingQueues(QueueKind kind) const noexcept;

	/// Access the queue registry (read-only).
	const QueueRegistry& GetQueueRegistry() const noexcept;
	QueueRegistry& GetQueueRegistry() noexcept;
	// Before Setup: the primary queues' timelines (graphics, compute, copy, in that order) come from another registry
	// (QueueRegistry::SharedTimelineOf), so this graph's work and the other graph's share them. Executions of graphs on one
	// queue's timeline need no waits on each other there; the ledger drops a wait on the consumer's own timeline. The graph
	// neither waits on nor retires shared timelines when it goes. Empty: timelines of its own.
	void SetSharedQueueTimelines(std::vector<SharedQueueTimeline> timelines);
	// Before CompileStructural: the graph takes only the passes of this host epoch (ExternalPassDesc::epoch) and the untagged
	// ones from its extensions, so it compiles, admits and executes that epoch alone (GraphHost: one graph per epoch).
	// persistent::AllEpochs (the default) takes every pass.
	void SetPassEpochFilter(uint32_t epoch) noexcept;
	uint32_t PassEpochFilter() const noexcept;
	// A value that every recording of this graph carries under key (RecordingContext::Tag), such as the pipeline versions its
	// passes bind. Each extension tags under its own key, so several can tag one graph. Set while the graph is built (an
	// extension's PrepareForBuild), before it first executes. A null tag removes the key.
	void SetRecordingTag(const RecordingTagKey& key, std::shared_ptr<const void> tag);
	// The tag under key, null without one.
	const void* RecordingTag(const RecordingTagKey& key) const noexcept;
	// Every tag, as the graph's recordings carry them. Null before the first SetRecordingTag.
	const std::shared_ptr<const org::RecordingTags>& RecordingTagSet() const noexcept;
	// Whether the graph's epoch (PassEpochFilter) is an external one, whose graphics work the host runs in its own stream. Its
	// extensions may then declare passes recorded at execution (ExternalPassDesc::RecordAtExecution). GraphHost sets this before
	// it builds the graph, so an extension can read it while it gathers its passes.
	bool PassEpochInHostStream() const noexcept;
	// Whether a pass of the graph's epoch declared RecordAtExecution is recorded at execution: in the host's stream (an external
	// epoch) or inline at submission (SetInlineAtExecution). Otherwise an extension records it ahead, as any other pass.
	bool PassEpochRecordsAtExecution() const noexcept;

	/// The graph's external client (OpenRenderGraph/ExternalClient.h). Use it to submit GPU work recorded outside the
	/// graph, such as uploads and readbacks. It uses this graph's queue slots, and its work is ordered with the graph's
	/// executions in submission order. The graph's own uploads go through it too.
	/// Created on first use. Call it after Setup. Any thread.
	ExternalClient& GetExternalClient();
	/// The client the relocation batch submits through (relocation::CommitContext::client): the same queue slots, with room for
	/// 256 submissions of its own, so a commit never waits for the room other external work takes. Created on first use. Call it
	/// after Setup. Any thread.
	ExternalClient& GetRelocationClient();

	// A structural build is in flight or waiting to be installed: executions still run the publication before it.
	bool HasPendingStructuralBuild() const;
	// The graph's state and the calls GraphHost and GraphInstance drive it with (src/Render/RenderGraph/RenderGraphImpl.h). Opaque to
	// applications.
	struct Impl;
	Impl& Internals() noexcept { return *m_impl; }
	const Impl& Internals() const noexcept { return *m_impl; }

private:
	RenderPassBuilder& GetOrCreateRenderPassBuilder(std::string const& name);
	std::unique_ptr<Impl> m_impl;
};

} // namespace org

#include "Render/PassBuilders.h"

namespace org {

template<typename PassT, org::PassInputs InputsT, typename... StableCtorArgs>
RenderPassBuilder& RenderGraph::BuildRenderPass(std::string const& name, InputsT&& inputs, StableCtorArgs&&... ctorArgs) {
    static_assert(DerivedRenderPass<PassT>);
    auto& builder = GetOrCreateRenderPassBuilder(name);
    builder.template Instantiate<PassT>(std::forward<InputsT>(inputs), std::forward<StableCtorArgs>(ctorArgs)...);
    return builder;
}

template<typename PassT, typename... StableCtorArgs>
RenderPassBuilder& RenderGraph::BuildRenderPass(std::string const& name, StableCtorArgs&&... ctorArgs) {
    static_assert(DerivedRenderPass<PassT>);
    auto& builder = GetOrCreateRenderPassBuilder(name);
    builder.template Instantiate<PassT>(std::forward<StableCtorArgs>(ctorArgs)...);
    return builder;
}

} // namespace org
