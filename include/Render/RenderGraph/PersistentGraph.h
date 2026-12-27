#pragma once
#include <chrono>
#include <string>

#include "Render/RenderGraph/GraphCompiler.h"
#include "Render/RenderGraph/ExecutionState.h"
#include "Resources/GoneBackings.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <utility>
#include "Render/PublicationBindingBundle.h"
#include "Render/Runtime/WaitOrder.h"

namespace org::persistent {

// Epochs: a host that submits the graph at several points of its own frame (a
// renderer embedded in another engine) tags passes with the epoch they belong to.
// The program compiles once over the whole frame, epochs in their declared order,
// so scheduling and alias placement see every lifetime of the frame; each epoch
// also gets an executable of its own passes, which is what runs at that epoch.
// Untagged passes (AllEpochs) belong to every epoch, which with no tags at all is
// the whole graph in every execution.
inline constexpr uint32_t AllEpochs = UINT32_MAX;

struct ResourceSlotId {
    uint32_t index = UINT32_MAX, generation = 0;
    bool operator==(const ResourceSlotId&) const = default;
};
struct PassId {
    uint32_t index = UINT32_MAX, generation = 0;
    bool operator==(const PassId&) const = default;
};
struct ResourceGroupId {
    uint32_t index = UINT32_MAX, generation = 0;
    bool operator==(const ResourceGroupId&) const = default;
};
class BindingToken {
    friend class GraphEditTransaction;
    friend class SelectedPublication;
    uint64_t domain = 0, layoutRevision = 0;
    uint64_t declarationId = 0;
    PassId pass;
    uint32_t ordinal = UINT32_MAX;
    BindingToken(uint64_t d, uint64_t revision, PassId p, uint32_t entry, uint64_t id)
        : domain(d), layoutRevision(revision), declarationId(id), pass(p), ordinal(entry) {}
public:
    BindingToken() = default;
};
class ViewToken {
    friend class GraphEditTransaction;
    friend class SelectedPublication;
    BindingToken binding;
    uint32_t ordinal = UINT32_MAX;
    uint64_t declarationId = 0;
    ViewToken(BindingToken token, uint32_t entry, uint64_t id) : binding(token), ordinal(entry), declarationId(id) {}
public:
    ViewToken() = default;
};
struct GroupAccess {
    PassId pass;
    compiler::CompileResourceState state;
    uint32_t phase = 0;
    std::optional<compiler::CompileRange> range;
};
struct ResourceGroup {
    compiler::CompileResourceShape memberShape;
    uint64_t membershipRevision = 1;
    std::vector<ResourceSlotId> members;
    // Reverse subscriptions are authored once, never reconstructed by frames.
    std::vector<GroupAccess> subscribers;
    uint32_t generation = 1;
    bool active = true;
    rhi::ResourceType memberType = rhi::ResourceType::Unknown;
};
// Pointer-free recording contract. Initial states, debug names and allocation
// optimization hints are not binding compatibility and remain publication data.
struct NativeBindingContract {
    rhi::ResourceType type = rhi::ResourceType::Unknown;
    rhi::HeapType heapType = rhi::HeapType::DeviceLocal;
    rhi::HeapFlags heapFlags = rhi::HeapFlags::None;
    rhi::ResourceFlags requiredFlags{};
    uint64_t minimumBufferBytes = 0, maximumBufferBytes = 0;
    rhi::Format format = rhi::Format::Unknown;
    uint32_t width = 0, height = 0, depthOrLayers = 0, mips = 0, samples = 0;
    std::vector<rhi::Format> castableFormats;
    static NativeBindingContract Capture(const rhi::ResourceDesc& description);
    bool Matches(const rhi::ResourceDesc& description, compiler::CompileResourceShape shape) const;
};
struct LogicalGraph {
    struct PassSlot {
        struct BindingEntry {
            struct ViewRequirement { BindlessViewRequest request; uint64_t declarationId = 0; };
            ResourceSlotId resource; uint64_t declarationId = 0;
            std::vector<ViewRequirement> requiredViews;
        };
        uint32_t generation = 1; bool active = true;
        uint64_t layoutRevision = 1;
        std::vector<BindingEntry> bindingSlots;
        std::shared_ptr<const void> recordingInterface;
        uint32_t epoch = AllEpochs;
        std::string debugName;  // diagnostics only (SetPassDebugName)
    };
    // Execution order of the epochs within one host frame. Epochs not listed
    // follow the listed ones in ascending order.
    std::vector<uint32_t> epochOrder;
    uint64_t domain = 0;
    compiler::GraphCompileStructure declarations;
    std::vector<ResourceGroup> groups;
    std::vector<PassSlot> passSlots;
    std::vector<uint8_t> resourceActive;
    std::vector<std::optional<NativeBindingContract>> nativeContracts;
    std::vector<std::vector<std::pair<uint32_t,uint32_t>>> bindingSubscribers;
    // Group index per slot (NoGroup / MultipleGroups), so binding edits check a
    // member's group class without scanning every group's member list.
    static constexpr uint32_t NoGroup = UINT32_MAX, MultipleGroups = UINT32_MAX - 1;
    std::vector<uint32_t> groupBySlot;
};

// Numeric physical identity plus exact ownership. No native handles are used by
// the logical compiler. State and timeline admission remain execution-specific.
struct BindingVersion {
    static BindingVersion FromSnapshot(std::shared_ptr<const ResourceBindingSnapshot> snapshot,
        const compiler::PreparedBackingState& initial, uint64_t descriptorRevision = 0,
        uint64_t contentRevision = 0);
    uint64_t identity = 0, backingRevision = 0, descriptorRevision = 0;
    uint64_t contentRevision = 0, waitRevision = 0;
    compiler::CompileResourceShape shape;
    std::shared_ptr<const void> owner;
    std::shared_ptr<const compiler::PreparedBackingState> admission;
    bool active = true;
    // A reserved slot is active and compiled but currently has no backing.
    // Admission and recording skip it; binding one later is not structural.
    bool bound = true;
    uint32_t slotGeneration = 1;
    std::shared_ptr<const ResourceBindingSnapshot> recording;
    using DescriptorTable = std::map<uint64_t,std::vector<rhi::DescriptorSlot>>;
    std::shared_ptr<const DescriptorTable> preparedViews;
};
class BindingTable {
public:
    static constexpr uint32_t PageSize = 32;
    using Page = std::array<BindingVersion, PageSize>;
    const BindingVersion& At(ResourceSlotId slot) const;
    ResourceSlotId CurrentSlot(uint32_t index) const;
    // Null for retired slots; reserved (unbound) slots are returned.
    const BindingVersion* TryAt(uint32_t index) const noexcept;
    uint32_t Size() const noexcept { return m_size; }
private:
    friend class GraphEditTransaction;
    std::vector<std::shared_ptr<const Page>> m_pages;
    static constexpr uint32_t IdentityBuckets = 64;
    using IdentityBucket = std::map<uint64_t,std::vector<uint32_t>>;
    std::array<std::shared_ptr<const IdentityBucket>,IdentityBuckets> m_identities;
    uint32_t m_size = 0;
};

struct ExecutableGeneration {
    uint64_t structuralRevision = 0;
    std::shared_ptr<const compiler::Schedule> graph;
    // Compiler enumeration is private to this generation. Admission resolves
    // stable slots through this immutable map, never assumes table density.
    std::vector<ResourceSlotId> resourceSlots;
    // Retained once per structural generation for the production submission
    // adapter. No frame creates or reconstructs this immutable compiler input.
    std::shared_ptr<const compiler::GraphCompileInput> compileInput;
    // Production recording/submission mapping, prepared once with the executable.
    // Retired logical pass slots remain empty; active slots keep stable indices.
    std::shared_ptr<const compiler::GraphExecutionLayout> executionLayout;
    std::vector<uint32_t> resourceIndexBySlot;
    std::vector<std::vector<uint32_t>> incomingBatchesByResource;
    std::vector<uint32_t> incomingStateBatchByResource;
    // Per epoch (in execution order), the executable of that epoch's passes plus
    // the untagged ones, compiled over the same bindings and alias placements as
    // this whole-frame executable. Empty when no pass is tagged.
    std::vector<std::pair<uint32_t, std::shared_ptr<const ExecutableGeneration>>> epochs;
};
class SelectedPublication {
public:
    // The publication an epoch executes: these bindings, the epoch's executable.
    // Null when the program has no epochs, or none of its passes is in this one
    // (the caller then executes this publication, or nothing). Cached.
    std::shared_ptr<const SelectedPublication> ForEpoch(uint32_t epoch) const;
    bool HasEpochs() const noexcept { return executable && !executable->epochs.empty(); }
    const BindingVersion& Resolve(BindingToken token) const;
    rhi::Resource ResolveNative(BindingToken token) const;
    rhi::DescriptorSlot Resolve(ViewToken token) const;
    // The slot a pass's binding names, and the view a view token requests. A slot this publication leaves unbound (a
    // versioned slot) has no prepared views here: its views come from the preparation's bindings.
    ResourceSlotId SlotOf(BindingToken token) const;
    ResourceSlotId SlotOf(ViewToken token) const { return SlotOf(token.binding); }
    BindlessViewRequest RequestOf(ViewToken token) const;
    // The pass's existing binding of `resource` that requires every view in `views`, from this publication's logical
    // graph, with those views' tokens in the same order. A pass that declares again with the same slots takes these
    // instead of editing the graph. Nullopt when no binding of the pass has them all.
    std::optional<std::pair<BindingToken, std::vector<ViewToken>>> FindBinding(PassId pass, ResourceSlotId resource,
        std::span<const BindlessViewRequest> views) const;
    // Its executable's resources' admission states, in compiler resource order and checked against it
    // (compiler::ValidatePreparedBackingOrder): what every admission of it starts from, and the set's id (AdmissionBackingSet::Id).
    // Made once, on first use.
    std::pair<std::shared_ptr<const std::vector<compiler::PreparedBackingState>>, uint64_t> AdmissionBackings() const;
    const uint64_t revision;
    const std::shared_ptr<const ExecutableGeneration> executable;
    const BindingTable bindings;
    const std::shared_ptr<const LogicalGraph> logical;
    const std::weak_ptr<const SelectedPublication> source;
private:
    friend class GraphProgram;
    friend class GraphEditTransaction;
    SelectedPublication(uint64_t value, std::shared_ptr<const ExecutableGeneration> generation,
        BindingTable table, std::shared_ptr<const LogicalGraph> program,
        std::weak_ptr<const SelectedPublication> base = {})
        : revision(value), executable(std::move(generation)), bindings(std::move(table)), logical(std::move(program)), source(std::move(base)) {}
    mutable std::mutex m_epochMutex;
    mutable std::vector<std::pair<uint32_t, std::shared_ptr<const SelectedPublication>>> m_epochViews;
    mutable std::shared_ptr<const std::vector<compiler::PreparedBackingState>> m_admissionBackings;  // m_epochMutex
    mutable uint64_t m_admissionBackingSet = 0;  // m_epochMutex
};

// An admission's backings, in compiler resource order: its publication's (SelectedPublication::AdmissionBackings, shared by every
// admission of it), copied the first time the frame changes one (a rebinding, an incoming state: Mutable).
class AdmissionBackingSet {
public:
    AdmissionBackingSet() = default;
    AdmissionBackingSet(std::shared_ptr<const std::vector<compiler::PreparedBackingState>> shared, bool validated, uint64_t id = NewId())
        : m_shared(std::move(shared)), m_id(id), m_validated(validated) {}
    // A copy shares the backings until either side changes one.
    AdmissionBackingSet(const AdmissionBackingSet& other) : m_shared(other.m_shared), m_id(other.m_id), m_validated(other.m_validated) {}
    AdmissionBackingSet& operator=(const AdmissionBackingSet& other) {
        if (this != &other) { m_shared = other.m_shared; m_owned.reset(); m_id = other.m_id; m_validated = other.m_validated; }
        return *this;
    }
    // Names these backings, never reused: the ledgers find a set's entries once by key, then by index (compiler::detail::
    // BackingTable::Resolve). A change gives the set a new one.
    uint64_t Id() const noexcept { return m_id; }
    static uint64_t NewId() noexcept {
        static std::atomic<uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
    }
    AdmissionBackingSet(AdmissionBackingSet&&) noexcept = default;
    AdmissionBackingSet& operator=(AdmissionBackingSet&&) noexcept = default;
    size_t size() const noexcept { return m_shared ? m_shared->size() : 0; }
    bool empty() const noexcept { return size() == 0; }
    const compiler::PreparedBackingState& operator[](size_t index) const { return (*m_shared)[index]; }
    std::span<const compiler::PreparedBackingState> Span() const noexcept {
        return m_shared ? std::span<const compiler::PreparedBackingState>(*m_shared) : std::span<const compiler::PreparedBackingState>{};
    }
    operator std::span<const compiler::PreparedBackingState>() const noexcept { return Span(); }
    auto begin() const noexcept { return Span().begin(); }
    auto end() const noexcept { return Span().end(); }
    // The backings to change: this set's own copy from now on (no longer checked against the graph's order).
    std::vector<compiler::PreparedBackingState>& Mutable() {
        if (!m_owned) {
            m_owned = std::make_shared<std::vector<compiler::PreparedBackingState>>(
                m_shared ? *m_shared : std::vector<compiler::PreparedBackingState>{});
            m_shared = m_owned;
            m_id = NewId();
        }
        m_validated = false;
        return *m_owned;
    }
    // The backings, kept as they are: a change after this copies them again.
    std::shared_ptr<const std::vector<compiler::PreparedBackingState>> Shared() const {
        m_owned.reset();
        return m_shared;
    }
    bool Validated() const noexcept { return m_validated; }
private:
    std::shared_ptr<const std::vector<compiler::PreparedBackingState>> m_shared;
    mutable std::shared_ptr<std::vector<compiler::PreparedBackingState>> m_owned;  // m_shared, while only this set has it
    uint64_t m_id = 0;
    bool m_validated = false;
};

// Build may run on a worker. Installation is an O(1) revision check. A rejected
// or failed build never changes the selected publication.
class GraphEditTransaction {
public:
    explicit GraphEditTransaction(std::shared_ptr<const SelectedPublication> base);
    GraphEditTransaction(const GraphEditTransaction&) = delete;
    GraphEditTransaction& operator=(const GraphEditTransaction&) = delete;
    GraphEditTransaction(GraphEditTransaction&&) noexcept = default;
    GraphEditTransaction& operator=(GraphEditTransaction&&) noexcept = default;
    ResourceSlotId AddResource(compiler::CompileResourceShape shape, BindingVersion binding);
    // Reserved capacity: the slot participates in compilation with a placeholder
    // backing so a later BindReserved/Unbind is a binding-only edit. The optional
    // contract is checked when a real binding arrives.
    ResourceSlotId ReserveResource(compiler::CompileResourceShape shape,
        std::optional<NativeBindingContract> contract = {});
    void BindReserved(ResourceSlotId slot, BindingVersion binding);
    // Slot indices this transaction currently binds to one physical identity.
    // Every such slot must carry the same admission state when the edit builds.
    std::vector<uint32_t> SlotsSharingIdentity(uint64_t identity) const;
    void Unbind(ResourceSlotId slot);
    // Slots that share one backing (one physical identity) are one resource to the compiler: their passes are
    // ordered and transitioned as users of the same memory. A binding-only edit that changes which slots share a
    // backing therefore needs a new schedule, and Build compiles one. SharingChanges lists the slots whose set of
    // sharing slots differs from the base publication's. Empty for an edit that is already structural.
    // The new schedule keeps the placement orderings, which were made for the old one. They can contradict the new
    // dependencies, or not cover a merged slot's new users: then Build throws. The transaction stays usable: clear the
    // placement orderings, build a schedule (validateAliasOrder=false), place again and build.
    std::vector<uint32_t> SharingChanges() const;
    // The binding this transaction has for a slot index. Null for a retired slot.
    const BindingVersion* BindingAt(uint32_t index) const noexcept { return m_bindings.TryAt(index); }
    // Whether ReplaceBinding(slot, binding) would be admitted as far as alias placement goes. A binding-only edit cannot give a
    // slot a placement it did not have, or move its placement (heap, pool, offset, size, continuation): the selected executable
    // never checked the new overlaps, so only a structural edit may (ReplaceBinding throws). Always true once the edit is structural.
    bool AdmitsPlacementOf(ResourceSlotId slot, const BindingVersion& binding) const;
    // Takes the edits that change which slots share a backing out of this transaction, so the rest builds as a
    // binding-only edit. Each such slot goes back to its base binding, and the bindings taken out are returned for a
    // structural build of their own (on a worker, say). Slots are taken out in whole sharing sets: after the split,
    // no slot's sharing set differs from the base. Returns nothing and leaves the transaction unchanged when a
    // split isn't possible: the edit is structural, or a slot to take out has no bound base binding (a new slot, or
    // a reserved slot being bound).
    std::optional<std::vector<std::pair<ResourceSlotId, BindingVersion>>> SplitSharingChanges();
    void RemoveResource(ResourceSlotId slot);
    void SetNativeBindingContract(ResourceSlotId slot, NativeBindingContract contract);
    // Passes are ordered by authored order (hazard direction, tie-breaks). By
    // default a pass is placed at index * kAuthoredOrderStride, leaving room to
    // insert passes between existing ones with an explicit order.
    static constexpr uint32_t kAuthoredOrderStride = 1024;
    PassId AddPass(compiler::CompilePass pass, std::optional<uint32_t> authoredOrder = std::nullopt);
    uint32_t AuthoredOrder(PassId pass) const;
    void ReplacePass(PassId pass, compiler::CompilePass declaration);
    void RemovePass(PassId pass);
    void SetPassRecordingInterface(PassId pass, std::shared_ptr<const void> recordingInterface);
    // Structural: the epoch the pass executes in (AllEpochs: every one).
    void SetPassEpoch(PassId pass, uint32_t epoch);
    // The pass's name in diagnostics (an ordering failure names its passes). Not structural.
    void SetPassDebugName(PassId pass, std::string name);
    // Structural: the order the host executes its epochs in within a frame.
    void SetEpochOrder(std::vector<uint32_t> order);
    BindingToken Declare(PassId pass, ResourceSlotId resource,
        compiler::CompileRange range, compiler::CompileResourceState state);
    BindingToken DeclareDependency(PassId pass, ResourceSlotId resource, bool write);
    // A descriptor binding for a group position. Group access supplies hazards;
    // unused reserved positions must not become mandatory direct accesses.
    BindingToken BindGroupMember(PassId pass, ResourceGroupId group, ResourceSlotId resource);
    void DeclarePostcondition(BindingToken binding, compiler::CompileRange range,
        compiler::CompileResourceState state);
    ViewToken DeclareView(BindingToken binding, BindlessViewRequest view);
    // Adapter path for logical declarations preceding alias materialization.
    // Bound versions are validated immediately; placeholders are validated by ReplaceBinding.
    ViewToken RequireView(BindingToken binding, BindlessViewRequest view);
    void AddOrdering(PassId before, PassId after);
    void AddPlacementOrdering(PassId before, PassId after);
    // Drops every placement ordering (structural). Alias planning re-derives
    // them from the schedule of the new executable.
    void ClearPlacementOrderings();
    void ReplaceResourceContract(ResourceSlotId slot, compiler::CompileResourceShape shape, BindingVersion binding);
    void SetQueues(std::vector<compiler::CompileQueue> queues);
    // GraphCompileStructure::shuffleSeed.
    void SetShuffleSeed(uint64_t seed);
    // GraphCompileStructure::orderByLevel and transients (one per slot; the slots past the end have none).
    void SetOrderByLevel(bool enabled);
    // GraphCompileStructure::onePassPerBatch.
    void SetOnePassPerBatch(bool enabled);
    void SetTransients(std::vector<compiler::CompileTransient> transients);
    void ReplaceBinding(ResourceSlotId slot, BindingVersion binding);
    ResourceSlotId AddSnapshot(std::shared_ptr<const ResourceBindingSnapshot> snapshot,
        const compiler::PreparedBackingState& initial, uint64_t descriptorRevision = 0, uint64_t contentRevision = 0);
    void ReplaceSnapshot(ResourceSlotId slot, std::shared_ptr<const ResourceBindingSnapshot> snapshot,
        const compiler::PreparedBackingState& initial, uint64_t descriptorRevision = 0, uint64_t contentRevision = 0);
    ResourceGroupId AddGroup(compiler::CompileResourceShape memberShape, std::vector<ResourceSlotId> members);
    void ReplaceGroupMembers(ResourceGroupId group, std::vector<ResourceSlotId> members);
    // Appends `count` reserved member slots (structural). Binding them later is
    // a binding-only edit; this is how streaming membership stays non-structural.
    std::vector<ResourceSlotId> ReserveGroupMembers(ResourceGroupId group, uint32_t count);
    void SetGroupResourceClass(ResourceGroupId group, rhi::ResourceType type);
    void DeclareGroupAccess(PassId pass, ResourceGroupId group,
        compiler::CompileResourceState state, uint32_t phase,
        std::optional<compiler::CompileRange> range = {});
    void RemoveGroupAccess(PassId pass, ResourceGroupId group);
    void RemoveGroup(ResourceGroupId group);
    static void UnindexGroupMember(LogicalGraph& logical, ResourceSlotId slot, uint32_t groupIndex);
    // validateAliasOrder=false builds a schedule-only publication for alias
    // planning: existing placements may be unordered against new users. Such a
    // publication must not be installed; plan, re-edit and build again.
    std::shared_ptr<const SelectedPublication> Build(compiler::CompileWorkspace& workspace,
        const std::atomic_bool& cancelled, bool validateAliasOrder = true);
    uint64_t BaseRevision() const noexcept;
    // Producer-side preparation failure makes the entire edit unselectable.
    void Abort() noexcept { m_failed = true; }
private:
    compiler::GraphCompileStructure& EditStructure();
    LogicalGraph& EditLogical(bool structural = true);
    void ValidatePass(PassId pass) const;
    void ClearPassBindings(PassId pass);
    BindingToken DeclareBinding(PassId pass, ResourceSlotId resource, std::optional<bool> write);
    std::shared_ptr<const SelectedPublication> m_base;
    std::optional<LogicalGraph> m_logical;
    BindingTable m_bindings;
    std::map<uint32_t, std::shared_ptr<BindingTable::Page>> m_changedPages;
    std::map<uint32_t, std::shared_ptr<BindingTable::IdentityBucket>> m_changedIdentities;
    bool m_failed = false;
    bool m_structuralChanged = false;
};

// Checks that `executable` merges exactly the bound slots of `bindings` that share a backing: slots of one backing
// are one compiled resource, and one compiled resource is one backing. Also checks each epoch executable. Throws
// std::logic_error naming the slots when not. SynchronousAdmission::Prepare runs it while sharing validation is on.
void ValidateSharedBackings(const ExecutableGeneration& executable, const BindingTable& bindings);
// Sharing validation at admission. On by default in debug builds; SetSharingValidation turns it on or off.
void SetSharingValidation(bool enabled) noexcept;
bool SharingValidationEnabled() noexcept;

class GraphProgram {
public:
    explicit GraphProgram(std::function<void(std::shared_ptr<const void>)> retireOwnership = {});
    GraphEditTransaction BeginEdit() const;
    std::shared_ptr<const SelectedPublication> Select() const;
    bool Install(const GraphEditTransaction& transaction,
        std::shared_ptr<const SelectedPublication> ready);
    bool Install(std::shared_ptr<const SelectedPublication> ready);
    // Installs a publication built from an older base after the caller has
    // replayed every edit installed since onto it. The publication is
    // renumbered as the successor of the current selection.
    bool InstallRebased(std::shared_ptr<const SelectedPublication> ready);
private:
    mutable std::mutex m_mutex;
    std::shared_ptr<const SelectedPublication> m_selected;
    std::function<void(std::shared_ptr<const void>)> m_retireOwnership;
};

// One resource used by an external client. An external client is GPU work recorded outside any graph, such as
// uploads or readbacks. It is ordered against graph executions through the same admission.
// See docs/job-graphs.md, "External clients".
struct ExternalAccess {
    BindingVersion binding;  // the backing, with its admission state
    compiler::CompileRange range;
    compiler::CompileResourceState state;
};
// Builds the publication for an external client: a graph with a single pass on `queue` that makes every access.
// `base` is an empty program the caller keeps; nothing is installed into it.
// Admit the result like any execution (SynchronousAdmission::Prepare, Readmit, Commit). Its entry barriers and waits
// hand each resource over from its previous user; record them before the client's own commands.
// The structure only depends on the shapes and states of the accesses, so repeated shapes hit the schedule cache.
std::shared_ptr<const SelectedPublication> BuildExternalPublication(const GraphProgram& base,
    std::span<const compiler::CompileQueue> queues, uint32_t queue, std::span<const ExternalAccess> accesses,
    compiler::CompileWorkspace& workspace);

// Adapter into the existing production state/hazard ledgers. Recording payloads
// remain caller-owned; this view roots the exact selected publication.
struct FrameAdmission {
    uint64_t sequence = 0, domain = 0;
    std::shared_ptr<const SelectedPublication> publication;
    AdmissionBackingSet backings;
    // The barrier plan: its own, or (sharedBarriers) a prediction's, shared with it (Barriers).
    compiler::PreparedExecutionBarrierPlan barriers;
    std::shared_ptr<const compiler::PreparedExecutionBarrierPlan> sharedBarriers;
    // An entry-only admission's prediction (SynchronousAdmission's, per executable), which its commit takes the ledger's grids from.
    std::shared_ptr<compiler::StatePrediction> prediction;
    // The plan came from a prediction whose states held (the last one or an earlier one the slot kept), not from planning.
    bool predicted = false;
    const compiler::PreparedExecutionBarrierPlan& Barriers() const noexcept { return sharedBarriers ? *sharedBarriers : barriers; }
    std::vector<std::vector<compiler::ExecutionTimelinePoint>> incomingWaits;
    // Per batch, (compiler resource index, wait): every earlier access (writer and readers, any queue) the ledger holds of each
    // resource the batch uses first and that some batch off the upload queue uses (SynchronousAdmission::SetUploadQueue; empty
    // without one). What an upload into the resource recorded on another queue than the upload queue, ahead of the execution,
    // must wait for (RenderGraph::Impl::RecordTakenUploads' queue-scoped uploads); incomingWaits gives a read only the writer. A resource
    // may name a timeline more than once: its waits are the latest value per timeline.
    compiler::BackingAccessAdmissionLedger::ResourceWaits boundaryAccessWaits;
    std::vector<uint64_t> queueTimelines;
    // As prepared: the queues' submitted points, and the frame's own waits (producer waits, incoming states) before the ledgers'.
    // A readmission (SynchronousAdmission::Readmit) starts over from them.
    std::vector<compiler::ExecutionTimelinePoint> queuePoints;
    std::vector<std::vector<compiler::ExecutionTimelinePoint>> ownWaits;
    struct IncomingEffect {
        rhi::ResourceHandle resource;
        uint64_t revision;
        compiler::ExecutionTimelinePoint completion;
        uint32_t firstBatch;
    };
    std::vector<IncomingEffect> incomingEffects;
    // Compiler resource indices whose backing was supplied by the frame
    // (swapchain images and similar late-bound imports), not the publication.
    std::vector<uint32_t> rebound;
    // The aliased backings the alias ledger made enter from Undefined (AliasAccessAdmissionLedger::Resolve) when it
    // was admitted.
    std::vector<rhi::ResourceHandle> aliasActivations;
    // Admitted for a body recorded already (SynchronousAdmission::PrepareAtSubmission): the plan has the entry barriers, releases
    // and the ledger's commits, not the body's barriers.
    bool entryOnly = false;
    // The access stream its commit goes to (BackingAccessAdmissionLedger::OpenStream), 0 for none.
    uint64_t stream = 0;
    // Compiler resource indices (ascending) no running pass of the execution touched (compiler::UntouchedResources), set by its
    // submission. Its commit leaves their ledger states as they were.
    std::vector<uint32_t> unmoved;
};
// Frame-supplied backing for a slot the publication deliberately leaves
// unbound: a versioned slot's version for this frame. The executable and its
// state contract stay selected; only the physical identity is late-bound, so
// this never supersedes a pending edit.
struct FrameRebinding {
    ResourceSlotId slot;
    compiler::PreparedBackingState backing;
    std::shared_ptr<const ResourceBindingSnapshot> recording;
    // The backing changes every frame (a swapchain image). Admission then plans the frame afresh, as for incoming states,
    // instead of sharing plans and predictions with earlier frames that rebound the same backings.
    bool perFrame = false;
};

// A frame's rebindings, shared by its segment, the segment's recording and each ticket that binds the recording. Null: none.
using SharedFrameRebindings = std::shared_ptr<const std::vector<FrameRebinding>>;
inline std::span<const FrameRebinding> RebindingsOf(const SharedFrameRebindings& rebindings) {
    return rebindings ? std::span<const FrameRebinding>(*rebindings) : std::span<const FrameRebinding>{};
}

// Producer completion requirements are invocation data, not graph structure or
// binding compatibility. Stable consumers resolve through the selected layout.
struct FrameProducerWait {
    PassId consumer;
    compiler::ExecutionTimelinePoint completion;
};
struct FrameIncomingState {
    // New external submission since the last committed graph state. Report
    // complete backend-legal incoming states after any required producer release.
    // Revisions increase per physical backing. Commit consumes a revision at its
    // first state-use batch; repeated consumed reports preserve newer graph states.
    ResourceSlotId resource;
    rhi::ResourceHandle backing;
    std::shared_ptr<const std::vector<compiler::PreparedStateRegion>> regions;
    compiler::ExecutionTimelinePoint producerCompletion;
    uint64_t revision = 1;
};
// The ledgers every admission on a runtime shares (Runtime::Sequencer): resource states, accesses and alias occupancy by
// concrete backing, the incoming-state revisions consumed, and what the GPU has completed per timeline identity. An admission
// holds the mutex while it reads or writes them. Admissions of two graphs both prepared before either commits do not yet see
// each other: admission moves to submission in Phase 2d (docs/job-graphs.md).
class ResourceSequencer {
public:
    struct IncomingRevision { uint64_t revision = 0; compiler::ExecutionTimelinePoint completion; };
    // Recursive: an execution holds it from its admission through its submission and commit (SynchronousAdmission::HoldSequencer),
    // across the admission's own calls. A thread that holds it never waits for late recording, another thread's submission or
    // the GPU (WaitOrder.h).
    runtime::SequencerMutex mutex;
    compiler::BackingStateAdmissionLedger states;
    compiler::BackingAccessAdmissionLedger accesses;
    compiler::AliasAccessAdmissionLedger aliases;
    std::map<uint64_t, IncomingRevision> incomingRevisions;
    // Names the backings that went. Null: their entries stay until a ticket retires them (RetireBackingMetadata).
    GoneBackings* gone = nullptr;
    // Takes the entries of backings that went out of every table, a bounded number a call. Caller holds the mutex.
    void RetireGone();
    // Observed completion per timeline identity. A retired timeline's is UINT64_MAX.
    std::map<uint64_t, uint64_t> completed;
    // The timeline's work has completed and it is never signalled again (its owner is destroying it): its points are reached,
    // and waits on them are dropped.
    void RetireTimeline(uint64_t identity);
    // Caller holds the mutex.
    bool Reached(compiler::ExecutionTimelinePoint point) const;
};
class SynchronousAdmission {
public:
    // Capture once when a producer replaces/removes a binding. These weak
    // tickets cannot keep retired publications or native allocations alive.
    class RetirementTicket {
        friend class SynchronousAdmission;
        rhi::ResourceHandle resource{};
        std::weak_ptr<const void> owner, allocation;
        std::weak_ptr<const AliasHeapGeneration> heap;
        const AliasHeapGeneration* heapIdentity = nullptr;
    };
    static RetirementTicket CaptureRetirement(const BindingVersion& binding);
    // Owner-thread maintenance, outside preparation. False means a CPU owner
    // or submitted GPU consumer still exists; retry after retirement advances.
    bool RetireBackingMetadata(const RetirementTicket& ticket);
    bool RetireAliasMetadata(const RetirementTicket& ticket);
    size_t StateBackingCount() const;
    size_t HazardBackingCount() const;
    size_t AliasHeapCount() const;
    size_t IncomingRevisionCount() const;
    // sequencer: the runtime's (shared with every other admission on it); a private one when null.
    explicit SynchronousAdmission(size_t frameCapacity = 3,
        std::function<void(std::shared_ptr<const void>)> retireOwnership = {},
        std::shared_ptr<ResourceSequencer> sequencer = {});
    ~SynchronousAdmission();
    SynchronousAdmission(const SynchronousAdmission&) = delete;
    SynchronousAdmission& operator=(const SynchronousAdmission&) = delete;
    const std::shared_ptr<ResourceSequencer>& Sequencer() const noexcept { return m_sequencer; }
    // External home states, an interop option (BackingStateAdmissionLedger::Prepare externalHome): every host-owned texture an
    // execution touches leaves it in its home state on the graphics queue. Set before the first Prepare.
    void SetExternalHomeStates(bool externalHome);
    bool ExternalHomeStates() const noexcept { return m_externalHome; }
    // The queue slot a host records its uploads on ahead of an execution (the graphics queue). Set, every admission fills
    // FrameAdmission::boundaryAccessWaits for the resources batches on other queues use, so a host can record their uploads
    // on those queues instead. UINT32_MAX (the default): none.
    void SetUploadQueue(uint32_t queueSlot) noexcept { m_uploadQueue = queueSlot; }
    size_t PendingAdmissions() const noexcept { return m_pending.size(); }
    // Entry-only admissions (PrepareAtSubmission) whose plan was the prediction's (the ledger held what the same executable found
    // last), and those planned against the ledger. Since the last call.
    std::pair<uint64_t, uint64_t> TakePredictionCounts() noexcept {
        std::lock_guard lock(m_sequencer->mutex);
        return {std::exchange(m_predicted, 0), std::exchange(m_planned, 0)};
    }
    FrameAdmission Prepare(std::shared_ptr<const SelectedPublication> publication,
        std::span<const compiler::ExecutionTimelinePoint> queues,
        std::span<const FrameProducerWait> producerWaits = {},
        std::span<const FrameIncomingState> incomingStates = {},
        std::span<const FrameRebinding> rebindings = {});
    // An admission to record an execution's body from, which is never committed: it does not count as pending, can be made
    // while another admission is, and needs no Abandon (it is ignored). An execution's body depends only on its compiled
    // graph (its entry barriers are recorded at submission), so a body recorded from it stands when the execution is admitted with Prepare at submission. A ticket's body (prepared ahead on
    // a host's thread) is recorded from one.
    FrameAdmission PreparePlan(std::shared_ptr<const SelectedPublication> publication,
        std::span<const compiler::ExecutionTimelinePoint> queues,
        std::span<const FrameProducerWait> producerWaits = {},
        std::span<const FrameRebinding> rebindings = {});
    // Prepare for an execution whose body was recorded from a plan (PreparePlan) of the same publication and rebindings: the
    // ledgers' part alone (FrameAdmission::entryOnly), which is all a submission records and commits. The rebindings are the
    // recording's shared list: a ticket that binds the same recording again finds them checked already.
    FrameAdmission PrepareAtSubmission(std::shared_ptr<const SelectedPublication> publication,
        std::span<const compiler::ExecutionTimelinePoint> queues,
        std::span<const FrameProducerWait> producerWaits = {},
        const SharedFrameRebindings& rebindings = {});
    // An open admission, again, at submission: the ledger's part (the batches' entry barriers and seeds, the states it commits, the
    // waits on earlier executions) recomputed against the ledgers as they are now. The rest of the plan depends on the compiled graph
    // alone, so what was recorded from it stands (docs/job-graphs.md, "Phase 2 investigation"). Hold the sequencer (HoldSequencer)
    // from here through the submission and its Commit, so that no other admission comes between.
    void Readmit(FrameAdmission& frame);
    // Every call of the admission takes the sequencer's lock (recursive): a host prepares tickets on one thread and admits and
    // commits them on another.
    runtime::SequencerLock HoldSequencer() const {
        return std::unique_lock(m_sequencer->mutex);
    }
    // The sequencer if no other thread holds it. A submission holds it until it is committed, so a retirement pass that
    // would wait for it comes back later instead.
    runtime::SequencerLock TryHoldSequencer() const {
        return std::unique_lock(m_sequencer->mutex, std::try_to_lock);
    }
    void Commit(const FrameAdmission& frame, const compiler::GraphExecutionTimeline& receipt,
        uint32_t signaledBatches = UINT32_MAX);
    void Abandon(const FrameAdmission& frame);
    // Work submitted outside a graph receipt on a graph queue (presentation
    // tails). Completion observations are clamped against this.
    void ExtendSubmitted(compiler::ExecutionTimelinePoint point);
    uint64_t Submitted(uint64_t timeline) const noexcept;
    size_t RetireCompleted(std::span<const compiler::ExecutionTimelinePoint> completed);
    size_t RetainedFrames() const noexcept { return m_retained.size(); }
    // The publications it keeps for work that the GPU has not finished, or that nothing has retired since.
    template <typename Visit>
    void ForEachRetained(Visit visit) const {
        std::lock_guard lock(m_sequencer->mutex);
        for (const auto& frame : m_retained) visit(frame.publication);
    }
    // Lowers lowest[i] to the lowest completion any retained frame waits for on timelines[i]. RetireCompleted releases no frame
    // while each timeline's completed value is below its entry. False when a frame has no completion, or waits for a timeline
    // that is not in `timelines`: then nothing can be ruled out.
    bool LowestRetainedCompletions(std::span<const uint64_t> timelines, std::span<uint64_t> lowest) const;
private:
    FrameAdmission PrepareFrame(std::shared_ptr<const SelectedPublication> publication,
        std::span<const compiler::ExecutionTimelinePoint> queues, std::span<const FrameProducerWait> producerWaits,
        std::span<const FrameIncomingState> incomingStates, std::span<const FrameRebinding> rebindings, bool pending,
        bool entryOnly = false, const SharedFrameRebindings* shared = nullptr);
    // The ledgers' part of an admission (caller holds the sequencer). cacheEligible: nothing frame-specific feeds the plan.
    // plan: a PreparePlan admission, whose body barriers alone are used.
    void AdmitLedger(FrameAdmission& frame, bool cacheEligible, bool plan = false);
    std::shared_ptr<ResourceSequencer> m_sequencer;
    uint64_t m_nextSequence = 1;
    // Admissions prepared and not yet committed or abandoned, in sequence order (at most one).
    std::vector<uint64_t> m_pending;
    // Who prepared each pending admission, for the error when an open one is still pending (PendingOwners).
    struct PendingOwner {
        uint64_t sequence = 0;
        uint32_t thread = 0;
        bool atSubmission = false;
        std::chrono::steady_clock::time_point prepared{};
    };
    std::vector<PendingOwner> m_pendingOwners;
    std::string PendingOwners() const;
    void ErasePendingOwner(uint64_t sequence);
    bool m_externalHome = false;
    uint32_t m_uploadQueue = UINT32_MAX;  // SetUploadQueue
    // The barrier plans that open plan admissions (PreparePlan) recorded bodies from, by backing set. A body uses only the plan's
    // barriers before and after each pass. Those depend on the compiled graph, the backings and the execution kind, never on
    // the ledgers, so every ticket of an unchanged graph shares one plan. Its entry barriers are the ledger's of the first
    // ticket and are not used: a ticket takes them from its admission at submission.
    struct CachedBody {
        std::weak_ptr<const ExecutableGeneration> executable;
        uint64_t backings = 0;  // AdmissionBackingSet::Id
        bool externalHome = false;
        std::shared_ptr<const compiler::PreparedExecutionBarrierPlan> plan;
    };
    std::vector<CachedBody> m_bodyCache;
    // Backing sets made by frame rebindings, by the publication's set and the backings rebound in it. A frame that rebinds the
    // same backings takes the same set, with the same id. So it shares plans, predictions and access streams, as frames of the
    // publication's own set do. Per-frame rebindings (FrameRebinding::perFrame) make no entry. The oldest goes first.
    struct ReboundSet {
        uint64_t base = 0;  // AdmissionBackingSet::Id of the publication's set
        std::vector<std::pair<uint32_t, rhi::ResourceHandle>> rebound;  // (compiler resource, backing)
        std::shared_ptr<const std::vector<compiler::PreparedBackingState>> backings;
        uint64_t id = 0;
    };
    std::vector<ReboundSet> m_reboundSets;
    // Shared rebinding lists (PrepareAtSubmission) checked before, with what they gave: the compiled resources rebound and the
    // rebound set. A list never changes, and a publication's bindings never do, so the same pair gives the same answer.
    // Per-frame rebindings make no entry. The oldest goes first.
    struct CheckedRebindings {
        std::weak_ptr<const SelectedPublication> publication;
        std::weak_ptr<const std::vector<FrameRebinding>> rebindings;
        std::vector<uint32_t> rebound;
        std::shared_ptr<const std::vector<compiler::PreparedBackingState>> backings;
        uint64_t id = 0;
    };
    std::vector<CheckedRebindings> m_checkedRebindings;
    // Per executable: the prediction of its entry-only plan (AdmitLedger), for the backings and execution kind it was made for, and
    // of its access waits; its access stream (the publication's own backings only); the resources batches off the upload queue use.
    struct PredictionSlot {
        std::weak_ptr<const ExecutableGeneration> executable;
        uint64_t backings = 0;  // AdmissionBackingSet::Id
        std::shared_ptr<compiler::StatePrediction> prediction;
        // Earlier plans, most recent first: tried when the last one does not hold.
        static constexpr size_t kEarlier = 3;
        std::vector<std::shared_ptr<compiler::StatePrediction>> earlier;
        // The access waits' capture (BackingAccessAdmissionLedger::PredictedWaits).
        compiler::AccessPrediction access;
        uint64_t stream = 0;  // BackingAccessAdmissionLedger::OpenStream
        uint32_t uploadQueue = UINT32_MAX;  // the upload queue `offUploadQueue` was found for
        std::vector<uint8_t> offUploadQueue;  // per compiler resource; empty: none
    };
    void ClosePrediction(PredictionSlot& slot);
    std::unordered_map<const void*, PredictionSlot> m_predictions;
    uint64_t m_predicted = 0, m_planned = 0;
    uint64_t m_domain = 0;
    std::map<uint64_t,uint64_t> m_submitted;
    // Commit's check that a receipt's signals rise: each timeline's last value so far (kept, under the sequencer's mutex).
    std::vector<std::pair<uint64_t,uint64_t>> m_commitRising;
    struct RetainedFrame {
        std::shared_ptr<const SelectedPublication> publication;
        std::vector<compiler::ExecutionTimelinePoint> completions;
    };
    std::vector<RetainedFrame> m_retained;
    size_t m_capacity;
    std::function<void(std::shared_ptr<const void>)> m_retireOwnership;
};

enum class PublicationState { Pending, Ready, Selected, Failed, Superseded };
// Async publication building is optional and entirely outside synchronous
// frame instantiation. The owner calls Pump; workers never select publications.
class PublicationCoordinator {
public:
    using StructuralEdit = std::function<void(GraphEditTransaction&)>;
    PublicationCoordinator(GraphProgram& program, std::shared_ptr<runtime::ITaskService> tasks);
    ~PublicationCoordinator();
    uint64_t Submit(GraphEditTransaction transaction);
    // Replayable structural edit. Inline binding edits installed while this
    // builds do not lose it: Pump re-applies the closure on the new base.
    uint64_t Submit(StructuralEdit edit);
    PublicationState State() const;
    PublicationState Pump();
    std::string Failure() const;
    uint64_t Rebases() const noexcept { return m_rebases; }
private:
    struct Job;
    void Start(const std::shared_ptr<Job>& job);
    GraphProgram& m_program;
    std::shared_ptr<runtime::ITaskService> m_tasks;
    std::shared_ptr<runtime::ITaskScope> m_scope;
    std::shared_ptr<Job> m_latest;
    uint64_t m_nextSequence = 1;
    uint64_t m_rebases = 0;
};

} // namespace org::persistent
