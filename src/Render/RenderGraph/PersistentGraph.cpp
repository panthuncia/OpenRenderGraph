#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/PreparedPass.h"
#include <stdexcept>
#include <format>
#include <exception>
#include <algorithm>
#include <iterator>
#include <atomic>
#include <cstdlib>
#include <unordered_map>
#include <chrono>
#include <string>
#include <thread>
#include <functional>
#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Telemetry.h>

namespace {
// The OS thread id where there is one (the logs print it), for the pending admissions' owners.
uint32_t CurrentThreadNumber() noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_Thrd_id());
#else
    return static_cast<uint32_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
}
}

namespace org::persistent {
namespace {
std::atomic<uint64_t> nextProgramDomain{1};
std::atomic<uint64_t> nextBindingDeclaration{1};
uint64_t TakeIdentity(std::atomic<uint64_t>& counter) {
    auto value = counter.load(std::memory_order_relaxed);
    while (value && value != UINT64_MAX) {
        if (counter.compare_exchange_weak(value,value+1,std::memory_order_relaxed)) return value;
    }
    throw std::overflow_error("Persistent graph identity exhausted");
}
struct MutationGuard {
    bool& failed;
    int exceptions = std::uncaught_exceptions();
    ~MutationGuard() { if (std::uncaught_exceptions() > exceptions) failed = true; }
};
void Require(bool value, const char* message) {
    if (!value) throw std::invalid_argument(message);
}
void ValidateSharedBacking(const BindingVersion& a, const BindingVersion& b) {
    Require(a.shape == b.shape && a.backingRevision == b.backingRevision && a.contentRevision == b.contentRevision,
        "Shared physical slots disagree on backing or content version");
    Require(bool(a.recording) == bool(b.recording) && bool(a.admission) == bool(b.admission),
        "Shared physical slots disagree on binding metadata");
    if (a.recording) {
        const auto& x = *a.recording; const auto& y = *b.recording;
        Require(x.allocationOwner.get() == y.allocationOwner.get()
            && !x.allocationOwner.owner_before(y.allocationOwner) && !y.allocationOwner.owner_before(x.allocationOwner),
            "Shared physical slots disagree on allocation ownership");
        if (x.description.type != rhi::ResourceType::Unknown || y.description.type != rhi::ResourceType::Unknown)
            Require(NativeBindingContract::Capture(x.description).Matches(y.description,a.shape)
                && NativeBindingContract::Capture(y.description).Matches(x.description,b.shape),
                "Shared physical slots disagree on native description");
    }
    if (a.admission) {
        const auto& x = *a.admission; const auto& y = *b.admission;
        Require(x.resource.index == y.resource.index && x.resource.generation == y.resource.generation
            && x.heapType == y.heapType && x.aliasHeapIdentity == y.aliasHeapIdentity
            && x.aliasHeap.get() == y.aliasHeap.get() && !x.aliasHeap.owner_before(y.aliasHeap)
            && !y.aliasHeap.owner_before(x.aliasHeap) && x.aliasPoolID == y.aliasPoolID
            && x.aliasOffset == y.aliasOffset && x.aliasSize == y.aliasSize && x.aliasContinues == y.aliasContinues
            && x.hostOwned == y.hostOwned && x.exempt == y.exempt,
            "Shared physical slots disagree on placement");
        Require(x.regions && y.regions && x.regions->size() == y.regions->size(),
            "Shared physical slots disagree on incoming state");
        for (size_t i = 0; i < x.regions->size(); ++i)
            Require(x.regions->at(i).range == y.regions->at(i).range && x.regions->at(i).state == y.regions->at(i).state,
                "Shared physical slots disagree on incoming state");
    }
}
void CanonicalizeUses(compiler::GraphCompileStructure& structure, const std::vector<uint32_t>& canonical) {
    for (auto& pass : structure.passes) {
        for (auto& access : pass.accesses) access.resourceIndex = canonical.at(access.resourceIndex);
        for (auto* uses : {&pass.entryStates,&pass.exitStates}) {
            for (auto& use : *uses) use.resource = canonical.at(use.resource);
            for (size_t a = 0; a < uses->size(); ++a) for (size_t b = a+1; b < uses->size(); ++b) {
                const auto& x = uses->at(a); const auto& y = uses->at(b);
                if (x.resource != y.resource || uint64_t{x.range.mip}+x.range.mips <= y.range.mip
                    || uint64_t{y.range.mip}+y.range.mips <= x.range.mip
                    || uint64_t{x.range.slice}+x.range.slices <= y.range.slice
                    || uint64_t{y.range.slice}+y.range.slices <= x.range.slice) continue;
                Require(x.state == y.state,"Overlapping physical declarations have incompatible states");
            }
        }
    }
}
void ValidateNativeView(const rhi::ResourceDesc& desc, BindlessViewKind kind) {
    if (desc.type == rhi::ResourceType::Unknown) return; // Numeric-only fixtures.
    const auto flags = static_cast<uint32_t>(desc.resourceFlags);
    const auto has = [&](rhi::ResourceFlags flag) { return (flags & static_cast<uint32_t>(flag)) != 0; };
    switch (kind) {
    case BindlessViewKind::ShaderResource:
        Require(!has(rhi::ResourceFlags::RF_DenyShaderResource), "Backing denies shader-resource views"); break;
    case BindlessViewKind::UnorderedAccess:
    case BindlessViewKind::NonShaderVisibleUnorderedAccess:
        Require(has(rhi::ResourceFlags::RF_AllowUnorderedAccess), "Backing does not allow unordered-access views");
        Require(desc.type == rhi::ResourceType::Buffer || (desc.type != rhi::ResourceType::AccelerationStructure
            && desc.texture.sampleCount == 1), "Backing type does not support unordered-access views"); break;
    case BindlessViewKind::RenderTarget:
        Require(has(rhi::ResourceFlags::RF_AllowRenderTarget), "Backing does not allow render-target views"); break;
    case BindlessViewKind::DepthStencil:
        Require(has(rhi::ResourceFlags::RF_AllowDepthStencil)
            && (desc.type == rhi::ResourceType::Texture1D || desc.type == rhi::ResourceType::Texture2D),
            "Backing does not support depth-stencil views"); break;
    case BindlessViewKind::ConstantBuffer:
        Require(desc.type == rhi::ResourceType::Buffer, "Constant-buffer view requires a buffer backing"); break;
    default: throw std::invalid_argument("Unsupported published view kind");
    }
}
std::shared_ptr<const compiler::GraphExecutionLayout> BuildPersistentExecutionLayout(
    uint64_t revision, std::shared_ptr<const compiler::Schedule> graph,
    std::shared_ptr<const compiler::GraphCompileInput> input, size_t passCapacity) {
    BT_ZONE_SCOPE("ORG.Persistent.BuildExecutionLayout");
    Require(graph && input && graph->structure.get() == &input->structure
        && graph->scheduleValidated && graph->scheduleValidationError.empty(), "Invalid persistent execution layout");
    auto layout = std::make_shared<compiler::GraphExecutionLayout>();
    layout->bundle = std::make_shared<const compiler::ScheduleBundle>(
        compiler::ScheduleBundle{revision,graph,std::move(input)});
    layout->placements.resize(passCapacity,{UINT32_MAX,UINT32_MAX,UINT32_MAX});
    size_t scheduled = 0;
    for (uint32_t batch = 0; batch != graph->batches.size(); ++batch) {
        const auto& symbolic = graph->batches[batch];
        for (const auto compilerPass : symbolic.passes) {
            const auto prepared = graph->structure->passes.at(compilerPass).preparedPassIndex;
            Require(prepared < passCapacity && layout->placements[prepared].preparedPass == UINT32_MAX,
                "Invalid persistent pass placement");
            layout->placements[prepared] = {prepared,batch,symbolic.queue};
            ++scheduled;
        }
    }
    Require(scheduled == graph->structure->passes.size(), "Incomplete persistent pass placement");
    return layout;
}
void RetireOwnership(const std::function<void(std::shared_ptr<const void>)>& sink,
    std::shared_ptr<const void> owner) {
    if (!sink) return;
    try { sink(std::move(owner)); }
    catch (...) {
        // Selection/retirement has already committed. Enqueue failure must not
        // make the caller believe that a valid publication failed to install.
        basic_telemetry::AddCounter("ORG.Persistent.RetirementEnqueueFailures");
    }
}
void ValidateAliasOrder(const compiler::Schedule& graph, const BindingTable& bindings, const LogicalGraph* logical) {
    const auto count = graph.structure->passes.size();
    std::vector<uint8_t> ordered(count * count);
    for (auto [from,to] : graph.schedulingEdges) ordered[from * count + to] = 1;
    std::vector<uint32_t> last(graph.structure->queues.size(),UINT32_MAX);
    for (const auto& batch : graph.batches) {
        auto& previous = last.at(batch.queue);
        for (auto pass : batch.passes) {
            if (previous != UINT32_MAX) ordered[previous * count + pass] = 1;
            previous = pass;
        }
    }
    for (size_t k = 0; k < count; ++k)
        for (size_t i = 0; i < count; ++i)
            if (ordered[i * count + k])
                for (size_t j = 0; j < count; ++j) ordered[i * count + j] |= ordered[k * count + j];
    std::vector<std::vector<uint32_t>> users(graph.structure->resourceIDs.size());
    for (uint32_t pass = 0; pass < count; ++pass) {
        const auto& declaration = graph.structure->passes[pass];
        for (const auto& use : declaration.accesses) users.at(use.resourceIndex).push_back(pass);
        for (const auto& use : declaration.entryStates) users.at(use.resource).push_back(pass);
        for (const auto& use : declaration.exitStates) users.at(use.resource).push_back(pass);
    }
    for (uint32_t a = 0; a < users.size(); ++a) {
        const auto& x = bindings.At(bindings.CurrentSlot(static_cast<uint32_t>(graph.structure->resourceIDs[a]-1))).admission;
        if (!x || !x->aliasSize) continue;
        for (uint32_t b = a + 1; b < users.size(); ++b) {
            const auto& y = bindings.At(bindings.CurrentSlot(static_cast<uint32_t>(graph.structure->resourceIDs[b]-1))).admission;
            if (!y || !y->aliasSize || x->aliasHeapIdentity != y->aliasHeapIdentity
                || x->aliasOffset >= y->aliasOffset + y->aliasSize
                || y->aliasOffset >= x->aliasOffset + x->aliasSize) continue;
            bool before = true, after = true;
            for (auto u : users[a]) for (auto v : users[b]) {
                before &= bool(ordered[u * count + v]);
                after &= bool(ordered[v * count + u]);
            }
            if (before || after) continue;
            // Name the pair: their pool offsets match the alias plan's placement lines, and the
            // users' prepared pass slots its rank lines.
            // The resource and pass names come from the logical graph's declarations, when it kept them.
            const auto resourceName = [&](uint32_t resource) -> std::string {
                const auto slot = graph.structure->resourceIDs[resource] - 1;
                if (logical && slot < logical->declarations.diagnosticResourceNames.size()
                    && !logical->declarations.diagnosticResourceNames[slot].empty())
                    return "'" + logical->declarations.diagnosticResourceNames[slot] + "' ";
                return {};
            };
            const auto passNames = [&](const std::vector<uint32_t>& passes) {
                std::string out;
                uint32_t previous = UINT32_MAX;
                for (auto pass : passes) {
                    const auto prepared = graph.structure->passes[pass].preparedPassIndex;
                    if (prepared == previous) continue;
                    previous = prepared;
                    out += std::to_string(prepared);
                    if (logical && prepared < logical->passSlots.size() && !logical->passSlots[prepared].debugName.empty())
                        out += " " + logical->passSlots[prepared].debugName;
                    out += ", ";
                }
                if (!out.empty()) out.resize(out.size() - 2);
                return out;
            };
            throw std::invalid_argument("Alias placement has overlapping unordered lifetimes: " + resourceName(a) + "offset "
                + std::to_string(x->aliasOffset) + " size " + std::to_string(x->aliasSize) + " (pass slots " + passNames(users[a]) + ") and "
                + resourceName(b) + "offset " + std::to_string(y->aliasOffset) + " size " + std::to_string(y->aliasSize) + " (pass slots "
                + passNames(users[b]) + ")");
        }
    }
}
}
NativeBindingContract NativeBindingContract::Capture(const rhi::ResourceDesc& desc) {
    Require(desc.type != rhi::ResourceType::Unknown, "Missing native resource description");
    Require(!desc.castableFormats.size || desc.castableFormats.data, "Invalid castable format list");
    NativeBindingContract contract;
    contract.type = desc.type; contract.heapType = desc.heapType;
    contract.heapFlags = desc.heapFlags; contract.requiredFlags = desc.resourceFlags;
    if (desc.castableFormats.size)
        contract.castableFormats.assign(desc.castableFormats.data,desc.castableFormats.data + desc.castableFormats.size);
    std::sort(contract.castableFormats.begin(),contract.castableFormats.end());
    contract.castableFormats.erase(std::unique(contract.castableFormats.begin(),contract.castableFormats.end()),contract.castableFormats.end());
    if (desc.type == rhi::ResourceType::Buffer || desc.type == rhi::ResourceType::AccelerationStructure) {
        Require(desc.buffer.sizeBytes != 0, "Empty native buffer contract");
        contract.minimumBufferBytes = contract.maximumBufferBytes = desc.buffer.sizeBytes;
    } else {
        Require(desc.type == rhi::ResourceType::Texture1D || desc.type == rhi::ResourceType::Texture2D
            || desc.type == rhi::ResourceType::Texture3D, "Unsupported native resource contract");
        const auto& texture = desc.texture;
        Require(texture.width && texture.height && texture.depthOrLayers && texture.mipLevels && texture.sampleCount
            && texture.format != rhi::Format::Unknown, "Invalid native texture contract");
        contract.format = texture.format; contract.width = texture.width; contract.height = texture.height;
        contract.depthOrLayers = texture.depthOrLayers; contract.mips = texture.mipLevels; contract.samples = texture.sampleCount;
    }
    return contract;
}
bool NativeBindingContract::Matches(const rhi::ResourceDesc& desc, compiler::CompileResourceShape shape) const {
    if (type == rhi::ResourceType::Unknown || desc.type != type || desc.heapType != heapType || desc.heapFlags != heapFlags
        || (static_cast<uint32_t>(desc.resourceFlags) & static_cast<uint32_t>(requiredFlags)) != static_cast<uint32_t>(requiredFlags)
        || (desc.castableFormats.size && !desc.castableFormats.data)) return false;
    for (auto required : castableFormats) {
        bool found = false;
        for (uint32_t i = 0; i != desc.castableFormats.size; ++i) found |= desc.castableFormats.data[i] == required;
        if (!found) return false;
    }
    if (type == rhi::ResourceType::Buffer || type == rhi::ResourceType::AccelerationStructure)
        return minimumBufferBytes && minimumBufferBytes <= maximumBufferBytes
            && desc.buffer.sizeBytes >= minimumBufferBytes && desc.buffer.sizeBytes <= maximumBufferBytes
            && !shape.hasLayout && ((shape.mips == 1 && shape.slices == 1) || (!shape.mips && !shape.slices));
    if (type != rhi::ResourceType::Texture1D && type != rhi::ResourceType::Texture2D && type != rhi::ResourceType::Texture3D) return false;
    const auto& texture = desc.texture;
    return width && height && depthOrLayers && mips && samples && format != rhi::Format::Unknown
        && texture.format == format && texture.width == width && texture.height == height
        && texture.depthOrLayers == depthOrLayers && texture.mipLevels == mips && texture.sampleCount == samples
        && shape.hasLayout && shape.mips == mips && shape.slices == (type == rhi::ResourceType::Texture3D ? 1u : depthOrLayers);
}
const BindingVersion& BindingTable::At(ResourceSlotId slot) const {
    Require(slot.index < m_size, "Stale resource slot");
    const auto& binding = m_pages.at(slot.index / PageSize)->at(slot.index % PageSize);
    Require(binding.active && slot.generation == binding.slotGeneration, "Stale or retired resource slot");
    return binding;
}
ResourceSlotId BindingTable::CurrentSlot(uint32_t index) const {
    Require(index < m_size, "Invalid resource slot index");
    const auto& binding = m_pages[index / PageSize]->at(index % PageSize);
    Require(binding.active, "Retired resource slot");
    return {index,binding.slotGeneration};
}
const BindingVersion* BindingTable::TryAt(uint32_t index) const noexcept {
    if (index >= m_size) return nullptr;
    const auto& binding = m_pages[index / PageSize]->at(index % PageSize);
    return binding.active ? &binding : nullptr;
}
namespace {
// Reserved slots need a unique physical identity so canonicalization never
// merges them, and a placeholder admission entry so compiler resource order
// is preserved. The invalid handle is what admission and recording skip on.
constexpr uint64_t ReservedIdentityBit = uint64_t{1} << 63;
BindingVersion PlaceholderBinding(uint32_t index, compiler::CompileResourceShape shape) {
    BindingVersion binding;
    binding.identity = ReservedIdentityBit | index;
    binding.backingRevision = 1;
    binding.shape = shape;
    binding.owner = std::make_shared<const uint32_t>(index);
    binding.bound = false;
    auto state = std::make_shared<compiler::PreparedBackingState>();
    state->graphResourceID = uint64_t{index} + 1;
    state->shape = shape;
    state->regions = std::make_shared<const std::vector<compiler::PreparedStateRegion>>();
    binding.admission = std::move(state);
    return binding;
}
}
const BindingVersion& SelectedPublication::Resolve(BindingToken token) const {
    return bindings.At(SlotOf(token));
}
GraphEditTransaction::GraphEditTransaction(std::shared_ptr<const SelectedPublication> base)
    : m_base(std::move(base)), m_bindings(m_base ? m_base->bindings : BindingTable{}) {
    Require(m_base && m_base->executable && m_base->executable->graph, "Invalid transaction source");
}
uint64_t GraphEditTransaction::BaseRevision() const noexcept { return m_base->revision; }
std::vector<uint32_t> GraphEditTransaction::SharingChanges() const {
    std::vector<uint32_t> changed;
    if (m_structuralChanged) return changed;
    // Only identities this transaction rebound can have a different set; each slot in them is compared with the
    // set its base binding's identity had.
    for (const auto& [index,bucket] : m_changedIdentities)
        for (const auto& [identity,members] : *bucket)
            for (const auto slot : members) {
                const auto& old = m_base->bindings.At(m_base->bindings.CurrentSlot(slot));
                const auto& previous = m_base->bindings.m_identities[old.identity % BindingTable::IdentityBuckets]->at(old.identity);
                if (previous != members) changed.push_back(slot);
            }
    std::sort(changed.begin(),changed.end());
    changed.erase(std::unique(changed.begin(),changed.end()),changed.end());
    return changed;
}
std::optional<std::vector<std::pair<ResourceSlotId,BindingVersion>>> GraphEditTransaction::SplitSharingChanges() {
    Require(!m_failed, "Publication transaction contains a failed edit");
    if (m_structuralChanged) return std::nullopt;
    std::vector<std::pair<ResourceSlotId,BindingVersion>> taken;
    // Putting a slot back can change another slot's set: a slot that moved alone onto a backing the slot put back
    // had. So repeat until no set differs. Each round puts back at least one slot, and with every slot put back the
    // table is the base's, so it ends.
    const auto restore = [&] {
        // Puts back what was taken out, so a refused split leaves the transaction unchanged.
        for (auto it = taken.rbegin(); it != taken.rend(); ++it) ReplaceBinding(it->first,it->second);
    };
    for (auto changed = SharingChanges(); !changed.empty(); changed = SharingChanges()) {
        size_t putBack = 0;
        for (const auto index : changed) {
            const auto* base = index < m_base->bindings.Size() ? m_base->bindings.TryAt(index) : nullptr;
            const auto slot = m_bindings.CurrentSlot(index);
            const auto& current = m_bindings.At(slot);
            // A slot this edit didn't rebind is in a changed set only because a partner moved.
            if (base && base->slotGeneration == slot.generation && current.bound == base->bound
                && current.identity == base->identity && current.backingRevision == base->backingRevision
                && current.recording == base->recording && current.admission == base->admission) continue;
            if (!base || !base->bound || base->slotGeneration != slot.generation) { restore(); return std::nullopt; }
            taken.emplace_back(slot,current);
            ReplaceBinding(slot,*base);
            ++putBack;
        }
        if (!putBack) { restore(); return std::nullopt; }  // a set differs, yet no slot of it was rebound
    }
    return taken;
}
namespace {
std::atomic<int> g_sharingValidation{-1};
}
void SetSharingValidation(bool enabled) noexcept { g_sharingValidation.store(enabled ? 1 : 0, std::memory_order_relaxed); }
bool SharingValidationEnabled() noexcept {
    auto value = g_sharingValidation.load(std::memory_order_relaxed);
    if (value < 0) {
#ifdef NDEBUG
        value = 0;
#else
        value = 1;
#endif
        g_sharingValidation.store(value, std::memory_order_relaxed);
    }
    return value != 0;
}
void ValidateSharedBackings(const ExecutableGeneration& executable, const BindingTable& bindings) {
    BT_ZONE_SCOPE("ORG.Persistent.ValidateSharedBackings");
    // Compiled resource -> the identity of the first bound slot found for it, and identity -> its compiled resource.
    std::unordered_map<uint32_t,std::pair<uint64_t,uint32_t>> identityByResource;
    std::unordered_map<uint64_t,std::pair<uint32_t,uint32_t>> resourceByIdentity;
    const auto& indices = executable.resourceIndexBySlot;
    for (uint32_t slot = 0; slot < bindings.Size() && slot < indices.size(); ++slot) {
        const auto* binding = bindings.TryAt(slot);
        const auto resource = indices[slot];
        if (!binding || !binding->bound || resource == UINT32_MAX) continue;
        const auto [byIdentity,newIdentity] = resourceByIdentity.try_emplace(binding->identity,resource,slot);
        if (!newIdentity && byIdentity->second.first != resource)
            throw std::logic_error("Slots " + std::to_string(byIdentity->second.second) + " and " + std::to_string(slot)
                + " share a backing but are different resources in the executable");
        const auto [byResource,newResource] = identityByResource.try_emplace(resource,binding->identity,slot);
        if (!newResource && byResource->second.first != binding->identity)
            throw std::logic_error("Slots " + std::to_string(byResource->second.second) + " and " + std::to_string(slot)
                + " are one resource in the executable but have different backings");
    }
    for (const auto& [epoch,split] : executable.epochs)
        if (split) ValidateSharedBackings(*split,bindings);
}
compiler::GraphCompileStructure& GraphEditTransaction::EditStructure() {
    return EditLogical().declarations;
}
LogicalGraph& GraphEditTransaction::EditLogical(bool structural) {
    m_structuralChanged |= structural;
    if (!m_logical) m_logical = *m_base->logical;
    return *m_logical;
}
ResourceSlotId GraphEditTransaction::AddResource(compiler::CompileResourceShape shape, BindingVersion binding) {
    MutationGuard mutation{m_failed};
    Require(binding.shape == shape && ((shape.mips && shape.slices)
        || (!shape.mips && !shape.slices && !shape.hasLayout)), "Invalid resource shape");
    auto& structure = EditStructure();
    for (uint32_t i = 0; i < m_bindings.m_size; ++i) {
        const auto& old = m_bindings.m_pages[i / BindingTable::PageSize]->at(i % BindingTable::PageSize);
        if (old.active || old.slotGeneration == UINT32_MAX) continue;
        const ResourceSlotId reused{i,old.slotGeneration + 1};
        auto& page = m_changedPages[i / BindingTable::PageSize];
        if (!page) page = std::make_shared<BindingTable::Page>(*m_bindings.m_pages[i / BindingTable::PageSize]);
        auto empty = BindingVersion{}; empty.slotGeneration = reused.generation;
        (*page)[i % BindingTable::PageSize] = std::move(empty);
        m_bindings.m_pages[i / BindingTable::PageSize] = page;
        structure.resourceShapes[i] = shape;
        if (!structure.transients.empty()) structure.transients[i] = {};
        EditLogical().resourceActive[i] = 1;
        EditLogical().nativeContracts[i].reset();
        if (i < EditLogical().groupBySlot.size()) EditLogical().groupBySlot[i] = LogicalGraph::NoGroup;
        if (binding.recording && binding.recording->description.type != rhi::ResourceType::Unknown)
            EditLogical().nativeContracts[i] = NativeBindingContract::Capture(binding.recording->description);
        ReplaceBinding(reused,std::move(binding));
        return reused;
    }
    ResourceSlotId slot{m_bindings.m_size++, 1};
    structure.resourceIDs.push_back(uint64_t{slot.index} + 1);
    structure.resourceShapes.push_back(shape);
    if (!structure.transients.empty()) structure.transients.emplace_back();
    EditLogical().resourceActive.push_back(1);
    EditLogical().nativeContracts.emplace_back();
    EditLogical().groupBySlot.resize(EditLogical().resourceActive.size(), LogicalGraph::NoGroup);
    if (binding.recording && binding.recording->description.type != rhi::ResourceType::Unknown)
        EditLogical().nativeContracts.back() = NativeBindingContract::Capture(binding.recording->description);
    EditLogical().bindingSubscribers.emplace_back();
    if (slot.index % BindingTable::PageSize == 0)
        m_bindings.m_pages.push_back(std::make_shared<const BindingTable::Page>());
    ReplaceBinding(slot, std::move(binding));
    return slot;
}
ResourceSlotId GraphEditTransaction::ReserveResource(compiler::CompileResourceShape shape,
    std::optional<NativeBindingContract> contract) {
    MutationGuard mutation{m_failed};
    Require(shape.mips && shape.slices, "Reserved slots require a stateful resource contract");
    // ReplaceBinding re-stamps the placeholder with the allocated slot index.
    auto slot = AddResource(shape,PlaceholderBinding(0,shape));
    if (contract) EditLogical().nativeContracts.at(slot.index) = std::move(*contract);
    return slot;
}
void GraphEditTransaction::BindReserved(ResourceSlotId slot, BindingVersion binding) {
    MutationGuard mutation{m_failed};
    Require(!m_bindings.At(slot).bound, "Slot is not reserved");
    Require(binding.bound && binding.recording, "Reserved slots bind exact recording snapshots");
    ReplaceBinding(slot,std::move(binding));
}
std::vector<uint32_t> GraphEditTransaction::SlotsSharingIdentity(uint64_t identity) const {
    const auto& bucket = m_bindings.m_identities[identity % BindingTable::IdentityBuckets];
    if (!bucket) return {};
    const auto found = bucket->find(identity);
    return found == bucket->end() ? std::vector<uint32_t>{} : found->second;
}
void GraphEditTransaction::Unbind(ResourceSlotId slot) {
    MutationGuard mutation{m_failed};
    const auto& current = m_bindings.At(slot);
    Require(current.bound, "Slot is already unbound");
    ReplaceBinding(slot,PlaceholderBinding(slot.index,current.shape));
}
std::vector<ResourceSlotId> GraphEditTransaction::ReserveGroupMembers(ResourceGroupId id, uint32_t count) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    const auto shape = logical.groups[id.index].memberShape;
    auto members = logical.groups[id.index].members;
    std::vector<ResourceSlotId> reserved;
    reserved.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        reserved.push_back(ReserveResource(shape));
        members.push_back(reserved.back());
    }
    ReplaceGroupMembers(id,std::move(members));
    return reserved;
}
void GraphEditTransaction::RemoveResource(ResourceSlotId slot) {
    MutationGuard mutation{m_failed};
    const auto& binding = m_bindings.At(slot);
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    for (const auto& pass : logical.declarations.passes) {
        for (auto access : pass.accesses) Require(access.resourceIndex != slot.index, "Resource still has pass accesses");
        for (auto* uses : {&pass.entryStates,&pass.exitStates})
            for (const auto& use : *uses) Require(use.resource != slot.index, "Resource still has state declarations");
    }
    for (const auto& group : logical.groups)
        Require(std::find(group.members.begin(),group.members.end(),slot) == group.members.end(), "Resource still belongs to group");
    const auto bucketIndex = static_cast<uint32_t>(binding.identity % BindingTable::IdentityBuckets);
    auto& bucket = m_changedIdentities[bucketIndex];
    if (!bucket) bucket = std::make_shared<BindingTable::IdentityBucket>(*m_bindings.m_identities[bucketIndex]);
    auto& members = bucket->at(binding.identity);
    std::erase(members,slot.index);
    if (members.empty()) bucket->erase(binding.identity);
    m_bindings.m_identities[bucketIndex] = bucket;
    const auto pageIndex = slot.index / BindingTable::PageSize;
    auto& page = m_changedPages[pageIndex];
    if (!page) page = std::make_shared<BindingTable::Page>(*m_bindings.m_pages[pageIndex]);
    auto retired = BindingVersion{}; retired.active = false; retired.slotGeneration = slot.generation;
    (*page)[slot.index % BindingTable::PageSize] = std::move(retired);
    m_bindings.m_pages[pageIndex] = page;
    EditLogical().resourceActive.at(slot.index) = 0;
    EditLogical().nativeContracts.at(slot.index).reset();
}
void GraphEditTransaction::SetNativeBindingContract(ResourceSlotId slot, NativeBindingContract contract) {
    MutationGuard mutation{m_failed};
    const auto& binding = m_bindings.At(slot);
    Require(binding.recording && contract.Matches(binding.recording->description,binding.shape), "Invalid native binding contract");
    EditLogical().nativeContracts.at(slot.index) = std::move(contract);
}
void GraphEditTransaction::ValidatePass(PassId pass) const {
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(pass.index < logical.passSlots.size() && logical.passSlots[pass.index].active
        && pass.generation == logical.passSlots[pass.index].generation, "Stale pass");
}
PassId GraphEditTransaction::AddPass(compiler::CompilePass pass, std::optional<uint32_t> authoredOrder) {
    MutationGuard mutation{m_failed};
    auto& logical = EditLogical();
    auto& structure = logical.declarations;
    PassId id{static_cast<uint32_t>(structure.passes.size()),1};
    for (uint32_t i = 0; i < logical.passSlots.size(); ++i) {
        auto& slot = logical.passSlots[i];
        if (slot.active || slot.generation == UINT32_MAX) continue;
        slot.active = true; ++slot.generation;
        slot.layoutRevision = 1; slot.bindingSlots.clear();
        slot.epoch = AllEpochs;
        id = {i,slot.generation};
        break;
    }
    Require(authoredOrder || id.index < UINT32_MAX / kAuthoredOrderStride, "Pass authored order exhausted");
    pass.originalOrder = authoredOrder.value_or(id.index * kAuthoredOrderStride);
    pass.preparedPassIndex = id.index;
    if (id.index == structure.passes.size()) {
        structure.passes.push_back(std::move(pass));
        logical.passSlots.push_back({});
    } else structure.passes[id.index] = std::move(pass);
    return id;
}
uint32_t GraphEditTransaction::AuthoredOrder(PassId pass) const {
    ValidatePass(pass);
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    return logical.declarations.passes[pass.index].originalOrder;
}
void GraphEditTransaction::SetPassEpoch(PassId pass, uint32_t epoch) {
    MutationGuard guard{m_failed};
    ValidatePass(pass);
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    if (logical.passSlots[pass.index].epoch == epoch) return;
    EditLogical().passSlots[pass.index].epoch = epoch;
}
void GraphEditTransaction::SetPassDebugName(PassId pass, std::string name) {
    MutationGuard guard{m_failed};
    ValidatePass(pass);
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    if (logical.passSlots[pass.index].debugName == name) return;
    EditLogical().passSlots[pass.index].debugName = std::move(name);
}
void GraphEditTransaction::SetEpochOrder(std::vector<uint32_t> order) {
    MutationGuard guard{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    if (logical.epochOrder == order) return;
    EditLogical().epochOrder = std::move(order);
}
void GraphEditTransaction::SetPassRecordingInterface(PassId pass, std::shared_ptr<const void> recordingInterface) {
    MutationGuard guard{m_failed};
    ValidatePass(pass);
    Require(bool(recordingInterface), "Missing persistent pass recording interface");
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    if (logical.passSlots[pass.index].recordingInterface == recordingInterface) return;
    EditLogical(false).passSlots[pass.index].recordingInterface = std::move(recordingInterface);
}
void GraphEditTransaction::RemovePass(PassId pass) {
    MutationGuard mutation{m_failed};
    ValidatePass(pass);
    ClearPassBindings(pass);
    EditLogical().passSlots[pass.index].recordingInterface.reset();
    auto& logical = EditLogical();
    logical.passSlots[pass.index].active = false;
    logical.passSlots[pass.index].bindingSlots.clear();
    logical.declarations.passes[pass.index] = {};
    for (auto* edges : {&logical.declarations.explicitEdges,&logical.declarations.placementEdges})
        std::erase_if(*edges,[&](auto edge) { return edge.first == pass.index || edge.second == pass.index; });
    for (auto& group : logical.groups)
        std::erase_if(group.subscribers,[&](const auto& subscription) { return subscription.pass == pass; });
}
void GraphEditTransaction::ReplacePass(PassId pass, compiler::CompilePass declaration) {
    MutationGuard mutation{m_failed};
    auto& structure = EditStructure();
    ValidatePass(pass);
    auto& layout = EditLogical().passSlots[pass.index];
    Require(layout.layoutRevision != UINT64_MAX, "Pass layout revision exhausted");
    ClearPassBindings(pass);
    EditLogical().passSlots[pass.index].recordingInterface.reset();
    ++layout.layoutRevision; layout.bindingSlots.clear();
    declaration.originalOrder = structure.passes[pass.index].originalOrder;
    declaration.preparedPassIndex = pass.index;
    structure.passes[pass.index] = std::move(declaration);
    for (auto& group : EditLogical().groups)
        std::erase_if(group.subscribers,[&](const auto& subscription) { return subscription.pass == pass; });
}
rhi::Resource SelectedPublication::ResolveNative(BindingToken token) const {
    const auto& version = Resolve(token);
    Require(bool(version.recording), "Binding has no native recording snapshot");
    return version.recording->resource;
}
BindingToken GraphEditTransaction::Declare(PassId pass, ResourceSlotId resource,
    compiler::CompileRange range, compiler::CompileResourceState state) {
    MutationGuard mutation{m_failed};
    ValidatePass(pass);
    const auto shape = m_bindings.At(resource).shape;
    Require(range.mips && range.slices && range.mip < shape.mips && range.slice < shape.slices
        && range.mips <= shape.mips-range.mip && range.slices <= shape.slices-range.slice, "Invalid declared binding range");
    auto token = DeclareDependency(pass,resource,state.write);
    EditLogical().declarations.passes[pass.index].entryStates.push_back({resource.index,range,state});
    return token;
}
rhi::DescriptorSlot SelectedPublication::Resolve(ViewToken token) const {
    const auto& version = Resolve(token.binding);
    const auto& required = logical->passSlots[token.binding.pass.index].bindingSlots[token.binding.ordinal].requiredViews;
    Require(token.ordinal < required.size() && required[token.ordinal].declarationId == token.declarationId,
        "Stale or undeclared descriptor token");
    Require(bool(version.preparedViews), "Binding has no prepared descriptor layout");
    return version.preparedViews->at(token.binding.declarationId).at(token.ordinal);
}
ResourceSlotId SelectedPublication::SlotOf(BindingToken token) const {
    Require(token.domain == logical->domain && token.pass.index < logical->passSlots.size(), "Foreign binding token");
    const auto& pass = logical->passSlots[token.pass.index];
    Require(pass.active && pass.generation == token.pass.generation && pass.layoutRevision == token.layoutRevision
        && token.ordinal < pass.bindingSlots.size()
        && pass.bindingSlots[token.ordinal].declarationId == token.declarationId, "Stale or undeclared binding token");
    return pass.bindingSlots[token.ordinal].resource;
}
BindlessViewRequest SelectedPublication::RequestOf(ViewToken token) const {
    SlotOf(token.binding);
    const auto& required = logical->passSlots[token.binding.pass.index].bindingSlots[token.binding.ordinal].requiredViews;
    Require(token.ordinal < required.size() && required[token.ordinal].declarationId == token.declarationId,
        "Stale or undeclared descriptor token");
    return required[token.ordinal].request;
}
std::optional<std::pair<BindingToken, std::vector<ViewToken>>> SelectedPublication::FindBinding(PassId pass,
    ResourceSlotId resource, std::span<const BindlessViewRequest> views) const {
    if (!logical || pass.index >= logical->passSlots.size()) return std::nullopt;
    const auto& layout = logical->passSlots[pass.index];
    if (!layout.active || layout.generation != pass.generation) return std::nullopt;
    for (uint32_t ordinal = 0; ordinal < layout.bindingSlots.size(); ++ordinal) {
        const auto& entry = layout.bindingSlots[ordinal];
        if (!(entry.resource == resource)) continue;
        const BindingToken token(logical->domain, layout.layoutRevision, pass, ordinal, entry.declarationId);
        std::vector<ViewToken> found;
        for (const auto view : views) {
            const auto required = std::find_if(entry.requiredViews.begin(), entry.requiredViews.end(),
                [&](const auto& candidate) { return SameView(candidate.request, view); });
            if (required == entry.requiredViews.end()) break;
            found.push_back(ViewToken(token, static_cast<uint32_t>(required - entry.requiredViews.begin()), required->declarationId));
        }
        if (found.size() == views.size()) return std::pair{token, std::move(found)};
    }
    return std::nullopt;
}

BindingToken GraphEditTransaction::DeclareDependency(PassId pass, ResourceSlotId resource, bool write) {
    return DeclareBinding(pass, resource, write);
}
BindingToken GraphEditTransaction::BindGroupMember(PassId pass, ResourceGroupId id, ResourceSlotId resource) {
    MutationGuard mutation{m_failed};
    auto& logical = EditLogical();
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    const auto& group = logical.groups[id.index];
    Require(std::ranges::find(group.members, resource) != group.members.end(), "Resource is not a group member");
    Require(std::any_of(group.subscribers.begin(), group.subscribers.end(),
        [&](const auto& subscriber) { return subscriber.pass == pass; }), "Pass does not declare this group");
    return DeclareBinding(pass, resource, std::nullopt);
}
BindingToken GraphEditTransaction::DeclareBinding(PassId pass, ResourceSlotId resource, std::optional<bool> write) {
    MutationGuard mutation{m_failed};
    ValidatePass(pass); m_bindings.At(resource);
    auto& logical = EditLogical();
    auto& layout = logical.passSlots[pass.index];
    const auto ordinal = static_cast<uint32_t>(layout.bindingSlots.size());
    const auto declarationId = TakeIdentity(nextBindingDeclaration);
    layout.bindingSlots.push_back({resource,declarationId});
    logical.bindingSubscribers.at(resource.index).push_back({pass.index,ordinal});
    auto& declaration = logical.declarations.passes[pass.index];
    if (write) declaration.accesses.push_back({resource.index,*write});
    return BindingToken(logical.domain,layout.layoutRevision,pass,ordinal,declarationId);
}
void GraphEditTransaction::ClearPassBindings(PassId pass) {
    auto& logical = EditLogical();
    auto& entries = logical.passSlots[pass.index].bindingSlots;
    std::vector<ResourceSlotId> affected;
    for (uint32_t ordinal = 0; ordinal < entries.size(); ++ordinal) {
        if (!entries[ordinal].requiredViews.empty()
            && std::find(affected.begin(),affected.end(),entries[ordinal].resource) == affected.end())
            affected.push_back(entries[ordinal].resource);
        auto& subscribers = logical.bindingSubscribers.at(entries[ordinal].resource.index);
        std::erase(subscribers,std::pair{pass.index,ordinal});
    }
    entries.clear();
    // Drop obsolete descriptor layouts in this transaction's fragments. Old
    // selected publications/frames continue retaining their immutable tables.
    for (auto resource : affected) ReplaceBinding(resource,m_bindings.At(resource));
}
ViewToken GraphEditTransaction::DeclareView(BindingToken token, BindlessViewRequest view) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(token.domain == logical.domain, "Foreign view binding");
    ValidatePass(token.pass);
    const auto& layout = logical.passSlots[token.pass.index];
    Require(token.layoutRevision == layout.layoutRevision && token.ordinal < layout.bindingSlots.size()
        && token.declarationId == layout.bindingSlots[token.ordinal].declarationId, "Stale view binding");
    const auto& binding = m_bindings.At(layout.bindingSlots[token.ordinal].resource);
    Require(binding.recording && binding.recording->views && binding.recording->descriptorOwner, "View has no owned snapshot");
    return RequireView(token, view);
}
ViewToken GraphEditTransaction::RequireView(BindingToken token, BindlessViewRequest view) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(token.domain == logical.domain, "Foreign view binding");
    ValidatePass(token.pass);
    const auto& layout = logical.passSlots[token.pass.index];
    Require(token.layoutRevision == layout.layoutRevision && token.ordinal < layout.bindingSlots.size()
        && token.declarationId == layout.bindingSlots[token.ordinal].declarationId, "Stale view binding");
    const auto& binding = m_bindings.At(layout.bindingSlots[token.ordinal].resource);
    Require(view.mip < binding.shape.mips && view.slice < binding.shape.slices, "Declared view outside resource contract");

    const auto resource = layout.bindingSlots[token.ordinal].resource;
    auto replacement = binding;
    auto& required = EditLogical().passSlots[token.pass.index].bindingSlots[token.ordinal].requiredViews;
    const auto ordinal = static_cast<uint32_t>(required.size());
    const auto id = TakeIdentity(nextBindingDeclaration);
    required.push_back({view,id});
    ReplaceBinding(resource,std::move(replacement));
    return ViewToken(token,ordinal,id);
}
void GraphEditTransaction::DeclarePostcondition(BindingToken token, compiler::CompileRange range,
    compiler::CompileResourceState state) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(token.domain == logical.domain, "Foreign postcondition binding");
    ValidatePass(token.pass);
    const auto& layout = logical.passSlots[token.pass.index];
    Require(token.layoutRevision == layout.layoutRevision && token.ordinal < layout.bindingSlots.size()
        && token.declarationId == layout.bindingSlots[token.ordinal].declarationId, "Stale postcondition binding");
    const auto resource = layout.bindingSlots[token.ordinal].resource;
    const auto shape = m_bindings.At(resource).shape;
    Require(range.mips && range.slices && range.mip < shape.mips && range.slice < shape.slices
        && range.mips <= shape.mips-range.mip && range.slices <= shape.slices-range.slice, "Invalid postcondition range");
    auto& declaration = EditLogical().declarations.passes[token.pass.index];
    declaration.exitStates.push_back({resource.index,range,state});
    // A callback postcondition may describe a write even when its entry state
    // was read-only. The entire callback must participate in write hazards.
    declaration.accesses.push_back({resource.index,state.write});
}
void GraphEditTransaction::AddOrdering(PassId before, PassId after) {
    MutationGuard mutation{m_failed};
    auto& structure = EditStructure();
    ValidatePass(before); ValidatePass(after);
    Require(before != after, "Self ordering cycle");
    structure.explicitEdges.emplace_back(before.index, after.index);
}
void GraphEditTransaction::SetQueues(std::vector<compiler::CompileQueue> queues) {
    MutationGuard mutation{m_failed};
    Require(!queues.empty(), "Graph has no queues");
    EditStructure().queues = std::move(queues);
}
void GraphEditTransaction::SetShuffleSeed(uint64_t seed) {
    MutationGuard mutation{m_failed};
    if (m_logical->declarations.shuffleSeed != seed) EditStructure().shuffleSeed = seed;
}
void GraphEditTransaction::SetOrderByLevel(bool enabled) {
    MutationGuard mutation{m_failed};
    if (m_logical->declarations.orderByLevel != enabled) EditStructure().orderByLevel = enabled;
}
void GraphEditTransaction::SetOnePassPerBatch(bool enabled) {
    MutationGuard mutation{m_failed};
    if (m_logical->declarations.onePassPerBatch != enabled) EditStructure().onePassPerBatch = enabled;
}
void GraphEditTransaction::SetTransients(std::vector<compiler::CompileTransient> transients) {
    MutationGuard mutation{m_failed};
    const auto& structure = m_logical ? m_logical->declarations : m_base->logical->declarations;
    Require(transients.size() <= structure.resourceIDs.size(), "More transient sizes than resources");
    if (!transients.empty()) transients.resize(structure.resourceIDs.size());
    if (structure.transients != transients) EditStructure().transients = std::move(transients);
}
void GraphEditTransaction::AddPlacementOrdering(PassId before, PassId after) {
    MutationGuard mutation{m_failed};
    auto& structure = EditStructure();
    ValidatePass(before); ValidatePass(after);
    Require(before != after, "Self placement cycle");
    structure.placementEdges.emplace_back(before.index,after.index);
}
void GraphEditTransaction::ClearPlacementOrderings() {
    MutationGuard mutation{m_failed};
    EditStructure().placementEdges.clear();
}
void GraphEditTransaction::ReplaceResourceContract(ResourceSlotId slot,
    compiler::CompileResourceShape shape, BindingVersion binding) {
    MutationGuard mutation{m_failed};
    m_bindings.At(slot);
    Require(binding.shape == shape, "Replacement contract shape mismatch");
    const auto& previous = m_bindings.At(slot);
    Require(previous.shape == shape || previous.identity != binding.identity, "Shape changed without a new physical identity");
    EditStructure().resourceShapes.at(slot.index) = shape;
    EditLogical().nativeContracts.at(slot.index).reset();
    if (binding.recording && binding.recording->description.type != rhi::ResourceType::Unknown)
        EditLogical().nativeContracts.at(slot.index) = NativeBindingContract::Capture(binding.recording->description);
    ReplaceBinding(slot,std::move(binding));
}
ResourceSlotId GraphEditTransaction::AddSnapshot(std::shared_ptr<const ResourceBindingSnapshot> snapshot,
    const compiler::PreparedBackingState& initial, uint64_t descriptorRevision, uint64_t contentRevision) {
    MutationGuard guard{m_failed};
    return AddResource(initial.shape,BindingVersion::FromSnapshot(std::move(snapshot),initial,descriptorRevision,contentRevision));
}
void GraphEditTransaction::ReplaceSnapshot(ResourceSlotId slot, std::shared_ptr<const ResourceBindingSnapshot> snapshot,
    const compiler::PreparedBackingState& initial, uint64_t descriptorRevision, uint64_t contentRevision) {
    MutationGuard guard{m_failed};
    ReplaceBinding(slot,BindingVersion::FromSnapshot(std::move(snapshot),initial,descriptorRevision,contentRevision));
}
namespace {
    bool PlacementEquals(const compiler::PreparedBackingState& a, const compiler::PreparedBackingState& b) {
        return a.aliasHeapIdentity == b.aliasHeapIdentity && a.aliasPoolID == b.aliasPoolID && a.aliasOffset == b.aliasOffset
            && a.aliasSize == b.aliasSize && a.aliasContinues == b.aliasContinues;
    }
    bool HasPlacement(const compiler::PreparedBackingState& a) {
        return a.aliasSize || a.aliasHeapIdentity || a.aliasPoolID || a.aliasOffset;
    }
}
bool GraphEditTransaction::AdmitsPlacementOf(ResourceSlotId slot, const BindingVersion& binding) const {
    if (m_structuralChanged || !binding.bound) return true;
    const auto* current = m_bindings.TryAt(slot.index);
    if (!current) return true;
    const auto& previous = current->admission;
    if (!previous) return !binding.admission || !HasPlacement(*binding.admission);
    return binding.admission && PlacementEquals(*previous, *binding.admission);
}
void GraphEditTransaction::ReplaceBinding(ResourceSlotId slot, BindingVersion binding) {
    MutationGuard mutation{m_failed};
    m_bindings.At(slot);
    binding.slotGeneration = slot.generation;
    const auto& structure = m_logical ? m_logical->declarations : m_base->logical->declarations;
    Require(binding.shape == structure.resourceShapes.at(slot.index), "Binding violates shape contract");
    Require(binding.active && binding.identity && binding.backingRevision && binding.owner, "Binding has no exact ownership/version");
    const bool placeholder = !binding.bound;
    if (placeholder) {
        Require(!binding.recording && !binding.preparedViews, "Reserved placeholder carries recording data");
        binding = PlaceholderBinding(slot.index,binding.shape);
        binding.slotGeneration = slot.generation;
    } else Require((binding.identity & ReservedIdentityBit) == 0, "Bound binding uses a reserved identity");
    if (binding.recording) {
        const auto handle = binding.recording->resource.GetHandle();
        Require(handle.valid() && binding.recording->allocationOwner
            && binding.identity == ((uint64_t{handle.generation} << 32) | handle.index)
            && binding.backingRevision == binding.recording->backingGeneration, "Recording snapshot violates binding version");
        Require(!binding.recording->views || binding.recording->views->views.empty() || binding.recording->descriptorOwner,
            "Recording snapshot has unowned descriptor views");
        if (binding.recording->views) {
            for (const auto& view : binding.recording->views->views)
                ValidateNativeView(binding.recording->description,view.kind);
            if (binding.recording->views->description.type != rhi::ResourceType::Unknown) {
                const auto views = NativeBindingContract::Capture(binding.recording->views->description);
                const auto backing = NativeBindingContract::Capture(binding.recording->description);
                Require(views.Matches(binding.recording->description,binding.shape)
                    && backing.Matches(binding.recording->views->description,binding.shape),
                    "Published views describe a different native backing");
            }
        }
        if (binding.admission) {
            Require(binding.recording->aliasHeap.get() == binding.admission->aliasHeapIdentity
                && binding.recording->aliasHeap.get() == binding.admission->aliasHeap.get()
                && !binding.recording->aliasHeap.owner_before(binding.admission->aliasHeap)
                && !binding.admission->aliasHeap.owner_before(binding.recording->aliasHeap)
                && binding.recording->aliasPoolID == binding.admission->aliasPoolID
                && binding.recording->aliasOffset == binding.admission->aliasOffset
                && binding.recording->aliasSize == binding.admission->aliasSize, "Recording snapshot violates alias contract");
        }
    }
    const auto& previousBinding = m_bindings.At(slot);
    if (previousBinding.identity == binding.identity && previousBinding.recording && binding.recording
        && previousBinding.recording->description.type != rhi::ResourceType::Unknown) {
        const auto before = NativeBindingContract::Capture(previousBinding.recording->description);
        const auto after = NativeBindingContract::Capture(binding.recording->description);
        Require(before.Matches(binding.recording->description,binding.shape)
            && after.Matches(previousBinding.recording->description,previousBinding.shape),
            "Native description changed without a new physical identity");
    }
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    if (!placeholder) {
        auto checkClass = [&](const ResourceGroup& group) {
            if (!group.active || group.memberType == rhi::ResourceType::Unknown) return;
            Require(binding.recording && binding.recording->description.type == group.memberType,
                "Replacement violates group resource class");
        };
        const auto groupIndex = slot.index < logical.groupBySlot.size() ? logical.groupBySlot[slot.index] : LogicalGraph::MultipleGroups;
        if (groupIndex == LogicalGraph::MultipleGroups) {
            for (const auto& group : logical.groups)
                if (std::ranges::find(group.members,slot) != group.members.end()) checkClass(group);
        } else if (groupIndex != LogicalGraph::NoGroup) checkClass(logical.groups.at(groupIndex));
    }
    if (const auto& contract = logical.nativeContracts.at(slot.index); contract && !placeholder) {
        Require(binding.recording && contract->Matches(binding.recording->description,binding.shape),
            "Replacement violates native binding contract");
        Require(!binding.admission || binding.admission->heapType == contract->heapType, "Admission heap type violates native binding contract");
    }
    std::shared_ptr<BindingVersion::DescriptorTable> descriptors;
    for (auto [pass,ordinal] : logical.bindingSubscribers.at(slot.index)) {
        const auto& entry = logical.passSlots.at(pass).bindingSlots.at(ordinal);
        if (entry.requiredViews.empty() || placeholder) continue;
        if (!binding.recording || !binding.recording->views || !binding.recording->descriptorOwner) {
            const auto& names = logical.declarations.diagnosticResourceNames;
            throw std::invalid_argument("Replacement lost a required descriptor snapshot: slot " + std::to_string(slot.index)
                + (slot.index < names.size() ? " (" + names[slot.index] + ")" : std::string{}) + " read by pass '"
                + logical.passSlots.at(pass).debugName + "' ("
                + (!binding.recording ? "no recording" : !binding.recording->views ? "no views" : "no descriptor owner")
                + (binding.recording ? ", resource id " + std::to_string(binding.recording->resourceID)
                    + ", backing generation " + std::to_string(binding.recording->backingGeneration) : std::string{})
                + (previousBinding.recording ? std::string(", the replaced binding had ")
                    + (previousBinding.recording->views ? "views" : "no views") : std::string{}) + ")");
        }
        if (!descriptors) descriptors = std::make_shared<BindingVersion::DescriptorTable>();
        auto& prepared = (*descriptors)[entry.declarationId];
        for (const auto& view : entry.requiredViews) {
            Require(view.request.mip < binding.shape.mips && view.request.slice < binding.shape.slices,
                "Required view outside replacement contract");
            rhi::DescriptorSlot descriptor;
            try {
                descriptor = binding.recording->views->Resolve(view.request);
            } catch (const std::out_of_range& error) {
                const auto& names = logical.declarations.diagnosticResourceNames;
                // Whether the slot's previous binding published the view tells a view the resource never had from one its
                // new backing lacks or has not made yet.
                std::string previous = "no previous binding";
                if (previousBinding.recording && previousBinding.recording->views) {
                    bool had = true;
                    try { (void)previousBinding.recording->views->Resolve(view.request); } catch (const std::out_of_range&) { had = false; }
                    previous = std::string("the previous binding (resource id ") + std::to_string(previousBinding.recording->resourceID)
                        + ", backing generation " + std::to_string(previousBinding.recording->backingGeneration) + ") "
                        + (had ? "published it" : "did not publish it either");
                }
                throw std::out_of_range(std::string(error.what()) + "; slot " + std::to_string(slot.index)
                    + (slot.index < names.size() ? " (" + names[slot.index] + ")" : std::string{}) + " read by pass '"
                    + logical.passSlots.at(pass).debugName + "', which needs " + std::to_string(entry.requiredViews.size())
                    + " views; the capture: resource id " + std::to_string(binding.recording->resourceID)
                    + ", backing generation " + std::to_string(binding.recording->backingGeneration)
                    + (binding.recording->backingVersion ? ", a backing version" : ", the resource's own views")
                    + ", slot shape mips=" + std::to_string(binding.shape.mips) + " slices=" + std::to_string(binding.shape.slices)
                    + "; " + previous);
            }
            Require(descriptor.heap.valid(), "Required view has invalid descriptor heap");
            prepared.push_back(descriptor);
        }
    }
    binding.preparedViews = std::move(descriptors);
    if (binding.admission) {
        Require(!binding.admission->authoritativeIncoming, "Authoritative incoming states belong to frames, not publications");
        Require(binding.admission->shape == binding.shape, "Admission shape violates binding contract");
        Require(binding.admission->graphResourceID == structure.resourceIDs.at(slot.index), "Admission slot mismatch");
        const auto handle = binding.admission->resource;
        Require(placeholder || binding.identity == ((uint64_t{handle.generation} << 32) | handle.index), "Admission identity mismatch");
        if (binding.admission->aliasSize) {
            Require(binding.admission->aliasHeap && binding.admission->aliasHeapIdentity == binding.admission->aliasHeap.get(),
                "Alias placement has no exact heap owner");
            // Only ORG's alias pools place resources into shared memory: their overlaps are planned and ordered. A
            // backing placed by anyone else may overlap another backing the graph knows nothing about.
            Require(binding.admission->aliasPoolID != 0, "Aliased backing was not placed by an ORG alias pool");
            Require(binding.admission->aliasOffset <= UINT64_MAX - binding.admission->aliasSize, "Alias range overflow");
        }
    }
    const auto& previous = m_bindings.At(slot).admission;
    if (!m_structuralChanged && !previous && binding.admission) {
        // Introducing placement metadata is not a compatible backing update:
        // the selected executable has never checked these physical overlaps.
        if (HasPlacement(*binding.admission))
            throw std::invalid_argument(std::format("Binding replacement requires a structural alias edit: resource {} was not placed "
                "and is now at pool {:#x} offset {} size {}", structure.resourceIDs.at(slot.index), binding.admission->aliasPoolID,
                binding.admission->aliasOffset, binding.admission->aliasSize));
    }
    if (!m_structuralChanged && previous) {
        Require(bool(binding.admission), "Binding lost its admission contract");
        const auto& next = *binding.admission;
        // Whether an aliased backing continues decides where its entry barrier goes (body or entry), so a change is structural too.
        if (!PlacementEquals(*previous, next))
            throw std::invalid_argument(std::format("Binding replacement requires a structural alias edit: resource {} moved from pool {:#x} "
                "offset {} size {} to pool {:#x} offset {} size {}", structure.resourceIDs.at(slot.index), previous->aliasPoolID,
                previous->aliasOffset, previous->aliasSize, next.aliasPoolID, next.aliasOffset, next.aliasSize));
    }
    const auto newBucket = static_cast<uint32_t>(binding.identity % BindingTable::IdentityBuckets);
    auto editBucket = [&](uint32_t index) -> BindingTable::IdentityBucket& {
        auto& changed = m_changedIdentities[index];
        if (!changed) {
            const auto& original = m_bindings.m_identities[index];
            changed = original ? std::make_shared<BindingTable::IdentityBucket>(*original)
                : std::make_shared<BindingTable::IdentityBucket>();
            m_bindings.m_identities[index] = changed;
        }
        return *changed;
    };
    const auto oldIdentity = m_bindings.At(slot).identity;
    if (oldIdentity) {
        auto& bucket = editBucket(static_cast<uint32_t>(oldIdentity % BindingTable::IdentityBuckets));
        auto& members = bucket.at(oldIdentity);
        std::erase(members,slot.index);
        if (members.empty()) bucket.erase(oldIdentity);
    }
    auto& members = editBucket(newBucket)[binding.identity];
    members.push_back(slot.index);
    std::sort(members.begin(),members.end());
    const auto pageIndex = slot.index / BindingTable::PageSize;
    auto& page = m_changedPages[pageIndex];
    if (!page) page = std::make_shared<BindingTable::Page>(*m_bindings.m_pages.at(pageIndex));
    page->at(slot.index % BindingTable::PageSize) = std::move(binding);
    m_bindings.m_pages[pageIndex] = page;
}
ResourceGroupId GraphEditTransaction::AddGroup(compiler::CompileResourceShape shape,
    std::vector<ResourceSlotId> members) {
    MutationGuard mutation{m_failed};
    Require(shape.mips && shape.slices, "Group requires a stateful resource contract");
    auto& logical = EditLogical();
    ResourceGroupId id{static_cast<uint32_t>(logical.groups.size()),1};
    for (uint32_t i = 0; i < logical.groups.size(); ++i) {
        auto& retired = logical.groups[i];
        if (retired.active || retired.generation == UINT32_MAX) continue;
        id = {i,retired.generation + 1};
        retired = {shape,0,{},{},id.generation,true};
        ReplaceGroupMembers(id,std::move(members));
        return id;
    }
    logical.groups.push_back({shape,0,{},{}});
    ReplaceGroupMembers(id,std::move(members));
    return id;
}
void GraphEditTransaction::ReplaceGroupMembers(ResourceGroupId id, std::vector<ResourceSlotId> members) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    const auto& group = logical.groups[id.index];
    std::sort(members.begin(),members.end(),[](auto a, auto b) { return a.index < b.index; });
    for (size_t i = 0; i < members.size(); ++i) {
        Require(m_bindings.At(members[i]).shape == group.memberShape, "Group member violates shape contract");
        const auto& binding = m_bindings.At(members[i]);
        Require(group.memberType == rhi::ResourceType::Unknown
            || (binding.recording && binding.recording->description.type == group.memberType),
            "Group member violates resource class");
        Require(!i || members[i-1].index != members[i].index, "Duplicate group member");
    }
    if (group.members != members) {
        Require(group.membershipRevision != UINT64_MAX, "Group membership revision exhausted");
        auto& edited = EditLogical();
        auto& changed = edited.groups[id.index];
        edited.groupBySlot.resize(edited.resourceActive.size(), LogicalGraph::NoGroup);
        const auto byIndex = [](ResourceSlotId a, ResourceSlotId b) { return a.index < b.index; };
        std::vector<ResourceSlotId> removed, added;
        std::set_difference(changed.members.begin(),changed.members.end(),members.begin(),members.end(),std::back_inserter(removed),byIndex);
        std::set_difference(members.begin(),members.end(),changed.members.begin(),changed.members.end(),std::back_inserter(added),byIndex);
        changed.members = std::move(members);
        ++changed.membershipRevision;
        for (const auto slot : removed) UnindexGroupMember(edited,slot,id.index);
        for (const auto slot : added) {
            auto& entry = edited.groupBySlot.at(slot.index);
            entry = entry == LogicalGraph::NoGroup ? id.index : entry == id.index ? entry : LogicalGraph::MultipleGroups;
        }
    }
}
void GraphEditTransaction::UnindexGroupMember(LogicalGraph& logical, ResourceSlotId slot, uint32_t groupIndex) {
    if (slot.index >= logical.groupBySlot.size()) return;
    auto& entry = logical.groupBySlot[slot.index];
    if (entry == groupIndex) { entry = LogicalGraph::NoGroup; return; }
    if (entry != LogicalGraph::MultipleGroups) return;
    // Rare: recompute from the remaining groups.
    entry = LogicalGraph::NoGroup;
    for (uint32_t i = 0; i < logical.groups.size(); ++i) {
        const auto& group = logical.groups[i];
        if (i == groupIndex || !group.active || std::ranges::find(group.members,slot) == group.members.end()) continue;
        entry = entry == LogicalGraph::NoGroup ? i : LogicalGraph::MultipleGroups;
    }
}
void GraphEditTransaction::SetGroupResourceClass(ResourceGroupId id, rhi::ResourceType type) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    const bool texture = type == rhi::ResourceType::Texture1D || type == rhi::ResourceType::Texture2D
        || type == rhi::ResourceType::Texture3D;
    Require(type == rhi::ResourceType::Unknown || texture || type == rhi::ResourceType::Buffer
        || type == rhi::ResourceType::AccelerationStructure, "Unsupported group resource class");
    const auto& group = logical.groups[id.index];
    Require(type == rhi::ResourceType::Unknown || texture == group.memberShape.hasLayout,
        "Group resource class disagrees with shape");
    for (auto slot : group.members) {
        const auto& binding = m_bindings.At(slot);
        Require(type == rhi::ResourceType::Unknown || (binding.recording && binding.recording->description.type == type),
            "Existing group member violates resource class");
    }
    if (group.memberType != type) EditLogical().groups[id.index].memberType = type;
}
void GraphEditTransaction::DeclareGroupAccess(PassId pass, ResourceGroupId id,
    compiler::CompileResourceState state, uint32_t phase, std::optional<compiler::CompileRange> range) {
    MutationGuard mutation{m_failed};
    auto& logical = EditLogical();
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    ValidatePass(pass);
    if (range) {
        const auto shape = logical.groups[id.index].memberShape;
        Require(range->mips && range->slices && range->mip < shape.mips && range->slice < shape.slices
            && range->mips <= shape.mips-range->mip && range->slices <= shape.slices-range->slice,
            "Invalid group access range");
    }
    auto& subscribers = logical.groups[id.index].subscribers;
    const auto shape = logical.groups[id.index].memberShape;
    const auto requested = range.value_or(compiler::CompileRange{0,shape.mips,0,shape.slices});
    for (const auto& value : subscribers) {
        if (value.pass != pass) continue;
        const auto previous = value.range.value_or(compiler::CompileRange{0,shape.mips,0,shape.slices});
        Require(uint64_t{requested.mip} + requested.mips <= previous.mip
            || uint64_t{previous.mip} + previous.mips <= requested.mip
            || uint64_t{requested.slice} + requested.slices <= previous.slice
            || uint64_t{previous.slice} + previous.slices <= requested.slice,
            "Overlapping group subscriptions from the same pass");
    }
    subscribers.push_back({pass,state,phase,range});
}
void GraphEditTransaction::RemoveGroupAccess(PassId pass, ResourceGroupId id) {
    MutationGuard mutation{m_failed};
    const auto& logical = m_logical ? *m_logical : *m_base->logical;
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    ValidatePass(pass);
    const auto& subscribers = logical.groups[id.index].subscribers;
    if (std::none_of(subscribers.begin(),subscribers.end(),[&](const auto& value) { return value.pass == pass; })) return;
    std::erase_if(EditLogical().groups[id.index].subscribers,[&](const auto& value) { return value.pass == pass; });
}
void GraphEditTransaction::RemoveGroup(ResourceGroupId id) {
    MutationGuard mutation{m_failed};
    auto& logical = EditLogical();
    Require(id.index < logical.groups.size() && logical.groups[id.index].active
        && id.generation == logical.groups[id.index].generation, "Stale resource group");
    auto& group = logical.groups[id.index];
    group.active = false;
    for (const auto slot : group.members) UnindexGroupMember(logical,slot,id.index);
    group.members.clear();
    group.subscribers.clear();
}
std::shared_ptr<const SelectedPublication> GraphEditTransaction::Build(
    compiler::CompileWorkspace& workspace, const std::atomic_bool& cancelled, bool validateAliasOrder) {
    Require(!m_failed, "Publication transaction contains a failed edit");
    Require(m_base->revision != UINT64_MAX, "Publication revision exhausted");
    if (cancelled.load(std::memory_order_relaxed)) return {};
    // A binding-only edit that changes which slots share a backing changes which passes use the same memory, so it
    // compiles a new schedule. Rotating every slot of a shared backing together keeps the sets, and the executable.
    if (!m_structuralChanged) {
        if (const auto changed = SharingChanges(); !changed.empty()) {
            basic_telemetry::AddCounter("ORG.Persistent.EquivalenceClassRebuilds");
            static std::atomic<uint32_t> reported{0};
            if (reported.fetch_add(1) < 8)
                spdlog::info("Persistent binding edit changed which slots share a backing: slots={} (first {})",
                    changed.size(), changed.front());
            EditLogical();
        }
    }
    // Validate only changed identity buckets on a binding-only publication.
    // Shared slots may have distinct descriptor owners and views, but name one
    // exact backing/content/placement version for state and hazard planning.
    for (const auto& [index,bucket] : m_changedIdentities) for (const auto& [identity,members] : *bucket) {
        for (size_t i = 1; i < members.size(); ++i)
            ValidateSharedBacking(m_bindings.At(m_bindings.CurrentSlot(members[0])),
                m_bindings.At(m_bindings.CurrentSlot(members[i])));
    }
    auto executable = m_base->executable;
    if (m_structuralChanged) {
        Require(executable->structuralRevision != UINT64_MAX, "Executable revision exhausted");
        BT_ZONE_SCOPE("ORG.Persistent.BuildExecutable");
        compiler::GraphCompileInput input;
        input.structure = m_logical->declarations;
        // BasicRHI's command census names passes by these labels (a handoff list is labelled with its batch's first pass).
        if (rhi::census::Enabled()) {
            auto& structure = input.structure;
            structure.diagnosticPassNames.assign(structure.passes.size(), {});
            for (size_t i = 0; i < structure.passes.size() && i < m_logical->passSlots.size(); ++i)
                structure.diagnosticPassNames[i] = m_logical->passSlots[i].debugName;
        }
        // Epochs execute in their declared order, so the whole-frame schedule (and the
        // alias placement planned over it) orders every pass of an epoch before every
        // pass of the next one that has passes. Untagged passes are left free.
        std::vector<uint32_t> epochSequence;
        {
            std::vector<uint32_t> present;
            for (const auto& slot : m_logical->passSlots)
                if (slot.active && slot.epoch != AllEpochs && std::ranges::find(present,slot.epoch) == present.end())
                    present.push_back(slot.epoch);
            for (const auto epoch : m_logical->epochOrder)
                if (std::ranges::find(present,epoch) != present.end() && std::ranges::find(epochSequence,epoch) == epochSequence.end())
                    epochSequence.push_back(epoch);
            std::ranges::sort(present);
            for (const auto epoch : present)
                if (std::ranges::find(epochSequence,epoch) == epochSequence.end()) epochSequence.push_back(epoch);
            // Hazards are derived in authored order, so with epochs that order has to be the
            // frame's: epoch rank first (untagged passes ahead of every epoch), authored order
            // within an epoch. Registration order across epochs means nothing - a resource the
            // colour pass writes and the next frame's depth pass reads would otherwise be
            // ordered colour-before-depth and contradict the epoch edges below.
            if (!epochSequence.empty()) {
                auto rank = [&](uint32_t epoch) -> uint32_t {
                    if (epoch == AllEpochs) return 0;
                    return static_cast<uint32_t>(std::ranges::find(epochSequence,epoch) - epochSequence.begin()) + 1;
                };
                std::vector<uint32_t> order;
                for (uint32_t i = 0; i < m_logical->passSlots.size(); ++i)
                    if (m_logical->passSlots[i].active) order.push_back(i);
                std::ranges::stable_sort(order,[&](uint32_t a, uint32_t b) {
                    const auto ra = rank(m_logical->passSlots[a].epoch), rb = rank(m_logical->passSlots[b].epoch);
                    return ra != rb ? ra < rb : input.structure.passes[a].originalOrder < input.structure.passes[b].originalOrder;
                });
                for (uint32_t position = 0; position < order.size(); ++position)
                    input.structure.passes[order[position]].originalOrder = position * kAuthoredOrderStride;
            }
            for (size_t k = 0; k + 1 < epochSequence.size(); ++k)
                for (uint32_t a = 0; a < m_logical->passSlots.size(); ++a) {
                    if (!m_logical->passSlots[a].active || m_logical->passSlots[a].epoch != epochSequence[k]) continue;
                    for (uint32_t b = 0; b < m_logical->passSlots.size(); ++b)
                        if (m_logical->passSlots[b].active && m_logical->passSlots[b].epoch == epochSequence[k + 1])
                            input.structure.explicitEdges.emplace_back(a,b);
                }
        }
        std::vector<uint32_t> canonical(input.structure.resourceIDs.size(),UINT32_MAX);
        for (uint32_t i = 0; i < canonical.size(); ++i) {
            if (!m_logical->resourceActive.at(i)) continue;
            const auto& binding = m_bindings.At(m_bindings.CurrentSlot(i));
            canonical[i] = m_bindings.m_identities[binding.identity % BindingTable::IdentityBuckets]->at(binding.identity).front();
        }
        size_t groupEdgesFrom = SIZE_MAX;  // explicitEdges from here on are the group phases
        {
            BT_ZONE_SCOPE("ORG.Persistent.PrepareGroups");
            for (const auto& group : m_logical->groups) {
                for (const auto member : group.members) {
                    Require(member.index < m_bindings.Size(), "Stale group member");
                    Require(m_bindings.At(member).shape == group.memberShape, "Group member violates shape contract");
                }
                for (const auto& subscription : group.subscribers) {
                    auto& pass = input.structure.passes.at(subscription.pass.index);
                    for (const auto member : group.members) {
                        pass.accesses.push_back({member.index,subscription.state.write});
                        pass.entryStates.push_back({member.index,
                            subscription.range.value_or(compiler::CompileRange{0,group.memberShape.mips,0,group.memberShape.slices}),subscription.state});
                    }
                }
            }
            // Phase contracts order overlapping groups as well as each group's
            // own producer/consumer phases. Equal-phase writes are ambiguous.
            groupEdgesFrom = input.structure.explicitEdges.size();
            auto explicitlyOrdered = [&](uint32_t from, uint32_t to) {
                std::vector<uint8_t> visited(input.structure.passes.size());
                std::vector<uint32_t> pending{from};
                while (!pending.empty()) {
                    const auto pass = pending.back(); pending.pop_back();
                    Require(pass < visited.size(), "Invalid authored group ordering");
                    if (pass == to) return true;
                    if (visited[pass]) continue;
                    visited[pass] = 1;
                    for (const auto* edges : {&m_logical->declarations.explicitEdges,&m_logical->declarations.placementEdges})
                        for (auto [a,b] : *edges) if (a == pass) pending.push_back(b);
                }
                return false;
            };
            for (size_t a = 0; a < m_logical->groups.size(); ++a)
                for (size_t b = a; b < m_logical->groups.size(); ++b) {
                    const auto& x = m_logical->groups[a];
                    const auto& y = m_logical->groups[b];
                    bool overlap = false;
                    for (auto member : x.members)
                        if (std::ranges::any_of(y.members,[&](auto other) { return canonical.at(member.index) == canonical.at(other.index); })) {
                            overlap = true; break;
                        }
                    if (!overlap) continue;
                    for (const auto& u : x.subscribers) for (const auto& v : y.subscribers) {
                        if (u.pass == v.pass || (!u.state.write && !v.state.write)) continue;
                        // Passes of different epochs are ordered by their epochs (the explicit edges between consecutive
                        // epochs above), which need not follow the phases (registration order): a phase edge against the
                        // epoch order would be a cycle. An untagged pass (AllEpochs) is in every epoch: its phases stand.
                        if (const auto eu = m_logical->passSlots.at(u.pass.index).epoch, ev = m_logical->passSlots.at(v.pass.index).epoch;
                            eu != ev && eu != AllEpochs && ev != AllEpochs) continue;
                        const auto ur = u.range.value_or(compiler::CompileRange{0,x.memberShape.mips,0,x.memberShape.slices});
                        const auto vr = v.range.value_or(compiler::CompileRange{0,y.memberShape.mips,0,y.memberShape.slices});
                        if (uint64_t{ur.mip} + ur.mips <= vr.mip || uint64_t{vr.mip} + vr.mips <= ur.mip
                            || uint64_t{ur.slice} + ur.slices <= vr.slice || uint64_t{vr.slice} + vr.slices <= ur.slice) continue;
                        if (u.phase == v.phase) {
                            Require(explicitlyOrdered(u.pass.index,v.pass.index) || explicitlyOrdered(v.pass.index,u.pass.index),
                                "Overlapping writable group phases require explicit ordering");
                            continue;
                        }
                        input.structure.explicitEdges.emplace_back(
                            u.phase < v.phase ? u.pass.index : v.pass.index,
                            u.phase < v.phase ? v.pass.index : u.pass.index);
                    }
                }
        }
        CanonicalizeUses(input.structure,canonical);
        if (!m_logical->groups.empty()) {
            // Group phases are authoritative even if subscribers registered in
            // another order. Preserve direct-access dependencies, then derive
            // lowered access hazards in a legal authored order without changing
            // stable pass indices or frame recording associations.
            auto directStructure = m_logical->declarations;
            // In the authored order as ranked by epoch above: the declarations' own order is registration order, and a hazard
            // derived in it between passes of two epochs could run against the epoch order (a cycle with the epoch edges).
            for (size_t i = 0; i < directStructure.passes.size() && i < input.structure.passes.size(); ++i)
                directStructure.passes[i].originalOrder = input.structure.passes[i].originalOrder;
            CanonicalizeUses(directStructure,canonical);
            const auto direct = workspace.AnalyzeDependencies(directStructure,cancelled);
            if (!direct) return {};
            const auto count = input.structure.passes.size();
            std::vector<std::vector<uint32_t>> successors(count);
            std::vector<uint32_t> incoming(count);
            auto append = [&](uint32_t from, uint32_t to) {
                Require(from < count && to < count && from != to, "Invalid group phase ordering");
                successors[from].push_back(to); ++incoming[to];
            };
            // Which of two passes comes first in a hazard is authored, so where memory was placed has no say in it.
            // Kinds, for the diagnostics of a cycle: direct access, explicit (authored, epochs, group phases).
            std::vector<std::vector<std::pair<uint32_t,char>>> predecessors(count);
            for (auto [from,to] : *direct) { append(from,to); predecessors[to].emplace_back(from,'d'); }
            for (size_t e = 0; e < input.structure.explicitEdges.size(); ++e) {
                const auto [from,to] = input.structure.explicitEdges[e];
                append(from,to);
                predecessors[to].emplace_back(from, e >= groupEdgesFrom ? 'g' : 'x');
            }
            std::vector<uint32_t> order;
            order.reserve(count);
            std::vector<uint8_t> selected(count);
            while (order.size() < count) {
                uint32_t next = UINT32_MAX;
                for (uint32_t i = 0; i < count; ++i)
                    if (!selected[i] && !incoming[i] && (next == UINT32_MAX
                        || input.structure.passes[i].originalOrder < input.structure.passes[next].originalOrder)) next = i;
                if (next == UINT32_MAX) {
                    // Every pass left has a predecessor left: name them, with the edges between them.
                    auto name = [&](uint32_t pass) {
                        const auto& slot = m_logical->passSlots[pass];
                        return (slot.debugName.empty() ? "#" + std::to_string(pass) : slot.debugName)
                            + "(e" + (slot.epoch == AllEpochs ? std::string("*") : std::to_string(slot.epoch)) + ")";
                    };
                    std::string message = "Cyclic group phase ordering (edges d: access, x: authored or epoch, g: group phase):";
                    size_t listed = 0;
                    for (uint32_t i = 0; i < count && listed < 24; ++i) {
                        if (selected[i]) continue;
                        ++listed;
                        message += " " + name(i) + " after";
                        for (const auto& [from,kind] : predecessors[i])
                            if (!selected[from]) message += std::string(" ") + kind + ":" + name(from);
                        message += ";";
                    }
                    Require(false, message.c_str());
                }
                selected[next] = 1; order.push_back(next);
                for (auto to : successors[next]) --incoming[to];
            }
            input.analyzedDependencies = workspace.AnalyzeDependencies(input.structure,cancelled,order);
            if (!input.analyzedDependencies) return {};
        }
        std::vector<uint32_t> denseEpochs;  // per lowered pass
        {
            BT_ZONE_SCOPE("ORG.Persistent.LowerPassSlots");
            std::vector<uint32_t> dense(input.structure.passes.size(),UINT32_MAX);
            std::vector<compiler::CompilePass> active;
            for (uint32_t i = 0; i < dense.size(); ++i) {
                if (!m_logical->passSlots.at(i).active) continue;
                dense[i] = static_cast<uint32_t>(active.size());
                active.push_back(std::move(input.structure.passes[i]));
                denseEpochs.push_back(m_logical->passSlots[i].epoch);
            }
            auto lowerEdges = [&](compiler::DependencyEdges& edges) {
                for (auto& [from,to] : edges) {
                    Require(from < dense.size() && to < dense.size()
                        && dense[from] != UINT32_MAX && dense[to] != UINT32_MAX, "Ordering references retired pass");
                    from = dense[from]; to = dense[to];
                }
            };
            lowerEdges(input.structure.explicitEdges);
            lowerEdges(input.structure.placementEdges);
            if (input.analyzedDependencies) {
                auto edges = std::make_shared<compiler::DependencyEdges>(*input.analyzedDependencies);
                lowerEdges(*edges);
                input.analyzedDependencies = std::move(edges);
            }
            input.structure.passes = std::move(active);
            // The names follow their passes to the dense indices.
            if (!input.structure.diagnosticPassNames.empty()) {
                std::vector<std::string> names(input.structure.passes.size());
                for (uint32_t i = 0; i < dense.size() && i < input.structure.diagnosticPassNames.size(); ++i)
                    if (dense[i] != UINT32_MAX) names[dense[i]] = std::move(input.structure.diagnosticPassNames[i]);
                input.structure.diagnosticPassNames = std::move(names);
            }
        }
        {
            BT_ZONE_SCOPE("ORG.Persistent.LowerResourceSlots");
            std::vector<uint32_t> dense(input.structure.resourceIDs.size(),UINT32_MAX);
            std::vector<uint64_t> identities;
            std::vector<compiler::CompileResourceShape> shapes;
            std::vector<compiler::CompileTransient> transients;
            for (uint32_t i = 0; i < dense.size(); ++i) {
                if (!m_logical->resourceActive.at(i) || canonical[i] != i) continue;
                dense[i] = static_cast<uint32_t>(identities.size());
                identities.push_back(input.structure.resourceIDs[i]);
                shapes.push_back(input.structure.resourceShapes[i]);
                if (!input.structure.transients.empty()) transients.push_back(input.structure.transients[i]);
            }
            auto lower = [&](uint32_t& resource) {
                Require(resource < dense.size() && dense[resource] != UINT32_MAX, "Declaration references retired resource");
                resource = dense[resource];
            };
            for (auto& pass : input.structure.passes) {
                for (auto& access : pass.accesses) lower(access.resourceIndex);
                for (auto* uses : {&pass.entryStates,&pass.exitStates}) for (auto& use : *uses) lower(use.resource);
            }
            input.structure.resourceIDs = std::move(identities);
            input.structure.resourceShapes = std::move(shapes);
            input.structure.transients = std::move(transients);
            input.structure.resourceKeys.clear();
            input.structure.diagnosticResourceNames.clear();
        }
        input.structure.generation = executable->structuralRevision + 1;
        compiler::NormalizeCompileInput(input);
        auto compileInput = std::make_shared<const compiler::GraphCompileInput>(std::move(input));
        auto graph = compiler::CompileGraphCached(compileInput, workspace, cancelled);
        if (!graph) return {};
        Require(graph->states.complete, "Incomplete persistent state plan");
        if (validateAliasOrder && std::ranges::any_of(m_bindings.m_pages, [](const auto& page) {
            return std::ranges::any_of(*page, [](const auto& binding) { return binding.admission && binding.admission->aliasSize; });
        })) ValidateAliasOrder(*graph, m_bindings, m_logical ? &*m_logical : m_base->logical.get());
        const auto revision = executable->structuralRevision + 1;
        auto generationOf = [&](std::shared_ptr<const compiler::Schedule> compiled,
                                std::shared_ptr<const compiler::GraphCompileInput> compiledInput) {
            std::vector<ResourceSlotId> resourceSlots;
            resourceSlots.reserve(compiled->structure->resourceIDs.size());
            for (auto identity : compiled->structure->resourceIDs) {
                Require(identity && identity <= m_bindings.Size(), "Invalid compiler resource slot identity");
                resourceSlots.push_back(m_bindings.CurrentSlot(static_cast<uint32_t>(identity-1)));
            }
            auto layout = BuildPersistentExecutionLayout(revision,compiled,compiledInput,m_logical->passSlots.size());
            std::vector<uint32_t> resourceIndexBySlot(m_bindings.Size(),UINT32_MAX);
            for (uint32_t i = 0; i < resourceSlots.size(); ++i) resourceIndexBySlot[resourceSlots[i].index] = i;
            for (uint32_t slot = 0; slot < canonical.size(); ++slot)
                if (canonical[slot] != UINT32_MAX) resourceIndexBySlot[slot] = resourceIndexBySlot[canonical[slot]];
            std::vector<std::vector<uint32_t>> incomingBatchesByResource(resourceSlots.size());
            for (uint32_t batch = 0; batch < compiled->aliasFirstResourcesByBatch.size(); ++batch)
                for (const auto resource : compiled->aliasFirstResourcesByBatch[batch])
                    incomingBatchesByResource.at(resource).push_back(batch);
            std::vector<uint32_t> incomingStateBatchByResource(resourceSlots.size(),UINT32_MAX);
            for (const auto& step : compiled->states.steps)
                if (step.previousBatch == UINT32_MAX && incomingStateBatchByResource.at(step.resource) == UINT32_MAX)
                    incomingStateBatchByResource[step.resource] = step.batch;
            return ExecutableGeneration{revision, std::move(compiled),std::move(resourceSlots),
                std::move(compiledInput),std::move(layout),std::move(resourceIndexBySlot),std::move(incomingBatchesByResource),
                std::move(incomingStateBatchByResource)};
        };
        auto whole = generationOf(graph,compileInput);
        // Per epoch: the same compile input restricted to the epoch's passes (and the
        // untagged ones), over the same resources, bindings and alias placements. Its
        // first use of each resource is an admission boundary, so an epoch's entry
        // state comes from the ledger - whatever ran before it, or did not. A graph of a
        // single epoch (RenderGraph::SetPassEpochFilter) runs its whole executable.
        if (epochSequence.size() > 1) for (const auto epoch : epochSequence) {
            BT_ZONE_SCOPE("ORG.Persistent.BuildEpochExecutable");
            compiler::GraphCompileInput split = *compileInput;
            std::vector<uint32_t> remap(split.structure.passes.size(),UINT32_MAX);
            std::vector<compiler::CompilePass> passes;
            for (uint32_t i = 0; i < remap.size(); ++i) {
                if (denseEpochs[i] != epoch && denseEpochs[i] != AllEpochs) continue;
                remap[i] = static_cast<uint32_t>(passes.size());
                passes.push_back(split.structure.passes[i]);
            }
            if (passes.empty()) continue;
            auto keep = [&](const compiler::DependencyEdges& edges) {
                compiler::DependencyEdges kept;
                for (auto [from,to] : edges)
                    if (remap[from] != UINT32_MAX && remap[to] != UINT32_MAX) kept.emplace_back(remap[from],remap[to]);
                return kept;
            };
            split.structure.passes = std::move(passes);
            split.structure.explicitEdges = keep(split.structure.explicitEdges);
            split.structure.placementEdges = keep(split.structure.placementEdges);
            if (split.analyzedDependencies)
                split.analyzedDependencies = std::make_shared<const compiler::DependencyEdges>(keep(*split.analyzedDependencies));
            split.expectedEdges.reset();
            split.expectedSchedulingEdges.reset();
            auto splitInput = std::make_shared<const compiler::GraphCompileInput>(std::move(split));
            auto splitGraph = compiler::CompileGraphCached(splitInput, workspace, cancelled);
            if (!splitGraph) return {};
            Require(splitGraph->states.complete, "Incomplete persistent epoch state plan");
            if (validateAliasOrder && std::ranges::any_of(m_bindings.m_pages, [](const auto& page) {
                return std::ranges::any_of(*page, [](const auto& binding) { return binding.admission && binding.admission->aliasSize; });
            })) ValidateAliasOrder(*splitGraph, m_bindings, m_logical ? &*m_logical : m_base->logical.get());
            whole.epochs.emplace_back(epoch, std::make_shared<const ExecutableGeneration>(generationOf(std::move(splitGraph),std::move(splitInput))));
        }
        executable = std::make_shared<const ExecutableGeneration>(std::move(whole));
    }
    // Freeze the pages this transaction edited by handing them to the
    // publication as-is. The transaction forgets them as mutable, so a later
    // edit to the same page clones it again from the (now frozen) table:
    // copy-on-write, one copy per page per edit, none at readiness.
    auto bindings = m_bindings;
    m_changedPages.clear();
    m_changedIdentities.clear();
    if (cancelled.load(std::memory_order_relaxed)) return {};
    return std::shared_ptr<const SelectedPublication>(new SelectedPublication(
        m_base->revision + 1, std::move(executable), std::move(bindings),
        m_logical ? std::make_shared<const LogicalGraph>(*m_logical) : m_base->logical, m_base));
}
GraphProgram::GraphProgram(std::function<void(std::shared_ptr<const void>)> retireOwnership)
    : m_retireOwnership(std::move(retireOwnership)) {
    compiler::GraphCompileInput input;
    compiler::CompileWorkspace workspace;
    std::atomic_bool cancelled{false};
    auto compileInput = std::make_shared<const compiler::GraphCompileInput>(std::move(input));
    auto graph = compiler::CompileGraphCached(compileInput, workspace, cancelled);
    auto logical = std::make_shared<LogicalGraph>();
    logical->domain = TakeIdentity(nextProgramDomain);
    auto layout = BuildPersistentExecutionLayout(0,graph,compileInput,0);
    m_selected = std::shared_ptr<const SelectedPublication>(new SelectedPublication(0,
        std::make_shared<const ExecutableGeneration>(ExecutableGeneration{0, std::move(graph),{},std::move(compileInput),std::move(layout)}), {},
        std::move(logical)));
}
std::shared_ptr<const SelectedPublication> BuildExternalPublication(const GraphProgram& base,
    std::span<const compiler::CompileQueue> queues, uint32_t queue, std::span<const ExternalAccess> accesses,
    compiler::CompileWorkspace& workspace) {
    BT_ZONE_SCOPE("ORG.Persistent.BuildExternalPublication");
    Require(queue < queues.size(), "External client queue is not one of the graph's");
    auto edit = base.BeginEdit();
    edit.SetQueues({queues.begin(), queues.end()});
    compiler::CompilePass pass;
    pass.compatibleQueueSlots = {queue};
    pass.preferredQueueSlot = queue;
    pass.backend = queues[queue].backendInstance;
    const auto id = edit.AddPass(std::move(pass));
    // One slot per backing: several ranges of one backing are several declarations of its slot.
    std::vector<std::pair<uint64_t, ResourceSlotId>> slots;
    for (const auto& access : accesses) {
        auto found = std::ranges::find(slots, access.binding.identity, &std::pair<uint64_t, ResourceSlotId>::first);
        if (found == slots.end()) {
            // Slots are numbered in order of first use, and a binding's admission state must carry its slot's ID.
            auto binding = access.binding;
            const uint64_t id = slots.size() + 1;
            if (binding.admission && binding.admission->graphResourceID != id) {
                auto admission = std::make_shared<compiler::PreparedBackingState>(*binding.admission);
                admission->graphResourceID = id;
                binding.admission = std::move(admission);
            }
            slots.emplace_back(access.binding.identity, edit.AddResource(binding.shape, std::move(binding)));
            found = std::prev(slots.end());
        }
        edit.Declare(id, found->second, access.range, access.state);
    }
    const std::atomic_bool cancelled{false};
    return edit.Build(workspace, cancelled);
}

std::shared_ptr<const SelectedPublication> SelectedPublication::ForEpoch(uint32_t epoch) const {
    if (!HasEpochs()) return {};
    std::lock_guard lock(m_epochMutex);
    for (const auto& [cached,view] : m_epochViews) if (cached == epoch) return view;
    std::shared_ptr<const SelectedPublication> view;
    for (const auto& [id,split] : executable->epochs)
        if (id == epoch) view = std::shared_ptr<const SelectedPublication>(new SelectedPublication(revision, split, bindings, logical, source));
    m_epochViews.emplace_back(epoch, view);
    return view;
}
std::shared_ptr<const SelectedPublication> GraphProgram::Select() const {
    std::lock_guard lock(m_mutex);
    return m_selected;
}
GraphEditTransaction GraphProgram::BeginEdit() const { return GraphEditTransaction(Select()); }
bool GraphProgram::Install(const GraphEditTransaction& transaction, std::shared_ptr<const SelectedPublication> ready) {
    if (!ready || ready->revision != transaction.BaseRevision() + 1) return false;
    return Install(std::move(ready));
}
bool GraphProgram::Install(std::shared_ptr<const SelectedPublication> ready) {
    BT_ZONE_SCOPE("ORG.Persistent.InstallPublication");
    if (!ready) return false;
    std::shared_ptr<const SelectedPublication> retired;
    {
        std::lock_guard lock(m_mutex);
        if (ready->revision != m_selected->revision + 1 || ready->source.lock() != m_selected) return false;
        retired = std::exchange(m_selected,std::move(ready));
    }
    // The renderer supplies its shared scheduler retirement queue. Never call
    // external retirement code while holding the selection mutex.
    RetireOwnership(m_retireOwnership,std::move(retired));
    return true;
}
bool GraphProgram::InstallRebased(std::shared_ptr<const SelectedPublication> ready) {
    BT_ZONE_SCOPE("ORG.Persistent.InstallPublication");
    if (!ready) return false;
    std::shared_ptr<const SelectedPublication> retired;
    {
        std::lock_guard lock(m_mutex);
        if (ready == m_selected) return true;
        if (m_selected->revision == UINT64_MAX) return false;
        std::shared_ptr<const SelectedPublication> renumbered(new SelectedPublication(
            m_selected->revision + 1, ready->executable, ready->bindings, ready->logical, m_selected));
        retired = std::exchange(m_selected,std::move(renumbered));
    }
    RetireOwnership(m_retireOwnership,std::move(retired));
    return true;
}
SynchronousAdmission::RetirementTicket SynchronousAdmission::CaptureRetirement(const BindingVersion& binding) {
    Require(binding.owner && binding.admission && binding.admission->resource.valid(), "Invalid retired binding");
    RetirementTicket ticket;
    ticket.resource = binding.admission->resource;
    ticket.owner = binding.owner;
    if (binding.recording) ticket.allocation = binding.recording->allocationOwner;
    ticket.heap = binding.admission->aliasHeap;
    ticket.heapIdentity = binding.admission->aliasHeapIdentity;
    Require(!ticket.heapIdentity || binding.admission->aliasHeap.get() == ticket.heapIdentity,
        "Retired alias heap lacks exact ownership");
    return ticket;
}
void ResourceSequencer::RetireTimeline(uint64_t identity) {
    std::lock_guard lock(mutex);
    completed[identity] = UINT64_MAX;
}
void ResourceSequencer::RetireGone() {
    if (!gone) return;
    BT_ZONE_SCOPE("ORG.Persistent.RetireGone");
    gone->Take(256, [&](rhi::ResourceHandle resource) {
        states.Retire(resource);
        accesses.Retire(resource);
        aliases.Retire(resource);
        incomingRevisions.erase((uint64_t{resource.generation} << 32) | resource.index);
    });
    BT_PLOT("ORG.Persistent.LedgerBackings", static_cast<int64_t>(states.BackingCount()));
}
bool ResourceSequencer::Reached(compiler::ExecutionTimelinePoint point) const {
    const auto found = completed.find(point.timeline);
    return found != completed.end() && found->second >= point.value;
}
size_t SynchronousAdmission::StateBackingCount() const { std::lock_guard lock(m_sequencer->mutex); return m_sequencer->states.BackingCount(); }
size_t SynchronousAdmission::HazardBackingCount() const { std::lock_guard lock(m_sequencer->mutex); return m_sequencer->accesses.BackingCount(); }
size_t SynchronousAdmission::AliasHeapCount() const { std::lock_guard lock(m_sequencer->mutex); return m_sequencer->aliases.HeapCount(); }
size_t SynchronousAdmission::IncomingRevisionCount() const { std::lock_guard lock(m_sequencer->mutex); return m_sequencer->incomingRevisions.size(); }
bool SynchronousAdmission::RetireBackingMetadata(const RetirementTicket& ticket) {
    Require(ticket.resource.valid(), "Invalid backing retirement ticket");
    Require(m_pending.empty(), "Metadata retirement during pending admission");
    if (!ticket.owner.expired() || !ticket.allocation.expired()) return false;
    std::lock_guard lock(m_sequencer->mutex);
    if (!m_sequencer->accesses.RetireCompleted(ticket.resource, m_sequencer->completed)) return false;
    const std::array resources{ticket.resource};
    m_sequencer->states.Invalidate(resources);
    m_sequencer->incomingRevisions.erase((uint64_t{ticket.resource.generation} << 32) | ticket.resource.index);
    return true;
}
bool SynchronousAdmission::RetireAliasMetadata(const RetirementTicket& ticket) {
    Require(m_pending.empty(), "Metadata retirement during pending admission");
    if (!ticket.heapIdentity) return true;
    if (!ticket.heap.expired()) return false;
    std::lock_guard lock(m_sequencer->mutex);
    return m_sequencer->aliases.RetireCompleted(ticket.heapIdentity, ticket.heap, m_sequencer->completed);
}
BindingVersion BindingVersion::FromSnapshot(std::shared_ptr<const ResourceBindingSnapshot> snapshot,
    const compiler::PreparedBackingState& initial, uint64_t descriptorRevision, uint64_t contentRevision) {
    Require(snapshot && snapshot->allocationOwner && snapshot->backingGeneration, "Incomplete publication snapshot");
    const auto handle = snapshot->resource.GetHandle();
    Require(handle.valid() && handle.index == initial.resource.index && handle.generation == initial.resource.generation,
        "Publication snapshot backing disagrees with admission");
    Require(snapshot->aliasHeap == initial.aliasHeap && snapshot->aliasHeap.get() == initial.aliasHeapIdentity
        && !snapshot->aliasHeap.owner_before(initial.aliasHeap) && !initial.aliasHeap.owner_before(snapshot->aliasHeap)
        && snapshot->aliasPoolID == initial.aliasPoolID && snapshot->aliasOffset == initial.aliasOffset
        && snapshot->aliasSize == initial.aliasSize, "Publication snapshot placement disagrees with admission");
    Require(bool(initial.regions), "Publication snapshot has no initial state regions");
    if (snapshot->description.type != rhi::ResourceType::Unknown) {
        if (!NativeBindingContract::Capture(snapshot->description).Matches(snapshot->description, initial.shape)) {
            const auto& desc = snapshot->description;
            const bool texture = desc.type != rhi::ResourceType::Buffer && desc.type != rhi::ResourceType::AccelerationStructure;
            throw std::logic_error(std::string("Publication snapshot shape disagrees with admission: resource=")
                + (desc.debugName ? desc.debugName : "<unnamed>") + " id=" + std::to_string(snapshot->resourceID)
                + " type=" + std::to_string(static_cast<uint32_t>(desc.type))
                + (texture ? " mips=" + std::to_string(desc.texture.mipLevels) + " layers=" + std::to_string(desc.texture.depthOrLayers)
                    : " bytes=" + std::to_string(desc.buffer.sizeBytes))
                + " admitted(mips=" + std::to_string(initial.shape.mips) + " slices=" + std::to_string(initial.shape.slices)
                + " layout=" + std::to_string(initial.shape.hasLayout) + ")");
        }
        Require(snapshot->description.heapType == initial.heapType, "Publication snapshot heap disagrees with admission");
    }
    BindingVersion result;
    result.identity = (uint64_t{handle.generation} << 32) | handle.index;
    result.backingRevision = snapshot->backingGeneration;
    result.descriptorRevision = descriptorRevision;
    result.contentRevision = contentRevision;
    result.shape = initial.shape;
    result.owner = snapshot;
    result.recording = std::move(snapshot);
    result.admission = std::make_shared<const compiler::PreparedBackingState>(initial);
    return result;
}
FrameAdmission SynchronousAdmission::Prepare(std::shared_ptr<const SelectedPublication> publication,
    std::span<const compiler::ExecutionTimelinePoint> queues, std::span<const FrameProducerWait> producerWaits,
    std::span<const FrameIncomingState> incomingStates, std::span<const FrameRebinding> rebindings) {
    return PrepareFrame(std::move(publication), queues, producerWaits, incomingStates, rebindings, true);
}
FrameAdmission SynchronousAdmission::PreparePlan(std::shared_ptr<const SelectedPublication> publication,
    std::span<const compiler::ExecutionTimelinePoint> queues, std::span<const FrameProducerWait> producerWaits,
    std::span<const FrameRebinding> rebindings) {
    return PrepareFrame(std::move(publication), queues, producerWaits, {}, rebindings, false);
}
FrameAdmission SynchronousAdmission::PrepareAtSubmission(std::shared_ptr<const SelectedPublication> publication,
    std::span<const compiler::ExecutionTimelinePoint> queues, std::span<const FrameProducerWait> producerWaits,
    const SharedFrameRebindings& rebindings) {
    return PrepareFrame(std::move(publication), queues, producerWaits, {}, RebindingsOf(rebindings), true, true, &rebindings);
}
std::pair<std::shared_ptr<const std::vector<compiler::PreparedBackingState>>, uint64_t> SelectedPublication::AdmissionBackings() const {
    std::lock_guard lock(m_epochMutex);
    if (m_admissionBackings) return {m_admissionBackings, m_admissionBackingSet};
    Require(executable && executable->graph && executable->graph->structure, "No executable publication");
    auto backings = std::make_shared<std::vector<compiler::PreparedBackingState>>();
    backings->reserve(executable->resourceSlots.size());
    for (auto slot : executable->resourceSlots) {
        const auto& binding = bindings.At(slot);
        Require(bool(binding.admission), "Binding has no prepared admission state");
        backings->push_back(*binding.admission);
    }
    compiler::ValidatePreparedBackingOrder(*executable->graph->structure, *backings);
    m_admissionBackings = std::move(backings);
    m_admissionBackingSet = AdmissionBackingSet::NewId();
    return {m_admissionBackings, m_admissionBackingSet};
}
FrameAdmission SynchronousAdmission::PrepareFrame(std::shared_ptr<const SelectedPublication> publication,
    std::span<const compiler::ExecutionTimelinePoint> queues, std::span<const FrameProducerWait> producerWaits,
    std::span<const FrameIncomingState> incomingStates, std::span<const FrameRebinding> rebindings, bool pending, bool entryOnly,
    const SharedFrameRebindings* shared) {
    BT_ZONE_SCOPE("ORG.Persistent.PrepareAdmission");
    std::lock_guard lock(m_sequencer->mutex);
    Require(publication && publication->executable && publication->executable->graph, "No executable publication");
    if (pending && !m_pending.empty())
        throw std::logic_error("Previous synchronous admission has not terminated (" + PendingOwners() + "; this one on thread "
            + std::to_string(CurrentThreadNumber()) + (entryOnly ? ", at submission" : "") + ")");
    Require(m_nextSequence != UINT64_MAX, "Admission sequence exhausted");
    // Runs in flight are not bounded by frames: each takes a run lease of its own (GraphHost), and a host may hold many runs'
    // executions until its frame's end. So the retention grows with them. It is reserved here, before a commit changes the ledgers.
    if (m_retained.size() >= m_capacity) {
        m_capacity *= 2;
        m_retained.reserve(m_capacity);
    }
    if (SharingValidationEnabled()) ValidateSharedBackings(*publication->executable, publication->bindings);
    FrameAdmission frame;
    frame.publication = std::move(publication);
    const auto& graph = *frame.publication->executable->graph;
    Require(queues.size() == graph.structure->queues.size(), "Invalid admission queues");
    for (const auto point : queues) {
        Require(point.timeline && std::ranges::find(frame.queueTimelines,point.timeline) == frame.queueTimelines.end(),
            "Admission queues require distinct timeline identities");
        frame.queueTimelines.push_back(point.timeline);
    }
    Require(frame.publication->executable->resourceSlots.size() == graph.structure->resourceIDs.size(),
        "Invalid executable resource slot map");
    // The publication's backings, shared by its admissions; a frame that changes one has a copy of its own.
    {
        auto [backings, id] = frame.publication->AdmissionBackings();
        frame.backings = AdmissionBackingSet(std::move(backings), true, id);
    }
    frame.entryOnly = entryOnly;
    bool perFrame = false;
    const auto sameOwner = [](const auto& weak, const auto& strong) {
        return !weak.owner_before(strong) && !strong.owner_before(weak) && !weak.expired();
    };
    const auto checked = shared && *shared ? std::ranges::find_if(m_checkedRebindings, [&](const CheckedRebindings& entry) {
        return sameOwner(entry.rebindings, *shared) && sameOwner(entry.publication, frame.publication);
    }) : m_checkedRebindings.end();
    if (checked != m_checkedRebindings.end()) {
        // The same list for the same publication was checked and rebound into this set before.
        frame.rebound = checked->rebound;
        frame.backings = AdmissionBackingSet(checked->backings, false, checked->id);
    } else if (!rebindings.empty()) {
        BT_ZONE_SCOPE("ORG.Persistent.ApplyFrameRebindings");
        std::vector<std::pair<uint32_t, rhi::ResourceHandle>> rebound;
        rebound.reserve(rebindings.size());
        frame.rebound.reserve(rebindings.size());
        // Which compiled resources are rebound so far: a duplicate check without a search per rebinding.
        thread_local std::vector<uint8_t> seen;
        seen.assign(frame.backings.size(), 0);
        for (const auto& rebinding : rebindings) {
            const auto& binding = frame.publication->bindings.At(rebinding.slot);
            Require(!binding.bound, "Frame rebinding targets a publication-owned slot");
            const auto index = frame.publication->executable->resourceIndexBySlot.at(rebinding.slot.index);
            Require(index < frame.backings.size(), "Frame rebinding has no compiled resource");
            Require(!std::exchange(seen[index], uint8_t{1}), "Duplicate frame rebinding");
            Require(rebinding.backing.resource.valid() && rebinding.backing.regions
                && rebinding.backing.shape == binding.shape
                && rebinding.backing.graphResourceID == uint64_t{rebinding.slot.index} + 1, "Invalid frame rebinding");
            Require(rebinding.recording && rebinding.recording->resource.GetHandle().index == rebinding.backing.resource.index
                && rebinding.recording->resource.GetHandle().generation == rebinding.backing.resource.generation,
                "Frame rebinding recording disagrees with admission");
            // A version placed from a frame placement is an aliased backing. As for a publication's binding, only an ORG alias
            // pool or frame placement block may place it, so the alias ledger knows every other occupant of its bytes.
            if (rebinding.backing.aliasSize) {
                Require(rebinding.backing.aliasHeap && rebinding.backing.aliasHeapIdentity == rebinding.backing.aliasHeap.get(),
                    "Aliased frame rebinding has no exact heap owner");
                Require(rebinding.backing.aliasPoolID != 0, "Aliased frame rebinding was not placed by an ORG alias pool");
                Require(rebinding.backing.aliasOffset <= UINT64_MAX - rebinding.backing.aliasSize, "Aliased frame rebinding range overflow");
                Require(rebinding.recording->aliasHeap == rebinding.backing.aliasHeap
                    && rebinding.recording->aliasOffset == rebinding.backing.aliasOffset
                    && rebinding.recording->aliasSize == rebinding.backing.aliasSize, "Frame rebinding recording disagrees with its placement");
            }
            frame.rebound.push_back(index);
            rebound.emplace_back(index, rebinding.backing.resource);
            perFrame = perFrame || rebinding.perFrame;
        }
        const auto base = frame.backings.Id();
        const auto same = [&](const ReboundSet& entry) {
            if (entry.base != base || entry.rebound.size() != rebound.size()) return false;
            for (size_t i = 0; i < rebound.size(); ++i)
                if (entry.rebound[i].first != rebound[i].first || entry.rebound[i].second.index != rebound[i].second.index
                    || entry.rebound[i].second.generation != rebound[i].second.generation) return false;
            // The same backings, but one whose aliased entry now continues (or no longer does), are another set.
            for (size_t i = 0; i < rebound.size(); ++i)
                if (!entry.backings || rebound[i].first >= entry.backings->size()
                    || (*entry.backings)[rebound[i].first].aliasContinues != rebindings[i].backing.aliasContinues) return false;
            return true;
        };
        const auto found = perFrame ? m_reboundSets.end() : std::ranges::find_if(m_reboundSets, same);
        if (found != m_reboundSets.end()) {
            // These backings were rebound into this set before, and checked then.
            frame.backings = AdmissionBackingSet(found->backings, false, found->id);
        } else {
            auto& backings = frame.backings.Mutable();
            for (size_t i = 0; i < rebindings.size(); ++i) {
                const auto index = rebound[i].first;
                const auto& rebinding = rebindings[i];
                // A frame rebinding names its own resource. A backing another resource already has would be two resources
                // to the schedule, with no ordering between their users.
                for (uint32_t other = 0; other < backings.size(); ++other)
                    Require(other == index || backings[other].resource.index != rebinding.backing.resource.index
                        || backings[other].resource.generation != rebinding.backing.resource.generation,
                        "Frame rebinding uses a backing another resource of the graph is bound to");
                backings[index] = rebinding.backing;
            }
            if (!perFrame) {
                if (m_reboundSets.size() >= 16) m_reboundSets.erase(m_reboundSets.begin());
                m_reboundSets.push_back({base, std::move(rebound), frame.backings.Shared(), frame.backings.Id()});
            }
        }
        if (!perFrame && shared && *shared) {
            if (m_checkedRebindings.size() >= 16) m_checkedRebindings.erase(m_checkedRebindings.begin());
            m_checkedRebindings.push_back({frame.publication, *shared, frame.rebound, frame.backings.Shared(), frame.backings.Id()});
        }
    }
    frame.incomingWaits.resize(graph.batches.size());
    const auto appendProducerWait = [&](uint32_t batch, compiler::ExecutionTimelinePoint completion) {
        Require(completion.timeline && completion.value, "Invalid frame producer completion");
        const auto consumerQueue = graph.batches.at(batch).queue;
        const auto producerQueue = std::ranges::find(queues,completion.timeline,&compiler::ExecutionTimelinePoint::timeline);
        if (producerQueue != queues.end() && completion.value > producerQueue->value)
            throw std::logic_error("Frame producer wait depends on future graph-queue work: timeline="
                + std::to_string(completion.timeline) + " value=" + std::to_string(completion.value)
                + " queueValue=" + std::to_string(producerQueue->value));
        if (completion.timeline == queues[consumerQueue].timeline) return;
        auto& waits = frame.incomingWaits[batch];
        const auto found = std::ranges::find(waits,completion.timeline,&compiler::ExecutionTimelinePoint::timeline);
        if (found == waits.end()) waits.push_back(completion);
        else found->value = std::max(found->value,completion.value);
    };
    if (!producerWaits.empty()) {
        BT_ZONE_SCOPE("ORG.Persistent.ResolveProducerWaits");
        for (const auto& wait : producerWaits) {
            Require(wait.completion.timeline && wait.completion.value, "Invalid frame producer completion");
            const auto& logical = *frame.publication->logical;
            Require(wait.consumer.index < logical.passSlots.size(), "Frame producer wait has absent consumer");
            const auto& pass = logical.passSlots[wait.consumer.index];
            Require(pass.active && pass.generation == wait.consumer.generation, "Frame producer wait has stale consumer");
            const auto& layout = frame.publication->executable->executionLayout;
            Require(layout && wait.consumer.index < layout->placements.size(), "Frame producer wait has no execution placement");
            const auto placement = layout->placements[wait.consumer.index];
            Require(placement.preparedPass != UINT32_MAX && placement.batch < frame.incomingWaits.size()
                && placement.queue < queues.size(), "Frame producer wait has invalid execution placement");
            appendProducerWait(placement.batch,wait.completion);
        }
    }
    if (!incomingStates.empty()) {
        BT_ZONE_SCOPE("ORG.Persistent.ResolveIncomingStates");
        std::vector<uint32_t> reported; reported.reserve(incomingStates.size());
        for (const auto& report : incomingStates) {
            const auto& binding = frame.publication->bindings.At(report.resource);
            Require(binding.admission && report.backing.valid()
                && report.backing.index == binding.admission->resource.index
                && report.backing.generation == binding.admission->resource.generation, "Incoming state has wrong selected backing");
            const auto& executable = *frame.publication->executable;
            const auto index = executable.resourceIndexBySlot.at(report.resource.index);
            Require(index < frame.backings.size(), "Incoming state has no compiled resource");
            Require(std::ranges::find(reported,index) == reported.end(), "Incoming state repeats a shared physical resource");
            reported.push_back(index);
            Require(report.revision && report.producerCompletion.timeline && report.producerCompletion.value,
                "Incoming state has no producer revision/completion");
            const auto key = (uint64_t{report.backing.generation} << 32) | report.backing.index;
            if (const auto previous = m_sequencer->incomingRevisions.find(key); previous != m_sequencer->incomingRevisions.end()) {
                Require(report.revision >= previous->second.revision, "Incoming producer revision regressed");
                if (report.revision == previous->second.revision) {
                    Require(report.producerCompletion == previous->second.completion, "Incoming revision has inconsistent completion");
                    continue;
                }
                if (report.producerCompletion.timeline == previous->second.completion.timeline)
                    Require(report.producerCompletion.value > previous->second.completion.value,
                        "New incoming revision has no newer producer submission");
            }
            const auto& consumers = executable.incomingBatchesByResource.at(index);
            Require(!consumers.empty(), "Incoming state has no frame consumer");
            const auto stateBatch = executable.incomingStateBatchByResource.at(index);
            Require(stateBatch != UINT32_MAX, "Incoming state has no state consumer");
            frame.incomingEffects.push_back({report.backing,report.revision,report.producerCompletion,stateBatch});
            auto& backing = frame.backings.Mutable()[index];
            backing.regions = report.regions;
            backing.authoritativeIncoming = true;
            for (const auto batch : consumers) appendProducerWait(batch,report.producerCompletion);
        }
    }
    frame.queuePoints.assign(queues.begin(), queues.end());
    frame.ownWaits = frame.incomingWaits;
    // Interned rebound sets (m_reboundSets) are as stable as the publication's own set, so only per-frame rebindings and incoming
    // states keep the frame's plan its own.
    AdmitLedger(frame, !perFrame && incomingStates.empty(), !pending);
    frame.domain = m_domain;
    // A plan (PreparePlan) has no sequence: Commit and Readmit refuse it, Abandon ignores it.
    if (!pending) return frame;
    frame.sequence = m_nextSequence++;
    m_pending.push_back(frame.sequence);
    m_pendingOwners.push_back({frame.sequence, CurrentThreadNumber(), entryOnly,
        std::chrono::steady_clock::now()});
    return frame;
}
std::string SynchronousAdmission::PendingOwners() const {
    std::string text;
    const auto now = std::chrono::steady_clock::now();
    for (const auto& owner : m_pendingOwners) {
        if (!text.empty()) text += "; ";
        text += "pending " + std::to_string(owner.sequence) + " prepared on thread " + std::to_string(owner.thread)
            + (owner.atSubmission ? " at submission" : " for an immediate execution") + " "
            + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now - owner.prepared).count()) + " ms ago";
    }
    return text.empty() ? std::string("no owner recorded") : text;
}
void SynchronousAdmission::ErasePendingOwner(uint64_t sequence) {
    std::erase_if(m_pendingOwners, [sequence](const PendingOwner& owner) { return owner.sequence == sequence; });
}
void SynchronousAdmission::AdmitLedger(FrameAdmission& frame, bool cacheEligible, bool plan) {
    BT_ZONE_SCOPE("ORG.Persistent.AdmitLedger");
    const auto& graph = *frame.publication->executable->graph;
    frame.incomingWaits = frame.ownWaits;
    frame.boundaryAccessWaits.clear();
    const auto invalidated = m_sequencer->aliases.Resolve(graph, frame.backings, frame.queuePoints, frame.incomingWaits);
    frame.aliasActivations = invalidated;
    frame.sharedBarriers.reset();
    frame.prediction.reset();
    frame.stream = 0;
    // An entry-only admission of an executable admitted before: its plan stands while the ledger holds what that one found (a frame
    // repeats). Otherwise planned below and kept as the prediction for the next.
    PredictionSlot* predictionSlot = nullptr;
    // A plan stands only for the activations it was made with: an executable whose transients share memory activates the same
    // backings at every execution, which its prediction then covers.
    const auto sameActivations = [&](const compiler::StatePrediction& a_prediction) {
        return a_prediction.activations.size() == invalidated.size()
            && std::ranges::equal(a_prediction.activations, invalidated, [](rhi::ResourceHandle a, rhi::ResourceHandle b) {
                   return a.index == b.index && a.generation == b.generation; });
    };
    if (frame.entryOnly) {
        const auto& executable = frame.publication->executable;
        if (m_predictions.size() > 256 && !m_predictions.contains(executable.get()))
            std::erase_if(m_predictions, [&](auto& entry) {
                if (!entry.second.executable.expired()) return false;
                ClosePrediction(entry.second);
                return true;
            });
        auto& slot = m_predictions[executable.get()];
        if (slot.executable.lock() != executable || slot.backings != frame.backings.Id() || !slot.prediction) {
            ClosePrediction(slot);
            slot = {executable, frame.backings.Id(), std::make_shared<compiler::StatePrediction>()};
        }
        predictionSlot = &slot;
        // The publication's own backings (none of the frame's): the same accesses to the same backings each time, an access stream.
        if (cacheEligible) {
            if (!slot.stream) slot.stream = m_sequencer->accesses.OpenStream(static_cast<uint32_t>(graph.batches.size()));
            frame.stream = slot.stream;
        }
        // The last plan first, then the earlier ones the slot keeps: a frame whose states alternate (an executable that runs
        // after different work on alternate frames) finds its plan again.
        auto& states = m_sequencer->states;
        if (sameActivations(*slot.prediction) && states.Predicts(*slot.prediction, frame.backings, frame.backings.Id())) {
            frame.sharedBarriers = slot.prediction->plan;
            frame.prediction = slot.prediction;
            frame.predicted = true;
            ++m_predicted;
        } else {
            for (auto& earlier : slot.earlier) {
                if (!sameActivations(*earlier) || !states.Predicts(*earlier, frame.backings, frame.backings.Id())) continue;
                std::swap(earlier, slot.prediction);
                frame.sharedBarriers = slot.prediction->plan;
                frame.prediction = slot.prediction;
                frame.predicted = true;
                ++m_predicted;
                break;
            }
        }
    }
    if (frame.sharedBarriers) {
        // The prediction's plan.
    } else if (predictionSlot) {
        // Planned against the ledger, and kept as the prediction for the next admission of this executable.
        // The last plan is kept among the earlier ones (PredictionSlot::earlier).
        if (predictionSlot->prediction->plan) {
            auto& earlier = predictionSlot->earlier;
            earlier.insert(earlier.begin(), std::move(predictionSlot->prediction));
            if (earlier.size() > PredictionSlot::kEarlier) earlier.pop_back();
            predictionSlot->prediction = std::make_shared<compiler::StatePrediction>();
        }
        auto& prediction = *predictionSlot->prediction;
        prediction.plan = std::make_shared<const compiler::PreparedExecutionBarrierPlan>(m_sequencer->states.Prepare(graph, frame.backings,
            invalidated, true, frame.backings.Validated(), frame.backings.Id(), m_externalHome));
        m_sequencer->states.Capture(prediction, graph, frame.backings, frame.backings.Id());
        prediction.activations = invalidated;
        frame.sharedBarriers = prediction.plan;
        frame.prediction = predictionSlot->prediction;
        ++m_planned;
    } else if (plan && cacheEligible) {
        // An open ticket's body plan: shared by every plan of the same backings (CachedBody).
        BT_ZONE_SCOPE("ORG.Persistent.BodyPlan");
        const auto& executable = frame.publication->executable;
        const auto id = frame.backings.Id();
        const CachedBody* found = nullptr;
        for (const auto& entry : m_bodyCache)
            if (entry.backings == id && entry.externalHome == m_externalHome && entry.executable.lock() == executable) {
                found = &entry;
                break;
            }
        if (found) {
            frame.sharedBarriers = found->plan;
        } else {
            std::erase_if(m_bodyCache, [](const CachedBody& entry) { return entry.executable.expired(); });
            if (m_bodyCache.size() >= 64) m_bodyCache.erase(m_bodyCache.begin());
            auto made = std::make_shared<const compiler::PreparedExecutionBarrierPlan>(m_sequencer->states.Prepare(graph, frame.backings,
                invalidated, false, frame.backings.Validated(), id, m_externalHome));
            m_bodyCache.push_back({executable, id, m_externalHome, made});
            frame.sharedBarriers = std::move(made);
        }
    } else {
        frame.barriers = m_sequencer->states.Prepare(graph, frame.backings, invalidated, frame.entryOnly, frame.backings.Validated(),
            frame.backings.Id(), m_externalHome);
    }
    // The access waits: an access stream's, from its capture while none of the grids it depends on changed (a frame repeats).
    // Otherwise they are resolved in full and captured again.
    const bool predictedWaits = frame.stream && m_sequencer->accesses.PredictedWaits(predictionSlot->access, graph, frame.backings,
        frame.queuePoints, frame.incomingWaits, frame.backings.Id());
    if (!predictedWaits)
        m_sequencer->accesses.AppendIncomingWaits(graph, frame.backings, frame.queuePoints, frame.incomingWaits, frame.backings.Id(),
            frame.stream ? &predictionSlot->access : nullptr);
    // Points already reached (a retired timeline's among them: another graph's, destroyed since) need no wait.
    for (auto& waits : frame.incomingWaits)
        std::erase_if(waits, [&](compiler::ExecutionTimelinePoint point) { return m_sequencer->Reached(point); });
    // The resources a batch off the upload queue uses: what a host may record an upload into on that batch's queue.
    // A function of the compiled graph and the upload queue: found once per prediction slot.
    if (m_uploadQueue != UINT32_MAX
        && std::ranges::any_of(graph.batches, [&](const auto& batch) { return batch.queue != m_uploadQueue; })
        && graph.boundaryAccessesByBatch.size() == graph.batches.size()) {
        std::vector<uint8_t> local;
        auto& selected = predictionSlot ? predictionSlot->offUploadQueue : local;
        if (!predictionSlot || predictionSlot->uploadQueue != m_uploadQueue) {
            selected.clear();
            std::vector<uint8_t> found(frame.backings.size());
            bool any = false;
            for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
                if (graph.batches[batch].queue == m_uploadQueue) continue;
                for (const auto& access : graph.boundaryAccessesByBatch[batch])
                    if (access.resource < found.size()) {
                        found[access.resource] = 1;
                        any = true;
                    }
            }
            if (any) selected = std::move(found);
            if (predictionSlot) predictionSlot->uploadQueue = m_uploadQueue;
        }
        if (!selected.empty()) {
            frame.boundaryAccessWaits.resize(graph.batches.size());
            m_sequencer->accesses.AppendBoundaryAccessWaits(graph, frame.backings, selected, frame.boundaryAccessWaits, frame.backings.Id());
        }
    }
}
void SynchronousAdmission::Readmit(FrameAdmission& frame) {
    BT_ZONE_SCOPE("ORG.Persistent.Readmit");
    std::lock_guard lock(m_sequencer->mutex);
    Require(frame.domain == m_domain && frame.sequence && std::ranges::find(m_pending, frame.sequence) != m_pending.end()
, "Readmission of a stale admission");
    AdmitLedger(frame, false);
}

void SynchronousAdmission::SetExternalHomeStates(bool externalHome) {
    std::lock_guard lock(m_sequencer->mutex);
    Require(m_pending.empty(), "External home states changed during a pending admission");
    if (m_externalHome != externalHome) m_predictions.clear();
    m_externalHome = externalHome;
}
SynchronousAdmission::SynchronousAdmission(size_t frameCapacity,
    std::function<void(std::shared_ptr<const void>)> retireOwnership, std::shared_ptr<ResourceSequencer> sequencer)
    : m_sequencer(sequencer ? std::move(sequencer) : std::make_shared<ResourceSequencer>()), m_capacity(frameCapacity),
      m_retireOwnership(std::move(retireOwnership)) {
    Require(frameCapacity, "Invalid synchronous frame capacity");
    m_retained.reserve(frameCapacity);
    static std::atomic_uint64_t nextDomain{1};
    m_domain = nextDomain.fetch_add(1,std::memory_order_relaxed);
}
SynchronousAdmission::~SynchronousAdmission() {
    std::lock_guard lock(m_sequencer->mutex);
    for (auto& [_, slot] : m_predictions) ClosePrediction(slot);
}
void SynchronousAdmission::ClosePrediction(PredictionSlot& slot) {
    if (slot.stream) m_sequencer->accesses.CloseStream(slot.stream);
    slot.stream = 0;
}
void SynchronousAdmission::Commit(const FrameAdmission& frame, const compiler::GraphExecutionTimeline& receipt,
    uint32_t signaledBatches) {
    // Open admissions commit in the order they were prepared. Closed ones depend on nothing prepared around
    // them, so they commit in the order they were submitted, whatever order they were prepared in (the
    // receipt's signals must still rise on every timeline, below).
    BT_ZONE_SCOPE("ORG.Persistent.Commit");
    std::lock_guard lock(m_sequencer->mutex);
    const auto pending = std::ranges::find(m_pending, frame.sequence);
    Require(frame.domain == m_domain && frame.sequence && pending != m_pending.end()
        && pending == m_pending.begin(), "Stale synchronous admission");
    const auto& graph = *frame.publication->executable->graph;
    Require(receipt.batches.size() == graph.batches.size(), "Invalid admission receipt");
    const auto count = signaledBatches == UINT32_MAX ? static_cast<uint32_t>(graph.batches.size()) : signaledBatches;
    Require(count <= graph.batches.size(), "Invalid partial admission receipt");
    // Checked against the submitted values without copying them; m_submitted changes only once the ledgers have committed.
    auto& rising = m_commitRising;
    rising.clear();
    for (uint32_t i = 0; i < count; ++i) {
        const auto& batch = receipt.batches[i];
        Require(batch.signal.timeline && batch.signal.value, "Admission receipt has no signal");
        Require(batch.signal.timeline == frame.queueTimelines.at(graph.batches[i].queue), "Receipt uses the wrong queue timeline");
        auto found = std::ranges::find(rising, batch.signal.timeline, &std::pair<uint64_t, uint64_t>::first);
        if (found == rising.end()) {
            const auto submitted = m_submitted.find(batch.signal.timeline);
            found = rising.insert(rising.end(), {batch.signal.timeline, submitted == m_submitted.end() ? 0 : submitted->second});
        }
        Require(batch.signal.value > found->second, "Admission signal is not monotonic");
        found->second = batch.signal.value;
    }
    RetainedFrame retained{frame.publication,{}};
    auto appendCompletion = [&](compiler::ExecutionTimelinePoint point) {
        Require(point.timeline && point.value, "Invalid frame completion");
        auto found = std::ranges::find(retained.completions,point.timeline,&compiler::ExecutionTimelinePoint::timeline);
        if (found == retained.completions.end()) retained.completions.push_back(point);
        else found->value = (std::max)(found->value,point.value);
    };
    for (uint32_t i = 0; i < count; ++i) appendCompletion(receipt.batches[i].signal);
    for (const auto point : receipt.tailCompletions) appendCompletion(point);
    for (const auto point : retained.completions) {
        const auto found = std::ranges::find(rising, point.timeline, &std::pair<uint64_t, uint64_t>::first);
        if (found == rising.end()) rising.push_back({point.timeline, point.value});
        else found->second = (std::max)(found->second, point.value);
    }
    // Allocate retention before mutating submission-backed ledgers.
    if (!retained.completions.empty()) m_retained.push_back(std::move(retained));
    const auto& barriers = frame.Barriers();
    m_sequencer->states.CommitBatches(std::span(barriers.batches).first(count), frame.backings, frame.backings.Id(), frame.unmoved);
    for (const auto& effect : frame.incomingEffects) if (effect.firstBatch < count)
        m_sequencer->incomingRevisions.insert_or_assign((uint64_t{effect.resource.generation} << 32) | effect.resource.index,
            ResourceSequencer::IncomingRevision{effect.revision,effect.completion});
    m_sequencer->accesses.Commit(graph, frame.backings, receipt, count, frame.backings.Id(), frame.stream);
    m_sequencer->aliases.Commit(graph, frame.backings, receipt, count, frame.unmoved);
    for (const auto& [timeline, value] : rising) {
        auto& submitted = m_submitted[timeline];
        submitted = (std::max)(submitted, value);
    }
    ErasePendingOwner(frame.sequence);
    m_pending.erase(pending);
    m_sequencer->RetireGone();
}
void SynchronousAdmission::Abandon(const FrameAdmission& frame) {
    if (!frame.sequence) return;  // a plan (PreparePlan), or never prepared
    std::lock_guard lock(m_sequencer->mutex);
    const auto found = std::ranges::find(m_pending, frame.sequence);
    Require(frame.domain == m_domain && frame.sequence && found != m_pending.end(), "Stale synchronous abandonment");
    Require(found == m_pending.begin(), "Out-of-order abandonment of an admission");
    ErasePendingOwner(frame.sequence);
    m_pending.erase(found);
}
void SynchronousAdmission::ExtendSubmitted(compiler::ExecutionTimelinePoint point) {
    Require(point.timeline && point.value, "Invalid submitted extension");
    std::lock_guard lock(m_sequencer->mutex);
    auto& submitted = m_submitted[point.timeline];
    Require(point.value >= submitted, "Submitted extension is not monotonic");
    submitted = point.value;
}
uint64_t SynchronousAdmission::Submitted(uint64_t timeline) const noexcept {
    std::lock_guard lock(m_sequencer->mutex);
    const auto found = m_submitted.find(timeline);
    return found == m_submitted.end() ? 0 : found->second;
}
size_t SynchronousAdmission::RetireCompleted(std::span<const compiler::ExecutionTimelinePoint> completed) {
    std::unique_lock lock(m_sequencer->mutex);
    // Every observation is checked before any is applied, so a bad one changes nothing. There are a few timelines (one per
    // queue), so the duplicate check is a scan.
    for (size_t index = 0; index < completed.size(); ++index) {
        const auto point = completed[index];
        bool duplicate = !point.timeline;
        for (size_t earlier = 0; earlier < index && !duplicate; ++earlier) duplicate = completed[earlier].timeline == point.timeline;
        Require(!duplicate, "Invalid duplicate completion timeline");
        const auto submitted = m_submitted.find(point.timeline);
        Require((submitted != m_submitted.end() && point.value <= submitted->second) || !point.value,
            "Completion exceeds submitted work");
    }
    // Completion only advances, but the sequencer is shared: a graph built later (after a resize, say) can report a timeline
    // it sampled before another graph's newer observation. Keep the furthest.
    for (const auto point : completed) {
        auto& observed = m_sequencer->completed[point.timeline];
        observed = (std::max)(observed, point.value);
    }
    m_sequencer->RetireGone();
    if (m_retained.empty()) return 0;
    std::vector<std::shared_ptr<const SelectedPublication>> retired;
    std::erase_if(m_retained,[&](RetainedFrame& frame) {
        const bool done = std::ranges::all_of(frame.completions,[&](auto point) { return m_sequencer->Reached(point); });
        if (done) retired.push_back(std::move(frame.publication));
        return done;
    });
    lock.unlock();  // nothing is called back under the sequencer's lock
    for (auto& publication : retired) RetireOwnership(m_retireOwnership,publication);
    return retired.size();
}
bool SynchronousAdmission::LowestRetainedCompletions(std::span<const uint64_t> timelines, std::span<uint64_t> lowest) const {
    if (timelines.size() != lowest.size()) return false;
    std::lock_guard lock(m_sequencer->mutex);
    for (const auto& frame : m_retained) {
        if (frame.completions.empty()) return false;
        for (const auto point : frame.completions) {
            const auto found = std::ranges::find(timelines, point.timeline);
            if (found == timelines.end()) return false;
            auto& value = lowest[static_cast<size_t>(found - timelines.begin())];
            value = (std::min)(value, point.value);
        }
    }
    return true;
}
struct PublicationCoordinator::Job {
    explicit Job(GraphEditTransaction value) : transaction(std::move(value)) {}
    explicit Job(StructuralEdit value) : author(std::move(value)) {}
    std::optional<GraphEditTransaction> transaction;
    StructuralEdit author; // Replayable; rebased onto a newer selection when superseded.
    std::atomic_bool cancelled{false}, done{false};
    std::shared_ptr<const SelectedPublication> ready;
    std::string failure;
    PublicationState state = PublicationState::Pending;
    uint32_t rebases = 0;
};
PublicationCoordinator::PublicationCoordinator(GraphProgram& program, std::shared_ptr<runtime::ITaskService> tasks)
    : m_program(program), m_tasks(std::move(tasks)) {
    Require(bool(m_tasks), "Publication coordinator needs a task service");
    m_scope = m_tasks->CreateScope("ORG.Publication.Build");
    Require(bool(m_scope), "Publication coordinator has no task scope");
}
PublicationCoordinator::~PublicationCoordinator() {
    if (m_latest) m_latest->cancelled.store(true,std::memory_order_relaxed);
    m_scope->CancelAndWait();
}
void PublicationCoordinator::Start(const std::shared_ptr<Job>& job) {
    job->ready.reset();
    job->failure.clear();
    job->done.store(false,std::memory_order_release);
    job->state = PublicationState::Pending;
    if (!m_tasks->Submit(m_scope,runtime::TaskPriority::Streaming,"ORG.Publication.Build",[job,&program = m_program] {
        try {
            compiler::CompileWorkspace workspace;
            if (job->author) job->transaction.emplace(program.BeginEdit());
            if (job->author) job->author(*job->transaction);
            job->ready = job->transaction->Build(workspace,job->cancelled);
            if (!job->ready && !job->cancelled.load(std::memory_order_relaxed)) job->failure = "Publication build returned no result";
            if (job->cancelled.load(std::memory_order_relaxed)) job->ready.reset();
        } catch (const std::exception& error) { job->failure = error.what(); }
        job->transaction.reset();
        job->done.store(true,std::memory_order_release);
    })) {
        job->failure = "Publication worker submission rejected";
        job->done.store(true,std::memory_order_release);
    }
}
uint64_t PublicationCoordinator::Submit(GraphEditTransaction transaction) {
    if (m_latest) m_latest->cancelled.store(true,std::memory_order_relaxed);
    auto job = std::make_shared<Job>(std::move(transaction));
    m_latest = job;
    Require(m_nextSequence != UINT64_MAX, "Publication build sequence exhausted");
    const auto sequence = m_nextSequence++;
    Start(job);
    return sequence;
}
uint64_t PublicationCoordinator::Submit(StructuralEdit edit) {
    Require(bool(edit), "Missing structural edit");
    if (m_latest) m_latest->cancelled.store(true,std::memory_order_relaxed);
    auto job = std::make_shared<Job>(std::move(edit));
    m_latest = job;
    Require(m_nextSequence != UINT64_MAX, "Publication build sequence exhausted");
    const auto sequence = m_nextSequence++;
    Start(job);
    return sequence;
}
PublicationState PublicationCoordinator::Pump() {
    if (!m_latest) return PublicationState::Selected;
    auto& job = *m_latest;
    if (!job.done.load(std::memory_order_acquire)) return PublicationState::Pending;
    if (job.state != PublicationState::Pending && job.state != PublicationState::Ready) return job.state;
    if (!job.failure.empty()) return job.state = PublicationState::Failed;
    if (!job.ready || job.cancelled.load(std::memory_order_relaxed)) return job.state = PublicationState::Superseded;
    job.state = PublicationState::Ready;
    if (m_program.Install(job.ready)) return job.state = PublicationState::Selected;
    // A binding edit installed meanwhile. Replayable edits rebase instead of
    // being lost; bounded so a producer publishing every frame cannot starve it.
    constexpr uint32_t maximumRebases = 16;
    if (job.author && job.rebases < maximumRebases) {
        ++job.rebases; ++m_rebases;
        basic_telemetry::AddCounter("ORG.Persistent.StructuralRebases");
        Start(m_latest);
        return PublicationState::Pending;
    }
    return job.state = PublicationState::Superseded;
}
PublicationState PublicationCoordinator::State() const {
    if (!m_latest) return PublicationState::Selected;
    const auto& job = *m_latest;
    if (!job.done.load(std::memory_order_acquire)) return PublicationState::Pending;
    if (job.state != PublicationState::Pending) return job.state;
    if (!job.failure.empty()) return PublicationState::Failed;
    if (!job.ready || job.cancelled.load(std::memory_order_relaxed)) return PublicationState::Superseded;
    return PublicationState::Ready;
}
std::string PublicationCoordinator::Failure() const {
    if (!m_latest || !m_latest->done.load(std::memory_order_acquire)) return {};
    return m_latest->failure;
}
} // namespace org::persistent

namespace org {
RecordingContext::RecordingContext(rhi::CommandList commands,
    std::shared_ptr<const persistent::SelectedPublication> publication, PersistentTag)
    : m_persistentPublication(std::move(publication)), m_commands(commands) {
    if (!m_commands || !m_persistentPublication) throw std::invalid_argument("Incomplete persistent recording context");
}
RecordingContext RecordingContext::FromPersistentBindings(rhi::CommandList commands,
    std::shared_ptr<const persistent::SelectedPublication> publication) {
    return RecordingContext(commands,std::move(publication),PersistentTag{});
}
RecordingContext RecordingContext::WithPersistentBindings(
    std::shared_ptr<const persistent::SelectedPublication> publication) const {
    if (!publication) throw std::invalid_argument("Missing persistent recording publication");
    auto scoped = *this;
    scoped.m_persistentPublication = std::move(publication);
    return scoped;
}
rhi::Resource RecordingContext::Resolve(persistent::BindingToken token) const {
    if (!m_persistentPublication) throw std::logic_error("Persistent token requires selected recording bindings");
    return m_persistentPublication->ResolveNative(token);
}
rhi::DescriptorSlot RecordingContext::Resolve(persistent::ViewToken token) const {
    if (!m_persistentPublication) throw std::logic_error("Persistent view requires selected recording bindings");
    return m_persistentPublication->Resolve(token);
}
} // namespace org
