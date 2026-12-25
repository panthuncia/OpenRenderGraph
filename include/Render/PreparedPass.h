#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <variant>
#include <vector>
#include <string>
#include <rhi.h>
#include "OpenRenderGraph/GpuLedger.h"
#include "RenderPasses/Base/PassReturn.h"
#include "Render/ExternalBindings.h"
#include "Render/PipelineState.h"
#include "Render/QueueKind.h"
#include "Render/BindlessResourceViews.h"
#include "Render/ResourceUseDeclaration.h"
#include "Render/PreparedInvocationArena.h"
#include "Render/PublicationBindingBundle.h"
#include "Render/RecordingTags.h"
#include "Render/RunRef.h"
#include "Render/RenderGraph/CompileTelemetry.h"
#include "Resources/ResourceIdentifier.h"

namespace org {
namespace persistent { class SelectedPublication; class BindingToken; class ViewToken; }

struct IHostExecutionData;
struct SubmissionContext { uint64_t submissionID = 0; };
struct CompletionContext { uint64_t submissionID = 0; };
enum class AbandonReason : uint8_t { Shutdown, GenerationInvalidated, PreparationFailed, AdmissionFailed };
struct PreparedResourceReference { uint32_t slot = 0; };

class PreparedLifecycleEffect {
public:
    virtual ~PreparedLifecycleEffect() = default;
    virtual void Submitted(SubmissionContext) const {}
    virtual void Completed(CompletionContext) const {}
    virtual void Abandoned(AbandonReason) const {}
    virtual std::span<const ExternalTimelinePoint> SignalsAfterCompletion() const { return {}; }
};

// Reusable lifecycle adapter for framework-owned reservations. The callbacks
// receive the retained state, so they cannot accidentally depend on a pass
// object. Pass helpers can expose a domain-specific Reserve(...) operation
// without adding lifecycle fields or hooks to author FrameData.
template<class State>
class PreparedOwnedLifecycle final : public PreparedLifecycleEffect {
public:
    using SubmittedFn = void (*)(State&, SubmissionContext);
    using CompletedFn = void (*)(State&, CompletionContext);
    using AbandonedFn = void (*)(State&, AbandonReason);

    PreparedOwnedLifecycle(std::shared_ptr<State> state, SubmittedFn submitted,
        CompletedFn completed = nullptr, AbandonedFn abandoned = nullptr)
        : m_state(std::move(state)), m_submitted(submitted),
          m_completed(completed), m_abandoned(abandoned) {
        if (!m_state) throw std::invalid_argument("Cannot reserve empty lifecycle state");
    }
    void Submitted(SubmissionContext context) const override {
        if (m_submitted) m_submitted(*m_state, context);
    }
    void Completed(CompletionContext context) const override {
        if (m_completed) m_completed(*m_state, context);
    }
    void Abandoned(AbandonReason reason) const override {
        if (m_abandoned) m_abandoned(*m_state, reason);
    }
private:
    std::shared_ptr<State> m_state;
    SubmittedFn m_submitted;
    CompletedFn m_completed;
    AbandonedFn m_abandoned;
};

// What a packet keeps alive and commits with its lifecycle:
// - ownership of what its recording names (Retain),
// - framework reservations (Reserve).
class PreparedDependencySnapshot {
public:
    bool HasLifecycleEffects() const noexcept { return !m_effects.empty(); }
    PreparedDependencySnapshot(std::vector<std::shared_ptr<const void>> owners,
        std::vector<std::shared_ptr<const PreparedLifecycleEffect>> effects)
        : m_owners(std::move(owners)), m_effects(std::move(effects)) {
        for (const auto& effect : m_effects) {
            const auto signals = effect->SignalsAfterCompletion();
            m_signals.insert(m_signals.end(), signals.begin(), signals.end());
        }
    }
    const std::vector<ExternalTimelinePoint>& SignalsAfterCompletion() const { return m_signals; }
    bool empty() const noexcept { return m_owners.empty() && m_effects.empty(); }
    void Submitted(SubmissionContext context) const {
        for (const auto& effect : m_effects) effect->Submitted(context);
    }
    void Completed(CompletionContext context) const {
        for (const auto& effect : m_effects) effect->Completed(context);
    }
    void Abandoned(AbandonReason reason) const {
        for (const auto& effect : m_effects) effect->Abandoned(reason);
    }
private:
    std::vector<std::shared_ptr<const void>> m_owners;
    std::vector<std::shared_ptr<const PreparedLifecycleEffect>> m_effects;
    std::vector<ExternalTimelinePoint> m_signals;
};

class PreparedDependencyCollector {
public:
    template<class T>
    void Retain(std::shared_ptr<T> owner) {
        if (!owner) throw std::invalid_argument("Cannot retain an empty prepared owner");
        m_owners.push_back(std::move(owner));
    }
    template<class T>
    void RetainValue(T owner) {
        m_owners.push_back(std::make_shared<const T>(std::move(owner)));
    }
    void Reserve(std::shared_ptr<const PreparedLifecycleEffect> effect) {
        if (!effect) throw std::invalid_argument("Cannot retain an empty prepared lifecycle effect");
        m_effects.push_back(std::move(effect));
    }
    std::shared_ptr<const PreparedDependencySnapshot> Freeze() && {
        if (m_owners.empty() && m_effects.empty()) return {};
        return std::make_shared<const PreparedDependencySnapshot>(std::move(m_owners), std::move(m_effects));
    }
private:
    std::vector<std::shared_ptr<const void>> m_owners;
    std::vector<std::shared_ptr<const PreparedLifecycleEffect>> m_effects;
};

// Constructed by preparation from the pass's declared permissions. These are
// concrete version owners, not shared pointers to mutable resource wrappers.
class FrozenExecutionBindings {
public:
    enum class OwnershipPolicy : uint8_t { Owned, Borrowed };
    struct ResourceBinding {
        rhi::Resource resource;
        std::shared_ptr<const void> owner;
        std::shared_ptr<const BindlessResourceViews> views;
        std::shared_ptr<const void> descriptorOwner;
        // The frame's publication root owns this exact generation. Keep a
        // non-owning lookup here so recipe capture never searches the catalog.
        const ResourceBindingSnapshot* publicationBinding = nullptr;
    };
    struct DescriptorBinding { rhi::DescriptorSlot descriptor; std::shared_ptr<const void> owner; };
    FrozenExecutionBindings(std::vector<ResourceBinding> resources,
        std::vector<DescriptorBinding> descriptors = {},
        OwnershipPolicy policy = OwnershipPolicy::Owned,
        std::shared_ptr<const PublicationBindingBundle> publicationRoot = {})
        : m_resources(std::move(resources)), m_descriptors(std::move(descriptors)), m_publicationRoot(std::move(publicationRoot)) {
        for (const auto& binding : m_resources)
            if (!binding.resource.GetHandle().valid()
                || (binding.publicationBinding && (!m_publicationRoot
                    || binding.publicationBinding->resource.GetHandle().index != binding.resource.GetHandle().index
                    || binding.publicationBinding->resource.GetHandle().generation != binding.resource.GetHandle().generation
                    || binding.publicationBinding->views != binding.views))
                || (policy == OwnershipPolicy::Owned && !binding.owner && !m_publicationRoot))
                throw std::invalid_argument("Unowned recording resource");
        for (const auto& binding : m_descriptors)
            if (policy == OwnershipPolicy::Owned && !binding.owner)
                throw std::invalid_argument("Unowned recording descriptor");
    }
    // Persistent publications may leave slots unbound (reserved capacity,
    // late-bound imports). Entries with an invalid handle are permitted here and
    // reject resolution, so a pass touching an unbound slot fails at preparation.
    static std::shared_ptr<const FrozenExecutionBindings> Sparse(std::vector<ResourceBinding> resources) {
        auto result = std::make_shared<FrozenExecutionBindings>(std::vector<ResourceBinding>{});
        for (const auto& binding : resources)
            if (binding.resource.GetHandle().valid() && !binding.owner)
                throw std::invalid_argument("Unowned sparse recording resource");
        result->m_resources = std::move(resources);
        return result;
    }
    // One preparation's bindings: `base`, with `overrides` in place of the base's bindings at those slots. The overrides are
    // the frame-bound slots, such as a versioned resource's version for this preparation. Nothing of the base is copied.
    static std::shared_ptr<const FrozenExecutionBindings> Overlay(std::shared_ptr<const FrozenExecutionBindings> base,
        std::vector<std::pair<uint32_t, ResourceBinding>> overrides) {
        if (!base) throw std::invalid_argument("An overlay needs base bindings");
        if (overrides.empty()) return base;
        std::sort(overrides.begin(), overrides.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < overrides.size(); ++i) {
            const auto& [slot, binding] = overrides[i];
            if (slot >= base->Size() || (i && overrides[i - 1].first == slot)) throw std::invalid_argument("Invalid overlay slot");
            if (binding.resource.GetHandle().valid() && !binding.owner) throw std::invalid_argument("Unowned overlay resource");
        }
        auto result = std::make_shared<FrozenExecutionBindings>(std::vector<ResourceBinding>{});
        result->m_descriptors = base->m_descriptors;
        result->m_publicationRoot = base->m_publicationRoot;
        result->m_overrides = std::move(overrides);
        result->m_base = std::move(base);
        return result;
    }
    // The binding at `slot`.
    const ResourceBinding& Binding(uint32_t slot) const {
        if (!m_base) return m_resources.at(slot);
        const auto found = std::lower_bound(m_overrides.begin(), m_overrides.end(), slot,
            [](const auto& entry, uint32_t key) { return entry.first < key; });
        return found != m_overrides.end() && found->first == slot ? found->second : m_base->Binding(slot);
    }
    // How many slots there are.
    uint32_t Size() const noexcept { return m_base ? m_base->Size() : static_cast<uint32_t>(m_resources.size()); }
    rhi::Resource Resolve(PreparedResourceReference ref) const {
        const auto& resource = Binding(ref.slot).resource;
        if (!resource.GetHandle().valid()) throw std::logic_error("Recording resolved an unbound persistent slot");
        return resource;
    }
    // Reverse lookup by native handle.
    std::optional<PreparedResourceReference> FindByHandle(rhi::ResourceHandle handle) const {
        for (uint32_t slot = 0; slot < Size(); ++slot) {
            const auto candidate = Binding(slot).resource.GetHandle();
            if (candidate.index == handle.index && candidate.generation == handle.generation) return PreparedResourceReference{slot};
        }
        return std::nullopt;
    }
    std::shared_ptr<const void> Owner(PreparedResourceReference ref) const {
        const auto& binding = Binding(ref.slot);
        if (binding.publicationBinding)
            return binding.publicationBinding->recordingOwner
                ? binding.publicationBinding->recordingOwner : binding.publicationBinding->allocationOwner;
        if (!binding.owner && m_publicationRoot)
            if (const auto* version = m_publicationRoot->FindNative(binding.resource.GetHandle(), binding.views.get()))
                return (*version)->recordingOwner ? (*version)->recordingOwner : (*version)->allocationOwner;
        return binding.descriptorOwner ? binding.descriptorOwner : binding.owner ? binding.owner : m_publicationRoot;
    }
    const BindlessResourceViews& Views(PreparedResourceReference ref) const {
        const auto& views = Binding(ref.slot).views;
        if (!views) throw std::out_of_range("Resource has no captured bindless views");
        return *views;
    }
    // The flat binding list. An overlay has none: read Binding(slot) instead.
    const std::vector<ResourceBinding>& Resources() const {
        if (m_base) throw std::logic_error("Overlay bindings have no flat list");
        return m_resources;
    }
    const std::vector<DescriptorBinding>& Descriptors() const { return m_descriptors; }
    const std::shared_ptr<const PublicationBindingBundle>& PublicationRoot() const noexcept { return m_publicationRoot; }
private:
    std::vector<ResourceBinding> m_resources;
    std::vector<DescriptorBinding> m_descriptors;
    std::shared_ptr<const PublicationBindingBundle> m_publicationRoot;
    // An overlay's (Overlay): the bindings it overrides, and its own bindings by slot, sorted.
    std::shared_ptr<const FrozenExecutionBindings> m_base;
    std::vector<std::pair<uint32_t, ResourceBinding>> m_overrides;
};

// A view declared through a resolver group: its slot, and the resource it is a view of (rhi::MemoryObjectId, 0 when not known), which the
// memory ledger compares with what the slot names.
struct ResolvedGroupView {
    rhi::DescriptorSlot slot{};
    uint64_t object = 0;
};

struct FramePreparationContext {
    std::shared_ptr<const ResourceUseLayout> resourceUses;
    // The declaration to prepare against. In a persistent graph, this is the declaration the selected executable was
    // built from. A pending structural build's relowering takes effect only when that build installs.
    // When unset, the pass's latest declaration is used.
    std::shared_ptr<const ResourceUseLayout> preparedResourceUses;
    std::shared_ptr<const void> preparedBindings;
    std::function<rhi::DescriptorSlot(uint32_t, uint32_t)> resolveDeclaredView;
    std::function<rhi::Resource(uint32_t)> resolveDeclaredResource;
    // Returns the view of a resolver group's first bound member this frame. The group is a
    // ResourceUseLayout::resolverViews ordinal. Returns an invalid slot when the group has no bound member.
    std::function<ResolvedGroupView(uint32_t resolverGroup, BindlessViewRequest)> resolveResolverView;
    std::shared_ptr<PreparedInvocationArena> invocationArena;
    std::function<void(std::shared_ptr<const void>)> retireOwnership;
    rhi::Device device; // Host-owned device; valid through frame retirement.
    // The device the pass runs on. Recording binds its builds of pipelines and command signatures.
    BackendInstanceId backendInstance = BackendInstanceId::Primary;
    // The ring slot this execution prepares into. Not a count: use executionIndex for that.
    uint32_t frameIndex = 0;
    // Stable CPU frame-data slot retained by this prepared request. The
    // swapchain image and execution slot are intentionally late-bound.
    uint32_t preparationSlot = 0;
    // The graph's count of its executions, from 1; this one's. ExecutionHandle::Index of the execution it prepares.
    uint64_t executionIndex = 0;
    uint64_t frameNumber = 0; // The same value, under its old name.
    float deltaTime = 0;
    std::shared_ptr<const FrozenExecutionBindings> bindings;
    // Valid only for the duration of PrepareFrame. Implementations copy the
    // values they need into PreparedPass data; retaining this pointer is a
    // contract violation.
    const IHostExecutionData* preparationData = nullptr;
    // Current admission-frame data. preparationData remains the retained
    // Update snapshot expected by existing pass preparation implementations.
    const IHostExecutionData* admissionData = nullptr;
    // Preparation-only access. Providers must contain owned/value snapshots,
    // not legacy RenderContext wrappers with mutable manager pointers.
    std::shared_ptr<const IHostExecutionData> frameData;
    // Installed by TypedRenderGraphPass for this one packet. It holds the ownership the packet keeps (Retain) and the
    // lifecycle reservations the packet commits (Reserve).
    std::shared_ptr<PreparedDependencyCollector> dependencyCollector;
    // Per-pass permission map assembled from that pass's declarations. This
    // lets preparation capture a stable binding slot without retaining a
    // Resource wrapper or knowing anything about graph indices.
    struct ResourceSlots : std::vector<std::pair<uint64_t, uint32_t>> {
        using std::vector<std::pair<uint64_t, uint32_t>>::vector;
        bool sorted = false;
        const_iterator Find(uint64_t id) const {
            if (!sorted) return std::find_if(begin(), end(),
                [id](const auto& entry) { return entry.first == id; });
            const auto found = std::lower_bound(begin(), end(), id,
                [](const auto& entry, uint64_t key) { return entry.first < key; });
            return found != end() && found->first == id ? found : end();
        }
    };
    std::shared_ptr<const ResourceSlots> resourceSlots;
    PreparedResourceReference CaptureResource(uint64_t globalResourceID) const {
        if (!resourceSlots) throw std::logic_error("Resource capture is unavailable outside owned preparation");
        const auto found = resourceSlots->Find(globalResourceID);
        if (found == resourceSlots->end()) {
            std::string message = "Pass attempted to capture undeclared resource "
                + std::to_string(globalResourceID) + "; declared IDs:";
            size_t reported = 0;
            for (const auto& [id, slot] : *resourceSlots) {
                (void)slot;
                if (reported++ == 8) {
                    message += " ...";
                    break;
                }
                message += " " + std::to_string(id);
            }
            throw std::invalid_argument(std::move(message));
        }
        return {found->second};
    }

    PreparedResourceReference CaptureResource(ResourceBindingToken binding) const {
        if (resourceSlots) {
            const auto registry = resourceSlots->Find(binding.registryResourceID);
            if (registry != resourceSlots->end()) {
                return {registry->second};
            }
            const auto global = resourceSlots->Find(binding.globalResourceID);
            if (global != resourceSlots->end()) {
                return {global->second};
            }
        }
        return CaptureResource(binding.registryResourceID);
    }

    const ResourceUseDeclaration& DeclaredUse(const DeclaredViewToken& token) const {
        if (!resourceUses || token.layout != resourceUses || token.use >= resourceUses->uses.size())
            throw std::invalid_argument("Foreign or stale declared view token");
        const auto& use = resourceUses->uses[token.use];
        if (token.view >= use.requiredViews.size()) throw std::invalid_argument("Invalid declared view ordinal");
        return use;
    }
    rhi::DescriptorSlot Resolve(const DeclaredViewToken& token) const {
        const auto& use = DeclaredUse(token);
        if (resolveDeclaredView) {
            (void)bindings->Views(DeclaredReference(token));
            return resolveDeclaredView(token.use, token.view);
        }
        if (!bindings) throw std::logic_error("Frozen resource bindings are unavailable during preparation");
        const auto request = use.requiredViews[token.view];
        try {
            return bindings->Views(CaptureResource(use.binding)).Resolve(request);
        } catch (const std::exception& error) {
            throw std::out_of_range(std::string(error.what()) + "; resource="
                + std::to_string(use.binding.globalResourceID) + "/" + std::to_string(use.binding.registryResourceID)
                + " kind=" + std::to_string(static_cast<uint32_t>(request.kind))
                + " variant=" + std::to_string(request.variant)
                + " mip=" + std::to_string(request.mip) + " slice=" + std::to_string(request.slice));
        }
    }
    PreparedResourceReference DeclaredReference(const DeclaredViewToken& token) const {
        const auto& use = DeclaredUse(token);
        if (!resolveDeclaredResource) return CaptureResource(use.binding);
        const auto resource = resolveDeclaredResource(token.use);
        const auto reference = bindings->FindByHandle(resource.GetHandle());
        if (!reference) throw std::invalid_argument("Declared view backing is absent from frozen pass bindings");
        return *reference;
    }
    // Every declared view of the pass, resolved once against this frame's bindings. They are in
    // ResourceUseLayout::FlatView order. RecordingContext::Index reads from here. A view that cannot be resolved is left
    // invalid, and fails when a recording asks for it.
    std::vector<rhi::DescriptorSlot> ResolveDeclaredViewTable() const {
        std::vector<rhi::DescriptorSlot> table;
        if (!resourceUses) return table;
        table.reserve(resourceUses->ViewCount());
        for (uint32_t use = 0; use < resourceUses->uses.size(); ++use)
            for (uint32_t view = 0; view < resourceUses->uses[use].requiredViews.size(); ++view) {
                rhi::DescriptorSlot slot{};
                try {
                    slot = resolveDeclaredView ? resolveDeclaredView(use, view) : Resolve(DeclaredViewToken{resourceUses, use, view});
                } catch (const std::exception&) { basic_telemetry::AddCounter("ORG.Execution.UnresolvedDeclaredViews"); }
                table.push_back(slot);
            }
        return table;
    }
    // The views of the pass's names that were declared through a resolver group, parallel to
    // ResourceUseLayout::namedViews. An entry is invalid for the other names, and for a group without a bound member.
    std::vector<ResolvedGroupView> ResolveNamedGroupViews() const {
        std::vector<ResolvedGroupView> views;
        if (!resourceUses || !resolveResolverView) return views;
        views.resize(resourceUses->namedViews.size());
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& named = resourceUses->namedViews[i];
            if (named.resolverGroup == UINT32_MAX) continue;
            try { views[i] = resolveResolverView(named.resolverGroup, named.request); }
            catch (const std::exception&) { basic_telemetry::AddCounter("ORG.Execution.UnresolvedDeclaredViews"); }
        }
        return views;
    }

    const rhi::ResourceDesc& Describe(ResourceBindingToken binding) const {
        if (!bindings) throw std::logic_error("Frozen resource bindings are unavailable during preparation");
        return bindings->Views(CaptureResource(binding)).description;
    }
    const rhi::ResourceDesc& Describe(const DeclaredViewToken& token) const {
        if (!bindings) throw std::logic_error("Frozen resource bindings are unavailable during preparation");
        return bindings->Views(DeclaredReference(token)).description;
    }

    rhi::ClearValue ClearValue(ResourceBindingToken binding) const {
        if (!bindings) throw std::logic_error("Frozen resource bindings are unavailable during preparation");
        const auto& views = bindings->Views(CaptureResource(binding));
        if (!views.hasClear) throw std::out_of_range("Resource has no captured clear value");
        return views.clear;
    }


    rhi::Resource ResolveCapturedResource(PreparedResourceReference reference) const {
        if (!bindings) throw std::logic_error("Frozen resource bindings are unavailable during preparation");
        return bindings->Resolve(reference);
    }

    template<class T>
    void Retain(std::shared_ptr<T> owner) const {
        if (!dependencyCollector) throw std::logic_error("Ownership capture is unavailable outside typed preparation");
        dependencyCollector->Retain(std::move(owner));
    }

    template<class T>
    void RetainValue(T owner) const {
        if (!dependencyCollector) throw std::logic_error("Ownership capture is unavailable outside typed preparation");
        dependencyCollector->RetainValue(std::move(owner));
    }

    // Framework helpers use this for reservations whose commit/abandonment is
    // coupled to the packet lifecycle. Ordinary pass data does not carry or
    // forward these effects itself.
    void Reserve(std::shared_ptr<const PreparedLifecycleEffect> effect) const {
        if (!dependencyCollector) throw std::logic_error("Lifecycle reservation is unavailable outside typed preparation");
        dependencyCollector->Reserve(std::move(effect));
    }

    template<class State>
    void Reserve(std::shared_ptr<State> state,
        typename PreparedOwnedLifecycle<State>::SubmittedFn submitted,
        typename PreparedOwnedLifecycle<State>::CompletedFn completed = nullptr,
        typename PreparedOwnedLifecycle<State>::AbandonedFn abandoned = nullptr) const {
        Reserve(std::make_shared<const PreparedOwnedLifecycle<State>>(
            std::move(state), submitted, completed, abandoned));
    }

};

// Ownership of the objects one recording's commands name: the pipelines it bound, and the command signatures and
// work graphs it used. It is kept until the recording's GPU work retires, including every resubmission of a kept
// recording. A late batch recorded again releases it first, inline or in a host's stream, since it runs on a copy whose
// last submission is done (see Release).
class RecordingRetention {
public:
    void Retain(std::shared_ptr<const void> owner) {
        if (!owner) throw std::invalid_argument("Cannot retain an empty recording owner");
        std::lock_guard lock(m_mutex);
        for (const auto& existing : m_owners) if (existing == owner) return;
        m_owners.push_back(std::move(owner));
    }
    // Lets go of everything retained so far. Only for a list whose every submission is done and that is about to be
    // recorded again: the new recording retains what its commands name. Without this, a late batch recorded every frame
    // kept each frame's owners (staging buffers, frame data) until the batch itself went away.
    void Release() {
        std::vector<std::shared_ptr<const void>> released;
        {
            std::lock_guard lock(m_mutex);
            released.swap(m_owners);
        }
    }
private:
    std::mutex m_mutex;
    std::vector<std::shared_ptr<const void>> m_owners;
};

// A pass's declarations as its recording sees them: the declared-view layout and the views the frame
// resolved for it.
struct DeclaredRecordingScope {
    std::shared_ptr<const ResourceUseLayout> layout;
    std::vector<rhi::DescriptorSlot> views;  // ResourceUseLayout::FlatView order
    std::vector<ResolvedGroupView> namedGroupViews;  // parallel to ResourceUseLayout::namedViews
    BackendInstanceId backendInstance = BackendInstanceId::Primary;
};

// Options for RecordingContext::Bind*Pipeline. absentPrefixes lists ResourceDescriptorIndex name prefixes that may be
// undeclared. Their slots read UINT32_MAX.
struct PipelineBindOptions { std::span<const std::string_view> absentPrefixes{}; };

// Passes that skip a run together. A host asks the group once, and when it answers true, every pass that names it skips that run
// without being asked (PreparedRhiExecutionBatch::AskSkips). Skips may read only the run, as SkipsAtExecution does. Its true must
// be exact: each member's own SkipsAtExecution would answer true. False asks each member. A typed pass names its group with a
// static SkipGroup(const Frame&). Members of a group are best kept next to each other in their batch: a host asks the group once
// per run of consecutive members.
class PassSkipGroup {
public:
    virtual ~PassSkipGroup() = default;
    virtual bool Skips(const RunRef& run) const = 0;
};

class RecordingContext {
public:
    static RecordingContext FromPersistentBindings(rhi::CommandList commands,
        std::shared_ptr<const persistent::SelectedPublication> publication);
    RecordingContext WithPersistentBindings(std::shared_ptr<const persistent::SelectedPublication> publication) const;
    const persistent::SelectedPublication* PersistentPublication() const noexcept { return m_persistentPublication.get(); }
    // The run being recorded (GraphHost's run lease, or a published copy's run). A recording may depend on it, because a
    // LatchBlock region and a run's CPU payload are per run. It must not depend on anything else about the frame.
    const RunRef& Run() const noexcept { return m_run; }
    void SetRun(const RunRef& run) noexcept { m_run = run; }
    // The recording's graph's tag under key (RenderGraph::SetRecordingTag), null without one. The recording holds it.
    const void* Tag(const RecordingTagKey& key) const noexcept { return m_tags ? m_tags->Find(key) : nullptr; }
    void SetTags(std::shared_ptr<const RecordingTags> tags) noexcept { m_tags = std::move(tags); }
    // A context to ask passes whether they skip a run (PreparedPass::SkipsAtExecution) before their list is begun. It has the
    // run and nothing else: a SkipsAtExecution may read only Run().
    static RecordingContext ForSkipQuestions(const RunRef& run) {
        RecordingContext context{SkipQuestionsTag{}};
        context.m_run = run;
        return context;
    }
    rhi::Resource Resolve(persistent::BindingToken token) const;
    rhi::DescriptorSlot Resolve(persistent::ViewToken token) const;
    RecordingContext(rhi::CommandList commands, std::shared_ptr<const FrozenExecutionBindings> bindings,
        std::shared_ptr<const std::vector<ExternalDescriptorBindingValue>> externalBindings = {})
        : m_commands(commands), m_bindings(std::move(bindings)), m_externalBindings(std::move(externalBindings)) {
        if (!m_commands || !m_bindings) throw std::invalid_argument("Incomplete recording context");
    }
    rhi::CommandList& Commands() { return m_commands; }
    rhi::Resource Resolve(PreparedResourceReference ref) const {
        if (!m_bindings) throw std::logic_error("Legacy reference requires frozen recording bindings");
        return m_bindings->Resolve(ref);
    }
    // The frame's backing of a declared resource.
    rhi::Resource Resolve(ResourceBindingToken token) const;
    rhi::Resource Resolve(const DeclaredViewToken& token) const { return Resolve(token.Resource()); }
    // The frame's descriptor of a declared view, and its bindless index.
    rhi::DescriptorSlot View(const DeclaredViewToken& token) const;
    uint32_t Index(const DeclaredViewToken& token) const { return View(token).index; }
    // Any bindless view of a declared resource. This is for a pass that moves the resource between access kinds with its
    // own barriers. For example, the pass declares it for unordered access, then reads it through its shader-resource
    // view after an in-pass barrier.
    rhi::DescriptorSlot View(ResourceBindingToken resource, BindlessViewRequest request) const;
    uint32_t Index(ResourceBindingToken resource, BindlessViewRequest request) const { return View(resource, request).index; }
    rhi::DescriptorSlot Resolve(ExternalBindingKey key) const {
        if (!m_externalBindings) throw std::out_of_range("Missing external binding table");
        for (const auto& binding : *m_externalBindings)
            if (binding.key == key && binding.descriptor.heap.valid()) return binding.descriptor;
        throw std::out_of_range("Missing external descriptor binding");
    }

    // Keeps `owner` alive until this recording's GPU work retires.
    void Retain(std::shared_ptr<const void> owner);

    // Binds the payload's pipeline and its layout. The recording retains the payload. Then fills the pipeline's
    // ResourceDescriptorIndex slots from the pass's declarations, by resource name. A slot whose name the pass did not
    // declare gets UINT32_MAX when:
    // - the slot is optional,
    // - it belongs to a feature domain that the pass names no resource of,
    // - or its name starts with one of `absentPrefixes`.
    // Otherwise binding throws.
    using BindOptions = PipelineBindOptions;
    void BindComputePipeline(std::shared_ptr<const PipelineStatePayload> payload, BindOptions options = {});
    void BindGraphicsPipeline(std::shared_ptr<const PipelineStatePayload> payload, BindOptions options = {});
    // A DXR state object and its global layout. PushConstants then reach the ray stages. A shader table only works with the
    // state object it was built from, so a pass with a table binds the table's payload.
    void BindRayTracingPipeline(std::shared_ptr<const PipelineStatePayload> payload, BindOptions options = {});
    // A bare pipeline: no descriptor slots.
    void BindComputePipeline(std::shared_ptr<const rhi::PipelinePtr> pipeline, rhi::PipelineLayoutHandle layout);
    void BindGraphicsPipeline(std::shared_ptr<const rhi::PipelinePtr> pipeline, rhi::PipelineLayoutHandle layout);
    // Root constants for the stages of the last bound pipeline.
    void PushConstants(uint32_t rootParameter, std::span<const uint32_t> values, uint32_t destinationOffset = 0);
    // The indices that a pipeline's ResourceDescriptorIndex slots resolve to. This is what binding the pipeline pushes.
    std::vector<uint32_t> DescriptorSlotIndices(const PipelineStatePayload& payload, BindOptions options = {}) const;

    // Buffer barriers on declared resources, as one batch. The defaults are for compute dispatches: around ray dispatches,
    // pass rhi::ResourceSyncState::Raytracing, because COMPUTE_SHADING doesn't cover DispatchRays.
    void BufferBarriers(std::initializer_list<ResourceBindingToken> buffers,
        rhi::ResourceAccessType beforeAccess, rhi::ResourceAccessType afterAccess,
        rhi::ResourceSyncState beforeSync = rhi::ResourceSyncState::ComputeShading,
        rhi::ResourceSyncState afterSync = rhi::ResourceSyncState::ComputeShading);
    // A full unordered-access barrier between dispatches of the bound kind: ray dispatches after BindRayTracingPipeline,
    // otherwise compute dispatches.
    void UavBarrier();
    // The same barrier between work of different kinds, such as a compute step whose output rays read.
    void UavBarrier(rhi::ResourceSyncState beforeSync, rhi::ResourceSyncState afterSync);
    // Launches rays from dispatch arguments in a declared buffer. Declare it with IndirectArguments. `tables` is
    // CLodRtShaderTable::IndirectDesc or equivalent; the bound pipeline must be the state object those tables came from.
    void TraceRaysIndirect(rhi::RayTracingDispatchIndirectDesc tables, ResourceBindingToken arguments, uint64_t argumentOffset = 0);
    void ExecuteIndirect(const std::shared_ptr<const rhi::CommandSignaturePtr>& signature,
        ResourceBindingToken arguments, uint64_t argumentOffset = 0, uint32_t maxCommandCount = 1,
        std::optional<ResourceBindingToken> count = std::nullopt, uint64_t countOffset = 0);
    void SetWorkGraph(const std::shared_ptr<const rhi::WorkGraphPtr>& workGraph, ResourceBindingToken backing,
        bool initializeBacking);

    // The framework creates a pass-local copy of the recording context. Its
    // permissions and concrete allocation table travel with the prepared frame;
    // declaration tokens never consult the current graph or a resource wrapper.
    RecordingContext WithDeclaredResources(
        std::shared_ptr<const FrozenExecutionBindings> bindings,
        std::shared_ptr<const FramePreparationContext::ResourceSlots> slots,
        std::shared_ptr<const DeclaredRecordingScope> scope = {}) const {
        if (!bindings || !slots) throw std::invalid_argument("Incomplete declared recording scope");
        auto result = *this;
        result.m_bindings = std::move(bindings);
        result.m_declaredResourceSlots = std::move(slots);
        result.m_declaredScope = std::move(scope);
        if (gpu_ledger::NotesHandles()) result.NoteDeclaredViews();
        return result;
    }
    void SetRetention(std::shared_ptr<RecordingRetention> retention) noexcept { m_retention = std::move(retention); }
    // The descriptor heaps the list binds before its first pass. These are the admitted frame's heaps. Some passes hand
    // the list to code that binds heaps of its own, such as a vendor SDK or an overlay. Such a pass calls
    // RestoreDescriptorHeaps afterwards, so the passes after it read the frame's heaps again.
    void SetDescriptorHeaps(rhi::DescriptorHeapHandle resources, rhi::DescriptorHeapHandle samplers) noexcept {
        m_resourceHeap = resources;
        m_samplerHeap = samplers;
    }
    void RestoreDescriptorHeaps() {
        if (!m_resourceHeap.valid()) return;
        m_commands.SetDescriptorHeaps(m_resourceHeap,
            m_samplerHeap.valid() ? std::optional<rhi::DescriptorHeapHandle>{m_samplerHeap} : std::nullopt);
    }
    void SetPreparedDependencies(std::shared_ptr<const PreparedDependencySnapshot> dependencies) {
        m_dependencies = std::move(dependencies);
    }
private:
    // Tells the GPU memory ledger every descriptor the pass declared, which are the ones its commands may read.
    void NoteDeclaredViews();
    void BindPayload(std::shared_ptr<const PipelineStatePayload> payload, rhi::ShaderStage stages, BindOptions options);
    struct PersistentTag {};
    RecordingContext(rhi::CommandList commands, std::shared_ptr<const persistent::SelectedPublication> publication, PersistentTag);
    struct SkipQuestionsTag {};
    explicit RecordingContext(SkipQuestionsTag) {}
    std::shared_ptr<const persistent::SelectedPublication> m_persistentPublication;
    RunRef m_run{};
    std::shared_ptr<const RecordingTags> m_tags;
    rhi::CommandList m_commands;
    std::shared_ptr<const FrozenExecutionBindings> m_bindings;
    std::shared_ptr<const std::vector<ExternalDescriptorBindingValue>> m_externalBindings;
    std::shared_ptr<const PreparedDependencySnapshot> m_dependencies;
    std::shared_ptr<const FramePreparationContext::ResourceSlots> m_declaredResourceSlots;
    std::shared_ptr<const DeclaredRecordingScope> m_declaredScope;
    std::shared_ptr<RecordingRetention> m_retention;
    rhi::ShaderStage m_boundStages = rhi::ShaderStage::Compute;
    rhi::DescriptorHeapHandle m_resourceHeap{}, m_samplerHeap{};
};

// The kept-recording audit's copy of a typed pass's frame data (RenderGraph::SetKeptRecordingAudit). Equal says whether two
// preparations of the pass produced the same frame data. A pass whose frame data has neither operator== nor a plain byte
// representation has none (PreparedPass::AuditFrameData returns null).
class PreparedFrameDataAudit {
public:
    virtual ~PreparedFrameDataAudit() = default;
    virtual bool Equal(const PreparedFrameDataAudit& other) const = 0;
};
namespace detail {
template<class Data> struct PreparedFrameDataValue final : PreparedFrameDataAudit {
    explicit PreparedFrameDataValue(const Data& a_value) : value(a_value) {}
    bool Equal(const PreparedFrameDataAudit& other) const override {
        const auto* same = dynamic_cast<const PreparedFrameDataValue*>(&other);
        if (!same) return false;
        if constexpr (std::equality_comparable<Data>) return value == same->value;
        else return std::memcmp(&value, &same->value, sizeof(Data)) == 0;
    }
    Data value;
};
}
// The audit copy of a frame's data: by operator==, by bytes when the type has a unique byte representation, always equal for
// an empty type, else null (it cannot be compared).
template<class Data>
std::shared_ptr<const PreparedFrameDataAudit> MakeFrameDataAudit(const Data& data) {
    if constexpr (std::is_empty_v<Data>) {
        struct Empty final : PreparedFrameDataAudit {
            bool Equal(const PreparedFrameDataAudit& other) const override { return dynamic_cast<const Empty*>(&other) != nullptr; }
        };
        return std::make_shared<const Empty>();
    } else if constexpr (std::copy_constructible<Data> && (std::equality_comparable<Data>
        || (std::is_trivially_copyable_v<Data> && std::has_unique_object_representations_v<Data>))) {
        return std::make_shared<const detail::PreparedFrameDataValue<Data>>(data);
    } else {
        (void)data;
        return nullptr;
    }
}

// One owned packet per submitted frame. Copies share the single-consumption
// state; no mutable pass object is implicitly retained by the recording thunk.
class PreparedPass {
public:
    PreparedPass() = default; // Explicit unsupported/legacy preparation result.
    static PreparedPass NoOp() {
        return MakeOwned(uint8_t{}, +[](const uint8_t&, RecordingContext&) {});
    }
    static PreparedPass NoOpWithExternalSignals(std::vector<ExternalTimelinePoint> signals) {
        PreparedPass result;
        auto storage = std::make_shared<Storage<uint8_t>>(
            uint8_t{}, +[](const uint8_t&, RecordingContext&) {});
        storage->externalSignals = std::move(signals);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass Make(Data data, void (*record)(const Data&, RecordingContext&)) {
        if (!record) throw std::invalid_argument("Missing prepared recording function");
        PreparedPass result;
        result.m_storage = std::make_shared<Storage<Data>>(std::move(data), record);
        return result;
    }
    // Transitional entry point for immutable, transitively-owned packets that
    // already follow the typed recording contract but have not yet moved their
    // containing pass to TypedRenderGraphPass. Unlike Make(), this explicitly
    // opts into worker recording; pointer-retaining compatibility adapters must
    // continue to use Make().
    template<class Data>
    static PreparedPass MakeOwned(Data data, void (*record)(const Data&, RecordingContext&)) {
        if (!record) throw std::invalid_argument("Missing owned recording function");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass MakeOwnedWithExternalSignals(Data data,
        void (*record)(const Data&, RecordingContext&),
        std::vector<ExternalTimelinePoint> signals) {
        if (!record) throw std::invalid_argument("Missing owned recording function");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record);
        storage->externalSignals = std::move(signals);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass MakeOwned(Data data,
        void (*record)(const Data&, RecordingContext&),
        void (*submitted)(const Data&)) {
        if (!record || !submitted) throw std::invalid_argument("Missing owned pass callback");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record, submitted);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass MakeOwned(Data data,
        void (*record)(const Data&, RecordingContext&),
        void (*submitted)(const Data&),
        std::vector<ExternalTimelinePoint> signals) {
        if (!record || !submitted) throw std::invalid_argument("Missing owned pass callback");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record, submitted);
        storage->externalSignals = std::move(signals);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    // Canonical typed-pass entry point. Derived owns no runtime instance
    // dependency: recording and lifecycle hooks are static and operate only on
    // the immutable frame data captured by Prepare.
    template<class Derived, class Data>
    static PreparedPass FromTyped(Data data,
        std::shared_ptr<const PreparedDependencySnapshot> dependencies = {},
        std::shared_ptr<PreparedInvocationArena> arena = {}) {
        static_assert(requires(const Data& value, RecordingContext& context) {
            { Derived::Record(value, context) } -> std::same_as<void>;
        }, "Typed passes require static Record(const FrameData&, RecordingContext&)");
        PreparedPass result;
        auto storage = arena ? arena->MakeShared<TypedStorage<Derived, Data>>(std::move(data))
                             : std::make_shared<TypedStorage<Derived, Data>>(std::move(data));
        if (dependencies) storage->externalSignals = dependencies->SignalsAfterCompletion();
        storage->dependencies = std::move(dependencies);
        storage->workerSafe = true;
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass MakeWithExternalSignals(Data data,
        void (*record)(const Data&, RecordingContext&),
        std::vector<ExternalTimelinePoint> signals) {
        if (!record) throw std::invalid_argument("Missing prepared recording function");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record);
        storage->externalSignals = std::move(signals);
        result.m_storage = std::move(storage);
        return result;
    }
    template<class Data>
    static PreparedPass Make(Data data, void (*record)(const Data&, RecordingContext&),
        void (*submitted)(const Data&)) {
        if (!record || !submitted) throw std::invalid_argument("Missing prepared pass callback");
        PreparedPass result;
        result.m_storage = std::make_shared<Storage<Data>>(std::move(data), record, submitted);
        return result;
    }
    template<class Data>
    static PreparedPass Make(Data data, void (*record)(const Data&, RecordingContext&),
        void (*submitted)(const Data&), std::vector<ExternalTimelinePoint> signals) {
        if (!record || !submitted) throw std::invalid_argument("Missing prepared pass callback");
        PreparedPass result;
        auto storage = std::make_shared<Storage<Data>>(std::move(data), record, submitted);
        storage->externalSignals = std::move(signals);
        result.m_storage = std::move(storage);
        return result;
    }
    explicit operator bool() const { return static_cast<bool>(m_storage); }
    bool IsConsumed() const { return m_storage && m_storage->state.load(std::memory_order_acquire) != LifecycleState::Prepared; }
    bool IsWorkerSafe() const noexcept { return m_storage && m_storage->workerSafe; }
    // Whether its recording may be submitted again and again (a replayable packet, see OwnedRecordingList::replayable).
    // That is the case when it has no submission, completion or abandonment callback, no external signal and no
    // dependency lifecycle effect. Then a submission has nothing to commit but the commands themselves. A replayed pass
    // is recorded once and never transitions further. Its data lives as long as the recording.
    bool IsReplayable() const noexcept {
        return m_storage && !m_storage->HasCallbacks() && m_storage->externalSignals.empty()
            && (!m_storage->dependencies || !m_storage->dependencies->HasLifecycleEffects());
    }
    void SetDebugName(std::string name) const { if (m_storage) m_storage->debugName = std::move(name); }
    std::string_view DebugName() const { return m_storage ? std::string_view{m_storage->debugName} : std::string_view{}; }
    const std::vector<ExternalTimelinePoint>& ExternalSignalsAfterCompletion() const {
        static const std::vector<ExternalTimelinePoint> empty;
        return m_storage ? m_storage->externalSignals : empty;
    }
    void Record(RecordingContext& context) const {
        if (!m_storage) throw std::logic_error("Legacy pass has no owned recording packet");
        auto expected = LifecycleState::Prepared;
        if (!m_storage->state.compare_exchange_strong(expected, LifecycleState::Recorded))
            throw std::logic_error("Prepared pass already consumed");
        // A failed recording is not replayable: preparation must produce a new
        // packet and the work owner decides whether its commands may be retried.
        context.SetPreparedDependencies(m_storage->dependencies);
        try {
            m_storage->Record(context);
            context.SetPreparedDependencies({});
        }
        catch (...) {
            context.SetPreparedDependencies({});
            throw;
        }
    }
    // For a pass recorded at execution (ExternalPassDesc::recordAtExecution), asked just before its recording: whether it has
    // nothing to do this run. Its recorder then records only the barriers around it and calls RecordNothing instead of Record.
    // A pass decides from what the run's commit wrote by then (a typed pass's static SkipsAtExecution). It is never asked when
    // recorded ahead, before the commit.
    bool SkipsAtExecution(const RecordingContext& context) const {
        return m_storage && m_storage->state.load(std::memory_order_acquire) == LifecycleState::Prepared && m_storage->SkipsAtExecution(context);
    }
    // The same question for a kept recording's pass recorded again at a later submission (RecordAgain). The pass was recorded
    // (or skipped) once already, and it decides from what this run's commit wrote.
    bool SkipsAgain(const RecordingContext& context) const {
        return m_storage && m_storage->state.load(std::memory_order_acquire) == LifecycleState::Recorded && m_storage->SkipsAtExecution(context);
    }
    // A pass its host turned off for this execution (RenderGraphPass::SetSkipWhen, asked at preparation). Its recorder records
    // only the barriers around it and calls RecordNothing instead of Record, whether it is recorded ahead or at execution.
    void MarkSkippedAhead() const noexcept { if (m_storage) m_storage->skippedAhead = true; }
    bool SkippedAhead() const noexcept { return m_storage && m_storage->skippedAhead; }
    // Whether the pass's commands for a run depend on the run only through SkipsAtExecution's answer (a typed pass's
    // kRecordKeyedBySkip). Then a list recorded for one answer can be submitted again for a run with the same answer.
    bool KeyedBySkip() const noexcept { return m_storage && m_storage->KeyedBySkip(); }
    // Whether the pass, recorded at execution in an inline late batch, may be recorded on a thread other than the one that
    // committed its run (a typed pass's kRecordOnWorker or RecordOnWorker()). Its Record then reads only the run (RecordingContext::Run()) and
    // what the commit left unchanged until the next frame.
    bool RecordsOnWorker() const noexcept { return m_storage && m_storage->RecordsOnWorker(); }
    // With KeyedBySkip: what else the pass's commands for a run depend on, as a key (a typed pass's static RecordKeyAtExecution;
    // 0 without one). A kept list is submitted again only for a run with the same answers and the same keys. Asked with the skip
    // questions' context, so it may read only Run().
    uint64_t RecordKey(const RecordingContext& context) const { return m_storage ? m_storage->RecordKey(context) : 0; }
    // Whether the pass's recording needs inputs its run's commit started but may not have finished, such as CPU work on a pool
    // (a typed pass's static WhenRecordable). A late recording job is handed to a worker only once they are in, so no worker
    // waits on them.
    bool HasRecordGate() const noexcept { return m_storage && m_storage->HasRecordGate(); }
    // Calls a_open once, when the pass's inputs for the context's run are in: at once when they are, otherwise on the thread
    // that brings the last of them. Asked with the skip questions' context, so it may read only Run().
    void WhenRecordable(const RecordingContext& context, std::function<void()> a_open) const {
        if (m_storage) m_storage->WhenRecordable(context, std::move(a_open));
        else a_open();
    }
    // The group the pass skips with (PassSkipGroup), or null.
    std::shared_ptr<const PassSkipGroup> SkipGroup() const { return m_storage ? m_storage->SkipGroup() : nullptr; }
    // A copy of a typed pass's frame data for the kept-recording audit (MakeFrameDataAudit), taken before the pass is recorded.
    // Null for other passes and frame data that cannot be compared.
    std::shared_ptr<const PreparedFrameDataAudit> AuditFrameData() const { return m_storage ? m_storage->AuditFrameData() : nullptr; }
    // Consumes the packet as Record does, recording nothing (SkipsAtExecution). Its submission and completion follow as usual.
    void RecordNothing() const {
        if (!m_storage) throw std::logic_error("Legacy pass has no owned recording packet");
        auto expected = LifecycleState::Prepared;
        if (!m_storage->state.compare_exchange_strong(expected, LifecycleState::Recorded))
            throw std::logic_error("Prepared pass already consumed");
    }
    // Records a replayable pass again, after Record, into another list and with the same data. This is for a late batch
    // of a kept recording. Each execution records that batch into its host's list
    // (PreparedRhiExecutionBatch::RecordDeferred). There is no state transition, because a replayable pass has no
    // lifecycle to advance.
    void RecordAgain(RecordingContext& context) const {
        if (!m_storage) throw std::logic_error("Legacy pass has no owned recording packet");
        if (!IsReplayable() || m_storage->state.load(std::memory_order_acquire) != LifecycleState::Recorded)
            throw std::logic_error("Only a recorded replayable pass is recorded again");
        context.SetPreparedDependencies(m_storage->dependencies);
        try {
            m_storage->Record(context);
            context.SetPreparedDependencies({});
        }
        catch (...) {
            context.SetPreparedDependencies({});
            throw;
        }
    }
    void CommitSubmitted(SubmissionContext context = {}) const {
        if (!m_storage) throw std::logic_error("Legacy pass has no submission effect");
        auto expected = LifecycleState::Recorded;
        if (!m_storage->state.compare_exchange_strong(expected, LifecycleState::Submitted))
            throw std::logic_error("Prepared pass submission transition is invalid");
        if (m_storage->dependencies) m_storage->dependencies->Submitted(context);
        m_storage->CommitSubmitted(context);
    }
    void CommitCompleted(CompletionContext context = {}) const {
        if (!m_storage) throw std::logic_error("Missing prepared pass completion state");
        auto expected = LifecycleState::Submitted;
        if (!m_storage->state.compare_exchange_strong(expected, LifecycleState::Completed))
            throw std::logic_error("Prepared pass completion transition is invalid");
        if (m_storage->dependencies) m_storage->dependencies->Completed(context);
        m_storage->CommitCompleted(context);
        m_storage->dependencies.reset();
    }
    bool Abandon(AbandonReason reason) const {
        if (!m_storage) return false;
        auto current = m_storage->state.load(std::memory_order_acquire);
        while (current == LifecycleState::Prepared || current == LifecycleState::Recorded) {
            if (m_storage->state.compare_exchange_weak(current, LifecycleState::Abandoned)) {
                if (m_storage->dependencies) m_storage->dependencies->Abandoned(reason);
                m_storage->Abandon(reason);
                m_storage->dependencies.reset();
                return true;
            }
        }
        return false;
    }
private:
    enum class LifecycleState : uint8_t { Prepared, Recorded, Submitted, Completed, Abandoned };
    struct StorageBase {
        virtual ~StorageBase() = default;
        virtual void Record(RecordingContext&) const = 0;
        virtual void CommitSubmitted(SubmissionContext) const = 0;
        virtual void CommitCompleted(CompletionContext) const {}
        virtual void Abandon(AbandonReason) const {}
        virtual bool HasCallbacks() const noexcept { return false; }
        virtual bool SkipsAtExecution(const RecordingContext&) const { return false; }
        virtual bool KeyedBySkip() const noexcept { return false; }
        virtual bool RecordsOnWorker() const noexcept { return false; }
        virtual uint64_t RecordKey(const RecordingContext&) const { return 0; }
        virtual bool HasRecordGate() const noexcept { return false; }
        virtual void WhenRecordable(const RecordingContext&, std::function<void()> a_open) const { a_open(); }
        virtual std::shared_ptr<const PassSkipGroup> SkipGroup() const { return nullptr; }
        virtual std::shared_ptr<const PreparedFrameDataAudit> AuditFrameData() const { return nullptr; }
        mutable std::atomic<LifecycleState> state{LifecycleState::Prepared};
        mutable std::shared_ptr<const PreparedDependencySnapshot> dependencies;
        std::vector<ExternalTimelinePoint> externalSignals;
        mutable std::string debugName;
        bool workerSafe = false;
        mutable bool skippedAhead = false;
    };
    template<class Data> struct Storage final : StorageBase {
        Storage(Data value, void (*fn)(const Data&, RecordingContext&), void (*onSubmitted)(const Data&) = nullptr)
			: data(std::move(value)), record(fn), submitted(onSubmitted) {}
		void Record(RecordingContext& context) const override { record(*data, context); }
		void CommitSubmitted(SubmissionContext) const override { if (submitted) submitted(*data); }
		void CommitCompleted(CompletionContext) const override { data.reset(); }
		void Abandon(AbandonReason) const override { data.reset(); }
		bool HasCallbacks() const noexcept override { return submitted != nullptr; }
		mutable std::optional<Data> data;
        void (*const record)(const Data&, RecordingContext&);
        void (*const submitted)(const Data&);
    };
    template<class Derived, class Data> struct TypedStorage final : StorageBase {
        explicit TypedStorage(Data value) : data(std::move(value)) {}
		void Record(RecordingContext& context) const override { Derived::Record(*data, context); }
        void CommitSubmitted(SubmissionContext context) const override {
			if constexpr (requires { Derived::Submitted(*data, context); }) Derived::Submitted(*data, context);
        }
        void CommitCompleted(CompletionContext context) const override {
			if constexpr (requires { Derived::Completed(*data, context); }) Derived::Completed(*data, context);
			data.reset();
        }
        void Abandon(AbandonReason reason) const override {
			if constexpr (requires { Derived::Abandoned(*data, reason); }) Derived::Abandoned(*data, reason);
			data.reset();
        }
        bool HasCallbacks() const noexcept override {
            return requires(const Data& value, SubmissionContext submitted) { Derived::Submitted(value, submitted); }
                || requires(const Data& value, CompletionContext completed) { Derived::Completed(value, completed); }
                || requires(const Data& value, AbandonReason reason) { Derived::Abandoned(value, reason); };
        }
        bool SkipsAtExecution(const RecordingContext& context) const override {
            if constexpr (requires(const Data& value, const RecordingContext& recording) {
                { Derived::SkipsAtExecution(value, recording) } -> std::convertible_to<bool>;
            }) return data && Derived::SkipsAtExecution(*data, context);
            else return false;
        }
        bool KeyedBySkip() const noexcept override {
            if constexpr (requires { Derived::kKeyedBySkip; }) return Derived::kKeyedBySkip;
            else return false;
        }
        bool RecordsOnWorker() const noexcept override {
            if constexpr (requires { { Derived::RecordsOnWorker() } -> std::convertible_to<bool>; }) return Derived::RecordsOnWorker();
            else if constexpr (requires { Derived::kRecordsOnWorker; }) return Derived::kRecordsOnWorker;
            else return false;
        }
        uint64_t RecordKey(const RecordingContext& context) const override {
            if constexpr (requires(const Data& value, const RecordingContext& recording) {
                { Derived::RecordKeyAtExecution(value, recording) } -> std::convertible_to<uint64_t>;
            }) return data ? static_cast<uint64_t>(Derived::RecordKeyAtExecution(*data, context)) : 0;
            else return 0;
        }
        static constexpr bool kHasRecordGate = requires(const Data& value, const RecordingContext& recording, std::function<void()> open) {
            Derived::WhenRecordable(value, recording, std::move(open));
        };
        bool HasRecordGate() const noexcept override { return kHasRecordGate; }
        void WhenRecordable(const RecordingContext& context, std::function<void()> a_open) const override {
            if constexpr (kHasRecordGate) {
                if (data) {
                    Derived::WhenRecordable(*data, context, std::move(a_open));
                    return;
                }
            }
            a_open();
        }
        std::shared_ptr<const PassSkipGroup> SkipGroup() const override {
            if constexpr (requires(const Data& value) {
                { Derived::SkipGroup(value) } -> std::convertible_to<std::shared_ptr<const PassSkipGroup>>;
            }) return data ? Derived::SkipGroup(*data) : nullptr;
            else return nullptr;
        }
        std::shared_ptr<const PreparedFrameDataAudit> AuditFrameData() const override {
            if constexpr (requires(const Data& value) {
                { Derived::AuditFrameData(value) } -> std::convertible_to<std::shared_ptr<const PreparedFrameDataAudit>>;
            }) return data ? Derived::AuditFrameData(*data) : nullptr;
            else return nullptr;
        }
		mutable std::optional<Data> data;
    };
    std::shared_ptr<const StorageBase> m_storage;
};

} // namespace org
