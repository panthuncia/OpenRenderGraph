#pragma once

#include <algorithm>
#include <type_traits>
#include <memory>
#include <span>
#include <stdexcept>
#include <rhi.h>

#include <spdlog/spdlog.h>

#include "Render/FeatureDomainRegistry.h"
#include "Render/ResourceRegistry.h"
#include "RenderPasses/Base/RenderPass.h"
#include "ResourceRequirements.h"
#include "Resources/ResourceStateTracker.h"
#include "Resources/ResourceIdentifier.h"
#include "Resources/GloballyIndexedResource.h"
#include "Interfaces/IResourceResolver.h"
#include "Interfaces/IPassBuilder.h"
#include "Interfaces/IResourceResolver.h"


// Tag for a contiguous mip-range [first..first+count)
namespace org {

// Acceleration structure storage built into and read in one pass (cluster builds that then move what they built).
inline constexpr rhi::ResourceAccessType kAccelerationStructureBuildAccess = static_cast<rhi::ResourceAccessType>(
    static_cast<uint64_t>(rhi::ResourceAccessType::RaytracingAccelerationStructureWrite)
    | static_cast<uint64_t>(rhi::ResourceAccessType::RaytracingAccelerationStructureRead));
// Inputs, outputs and scratch of acceleration structure operations: their access at the build stage, and at every shader
// stage, since the same pass's shaders often write a build's inputs or read its outputs.
inline constexpr rhi::ResourceSyncState kAccelerationStructureBuildStageSync = static_cast<rhi::ResourceSyncState>(
    static_cast<uint32_t>(rhi::ResourceSyncState::BuildRaytracingAccelerationStructure) | static_cast<uint32_t>(rhi::ResourceSyncState::AllShading));
// Layouts as requirements derive them (AccessToLayout), so a resolver's declared uses match its members' requirements.
inline const ResourceState kAccelerationStructureBuildInputState{
    rhi::ResourceAccessType::ShaderResource, AccessToLayout(rhi::ResourceAccessType::ShaderResource, true), kAccelerationStructureBuildStageSync};
inline const ResourceState kAccelerationStructureBuildOutputState{
    rhi::ResourceAccessType::UnorderedAccess, AccessToLayout(rhi::ResourceAccessType::UnorderedAccess, true), kAccelerationStructureBuildStageSync};

struct Mip {
	Mip(uint32_t first, uint32_t count) : first(first), count(count) {}
    uint32_t first, count;
};

// Tag for a half-open "from" mip-range [first..inf)
struct FromMip {
    uint32_t first;
};

// Tag for a half-open "up to" mip-range [0..last]
struct UpToMip {
    uint32_t last;
};

// Tag for a contiguous slice-range [first..first+count)
struct Slice {
	Slice(uint32_t first, uint32_t count) : first(first), count(count) {}
    uint32_t first, count;
};

// Tag for a half-open "from" slice-range [first..inf)
struct FromSlice {
    uint32_t first;
};

// Tag for a half-open "up to" slice-range [0..last]
struct UpToSlice {
    uint32_t last;
};

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r) {
    return { r }; // full range
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, Mip m) {
    RangeSpec spec;
    spec.mipLower = { BoundType::Exact, m.first };
    spec.mipUpper = { BoundType::Exact, m.first + m.count - 1 };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, FromMip fm) {
    RangeSpec spec;
    spec.mipLower = { BoundType::From, fm.first };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, UpToMip um) {
    RangeSpec spec;
    spec.mipUpper = { BoundType::UpTo, um.last };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, Slice s) {
    RangeSpec spec;
    spec.sliceLower = { BoundType::Exact, s.first };
    spec.sliceUpper = { BoundType::Exact, s.first + s.count - 1 };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, FromSlice fs) {
    RangeSpec spec;
    spec.sliceLower = { BoundType::From, fs.first };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, UpToSlice us) {
    RangeSpec spec;
    spec.sliceUpper = { BoundType::UpTo, us.last };
    return { r, spec };
}

inline ResourcePtrAndRange Subresources(const std::shared_ptr<Resource>& r, Mip m, Slice s) {
    RangeSpec spec;
    spec.mipLower = { BoundType::Exact, m.first };
    spec.mipUpper = { BoundType::Exact, m.first + m.count - 1 };
    spec.sliceLower = { BoundType::Exact, s.first };
    spec.sliceUpper = { BoundType::Exact, s.first + s.count - 1 };
    return { r, spec };
}


// ResourceIdentifier
inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r) {
    // everything
    return { r };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    Mip m)
{
    RangeSpec spec;
    spec.mipLower   = { BoundType::Exact, m.first      };
    spec.mipUpper   = { BoundType::Exact, m.first + m.count - 1 };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    FromMip fm)
{
    RangeSpec spec;
    spec.mipLower   = { BoundType::From, fm.first };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    UpToMip um)
{
    RangeSpec spec;
    spec.mipUpper   = { BoundType::UpTo, um.last };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    Slice s)
{
    RangeSpec spec;
    spec.sliceLower = { BoundType::Exact, s.first       };
    spec.sliceUpper = { BoundType::Exact, s.first + s.count - 1 };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    FromSlice fs)
{
    RangeSpec spec;
    spec.sliceLower = { BoundType::From, fs.first };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    UpToSlice us)
{
    RangeSpec spec;
    spec.sliceUpper = { BoundType::UpTo, us.last };
    return { r, spec };
}

inline ResourceIdentifierAndRange Subresources(const ResourceIdentifier& r,
    Mip     m,
    Slice   s)
{
    RangeSpec spec;
    spec.mipLower   = { BoundType::Exact, m.first      };
    spec.mipUpper   = { BoundType::Exact, m.first + m.count - 1 };
    spec.sliceLower = { BoundType::Exact, s.first       };
    spec.sliceUpper = { BoundType::Exact, s.first + s.count - 1 };
    return { r, spec };
}

// BuiltinResource
inline ResourceIdentifierAndRange Subresources(const char* r) {
	return Subresources(ResourceIdentifier{ r });
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    Mip m) {
	return Subresources(ResourceIdentifier{ r }, m);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    FromMip fm) {
	return Subresources(ResourceIdentifier{ r }, fm);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    UpToMip um) {
	return Subresources(ResourceIdentifier{ r }, um);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    Slice s) {
	return Subresources(ResourceIdentifier{ r }, s);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    FromSlice fs) {
	return Subresources(ResourceIdentifier{ r }, fs);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    UpToSlice us) {
	return Subresources(ResourceIdentifier{ r }, us);
}

inline ResourceIdentifierAndRange Subresources(const char* r,
    Mip     m,
    Slice   s) {
	return Subresources(ResourceIdentifier{ r }, m, s);
}

// If we have a ResourceIdentifierAndRange, ask the builder to resolve it into an actual ResourceAndRange:
class RenderGraph;

// The calls that pass builders make into the graph. RenderGraph defines them alongside itself, so declaring a pass
// does not need RenderGraph.h.
// The calls that take a name (RequestResolver, RegisterResolvedResourceAlias, and expandToRanges through the graph's
// RequestResourceHandle) are translated by the graph through the module bindings of the pass being declared
// (ModuleBindings.h). The builder itself keeps the logical names: the declared identifiers, the named shader slots
// (NameUseViews) and the feature domains a declaration activates all use the name the pass wrote.
struct BuilderGraphAccess {
    static ResourceRegistry::RegistryHandle RequestResourceHandle(RenderGraph* graph, Resource* resource, bool allowFailure = false);
    static std::shared_ptr<IResourceResolver> RequestResolver(RenderGraph* graph, ResourceIdentifier const& id, bool allowFailure = false);
    // Whether the graph has a resource by this name (RenderGraph::RequestResourcePtr, allowing failure).
    static bool HasResource(RenderGraph* graph, ResourceIdentifier const& id);
    static std::shared_ptr<const ResolverDeclarationState> CaptureResolverDeclarationState(RenderGraph* graph, const IResourceResolver& resolver);
    static std::shared_ptr<const std::vector<ResourceHandleAndRange>> RequestResolverResourceHandles(RenderGraph* graph,
        const ResolverDeclarationState& state);
    static void RegisterResolvedResourceAlias(RenderGraph* graph, ResourceIdentifier const& id, std::shared_ptr<Resource> resource);
    static void AddResource(RenderGraph* graph, std::shared_ptr<Resource> resource);
    static Resource* Resolve(RenderGraph* graph, ResourceRegistry::RegistryHandle handle);
    static void AddRenderPass(RenderGraph* graph, std::shared_ptr<RenderPass> pass, RenderPassParameters& resources, std::string name,
        std::vector<ResolverSnapshot> resolverSnapshots);
    // The other names a declared name's shader slot also answers to, through module bindings (RenderGraph::ShaderSlotAliases).
    static std::vector<size_t> ShaderSlotAliases(RenderGraph* graph, const ResourceIdentifier& id);
};

std::vector<ResourceHandleAndRange> expandToRanges(ResourceIdentifierAndRange const& rir, RenderGraph* graph);

// If we have an initializer_list of ResourceIdentifierAndRange,
inline std::vector<ResourceHandleAndRange>
expandToRanges(std::initializer_list<ResourceIdentifierAndRange> list,
    RenderGraph* graph)
{
    std::vector<ResourceHandleAndRange> out;
    out.reserve(list.size());
    for (auto const & rir : list) {
        if (auto vec = expandToRanges(rir, graph); !vec.empty()) {
            // vec always has exactly one element, but we push it.
            out.push_back(std::move(vec.front()));
        }
    }
    return out;
}

template<typename> 
constexpr bool is_shared_ptr_v = false;

template<typename U> 
constexpr bool is_shared_ptr_v<std::shared_ptr<U>> = true;

// processResourceArguments(...) is a set of overloads that take one of several 
// ways to represent a resource and return a vector of ResourceHandleAndRange

// For a ResourceHandleAndRange, just return it in a vector
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const ResourceHandleAndRange& rar,
    RenderGraph* /*graph*/)
{
    //if (!rar.resource) return {};
    return { rar };
}

// For a resource pointer + range spec, wrap it and expand it to actual resource handles + ranges
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const ResourcePtrAndRange& rar,
    RenderGraph* graph)
{
	auto range = rar.range;
    auto handle = BuilderGraphAccess::RequestResourceHandle(graph, rar.resource.get());
    return { ResourceHandleAndRange{ handle, range } };
}

// For a resource pointer, assume full range
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const std::shared_ptr<Resource>& r,
    RenderGraph* graph)
{
    return processResourceArguments(
        ResourcePtrAndRange{ r },
        graph
    );
}

// For a resource resolver + range spec, resolve it and process the result
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const ResourceResolverAndRange& rrr,
    RenderGraph* graph)
{
    const auto captured = BuilderGraphAccess::CaptureResolverDeclarationState(graph, *rrr.pResolver);
    if (captured && captured->resources) {
        const auto handles = BuilderGraphAccess::RequestResolverResourceHandles(graph, *captured);
        std::vector<ResourceHandleAndRange> out;
        out.reserve(handles->size());
        for (const auto& handle : *handles) out.emplace_back(handle.resource, rrr.range);
        return out;
    }
    auto resources = rrr.pResolver->Resolve();
    std::vector<ResourceHandleAndRange> out;
    out.reserve(resources.size());
    for (const auto& resource : resources) {
        out.push_back(ResourceHandleAndRange{
            BuilderGraphAccess::RequestResourceHandle(graph, resource.get()), rrr.range });
    }
    return out;
}

// For a resource resolver, assume full range
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const IResourceResolver& resolver,
    RenderGraph* graph)
{
    return processResourceArguments(
        ResourceResolverAndRange(resolver),
        graph
    );
}

// For a resource identifier + range spec, expand it to actual resource handles + ranges
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const ResourceIdentifierAndRange& rir,
    RenderGraph* graph)
{
    // This could be a resolver- ask the graph.
    if (auto resolver = BuilderGraphAccess::RequestResolver(graph, rir.identifier, true)) {
        const auto captured = BuilderGraphAccess::CaptureResolverDeclarationState(graph, *resolver);
        auto resources = captured && captured->resources ? *captured->resources : resolver->Resolve();
        // Dynamic-wrapper identifiers are explicit aliases whose concrete resource
        // may change between retained declaration revisions.  Ordinary resolvers
        // must not replace their symbolic entry: some of them intentionally expose
        // a different declaration shape (such as a resource set).
        if (resources.size() == 1u && resources.front()) {
            BuilderGraphAccess::RegisterResolvedResourceAlias(graph, rir.identifier, resources.front());
        }
        std::vector<ResourceHandleAndRange> resolvedRanges;
        resolvedRanges.reserve(resources.size());
        for (const auto& resource : resources) {
            resolvedRanges.push_back(ResourceHandleAndRange{
                BuilderGraphAccess::RequestResourceHandle(graph, resource.get()), rir.range });
        }
        return resolvedRanges;
    }

    return expandToRanges(rir, graph);
}

// For a bare resource identifier, assume full range
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const ResourceIdentifier& rid,
    RenderGraph* graph)
{
    return processResourceArguments(
        ResourceIdentifierAndRange{ rid },
        graph
    );
}

// For a builtin resource name, assume full range
inline std::vector<ResourceHandleAndRange>
processResourceArguments(const char* br,
    RenderGraph* graph)
{
    return processResourceArguments(
        ResourceIdentifierAndRange{ ResourceIdentifier{ br } },
        graph
    );
}

// For an initializer_list, process each element individually
template<typename T>
inline std::enable_if_t<
    std::is_same_v<std::decay_t<T>, std::initializer_list<typename std::decay_t<T>::value_type>>,
    std::vector<ResourceHandleAndRange>
>
processResourceArguments(T&& list, RenderGraph* graph)
{
    std::vector<ResourceHandleAndRange> out;
    out.reserve(list.size());

    for (auto const & elem : list) {
        auto vec = processResourceArguments(elem, graph);
        if (!vec.empty()) 
            out.push_back(std::move(vec.front()));
    }
    return out;
}

namespace detail {
    template<typename U>
    inline void extractId(std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher>&, std::shared_ptr<U> const&) {
        // Concrete resources are authorized by their handles. identifierSet is
        // reserved for symbolic names and namespaces used through a pass view.
    }
    inline void extractId(auto& out, const ResourcePtrAndRange& rar) {
		extractId(out, rar.resource); // empty identifier
    }
    inline void extractId(auto& out, ResourceIdentifierAndRange const& rir) {
        out.insert(rir.identifier);
    }
    inline void extractId(auto& out, ResourceIdentifier const& rid) {
        out.insert(rid);
    }
    inline void extractId(auto& out, char* br) {
        out.insert(ResourceIdentifier{ br });
    }
    inline void extractId(auto&, const ResourceResolverAndRange&) {}
    inline void extractId(auto&, const ResourceHandleAndRange&) {
    }

    template<typename T>
    inline void extractId(auto& out, std::initializer_list<T> list) {
        for (auto const& e : list) extractId(out, e);
    }

    // Takes the logical name a module pass declared, not the host name it is bound to. A pipeline's slot resolution checks
    // feature domains by the slot name (RecordingContext::DescriptorSlotIndices), which is the logical name too.
    inline void TrackFeatureDomainActivation(
        std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>& activeDomains,
        const ResourceIdentifier& id)
    {
        auto domain = FeatureDomainRegistry::Get().FindResourceDomain(id);
        if (domain.has_value()) {
            activeDomains.insert(*domain);
        }
    }

    inline void TrackFeatureDomainActivation(
        std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>& activeDomains,
        const ResourceIdentifierAndRange& idAndRange)
    {
        TrackFeatureDomainActivation(activeDomains, idAndRange.identifier);
    }

    inline void TrackFeatureDomainActivation(
        std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>& activeDomains,
        const char* id)
    {
        if (!id) {
            return;
        }
        TrackFeatureDomainActivation(activeDomains, ResourceIdentifier{ id });
    }

    inline void TrackFeatureDomainActivation(
        std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>& activeDomains,
        std::string_view id)
    {
        TrackFeatureDomainActivation(activeDomains, ResourceIdentifier{ id });
    }

    template<class S>
        requires (std::convertible_to<S, std::string_view> && !std::is_same_v<std::remove_cvref_t<S>, const char*> && !std::is_same_v<std::remove_cvref_t<S>, char*>)
    inline void TrackFeatureDomainActivation(
        std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>& activeDomains,
        S&& id)
    {
        TrackFeatureDomainActivation(activeDomains, ResourceIdentifier{ std::string_view{ std::forward<S>(id) } });
    }

    template<typename T>
    inline void TrackFeatureDomainActivation(std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>&, const std::shared_ptr<T>&) {}

    inline void TrackFeatureDomainActivation(std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>&, const ResourcePtrAndRange&) {}
    inline void TrackFeatureDomainActivation(std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>&, const ResourceHandleAndRange&) {}
    inline void TrackFeatureDomainActivation(std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>&, const ResourceResolverAndRange&) {}
    inline void TrackFeatureDomainActivation(std::unordered_set<FeatureDomainIdentifier, FeatureDomainIdentifier::Hasher>&, const IResourceResolver&) {}
}


namespace detail
{
    template<class T>
    struct shared_ptr_pointee { using type = void; };

    template<class U>
    struct shared_ptr_pointee<std::shared_ptr<U>> { using type = U; };

    template<class T>
    using shared_ptr_pointee_t = typename shared_ptr_pointee<std::remove_cvref_t<T>>::type;

    template<class T>
    inline constexpr bool SharedPtrToResource =
        std::derived_from<shared_ptr_pointee_t<T>, Resource>; // false for void

    template<class S>
    concept StringLike =
        std::convertible_to<S, std::string_view>;

        inline bool IsWholeRange(const RangeSpec& range) {
		return range.mipLower == Bound{ BoundType::All, 0 }
			&& range.mipUpper == Bound{ BoundType::All, 0 }
			&& range.sliceLower == Bound{ BoundType::All, 0 }
			&& range.sliceUpper == Bound{ BoundType::All, 0 };
        }
}

template<class S>
    requires (detail::StringLike<S> &&
!std::is_same_v<std::remove_cvref_t<S>, std::string_view>)
inline std::vector<ResourceHandleAndRange>
processResourceArguments(S&& s, RenderGraph* graph)
{
    return processResourceArguments(std::string_view{ std::forward<S>(s) }, graph);
}

inline std::vector<ResourceHandleAndRange>
processResourceArguments(std::string_view name, RenderGraph* graph)
{
    return processResourceArguments(ResourceIdentifier{ name }, graph);
}

template<class T>
inline constexpr bool ResourceLike =
detail::SharedPtrToResource<T> ||
detail::StringLike<T> ||
std::is_same_v<std::remove_cvref_t<T>, ResourceIdentifier> ||
std::is_same_v<std::remove_cvref_t<T>, ResourcePtrAndRange> ||
std::is_same_v<std::remove_cvref_t<T>, ResourceIdentifierAndRange> ||
std::is_same_v<std::remove_cvref_t<T>, ResourceHandleAndRange> ||
std::is_same_v<std::remove_cvref_t<T>, ResourceResolverAndRange> ||
std::is_same_v<std::remove_cvref_t<T>, IResourceResolver>;

template<typename T>
concept NotIResourceResolver = !std::derived_from<std::decay_t<T>, IResourceResolver>; // annoying

// A client's handle that picks what a use declares: a resolver (such as a versioned slot) when DeclaredResolver is not
// null, else the resource DeclaredResource returns. A client keeps one handle type for both kinds this way.
template<typename T>
concept SelfDeclaringResource = requires(const T& value) {
    { value.DeclaredResolver() } -> std::convertible_to<const IResourceResolver*>;
    { value.DeclaredResource() } -> std::convertible_to<std::shared_ptr<Resource>>;
};

template<typename T>
concept DerivedRenderPass = std::derived_from<T, RenderPass>;


namespace detail
{
    template<class...>
    inline constexpr bool dependent_false_v = false;

    inline void TrackResolverSnapshot(std::vector<ResolverSnapshot>& snapshots,
        const IResourceResolver& resolver, const std::shared_ptr<const ResolverDeclarationState>& state,
        std::optional<ResolverSnapshot::RequirementTemplate> binding = std::nullopt) {
        const auto identity = state->dependencyIdentity.get();
        if (!state->tracked || !identity) return;
        auto found = std::find_if(snapshots.begin(), snapshots.end(), [identity](const auto& snapshot) {
            return snapshot.DependencyIdentity().get() == identity;
        });
        if (found == snapshots.end()) {
            snapshots.emplace_back(resolver.Clone(), state);
            found = std::prev(snapshots.end());
        }
        if (!binding) {
            found->hasUnclassifiedDeclaration = true;
        } else if (std::none_of(found->declaredRequirementTemplates.begin(), found->declaredRequirementTemplates.end(),
            [&](const auto& existing) { return existing.range == binding->range
                && existing.state == binding->state && existing.state.sync == binding->state.sync; })) {
            found->declaredRequirementTemplates.push_back(*binding);
        }
    }

    template<typename T>
    inline void TrackResolverDeclaration(RenderGraph* graph, std::vector<ResolverSnapshot>& snapshots,
        const T& value, ResourceState required) {
        auto capture = [&](const IResourceResolver& resolver, RangeSpec range) {
            const auto state = BuilderGraphAccess::CaptureResolverDeclarationState(graph, resolver);
            if (state) TrackResolverSnapshot(snapshots, resolver, state,
                ResolverSnapshot::RequirementTemplate{range, required});
        };
        using Value = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<Value, ResourceResolverAndRange>) {
            capture(*value.pResolver, value.range);
        } else if constexpr (std::is_same_v<Value, ResourceIdentifierAndRange>) {
            if (auto resolver = BuilderGraphAccess::RequestResolver(graph, value.identifier, true)) capture(*resolver, value.range);
        } else if constexpr (std::is_same_v<Value, ResourceIdentifier>) {
            if (auto resolver = BuilderGraphAccess::RequestResolver(graph, value, true)) capture(*resolver, {});
        } else if constexpr (StringLike<T>) {
            if (auto resolver = BuilderGraphAccess::RequestResolver(graph, ResourceIdentifier{std::string_view{value}}, true)) capture(*resolver, {});
        }
    }

    template<typename T>
    inline void MaybeTrackResolverSnapshot(RenderGraph*, std::vector<ResolverSnapshot>&, const T&) {
    }

    inline void MaybeTrackResolverSnapshot(RenderGraph* graph, std::vector<ResolverSnapshot>& resolverSnapshots, const ResourceIdentifier& id) {
        if (!graph) {
            return;
        }
        if (auto resolver = BuilderGraphAccess::RequestResolver(graph, id, true)) {
            const auto state = BuilderGraphAccess::CaptureResolverDeclarationState(graph, *resolver);
            if (state) TrackResolverSnapshot(resolverSnapshots, *resolver, state);
        }
    }

    inline void MaybeTrackResolverSnapshot(RenderGraph* graph, std::vector<ResolverSnapshot>& resolverSnapshots, const ResourceIdentifierAndRange& id) {
        MaybeTrackResolverSnapshot(graph, resolverSnapshots, id.identifier);
    }

    inline void MaybeTrackResolverSnapshot(RenderGraph* graph, std::vector<ResolverSnapshot>& resolverSnapshots, const char* id) {
        if (!id) {
            return;
        }
        MaybeTrackResolverSnapshot(graph, resolverSnapshots, ResourceIdentifier{ id });
    }

    inline void MaybeTrackResolverSnapshot(RenderGraph* graph, std::vector<ResolverSnapshot>& resolverSnapshots, std::string_view id) {
        MaybeTrackResolverSnapshot(graph, resolverSnapshots, ResourceIdentifier{ id });
    }

    template<class S>
        requires (StringLike<S> &&
            !std::is_same_v<std::remove_cvref_t<S>, const char*> &&
            !std::is_same_v<std::remove_cvref_t<S>, char*> &&
            !std::is_same_v<std::remove_cvref_t<S>, std::string_view>)
    inline void MaybeTrackResolverSnapshot(RenderGraph* graph, std::vector<ResolverSnapshot>& resolverSnapshots, S&& id) {
        MaybeTrackResolverSnapshot(graph, resolverSnapshots,
            ResourceIdentifier{ std::string_view{ std::forward<S>(id) } });
    }

    template<typename IdSet, typename DestVec, typename T>
    inline void AppendTrackedResource(RenderGraph* graph, IdSet& ids, DestVec& dest, T&& value) {
        extractId(ids, std::forward<T>(value));
        auto ranges = processResourceArguments(std::forward<T>(value), graph);
        dest.insert(dest.end(), std::make_move_iterator(ranges.begin()), std::make_move_iterator(ranges.end()));
    }

    template<typename IdSet, typename DestVec, typename Range>
    inline void AppendTrackedResourceRange(RenderGraph* graph, IdSet& ids, DestVec& dest, Range&& values) {
		if constexpr (std::is_same_v<std::remove_cv_t<std::ranges::range_value_t<Range>>, ResourceHandleAndRange>) {
			if constexpr (requires { values.size(); }) dest.reserve(dest.size() + values.size());
			for (const auto& value : values) dest.push_back(value);
		}
		else {
			for (auto&& value : values) {
				AppendTrackedResource(graph, ids, dest, std::forward<decltype(value)>(value));
			}
        }
    }

    template<typename IdSet, typename TransitionVec, typename T>
    inline void AppendInternalTransition(RenderGraph* graph, IdSet& ids, TransitionVec& transitions, T&& value, ResourceState exitState) {
        extractId(ids, std::forward<T>(value));
        auto ranges = processResourceArguments(std::forward<T>(value), graph);
        for (auto& range : ranges) {
            transitions.emplace_back(range, exitState);
        }
    }

    template<typename SyncFunction, typename... Sources>
    inline std::vector<ResourceRequirement> BuildRequirements(SyncFunction&& syncFunction, Sources&&... sources) {
        std::vector<std::pair<ResourceHandleAndRange, rhi::ResourceAccessType>> entries;
        const size_t sourceEntryCount = (std::get<0>(sources).get().size() + ... + 0ull);
        entries.reserve(sourceEntryCount);
		bool canUseUniqueResourceFastPath = true;
		constexpr size_t linearUniqueCheckLimit = 16;
		std::unordered_set<uint64_t> uniqueResourceIDs;

        auto append = [&](auto&& src) {
            auto const& list = std::get<0>(src).get();
            auto access = std::get<1>(src);
            for (auto const& rr : list) {
				if (access == rhi::ResourceAccessType::Common) {
					canUseUniqueResourceFastPath = false;
				}
				else if (canUseUniqueResourceFastPath) {
					const uint64_t resourceID = rr.resource.GetGlobalResourceID();
					if (entries.size() < linearUniqueCheckLimit) {
						canUseUniqueResourceFastPath = std::none_of(
							entries.begin(), entries.end(),
							[resourceID](const auto& entry) {
								return entry.first.resource.GetGlobalResourceID() == resourceID;
							});
					}
					else {
						if (uniqueResourceIDs.empty()) {
							uniqueResourceIDs.reserve(sourceEntryCount);
							for (const auto& entry : entries) {
								uniqueResourceIDs.insert(entry.first.resource.GetGlobalResourceID());
							}
						}
						canUseUniqueResourceFastPath = uniqueResourceIDs.insert(resourceID).second;
					}
				}
                entries.emplace_back(rr, access);
            }
        };

        (append(std::forward<Sources>(sources)), ...);

		// Dynamic upload/readback declarations overwhelmingly contain one range per
		// resource.  The symbolic tracker is only needed when multiple declarations
		// for the same resource must be merged.  Avoid two hash tables, one tracker
		// per resource, and temporary transition vectors for the unique case.
		if (canUseUniqueResourceFastPath) {
			std::vector<ResourceRequirement> out;
			out.reserve(entries.size());
			for (const auto& [resourceAndRange, access] : entries) {
				ResourceRequirement requirement(resourceAndRange);
				requirement.state = ResourceState{
					access,
					AccessToLayout(access, /*directQueue=*/true),
					syncFunction(access)
				};
				out.push_back(std::move(requirement));
			}
			return out;
		}

        constexpr ResourceState initialState{
            rhi::ResourceAccessType::Common,
            rhi::ResourceLayout::Common,
            rhi::ResourceSyncState::All
        };

        std::unordered_map<uint64_t, SymbolicTracker> trackers;
        std::unordered_map<uint64_t, ResourceRegistry::RegistryHandle> handleMap;

        for (auto& [rar, access] : entries) {
            const uint64_t id = rar.resource.GetGlobalResourceID();
            handleMap[id] = rar.resource;

            auto [it, _] = trackers.try_emplace(id, RangeSpec{}, initialState);
            auto& tracker = it->second;

            ResourceState want{
                access,
                AccessToLayout(access, /*directQueue=*/true),
                syncFunction(access)
            };

            std::vector<ResourceTransition> dummy;
            tracker.Apply(rar.range, nullptr, want, dummy);
        }

        std::vector<ResourceRequirement> out;
        out.reserve(entries.size());

        for (auto& [id, tracker] : trackers) {
            auto pRes = handleMap[id];
            for (auto const& seg : tracker.Flatten(initialState)) {
                ResourceHandleAndRange rr(pRes);
                rr.range = seg.rangeSpec;

                ResourceRequirement req(rr);
                req.state = seg.state;
                out.push_back(std::move(req));
            }
        }

        for (auto& [rar, access] : entries) {
            if (access != rhi::ResourceAccessType::Common) {
                continue;
            }

            ResourceRequirement req(rar);
            req.state = ResourceState{
                access,
                AccessToLayout(access, /*directQueue=*/true),
                syncFunction(access)
            };
            out.push_back(std::move(req));
        }

        return out;
    }

    // Prefer (Inputs, StableArgs...) if available, else (StableArgs...), else default ctor.
    template<class PassT, class InputsT, class... StableArgs>
    std::shared_ptr<PassT> MakePass(InputsT&& inputs, StableArgs&&... stableArgs)
    {
        using In = std::remove_cvref_t<InputsT>;

        // Perfect-forwarded inputs (supports PassT(Inputs&&) etc.)
        if constexpr (std::constructible_from<PassT, InputsT, StableArgs...>)
        {
            return std::make_shared<PassT>(
                std::forward<InputsT>(inputs),
                std::forward<StableArgs>(stableArgs)...);
        }
        // Common case: PassT(const Inputs&) (also binds rvalues)
        else if constexpr (std::constructible_from<PassT, const In&, StableArgs...>)
        {
            return std::make_shared<PassT>(
                static_cast<const In&>(inputs),
                std::forward<StableArgs>(stableArgs)...);
        }
        // No inputs-ctor: try stable args only
        else if constexpr (std::constructible_from<PassT, StableArgs...>)
        {
            return std::make_shared<PassT>(std::forward<StableArgs>(stableArgs)...);
        }
        // Finally, default ctor
        else if constexpr (std::default_initializable<PassT>)
        {
            return std::make_shared<PassT>();
        }
        else
        {
            static_assert(dependent_false_v<PassT>,
                "PassT is not constructible with (Inputs[, StableArgs...]), (StableArgs...), or default ctor.");
        }
    }
}

class RenderPassBuilder : public IPassBuilder {
public:
    PassBuilderKind Kind() const noexcept override { return PassBuilderKind::Render; }
    IResourceProvider* ResourceProvider() noexcept override { return pass.get(); }
    // The layout as declared so far, with the feature domains the declarations activated.
    std::shared_ptr<const ResourceUseLayout> ResourceUses() const {
        resourceUses_->activeFeatureDomains.clear();
        for (const auto& domain : params.activeFeatureDomains) resourceUses_->activeFeatureDomains.push_back(domain.hash);
        return resourceUses_;
    }

private:
    template<class T>
        requires (!std::derived_from<T, IResourceResolver> && !SelfDeclaringResource<T>)
    DeclaredResourceUse DeclareResourceUse(const T& resource, ResourceUseSpecification specification) {
        ValidateResourceUse(specification);
        if constexpr (detail::SharedPtrToResource<T>) {
            if (!resource) throw std::invalid_argument("Cannot declare an empty resource");
        } else if constexpr (std::same_as<T, ResourcePtrAndRange>) {
            if (!resource.resource) throw std::invalid_argument("Cannot declare an empty resource");
        }
        // Resolve through the existing resolver machinery, preserving captured ownership.
        const auto ranges = processResourceArguments(resource, graph);
        std::shared_ptr<const void> resolverIdentity;
        const auto captureResolver = [&](const IResourceResolver* resolver) {
            if (resolver) if (const auto state = BuilderGraphAccess::CaptureResolverDeclarationState(graph, *resolver); state && state->tracked)
                resolverIdentity = state->dependencyIdentity;
        };
        if constexpr (std::same_as<T, ResourceResolverAndRange>) captureResolver(resource.pResolver.get());
        else if constexpr (std::same_as<T, ResourceIdentifierAndRange>) captureResolver(BuilderGraphAccess::RequestResolver(graph, resource.identifier, true).get());
        else if constexpr (std::same_as<T, ResourceIdentifier>) captureResolver(BuilderGraphAccess::RequestResolver(graph, resource, true).get());
        else if constexpr (detail::StringLike<T>) captureResolver(BuilderGraphAccess::RequestResolver(graph, ResourceIdentifier{std::string_view{resource}}, true).get());
        if (resolverIdentity) {
            auto& groups = resourceUses_->resolverViews;
            auto found = std::find_if(groups.begin(), groups.end(), [&](const auto& group) { return group.identity == resolverIdentity; });
            if (found == groups.end()) { groups.push_back({resolverIdentity, {}}); found = std::prev(groups.end()); }
            for (const auto view : specification.views)
                if (std::none_of(found->views.begin(), found->views.end(), [&](auto existing) { return SameView(existing, view); }))
                    found->views.push_back(view);
        }
        const bool alreadyDeclared = !ranges.empty() && std::all_of(ranges.begin(), ranges.end(), [&](const auto& range) {
            return std::any_of(resourceUses_->uses.begin(), resourceUses_->uses.end(), [&](const auto& use) {
                return use.resource.resource == range.resource && use.resource.range == range.range
                    && use.state.access == specification.access;
            });
        });
        using A = rhi::ResourceAccessType;
        // Symbolic names still need their registration/domain side effects, even
        // when the same resource was previously declared by pointer.
        if (specification.accelerationStructureBuildStage) {
            if (specification.access == A::ShaderResource) { if (!alreadyDeclared || !detail::SharedPtrToResource<T>) addAccelerationStructureBuildInput(resource); }
            else if (specification.access == A::UnorderedAccess) { if (!alreadyDeclared || !detail::SharedPtrToResource<T>) addAccelerationStructureBuildOutput(resource); }
            else throw std::invalid_argument("Acceleration structure build stage uses are shader resources or unordered access");
        }
        // The build access combines two flags, so it is no enumerator a switch may name (MSVC C4063).
        else if (specification.access == kAccelerationStructureBuildAccess) { if (!alreadyDeclared || !detail::SharedPtrToResource<T>) addAccelerationStructureBuild(resource); }
        else if (!alreadyDeclared || !detail::SharedPtrToResource<T>) switch (specification.access) {
        case A::ShaderResource: addShaderResource(resource); break;
        case A::UnorderedAccess: addUnorderedAccess(resource); break;
        case A::UnorderedAccessClear: addUnorderedAccessClear(resource); break;
        case A::ConstantBuffer: addConstantBuffer(resource); break;
        case A::IndirectArgument: addIndirectArguments(resource); break;
        case A::RenderTarget: addRenderTarget(resource); break;
        case A::RenderTargetClear: addRenderTargetClear(resource); break;
        case A::DepthRead: addDepthRead(resource); break;
        case A::DepthReadWrite: addDepthReadWrite(resource); break;
        case A::DepthStencilClear: addDepthStencilClear(resource); break;
        case A::Common: addLegacyInterop(resource); break;
        case A::CopySource: addCopySource(resource); break;
        case A::CopyDest: addCopyDest(resource); break;
        case A::RaytracingAccelerationStructureRead: addAccelerationStructureRead(resource); break;
        case A::VertexBuffer: addVertexBuffer(resource); break;
        case A::IndexBuffer: addIndexBuffer(resource); break;
        case A::Present: addPresent(resource); break;
        default: throw std::invalid_argument("Unsupported resource use access");
        }
        DeclaredResourceUse result;
        for (const auto& range : ranges) {
            auto* concrete = BuilderGraphAccess::Resolve(graph, range.resource);
            if (!concrete) throw std::invalid_argument("Resource declaration did not resolve");
            // The graph does not track an externally immutable resource, so a pass may only read it.
            if (concrete->GetGraphOwnership() == Resource::GraphOwnership::ExternalImmutableShaderResource
                && specification.access != rhi::ResourceAccessType::ShaderResource)
                throw std::invalid_argument("Resource '" + concrete->GetName() + "' is externally immutable: a pass may only read it");
            const auto validBound = [](Bound bound, uint32_t count) {
                return bound.type == BoundType::All || bound.value < count;
            };
            if (!validBound(range.range.mipLower, concrete->GetMipLevels()) || !validBound(range.range.mipUpper, concrete->GetMipLevels())
                || !validBound(range.range.sliceLower, concrete->GetArraySize()) || !validBound(range.range.sliceUpper, concrete->GetArraySize()))
            {
                const auto boundText = [](Bound bound) { return bound.type == BoundType::All ? std::string("all") : std::to_string(bound.value); };
                throw std::invalid_argument("Resource access range outside resource bounds: '" + concrete->GetName() + "' has "
                    + std::to_string(concrete->GetMipLevels()) + " mips and " + std::to_string(concrete->GetArraySize()) + " slices; the use names mips "
                    + boundText(range.range.mipLower) + ".." + boundText(range.range.mipUpper) + ", slices " + boundText(range.range.sliceLower) + ".."
                    + boundText(range.range.sliceUpper));
            }
            const auto resolvedRange = ResolveRangeSpec(range.range, concrete->GetMipLevels(), concrete->GetArraySize());
            if (resolvedRange.isEmpty()) throw std::invalid_argument("Empty resource access range");
            for (const auto view : specification.views)
                if (view.mip >= concrete->GetMipLevels() || view.slice >= concrete->GetArraySize())
                    throw std::invalid_argument("Declared view outside resource bounds");
            const ResourceBindingToken binding{concrete->GetSchedulingResourceID(), range.resource.GetGlobalResourceID()};
            const ResourceState state{specification.access, AccessToLayout(specification.access, true),
                specification.accelerationStructureBuildStage ? kAccelerationStructureBuildStageSync : RenderSyncFromAccess(specification.access)};
            auto& uses = resourceUses_->uses;
            auto found = std::find_if(uses.begin(), uses.end(), [&](const auto& use) {
                return use.resolverIdentity == resolverIdentity && use.binding.registryResourceID == binding.registryResourceID && use.resource.range == range.range
                    && use.state == state && use.state.sync == state.sync;
            });
            if (found == uses.end()) { uses.push_back({range, state, binding, {}, resolverIdentity}); found = std::prev(uses.end()); }
            const auto ordinal = static_cast<uint32_t>(found - uses.begin());
            result.resources.push_back(binding);
            for (const auto view : specification.views) {
                auto& views = found->requiredViews;
                auto existing = std::find_if(views.begin(), views.end(), [&](auto v) { return SameView(v, view); });
                if (existing == views.end()) { views.push_back(view); existing = std::prev(views.end()); }
                result.views.push_back({resourceUses_, ordinal, static_cast<uint32_t>(existing - views.begin())});
            }
        }
        if constexpr (std::same_as<T, ResourceIdentifier>) NameUseViews(resource, result, resolverIdentity, specification);
        else if constexpr (std::same_as<T, ResourceIdentifierAndRange>) NameUseViews(resource.identifier, result, resolverIdentity, specification);
        else if constexpr (detail::StringLike<T>) NameUseViews(ResourceIdentifier{std::string_view{resource}}, result, resolverIdentity, specification);
        return result;
    }
    // A pipeline's ResourceDescriptorIndex(name) slot resolves to the first shader-visible view declared under that name.
    // An unordered-access view replaces a shader-resource or constant-buffer view.
    void NameUseViews(const ResourceIdentifier& identifier, const DeclaredResourceUse& declared,
        const std::shared_ptr<const void>& resolverIdentity, const ResourceUseSpecification& specification) {
        auto& layout = *resourceUses_;
        const auto shaderVisible = [](BindlessViewKind kind) {
            return kind == BindlessViewKind::ShaderResource || kind == BindlessViewKind::UnorderedAccess
                || kind == BindlessViewKind::ConstantBuffer;
        };
        std::optional<ResourceUseLayout::NamedView> named;
        for (const auto& token : declared.views) {
            const auto kind = layout.uses[token.use].requiredViews[token.view].kind;
            if (!shaderVisible(kind)) continue;
            named = ResourceUseLayout::NamedView{identifier.hash, token.use, token.view, kind};
            break;
        }
        // The resolver has no member yet. The name follows the group, whatever members it has when a frame records.
        if (!named && resolverIdentity) {
            const auto& groups = layout.resolverViews;
            const auto group = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.identity == resolverIdentity; });
            const auto view = std::find_if(specification.views.begin(), specification.views.end(),
                [&](const auto& v) { return shaderVisible(v.kind); });
            if (group != groups.end() && view != specification.views.end())
                named = ResourceUseLayout::NamedView{identifier.hash, UINT32_MAX, UINT32_MAX, view->kind,
                    static_cast<uint32_t>(group - groups.begin()), *view};
        }
        if (!named) return;
        const auto record = [&](size_t nameHash) {
            auto entry = *named;
            entry.nameHash = nameHash;
            auto found = std::find_if(layout.namedViews.begin(), layout.namedViews.end(),
                [&](const auto& existing) { return existing.nameHash == nameHash; });
            if (found == layout.namedViews.end()) layout.namedViews.push_back(entry);
            else if (entry.kind == BindlessViewKind::UnorderedAccess && found->kind != BindlessViewKind::UnorderedAccess) *found = entry;
        };
        record(identifier.hash);
        // Module bindings make one resource answer to two names: shader text written against either finds the declared view.
        for (const size_t alias : BuilderGraphAccess::ShaderSlotAliases(graph, identifier)) record(alias);
    }
    DeclaredResourceUse DeclareResourceUse(const IResourceResolver& resolver, ResourceUseSpecification specification) {
        return DeclareResourceUse(ResourceResolverAndRange{resolver}, std::move(specification));
    }
    // A self-declaring handle: its resolver, or else its resource.
    template<class T>
        requires SelfDeclaringResource<T>
    DeclaredResourceUse DeclareResourceUse(const T& value, ResourceUseSpecification specification) {
        if (const IResourceResolver* resolver = value.DeclaredResolver())
            return DeclareResourceUse(*resolver, std::move(specification));
        return DeclareResourceUse(std::shared_ptr<Resource>(value.DeclaredResource()), std::move(specification));
    }

public:
    // Names a use declared by pointer, so a pipeline's ResourceDescriptorIndex(name) slot resolves to its first
    // shader-visible view, as when the resource is declared by that name. For a graph with no provider of the name, such
    // as a job graph whose passes reuse a shader written for the frame graph.
    void NameUse(const ResourceIdentifier& identifier, const DeclaredResourceUse& use) {
        NameUseViews(identifier, use, nullptr, {});
    }
    template<class T> DeclaredResourceUse ShaderResource(const T& resource, SrvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::ShaderResource, {view}});
    }
    template<class T> DeclaredResourceUse ShaderResource(const T& resource, std::span<const SrvView> views) {
        ResourceUseSpecification specification{rhi::ResourceAccessType::ShaderResource, {}};
        for (const auto view : views) specification.views.push_back(view);
        return DeclareResourceUse(resource, std::move(specification));
    }
    template<class T> DeclaredResourceUse UnorderedAccess(const T& resource, UavView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::UnorderedAccess, {view}});
    }
    // A legacy interop use (the common state) with a token, for code outside the graph that records into the pass's list, such as
    // a vendor SDK: Record resolves the token to this frame's backing (RecordingContext::Resolve). No view is declared.
    template<class T> DeclaredResourceUse LegacyInteropUse(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::Common, {}});
    }
    template<class T> DeclaredResourceUse UnorderedAccess(const T& resource, std::span<const UavView> views) {
        ResourceUseSpecification specification{rhi::ResourceAccessType::UnorderedAccess, {}};
        for (const auto view : views) specification.views.push_back(view);
        return DeclareResourceUse(resource, std::move(specification));
    }
    template<class T, class Destination> DeclaredViewToken ShaderResource(const T& resource, SrvView view, Destination destination) {
        auto token = ShaderResource(resource, view).View(); destination.Bind(token); return token;
    }
    template<class T, class Destination> DeclaredViewToken UnorderedAccess(const T& resource, UavView view, Destination destination) {
        auto token = UnorderedAccess(resource, view).View(); destination.Bind(token); return token;
    }
    template<class First, class Second, class... Rest>
        requires (!std::same_as<std::remove_cvref_t<Second>, SrvView> && !std::same_as<std::remove_cvref_t<Second>, std::span<const SrvView>>)
    void ShaderResource(const First& first, const Second& second, const Rest&... rest) {
        ShaderResource(first); ShaderResource(second); (ShaderResource(rest), ...);
    }
    template<class First, class Second, class... Rest>
        requires (!std::same_as<std::remove_cvref_t<Second>, UavView> && !std::same_as<std::remove_cvref_t<Second>, std::span<const UavView>>)
    void UnorderedAccess(const First& first, const Second& second, const Rest&... rest) {
        UnorderedAccess(first); UnorderedAccess(second); (UnorderedAccess(rest), ...);
    }
    template<class T> DeclaredResourceUse UnorderedAccessClear(const T& resource, UavView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::UnorderedAccessClear,
            {view, {BindlessViewKind::NonShaderVisibleUnorderedAccess, view.variant, view.mip, view.slice}}});
    }
    template<class T> DeclaredResourceUse ConstantBuffer(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::ConstantBuffer, {{BindlessViewKind::ConstantBuffer}}});
    }
    template<class T> requires std::derived_from<T, IResourceResolver>
    DeclaredResourceUse IndirectArguments(const T& resolver) {
        return DeclareResourceUse(static_cast<const IResourceResolver&>(resolver), {rhi::ResourceAccessType::IndirectArgument, {}});
    }
    template<class T> ResourceBindingToken IndirectArguments(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::IndirectArgument, {}}).Resource();
    }
    template<class T> DeclaredResourceUse RenderTarget(const T& resource, RtvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::RenderTarget, {view}});
    }
    template<class T> DeclaredResourceUse RenderTargetClear(const T& resource, RtvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::RenderTargetClear, {view}});
    }
    template<class T> DeclaredResourceUse DepthRead(const T& resource, DsvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::DepthRead, {view}});
    }
    template<class T> DeclaredResourceUse DepthReadWrite(const T& resource, DsvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::DepthReadWrite, {view}});
    }
    template<class T> DeclaredResourceUse DepthReadWrite(const T& resource, std::span<const DsvView> views) {
        ResourceUseSpecification specification{rhi::ResourceAccessType::DepthReadWrite, {}};
        for (const auto view : views) specification.views.push_back(view);
        return DeclareResourceUse(resource, std::move(specification));
    }
    template<class T> DeclaredResourceUse DepthStencilClear(const T& resource, DsvView view = {}) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::DepthStencilClear, {view}});
    }
    template<class T> ResourceBindingToken CopySource(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::CopySource, {}}).Resource();
    }
    template<class T> requires std::derived_from<T, IResourceResolver>
    DeclaredResourceUse CopyDestination(const T& resolver) {
        return DeclareResourceUse(static_cast<const IResourceResolver&>(resolver), {rhi::ResourceAccessType::CopyDest, {}});
    }
    // Acceleration structure storage (BufferBase::SetAccelerationStructureStorage): built into and read back within the pass,
    // as cluster builds and moves do, or only read. Such a buffer takes no other access and has no views.
    template<class T> DeclaredResourceUse AccelerationStructureBuild(const T& resource) {
        return DeclareResourceUse(resource, {kAccelerationStructureBuildAccess, {}});
    }
    template<class T> DeclaredResourceUse AccelerationStructureRead(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::RaytracingAccelerationStructureRead, {}});
    }
    // Read by acceleration structure operations (argument and address arrays, counts, instance descriptions, geometry),
    // and possibly by the pass's shaders: a shader resource at the build stage as well as the shading stages.
    template<class T> DeclaredResourceUse AccelerationStructureBuildInput(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::ShaderResource, {}, true});
    }
    // Written by acceleration structure operations (destination address and size arrays, scratch), and possibly by the
    // pass's shaders: unordered access at the build stage as well as the shading stages.
    template<class T> DeclaredResourceUse AccelerationStructureBuildOutput(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::UnorderedAccess, {}, true});
    }
    template<class T> ResourceBindingToken CopyDestination(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::CopyDest, {}}).Resource();
    }
    template<class T> ResourceBindingToken VertexBuffer(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::VertexBuffer, {}}).Resource();
    }
    template<class T> ResourceBindingToken IndexBuffer(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::IndexBuffer, {}}).Resource();
    }
    template<class T> ResourceBindingToken Present(const T& resource) {
        return DeclareResourceUse(resource, {rhi::ResourceAccessType::Present, {}}).Resource();
    }

    template<typename... Args>
        requires ((NotIResourceResolver<Args>) && ...)
    RenderPassBuilder& LegacyInterop(Args&&... args) & {
        (addLegacyInterop(std::forward<Args>(args)), ...);
        return *this;
    }

    RenderPassBuilder& LegacyInterop(const IResourceResolver& resolver) & {
        const auto state = BuilderGraphAccess::CaptureResolverDeclarationState(graph, resolver);
        if (state && state->resources) addLegacyInterop(ResourceResolverAndRange{resolver});
        else {
            const auto resources = resolver.Resolve();
            for (const auto& resource : resources) BuilderGraphAccess::AddResource(graph, resource);
            addLegacyInterop(resources);
        }
        return *this;
    }

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& InternalTransition(T&& resource, ResourceState exitState) & {
        addInternalTransition(std::forward<T>(resource), exitState);
        return *this;
    }

    template<typename... Args>
    RenderPassBuilder& ActiveFeatureDomain(Args&&... args) & {
        (addActiveFeatureDomain(std::forward<Args>(args)), ...);
        return *this;
    }

    std::vector<ResolverSnapshot> TakeResolverSnapshots() { return std::move(resolverSnapshots_); }
    void AdoptResolverSnapshots(std::vector<ResolverSnapshot> snapshots) {
        resolverSnapshots_ = std::move(snapshots);
    }

	RenderPassBuilder& IsGeometryPass()& {
		m_isGeometryPass = true;
		return *this;
	}

	// The pass may skip its writes in some runs (ExternalPassDesc::mayNotWrite). A resource it writes first is then kept out of
	// shared alias memory, unless a pass without this flag writes it first.
	RenderPassBuilder& MayNotWrite()& {
		m_mayNotWrite = true;
		params.mayNotWrite = true;
		return *this;
	}

	RenderPassBuilder MayNotWrite() && {
		m_mayNotWrite = true;
		params.mayNotWrite = true;
		return std::move(*this);
	}

	// Recorded at execution, as ExternalPassDesc::RecordAtExecution: in a batch of such passes alone, recorded when the execution
	// submits it (GraphHost::SetInlineAtExecution). A kept recording records the pass again at each of its submissions
	// (PreparedPass::RecordAgain), with the frame data it was prepared with.
	RenderPassBuilder& RecordAtExecution()& {
		m_recordAtExecution = true;
		return *this;
	}

	RenderPassBuilder RecordAtExecution() && {
		m_recordAtExecution = true;
		return std::move(*this);
	}

	// For a pass that does something the graph cannot see in its declarations. Examples: it uses a resource through an address or a
	// descriptor it has no declaration for, its recording leaves a value for another pass's, or its submission signals something
	// that stands for more than its own writes. The graph may run passes in another order than the authored one, where no declared
	// access orders them. The passes of one queue that call this keep their authored order among themselves. So both ends must call it, or
	// the use must be declared, which is better where it can be.
	RenderPassBuilder& KeepOrder() & {
		m_keepOrder = true;
		params.keepOrder = true;
		return *this;
	}

	RenderPassBuilder KeepOrder() && {
		m_keepOrder = true;
		params.keepOrder = true;
		return std::move(*this);
	}

    RenderPassBuilder& PreferQueue(QueueKind kind)& {
        if (!IsQueueKindSupportedByRenderPass(kind)) {
            throw std::invalid_argument("Render passes only support the graphics queue");
        }
        m_preferredQueueKind = kind;
        m_queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
        return *this;
    }

    RenderPassBuilder IsGeometryPass() && {
        m_isGeometryPass = true;
		return std::move(*this);
    }

    RenderPassBuilder PreferQueue(QueueKind kind) && {
        if (!IsQueueKindSupportedByRenderPass(kind)) {
            throw std::invalid_argument("Render passes only support the graphics queue");
        }
        m_preferredQueueKind = kind;
        m_queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
		return std::move(*this);
	}

	RenderPassBuilder& AutomaticQueueAssignment() & {
		m_queueAssignmentPolicy = QueueAssignmentPolicy::Automatic;
		return *this;
	}

	RenderPassBuilder AutomaticQueueAssignment() && {
		m_queueAssignmentPolicy = QueueAssignmentPolicy::Automatic;
        return std::move(*this);
    }


	RenderPassBuilder& RequireBackend(rhi::Backend backend) & { m_backendAffinity = { BackendAffinityStrength::Required, backend }; return *this; }
	RenderPassBuilder RequireBackend(rhi::Backend backend) && { m_backendAffinity = { BackendAffinityStrength::Required, backend }; return std::move(*this); }
	RenderPassBuilder& PreferBackend(rhi::Backend backend) & { m_backendAffinity = { BackendAffinityStrength::Preferred, backend }; return *this; }
	RenderPassBuilder PreferBackend(rhi::Backend backend) && { m_backendAffinity = { BackendAffinityStrength::Preferred, backend }; return std::move(*this); }
	RenderPassBuilder& RequireAPI(rhi::Backend backend) & { return RequireBackend(backend); }
	RenderPassBuilder RequireAPI(rhi::Backend backend) && { return std::move(*this).RequireBackend(backend); }
	RenderPassBuilder& PreferAPI(rhi::Backend backend) & { return PreferBackend(backend); }
	RenderPassBuilder PreferAPI(rhi::Backend backend) && { return std::move(*this).PreferBackend(backend); }
	RenderPassBuilder& RequireDevice(DeviceInstanceId device) & { m_backendAffinity = { BackendAffinityStrength::Required, rhi::Backend::Null, device }; return *this; }
	RenderPassBuilder RequireDevice(DeviceInstanceId device) && { m_backendAffinity = { BackendAffinityStrength::Required, rhi::Backend::Null, device }; return std::move(*this); }
	RenderPassBuilder& PreferDevice(DeviceInstanceId device) & { m_backendAffinity = { BackendAffinityStrength::Preferred, rhi::Backend::Null, device }; return *this; }
	RenderPassBuilder PreferDevice(DeviceInstanceId device) && { m_backendAffinity = { BackendAffinityStrength::Preferred, rhi::Backend::Null, device }; return std::move(*this); }

	RenderPassBuilder& WithExternalWaitBeforeTransitions(rhi::Timeline timeline, uint64_t value) & {
		params.externalWaitsBeforeTransitions.push_back({ timeline, value });
		return *this;
	}

	RenderPassBuilder WithExternalWaitBeforeTransitions(rhi::Timeline timeline, uint64_t value) && {
		params.externalWaitsBeforeTransitions.push_back({ timeline, value });
		return std::move(*this);
	}
	RenderPassBuilder& WithExternalWaitBindingBeforeTransitions(ExternalTimelineBinding binding) & { params.externalWaitBindingsBeforeTransitions.push_back(binding); return *this; }
	RenderPassBuilder WithExternalWaitBindingBeforeTransitions(ExternalTimelineBinding binding) && { params.externalWaitBindingsBeforeTransitions.push_back(binding); return std::move(*this); }

    auto const& DeclaredResourceIds() const { return _declaredIds; }
    // Whether the graph the pass is declared in has a resource by this name, for a use declared only when it does (an optional
    // shader interface resource).
    bool HasResource(ResourceIdentifier const& id) const { return graph && BuilderGraphAccess::HasResource(graph, id); }
    // The declaring pass's (RenderGraphPass::SetHostTag).
    uint64_t HostTag() const noexcept { return pass ? pass->HostTag() : 0; }

private:
    std::shared_ptr<ResourceUseLayout> resourceUses_ = std::make_shared<ResourceUseLayout>();
    struct AuthorState {
        RenderPassParameters params;
        std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> declaredIds;
        std::vector<ResolverSnapshot> resolverSnapshots;
    };

    RenderPassBuilder(RenderGraph* g, std::string name)
        : graph(g), passName(std::move(name)) {}

	// Copy and move constructors are default, but private
	RenderPassBuilder(const RenderPassBuilder&) = default;
	RenderPassBuilder(RenderPassBuilder&&) = default;

    // Same for assignment
	RenderPassBuilder& operator=(const RenderPassBuilder&) = default;
	RenderPassBuilder& operator=(RenderPassBuilder&&) = default;

    AuthorState CaptureAuthorState() && {
        return {
            std::move(params),
            std::move(_declaredIds),
            std::move(resolverSnapshots_)
        };
    }

    void RestoreAuthorState(AuthorState&& state) {
        params = std::move(state.params);
        _declaredIds = std::move(state.declaredIds);
        resolverSnapshots_ = std::move(state.resolverSnapshots);
    }

    template<DerivedRenderPass PassT, org::PassInputs InputsT, typename... StableCtorArgs>
    void Instantiate(InputsT&& inputs, StableCtorArgs&&... ctorArgs)
    {
        if (!built_)
        {
            built_ = true;
            pass = detail::MakePass<PassT>(
                std::forward<InputsT>(inputs),
                std::forward<StableCtorArgs>(ctorArgs)...);
        }

        pass->SetInputs(std::forward<InputsT>(inputs));
    }

    template<DerivedRenderPass PassT, typename... StableCtorArgs>
    void Instantiate(StableCtorArgs&&... ctorArgs)
    {
        Instantiate<PassT>(org::NoInputs{}, std::forward<StableCtorArgs>(ctorArgs)...);
    }

    void Finalize() override {
        if (!built_) return;

        auto authorState = std::move(*this).CaptureAuthorState();

        params = {}; // Rebuild pass-declared state from scratch each finalize.
        _declaredIds.clear();
        resolverSnapshots_.clear();

        RestoreAuthorState(std::move(authorState));

        {
            const ResolverCaptureScope captures;
            pass->DeclareResourceUsages(this);
        }

        params.isGeometryPass = m_isGeometryPass;
        params.mayNotWrite = params.mayNotWrite || m_mayNotWrite;
        params.recordAtExecution = m_recordAtExecution;
        params.keepOrder = params.keepOrder || m_keepOrder;
        params.preferredQueueKind = m_preferredQueueKind;
        params.queueAssignmentPolicy = m_queueAssignmentPolicy;
		params.backendAffinity = m_backendAffinity;
        params.identifierSet = _declaredIds;
        params.staticResourceRequirements = GatherResourceRequirements();

		const bool hasGraphicsOnlyOperations = !params.renderTargets.empty()
			|| !params.renderTargetClearResources.empty()
			|| !params.depthReadResources.empty()
			|| !params.depthReadWriteResources.empty()
			|| !params.depthStencilClearResources.empty()
			|| !params.indexBuffers.empty()
			|| !params.vertexBuffers.empty()
			|| !params.presentResources.empty();
		const bool hasShaderOperations = !params.shaderResources.empty()
			|| !params.constantBuffers.empty()
			|| !params.unorderedAccessViews.empty()
			|| !params.unorderedAccessClearViews.empty()
			|| !params.indirectArgumentBuffers.empty()
			|| !params.accelerationStructureBuilds.empty()
			|| !params.accelerationStructureReads.empty()
			|| !params.accelerationStructureBuildInputs.empty()
			|| !params.accelerationStructureBuildOutputs.empty();
		if (params.preferredQueueKind == QueueKind::Compute && hasGraphicsOnlyOperations)
			throw std::invalid_argument("Pass declares graphics-only operations but prefers the compute queue");
		if (params.preferredQueueKind == QueueKind::Copy && (hasGraphicsOnlyOperations || hasShaderOperations))
			throw std::invalid_argument("Pass declares non-copy operations but prefers the copy queue");

        BuilderGraphAccess::AddRenderPass(graph, pass, params, passName, TakeResolverSnapshots());
    }

    void Reset() override {
        resourceUses_ = std::make_shared<ResourceUseLayout>();
        built_ = false;
        pass = nullptr;
        params = {};
        _declaredIds.clear();
        resolverSnapshots_.clear();
        m_isGeometryPass = false;
        m_mayNotWrite = false;
        m_recordAtExecution = false;
        m_keepOrder = false;
		m_preferredQueueKind = QueueKind::Graphics;
		m_queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
		m_backendAffinity = {};
	}

    // Shader Resource
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addShaderResource(T&& x) {
    detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::ShaderResource, AccessToLayout(rhi::ResourceAccessType::ShaderResource, true), RenderSyncFromAccess(rhi::ResourceAccessType::ShaderResource)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.shaderResources, std::forward<T>(x));
		return *this;
	}
    template<class Range>
        requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addShaderResource(Range&& xs) {
        for (auto&& e : xs) {
            addShaderResource(std::forward<decltype(e)>(e));
        }
        return *this;
    }

    // Render target
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addRenderTarget(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::RenderTarget, AccessToLayout(rhi::ResourceAccessType::RenderTarget, true), RenderSyncFromAccess(rhi::ResourceAccessType::RenderTarget)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.renderTargets, std::forward<T>(x));
		return *this;
    }
    template<class Range>
		requires (std::ranges::range<Range>&&
	ResourceLike<std::ranges::range_value_t<Range>>)
		RenderPassBuilder& addRenderTarget(Range&& xs) {
		for (auto&& e : xs) {
			addRenderTarget(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addRenderTargetClear(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::RenderTargetClear, AccessToLayout(rhi::ResourceAccessType::RenderTargetClear, true), RenderSyncFromAccess(rhi::ResourceAccessType::RenderTargetClear)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.renderTargetClearResources, std::forward<T>(x));
        return *this;
    }
    template<class Range>
        requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addRenderTargetClear(Range&& xs) {
        for (auto&& e : xs) {
            addRenderTargetClear(std::forward<decltype(e)>(e));
        }
        return *this;
    }

    // Depth target
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addDepthReadWrite(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::DepthReadWrite, AccessToLayout(rhi::ResourceAccessType::DepthReadWrite, true), RenderSyncFromAccess(rhi::ResourceAccessType::DepthReadWrite)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.depthReadWriteResources, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
	ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addDepthReadWrite(Range&& xs) {
        for (auto&& e : xs) {
            addDepthReadWrite(std::forward<decltype(e)>(e));
        }
        return *this;
	}

	template<typename T>
    requires ResourceLike<T>
	RenderPassBuilder& addDepthStencilClear(T&& x) {
    detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::DepthStencilClear, AccessToLayout(rhi::ResourceAccessType::DepthStencilClear, true), RenderSyncFromAccess(rhi::ResourceAccessType::DepthStencilClear)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
    detail::AppendTrackedResource(graph, _declaredIds, params.depthStencilClearResources, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
	ResourceLike<std::ranges::range_value_t<Range>>)
    RenderPassBuilder& addDepthStencilClear(Range&& xs) {
    for (auto&& e : xs) {
        addDepthStencilClear(std::forward<decltype(e)>(e));
    }
    return *this;
	}

	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addDepthRead(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::DepthRead, AccessToLayout(rhi::ResourceAccessType::DepthRead, true), RenderSyncFromAccess(rhi::ResourceAccessType::DepthRead)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.depthReadResources, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addDepthRead(Range&& xs) {
        for (auto&& e : xs) {
            addDepthRead(std::forward<decltype(e)>(e));
        }
		return *this;
	}

    // Constant buffer
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addConstantBuffer(T&& x) {
    detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::ConstantBuffer, AccessToLayout(rhi::ResourceAccessType::ConstantBuffer, true), RenderSyncFromAccess(rhi::ResourceAccessType::ConstantBuffer)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.constantBuffers, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addConstantBuffer(Range&& xs) {
        for (auto&& e : xs) {
            addConstantBuffer(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    // Unordered access
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addUnorderedAccess(T&& x) {
    detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::UnorderedAccess, AccessToLayout(rhi::ResourceAccessType::UnorderedAccess, true), RenderSyncFromAccess(rhi::ResourceAccessType::UnorderedAccess)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.unorderedAccessViews, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addUnorderedAccess(Range&& xs) {
        for (auto&& e : xs) {
            addUnorderedAccess(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addUnorderedAccessClear(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::UnorderedAccessClear, AccessToLayout(rhi::ResourceAccessType::UnorderedAccessClear, true), RenderSyncFromAccess(rhi::ResourceAccessType::UnorderedAccessClear)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.unorderedAccessClearViews, std::forward<T>(x));
        return *this;
    }
    template<class Range>
        requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
    RenderPassBuilder& addUnorderedAccessClear(Range&& xs) {
        for (auto&& e : xs) {
            addUnorderedAccessClear(std::forward<decltype(e)>(e));
        }
        return *this;
    }

    // Acceleration structure storage
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addAccelerationStructureBuild(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{kAccelerationStructureBuildAccess, AccessToLayout(kAccelerationStructureBuildAccess, true), RenderSyncFromAccess(kAccelerationStructureBuildAccess)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.accelerationStructureBuilds, std::forward<T>(x));
        return *this;
    }
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addAccelerationStructureRead(T&& x) {
        constexpr auto read = rhi::ResourceAccessType::RaytracingAccelerationStructureRead;
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x, ResourceState{read, AccessToLayout(read, true), RenderSyncFromAccess(read)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.accelerationStructureReads, std::forward<T>(x));
        return *this;
    }
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addAccelerationStructureBuildInput(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x, kAccelerationStructureBuildInputState);
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.accelerationStructureBuildInputs, std::forward<T>(x));
        return *this;
    }
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addAccelerationStructureBuildOutput(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x, kAccelerationStructureBuildOutputState);
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.accelerationStructureBuildOutputs, std::forward<T>(x));
        return *this;
    }

    // Copy destination
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addCopyDest(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::CopyDest, AccessToLayout(rhi::ResourceAccessType::CopyDest, true), RenderSyncFromAccess(rhi::ResourceAccessType::CopyDest)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.copyTargets, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addCopyDest(Range&& xs) {
        for (auto&& e : xs) {
			addCopyDest(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    // Copy source
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addCopySource(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::CopySource, AccessToLayout(rhi::ResourceAccessType::CopySource, true), RenderSyncFromAccess(rhi::ResourceAccessType::CopySource)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.copySources, std::forward<T>(x));
		return *this;
	}
	template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addCopySource(Range&& xs) {
		for (auto&& e : xs) {
			addCopySource(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    // Indirect arguments
	template<typename T>
        requires ResourceLike<T>
	RenderPassBuilder& addIndirectArguments(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::IndirectArgument, AccessToLayout(rhi::ResourceAccessType::IndirectArgument, true), RenderSyncFromAccess(rhi::ResourceAccessType::IndirectArgument)});
    detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.indirectArgumentBuffers, std::forward<T>(x));
		return *this;
	}

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addIndexBuffer(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::IndexBuffer, AccessToLayout(rhi::ResourceAccessType::IndexBuffer, true), RenderSyncFromAccess(rhi::ResourceAccessType::IndexBuffer)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.indexBuffers, std::forward<T>(x));
        return *this;
    }

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addVertexBuffer(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::VertexBuffer, AccessToLayout(rhi::ResourceAccessType::VertexBuffer, true), RenderSyncFromAccess(rhi::ResourceAccessType::VertexBuffer)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.vertexBuffers, std::forward<T>(x));
        return *this;
    }
	template <class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addIndirectArguments(Range&& xs) {
        for (auto&& e : xs) {
			addIndirectArguments(std::forward<decltype(e)>(e));
		}
		return *this;
	}

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addPresent(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::Present, AccessToLayout(rhi::ResourceAccessType::Present, true), RenderSyncFromAccess(rhi::ResourceAccessType::Present)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.presentResources, std::forward<T>(x));
        return *this;
    }

	template <class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
    RenderPassBuilder& addPresent(Range&& xs) {
        for (auto&& e : xs) {
            addPresent(std::forward<decltype(e)>(e));
        }
        return *this;
    }

    // Legacy interop resources
    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addLegacyInterop(T&& x) {
        detail::TrackResolverDeclaration(graph, resolverSnapshots_, x,
            ResourceState{rhi::ResourceAccessType::Common, AccessToLayout(rhi::ResourceAccessType::Common, true), RenderSyncFromAccess(rhi::ResourceAccessType::Common)});
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendTrackedResource(graph, _declaredIds, params.legacyInteropResources, std::forward<T>(x));
        return *this;
    }
    template<class Range>
		requires (std::ranges::range<Range>&&
    ResourceLike<std::ranges::range_value_t<Range>>)
        RenderPassBuilder& addLegacyInterop(Range&& xs) {
        for (auto&& e : xs) {
            addLegacyInterop(std::forward<decltype(e)>(e));
        }
        return *this;
	}

    template<typename T>
        requires ResourceLike<T>
    RenderPassBuilder& addInternalTransition(T&& x, ResourceState exitState)& {
        detail::MaybeTrackResolverSnapshot(graph, resolverSnapshots_, x);
        detail::TrackFeatureDomainActivation(params.activeFeatureDomains, x);
        detail::AppendInternalTransition(graph, _declaredIds, params.internalTransitions, std::forward<T>(x), exitState);
        return *this;
    }

    void addActiveFeatureDomain(const FeatureDomainIdentifier& domain) {
        params.activeFeatureDomains.insert(domain);
    }

    void addActiveFeatureDomain(FeatureDomainIdentifier&& domain) {
        params.activeFeatureDomains.insert(std::move(domain));
    }

    void addActiveFeatureDomain(const char* domain) {
        if (domain) {
            params.activeFeatureDomains.insert(FeatureDomainIdentifier{ domain });
        }
    }

    void addActiveFeatureDomain(std::string_view domain) {
        params.activeFeatureDomains.insert(FeatureDomainIdentifier{ domain });
    }

    template<class S>
        requires (detail::StringLike<S> && !std::is_same_v<std::remove_cvref_t<S>, const char*> && !std::is_same_v<std::remove_cvref_t<S>, char*>)
    void addActiveFeatureDomain(S&& domain) {
        params.activeFeatureDomains.insert(FeatureDomainIdentifier{ std::string_view{ std::forward<S>(domain) } });
    }

	template <class Range>
		requires (std::ranges::range<Range>&&
    std::is_same_v<std::ranges::range_value_t<Range>, ResourceIdentifierAndRange>)
        RenderPassBuilder& addInternalTransition(Range&& xs, ResourceState exitState) {
        for (auto&& e : xs) {
            addInternalTransition(std::forward<decltype(e)>(e), exitState);
        }
        return *this;
	}

    std::vector<ResourceRequirement> GatherResourceRequirements() const {
        auto requirements = GatherAccessRequirements();
        if (params.accelerationStructureBuildInputs.empty() && params.accelerationStructureBuildOutputs.empty()) return requirements;
        // Build stage uses carry their own sync, so they are a resource's only use in the pass.
        auto build = detail::BuildRequirements(
            [](rhi::ResourceAccessType) { return kAccelerationStructureBuildStageSync; },
            std::pair{ std::cref(params.accelerationStructureBuildInputs), rhi::ResourceAccessType::ShaderResource },
            std::pair{ std::cref(params.accelerationStructureBuildOutputs), rhi::ResourceAccessType::UnorderedAccess });
        for (const auto& requirement : build) {
            const uint64_t id = requirement.resourceHandleAndRange.resource.GetGlobalResourceID();
            if (std::any_of(requirements.begin(), requirements.end(), [&](const auto& other) { return other.resourceHandleAndRange.resource.GetGlobalResourceID() == id; }))
                throw std::invalid_argument("A resource with an acceleration structure build stage use has no other use in the pass");
        }
        requirements.insert(requirements.end(), build.begin(), build.end());
        return requirements;
    }

    std::vector<ResourceRequirement> GatherAccessRequirements() const {
        return detail::BuildRequirements(
            [](rhi::ResourceAccessType access) { return RenderSyncFromAccess(access); },
            std::pair{ std::cref(params.shaderResources), rhi::ResourceAccessType::ShaderResource },
            std::pair{ std::cref(params.constantBuffers), rhi::ResourceAccessType::ConstantBuffer },
            std::pair{ std::cref(params.renderTargets), rhi::ResourceAccessType::RenderTarget },
            std::pair{ std::cref(params.renderTargetClearResources), rhi::ResourceAccessType::RenderTargetClear },
            std::pair{ std::cref(params.depthReadResources), rhi::ResourceAccessType::DepthRead },
            std::pair{ std::cref(params.depthReadWriteResources), rhi::ResourceAccessType::DepthReadWrite },
            std::pair{ std::cref(params.depthStencilClearResources), rhi::ResourceAccessType::DepthStencilClear },
            std::pair{ std::cref(params.unorderedAccessViews), rhi::ResourceAccessType::UnorderedAccess },
            std::pair{ std::cref(params.unorderedAccessClearViews), rhi::ResourceAccessType::UnorderedAccessClear },
            std::pair{ std::cref(params.copySources), rhi::ResourceAccessType::CopySource },
            std::pair{ std::cref(params.copyTargets), rhi::ResourceAccessType::CopyDest },
            std::pair{ std::cref(params.accelerationStructureBuilds), kAccelerationStructureBuildAccess },
            std::pair{ std::cref(params.accelerationStructureReads), rhi::ResourceAccessType::RaytracingAccelerationStructureRead },
            std::pair{ std::cref(params.indirectArgumentBuffers), rhi::ResourceAccessType::IndirectArgument },
            std::pair{ std::cref(params.indexBuffers), rhi::ResourceAccessType::IndexBuffer },
            std::pair{ std::cref(params.vertexBuffers), rhi::ResourceAccessType::VertexBuffer },
                std::pair{ std::cref(params.presentResources), rhi::ResourceAccessType::Present },
            std::pair{ std::cref(params.legacyInteropResources), rhi::ResourceAccessType::Common });
    }

    // storage
    RenderGraph*             graph;
    std::string              passName;
    RenderPassParameters     params;
	std::shared_ptr<RenderPass> pass;
    bool built_ = false;
    bool m_isGeometryPass = false;
    bool m_mayNotWrite = false;
    bool m_recordAtExecution = false;
    bool m_keepOrder = false;
	QueueKind m_preferredQueueKind = QueueKind::Graphics;
    QueueAssignmentPolicy m_queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
	BackendAffinity m_backendAffinity{};
    std::unordered_set<ResourceIdentifier, ResourceIdentifier::Hasher> _declaredIds;
    std::vector<ResolverSnapshot> resolverSnapshots_;

    friend class RenderGraph; // Allow RenderGraph to create instances of this builder
};

} // namespace org
