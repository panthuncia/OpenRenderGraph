#include "Render/PublicationBindingBundle.h"
#include "Resources/BackedResource.h"
#include "Resources/GloballyIndexedResource.h"
#include "Resources/Resource.h"
#include "Resources/DynamicResource.h"
#include <BasicTelemetry/Tracy.h>
#include <stdexcept>
#include <cstdlib>
#include <mutex>
#include <ostream>
#include <algorithm>
#include <tuple>

namespace org {
PublicationBindingBundle::PublicationBindingBundle(std::vector<Snapshot> bindings,
    std::vector<std::shared_ptr<const void>> semanticOwners,
    std::vector<std::shared_ptr<const PublicationBindingBundle>> parents)
    : m_bindings(std::move(bindings)), m_semanticOwners(std::move(semanticOwners)), m_parents(std::move(parents)) {
    for (size_t i = 0; i < m_bindings.size(); ++i) {
        const auto& binding = m_bindings[i];
        if (!binding || !binding->resource.GetHandle().valid() || !binding->allocationOwner)
            throw std::invalid_argument("Publication has an unowned resource binding");
        if (!m_indices.emplace(binding->resourceID, i).second)
            throw std::invalid_argument("Publication has duplicate resource bindings");
        const auto handle = binding->resource.GetHandle();
        m_nativeIndices.emplace((uint64_t{handle.generation} << 32) | handle.index, i);
    }
}
const PublicationBindingBundle::Snapshot* PublicationBindingBundle::Find(uint64_t id) const noexcept {
    const auto found = m_indices.find(id);
    if (found != m_indices.end()) return &m_bindings[found->second];
    for (const auto& parent : m_parents) if (parent)
        if (const auto* binding = parent->Find(id)) return binding;
    return nullptr;
}
const PublicationBindingBundle::Snapshot* PublicationBindingBundle::FindNative(rhi::ResourceHandle resource,
    const BindlessResourceViews* views) const noexcept {
    const auto [begin, end] = m_nativeIndices.equal_range((uint64_t{resource.generation} << 32) | resource.index);
    for (auto found = begin; found != end; ++found)
        if (m_bindings[found->second]->views.get() == views) return &m_bindings[found->second];
    for (const auto& parent : m_parents) if (parent)
        if (const auto* binding = parent->FindNative(resource, views)) return binding;
    return nullptr;
}
uint32_t ResourceBindingSnapshot::VersionReferences() const noexcept {
    if (!backingVersion) return 0;
    const auto same = [&](const std::shared_ptr<const void>& other) { return other && !other.owner_before(backingVersion) && !backingVersion.owner_before(other); };
    const uint32_t owners = (same(allocationOwner) ? 1u : 0u) + (same(descriptorOwner) ? 1u : 0u);
    // The recording owner is the version itself, or holds both owners (Capture).
    return 1 + owners + (same(recordingOwner) ? 1u : recordingOwner ? owners : 0u);
}

PublicationBindingBundle::Snapshot PublicationBindingBundle::Capture(Resource& resource) {
    if (auto* dynamic = dynamic_cast<DynamicResource*>(&resource)) {
        auto concrete = dynamic->GetResource();
        return concrete ? Capture(*concrete) : Snapshot{};
    }
    auto result = std::make_shared<ResourceBindingSnapshot>();
    result->resourceID = resource.GetGlobalResourceID();
    result->externallyImmutable = resource.GetGraphOwnership() == Resource::GraphOwnership::ExternalImmutableShaderResource;
    // Held until everything of the resource is captured: a commit may move it on the render thread meanwhile, and a re-placement
    // would pair this allocation with no views, or with the next backing's.
    std::unique_lock<std::recursive_mutex> backingLock;
    auto* owner = dynamic_cast<BackingVersionOwner*>(&resource);
    if (owner)
        if (auto* mutex = owner->BackingMutex()) backingLock = std::unique_lock(*mutex);
    resource.TryGetRHIResourceDesc(result->description);
    if (auto set = resource.AcquireAPIRepresentationSet();
        set && !set->devices.empty() && set->devices.front() && set->devices.front()->resource) {
        // Explicit per-device representations (multi-device) replace the backing. The primary device's representation is the
        // resource. The published set owns every device's representation and is the allocation's identity: slots of one
        // resource captured at different times must name the same owner. Representations placed in a shared alias pool are
        // aliased like a placed backing: they enter every execution undefined, and the alias ledger orders their range.
        const auto& devices = set->devices;
        const auto& primary = devices.front();
        result->representations.resize(devices.size());
        for (size_t index = 0; index < devices.size(); ++index)
            if (devices[index] && devices[index]->resource) result->representations[index] = devices[index]->resource.Get();
        result->resource = primary->resource.Get();
        result->backingGeneration = primary->backingGeneration;
        result->aliasHeap = set->placement.heap;
        result->aliasPoolID = set->placement.poolID;
        result->aliasOffset = set->placement.offset;
        result->aliasSize = set->placement.size;
        result->allocationOwner = std::move(set);
    } else if (owner) {
        auto [version, views] = owner->CaptureBacking();
        if (!version) return {};
        const auto& allocation = version->allocation;
        result->resource = allocation.resource;
        result->backingGeneration = allocation.generation;
        result->aliasHeap = allocation.aliasHeap;
        result->aliasPoolID = allocation.aliasPoolID;
        result->aliasOffset = allocation.aliasOffset;
        result->aliasSize = allocation.aliasSize;
        result->backingVersion = version;
        // The version owns the slots too.
        if (views) result->descriptorOwner = version;
        result->views = std::move(views);
        result->allocationOwner = std::move(version);
    } else {
        result->resource = resource.GetAPIResource();
        result->allocationOwner = resource.weak_from_this().lock();
        const auto handle = result->resource.GetHandle();
        result->backingGeneration = (uint64_t{handle.generation} << 32) | handle.index;
    }
    if (!result->resource.GetHandle().valid() || !result->allocationOwner) return {};
    result->semanticConsumer = resource.CaptureSemanticConsumerLease();
    if (auto* indexed = result->backingVersion ? nullptr : dynamic_cast<GloballyIndexedResource*>(&resource)) {
        result->views = indexed->CaptureBindlessViews();
        result->descriptorOwner = indexed->CaptureDescriptorOwnership();
    }
    result->bindingTable = resource.GetBindingTableVersion();
    const bool oneOwner = !result->bindingTable && (!result->descriptorOwner || result->descriptorOwner == result->allocationOwner);
    if (oneOwner) result->recordingOwner = result->allocationOwner;
    else result->recordingOwner = std::make_shared<const std::tuple<std::shared_ptr<const void>, std::shared_ptr<const void>,
        std::shared_ptr<const BindingTableVersion>>>(result->allocationOwner, result->descriptorOwner, result->bindingTable);
    return result;
}
}
