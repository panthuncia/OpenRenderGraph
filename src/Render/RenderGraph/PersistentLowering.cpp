#include "PersistentLowering.h"
#include "Render/Runtime/IRenderGraphSettingsService.h"

#include "Interfaces/IResourceResolver.h"
#include "Render/QueueRegistry.h"
#include "Render/ResourceRequirements.h"
#include "Resources/DynamicResource.h"
#include "Resources/GloballyIndexedResource.h"
#include "Resources/PixelBuffer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace org::lowering {

using compiler::CompileRange;
using compiler::CompileResourceShape;
using compiler::CompileResourceState;

Resource* UnwrapDynamic(Resource* resource) noexcept {
	while (resource) {
		if (auto* dynamic = dynamic_cast<DynamicResource*>(resource)) {
			auto backing = dynamic->GetResource();
			if (!backing) return nullptr;
			resource = backing.get();
			continue;
		}
		return resource;
	}
	return nullptr;
}

const IVersionedResource* PreparedVersions(const IResourceResolver* resolver) noexcept {
	const auto* versioned = dynamic_cast<const IVersionedResource*>(resolver);
	return versioned && !versioned->LateBound() ? versioned : nullptr;
}

bool ConcurrentlyShared(const Resource& resource) {
	rhi::ResourceDesc description{};
	return resource.TryGetRHIResourceDesc(description) && description.queueSharing == rhi::QueueSharing::Concurrent;
}

CompileResourceShape ShapeOf(const Resource& resource) {
	const auto* concrete = UnwrapDynamic(const_cast<Resource*>(&resource));
	if (const auto* texture = dynamic_cast<const PixelBuffer*>(concrete); texture && !texture->IsMaterialized()) {
		const auto& desc = texture->GetDescription();
		const uint32_t slices = desc.isCubemap ? 6u * desc.arraySize : (desc.isArray ? desc.arraySize : 1u);
		uint32_t mips = 1;
		if (!desc.imageDimensions.empty()) {
			if (slices > 0 && desc.imageDimensions.size() > slices && desc.imageDimensions.size() % slices == 0)
				mips = static_cast<uint32_t>(desc.imageDimensions.size() / slices);
			else if (desc.generateMipMaps)
				mips = static_cast<uint32_t>(std::floor(std::log2((std::max)(desc.imageDimensions[0].width, desc.imageDimensions[0].height)))) + 1;
		}
		return {(std::max)(1u, mips), (std::max)(1u, slices), resource.HasLayout(), resource.CommonLayoutOnly()};
	}
	return {(std::max)(1u, resource.GetMipLevels()), (std::max)(1u, resource.GetArraySize()), resource.HasLayout(), resource.CommonLayoutOnly()};
}

CompileResourceState LowerState(const ResourceState& state) {
	return {static_cast<uint64_t>(state.access), static_cast<uint64_t>(state.layout),
		static_cast<uint64_t>(state.sync), rhi::AccessTypeIsWriteType(state.access)};
}

std::optional<CompileRange> LowerRange(const RangeSpec& spec, CompileResourceShape shape) {
	const auto resolved = ResolveRangeSpec(spec, shape.mips, shape.slices);
	if (resolved.isEmpty()) return std::nullopt;
	return CompileRange{resolved.firstMip, resolved.mipCount, resolved.firstSlice, resolved.sliceCount};
}

std::optional<RenderGraph::ResolverGroupPlan> PlanResolverGroups(const RenderGraph::PassAndResources& pass) {
	using Template = ResolverSnapshot::RequirementTemplate;
	if (pass.resolverSnapshots.empty()) return std::nullopt;
	std::unordered_map<uint64_t, std::vector<Template>> templatesByResource;
	templatesByResource.reserve(pass.resources.staticResourceRequirements.size());
	for (const auto& requirement : pass.resources.staticResourceRequirements)
		templatesByResource[requirement.resourceHandleAndRange.resource.GetGlobalResourceID()].push_back(
			{.range = requirement.resourceHandleAndRange.range, .state = requirement.state});
	RenderGraph::ResolverGroupPlan plan;
	for (const auto& snapshot : pass.resolverSnapshots) {
		// A versioned resource's uses are lowered as direct uses of its own slot, never as a group.
		if (PreparedVersions(snapshot.resolver.get())) {
			plan.templates.emplace_back();
			continue;
		}
		std::vector<uint64_t> resourceIDs;
		if (snapshot.state && snapshot.state->resources)
			for (const auto& resource : *snapshot.state->resources) resourceIDs.push_back(resource ? resource->GetGlobalResourceID() : 0u);
		if (snapshot.hasUnclassifiedDeclaration) return std::nullopt;
		auto templates = snapshot.declaredRequirementTemplates;
		if (std::ranges::any_of(templates, [](const Template& t) { return t.state.access == rhi::ResourceAccessType::Common; }))
			return std::nullopt;
		if (resourceIDs.empty()) {
			// Without concrete subresource dimensions, several authored uses may overlap or merge.
			if (templates.size() != 1) return std::nullopt;
			plan.templates.push_back(std::move(templates));
			continue;
		}
		for (const auto id : resourceIDs)
			if (!plan.memberIDs.insert(id).second) return std::nullopt; // A resource of two resolvers.
		const auto first = templatesByResource.find(resourceIDs.front());
		if (first == templatesByResource.end() || first->second.empty()) return std::nullopt;
		// The pass's requirements for the resolver's resources are the result of merging its declarations of them. Several
		// uses of one resolver can merge into fewer requirements than were declared. An example is indirect arguments plus a
		// shader read. The members' requirements are the recipe. So such a pass is still lowered as a group, and every
		// preparation re-resolves it under its own capture context. If it were lowered as direct entries, a preparation for
		// another version, such as a revision's, would bind the version that was current when the pass was lowered.
		if (templates.size() != first->second.size()) templates = first->second;
		for (const auto id : resourceIDs) {
			const auto found = templatesByResource.find(id);
			if (found == templatesByResource.end() || found->second.size() != templates.size()) return std::nullopt;
			for (size_t i = 0; i < templates.size(); ++i)
				if (!(found->second[i].range == templates[i].range) || !(found->second[i].state == templates[i].state)
					|| found->second[i].state.sync != templates[i].state.sync)
					return std::nullopt;
		}
		plan.templates.push_back(std::move(templates));
	}
	return plan;
}

std::array<uint64_t, 5> FingerprintParts(const LoweredPass& lowered) {
	auto hashUse = [](const LoweredUse& use) {
		uint64_t h = 0x9e3779b97f4a7c15ull;
		auto mix = [&](uint64_t value) { h ^= value + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
		mix(use.resourceID); mix(use.range.mip); mix(use.range.mips); mix(use.range.slice); mix(use.range.slices);
		mix(use.state.access); mix(use.state.layout); mix(use.state.sync); mix(use.state.write);
		return h;
	};
	auto hashTemplate = [](const std::pair<CompileRange, CompileResourceState>& request) {
		uint64_t h = 0x7f4a7c159e3779b9ull;
		auto mix = [&](uint64_t value) { h ^= value + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
		const auto& [range, state] = request;
		mix(range.mip); mix(range.mips); mix(range.slice); mix(range.slices);
		mix(state.access); mix(state.layout); mix(state.sync); mix(state.write);
		return h;
	};
	std::vector<uint64_t> parts;
	const auto& d = lowered.declaration;
	parts.push_back(d.backend); parts.push_back(d.preferredQueueSlot); parts.push_back(d.forceBatchIsolation ? 1 : 0);
	parts.push_back(d.recordAtExecution ? 1 : 0);
	parts.push_back(d.mayNotWrite ? 0x200 : 0);
	parts.push_back(d.keepOrder ? 0x400 : 0);
	{
		auto slots = d.compatibleQueueSlots; std::sort(slots.begin(), slots.end());
		for (auto slot : slots) parts.push_back(0x100 + slot);
	}
	std::vector<uint64_t> entries, exits, groups;
	for (const auto& use : lowered.entries) entries.push_back(hashUse(use));
	for (const auto& use : lowered.exits) exits.push_back(hashUse(use));
	for (const auto& group : lowered.groups) {
		std::vector<uint64_t> templates;
		for (const auto& request : group.templates) templates.push_back(hashTemplate(request));
		std::sort(templates.begin(), templates.end());
		uint64_t h = reinterpret_cast<uintptr_t>(group.key.get());
		h ^= (uint64_t{group.shape.mips} << 40) ^ (uint64_t{group.shape.slices} << 20) ^ (group.shape.hasLayout ? 1 : 0);
		for (auto t : templates) h ^= t + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
		groups.push_back(h);
	}
	std::sort(entries.begin(), entries.end()); std::sort(exits.begin(), exits.end()); std::sort(groups.begin(), groups.end());
	entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
	const auto hashAll = [](uint64_t seed, const std::vector<uint64_t>& values) {
		uint64_t h = 0xcbf29ce484222325ull ^ seed;
		for (auto v : values) { h ^= v; h *= 0x100000001b3ull; h ^= h >> 29; }
		return h;
	};
	std::vector<uint64_t> views;
	if (lowered.resourceUses) for (const auto& group : lowered.resourceUses->resolverViews) {
		views.push_back(reinterpret_cast<uintptr_t>(group.identity.get()));
		for (const auto view : group.views) {
			views.push_back(static_cast<uint64_t>(view.kind)); views.push_back(view.variant);
			views.push_back(view.mip); views.push_back(view.slice);
		}
		views.push_back(UINT64_MAX);
	}
	return {hashAll(0xE0, parts), hashAll(0xE1, entries), hashAll(0xE2, exits), hashAll(0xE3, groups), hashAll(0xE4, views)};
}

std::string DescribeDeclaration(const LoweredPass& lowered) {
	const auto& d = lowered.declaration;
	std::string slots;
	for (const auto slot : d.compatibleQueueSlots) slots += std::to_string(slot) + ",";
	return "backend=" + std::to_string(d.backend) + " preferred=" + std::to_string(d.preferredQueueSlot) + " slots=" + slots
		+ " isolated=" + std::to_string(d.forceBatchIsolation) + " atExecution=" + std::to_string(d.recordAtExecution)
		+ " mayNotWrite=" + std::to_string(d.mayNotWrite) + " keepOrder=" + std::to_string(d.keepOrder);
}

const char* FingerprintPartName(size_t part) noexcept {
	static constexpr const char* names[] = {"declaration", "entries", "exits", "groups", "group views"};
	return part < std::size(names) ? names[part] : "?";
}

uint64_t FingerprintLowering(const LoweredPass& lowered, bool layoutUses) {
	uint64_t h = 0xcbf29ce484222325ull;
	auto fold = [&](uint64_t value) { h ^= value; h *= 0x100000001b3ull; h ^= h >> 29; };
	for (const auto part : FingerprintParts(lowered)) fold(part);
	if (lowered.resourceUses && layoutUses) for (const auto& use : lowered.resourceUses->uses) {
		fold(use.resolverIdentity ? reinterpret_cast<uintptr_t>(use.resolverIdentity.get())
			: lowered.rebindable ? 0 : use.binding.registryResourceID);
		fold(static_cast<uint64_t>(use.state.access));
		for (const auto view : use.requiredViews) {
			fold(static_cast<uint64_t>(view.kind)); fold(view.variant); fold(view.mip); fold(view.slice);
		}
		fold(UINT64_MAX);
	}
	return h;
}

LoweredPass LowerPass(RenderGraph& graph, ResourceRegistry& registry, const QueueRegistry& queues,
	rhi::Backend primaryBackend, const RenderGraph::PassAndResources& pass, RenderGraph::PassType type) {
	LoweredPass result;
	result.resourceUses = pass.pass->ResourceUses();
	result.declaredBindings = pass.pass->DeclaredBindings();
	auto& declaration = result.declaration;
	const auto& resources = pass.resources;
	std::vector<uint32_t> compatible;
	auto kindCompatible = [&](QueueKind kind) {
		switch (type) {
		case RenderGraph::PassType::Render: return kind == QueueKind::Graphics;
		default: return true;
		}
	};
	// Without async compute (OpenRenderGraphSettings::useAsyncCompute), the graphics queue runs the compute queue's passes.
	const auto* settings = graph.GetRenderGraphSettingsService();
	const bool asyncCompute = !settings || settings->GetUseAsyncCompute();
	const auto preferredKind = resources.preferredQueueKind == QueueKind::Compute && !asyncCompute ? QueueKind::Graphics : resources.preferredQueueKind;
	for (size_t slot = 0; slot < queues.SlotCount(); ++slot) {
		const auto index = static_cast<QueueSlotIndex>(static_cast<uint8_t>(slot));
		if (!queues.IsAutoAssignable(index)) continue;
		const auto kind = queues.GetKind(index);
		if (kind == QueueKind::Compute && !asyncCompute) continue;
		const bool automatic = resources.queueAssignmentPolicy == QueueAssignmentPolicy::Automatic && kindCompatible(kind);
		if (!automatic && kind != preferredKind) continue;
		// A kind without a queue of its own runs on the queue the device aliases it to, in that queue's slot.
		const auto physical = static_cast<uint32_t>(ToUnderlying(queues.PhysicalSlot(index)));
		if (std::find(compatible.begin(), compatible.end(), physical) == compatible.end()) compatible.push_back(physical);
	}
	// A pass pinned to a named queue (ExternalPassDesc::queueName) runs there alone, whatever that queue's scheduling policy.
	if (!resources.queueName.empty()) {
		const auto named = queues.FindNamedOwnedSlot(resources.preferredQueueKind, resources.queueName);
		if (ToUnderlying(named) < queues.SlotCount()) compatible = {static_cast<uint32_t>(ToUnderlying(named))};
	}
	// Pick the pass's device. It is the primary device unless the pass's backend affinity names another one. A preferred
	// device falls back to the primary when it is not available.
	const auto& affinity = resources.backendAffinity;
	auto onDevice = [&](auto&& accept) {
		std::vector<uint32_t> kept;
		for (const auto slot : compatible) if (accept(static_cast<QueueSlotIndex>(static_cast<uint8_t>(slot)))) kept.push_back(slot);
		return kept;
	};
	auto primary = [&](QueueSlotIndex slot) { return queues.GetBackendInstance(slot) == BackendInstanceId::Primary; };
	if (affinity.strength == BackendAffinityStrength::Primary) compatible = onDevice(primary);
	else {
		auto kept = onDevice([&](QueueSlotIndex slot) {
			return affinity.device ? queues.GetBackendInstance(slot) == *affinity.device : queues.GetBackend(slot) == affinity.backend;
		});
		if (kept.empty() && affinity.strength == BackendAffinityStrength::Required)
			throw std::runtime_error("Persistent lowering: pass '" + pass.name + "' requires an unavailable backend");
		compatible = kept.empty() ? onDevice(primary) : std::move(kept);
	}
	if (compatible.empty()) compatible.push_back(static_cast<uint32_t>(preferredKind));
	const auto device = queues.SlotCount() != 0
		? queues.GetBackendInstance(static_cast<QueueSlotIndex>(static_cast<uint8_t>(compatible.front()))) : BackendInstanceId::Primary;
	result.device = device;
	// Find the device's graphics slot. A pass that may not leave graphics is routed there.
	uint32_t graphicsSlot = 0;
	for (size_t slot = 0; slot < queues.SlotCount(); ++slot) {
		const auto index = static_cast<QueueSlotIndex>(static_cast<uint8_t>(slot));
		if (queues.GetBackendInstance(index) == device && queues.GetKind(index) == QueueKind::Graphics) { graphicsSlot = static_cast<uint32_t>(slot); break; }
	}
	const bool d3d12OwnedQueueTransfers = queues.SlotCount() != 0
		&& queues.GetBackend(static_cast<QueueSlotIndex>(static_cast<uint8_t>(graphicsSlot))) == rhi::Backend::D3D12;
	declaration.compatibleQueueSlots = compatible;
	declaration.preferredQueueSlot = compatible.front();
	declaration.backend = static_cast<uint32_t>(queues.SlotCount() != 0
		? queues.GetBackend(static_cast<QueueSlotIndex>(static_cast<uint8_t>(graphicsSlot))) : primaryBackend);
	// A pass recorded at execution goes in a batch with only such passes. The host's execution records that batch. The other
	// batches are recorded ahead of time.
	declaration.recordAtExecution = pass.recordAtExecution || resources.recordAtExecution;
	declaration.mayNotWrite = resources.mayNotWrite;
	// The pass's own waits. A resolver group's waits are not part of the declaration: every preparation takes the group's
	// current ones. A resolver lowered as direct uses has no group, so its waits at declaration are added below.
	result.explicitWaits = pass.explicitExternalWaitsBeforeTransitions;
	const auto addSnapshotWaits = [&](const ResolverSnapshot& snapshot) {
		if (snapshot.state && snapshot.state->waits)
			result.explicitWaits.insert(result.explicitWaits.end(), snapshot.state->waits->begin(), snapshot.state->waits->end());
	};

	auto resolve = [&](const ResourceRegistry::RegistryHandle& handle) -> Resource* {
		return handle.IsEphemeral() ? handle.GetEphemeralPtr() : registry.Resolve(handle);
	};
	// The versioned resources the pass declares, by the version this declaration resolved each one to.
	std::unordered_map<const Resource*, std::pair<std::shared_ptr<const IVersionedResource>, std::shared_ptr<Resource>>> versionedByMember;
	for (const auto& snapshot : pass.resolverSnapshots) {
		if (!PreparedVersions(snapshot.resolver.get()) || !snapshot.state || !snapshot.state->resources) continue;
		const std::shared_ptr<const IResourceResolver> clone = snapshot.resolver->Clone();
		const std::shared_ptr<const IVersionedResource> versioned(clone, PreparedVersions(clone.get()));
		for (const auto& member : *snapshot.state->resources) if (member) versionedByMember.emplace(member.get(), std::pair{versioned, member});
	}
	// A use of a versioned resource, or of the swapchain, goes to the resource's own slot.
	const auto makeUse = [&](Resource* resource, CompileRange range, CompileResourceState state) {
		LoweredUse lowered{resource->GetSchedulingResourceID(), resource, range, state};
		if (const auto found = versionedByMember.find(resource); found != versionedByMember.end()) {
			lowered.versioned = found->second.first;
			lowered.owner = found->second.second;
		} else if (graph.IsSwapchainResource(resource)) {
			lowered.versioned = graph.SwapchainVersions();
		}
		if (lowered.versioned) lowered.resourceID = lowered.versioned->SlotID();
		return lowered;
	};
	auto lowerRequirement = [&](const ResourceRequirement& requirement) {
		auto* resource = resolve(requirement.resourceHandleAndRange.resource);
		if (!resource) throw std::runtime_error("Persistent lowering: pass '" + pass.name + "' declares an unresolvable resource");
		const auto range = LowerRange(requirement.resourceHandleAndRange.range, ShapeOf(*resource));
		if (!range) return;
		result.entries.push_back(makeUse(resource, *range, LowerState(requirement.state)));
	};
	// Every requirement the pass declared, including resolver members and the old compiler's requirement blocks.
	const auto requirements = GetFrameRequirementsSpan(resources);
	const auto& plan = pass.resolverGroupPlan;
	if (plan && plan->templates.size() == pass.resolverSnapshots.size()) {
		for (const auto& requirement : requirements)
			if (!plan->memberIDs.contains(requirement.resourceHandleAndRange.resource.GetGlobalResourceID())) lowerRequirement(requirement);
		for (size_t i = 0; i < pass.resolverSnapshots.size(); ++i) {
			const auto& snapshot = pass.resolverSnapshots[i];
			if (PreparedVersions(snapshot.resolver.get())) continue;  // its requirements were lowered above
			LoweredGroup group;
			// The declaration's own capture. Its uses name these members.
			const auto& state = snapshot.state;
			group.key = snapshot.DependencyIdentity();
			group.resolver = snapshot.resolver ? snapshot.resolver->Clone() : nullptr;
			if (state) {
				group.identity = state->resourceSetIdentity;
				group.waitRevision = state->waitRevision;
				if (state->waits) group.waits = *state->waits;
			}
			std::optional<CompileResourceShape> shape;
			if (state && state->resources) for (const auto& member : *state->resources) {
				if (!member) continue;
				const auto memberShape = ShapeOf(*member);
				if (!shape) shape = memberShape;
				else if (*shape != memberShape) group.uniform = false;
				group.members.emplace_back(member->GetSchedulingResourceID(), member);
			}
			group.shape = shape.value_or(CompileResourceShape{1, 1, false});
			for (const auto& request : plan->templates[i]) {
				const auto range = LowerRange(request.range, group.shape);
				if (!range) { group.uniform = false; continue; }
				group.templates.emplace_back(*range, LowerState(request.state));
			}
			if (group.uniform && group.key && group.resolver && !group.templates.empty()) { result.groups.push_back(std::move(group)); continue; }
			// The members have mixed shapes. So they are declared as direct entries, and the resolver is polled for a
			// new set.
			if (snapshot.resolver)
				result.directResolvers.emplace_back(snapshot.resolver->Clone(), state ? state->resourceSetIdentity : ResolverResourceSetIdentity{});
			addSnapshotWaits(snapshot);
			for (const auto& [id, member] : group.members)
				for (const auto& request : plan->templates[i]) {
					const auto range = LowerRange(request.range, ShapeOf(*member));
					if (range) result.entries.push_back({id, member.get(), *range, LowerState(request.state), member});
				}
		}
	} else {
		for (const auto& requirement : requirements) lowerRequirement(requirement);
		std::unordered_map<const Resource*, std::shared_ptr<Resource>> owners;
		for (const auto& snapshot : pass.resolverSnapshots) {
			if (!snapshot.resolver || PreparedVersions(snapshot.resolver.get())) continue;
			const auto& state = snapshot.state;
			addSnapshotWaits(snapshot);
			result.directResolvers.emplace_back(snapshot.resolver->Clone(), state ? state->resourceSetIdentity : ResolverResourceSetIdentity{});
			if (state && state->resources)
				for (const auto& member : *state->resources) if (member) owners.emplace(member.get(), member);
		}
		for (auto& entry : result.entries)
			if (const auto found = owners.find(entry.resource); !entry.versioned && found != owners.end()) entry.owner = found->second;
	}
	for (const auto& [handleAndRange, state] : resources.internalTransitions) {
		auto* resource = resolve(handleAndRange.resource);
		if (!resource) throw std::runtime_error("Persistent lowering: pass '" + pass.name + "' transitions an unresolvable resource");
		const auto range = LowerRange(handleAndRange.range, ShapeOf(*resource));
		if (!range) continue;
		result.exits.push_back(makeUse(resource, *range, LowerState(state)));
	}
	// A pass recorded at execution shares its batch only with others recorded at execution (GraphCompiler's batching).
	declaration.forceBatchIsolation = !result.explicitWaits.empty()
		|| !resources.externalWaitBindingsBeforeTransitions.empty();
	// What a pass does beyond its declared accesses keeps its order: what it says itself, waits that hold up the passes after it, the
	// swapchain, whose uses end in the present, and whatever a pass that declares no write is there for.
	const auto writes = [](const CompileResourceState& state) { return state.write; };
	const auto presents = [&](const LoweredUse& use) {
		return graph.IsSwapchainResource(use.resource) || (use.state.access & static_cast<uint64_t>(rhi::ResourceAccessType::Present));
	};
	const bool declaresWrite = std::ranges::any_of(result.entries, writes, &LoweredUse::state)
		|| std::ranges::any_of(result.exits, writes, &LoweredUse::state)
		|| std::ranges::any_of(result.groups, [&](const LoweredGroup& group) {
			return std::ranges::any_of(group.templates, [&](const auto& request) { return writes(request.second); });
		});
	declaration.keepOrder = resources.keepOrder || declaration.forceBatchIsolation || !declaresWrite
		|| std::ranges::any_of(result.entries, presents) || std::ranges::any_of(result.exits, presents);
	// On D3D12, admission emits the producer's release and the consumer's acquire around a cross-queue wait. On other
	// backends, a pass leaves the graphics route only when nothing it touches needs a queue-family ownership transfer.
	if (!d3d12OwnedQueueTransfers) {
		bool concurrent = true;
		for (const auto& use : result.entries) concurrent = concurrent && use.resource && ConcurrentlyShared(*use.resource);
		for (const auto& use : result.exits) concurrent = concurrent && use.resource && ConcurrentlyShared(*use.resource);
		for (const auto& group : result.groups)
			for (const auto& [id, member] : group.members) concurrent = concurrent && member && ConcurrentlyShared(*member);
		if (!concurrent) {
			declaration.compatibleQueueSlots.assign(1, graphicsSlot);
			declaration.preferredQueueSlot = graphicsSlot;
		}
	}
	return result;
}

} // namespace org::lowering
