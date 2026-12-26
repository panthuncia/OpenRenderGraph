// Review round 7, orggraph7-F3. No device.
//
// The registry of textures used through legacy-barrier interop (persistent_impl::NoteLegacyInterop) is keyed by address. A resource
// made later at the address of a destroyed one must not count as used so too: no graph would place it in alias memory.
// Expected: only a resource that was noted itself counts. The registry of alias placements next to it keeps a weak owner for this
// (AliasPlacedRecord, RenderGraphPersistentStructural.cpp).
//
// The address is reused on purpose: both resources are made in one block of storage.
//
// Returns 0: passed, 1: the bug, 2: broken control or setup.
#include "Resources/Resource.h"

#include <cstddef>
#include <cstdio>
#include <memory>
#include <new>

// As RenderGraphPersistentState.h declares them. That header is private to the graph and pulls in Vulkan's headers. If the fix changes
// a parameter's type, change it here too.
namespace org::persistent_impl {
bool NoteLegacyInterop(const Resource* resource);
bool IsLegacyInterop(const void* resource);
}

namespace {
class PlainResource final : public org::Resource {
public:
	rhi::Resource GetAPIResource() override { return {}; }
	rhi::BarrierBatch GetEnhancedBarrierGroup(org::RangeSpec, rhi::ResourceAccessType, rhi::ResourceAccessType, rhi::ResourceLayout, rhi::ResourceLayout,
		rhi::ResourceSyncState, rhi::ResourceSyncState) override {
		return {};
	}
	org::SymbolicTracker* GetStateTracker() override { return nullptr; }
};

alignas(PlainResource) std::byte g_storage[sizeof(PlainResource)];

// The object lives in g_storage and its reference count elsewhere, so a weak owner of it stays valid after it is gone.
std::shared_ptr<org::Resource> MakeInStorage() {
	return std::shared_ptr<org::Resource>(new (g_storage) PlainResource(), [](org::Resource* resource) { resource->~Resource(); });
}
}  // namespace

int main() {
	using namespace org::persistent_impl;
	auto noted = MakeInStorage();
	const org::Resource* const address = noted.get();
	const bool before = IsLegacyInterop(noted.get());
	(void)NoteLegacyInterop(noted.get());
	const bool after = IsLegacyInterop(noted.get());
	noted.reset();
	const auto other = MakeInStorage();
	if (before || !after || other.get() != address) {
		std::printf("CONTROL broken: before the note %d (expected 0), after it %d (expected 1), same address %d (expected 1)\n", before, after,
			other.get() == address);
		return 2;
	}
	std::printf("CONTROL ok\n");
	if (IsLegacyInterop(other.get())) {
		std::printf("BUG orggraph7-F3: expected a new resource at a destroyed one's address not to count as used through interop, got 1\n");
		return 1;
	}
	std::printf("PASS orggraph7-F3\n");
	return 0;
}
