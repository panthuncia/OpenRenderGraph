// Review test (area orgres), CPU only. Finding orgres-F2: the contributor registry accepts a constant buffer view of a part of a
// buffer, which the host cannot bind: ContributorHost declares the whole buffer whatever firstElement says, so the shader reads the
// buffer's start.
// Expected value: ContributorAPI.h (ORGResourceAccessDesc): "A buffer's views cover the whole buffer (firstElement 0, elementCount
// UINT32_MAX) ... constant buffer views also cover the whole buffer." The registry refuses the same for the shader resource and unordered
// access views, which is one of the controls.
// Returns 0: passed, 1: the bug, 2: a control failed.

#include <OpenRenderGraph/ContributorRegistry.h>

#include <cstdint>
#include <cstdio>

namespace {
org::contributor::ContributorRegistry* g_registry = nullptr;
ORGAccessKind g_access = ORG_RG_ACCESS_CONSTANT_BUFFER;
uint64_t g_firstElement = 0;
uint32_t g_elementCount = UINT32_MAX;

ORGStatus ORG_RG_CALL Prepare(void*, const ORGPrepareContext*, ORGPreparedPass*) { return ORG_RG_OK; }

ORGStatus ORG_RG_CALL Build(void*, ORGBuildHandle build) {
	ORGResourceDesc resource{};
	resource.structSize = sizeof(resource);
	resource.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	resource.id = "review.buffer";
	resource.lifetime = ORG_RG_RESOURCE_TRANSIENT;
	resource.dimension = ORG_RG_RESOURCE_BUFFER;
	resource.heapClass = ORG_RG_HEAP_DEVICE_LOCAL;
	resource.sizing = ORG_RG_SIZE_ABSOLUTE;
	resource.byteSize = 1024;
	resource.mipLevels = resource.sampleCount = 1;
	resource.allowedUsages = ORG_RG_USAGE_CONSTANT_BUFFER | ORG_RG_USAGE_SHADER_RESOURCE;
	if (const auto status = g_registry->DeclareResource(build, &resource); status != ORG_RG_OK) return status;

	ORGResourceAccessDesc access{};
	access.structSize = sizeof(access);
	access.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	access.resourceId = "review.buffer";
	access.binding = 1;
	access.access = g_access;
	access.range = { 0, UINT32_MAX, 0, UINT32_MAX };
	access.firstElement = g_firstElement;
	access.elementCount = g_elementCount;
	if (g_access == ORG_RG_ACCESS_SHADER_RESOURCE) access.viewFlags = ORG_RG_VIEW_FLAG_RAW_BUFFER;

	ORGPassDesc pass{};
	pass.structSize = sizeof(pass);
	pass.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	pass.id = "review.pass";
	pass.kind = ORG_RG_PASS_COMPUTE;
	pass.queue = ORG_RG_QUEUE_AUTOMATIC;
	pass.accesses = &access;
	pass.accessCount = 1;
	pass.prepare = &Prepare;
	return g_registry->DeclarePass(build, &pass);
}

// What a registry with one required contributor, whose pass has this access, says to a compile.
ORGStatus CompileWith(ORGAccessKind access, uint64_t firstElement, uint32_t elementCount) {
	g_access = access;
	g_firstElement = firstElement;
	g_elementCount = elementCount;
	org::contributor::ContributorRegistry registry;
	g_registry = &registry;
	ORGContributorDesc desc{};
	desc.structSize = sizeof(desc);
	desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	desc.id = "review.contributor";
	desc.kind = ORG_RG_CONTRIBUTOR_REQUIRED;
	desc.build = &Build;
	ORGRegistrationHandle handle{};
	ORGStatus status = registry.Register(&desc, &handle);
	if (status == ORG_RG_OK) {
		org::contributor::ContributorRegistry::Candidate candidate;
		status = registry.Compile(1, 64, 64, 64, 64, candidate);
	}
	g_registry = nullptr;
	return status;
}
} // namespace

int main() {
	const auto whole = CompileWith(ORG_RG_ACCESS_CONSTANT_BUFFER, 0, UINT32_MAX);
	const auto wholeRaw = CompileWith(ORG_RG_ACCESS_SHADER_RESOURCE, 0, UINT32_MAX);
	const auto partRaw = CompileWith(ORG_RG_ACCESS_SHADER_RESOURCE, 64, 64);
	if (whole != ORG_RG_OK || wholeRaw != ORG_RG_OK || partRaw == ORG_RG_OK) {
		std::printf("CONTROL FAILED: whole constant buffer %d, whole raw buffer %d (both expected 0), part of a raw buffer %d (expected a refusal)\n",
			static_cast<int>(whole), static_cast<int>(wholeRaw), static_cast<int>(partRaw));
		return 2;
	}
	std::puts("CONTROL ok");
	const auto part = CompileWith(ORG_RG_ACCESS_CONSTANT_BUFFER, 256, 256);
	if (part == ORG_RG_OK) {
		std::puts("BUG orgres-F2: expected a constant buffer view of bytes 256-511 to be refused (the host binds the whole buffer), got ORG_RG_OK");
		return 1;
	}
	std::puts("PASS orgres-F2");
	return 0;
}
