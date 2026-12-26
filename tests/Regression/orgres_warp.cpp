// Review tests (area orgres) that need a device: a WARP one, with next to no GPU work. The argument names the finding; ctest runs each
// in a process of its own. Harness after CopyQueueUploadServiceTests.cpp and ContributorModuleTests.cpp.
//   F1  A thread's open staging page of a destroyed CopyQueueUploadService enters the next service's page pool.
//   F3  The contributor ABI's QueueBufferUpload accepts bytes past the end of the buffer.
//   F4  A Runtime::Create that throws leaves the process's services set up on its device.
//   F5  An imported volume counts as compatible with one of another depth, and describes itself as a 2D texture.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/ContributorHost.h>
#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Render/RenderGraph/RenderGraph.h"

#include <Render/Runtime/CopyQueueUploadService.h>
#include <Render/Runtime/RuntimeDevice.h>
#include <Resources/ExternalBufferResource.h>
#include <Resources/ExternalTextureResource.h>
#include <Resources/TextureDescription.h>

#include <rhi.h>
#include <rhi_helpers.h>
#include <rhi_interop_dx12.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

namespace {

#define SETUP(condition) do { if (!(condition)) { std::printf("SETUP FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); return 2; } } while (false)

std::shared_ptr<org::Runtime> MakeRuntime(rhi::Device device) {
	return org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
}

// ---- F1 ----

constexpr size_t kPage = 64 * 1024, kUpload = 48 * 1024;

// One upload that fills most of a page, on the calling thread, and what the service says of its pages after it.
bool UploadOnce(org::runtime::CopyQueueUploadService& service, const std::shared_ptr<org::ExternalBufferResource>& destination) {
	const std::vector<uint8_t> bytes(kUpload, uint8_t{ 0x5A });
	const org::StreamingUploadSegment segments[] = { { bytes.data(), bytes.size() } };
	const auto ticket = service.QueueBufferUpload(segments, bytes.size(),
		org::WorkerOwnedDestination{ destination, org::WorkerOwnedDestination::Ownership::PooledBackingLease }, 0);
	return ticket && service.WaitIdle(5000);
}

// Expected value: a service hands out only pages it made (its Slot(): "no stale page from an old device is ever written to"). After one
// upload into a new page nothing was closed or recycled. The first service, on the same thread with the same upload, is the control.
int StalePage(rhi::Device device) {
	org::runtime::InitializeRuntimeDevice(device);
	const auto copy = device.GetQueue(rhi::QueueKind::Copy);
	SETUP(copy);
	auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kUpload, rhi::HeapType::DeviceLocal, {}, "ReviewUploadTarget");
	desc.queueSharing = rhi::QueueSharing::Concurrent;
	rhi::ResourcePtr resource;
	SETUP(!rhi::Failed(device.CreateCommittedResource(desc, resource)) && resource);
	org::ExternalBufferResource::ViewRequirements views{};
	const auto destination = org::ExternalBufferResource::CreateShared(std::move(resource), kUpload, views);
	SETUP(destination);
	org::runtime::CopyQueueUploadService::Config config;
	config.pageBytes = kPage;

	const auto foreign = [](const org::runtime::CopyQueueUploadService::Stats& stats) { return stats.closedPages + stats.freePages + stats.pagesRecycled; };
	{
		org::runtime::CopyQueueUploadService first;
		first.Initialize(device, copy, config);
		SETUP(first.Initialized() && UploadOnce(first, destination));
		const auto stats = first.GetStats();
		if (stats.pagesCreated != 1 || foreign(stats) != 0) {
			std::printf("CONTROL FAILED: the first service made %llu pages and has %llu closed or recycled\n",
				static_cast<unsigned long long>(stats.pagesCreated), static_cast<unsigned long long>(foreign(stats)));
			return 2;
		}
		first.Cleanup();
	}
	std::puts("CONTROL ok");

	org::runtime::CopyQueueUploadService second;
	second.Initialize(device, copy, config);
	SETUP(second.Initialized() && UploadOnce(second, destination));
	// The submitter takes closed pages off its list for a moment while it recycles them, so one look may miss the page.
	auto stats = second.GetStats();
	for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1); !foreign(stats) && std::chrono::steady_clock::now() < end;) {
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
		stats = second.GetStats();
	}
	second.Cleanup();
	if (foreign(stats) != 0) {
		std::printf("BUG orgres-F1: expected 0 closed or recycled pages after a new service's first upload, got %llu closed, %llu free, %llu recycled "
			"(the page of the destroyed service, whose buffer is gone)\n", static_cast<unsigned long long>(stats.closedPages),
			static_cast<unsigned long long>(stats.freePages), static_cast<unsigned long long>(stats.pagesRecycled));
		return 1;
	}
	std::puts("PASS orgres-F1");
	return 0;
}

// ---- F3 ----

constexpr uint64_t kInputBytes = 256;

struct Uploads {
	ORGRenderGraphAPI api{ sizeof(ORGRenderGraphAPI) };
	bool prepared = false;
	ORGStatus inside = ORG_RG_E_INTERNAL, past = ORG_RG_E_INTERNAL, wrapped = ORG_RG_E_INTERNAL;
};
Uploads* g_uploads = nullptr;

void ORG_RG_CALL RecordNothing(const void*, const ORGRecordContext*) {}

// Only asks. It then fails the pass, so the host drops the uploads it took: they reach no command list.
ORGStatus ORG_RG_CALL PrepareUploads(void*, const ORGPrepareContext* context, ORGPreparedPass* out) {
	const uint32_t words[4] = { 1, 2, 3, 4 };
	const auto ask = [&](uint64_t offset) {
		ORGBufferUpload upload{ sizeof(upload), ORG_RENDER_GRAPH_API_CURRENT, 1, offset, words, sizeof(words) };
		return g_uploads->api.QueueBufferUpload(context, &upload);
	};
	g_uploads->inside = ask(kInputBytes - sizeof(words));
	g_uploads->past = ask(kInputBytes);
	g_uploads->wrapped = ask(UINT64_MAX - 7);
	g_uploads->prepared = true;
	out->record = RecordNothing;
	return ORG_RG_E_CALLBACK_FAILED;
}

ORGStatus ORG_RG_CALL BuildUploads(void*, ORGBuildHandle build) {
	const auto& api = g_uploads->api;
	const auto buffer = [&](const char* id, uint32_t usages) {
		ORGResourceDesc desc{};
		desc.structSize = sizeof(desc);
		desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
		desc.id = id;
		desc.lifetime = ORG_RG_RESOURCE_PERSISTENT;
		desc.dimension = ORG_RG_RESOURCE_BUFFER;
		desc.heapClass = ORG_RG_HEAP_DEVICE_LOCAL;
		desc.sizing = ORG_RG_SIZE_ABSOLUTE;
		desc.byteSize = kInputBytes;
		desc.mipLevels = desc.sampleCount = 1;
		desc.allowedUsages = usages;
		return api.DeclareResource(build, &desc);
	};
	if (const auto status = buffer("review.input", ORG_RG_USAGE_SHADER_RESOURCE); status != ORG_RG_OK) return status;
	if (const auto status = buffer("review.output", ORG_RG_USAGE_UNORDERED_ACCESS); status != ORG_RG_OK) return status;
	const auto access = [](const char* resource, ORGBinding binding, ORGAccessKind kind) {
		ORGResourceAccessDesc desc{};
		desc.structSize = sizeof(desc);
		desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
		desc.resourceId = resource;
		desc.binding = binding;
		desc.access = kind;
		desc.range = { 0, UINT32_MAX, 0, UINT32_MAX };
		desc.viewFlags = ORG_RG_VIEW_FLAG_RAW_BUFFER;
		desc.elementCount = UINT32_MAX;
		return desc;
	};
	const ORGResourceAccessDesc accesses[] = {
		access("review.input", 1, ORG_RG_ACCESS_SHADER_RESOURCE),
		access("review.output", 2, ORG_RG_ACCESS_UNORDERED_ACCESS),
	};
	ORGPassDesc pass{};
	pass.structSize = sizeof(pass);
	pass.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	pass.id = "review.pass";
	pass.kind = ORG_RG_PASS_COMPUTE;
	pass.queue = ORG_RG_QUEUE_FORCE_GRAPHICS;
	pass.accesses = accesses;
	pass.accessCount = 2;
	pass.prepare = PrepareUploads;
	return api.DeclarePass(build, &pass);
}

// Expected value: the buffer's own size, 256 bytes. The host knows it, and the ABI has ORG_RG_E_INVALID_ARGUMENT for a malformed call.
// The upload that ends exactly at the buffer's end is the control.
int UploadBounds(rhi::Device device) {
	Uploads uploads;
	g_uploads = &uploads;
	const auto runtime = MakeRuntime(device);
	std::optional<org::GraphHost> graph;
	graph.emplace(org::GraphHost::Desc{ .runtime = runtime });
	rhi::PushConstantRangeDesc constants{};
	constants.visibility = rhi::ShaderStage::Compute;
	constants.num32BitValues = 3;
	rhi::PipelineLayoutPtr layout;
	SETUP(device.CreatePipelineLayout(rhi::PipelineLayoutDesc{ .pushConstants = { &constants, 1 }, .flags = rhi::PipelineLayoutFlags::PF_None },
		layout) == rhi::Result::Ok);
	org::contributor::ContributorHost contributors(org::contributor::ContributorHost::Desc{ .id = "review.host", .displayName = "Review host",
		.version = "1", .device = device, .backend = rhi::Backend::D3D12, .computeLayout = layout->GetHandle() });
	SETUP(org::contributor::ContributorHost::GetAPI(ORG_RENDER_GRAPH_API_CURRENT, &uploads.api) == ORG_RG_OK);
	ORGContributorDesc desc{};
	desc.structSize = sizeof(desc);
	desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	desc.id = "review.contributor";
	desc.kind = ORG_RG_CONTRIBUTOR_REQUIRED;
	desc.build = BuildUploads;
	ORGRegistrationHandle handle{};
	SETUP(uploads.api.RegisterContributor(&desc, &handle) == ORG_RG_OK);
	graph->AddExtension("org.contributors", [&] { return contributors.CreateExtension(); });
	try {
		contributors.Poll(*graph);
		graph->ExecuteFrame();
	} catch (const std::exception& error) {
		// The pass refuses to prepare, on purpose.
		std::printf("the frame ended with: %s\n", error.what());
	}
	SETUP(uploads.prepared);
	if (uploads.inside != ORG_RG_OK) {
		std::printf("CONTROL FAILED: an upload of the buffer's last 16 bytes gave status %d\n", static_cast<int>(uploads.inside));
		return 2;
	}
	std::puts("CONTROL ok");
	int result = 0;
	if (uploads.past == ORG_RG_OK || uploads.wrapped == ORG_RG_OK) {
		std::printf("BUG orgres-F3: expected uploads of 16 bytes at 256 and at 2^64-8 of a 256-byte buffer to be refused, got statuses %d and %d (0: accepted)\n",
			static_cast<int>(uploads.past), static_cast<int>(uploads.wrapped));
		result = 1;
	} else {
		std::puts("PASS orgres-F3");
	}
	std::fflush(nullptr);
	// The graph's frame failed halfway on purpose, so nothing is taken down here.
	std::_Exit(result);
}

// ---- F4 ----

// Expected value: what a runtime that was created and destroyed leaves, the control: no device in the process's services.
int FailedCreate(rhi::Device device) {
	{
		const auto runtime = MakeRuntime(device);
		SETUP(org::DeviceManager::GetInstance().GetDevice());
	}
	if (org::DeviceManager::GetInstance().GetDevice() || org::Runtime::Current()) {
		std::puts("CONTROL FAILED: a destroyed runtime left the device manager's device");
		return 2;
	}
	std::puts("CONTROL ok");
	bool threw = false;
	try {
		// No task service: Runtime::Create refuses it.
		const auto refused = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12 });
	} catch (const std::exception&) {
		threw = true;
	}
	SETUP(threw && !org::Runtime::Current());
	if (org::DeviceManager::GetInstance().GetDevice()) {
		std::puts("BUG orgres-F4: expected no device in the process's services after a Runtime::Create that threw, got the refused runtime's device");
		org::runtime::ShutdownRuntimeDevice();
		return 1;
	}
	std::puts("PASS orgres-F4");
	return 0;
}

// ---- F5 ----

// Expected value: ExternalTextureResource.h: RefreshShared "Returns false when the new description would change the structural graph", which
// IsStructurallyCompatible decides, as it does for a width (the control). A volume's depth is its third extent. The description a volume
// gives must say it is one, or give none, as a PixelBuffer's does (PixelBuffer::TryGetRHIResourceDesc).
int ImportedVolume(rhi::Device device) {
	const auto runtime = MakeRuntime(device);
	int result = 0;
	{
		rhi::ResourcePtr volume;
		SETUP(!rhi::Failed(device.CreateCommittedResource(rhi::helpers::ResourceDesc::Tex3D(rhi::ContentLifetime::Persistent,
			rhi::Format::R8G8B8A8_UNorm, rhi::HeapType::DeviceLocal, 16, 16, 8), volume)) && volume);
		org::TextureDescription description;
		description.contentLifetime = rhi::ContentLifetime::Persistent;
		description.type = rhi::ResourceType::Texture3D;
		description.imageDimensions = { { 16, 16, 0, 0 } };
		description.channels = 4;
		description.format = rhi::Format::R8G8B8A8_UNorm;
		description.depth = 8;
		description.hasSRV = true;
		description.srvFormat = rhi::Format::R8G8B8A8_UNorm;
		const auto imported = org::ExternalTextureResource::CreateShared(std::move(volume), description, false);
		SETUP(imported);
		auto wider = description;
		wider.imageDimensions[0].width = 32;
		if (!imported->IsStructurallyCompatible(description) || imported->IsStructurallyCompatible(wider)) {
			std::puts("CONTROL FAILED: the volume's own description must be compatible, and one of another width must not");
			return 2;
		}
		std::puts("CONTROL ok");
		auto deeper = description;
		deeper.depth = 16;
		if (imported->IsStructurallyCompatible(deeper)) {
			std::puts("BUG orgres-F5: expected a 16x16x16 volume to be incompatible with the imported 16x16x8 one, got compatible");
			result = 1;
		}
		rhi::ResourceDesc described{};
		if (imported->TryGetRHIResourceDesc(described)
			&& (described.type != rhi::ResourceType::Texture3D || described.texture.depthOrLayers != 8)) {
			std::printf("BUG orgres-F5: expected the imported volume to describe itself as Texture3D with 8 slices, got %s with %u\n",
				described.type == rhi::ResourceType::Texture2D ? "Texture2D" : "another type", static_cast<unsigned>(described.texture.depthOrLayers));
			result = 1;
		}
	}
	if (!result) std::puts("PASS orgres-F5");
	return result;
}

} // namespace

int main(int argc, char** argv) {
	if (argc != 2) {
		std::puts("usage: orgres_warp F1|F3|F4|F5");
		return 2;
	}
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
		std::puts("SKIP: no WARP adapter");
		return 77;
	}
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	rhi::DevicePtr device;
	SETUP(!rhi::Failed(rhi::CreateD3D12Device(create, device)) && device);
	int result = 2;
	try {
		if (std::strcmp(argv[1], "F1") == 0) result = StalePage(device.Get());
		else if (std::strcmp(argv[1], "F3") == 0) result = UploadBounds(device.Get());
		else if (std::strcmp(argv[1], "F4") == 0) result = FailedCreate(device.Get());
		else if (std::strcmp(argv[1], "F5") == 0) result = ImportedVolume(device.Get());
	} catch (const std::exception& error) {
		std::printf("SETUP FAILED: %s\n", error.what());
	}
	// The verdict is known; static destruction in this order isn't what is tested.
	(void)device->WaitIdle();
	std::fflush(nullptr);
	std::_Exit(result);
}
