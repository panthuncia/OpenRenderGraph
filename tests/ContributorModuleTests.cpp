// Contributor modules as DLLs of their own (docs/contributor-dll.md), on a WARP device. The host is this executable, which
// links OpenRenderGraph; the modules link nothing of it.
// - ContributorModuleSample.c, loaded with LoadedContributor: its compute pass's values reach the host's buffer every frame,
//   also across a rebuild the module asks for and one of the whole graph; it is unloaded with frames in flight, and only once
//   its generations retired and its packets are gone; it loads again; and it goes after the host did.
// - Refusals, each with nothing left loaded: no host, no such file, no entry point, another ABI version, a small structSize,
//   a start that fails, one that registers nothing, and the same file twice.
// - ContributorSample.cpp, which finds this process's exported ORG_GetRenderGraphAPI itself, as a plugin does.

#define ORG_RENDER_GRAPH_HOST_EXPORTS
#include <OpenRenderGraph/ContributorHost.h>
#include <OpenRenderGraph/ContributorLoader.h>
#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../samples/ContributorModuleSample.h"
#include "Render/PreparedPass.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Resources/Buffers/Buffer.h"
#include "TestSupport.h"
#include "TestTaskService.h"

#include <rhi.h>
#include <rhi_interop_dx12.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>

// What a hosting module exports.
extern "C" __declspec(dllexport) ORGStatus ORG_RG_CALL ORG_GetRenderGraphAPI(uint32_t version, ORGRenderGraphAPI* out) {
	return org::contributor::ContributorHost::GetAPI(version, out);
}

namespace {
using org::contributor::ContributorHost;
using org::contributor::LoadedContributor;

constexpr uint32_t kCount = 64;
constexpr uint64_t kBytes = kCount * sizeof(uint32_t);
constexpr const wchar_t* kSample = L"ORGContributorModuleSample.dll";

std::filesystem::path g_folder;
bool IsLoaded(const wchar_t* module) { return GetModuleHandleW(module) != nullptr; }

struct Fixture {
	rhi::Device device;
	std::shared_ptr<org::Runtime> runtime;
	rhi::PipelineLayoutPtr layout;
};

// A graph host with a contributor host and the export the sample writes.
struct Host {
	explicit Host(Fixture& fixture) : device(fixture.device) {
		graph.emplace(org::GraphHost::Desc{ .runtime = fixture.runtime });
		output = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::Readback, kBytes);
		output->SetName("host.output");
		ORGExportDescriptor exported{};
		exported.dimension = ORG_RG_RESOURCE_BUFFER;
		exported.byteSize = kBytes;
		exported.allowedUsages = ORG_RG_USAGE_COPY_DESTINATION;
		exported.flags = ORG_RG_EXPORT_WRITABLE;
		contributors.emplace(ContributorHost::Desc{ .id = "test.host", .displayName = "Test host", .version = "1",
			.device = device, .backend = rhi::Backend::D3D12,
			.exports = { { ORG_SAMPLE_HOST_OUTPUT, "Host output", exported, [this] { return output; } } },
			.computeLayout = fixture.layout->GetHandle(),
			.frame = [this](const org::FramePreparationContext& preparation) {
				// The host's own count: executionIndex starts again with every graph the host builds.
				ContributorHost::FrameView view;
				view.frame.frameIndex = frameIndex;
				view.frame.frameSlot = preparation.frameIndex;
				return view;
			} });
		graph->AddExtension("org.contributors", [this] { return contributors->CreateExtension(); });
	}
	// The graph first: the contributors' packets go with it.
	~Host() { Close(); }
	void Close() {
		(void)device.WaitIdle();
		graph.reset();
		contributors.reset();
	}
	void Frame() {
		++frameIndex;
		contributors->Poll(*graph);
		graph->ExecuteFrame(nullptr, [](org::RenderGraph&) {});
	}
	// The value in the output's first element when the others follow from it; 0 otherwise.
	uint32_t Value() {
		void* mapped = nullptr;
		output->GetAPIResource().Map(&mapped, 0, kBytes);
		if (!mapped) return 0;
		const auto* words = static_cast<const uint32_t*>(mapped);
		uint32_t value = words[0];
		for (uint32_t i = 1; i < kCount; ++i) if (words[i] != words[0] + i) value = 0;
		output->GetAPIResource().Unmap(0, 0);
		return value;
	}
	rhi::Device device;
	std::optional<org::GraphHost> graph;
	std::shared_ptr<org::Buffer> output;
	std::optional<ContributorHost> contributors;
	uint64_t frameIndex = 0;
};

ORGContributorModuleSampleCounts Report() {
	ORGContributorModuleSampleCounts counts{};
	const auto report = reinterpret_cast<ORGContributorModuleSampleReportFn>(
		GetProcAddress(GetModuleHandleW(kSample), "ORGContributorModuleSampleReport"));
	if (report) report(&counts);
	return counts;
}

// Frames whose output must be a new sample value each time.
int CheckedFrames(Host& host, uint32_t count, uint32_t& last) {
	for (uint32_t frame = 0; frame < count; ++frame) {
		host.Frame();
		CHECK(host.device.WaitIdle() == rhi::Result::Ok);
		const uint32_t value = host.Value();
		CHECK(value && value % 1000u == 0 && value > last);
		last = value;
	}
	return 0;
}

// Frames without a wait until the module is unloaded. The old graph's packets go on worker threads, which these frames do not
// wait for, so how many frames it takes says nothing.
int UnloadInFlight(Host& host, LoadedContributor& module, uint32_t& frames) {
	host.Frame();
	module.BeginUnload();
	// Its generation is in the installed graph: it cannot go yet.
	CHECK(!module.TryUnload() && IsLoaded(kSample));
	// Kept in the process past the unload, to read its counts as they are then: a packet may go right before it.
	const HMODULE kept = LoadLibraryW((g_folder / kSample).c_str());
	CHECK(kept);
	frames = 0;
	bool unloaded = false;
	for (const org::test::Deadline deadline; !(unloaded = module.TryUnload()) && !deadline.Passed(); ++frames) host.Frame();
	const auto counts = Report();
	FreeLibrary(kept);
	CHECK(unloaded && !IsLoaded(kSample));
	CHECK(counts.retiredWithPackets == 0 && counts.destroyed == counts.prepared && counts.retired == counts.activated);
	return 0;
}

int TestSample(Fixture& fixture) {
	Host host(fixture);
	LoadedContributor::Error error;
	auto module = LoadedContributor::Load(g_folder / kSample, &error);
	if (!module) std::fprintf(stderr, "%s\n", error.message.c_str());
	CHECK(module && IsLoaded(kSample));
	CHECK(module->Id() == "sample.module" && module->Version() == "1.0" && module->Registration());
	{
		// The same file again: refused, and the first one is left as it is.
		CHECK(!LoadedContributor::Load(g_folder / kSample, &error) && error.status == ORG_RG_E_DUPLICATE_ID);
	}
	uint32_t last = 0;
	if (const int line = CheckedFrames(host, 5, last)) return line;
	CHECK(Report().activated == 1 && Report().completed > 0);

	// A rebuild the module asks for, and one of the graph alone.
	ORGRenderGraphAPI api{ sizeof(api) };
	CHECK(ContributorHost::GetAPI(ORG_RENDER_GRAPH_API_CURRENT, &api) == ORG_RG_OK);
	CHECK(api.RequestRebuild(module->Registration()) == ORG_RG_OK);
	if (const int line = CheckedFrames(host, 4, last)) return line;
	CHECK(Report().activated == 2);
	host.graph->RequestRebuild("contributor module test");
	if (const int line = CheckedFrames(host, 4, last)) return line;
	CHECK(Report().retiredWithPackets == 0);

	uint32_t frames = 0;
	if (const int line = UnloadInFlight(host, *module, frames)) return line;
	CHECK(module->TryUnload() && !module->Registration());
	for (int frame = 0; frame < 4; ++frame) host.Frame();
	CHECK(host.device.WaitIdle() == rhi::Result::Ok);
	CHECK(host.Value() >= last);  // what it wrote last stays

	// Loaded again, into the same graph.
	module = LoadedContributor::Load(g_folder / kSample, &error);
	CHECK(module);
	last = host.Value();
	if (const int line = CheckedFrames(host, 3, last)) return line;
	uint32_t again = 0;
	if (const int line = UnloadInFlight(host, *module, again)) return line;
	std::printf("unloaded after %u and %u frames\n", frames, again);

	// And once more, now with the host going first.
	module = LoadedContributor::Load(g_folder / kSample, &error);
	CHECK(module);
	last = host.Value();
	if (const int line = CheckedFrames(host, 2, last)) return line;
	host.Close();
	const auto counts = Report();
	CHECK(counts.retired == counts.activated && counts.destroyed == counts.prepared && counts.retiredWithPackets == 0);
	CHECK(module->TryUnload() && !IsLoaded(kSample));
	return 0;
}

// A module left loaded by a host that is gone does not touch the next host's registrations.
int TestNextHost(Fixture& fixture) {
	LoadedContributor::Error error;
	std::unique_ptr<LoadedContributor> left;
	{
		Host host(fixture);
		left = LoadedContributor::Load(g_folder / kSample, &error);
		CHECK(left);
		uint32_t last = 0;
		if (const int line = CheckedFrames(host, 2, last)) return line;
	}
	Host next(fixture);
	ORGRenderGraphAPI api{ sizeof(api) };
	CHECK(ContributorHost::GetAPI(ORG_RENDER_GRAPH_API_CURRENT, &api) == ORG_RG_OK);
	ORGContributorDesc desc{ sizeof(desc), ORG_RENDER_GRAPH_API_CURRENT };
	desc.id = "test.other";
	desc.kind = ORG_RG_CONTRIBUTOR_OPTIONAL;
	desc.build = [](void*, ORGBuildHandle) -> ORGStatus { return ORG_RG_OK; };
	ORGRegistrationHandle other = 0;
	CHECK(api.RegisterContributor(&desc, &other) == ORG_RG_OK && other != left->Registration());
	CHECK(left->TryUnload() && !IsLoaded(kSample));
	ORGRegistrationState state{};
	CHECK(api.GetRegistrationState(other, &state) == ORG_RG_OK && state == ORG_RG_REGISTRATION_ACTIVE);
	next.Frame();
	return 0;
}

int TestRefusals(Fixture& fixture) {
	LoadedContributor::Error error;
	ORGRenderGraphAPI api{ sizeof(api) };
	CHECK(ORG_GetRenderGraphAPI(ORG_RENDER_GRAPH_API_CURRENT, &api) == ORG_RG_E_RUNTIME_UNAVAILABLE);
	CHECK(!LoadedContributor::Load(g_folder / kSample, &error) && error.status == ORG_RG_E_RUNTIME_UNAVAILABLE && !IsLoaded(kSample));

	Host host(fixture);
	CHECK(ORG_GetRenderGraphAPI(ORG_RENDER_GRAPH_API_CURRENT + 1, &api) == ORG_RG_E_UNSUPPORTED_VERSION);
	CHECK(ORG_GetRenderGraphAPI(ORG_RENDER_GRAPH_API_CURRENT - 1, &api) == ORG_RG_E_UNSUPPORTED_VERSION);
	api.structSize = sizeof(api) - 1;
	CHECK(ORG_GetRenderGraphAPI(ORG_RENDER_GRAPH_API_CURRENT, &api) == ORG_RG_E_INVALID_ARGUMENT);

	const struct { const wchar_t* file; ORGStatus status; const char* says; } refused[] = {
		{ L"NoSuchModule.dll", ORG_RG_E_MISSING_DEPENDENCY, "cannot be loaded" },
		{ L"ORGContributorNoEntry.dll", ORG_RG_E_MISSING_DEPENDENCY, "ORG_GetContributorModule" },
		{ L"ORGContributorOtherVersion.dll", ORG_RG_E_UNSUPPORTED_VERSION, "version 1" },
		{ L"ORGContributorRefusesHost.dll", ORG_RG_E_UNSUPPORTED_VERSION, "refused the host" },
		{ L"ORGContributorSmallStruct.dll", ORG_RG_E_INVALID_ARGUMENT, "incompletely" },
		{ L"ORGContributorNoStart.dll", ORG_RG_E_INVALID_ARGUMENT, "incompletely" },
		{ L"ORGContributorStartFails.dll", ORG_RG_E_NOT_READY, "did not start" },
		{ L"ORGContributorNotRegistered.dll", ORG_RG_E_INVALID_ARGUMENT, "without registering" },
	};
	for (const auto& entry : refused) {
		error = {};
		const auto module = LoadedContributor::Load(g_folder / entry.file, &error);
		std::printf("refused: %s\n", error.message.c_str());
		CHECK(!module && error.status == entry.status && error.message.find(entry.says) != std::string::npos && !IsLoaded(entry.file));
	}
	// The module's own checks of a host.
	{
		const HMODULE library = LoadLibraryW((g_folder / kSample).c_str());
		CHECK(library);
		const auto entry = reinterpret_cast<ORGGetContributorModule>(GetProcAddress(library, ORG_CONTRIBUTOR_MODULE_ENTRY));
		ORGContributorModule description{ sizeof(description) };
		CHECK(entry && entry(ORG_RENDER_GRAPH_API_CURRENT + 1, &description) == ORG_RG_E_UNSUPPORTED_VERSION);
		description.structSize = 8;
		CHECK(entry(ORG_RENDER_GRAPH_API_CURRENT, &description) == ORG_RG_E_INVALID_ARGUMENT);
		FreeLibrary(library);
	}
	// None of them disturbs the graph.
	for (int frame = 0; frame < 2; ++frame) host.Frame();
	return 0;
}

// ContributorSample.cpp finds the export of the host module (null: the executable) and unregisters itself after some frames.
int TestPlugin(Fixture& fixture) {
	const auto log = g_folder / "ContributorModuleTests.plugin.log";
	std::filesystem::remove(log);
	{
		Host host(fixture);
		const HMODULE library = LoadLibraryW((g_folder / L"ORGContributorSample.dll").c_str());
		CHECK(library);
		using Start = int(ORG_RG_CALL*)(const wchar_t*, const char*, uint32_t, const char*);
		const auto start = reinterpret_cast<Start>(GetProcAddress(library, "ORGContributorSampleStart"));
		CHECK(start && start(nullptr, nullptr, 4, log.string().c_str()) == ORG_RG_OK);
		for (int frame = 0; frame < 12; ++frame) host.Frame();
	}
	std::ifstream file(log);
	const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	CHECK(text.find("registered: ok") != std::string::npos && text.find("unregistering: prepared=8") != std::string::npos
		&& text.find("retired: ") != std::string::npos);
	return 0;
}

int Run(Fixture& fixture) {
	if (const int line = TestRefusals(fixture)) return line;
	if (const int line = TestSample(fixture)) return line;
	if (const int line = TestNextHost(fixture)) return line;
	return TestPlugin(fixture);
}
} // namespace

int main() {
	wchar_t self[MAX_PATH]{};
	CHECK(GetModuleFileNameW(nullptr, self, MAX_PATH));
	g_folder = std::filesystem::path(self).parent_path();
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	CHECK(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))));
	CHECK(SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))));
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	rhi::DevicePtr device;
	CHECK(!rhi::Failed(rhi::CreateD3D12Device(create, device)) && device);
	int failure = 0;
	{
		Fixture fixture;
		fixture.device = device.Get();
		fixture.runtime = org::Runtime::Create({ .device = device.Get(), .backend = rhi::Backend::D3D12,
			.tasks = std::make_shared<org::test::TestTaskService>(2) });
		rhi::PushConstantRangeDesc constants{};
		constants.visibility = rhi::ShaderStage::Compute;
		constants.num32BitValues = 3;
		CHECK(fixture.device.CreatePipelineLayout(rhi::PipelineLayoutDesc{ .pushConstants = { &constants, 1 },
			.flags = rhi::PipelineLayoutFlags::PF_None }, fixture.layout) == rhi::Result::Ok);
		failure = Run(fixture);
		CHECK(fixture.device.WaitIdle() == rhi::Result::Ok);
	}
	if (!failure) std::puts("PASS: ContributorModuleTests");
	return failure;
}
