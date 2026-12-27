// GraphHost, one case per finding (round7/orgres.md). GPU (WARP): the graph has one 256-byte copy.
//   ranges    orgres7-F1: the profiler callbacks are replaced while the submission thread still executes a frame ExecuteFrame has
//             returned from, as BasicRenderer does every frame. Expected: the execution does not fail (a pair of callbacks is used
//             whole or not at all). The interleaving is made by the callback's copy constructor, which waits, for a second at most.
//   registry  orgres7-F2: a host of one graph fails to build a replacement and keeps its graph. Expected (HostUploadExtension.h,
//             EpochFailure): the kept graph runs as before, so an upload by a handle of its registry still resolves.
//   staged    orgres7-F3: callbacks set while a graph is staged. Expected (GraphHostClass.h, SetGpuPassRangeCallbacks: "on every
//             graph of the host, staged and later ones included"): the graph uses them once attached. The schedule trace likewise.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/PassExecutionContext.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/Runtime/IUploadService.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ResourceIdentifier.h"

#include <rhi.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define SETUP(condition) do { if (!(condition)) { std::printf("SETUP FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); return 2; } } while (false)

struct Bindings {
	org::ResourceBindingToken from, to;
};
class CopyPass final : public org::TypedRenderGraphPass<CopyPass, org::EmptyPassFrameData, Bindings> {
public:
	CopyPass(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	Bindings Declare(org::PassBuilder& builder) {
		builder.PreferQueue(org::QueueKind::Graphics);
		Bindings bindings;
		bindings.from = builder.CopySource(m_from);
		bindings.to = builder.CopyDestination(m_to);
		return bindings;
	}
	static void Record(const Bindings& bindings, org::PassRecordContext& recording) {
		recording.Commands().CopyBufferRegion(recording.Resolve(bindings.to).GetHandle(), 0, recording.Resolve(bindings.from).GetHandle(), 0, 256);
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

bool g_failBuild = false;

class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
	Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	void GatherStructuralPasses(org::RenderGraph& graph, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
		if (g_failBuild) throw std::runtime_error("test: the build fails");
		graph.RegisterResource(org::ResourceIdentifier("review7.from"), m_from);
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

// Runs a frame. The error it threw, or nothing.
std::string Frame(org::GraphHost& host, const org::GraphHost::FrameCallback& beforePrepare = {}) {
	std::string error;
	try {
		host.ExecuteFrame(nullptr, beforePrepare);
	} catch (const std::exception& failed) {
		error = failed.what();
		if (error.empty()) error = "an exception without a text";
	}
	host.DrainSubmissions("test");
	return error;
}

// ---- F1 ----

const std::thread::id g_owner = std::this_thread::get_id();
std::atomic<bool> g_armed{ false };
std::atomic<uint32_t> g_copies{ 0 }, g_stopAt{ 0 }, g_begins{ 0 }, g_ends{ 0 };
std::counting_semaphore<64> g_stopped{ 0 }, g_go{ 0 };

struct Begin {
	std::array<char, 128> large{};  // so std::function keeps it on the heap, and moving the function does not copy it
	Begin() = default;
	Begin(Begin&&) noexcept = default;
	Begin(const Begin& other) : large(other.large) {
		// `other` is not read from here on: the owner thread replaces the function that holds it.
		if (!g_armed.load() || std::this_thread::get_id() == g_owner || g_copies.fetch_add(1) != g_stopAt.load()) return;
		g_stopped.release();
		(void)g_go.try_acquire_for(std::chrono::seconds(1));
	}
	void operator()(rhi::CommandList, rhi::Queue, const char*, const char*) const { ++g_begins; }
};
struct End {
	void operator()(rhi::CommandList, rhi::Queue) const { ++g_ends; }
};

int Ranges(org::GraphHost& host) {
	SETUP(host.ExecutionsOnSubmissionThread());
	SETUP(Frame(host).empty());
	host.SetGpuPassRangeCallbacks(Begin{}, End{});
	(void)host.TakeSubmitThreadStats();
	SETUP(Frame(host).empty());
	if (host.TakeSubmitThreadStats().failedExecutions || !g_begins || g_begins != g_ends) {
		std::printf("CONTROL FAILED: callbacks left alone: %u begins, %u ends\n", g_begins.load(), g_ends.load());
		return 2;
	}
	std::puts("CONTROL ok");
	// Stops the execution at its first, second, ... copy of the begin callback, and takes both callbacks away there.
	for (uint32_t copy = 0; copy < 4; ++copy) {
		host.SetGpuPassRangeCallbacks(Begin{}, End{});  // nothing executes: Frame and the loop's end drain the thread
		g_copies = 0;
		g_stopAt = copy;
		g_armed = true;
		host.ExecuteFrame();
		const bool stopped = g_stopped.try_acquire_for(std::chrono::seconds(1));
		host.SetGpuPassRangeCallbacks({}, {});
		if (stopped) g_go.release();
		host.DrainSubmissions("test");
		g_armed = false;
		while (g_go.try_acquire()) {}
		while (g_stopped.try_acquire()) {}
		if (host.TakeSubmitThreadStats().failedExecutions) {
			const auto error = Frame(host);
			std::printf("BUG orgres7-F1: expected the frame to execute, got a failed execution (callbacks taken away at copy %u): %s\n", copy, error.c_str());
			return 1;
		}
	}
	return 0;
}

// ---- F2 ----

int Registry(org::GraphHost& host) {
	SETUP(Frame(host).empty());
	const std::array<uint32_t, 64> bytes{};
	const auto upload = [&](org::RenderGraph& graph) {
		const auto handle = graph.RequestResourceHandle(org::ResourceIdentifier("review7.from"));
		graph.GetUploadService()->UploadData(bytes.data(), sizeof(bytes), org::runtime::UploadTarget::FromHandle(handle), 0, __FILE__, __LINE__);
	};
	if (const auto error = Frame(host, upload); !error.empty()) {
		std::printf("CONTROL FAILED: an upload by handle: %s\n", error.c_str());
		return 2;
	}
	const auto* graph = host.Graph();
	g_failBuild = true;
	host.RequestRebuild("test");
	const auto kept = Frame(host);
	SETUP(kept.empty() && host.Graph() == graph && !host.RebuildRequested(UINT32_MAX));
	std::puts("CONTROL ok (a crash from here on is orgres7-F2)");
	std::fflush(stdout);
	if (const auto error = Frame(host, upload); !error.empty()) {
		std::printf("BUG orgres7-F2: expected the kept graph to run an upload by its own handle after a failed rebuild, got: %s\n", error.c_str());
		return 1;
	}
	return 0;
}

// ---- F3 ----

int Staged(org::GraphHost& host) {
	static uint32_t before = 0, after = 0;
	const auto end = [](rhi::CommandList, rhi::Queue) {};
	SETUP(Frame(host).empty());
	host.SetGpuPassRangeCallbacks([](rhi::CommandList, rhi::Queue, const char*, const char*) { ++before; }, end);
	SETUP(Frame(host).empty() && before);
	auto built = host.BuildEpochGraph(0, "test");
	SETUP(built && built->Built());
	SETUP(host.StageEpochGraph(built).staged);
	host.SetGpuPassRangeCallbacks([](rhi::CommandList, rhi::Queue, const char*, const char*) { ++after; }, end);
	before = 0;
	SETUP(Frame(host).empty());
	if (before || !after) {
		std::printf("CONTROL FAILED: the attached graph called the old callback %u times, the new one %u times\n", before, after);
		return 2;
	}
	std::puts("CONTROL ok");
	const uint32_t epochs[] = { 0 };
	SETUP(host.AttachStagedEpochGraphs(epochs).attached);
	before = after = 0;
	SETUP(Frame(host).empty());
	if (before || !after) {
		std::printf("BUG orgres7-F3: expected the staged graph to call the callback set last, got %u calls of the old one and %u of the new one\n", before, after);
		return 1;
	}
	// The schedule trace turned on while a graph is staged reaches that graph too.
	auto next = host.BuildEpochGraph(0, "test");
	SETUP(next && next->Built());
	SETUP(host.StageEpochGraph(next).staged);
	host.SetScheduleTraceEnabled(true);
	SETUP(host.Graph(0)->ScheduleTraceEnabled());
	SETUP(host.AttachStagedEpochGraphs(epochs).attached);
	if (!host.Graph(0)->ScheduleTraceEnabled()) {
		std::puts("BUG orgres7-F3: the schedule trace was turned on while a graph was staged, and is off in it once attached");
		return 1;
	}
	return 0;
}

int Run(rhi::Device device, std::string_view name) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost::Desc desc{};
	desc.runtime = runtime;
	desc.framesInFlight = 2;
	if (name == "staged") desc.epochOrder = { 0 };
	if (name == "ranges") desc.submissionThread = desc.executeOnSubmissionThread = true;
	org::GraphHost host(desc);
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });
	const int result = name == "ranges" ? Ranges(host) : name == "registry" ? Registry(host) : name == "staged" ? Staged(host) : 2;
	if (!result) std::puts("PASS");
	std::fflush(nullptr);
	(void)device.WaitIdle();
	host.DestroyGraph();
	return result;
}

} // namespace

int main(int argc, char** argv) {
	if (argc != 2) return 2;
	Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter1> warp;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
		std::puts("SKIPPED: no WARP adapter");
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
		result = Run(device.Get(), argv[1]);
	} catch (const std::exception& error) {
		std::printf("SETUP FAILED: %s\n", error.what());
	}
	// The verdict is known; static destruction in this order isn't what is tested.
	(void)device->WaitIdle();
	std::fflush(nullptr);
	std::_Exit(result);
}
