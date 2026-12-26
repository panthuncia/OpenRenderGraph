// GraphHost: a build that failed after it looked an optional name up is built again once something is registered under the name.
// Expected: GraphHostClass.h, RequestRebuildFor ("The graphs that looked id up by name [...] are built again"), a failed build's
// lookups included.
//   held     the name is registered while the caller still holds the failed build, as a build lane does until the frame boundary.
//   refused  the name is registered after the host refused the failed build.
//   own      the host's own build (ExecuteFrame) failed, and its old graph was kept.
// GPU (WARP): the graph has one 256-byte copy.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/PassExecutionContext.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ResourceIdentifier.h"

#include <rhi.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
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
	void Revision(std::vector<uint64_t>&) const {}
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

// A graph built while this names something looks that name up, finds nothing, and fails to build.
std::string g_missingInput;

class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
	Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	void GatherStructuralPasses(org::RenderGraph& graph, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
		if (!g_missingInput.empty() && !graph.RequestResourcePtr(org::ResourceIdentifier(g_missingInput), true))
			throw std::runtime_error("test: " + g_missingInput + " is not registered");
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

int Cases(org::GraphHost& host) {
	host.ExecuteFrame();
	SETUP(!host.RebuildRequested(0));
	const org::ResourceIdentifier held("d285.held"), refused("d285.refused"), own("d285.own"), never("d285.never");
	int bugs = 0;

	g_missingInput = "d285.held";
	auto built = host.BuildEpochGraph(0, "test: held");
	SETUP(built && !built->Built());
	SETUP(host.RequestRebuildFor(never, "test: control") == 0);
	(void)host.RequestRebuildFor(held, "test: the name is registered");
	SETUP(!host.AttachEpochGraph(built).attached);
	if (!host.RebuildRequested(0)) {
		std::puts("BUG held: expected a rebuild of epoch 0 (its failed build looked the name up), got none");
		++bugs;
	}

	// A graph that builds answers the request, and the failed build no longer counts.
	const auto attachGood = [&] {
		g_missingInput.clear();
		auto good = host.BuildEpochGraph(0, "test: builds");
		return good && good->Built() && host.AttachEpochGraph(good).attached && !host.RebuildRequested(0);
	};
	SETUP(attachGood());
	if (host.RequestRebuildFor(held, "test: control") != 0 || host.RebuildRequested(0)) {
		std::puts("CONTROL FAILED: a failed build's lookup still counts after a later graph was attached");
		return 2;
	}

	g_missingInput = "d285.refused";
	built = host.BuildEpochGraph(0, "test: refused");
	SETUP(built && !built->Built());
	SETUP(!host.AttachEpochGraph(built).attached && !host.RebuildRequested(0));
	SETUP(host.RequestRebuildFor(never, "test: control") == 0 && !host.RebuildRequested(0));
	if (host.RequestRebuildFor(refused, "test: the name is registered") != 1 || !host.RebuildRequested(0)) {
		std::puts("BUG refused: expected a rebuild of epoch 0 (its refused build looked the name up), got none");
		++bugs;
	}

	SETUP(attachGood());
	g_missingInput = "d285.own";
	host.RequestRebuild(0, "test: own");
	host.ExecuteFrame();
	SETUP(!host.RebuildRequested(0));
	if (host.RequestRebuildFor(own, "test: the name is registered") != 1 || !host.RebuildRequested(0)) {
		std::puts("BUG own: expected a rebuild of epoch 0 (the host's failed build looked the name up), got none");
		++bugs;
	}
	return bugs ? 1 : 0;
}

int Run(rhi::Device device) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost host(org::GraphHost::Desc{ .runtime = runtime, .framesInFlight = 2, .epochOrder = { 0 } });
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });
	const int result = Cases(host);
	(void)device.WaitIdle();
	host.DestroyGraph();
	if (!result) std::puts("PASS");
	return result;
}

} // namespace

int main() {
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
		result = Run(device.Get());
	} catch (const std::exception& error) {
		std::printf("SETUP FAILED: %s\n", error.what());
	}
	// The verdict is known; static destruction in this order isn't what is tested.
	(void)device->WaitIdle();
	std::fflush(nullptr);
	std::_Exit(result);
}
