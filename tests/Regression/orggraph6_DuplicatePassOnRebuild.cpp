// Review round 6, orggraph6-F2. WARP device, nothing is submitted.
//
// Two passes of one name are refused ("Pass names must be unique."), but only in a graph's first build. A rebuild keeps the pass
// builders (RenderGraph::Impl::ResetStructuralBuildState), and RenderGraph::GetOrCreateRenderPassBuilder does not note a name whose
// builder it finds. So a second pass of that name gets the first one's builder: its own pass object is never made, and the first one
// is listed twice.
//
// Returns 0: passed, 1: the bug, 2: broken control or setup, 77: no WARP device.
#include "OpenRenderGraph/Runtime.h"
#include "../../src/Render/RenderGraph/RenderGraphImpl.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "../TestTaskService.h"

#include <rhi.h>
#include <rhi_interop_dx12.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

namespace {
struct NamedPass final : org::RenderPass {
	void Setup() override {}
	void Cleanup() override {}
};

// Builds two passes of one name. Whether the second was refused.
bool SecondRefused(org::RenderGraph& graph) {
	graph.BuildRenderPass<NamedPass>("Same name");
	try {
		graph.BuildRenderPass<NamedPass>("Same name");
	} catch (const std::runtime_error&) {
		return true;
	}
	return false;
}
}  // namespace

int main() try {
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) return 77;
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	rhi::DevicePtr device;
	if (rhi::Failed(rhi::CreateD3D12Device(create, device)) || !device) return 77;
	auto runtime = org::Runtime::Create({.device = device.Get(), .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2)});
	int result = 0;
	{
		org::RenderGraph graph(runtime);
		const bool firstBuild = SecondRefused(graph);
		const auto firstCount = graph.PassBuilderCount();
		// What GraphInstance::Rebuild does before it declares again.
		graph.Internals().ResetForRebuild();
		const auto resetCount = graph.PassBuilderCount();
		if (!firstBuild || firstCount != 1 || resetCount != 0) {
			std::printf("CONTROL broken: first build refused %d with %zu builders (expected 1 with 1), %zu after the reset (expected 0)\n", firstBuild,
				firstCount, resetCount);
			result = 2;
		} else {
			std::printf("CONTROL ok\n");
			if (!SecondRefused(graph)) {
				std::printf("BUG orggraph6-F2: expected the rebuild to refuse a second pass of one name, got %zu passes from one builder\n",
					graph.PassBuilderCount());
				result = 1;
			} else {
				std::printf("PASS orggraph6-F2\n");
			}
		}
	}
	runtime.reset();
	return result;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
