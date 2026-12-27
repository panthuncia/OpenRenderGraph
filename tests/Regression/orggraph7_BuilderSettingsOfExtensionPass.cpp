// Review round 7, orggraph7-F1. WARP device, nothing is submitted.
//
// A pass sets its device affinity and its geometry flag on the builder while it declares. RenderPassBuilder::Finalize copies both to the
// pass's parameters, so a pass the app builds keeps them. An extension's pass goes through RenderGraph::Impl::MaterializeExternalPass
// instead, which reads only the parameters: both settings are lost, without a message.
//
// Expected: the same pass class has the same parameters whichever way it enters the graph. The app-built pass is the control.
//
// Returns 0: passed, 1: the bug, 2: broken control or setup, 77: no WARP device.
#include "OpenRenderGraph/Runtime.h"
#include "../../src/Render/RenderGraph/RenderGraphImpl.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/Runtime/ScopedActiveGraphServices.h"
#include "../TestTaskService.h"

#include <rhi.h>
#include <rhi_interop_dx12.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {
// The graph's pass list is private, and nothing public shows a pass's parameters. An explicit instantiation may name a private member.
using PassList = std::vector<org::RenderGraph::Impl::AnyPassAndResources>;
struct PassListTag {
	using Type = PassList org::RenderGraph::Impl::*;
	friend Type MemberOf(PassListTag);
};
template<class Tag, typename Tag::Type Member>
struct OpenMember {
	friend typename Tag::Type MemberOf(Tag) { return Member; }
};
template struct OpenMember<PassListTag, &org::RenderGraph::Impl::m_masterPassList>;

struct DeclaringPass final : org::RenderPass {
	void Setup() override {}
	void Cleanup() override {}

protected:
	void DeclareResourceUsages(org::RenderPassBuilder* builder) override {
		builder->IsGeometryPass();
		builder->RequireBackend(rhi::Backend::Vulkan);
	}
};

class Extension final : public org::IRenderGraphExtension {
public:
	void GatherStructuralPasses(org::RenderGraph&, std::vector<org::ExternalPassDesc>& out) override {
		out.push_back(org::ExternalPassDesc::Render("extension", std::make_shared<DeclaringPass>()));
	}
};

struct Settings {
	bool found = false, geometry = false, required = false;
};

Settings SettingsOf(org::RenderGraph& graph, std::string_view name) {
	Settings settings;
	for (const auto& any : graph.Internals().*MemberOf(PassListTag{}))
		std::visit([&](const auto& value) {
			if constexpr (requires { value.resources.backendAffinity; }) {
				if (value.name != name) return;
				settings.found = true;
				settings.geometry = value.resources.isGeometryPass;
				settings.required = value.resources.backendAffinity.strength == org::BackendAffinityStrength::Required
					&& value.resources.backendAffinity.backend == rhi::Backend::Vulkan;
			}
		}, any.pass);
	return settings;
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
		graph.RegisterExtension(std::make_unique<Extension>(), "review7.extension");
		graph.UseRuntimeServices();
		org::runtime::ScopedActiveGraphServices services(graph.GetUploadService(), graph.GetDescriptorService());
		graph.BuildRenderPass<DeclaringPass>("app");
		graph.PrepareExtensionsForBuild();
		graph.Internals().CompileStructural();
		graph.FinishExtensionsBuild();
		const auto app = SettingsOf(graph, "app");
		const auto extension = SettingsOf(graph, "extension");
		if (!app.found || !app.geometry || !app.required || !extension.found) {
			std::printf("CONTROL broken: app pass found %d geometry %d required backend %d, extension pass found %d (expected 1 for all)\n", app.found,
				app.geometry, app.required, extension.found);
			result = 2;
		} else {
			std::printf("CONTROL ok\n");
			if (!extension.geometry || !extension.required) {
				std::printf("BUG orggraph7-F1: expected the extension's pass to keep geometry 1 and required backend 1, got %d and %d\n",
					extension.geometry, extension.required);
				result = 1;
			} else {
				std::printf("PASS orggraph7-F1\n");
			}
		}
	}
	runtime.reset();
	return result;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
