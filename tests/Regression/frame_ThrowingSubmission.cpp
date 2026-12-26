// SubmitEpoch throws on the submitting thread, without a submission thread: once from the caller's own beforeSubmit, once from the
// submission itself (a texture staged after a queue used it). The epoch must stay usable or be reported as failed. It must never be left
// with a ticket that is neither submitted nor given back: its next SubmitEpoch would wait forever.
// The test asks for the next ticket with a deadline instead of submitting, so the bug does not hang it. WARP, next to no GPU work.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/Runtime/IUploadService.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include "Resources/TextureDescription.h"

#include <rhi.h>
#include <rhi_helpers.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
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
class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
	Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	void GatherStructuralPasses(org::RenderGraph&, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

// Whether the epoch's next ticket is prepared within a few seconds.
bool TicketComes(const org::GraphHost& host) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
	while (!host.EpochTicketReady(0)) {
		if (std::chrono::steady_clock::now() > deadline) return false;
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	return true;
}

int Run(rhi::Device device) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost host(org::GraphHost::Desc{ .runtime = runtime, .epochOrder = { 0 } });
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });
	host.SetAsyncEpochs({ 0 });
	for (int frame = 0; frame < 3; ++frame) {
		host.SubmitEpoch(0, {});
		host.SealSubmitted();
	}
	if (!TicketComes(host)) {
		std::puts("CONTROL FAILED: no ticket followed a submission that went well");
		return 2;
	}
	std::puts("CONTROL ok");
	int result = 0;

	// The caller's commit throws. Nothing was submitted, and the epoch is fine.
	bool caught = false;
	try {
		host.SubmitEpoch(0, [](org::RenderGraph&) { throw std::runtime_error("the test's commit"); });
	} catch (const std::runtime_error& error) {
		caught = std::string(error.what()) == "the test's commit";
	}
	if (!caught) {
		std::puts("CONTROL FAILED: the exception of beforeSubmit did not come out of SubmitEpoch");
		return 2;
	}
	if (host.EpochFailed(0) || !TicketComes(host)) {
		std::printf("BUG: expected another ticket after a commit that threw, got none in 5 s (epoch failed %d)\n", host.EpochFailed(0));
		return 1;
	}
	host.SubmitEpoch(0, {});
	host.SealSubmitted();

	// The submission throws: its upload goes into a texture an earlier submission wrote.
	org::TextureDescription description{};
	description.contentLifetime = rhi::ContentLifetime::Transient;
	description.imageDimensions.push_back({ 4, 4, 0, 0 });
	description.format = rhi::Format::R32_Float;
	description.channels = 1;
	description.hasSRV = true;
	const auto texture = org::PixelBuffer::CreateShared(description);
	SETUP(texture && host.Uploads());
	const std::array<float, 16> texels{};
	const auto upload = [&](org::RenderGraph&) {
		const rhi::helpers::SubresourceData source{ texels.data(), 16, 64 };
		host.Uploads()->UploadTextureSubresources(org::runtime::UploadTarget::FromShared(texture), description.format, 4, 4, 1, 1, 1, &source, 1);
	};
	host.SubmitEpoch(0, upload);
	host.SealSubmitted();
	caught = false;
	try {
		host.SubmitEpoch(0, upload);
	} catch (const std::exception& error) {
		caught = true;
		std::printf("the second upload: %s\n", error.what());
	}
	if (!caught) {
		std::puts("CONTROL FAILED: an upload into a texture in use was taken, so no submission failed");
		return 2;
	}
	if (!host.EpochFailed(0) && !TicketComes(host)) {
		std::puts("BUG: expected the epoch to be failed or to have another ticket after a submission that threw, got neither in 5 s");
		return 1;
	}
	// Built again, it runs.
	(void)host.PollEpochFailures();
	host.RequestRebuild(0, "test");
	host.SubmitEpoch(0, {});
	host.SealSubmitted();
	if (host.EpochFailed(0)) {
		std::puts("BUG: expected the epoch to run once its graph was built again, got a failed epoch");
		result = 1;
	}
	(void)device.WaitIdle();
	host.SetAsyncEpochs({});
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
