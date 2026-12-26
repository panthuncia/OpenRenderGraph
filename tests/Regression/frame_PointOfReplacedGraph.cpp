// A graph is replaced while the submission thread still has work queued (GraphHost::Desc::submissionThread, one graph, no epochs).
// The point the replaced graph is released at is then filled in later, by the submission thread. It must still cover every queue the
// replaced graph submitted to, its own ones included, although the host has the new graph by then.
// Deterministic: a closure holds the submission thread from before the point is taken until after the replacement. WARP, one copy.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/QueueRegistry.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi.h>
#include <rhi_helpers.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <semaphore>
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
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

constexpr uint64_t kSubmitted = 7;

// The value the point waits for on a timeline. 0: the timeline is not in it.
uint64_t ValueOn(const org::GraphHost::GpuPoint& point, const std::shared_ptr<rhi::TimelinePtr>& timeline) {
	uint64_t value = 0;
	const auto look = [&](const auto& points) {
		for (const auto& [owner, at] : points)
			if (owner == timeline) value = (std::max)(value, at);
	};
	look(point.points);
	if (point.pending) look(point.pending->points);
	return value;
}

int Run(rhi::Device device) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost host(org::GraphHost::Desc{ .runtime = runtime, .submissionThread = true });
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });

	// The first graph has a queue of its own, with work on it (a signal stands for the work).
	std::shared_ptr<rhi::TimelinePtr> own;
	bool signalled = false;
	host.ExecuteFrame(nullptr, [&](org::RenderGraph& graph) {
		if (own) return;
		const auto slot = graph.CreateQueue(org::QueueKind::Copy, "ReviewOwnQueue", org::QueueAutoAssignmentPolicy::ManualOnly);
		auto& queues = graph.GetQueueRegistry();
		own = queues.GetFenceOwner(slot);
		queues.EnsureNextFenceValueAtLeast(slot, kSubmitted + 1);
		signalled = !rhi::Failed(queues.GetQueue(slot).Signal({ queues.GetFence(slot).GetHandle(), kSubmitted }));
	});
	SETUP(own && signalled);
	host.DrainSubmissions("test");
	const auto settled = host.SubmittedPoint();
	if (settled.pending || ValueOn(settled, own) != kSubmitted) {
		std::printf("CONTROL FAILED: with nothing queued the point has value %llu of the graph's own queue, not %llu\n",
			static_cast<unsigned long long>(ValueOn(settled, own)), static_cast<unsigned long long>(kSubmitted));
		return 2;
	}

	auto built = host.BuildEpochGraph(UINT32_MAX, "review");
	SETUP(built);
	// The hold ends by itself after a while, so an attach that waits for the thread fails a control and does not hang.
	std::binary_semaphore gate{ 0 };
	std::atomic<bool> held{ true };
	host.EnqueueOnSubmitThread([&] {
		(void)gate.try_acquire_for(std::chrono::seconds(10));
		held = false;
	});
	const auto point = host.SubmittedPoint();
	const auto attached = host.AttachEpochGraph(built);
	const bool heldThroughout = held.load();
	gate.release();
	if (!attached.attached || !point.pending || !heldThroughout || !point.Wait(5000)) {
		std::printf("CONTROL FAILED: attached %d (%s), the point was pending %d, the thread was held through the attach %d\n", attached.attached,
			attached.reason.c_str(), point.pending != nullptr, heldThroughout);
		host.DrainSubmissions("test");
		return 2;
	}
	std::puts("CONTROL ok");

	int result = 0;
	if (const auto value = ValueOn(point, own); value != kSubmitted) {
		std::printf("BUG: expected the point to wait for value %llu of the replaced graph's own queue, got %llu\n",
			static_cast<unsigned long long>(kSubmitted), static_cast<unsigned long long>(value));
		result = 1;
	}
	// The new graph runs, and the replaced one goes.
	host.ExecuteFrame();
	host.DrainSubmissions("test");
	(void)device.WaitIdle();
	host.DestroyGraph();
	if (host.RetiredGraphCount() != 0) {
		std::printf("BUG: expected no replaced graph after DestroyGraph, got %zu\n", host.RetiredGraphCount());
		result = 1;
	}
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
