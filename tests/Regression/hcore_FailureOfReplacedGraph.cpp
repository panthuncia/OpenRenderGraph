// A graph whose execution fails on the submission thread (GraphHost::Desc::executeOnSubmissionThread) is replaced before the epoch's
// next ExecuteFrame. The failure is the old graph's: docs/persistent-epochs.md and PollEpochFailures say a failure of a replaced build
// is dropped, and that a rebuild recovers. So the new graph must run. Three replacements: an attach after the failure, an attach while
// the execution that will fail is still queued, and DestroyGraph.
// Deterministic: the submission thread is drained after the failing execution, or a closure holds it through the attach. WARP, one copy.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi.h>
#include <rhi_helpers.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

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
#include <utility>
#include <vector>

namespace {

#define SETUP(condition) do { if (!(condition)) { std::printf("SETUP FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); return 2; } } while (false)

// The next recording of the copy throws, once.
std::atomic<bool> g_failRecord{ false };
std::atomic<uint32_t> g_records{ 0 };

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
		if (g_failRecord.exchange(false)) throw std::runtime_error("test: the copy fails to record");
		recording.Commands().CopyBufferRegion(recording.Resolve(bindings.to).GetHandle(), 0, recording.Resolve(bindings.from).GetHandle(), 0, 256);
		g_records.fetch_add(1);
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

// Runs a frame and lets the submission thread finish it. The error the epoch failed with, or nothing.
std::string Frame(org::GraphHost& host) {
	std::string error;
	try {
		host.ExecuteFrame();
	} catch (const org::GraphHost::EpochFailedError& failed) {
		error = failed.what();
	}
	host.DrainSubmissions("test");
	return error;
}

// A frame whose execution fails on the submission thread, and nowhere before.
bool FailOnThread(org::GraphHost& host) {
	(void)host.TakeSubmitThreadStats();
	g_failRecord = true;
	const auto error = Frame(host);
	const auto failed = host.TakeSubmitThreadStats().failedExecutions;
	if (error.empty() && failed == 1 && !g_failRecord) return true;
	std::printf("CONTROL FAILED: the failing frame: ExecuteFrame's error '%s', %llu executions failed on the thread, the copy was asked to record %d\n",
		error.c_str(), static_cast<unsigned long long>(failed), !g_failRecord);
	return false;
}

// Whether the epoch's new graph runs its copy.
bool Runs(org::GraphHost& host, std::string& error) {
	const auto before = g_records.load();
	error = Frame(host);
	return error.empty() && g_records.load() > before;
}

int Run(rhi::Device device) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost::Desc desc{};
	desc.runtime = runtime;
	desc.submissionThread = true;
	desc.executeOnSubmissionThread = true;
	org::GraphHost host(desc);
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });

	// Control: the graph runs. A failure with no replacement fails the epoch at its next frame, and a rebuild recovers.
	std::string error;
	SETUP(host.ExecutionsOnSubmissionThread());
	SETUP(Runs(host, error));
	if (!FailOnThread(host)) return 2;
	const auto reported = Frame(host);
	const auto polled = host.PollEpochFailures();
	host.RequestRebuild("test");
	const bool recovered = Runs(host, error);
	if (reported.empty() || polled != 1 || !recovered) {
		std::printf("CONTROL FAILED: the next frame's error '%s', %zu failures reported, a rebuild recovers %d (%s)\n", reported.c_str(), polled, recovered,
			error.c_str());
		return 2;
	}
	std::puts("CONTROL ok");

	int result = 0;
	// The failed graph is replaced by an attach.
	if (!FailOnThread(host)) return 2;
	auto built = host.BuildEpochGraph(UINT32_MAX, "test");
	SETUP(built);
	const auto attached = host.AttachEpochGraph(built);
	if (!attached.attached) {
		std::printf("SETUP FAILED: the attach was refused: %s\n", attached.reason.c_str());
		return 2;
	}
	SETUP(!host.EpochFailed(UINT32_MAX));
	if (!Runs(host, error)) {
		std::printf("BUG attach: expected the attached graph to run, got '%s' (its failures reported: %zu)\n", error.c_str(), host.PollEpochFailures());
		result = 1;
		host.RequestRebuild("test");
		SETUP(Runs(host, error));
	}

	// The graph is replaced by an attach while its execution is still queued, and that execution fails after the attach.
	built = host.BuildEpochGraph(UINT32_MAX, "test");
	SETUP(built);
	(void)host.TakeSubmitThreadStats();
	// The hold ends by itself after a while, so an attach that waits for the thread fails a control and does not hang.
	struct Hold {
		std::binary_semaphore gate{ 0 };
		std::atomic<bool> held{ true };
	};
	const auto hold = std::make_shared<Hold>();
	host.EnqueueOnSubmitThread([hold] {
		(void)hold->gate.try_acquire_for(std::chrono::seconds(10));
		hold->held = false;
	});
	g_failRecord = true;
	host.ExecuteFrame();
	const auto late = host.AttachEpochGraph(built);
	const bool heldThroughout = hold->held.load() && g_failRecord.load();
	hold->gate.release();
	const auto recordsBefore = g_records.load();
	const auto lateError = Frame(host);  // waits for the old graph's execution first
	const auto lateFailures = host.TakeSubmitThreadStats().failedExecutions;
	if (!late.attached || !heldThroughout || lateFailures != 1) {
		std::printf("CONTROL FAILED: attached %d (%s), the thread was held through the attach %d, %llu executions failed on it\n", late.attached,
			late.reason.c_str(), heldThroughout, static_cast<unsigned long long>(lateFailures));
		return 2;
	}
	if (!lateError.empty() || g_records.load() == recordsBefore) {
		std::printf("BUG late failure: expected the graph attached before the old one's execution failed to run, got '%s'\n", lateError.c_str());
		result = 1;
		host.RequestRebuild("test");
		SETUP(Runs(host, error));
	}

	// The failed graph is destroyed, and the next frame builds another.
	if (!FailOnThread(host)) return 2;
	host.DestroyGraph();
	if (!Runs(host, error)) {
		std::printf("BUG destroy: expected the graph built after DestroyGraph to run, got '%s'\n", error.c_str());
		result = 1;
	}
	host.DrainSubmissions("test");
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
