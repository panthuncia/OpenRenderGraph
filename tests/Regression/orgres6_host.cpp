// GraphHost: rebuild requests against graphs that are built or staged but not attached yet, and the host thread's wait for a pinned copy.
// One case per run, named by the argument:
//   lookup   orgres-F1: RequestRebuildFor(id) must reach a graph that looked id up and is not attached yet. Expected: GraphHostClass.h,
//            RequestRebuildFor ("The graphs that looked id up by name [...] are built again").
//   pinned   orgres-F2: the host's thread sleeps while the pinned copy's run is neither sealed nor done. Expected: HostStatistics.h,
//            AsyncStats::copiesBusy (a ticket is held for the next seal), so it is counted about once a wait.
//   dropped  orgres-F3: dropping a staged graph leaves the rebuild asked for. Expected: StageEpochGraph's comment ("a staged graph
//            dropped before its attach answers nothing") and persistent-epochs.md ("A frozen graph is only ever replaced").
//   older    orgres-F4: a build older than the staged one is refused at AttachEpochGraph, as StageEpochGraph refuses it. Expected:
//            AttachRefusal::NewerStaged, and AttachEpochGraph's own comment ("or would have been rejected below").
// GPU (WARP): 256-byte copies. "pinned" holds the queue at a fence for 0.4 s in all, far below any driver timeout.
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

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <typeindex>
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
	// Nothing but its bindings changes what it records. A pass that reports no revision is never part of a recording that is
	// submitted again, and a revision-driven epoch takes no other.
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

// A graph built while this names something looks that name up, and does without when nothing is registered under it.
std::string g_optionalInput;

class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
	Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	void GatherStructuralPasses(org::RenderGraph& graph, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
		if (!g_optionalInput.empty()) (void)graph.RequestResourcePtr(org::ResourceIdentifier(g_optionalInput), true);
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

struct Revision final : org::IHostExecutionData {
	const void* TryGet(std::type_index) const noexcept override { return nullptr; }
};

constexpr std::array<uint32_t, 1> kEpoch{ 0 };

int Lookup(org::GraphHost& host) {
	host.ExecuteFrame();
	const org::ResourceIdentifier staged("review6.late.staged"), held("review6.late.held");
	if (host.RequestRebuildFor(staged) != 0 || host.RebuildRequested(0)) {
		std::puts("CONTROL FAILED: a graph that never looked the name up was asked to be built again");
		return 2;
	}
	// The next graph looks the name up and does not find it.
	g_optionalInput = "review6.late.staged";
	auto built = host.BuildEpochGraph(0, "test: looks up the first name");
	SETUP(built && built->Built() && built->Graph()->LookedUp(staged));
	SETUP(host.StageEpochGraph(built).staged);
	// Now something is registered under it, and the graphs that asked for it are to be built again.
	const auto markedStaged = host.RequestRebuildFor(staged, "test: the first name is registered");
	SETUP(host.AttachStagedEpochGraphs(kEpoch).attached);
	const bool stagedAsked = host.RebuildRequested(0);
	const bool attachedCounts = host.RequestRebuildFor(staged, "test: control") == 1 && host.RebuildRequested(0);
	if (!attachedCounts) {
		std::puts("CONTROL FAILED: the attached graph's lookup is not seen");
		return 2;
	}

	// The same with a build its caller still holds, as a build lane does until the next frame boundary.
	g_optionalInput = "review6.late.held";
	built = host.BuildEpochGraph(0, "test: looks up the second name");
	SETUP(built && built->Built() && built->Graph()->LookedUp(held));
	(void)host.RequestRebuildFor(held, "test: the second name is registered");
	const auto attached = host.AttachEpochGraph(built);
	// Refusing the build is an answer too: its caller asks for another.
	const bool heldAsked = !attached.attached || host.RebuildRequested(0);
	std::puts("CONTROL ok");
	if (!stagedAsked)
		std::printf("BUG orgres-F1 staged: expected a rebuild of epoch 0 (its staged graph looked the name up), got none (%zu epochs marked)\n", markedStaged);
	if (!heldAsked) std::puts("BUG orgres-F1 held: expected a rebuild of epoch 0 after the attach (its graph looked the name up), got none");
	return stagedAsked && heldAsked ? 0 : 1;
}

int Dropped(org::GraphHost& host) {
	host.ExecuteFrame();
	const auto stageAndDrop = [&](bool& askedBefore) {
		host.RequestRebuild(0, "test");
		askedBefore = host.RebuildRequested(0);
		auto built = host.BuildEpochGraph(0, "test");
		return built && built->Built() && host.StageEpochGraph(built).staged && host.DropStagedEpochGraphs(kEpoch) == 1;
	};
	bool asked = false;
	SETUP(stageAndDrop(asked) && asked);
	if (!host.RebuildRequested(0)) {
		std::puts("CONTROL FAILED: without async epochs the dropped graph answered the request");
		return 2;
	}
	host.SetAsyncEpochs({ 0 });
	host.SubmitEpoch(0, {});
	host.SealSubmitted();
	if (host.RebuildRequested(0)) {
		std::puts("CONTROL FAILED: the build at the start of the async epochs did not answer the request");
		return 2;
	}
	SETUP(stageAndDrop(asked) && asked);
	std::puts("CONTROL ok");
	if (host.RebuildRequested(0)) return 0;
	std::puts("BUG orgres-F3: expected the rebuild still asked for once the staged graph was dropped, got no request (and the attached graph is frozen)");
	return 1;
}

int Older(org::GraphHost& host) {
	host.ExecuteFrame();
	auto older = host.BuildEpochGraph(0, "test: older");
	auto newer = host.BuildEpochGraph(0, "test: newer");
	SETUP(older && older->Built() && newer && newer->Built());
	const auto staged = host.StageEpochGraph(newer);
	SETUP(staged.staged && host.StagedGeneration(0) == staged.generation);
	const auto again = host.StageEpochGraph(older);
	if (again.staged || again.attached || again.refusal != org::GraphHost::AttachRefusal::NewerStaged || !older) {
		std::puts("CONTROL FAILED: the staging of a build older than the staged one was not refused");
		return 2;
	}
	std::puts("CONTROL ok");
	const auto attached = host.AttachEpochGraph(older);
	const bool kept = host.StagedGeneration(0) == staged.generation;
	(void)host.DropStagedEpochGraphs(kEpoch);
	if (!attached.attached && kept) return 0;
	std::printf("BUG orgres-F4: expected the older build refused and the newer one still staged, got attached %d, still staged %d\n", attached.attached, kept);
	return 1;
}

int Pinned(org::GraphHost& host, rhi::Device device) {
	host.SetAsyncEpochs({ 0 }, { 0 });
	struct Result {
		std::atomic<bool> done{ false };
		std::shared_ptr<const org::GraphHost::EpochRecording> recording;
	};
	const auto result = std::make_shared<Result>();
	SETUP(host.RequestEpochRecording(0, std::make_shared<Revision>(), [result](std::shared_ptr<const org::GraphHost::EpochRecording> made, std::exception_ptr error) {
		try {
			if (error) std::rethrow_exception(error);
		} catch (const std::exception& failure) {
			std::printf("the recording failed: %s\n", failure.what());
		}
		result->recording = std::move(made);
		result->done.store(true, std::memory_order_release);
	}));
	for (const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5); !result->done.load(std::memory_order_acquire);) {
		SETUP(std::chrono::steady_clock::now() < deadline);
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	const auto recording = result->recording;
	SETUP(recording && recording->copies.size() == 2 && recording->copies[0] && recording->copies[1]);

	rhi::TimelinePtr gate;
	SETUP(!rhi::Failed(device.CreateTimeline(gate, 0, "gate")) && gate);
	uint64_t opened = 0;
	const auto submit = [&](uint32_t copy) {
		host.SetEpochCopy(0, copy);
		host.SubmitEpoch(0, {}, {}, recording);
	};
	// How often the host's thread found the copy busy while the run of `copy` is neither sealed nor done.
	const auto busyWhileHeld = [&](uint32_t copy, uint64_t& busy, bool& ready) {
		const rhi::TimelinePoint point{ gate->GetHandle(), opened + 1 };
		if (rhi::Failed(device.GetQueue(rhi::QueueKind::Graphics).Submit({}, { .waits = { &point, 1 } }))) return false;
		try {
			submit(copy);
		} catch (...) {
			(void)gate->HostSignal(++opened);  // the teardown waits for the queue
			throw;
		}
		(void)host.TakeAsyncStats();
		std::this_thread::sleep_for(std::chrono::milliseconds(200));
		ready = host.EpochTicketReady(0);
		busy = host.TakeAsyncStats().copiesBusy;
		return gate->HostSignal(++opened) == rhi::Result::Ok;
	};
	// The frame's end, and a frame without the epoch: it runs every other frame.
	const auto endFrames = [&] {
		host.SealSubmitted();
		const bool idle = device.WaitIdle() == rhi::Result::Ok;
		host.SealSubmitted();
		return idle;
	};
	submit(0);
	SETUP(endFrames());
	// From copy 0 to copy 1: the next one is copy 0, which is idle.
	uint64_t control = 0, busy = 0;
	bool ready = false;
	SETUP(busyWhileHeld(1, control, ready));
	SETUP(endFrames());
	if (!ready || control != 0) {
		std::printf("CONTROL FAILED: with the next copy idle: ticket ready %d, found busy %llu times\n", ready, static_cast<unsigned long long>(control));
		return 2;
	}
	// Copy 1 again, as with two frames in flight and an epoch that runs every other frame: the next one is copy 1, just submitted.
	SETUP(busyWhileHeld(1, busy, ready));
	SETUP(endFrames());
	if (ready) {
		std::puts("CONTROL FAILED: a ticket was ready for a copy whose run is held on the GPU");
		return 2;
	}
	std::puts("CONTROL ok");
	if (busy <= 8) return 0;
	std::printf("BUG orgres-F2: expected the host's thread to find the pinned copy busy about once in 200 ms (at most 8), got %llu times\n",
		static_cast<unsigned long long>(busy));
	return 1;
}

int Run(rhi::Device device, std::string_view which) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	const auto to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
	org::GraphHost host(org::GraphHost::Desc{ .runtime = runtime, .framesInFlight = 2, .epochOrder = { 0 }, .reuseRecordings = which == "pinned" });
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });
	int result = 2;
	if (which == "lookup") result = Lookup(host);
	else if (which == "dropped") result = Dropped(host);
	else if (which == "older") result = Older(host);
	else if (which == "pinned") result = Pinned(host, device);
	else std::puts("SETUP FAILED: name a case: lookup, pinned, dropped or older");
	(void)device.WaitIdle();
	host.SetAsyncEpochs({});
	host.DestroyGraph();
	if (!result) std::puts("PASS");
	return result;
}

} // namespace

int main(int argc, char** argv) {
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
		result = Run(device.Get(), argc > 1 ? argv[1] : "");
	} catch (const std::exception& error) {
		std::printf("SETUP FAILED: %s\n", error.what());
	}
	// The verdict is known; static destruction in this order isn't what is tested.
	(void)device->WaitIdle();
	std::fflush(nullptr);
	std::_Exit(result);
}
