// Review round 8, area orghost: who owns resources and epochs over time, for hosts that drive the graph through GraphHost, the
// contributor ABI and the relocation service. One case per run, named by the argument:
//   kept_recording  orghost-F1: a rebuild that fails keeps the epoch's graph, and the recordings made on it stay submittable.
//                   Expected: EpochBuilds.h, EpochFailure ("A failed build keeps the graph the epoch had (keptGraph), which runs as
//                   before") and EpochRecording.h ("While the caller holds it, the epoch's tickets admit it as a candidate").
//   export          orghost-F4: a contributor's pass gets the export's resource of the last structural build. Expected:
//                   ContributorHost.h, Export ("`resource` is called on the owner thread at each structural build").
//   extents         orghost-F5: a contributor's passes come back when a render size of zero goes back to the size before it.
//                   Expected: ContributorHost.h, Poll (a build is requested when the extents changed); the control returns to
//                   another size, and the passes come back.
//   foreign_order   orghost-F6: of two moves of one import, given in one poll of a commit that fails, the newer one is followed.
//                   Expected: Service::KeepForeign ("The resource goes straight to the newest storage"); the control gives the
//                   same two moves in two polls.
// Harness after tests/Regression/orgres6_host.cpp, orgres_warp.cpp and tests/RelocationTests.cpp (FaultyCommit).
// GPU (WARP): 256-byte copies, a 64x64 texture that nothing draws to.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <OpenRenderGraph/ContributorHost.h>
#include <OpenRenderGraph/ExternalClient.h>
#include <OpenRenderGraph/GraphHost.h>
#include <OpenRenderGraph/Runtime.h>

#include "../TestTaskService.h"
#include "Render/PassBuilders.h"
#include "Render/PassExecutionContext.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ExternalBufferResource.h"
#include "Resources/Relocation.h"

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
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <typeindex>
#include <utility>
#include <vector>

namespace {

#define SETUP(condition) do { if (!(condition)) { std::printf("SETUP FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); return 2; } } while (false)

constexpr uint64_t kBytes = 256;

struct Bindings {
	org::ResourceBindingToken from, to;
};
class CopyPass final : public org::TypedRenderGraphPass<CopyPass, org::EmptyPassFrameData, Bindings> {
public:
	CopyPass(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	// Nothing but its bindings changes what it records; a revision-driven epoch takes no pass that reports no revision.
	void Revision(std::vector<uint64_t>&) const {}
	Bindings Declare(org::PassBuilder& builder) {
		builder.PreferQueue(org::QueueKind::Graphics);
		Bindings bindings;
		bindings.from = builder.CopySource(m_from);
		bindings.to = builder.CopyDestination(m_to);
		return bindings;
	}
	static void Record(const Bindings& bindings, org::PassRecordContext& recording) {
		recording.Commands().CopyBufferRegion(recording.Resolve(bindings.to).GetHandle(), 0, recording.Resolve(bindings.from).GetHandle(), 0, kBytes);
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

// While set, a graph cannot be built: a host's pass declaration that throws.
bool g_failBuilds = false;

class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
	Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
	void GatherStructuralPasses(org::RenderGraph&, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
		if (g_failBuilds) throw std::runtime_error("test: this build fails");
		out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
	}

private:
	std::shared_ptr<org::Buffer> m_from, m_to;
};

std::shared_ptr<org::Buffer> MakeBuffer() {
	return org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, kBytes);
}

// ---- F1 ----

struct Revision final : org::IHostExecutionData {
	const void* TryGet(std::type_index) const noexcept override { return nullptr; }
};

int KeptRecording(org::GraphHost& host, rhi::Device device) {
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
	SETUP(recording);
	const auto run = [&] {
		host.SubmitEpoch(0, {}, {}, recording);
		host.SealSubmitted();
		const bool idle = device.WaitIdle() == rhi::Result::Ok;
		host.SealSubmitted();
		return idle;
	};
	for (int i = 0; i < 3; ++i) SETUP(run());
	const auto build = host.BuildGeneration(0);
	SETUP(build != 0 && recording->buildGeneration == build);
	std::puts("CONTROL ok");

	// A rebuild that fails, as with a declaration that throws or a pipeline that is not there yet.
	g_failBuilds = true;
	host.RequestRebuild(0, "test: a build that fails");
	try {
		SETUP(run());
	} catch (const std::logic_error& error) {
		SETUP(host.BuildGeneration(0) == build && !host.EpochFailed(0));
		std::printf("BUG orghost-F1: expected the held recording of build %llu, which the failed rebuild kept, to be submitted, got: %s\n",
			static_cast<unsigned long long>(build), error.what());
		return 1;
	}
	SETUP(host.BuildGeneration(0) == build && !host.EpochFailed(0));
	SETUP(host.PollEpochFailures() == 1);  // the build did fail
	SETUP(run());
	return 0;
}

// ---- contributors ----

struct Contributor {
	ORGRenderGraphAPI api{ sizeof(ORGRenderGraphAPI) };
	bool relative = false;       // its pass writes a render-relative texture of its own, else the host's export
	uint32_t prepared = 0;
	basicrhi_c_resource bound{};  // what the last preparation was given
};
Contributor* g_contributor = nullptr;

void ORG_RG_CALL RecordNothing(const void*, const ORGRecordContext*) {}
void ORG_RG_CALL DestroyNothing(void*) {}

ORGStatus ORG_RG_CALL Prepare(void*, const ORGPrepareContext* context, ORGPreparedPass* out) {
	if (context->bindingCount != 1) return ORG_RG_E_INVALID_ARGUMENT;
	g_contributor->bound = context->bindings[0].resource;
	++g_contributor->prepared;
	out->data = nullptr;
	out->record = RecordNothing;
	out->destroy = DestroyNothing;
	return ORG_RG_OK;
}

ORGStatus ORG_RG_CALL Declare(void*, ORGBuildHandle build) {
	const char* target = "review.output";
	if (g_contributor->relative) {
		target = "review.contributor.target";
		ORGResourceDesc desc{};
		desc.structSize = sizeof(desc);
		desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
		desc.id = target;
		desc.lifetime = ORG_RG_RESOURCE_PERSISTENT;
		desc.dimension = ORG_RG_RESOURCE_TEXTURE_2D;
		desc.heapClass = ORG_RG_HEAP_DEVICE_LOCAL;
		desc.sizing = ORG_RG_SIZE_RENDER_RELATIVE;
		desc.format = ORG_RG_FORMAT_R8G8B8A8_UNORM;
		desc.depthOrArraySize = desc.mipLevels = desc.sampleCount = 1;
		desc.widthScale = desc.heightScale = 1.0f;
		desc.allowedUsages = ORG_RG_USAGE_SHADER_RESOURCE | ORG_RG_USAGE_COPY_DESTINATION;
		if (const auto status = g_contributor->api.DeclareResource(build, &desc); status != ORG_RG_OK) return status;
	}
	ORGResourceAccessDesc access{};
	access.structSize = sizeof(access);
	access.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	access.resourceId = target;
	access.binding = 1;
	access.access = ORG_RG_ACCESS_COPY_DESTINATION;
	access.range = { 0, UINT32_MAX, 0, UINT32_MAX };
	access.elementCount = UINT32_MAX;
	ORGPassDesc pass{};
	pass.structSize = sizeof(pass);
	pass.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	pass.id = "review.contributor.pass";
	pass.kind = ORG_RG_PASS_COPY;
	pass.queue = ORG_RG_QUEUE_FORCE_GRAPHICS;
	pass.accesses = &access;
	pass.accessCount = 1;
	pass.prepare = Prepare;
	return g_contributor->api.DeclarePass(build, &pass);
}

int Register(org::GraphHost& host, org::contributor::ContributorHost& contributors, Contributor& contributor) {
	g_contributor = &contributor;
	SETUP(org::contributor::ContributorHost::GetAPI(ORG_RENDER_GRAPH_API_CURRENT, &contributor.api) == ORG_RG_OK);
	ORGContributorDesc desc{};
	desc.structSize = sizeof(desc);
	desc.apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	desc.id = "review.contributor";
	desc.kind = ORG_RG_CONTRIBUTOR_REQUIRED;
	desc.build = Declare;
	ORGRegistrationHandle handle{};
	SETUP(contributor.api.RegisterContributor(&desc, &handle) == ORG_RG_OK);
	host.AddExtension("org.contributors", [&contributors] { return contributors.CreateExtension(); });
	return 0;
}

// ---- F4 ----

int Export(org::GraphHost& host, rhi::Device device) {
	const auto first = MakeBuffer(), second = MakeBuffer();
	auto current = first;
	ORGExportDescriptor shape{};
	shape.dimension = ORG_RG_RESOURCE_BUFFER;
	shape.byteSize = kBytes;
	shape.allowedUsages = ORG_RG_USAGE_COPY_DESTINATION;
	shape.flags = ORG_RG_EXPORT_WRITABLE;
	org::contributor::ContributorHost contributors(org::contributor::ContributorHost::Desc{ .id = "review.host", .displayName = "Review host",
		.version = "1", .device = device, .backend = rhi::Backend::D3D12, .exports = { { "review.output", "Host output", shape, [&] { return current; } } } });
	Contributor contributor;
	if (const int failed = Register(host, contributors, contributor)) return failed;
	const auto frame = [&] {
		contributors.Poll(host);
		host.ExecuteFrame();
		return device.WaitIdle() == rhi::Result::Ok;
	};
	const auto names = [&](const std::shared_ptr<org::Buffer>& buffer) {
		const auto handle = buffer->GetAPIResource().GetHandle();
		return contributor.bound.index == handle.index && contributor.bound.generation == handle.generation;
	};
	SETUP(frame() && contributor.prepared != 0);
	if (!names(first) || names(second)) {
		std::puts("CONTROL FAILED: the pass was not given the export's first buffer");
		return 2;
	}
	std::puts("CONTROL ok");

	// The host makes its buffer again, of the same shape, and has its graph built again.
	current = second;
	const auto before = contributor.prepared;
	host.RequestRebuild("test: the exported buffer was made again");
	SETUP(frame() && frame() && contributor.prepared > before);
	const bool followed = names(second), stale = names(first);
	host.DestroyGraph();
	if (followed) return 0;
	std::printf("BUG orghost-F4: expected the pass to be given the export's new buffer after a structural build, got %s\n",
		stale ? "the buffer the host replaced" : "neither buffer");
	return 1;
}

// ---- F5 ----

int ExtentsBack(org::GraphHost& host, rhi::Device device) {
	uint32_t size = 64;
	org::contributor::ContributorHost contributors(org::contributor::ContributorHost::Desc{ .id = "review.host", .displayName = "Review host",
		.version = "1", .device = device, .backend = rhi::Backend::D3D12,
		.extents = [&] { return org::contributor::ContributorHost::Extents{ size, size, size, size }; } });
	Contributor contributor;
	contributor.relative = true;
	if (const int failed = Register(host, contributors, contributor)) return failed;
	// How often the pass is prepared in three frames at this size.
	const auto preparedAt = [&](uint32_t to) {
		size = to;
		const auto before = contributor.prepared;
		for (int i = 0; i < 3; ++i) {
			contributors.Poll(host);
			host.ExecuteFrame();
			(void)device.WaitIdle();
		}
		return contributor.prepared - before;
	};
	const auto started = preparedAt(64), minimised = preparedAt(0), resized = preparedAt(32);
	if (!started || minimised || !resized) {
		std::printf("CONTROL FAILED: the pass was prepared %u times at 64, %u at 0 and %u at 32 (expected some, none and some)\n", started, minimised, resized);
		return 2;
	}
	std::puts("CONTROL ok");
	SETUP(preparedAt(0) == 0);
	const auto restored = preparedAt(32);
	host.DestroyGraph();
	if (restored) return 0;
	std::puts("BUG orghost-F5: expected the contributor's pass to run again once the render size went 32, 0, 32, got no preparation in three frames");
	return 1;
}

// ---- F6 ----

class TestSource final : public org::relocation::IRelocationSource {
public:
	std::vector<org::relocation::Relocation> offers;
	size_t Poll(std::span<org::relocation::Relocation> out) override {
		const size_t count = (std::min)(out.size(), offers.size());
		for (size_t i = 0; i < count; ++i) out[i] = std::move(offers[i]);
		offers.erase(offers.begin(), offers.begin() + static_cast<std::ptrdiff_t>(count));
		return count;
	}
	void EndCommit(std::span<org::relocation::Relocation>) override {}
};

// Commits whose last queue refuses the wait for the moves' data while failWait is set (RelocationTests.cpp, FaultyCommit).
struct FaultyCommit {
	static inline bool failWait = false;
	static inline const rhi::QueueVTable* real = nullptr;
	static rhi::Result Submit(rhi::Queue* queue, rhi::Span<rhi::CommandList> lists, const rhi::SubmitDesc& submit) noexcept {
		return failWait ? rhi::Result::Failed : real->submit(queue, lists, submit);
	}
	rhi::QueueVTable table{};
	org::relocation::CommitContext context;

	explicit FaultyCommit(org::GraphHost& host) {
		auto& graph = *host.Graph();
		const auto& queues = graph.GetQueueRegistry();
		context.client = &graph.GetRelocationClient();
		context.copySlot = static_cast<uint32_t>(org::ToUnderlying(queues.FindGraphicsSlot()));
		for (size_t index = 0; index < queues.SlotCount(); ++index)
			context.queues.push_back(queues.GetQueue(static_cast<org::QueueSlotIndex>(static_cast<uint8_t>(index))));
		auto& last = context.queues.back();
		real = last.vt;
		table = *real;
		table.submit = &Submit;
		last.vt = &table;
		context.beforeSubmit = [&host] { return host.DrainSubmissions("test"); };
	}
	~FaultyCommit() { failWait = false; }
	size_t operator()() { return org::relocation::GetService().Commit(context); }
};

int ForeignOrder(org::GraphHost& host, rhi::Device device) {
	host.ExecuteFrame();
	SETUP(device.WaitIdle() == rhi::Result::Ok && host.Graph());
	const auto source = std::make_shared<TestSource>();
	org::relocation::GetService().AddSource(source);
	FaultyCommit commit(host);
	rhi::TimelinePtr timeline;
	SETUP(device.CreateTimeline(timeline, 0, "foreign") == rhi::Result::Ok);
	SETUP(device.GetQueue(rhi::QueueKind::Graphics).Signal({ timeline->GetHandle(), 2 }) == rhi::Result::Ok);
	const auto make = [&](const char* name) {
		rhi::ResourcePtr resource;
		const auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Persistent, kBytes, rhi::HeapType::DeviceLocal, {}, name);
		(void)device.CreateCommittedResource(desc, resource);
		return resource;
	};
	// The import after two failed moves of it and a commit that works. together: both moves in one poll, else one in each of two.
	struct Outcome {
		bool ok = false;
		uint32_t older = 0, newer = 0, now = 0;
	};
	const auto move = [&](bool together) {
		Outcome outcome;
		auto first = make("foreign.a"), older = make("foreign.b"), newer = make("foreign.c");
		if (!first || !older || !newer) return outcome;
		outcome.older = older->GetHandle().index;
		outcome.newer = newer->GetHandle().index;
		const auto imported = org::ExternalBufferResource::CreateShared(std::move(first), kBytes);
		const auto original = imported->GetAPIResource().GetHandle().index;
		const auto offer = [&](rhi::ResourcePtr next, uint64_t value) {
			org::relocation::Relocation relocation;
			relocation.resource = imported;
			relocation.source = org::relocation::Source::External;
			relocation.next = std::move(next);
			relocation.ready = { timeline.Get(), value };
			relocation.retired = std::make_shared<int>(0);
			source->offers.push_back(std::move(relocation));
		};
		FaultyCommit::failWait = true;
		offer(std::move(older), 1);
		if (!together && commit() != 0) return outcome;
		offer(std::move(newer), 2);
		if (commit() != 0 || !source->offers.empty() || imported->GetAPIResource().GetHandle().index != original) return outcome;
		FaultyCommit::failWait = false;
		// The moves wait in the service. A second commit, in case each takes one.
		const auto moved = commit() + commit();
		outcome.now = imported->GetAPIResource().GetHandle().index;
		outcome.ok = moved != 0;
		return outcome;
	};
	const auto apart = move(false);
	if (!apart.ok || apart.now != apart.newer) {
		std::puts("CONTROL FAILED: two moves given in two polls did not end at the newer storage");
		return 2;
	}
	std::puts("CONTROL ok");
	const auto together = move(true);
	org::relocation::GetService().RemoveSource(source.get());
	SETUP(together.ok);
	if (together.now == together.newer) return 0;
	std::printf("BUG orghost-F6: expected the import at the newer move's storage, got %s\n",
		together.now == together.older ? "the older move's (the newer one was dropped)" : "neither");
	return 1;
}

int Run(rhi::Device device, std::string_view which) {
	const auto runtime = org::Runtime::Create({ .device = device, .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	SETUP(runtime);
	const auto from = MakeBuffer(), to = MakeBuffer();
	org::GraphHost host(org::GraphHost::Desc{ .runtime = runtime, .framesInFlight = 2, .epochOrder = { 0 }, .reuseRecordings = which == "kept_recording" });
	host.AddExtension("copy", [&] { return std::make_unique<Extension>(from, to); });
	int result = 2;
	if (which == "kept_recording") result = KeptRecording(host, device);
	else if (which == "export") result = Export(host, device);
	else if (which == "extents") result = ExtentsBack(host, device);
	else if (which == "foreign_order") result = ForeignOrder(host, device);
	else std::puts("SETUP FAILED: name a case: kept_recording, export, extents or foreign_order");
	if (!result) std::puts("PASS");
	std::fflush(nullptr);
	// The verdict is known. The contributor host of a case is gone here, and how the rest is taken down isn't what is tested.
	(void)device.WaitIdle();
	std::_Exit(result);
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
	std::fflush(nullptr);
	std::_Exit(result);
}
