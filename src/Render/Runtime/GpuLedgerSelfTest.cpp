#include "OpenRenderGraph/GpuLedger.h"

#if ORG_ENABLE_GPU_LEDGER

#include <format>
#include <string>

#include <rhi_debug.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "OpenRenderGraph/Switches.h"
#include "Render/PreparedPass.h"

namespace org::gpu_ledger {

namespace {

constexpr uint64_t kBytes = 64 * 1024;

rhi::BufferBarrier Barrier(const rhi::ResourcePtr& buffer, bool keep) {
	rhi::BufferBarrier barrier{};
	barrier.buffer = buffer->GetHandle();
	barrier.beforeSync = keep ? rhi::ResourceSyncState::ComputeShading : rhi::ResourceSyncState::None;
	barrier.afterSync = rhi::ResourceSyncState::ComputeShading;
	barrier.beforeAccess = keep ? rhi::ResourceAccessType::UnorderedAccess : rhi::ResourceAccessType::None;
	barrier.afterAccess = rhi::ResourceAccessType::UnorderedAccess;
	return barrier;
}

// The mistakes, one after the other, on a heap of their own. Its lists hold barriers only, so the GPU reads and writes nothing.
bool MakeMistakes(rhi::Device& device) {
	using rhi::helpers::ResourceDesc;
	rhi::HeapDesc heapDesc{};
	heapDesc.sizeBytes = 4ull << 20;
	heapDesc.memory = rhi::HeapType::DeviceLocal;
	heapDesc.debugName = "GpuLedger self-test heap";
	rhi::HeapPtr heap;
	if (!rhi::IsOk(device.CreateHeap(heapDesc, heap))) return false;
	const auto place = [&](rhi::ContentLifetime content, const char* name, rhi::ResourcePtr& out) {
		return rhi::IsOk(device.CreatePlacedResource(heap->GetHandle(), 0,
			ResourceDesc::Buffer(content, kBytes, rhi::HeapType::DeviceLocal, rhi::RF_AllowUnorderedAccess, name), out));
	};
	rhi::ResourcePtr a, b, history, texture;
	if (!place(rhi::ContentLifetime::Transient, "GpuLedger self-test A", a) || !place(rhi::ContentLifetime::Transient, "GpuLedger self-test B", b) ||
		!place(rhi::ContentLifetime::History, "GpuLedger self-test history", history) ||
		!rhi::IsOk(device.CreatePlacedResource(heap->GetHandle(), 0,
			ResourceDesc::Tex2D(rhi::ContentLifetime::Transient, rhi::Format::R8G8B8A8_UNorm, rhi::HeapType::DeviceLocal, 64, 64, 1, 1, 1, rhi::ResourceLayout::Common,
				nullptr, rhi::RF_None, "GpuLedger self-test texture"),
			texture)))
		return false;

	auto queue = device.GetQueue(rhi::QueueKind::Graphics);
	rhi::CommandAllocatorPtr allocator;
	rhi::CommandListPtr list;
	rhi::TimelinePtr gate;
	if (!rhi::IsOk(device.CreateCommandAllocator(rhi::QueueKind::Graphics, allocator)) ||
		!rhi::IsOk(device.CreateCommandList(rhi::QueueKind::Graphics, allocator.Get(), list)) || !rhi::IsOk(device.CreateTimeline(gate, 0, "GpuLedger self-test gate")))
		return false;
	list->SetName("GpuLedger self-test");
	// A texture of its own memory that a pass reads through a descriptor, and that goes before the list is submitted again.
	rhi::DescriptorHeapPtr descriptors;
	rhi::ResourcePtr read;
	if (!rhi::IsOk(device.CreateDescriptorHeap({ rhi::DescriptorHeapType::CbvSrvUav, 4, true, "GpuLedger self-test descriptors" }, descriptors)) ||
		!rhi::IsOk(device.CreateCommittedResource(ResourceDesc::Tex2D(rhi::ContentLifetime::Persistent, rhi::Format::R8G8B8A8_UNorm, rhi::HeapType::DeviceLocal,
													  64, 64, 1, 1, 1, rhi::ResourceLayout::Common, nullptr, rhi::RF_None, "GpuLedger self-test read texture"),
			read)))
		return false;
	rhi::SrvDesc view{};
	view.dimension = rhi::SrvDim::Texture2D;
	view.formatOverride = rhi::Format::R8G8B8A8_UNorm;
	view.tex2D.mipLevels = 1;
	const rhi::DescriptorSlot slot{ descriptors->GetHandle(), 1 };
	if (!rhi::IsOk(device.CreateShaderResourceView(slot, read->GetHandle(), view))) return false;
	list->SetDescriptorHeaps(descriptors->GetHandle(), std::nullopt);
	{
		// The recording context of a pass that declares the texture as its only view, made as a typed pass's is.
		auto layout = std::make_shared<ResourceUseLayout>();
		auto& use = layout->uses.emplace_back();
		use.binding.globalResourceID = 1;
		use.requiredViews.push_back({ .kind = BindlessViewKind::ShaderResource });
		auto scope = std::make_shared<DeclaredRecordingScope>();
		scope->layout = std::move(layout);
		scope->views.push_back(slot);
		const auto bindings = std::make_shared<const FrozenExecutionBindings>(std::vector<FrozenExecutionBindings::ResourceBinding>{ { .resource = read.Get() } },
			std::vector<FrozenExecutionBindings::DescriptorBinding>{}, FrozenExecutionBindings::OwnershipPolicy::Borrowed);
		const auto slots = std::make_shared<const FramePreparationContext::ResourceSlots>(FramePreparationContext::ResourceSlots{ { 1, 0 } });
		rhi::debug::Begin(list.Get(), rhi::colors::Gray, "GpuLedger self-test pass");
		RecordingContext context(list.Get(), bindings);
		context.SetDescriptorHeaps(descriptors->GetHandle(), {});
		static_cast<void>(context.WithDeclaredResources(bindings, slots, std::move(scope)));
		rhi::debug::End(list.Get());
	}
	const auto barriers = [&](std::initializer_list<rhi::BufferBarrier> buffers) {
		list->Barriers(rhi::BarrierBatch{ .buffers = { buffers.begin(), static_cast<uint32_t>(buffers.size()) } });
	};
	// A and B, of the same bytes, in one call.
	barriers({ Barrier(a, false), Barrier(b, false) });
	// A's contents kept although B used the bytes since.
	barriers({ Barrier(a, true) });
	// The history's contents kept although A used the bytes since its last use.
	barriers({ Barrier(history, false) });
	barriers({ Barrier(a, false) });
	barriers({ Barrier(history, true) });
	// The texture's first use, over bytes others used, without a discard.
	rhi::TextureBarrier first{};
	first.texture = texture->GetHandle();
	first.beforeSync = rhi::ResourceSyncState::ComputeShading;
	first.afterSync = rhi::ResourceSyncState::ComputeShading;
	first.beforeAccess = first.afterAccess = rhi::ResourceAccessType::Common;
	first.beforeLayout = first.afterLayout = rhi::ResourceLayout::Common;
	list->Barriers(rhi::BarrierBatch{ .textures = { &first, 1 } });
	list->End();

	// The GPU waits for the gate, so the list is in flight for certain while A is freed and C is made over its bytes.
	const rhi::CommandList lists[] = { list.Get() };
	const rhi::TimelinePoint opened{ gate->GetHandle(), 1 };
	rhi::ResourcePtr c;
	if (!rhi::IsOk(queue.Submit(lists, { .waits = { &opened, 1 } }))) return false;
	a.Reset();
	bool placed = place(rhi::ContentLifetime::Transient, "GpuLedger self-test C", c);
	// C's first use is on the compute queue, which nothing orders after the list.
	auto compute = device.GetQueue(rhi::QueueKind::Compute);
	rhi::CommandAllocatorPtr computeAllocator;
	rhi::CommandListPtr computeList;
	placed = placed && rhi::IsOk(device.CreateCommandAllocator(rhi::QueueKind::Compute, computeAllocator)) &&
		rhi::IsOk(device.CreateCommandList(rhi::QueueKind::Compute, computeAllocator.Get(), computeList));
	if (placed) {
		computeList->SetName("GpuLedger self-test compute");
		const rhi::BufferBarrier use = Barrier(c, false);
		computeList->Barriers(rhi::BarrierBatch{ .buffers = { &use, 1 } });
		computeList->End();
		const rhi::CommandList computeLists[] = { computeList.Get() };
		placed = rhi::IsOk(compute.Submit(computeLists, { .waits = { &opened, 1 } }));
	}
	if (!rhi::IsOk(gate->HostSignal(1)) || !rhi::IsOk(device.WaitIdle()) || !placed) return false;
	read.Reset();
	// The list still names A, and the texture's descriptor.
	return rhi::IsOk(queue.Submit(lists, {})) && rhi::IsOk(device.WaitIdle());
}

}  // namespace

uint32_t RunSelfTest(rhi::Device& device) {
	auto* ledger = GpuMemoryLedger::Get();
	if (!ledger || ledger->GetSettings().level < 2) {
		spdlog::critical("[GPULEDGER] the self-test needs ORG_GPU_LEDGER=2");
		return 0;
	}
	ledger->Drain();
	const auto before = ledger->GetCensus().findings;
	if (!MakeMistakes(device)) spdlog::critical("[GPULEDGER] the self-test could not make its mistakes on this device");
	ledger->Drain();
	const auto after = ledger->GetCensus().findings;
	// Without ORG_GPU_LEDGER_HANDLES nothing looks for dead handles.
	const size_t kinds = GpuMemoryLedger::kChecks - (ledger->GetSettings().handles ? 0 : 1);
	uint32_t found = 0;
	std::string missed;
	for (size_t i = 0; i < kinds; ++i) {
		if (after[i] > before[i]) ++found;
		else missed += std::format("{}{}", missed.empty() ? "; missed: " : ", ", GpuMemoryLedger::CheckName(static_cast<GpuMemoryLedger::Check>(i)));
	}
	spdlog::critical("[GPULEDGER] the self-test found {} of {} kinds of mistakes{}", found, kinds, missed);
	return found;
}

void SelfTestIfAsked(rhi::Device& device) {
	static bool ran = false;
	if (std::exchange(ran, true) || !runtime::SwitchOn("ORG_GPU_LEDGER_SELFTEST")) return;
	RunSelfTest(device);
}

}  // namespace org::gpu_ledger

#endif  // ORG_ENABLE_GPU_LEDGER
