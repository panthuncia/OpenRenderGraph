#include "OpenRenderGraph/GpuLedger.h"

#if ORG_ENABLE_GPU_LEDGER

#include <format>
#include <string>

#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "OpenRenderGraph/Switches.h"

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
	const bool placed = place(rhi::ContentLifetime::Transient, "GpuLedger self-test C", c);
	if (!rhi::IsOk(gate->HostSignal(1)) || !rhi::IsOk(device.WaitIdle()) || !placed) return false;
	// The list still names A.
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
	uint32_t found = 0;
	std::string missed;
	for (size_t i = 0; i < GpuMemoryLedger::kChecks; ++i) {
		if (after[i] > before[i]) ++found;
		else missed += std::format("{}{}", missed.empty() ? "; missed: " : ", ", GpuMemoryLedger::CheckName(static_cast<GpuMemoryLedger::Check>(i)));
	}
	spdlog::critical("[GPULEDGER] the self-test found {} of {} kinds of mistakes{}", found, GpuMemoryLedger::kChecks, missed);
	return found;
}

void SelfTestIfAsked(rhi::Device& device) {
	static bool ran = false;
	if (std::exchange(ran, true) || !runtime::SwitchOn("ORG_GPU_LEDGER_SELFTEST")) return;
	RunSelfTest(device);
}

}  // namespace org::gpu_ledger

#endif  // ORG_ENABLE_GPU_LEDGER
