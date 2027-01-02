// The device side of a slab buffer: a reserved buffer, a heap for each run of slabs, and the copy queue that maps them.
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

#include <rhi_feature_info.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "OpenRenderGraph/DeviceMemory.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/Buffers/SlabBuffer.h"
#include "Resources/OutOfMemory.h"

namespace org {

namespace {

// Runs a function when the last reference goes.
struct AtEnd {
	std::function<void()> then;
	~AtEnd() { then(); }
};

class SlabDeviceMemory final : public SlabMemory {
public:
	explicit SlabDeviceMemory(const SlabBufferDesc& desc) : m_name(desc.name), m_slabBytes(desc.slabBytes), m_priority(desc.residencyPriority) {
		auto& devices = DeviceManager::GetInstance();
		m_device = devices.GetDevice();
		ResourceAllocationFeatureInfo features{};
		m_onDemand = m_device.QueryFeatureInfo(&features.header) == rhi::Result::Ok && features.reservedBuffers;
		m_buffer = Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, desc.limitBytes, desc.unorderedAccess);
		if (desc.use == SlabUse::AccelerationStructure) m_buffer->SetAccelerationStructureStorage(true);
		if (m_onDemand) {
			m_heaps = std::make_shared<std::vector<std::shared_ptr<rhi::HeapPtr>>>(desc.limitBytes / desc.slabBytes);
			// The heaps go after the buffer they are mapped into, however long a frame keeps it.
			m_buffer->SetReservedMemory(m_heaps);
			if (rhi::Failed(m_device.CreateTimeline(m_timeline, 0, "slab mapping"))) throw std::runtime_error("No timeline for slab buffer '" + desc.name + "'");
			m_queue = devices.GetCopyQueue() ? devices.GetCopyQueue() : devices.GetGraphicsQueue();
		} else {
			m_buffer->SetOwnMemory(true);
			if (desc.residencyPriority) m_buffer->SetResidencyPriority(*desc.residencyPriority);
		}
		m_buffer->SetName(desc.name);
		m_buffer->Materialize();
	}

	Given Give(SlabRun run) override {
		using Clock = std::chrono::steady_clock;
		const auto ms = [](Clock::duration time) { return std::chrono::duration<double, std::milli>(time).count(); };
		if (!m_onDemand) return { true };
		Given given{};
		const auto start = Clock::now();
		// Heaps of an earlier life whose unmapping never settled.
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab)
			if ((*m_heaps)[slab]) return given;
		// The driver clears new memory unless told not to. The owner writes before it reads.
		const uint64_t bytes = run.count * uint64_t{ m_slabBytes };
		const rhi::HeapDesc desc{ .sizeBytes = bytes, .memory = rhi::HeapType::DeviceLocal,
			.flags = rhi::HeapFlags::AllowOnlyBuffers | rhi::HeapFlags::CreateNotZeroed, .debugName = m_name.c_str() };
		auto heap = std::make_shared<rhi::HeapPtr>();
		const auto result = memory::WithRelief([&] { return m_device.CreateHeap(desc, *heap); });
		if (rhi::Failed(result) || !*heap) {
			spdlog::warn("Slab buffer '{}': no heap of {} MiB for slab {} ({})", m_name, bytes >> 20, run.first, rhi::ResultName(result));
			if (result == rhi::Result::OutOfMemory) ThrowNotMade(result, "Slab buffer '" + m_name + "': no heap", bytes);
			return given;
		}
		if (m_priority) {
			rhi::PageableRef pageable((*heap)->GetHandle());
			(void)m_device.SetResidencyPriority(rhi::Span<rhi::PageableRef>{ &pageable, 1u }, *m_priority);
		}
		std::fill_n(m_heaps->begin() + run.first, run.count, heap);
		given.heapMs = ms(Clock::now() - start);
		NoteBytes(run.count, 0);
		const bool mapped = Tiles(run, (*heap)->GetHandle());
		m_unsettled = true;
		if (!mapped) {
			spdlog::error("Slab buffer '{}': slabs {} to {} could not be mapped", m_name, run.first, run.first + run.count - 1);
			Take(run);
			return given;
		}
		given.ok = true;
		return given;
	}

	void Take(SlabRun run) override {
		if (!m_onDemand) return;
		const bool asked = Tiles(run, {});
		m_unsettled = true;
		// Heaps that may still be mapped stay until the buffer goes.
		if (asked) m_taken.push_back(run);
	}

	bool Settle() override {
		if (!m_unsettled) return m_settled;
		m_unsettled = false;
		// Other queues see the tiles once the copy queue has passed the update. Without the fence nobody knows when that is.
		const uint64_t value = ++m_value;
		m_settled = rhi::IsOk(m_queue.Signal({ m_timeline->GetHandle(), value })) && rhi::IsOk(m_timeline->HostWait(value));
		if (!m_settled) return false;
		for (const SlabRun run : std::exchange(m_taken, {})) NoteBytes(0, Drop(run));
		return true;
	}

	void AfterEveryQueue(std::function<void()> then) override { DeletionManager::GetInstance().MarkForRelease(std::make_shared<AtEnd>(std::move(then))); }
	const std::shared_ptr<Buffer>& Resource() const override { return m_buffer; }
	bool OnDemand() const override { return m_onDemand; }

private:
	bool Tiles(SlabRun run, rhi::HeapHandle heap) {
		return rhi::IsOk(m_queue.UpdateBufferTiles({ m_buffer->GetAPIResource().GetHandle(), run.first * uint64_t{ m_slabBytes },
			run.count * uint64_t{ m_slabBytes }, heap, 0 }));
	}
	uint32_t Drop(SlabRun run) {
		uint32_t dropped = 0;
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) {
			if (!(*m_heaps)[slab]) continue;
			(*m_heaps)[slab].reset();
			++dropped;
		}
		return dropped;
	}
	// The memory statistics show what the buffer holds, not its address range.
	void NoteBytes(uint32_t given, uint32_t taken) {
		m_held += given;
		m_held -= taken;
		m_buffer->NoteHeldBytes(m_held * uint64_t{ m_slabBytes });
	}

	std::string m_name;
	uint32_t m_slabBytes = 0;
	std::optional<rhi::ResidencyPriority> m_priority;
	rhi::Device m_device;
	rhi::Queue m_queue;
	bool m_onDemand = false;
	std::shared_ptr<Buffer> m_buffer;
	// Below: the worker's alone.
	std::shared_ptr<std::vector<std::shared_ptr<rhi::HeapPtr>>> m_heaps;  // a slab's, which it shares with its run; null without memory
	rhi::TimelinePtr m_timeline;
	uint64_t m_value = 0;
	uint32_t m_held = 0;
	std::vector<SlabRun> m_taken;  // unmapped, their heaps free once that has settled
	bool m_unsettled = false;
	bool m_settled = true;
};

} // namespace

SlabBuffer::SlabBuffer(const SlabBufferDesc& desc) : SlabBuffer(desc, std::make_shared<SlabDeviceMemory>(desc)) {}

} // namespace org
