#include "Render/RenderGraph/FrameAliasArena.h"

#include <algorithm>
#include <format>
#include <map>
#include <mutex>
#include <stdexcept>

#include <spdlog/spdlog.h>

#include "AliasPacking.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Resources/OutOfMemory.h"
#include "OpenRenderGraph/GpuLedger.h"
#include "Render/RenderGraph/Aliasing/RenderGraphAliasingSubsystem.h"
#include "Resources/MemoryStatisticsComponents.h"
#include "Resources/PixelBuffer.h"

namespace org {

namespace {
// Pool ids of the arena's blocks: apart from the planner's pool ids.
constexpr uint64_t kFrameArenaPoolBase = 0xF4A3000000000000ull;
constexpr uint64_t kBlockGranularity = 64ull * 1024ull;
}

struct FrameAliasArena::Impl {
	struct Range {
		uint64_t id = 0;
		alias::SpannedRange range;
		std::string name;
		bool frameTransient = false;  // the host's (ReserveTextures), not a graph's region
	};
	struct Block {
		uint64_t poolID = 0, capacity = 0, alignment = 1;
		uint8_t resourceClass = 0;
		bool frameTransients = false;  // made for the host's frame transients while they are kept apart
		TrackedHandle allocation;
		std::shared_ptr<const AliasHeapGeneration> heap;
		std::vector<Range> ranges;
	};
	mutable std::mutex mutex;
	std::vector<Block> blocks;
	bool separateFrameTransients = false;
	uint64_t nextBlock = 1, nextRange = 1;
};

std::shared_ptr<FrameAliasArena> FrameAliasArena::Create() {
	auto arena = std::make_shared<FrameAliasArena>();
	arena->m_impl = std::make_shared<Impl>();
	arena->m_self = arena;
	return arena;
}

FrameAliasArena::Reservation::~Reservation() {
	if (const auto arena = m_arena.lock()) arena->Release(m_id);
}

std::shared_ptr<FrameAliasArena::Reservation> FrameAliasArena::Reserve(uint8_t resourceClass, AliasSpan span, uint32_t lane, uint64_t size,
	uint64_t alignment, std::string name) {
	return ReserveRange(resourceClass, span, lane, size, alignment, std::move(name), false);
}

std::shared_ptr<FrameAliasArena::Reservation> FrameAliasArena::ReserveRange(uint8_t resourceClass, AliasSpan span, uint32_t lane, uint64_t size,
	uint64_t alignment, std::string name, bool frameTransient) {
	if (!size) throw std::invalid_argument("A frame alias reservation needs bytes");
	alignment = (std::max<uint64_t>)(alignment, 1);
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	// DiagnosticFrameAliasJitter: every other reservation is shifted by 4 MB.
	static uint64_t jitterCount = 0;
	const uint64_t shift = diagnostics::DiagnosticFrameAliasJitter().load(std::memory_order_relaxed) && (jitterCount++ & 1) ? 4ull * 1024ull * 1024ull : 0;
	size += shift;
	Impl::Block* chosen = nullptr;
	uint64_t offset = UINT64_MAX;
	// The first block of the class where the range fits beside the ranges it may not share bytes with.
	for (auto& block : impl.blocks) {
		if (block.resourceClass != resourceClass || block.alignment < alignment) continue;
		// Kept apart: frame transients only in their own blocks, graphs' regions never in those.
		if (impl.separateFrameTransients && block.frameTransients != frameTransient) continue;
		// A block whose ranges went is not refilled by a much smaller range: a block never shrinks, so the range would keep all of
		// it. The range gets a block of its size, and the old one is freed with its last range. A new build's region is reserved
		// before the old build gives its region back, so without this a region that shrank kept its first size.
		{
			uint64_t used = size;
			// Ranges of the same lane are the builds this one replaces: they go once it is in.
			for (const auto& range : block.ranges)
				if (lane == 0 || range.range.lane != lane) used += range.range.end - range.range.begin;
			if (used * 2 < block.capacity) continue;
		}
		std::vector<alias::SpannedRange> occupied;
		occupied.reserve(block.ranges.size());
		for (const auto& range : block.ranges) {
			auto placed = range.range;
			// A frame transient nothing uses yet has no span, and its first use may be at any position. Another frame transient's
			// bytes would then block its growth whenever one graph uses both, so frame transients never share bytes with each other
			// before their spans are known. Graphs' regions placed later avoid them by their spans as they grow.
			if (frameTransient && range.frameTransient) {
				placed.first = 0;
				placed.last = UINT32_MAX - 1;
				placed.lane = 0;
			}
			occupied.push_back(placed);
		}
		const bool unused = frameTransient && span.Empty();
		offset = alias::PlaceSpanned(occupied, block.capacity, size, alignment, unused ? 0 : span.first, unused ? UINT32_MAX - 1 : span.last,
			unused ? 0 : lane);
		if (offset != UINT64_MAX) { chosen = &block; break; }
	}
	if (!chosen) {
		// A new block of the range's size. It never grows: reservations do not move.
		Impl::Block block;
		block.poolID = kFrameArenaPoolBase | impl.nextBlock++;
		block.resourceClass = resourceClass;
		block.frameTransients = impl.separateFrameTransients && frameTransient;
		block.alignment = (std::max)(alignment, kBlockGranularity);
		block.capacity = (size + kBlockGranularity - 1) / kBlockGranularity * kBlockGranularity;
		rhi::ma::AllocationDesc allocDesc{};
		allocDesc.heapType = rhi::HeapType::DeviceLocal;
		allocDesc.flags = alias::AliasBlockAllocationFlags();
		allocDesc.extraHeapFlags = alias::AliasClassHeapFlags(resourceClass);
		rhi::ResourceAllocationInfo allocInfo{};
		allocInfo.alignment = block.alignment;
		allocInfo.sizeInBytes = block.capacity;
		allocInfo.systemMemoryTypes = alias::AliasClassSystemMemoryTypes(resourceClass);
		AllocationTrackDesc trackDesc(0);
		trackDesc.attach
			.Set<MemoryStatisticsComponents::ResourceName>({"RenderGraph Frame Alias Arena"})
			.Set<MemoryStatisticsComponents::ResourceType>({rhi::ResourceType::Unknown})
			.Set<MemoryStatisticsComponents::ResourceUsage>({"RenderGraph alias pools"})
			.Set<MemoryStatisticsComponents::AliasingPool>({block.poolID});
		if (const auto result = DeviceManager::GetInstance().AllocateMemoryTracked(allocDesc, allocInfo, block.allocation, trackDesc); !rhi::IsOk(result))
			ThrowNotMade(result, "Failed to allocate frame alias arena memory for '" + name + "'", block.capacity);
		// Frame targets and per-frame working memory: over the OS budget, the costliest to leave in system memory.
		DeviceManager::GetInstance().SetResidencyPriority(block.allocation, rhi::ResidencyPriorityHigh);
		gpu_ledger::NoteOwner(block.allocation.GetAllocation(),
			[&] { return std::format("FrameAliasArena block {:#x} class {} for '{}'", block.poolID, resourceClass, name); });
		block.heap = AliasHeapGeneration::Capture(block.allocation, 1);
		spdlog::info("Frame alias arena: block {:#x} allocated: class={} capacity={} for '{}'", block.poolID, resourceClass, block.capacity, name);
		impl.blocks.push_back(std::move(block));
		chosen = &impl.blocks.back();
		offset = 0;
	}
	auto reservation = std::shared_ptr<Reservation>(new Reservation());
	reservation->m_arena = m_self;
	reservation->m_heap = chosen->heap;
	reservation->m_offset = offset + shift;
	reservation->m_size = size - shift;
	reservation->m_poolID = chosen->poolID;
	reservation->m_id = impl.nextRange++;
	chosen->ranges.push_back({reservation->m_id, {offset, offset + size, span.first, span.last, lane}, name, frameTransient});
	spdlog::info("Frame alias arena: '{}' reserved in block {:#x} at [{}, {}) for positions {}-{} lane {}", name, chosen->poolID, offset,
		offset + size, span.first, span.last, lane);
	return reservation;
}

void FrameAliasArena::Release(uint64_t id) noexcept {
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	for (auto block = impl.blocks.begin(); block != impl.blocks.end(); ++block) {
		const auto found = std::find_if(block->ranges.begin(), block->ranges.end(), [&](const auto& range) { return range.id == id; });
		if (found == block->ranges.end()) continue;
		block->ranges.erase(found);
		if (block->ranges.empty()) {
			// The resources placed in it keep its memory alive through their leases until they go.
			spdlog::info("Frame alias arena: block {:#x} freed (capacity {})", block->poolID, block->capacity);
			try {
				DeletionManager::GetInstance().MarkForDelete(std::move(block->allocation), "RenderGraph frame alias arena block");
			} catch (...) {
			}
			impl.blocks.erase(block);
		}
		return;
	}
}

bool FrameAliasArena::Widen(Reservation& reservation, AliasSpan span, std::string* blocker, uint32_t replacedLane) {
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	for (auto& block : impl.blocks) {
		const auto found = std::find_if(block.ranges.begin(), block.ranges.end(), [&](const auto& range) { return range.id == reservation.m_id; });
		if (found == block.ranges.end()) continue;
		std::vector<alias::SpannedRange> ranges;
		ranges.reserve(block.ranges.size());
		for (const auto& range : block.ranges) ranges.push_back(range.range);
		const auto index = static_cast<size_t>(found - block.ranges.begin());
		if (const auto in = alias::WidenBlocker(ranges, index, span.first, span.last, replacedLane); in != SIZE_MAX) {
			if (blocker) *blocker = block.ranges[in].name;
			return false;
		}
		if (const auto in = alias::WidenBlocker(ranges, index, span.first, span.last); in != SIZE_MAX)
			spdlog::info("Frame alias arena: '{}' grows over '{}', a range of the build its new build replaces (lane {}); that build places its "
				"transients beside it",
				found->name, block.ranges[in].name, replacedLane);
		found->range.first = span.first;
		found->range.last = span.last;
		spdlog::info("Frame alias arena: '{}' in block {:#x} at [{}, {}) now spans positions {}-{}", found->name, block.poolID, found->range.begin,
			found->range.end, span.first, span.last);
		return true;
	}
	if (blocker) *blocker = "(the reservation is not in the arena)";
	return false;
}

std::vector<std::shared_ptr<FrameAliasArena::Reservation>> FrameAliasArena::ReserveTextures(AliasSpan span,
	std::span<const std::shared_ptr<PixelBuffer>> textures, std::string name) {
	auto device = DeviceManager::GetInstance().GetDevice();
	struct Member {
		PixelBuffer* texture = nullptr;
		uint64_t size = 0, alignment = 1, offset = 0;
	};
	// Render targets and depth apart from other textures, as the planner's pools keep them.
	std::map<uint8_t, std::vector<Member>> byClass;
	for (const auto& texture : textures) {
		if (!texture) continue;
		if (texture->IsMaterialized()) throw std::logic_error("A texture placed in the frame alias arena must not be materialized: " + texture->GetName());
		const auto& desc = texture->GetDescription();
		const auto resourceDesc = alias::AliasTextureResourceDesc(desc);
		rhi::ResourceAllocationInfo info{};
		if (rhi::Failed(device.GetResourceAllocationInfo(&resourceDesc, 1, &info)))
			throw std::runtime_error("The device gives no size for '" + texture->GetName() + "' in the frame alias arena");
		byClass[alias::AliasTextureClass((desc.hasRTV || desc.hasDSV) ? 2u : 3u, alias::AliasTextureResourceDesc(desc))].push_back({texture.get(), info.sizeInBytes, (std::max<uint64_t>)(info.alignment, 1)});
	}
	std::vector<std::shared_ptr<Reservation>> kept;
	for (auto& [resourceClass, members] : byClass) {
		uint64_t end = 0, alignment = 1;
		for (auto& member : members) {
			member.offset = (end + member.alignment - 1) / member.alignment * member.alignment;
			end = member.offset + member.size;
			alignment = (std::max)(alignment, member.alignment);
		}
		auto reservation = ReserveRange(resourceClass, span, 0, end, alignment, name, true);
		for (const auto& member : members) {
			PixelBuffer::MaterializeOptions options{};
			options.aliasPlacement = TextureAliasPlacement{reservation->Heap(), reservation->Offset() + member.offset, reservation->PoolID()};
			member.texture->Materialize(&options);
		}
		kept.push_back(std::move(reservation));
	}
	return kept;
}

void FrameAliasArena::SetSeparateFrameTransients(bool separate) {
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	impl.separateFrameTransients = separate;
}

std::vector<FrameAliasArena::BlockInfo> FrameAliasArena::Blocks() const {
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	std::vector<BlockInfo> out;
	for (const auto& block : impl.blocks) {
		BlockInfo info{block.poolID, block.capacity, block.resourceClass, {}};
		for (const auto& range : block.ranges)
			info.ranges.push_back({range.name, range.range.begin, range.range.end, {range.range.first, range.range.last}, range.range.lane});
		out.push_back(std::move(info));
	}
	return out;
}

uint64_t FrameAliasArena::Bytes() const {
	auto& impl = *m_impl;
	std::lock_guard lock(impl.mutex);
	uint64_t bytes = 0;
	for (const auto& block : impl.blocks) bytes += block.capacity;
	return bytes;
}

}  // namespace org
