#include "Render/FrameArena.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>

#include "Managers/Singletons/DeviceManager.h"
#include "Render/Runtime/Deleter.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi_feature_info.h>
#include <spdlog/spdlog.h>

namespace org {

namespace {

uint32_t AlignUp(uint32_t bytes) noexcept {
	return (bytes + FrameArena::kAlignment - 1) & ~(FrameArena::kAlignment - 1);
}

// An oversize chunk's capacity for a region of `bytes`: kChunkBytes or the next power of two, past kLargeOversizeBytes the next
// kLargeStep (a power of two would waste up to half: a 33 MB region would take 64 MB).
uint32_t OversizeCapacity(uint32_t bytes) noexcept {
	const uint32_t needed = (std::max)(FrameArena::kChunkBytes, AlignUp(bytes));
	if (needed <= FrameArena::kLargeOversizeBytes) return std::bit_ceil(needed);
	return static_cast<uint32_t>((uint64_t{needed} + FrameArena::kLargeStep - 1) / FrameArena::kLargeStep * FrameArena::kLargeStep);
}
} // namespace

struct FrameArena::Chunk {
	std::shared_ptr<Buffer> buffer;
	std::unique_ptr<ConstantViews> constants;  // of buffer, so it goes first
	std::byte* mapped = nullptr;
	uint32_t srvIndex = 0;
	uint32_t capacity = 0;
	uint32_t used = 0;   // the bump cursor
	uint32_t live = 0;   // live regions in it
	bool pinned = false;    // pinned regions, or an oversize one
	bool oversize = false;  // one oversize region, at offset 0
	OversizeMemory memory = OversizeMemory::Arena;  // an oversize chunk's memory
	uint64_t lastTaken = 0;  // m_takes when a region last went into the chunk, so Trim keeps the recently used empty ones
	bool prewarmed = false;  // made or kept by Prewarm and not taken since: Trim leaves it alone

	~Chunk() {
		if (buffer && mapped) buffer->GetAPIResource().Unmap(0, capacity);
	}
};

FrameArena::FrameArena() = default;

FrameArena::~FrameArena() {
	// The owners still held go after the lock: their deleters may take other locks.
	std::vector<PendingFree> pending;
	std::vector<RunRegions> runs;
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	pending.swap(m_pending);
	runs.swap(m_runs);
	dropped.swap(m_dropped);
	m_current = m_currentPinned = nullptr;
	m_chunks.clear();
}

void FrameArena::SetFrontier(std::function<runtime::SubmissionFrontier()> frontier, runtime::PointReached reached,
	runtime::AssignmentGate gate, std::shared_ptr<runtime::Deleter> deleter) {
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	m_frontier = std::move(frontier);
	m_reached = std::move(reached);
	m_gate = std::move(gate);
	m_deleter = std::move(deleter);
	if (!m_frontier) RetirePendingLocked(true);
	dropped.swap(m_dropped);
}

std::unique_ptr<FrameArena::Chunk> FrameArena::MakeChunk(uint32_t bytes, Kind kind, OversizeMemory memory, size_t number) {
	auto chunk = std::make_unique<Chunk>();
	const bool pinned = kind != Kind::Run;
	chunk->oversize = kind == Kind::Oversize;
	chunk->memory = chunk->oversize ? memory : OversizeMemory::Arena;
	chunk->capacity = chunk->oversize ? OversizeCapacity(bytes) : (std::max)(kChunkBytes, AlignUp(bytes));
	chunk->pinned = pinned;
	// No ECS entity: the arena is not a graph resource, and it may grow on any thread. Its last reference may drop on any
	// thread, and its buffer then goes through ORG's deletion path like any other.
	Resource::ScopedECSRegistrationSuppression suppressECS;
	// 32-bit words, read as a ByteAddressBuffer. The host writes it and never reads it back, because device-local
	// host-visible memory is write-combined.
	const bool host = chunk->memory == OversizeMemory::Host;
	chunk->buffer = Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Transient, chunk->capacity / 4, 4, false, false, false, host ? rhi::HeapType::Upload : DeviceUploadHeap());
	const char* name = chunk->oversize ? (host ? "ORG frame arena (oversize, host) " : "ORG frame arena (oversize) ") : pinned ? "ORG frame arena (pinned) " : "ORG frame arena ";
	chunk->buffer->SetName(std::string(name) + std::to_string(number));
	if (chunk->oversize && chunk->capacity >= kOwnMemoryBytes) chunk->buffer->SetMemoryGroup(MemoryGroup::MappedLarge);
	chunk->buffer->Materialize();
	void* mapped = nullptr;
	chunk->buffer->GetAPIResource().Map(&mapped, 0, chunk->capacity);
	if (!mapped) throw std::runtime_error("A frame arena chunk could not be mapped");
	chunk->mapped = static_cast<std::byte*>(mapped);
	chunk->srvIndex = chunk->buffer->GetSRVInfo(0).slot.index;
	chunk->constants = std::make_unique<ConstantViews>(*chunk->buffer, chunk->capacity);
	return chunk;
}

FrameArena::Chunk* FrameArena::AddChunkLocked(std::unique_ptr<Chunk> chunk) {
	chunk->lastTaken = ++m_takes;
	m_stats.chunks += 1;
	m_stats.chunkBytes += chunk->capacity;
	if (chunk->oversize) m_stats.oversizeChunks += 1;
	else if (chunk->pinned) m_stats.pinnedChunks += 1;
	m_chunks.push_back(std::move(chunk));
	return m_chunks.back().get();
}

FrameArena::Chunk* FrameArena::MakeChunkLocked(uint32_t bytes, Kind kind, OversizeMemory memory) {
	return AddChunkLocked(MakeChunk(bytes, kind, memory, m_chunks.size()));
}

rhi::HeapType FrameArena::DeviceUploadHeap() {
	static const rhi::HeapType heap = [] {
		ResourceAllocationFeatureInfo allocation{};
		const auto device = DeviceManager::GetInstance().GetDevice();
		const bool queried = device.QueryFeatureInfo(&allocation.header) == rhi::Result::Ok;
		const bool deviceLocal = queried && allocation.gpuUploadHeapSupported && allocation.gpuUploadHeapBytes >= kMinDeviceUploadHeapBytes;
		spdlog::info("[ORG] host-written GPU buffers in {} memory (GPU upload heap: {} MB)", deviceLocal ? "device-local host-visible" : "host",
			queried && allocation.gpuUploadHeapSupported ? allocation.gpuUploadHeapBytes >> 20 : 0);
		return deviceLocal ? rhi::HeapType::GPUUpload : rhi::HeapType::Upload;
	}();
	return heap;
}

FrameArena::Region FrameArena::TakeLocked(bool pinned, uint32_t bytes, Chunk** taken) {
	RetirePendingLocked(false);
	auto*& current = pinned ? m_currentPinned : m_current;
	const auto fits = [&](const Chunk* chunk) { return chunk && chunk->used + bytes <= chunk->capacity; };
	if (!fits(current)) {
		// An empty chunk of the same kind, the smallest that holds the region. Else a new one.
		Chunk* best = nullptr;
		for (const auto& chunk : m_chunks)
			if (chunk->pinned == pinned && !chunk->oversize && chunk->live == 0 && chunk->capacity >= bytes && (!best || chunk->capacity < best->capacity))
				best = chunk.get();
		if (best) best->used = 0;
		current = best ? best : MakeChunkLocked(bytes, pinned ? Kind::Pinned : Kind::Run);
	}
	Chunk& chunk = *current;
	chunk.lastTaken = ++m_takes;
	Region region;
	region.buffer = chunk.buffer.get();
	region.srvIndex = chunk.srvIndex;
	region.offset = chunk.used;
	region.mapped = chunk.mapped + chunk.used;
	region.size = bytes;
	region.constants = chunk.constants.get();
	chunk.used += bytes;
	chunk.live += 1;
	std::memset(region.mapped, 0, bytes);
	m_stats.liveBytes += bytes;
	m_stats.liveRegions += 1;
	if (pinned) m_stats.pinnedBytes += bytes;
	m_stats.peakLiveBytes = (std::max)(m_stats.peakLiveBytes, m_stats.liveBytes);
	if (taken) *taken = &chunk;
	return region;
}

void FrameArena::FreeLocked(Chunk& chunk, uint32_t size) {
	chunk.live -= 1;
	m_stats.liveBytes -= size;
	m_stats.liveRegions -= 1;
	if (chunk.pinned) m_stats.pinnedBytes -= size;
	// An empty chunk starts over, even the current one: nothing in it is read any more.
	if (chunk.live == 0) chunk.used = 0;
}

FrameArena::Region FrameArena::Allocate(const RunRef& run, uint32_t bytes) {
	if (!bytes) throw std::invalid_argument("A frame arena region needs a size");
	bytes = AlignUp(bytes);
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	struct Drop {
		Owners& from;
		Owners& to;
		~Drop() { to.swap(from); }
	} drop{m_dropped, dropped};
	if (run.Stable()) return TakeLocked(true, bytes);
	if (m_runs.size() <= run.lease) m_runs.resize(size_t{run.lease} + 1);
	auto& regions = m_runs[run.lease];
	// What an older run of the index left is its: that run retired, or it would not have been opened again.
	if (regions.generation != run.generation) {
		ReleaseRunLocked(regions);
		regions.generation = run.generation;
	}
	const bool first = regions.regions.empty();
	Chunk* chunk = nullptr;
	auto region = TakeLocked(false, bytes, &chunk);
	regions.regions.emplace_back(chunk, bytes);
	if (first) m_stats.runs += 1;
	return region;
}

FrameArena::Region FrameArena::AllocatePinned(uint32_t bytes) {
	if (!bytes) throw std::invalid_argument("A frame arena region needs a size");
	bytes = AlignUp(bytes);
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	auto region = TakeLocked(true, bytes);
	dropped.swap(m_dropped);
	return region;
}

void FrameArena::HoldForRun(const RunRef& run, std::shared_ptr<const void> owner) {
	if (!owner) return;
	if (!run.Leased() || run.Stable()) throw std::invalid_argument("FrameArena::HoldForRun needs a leased run");
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	if (m_runs.size() <= run.lease) m_runs.resize(size_t{run.lease} + 1);
	auto& regions = m_runs[run.lease];
	if (regions.generation != run.generation) {
		ReleaseRunLocked(regions);
		regions.generation = run.generation;
	}
	regions.owners.push_back(std::move(owner));
	dropped.swap(m_dropped);
}

void FrameArena::ReleaseAfterGpu(std::shared_ptr<const void> owner) {
	if (!owner) return;
	// Without a frontier (a runtime shutting down) it goes now, after the lock.
	std::shared_ptr<const void> now;
	std::scoped_lock lock(m_mutex);
	if (!m_frontier) {
		now = std::move(owner);
		return;
	}
	// As FreePinned: a submission still queued on a host's submission thread may read what the owner keeps.
	if (const uint64_t mark = m_gate.Mark(); !m_gate.ClosedBefore(mark)) {
		m_pending.push_back({nullptr, 0, {}, true, mark, std::move(owner)});
		return;
	}
	m_pending.push_back({nullptr, 0, m_frontier(), false, 0, std::move(owner)});
}

void FrameArena::FreePinned(const Region& region) {
	if (!region) return;
	std::scoped_lock lock(m_mutex);
	Chunk* chunk = nullptr;
	for (const auto& candidate : m_chunks)
		if (candidate->buffer.get() == region.buffer) chunk = candidate.get();
	if (!chunk) return;
	if (!m_frontier) {
		FreeLocked(*chunk, region.size);
		return;
	}
	// A submission still queued on a host's submission thread may read the region. Its values are not handed out yet, so the
	// frontier now would miss it: the free waits for a frontier taken once the scopes open now have closed.
	if (const uint64_t mark = m_gate.Mark(); !m_gate.ClosedBefore(mark)) {
		m_pending.push_back({chunk, region.size, {}, true, mark});
		return;
	}
	m_pending.push_back({chunk, region.size, m_frontier()});
}

std::shared_ptr<const FrameArena::Region> FrameArena::AcquireOversize(uint64_t bytes, OversizeMemory memory) {
	if (!bytes || bytes > (1ull << 31)) throw std::invalid_argument("An oversize frame arena region needs 1 byte to 2 GiB, not " + std::to_string(bytes));
	const auto size = AlignUp(static_cast<uint32_t>(bytes));
	Region region;
	Owners dropped;
	{
		std::scoped_lock lock(m_mutex);
		RetirePendingLocked(false);
		dropped.swap(m_dropped);
		// At most twice the capacity a new chunk would have: a large chunk taken by small regions never empties, so Trim never
		// frees it.
		const uint64_t largest = 2ull * OversizeCapacity(size);
		Chunk* best = nullptr;
		for (const auto& chunk : m_chunks)
			if (chunk->oversize && chunk->memory == memory && chunk->live == 0 && chunk->capacity >= size && chunk->capacity <= largest &&
				(!best || chunk->capacity < best->capacity))
				best = chunk.get();
		Chunk& chunk = best ? *best : *MakeChunkLocked(size, Kind::Oversize, memory);
		region.buffer = chunk.buffer.get();
		region.srvIndex = chunk.srvIndex;
		region.offset = 0;
		region.mapped = chunk.mapped;
		region.size = size;
		region.constants = chunk.constants.get();
		chunk.used = size;
		chunk.live = 1;
		chunk.lastTaken = ++m_takes;
		chunk.prewarmed = false;
		m_stats.liveBytes += size;
		m_stats.liveRegions += 1;
		m_stats.pinnedBytes += size;
		m_stats.peakLiveBytes = (std::max)(m_stats.peakLiveBytes, m_stats.liveBytes);
	}
	// The holder keeps the arena, so a region let go after the runtime's last reference still comes back.
	auto* held = new Region(region);
	return std::shared_ptr<const Region>(held, [arena = shared_from_this()](const Region* freed) {
		arena->FreePinned(*freed);
		delete freed;
	});
}

uint32_t FrameArena::Prewarm(uint64_t bytes, uint64_t likeBytes, OversizeMemory memory) {
	if (!bytes || bytes > (1ull << 31) || !likeBytes || likeBytes > (1ull << 31)) return 0;
	// One Prewarm at a time; a second one meanwhile has nothing to add.
	if (m_prewarming.exchange(true, std::memory_order_acquire)) return 0;
	struct Done {
		std::atomic<bool>& flag;
		~Done() { flag.store(false, std::memory_order_release); }
	} done{m_prewarming};
	const auto size = AlignUp(static_cast<uint32_t>(bytes));
	const auto like = AlignUp(static_cast<uint32_t>(likeBytes));
	// The chunks AcquireOversize would take for a region of `wanted` bytes: empty or not, in `memory`.
	const auto serves = [&](const Chunk& chunk, uint32_t wanted) {
		return chunk.oversize && chunk.memory == memory && chunk.capacity >= wanted && chunk.capacity <= 2ull * OversizeCapacity(wanted);
	};
	uint32_t missing = 0;
	size_t number = 0;
	{
		std::scoped_lock lock(m_mutex);
		uint32_t needed = 0, have = 0;
		for (const auto& chunk : m_chunks) {
			// A reservation for another size is not wanted any more: Trim treats those chunks as it treats any empty chunk.
			if (chunk->prewarmed && !serves(*chunk, size)) chunk->prewarmed = false;
			if (serves(*chunk, size)) {
				++have;
				if (chunk->live == 0) chunk->prewarmed = true;
			} else if (serves(*chunk, like)) {
				++needed;
			}
		}
		missing = needed > have ? needed - have : 0;
		number = m_chunks.size();
	}
	uint32_t made = 0;
	for (; made < missing; ++made) {
		std::unique_ptr<Chunk> chunk;
		try {
			// The driver allocation runs here, without the arena's lock, so the threads that take regions meanwhile don't wait for it.
			chunk = MakeChunk(size, Kind::Oversize, memory, number + made);
		} catch (const std::exception& e) {
			spdlog::warn("[ORG] frame arena: a chunk of {} bytes made ahead could not be made: {}", OversizeCapacity(size), e.what());
			break;
		}
		chunk->prewarmed = true;
		std::scoped_lock lock(m_mutex);
		AddChunkLocked(std::move(chunk));
	}
	return made;
}

uint32_t FrameArena::PrewarmEmpty(uint64_t bytes, uint32_t count, OversizeMemory memory) {
	if (!bytes || bytes > (1ull << 31) || !count) return 0;
	if (m_prewarming.exchange(true, std::memory_order_acquire)) return 0;
	struct Done {
		std::atomic<bool>& flag;
		~Done() { flag.store(false, std::memory_order_release); }
	} done{m_prewarming};
	const auto size = AlignUp(static_cast<uint32_t>(bytes));
	const uint64_t largest = 2ull * OversizeCapacity(size);
	uint32_t missing = 0;
	size_t number = 0;
	{
		std::scoped_lock lock(m_mutex);
		uint32_t have = 0;
		// The empty chunks AcquireOversize would take for a region of `size`.
		for (const auto& chunk : m_chunks)
			if (chunk->oversize && chunk->memory == memory && chunk->live == 0 && chunk->capacity >= size && chunk->capacity <= largest) ++have;
		missing = count > have ? count - have : 0;
		number = m_chunks.size();
	}
	uint32_t made = 0;
	for (; made < missing; ++made) {
		std::unique_ptr<Chunk> chunk;
		try {
			chunk = MakeChunk(size, Kind::Oversize, memory, number + made);
		} catch (const std::exception& e) {
			spdlog::warn("[ORG] frame arena: a chunk of {} bytes made ahead could not be made: {}", OversizeCapacity(size), e.what());
			break;
		}
		std::scoped_lock lock(m_mutex);
		AddChunkLocked(std::move(chunk));
	}
	return made;
}

void FrameArena::ReleaseRunLocked(RunRegions& run) {
	for (auto& owner : run.owners) m_dropped.push_back(std::move(owner));
	run.owners.clear();
	if (run.regions.empty()) return;
	for (auto& [chunk, size] : run.regions) FreeLocked(*chunk, size);
	run.regions.clear();
	m_stats.runs -= 1;
}

bool FrameArena::Retired(const RunRef& run) const noexcept {
	return run.Leased() && !run.Stable() && run.lease < kRetiredSlots && m_retired[run.lease].load(std::memory_order_acquire) >= run.generation;
}

void FrameArena::ReleaseRun(uint32_t lease, uint32_t generation) {
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	if (lease < kRetiredSlots && m_retired[lease].load(std::memory_order_relaxed) < generation) m_retired[lease].store(generation, std::memory_order_release);
	if (lease >= m_runs.size() || m_runs[lease].generation != generation) return;
	ReleaseRunLocked(m_runs[lease]);
	dropped.swap(m_dropped);
}

void FrameArena::RetirePendingLocked(bool all) {
	Owners owners;
	std::erase_if(m_pending, [&](PendingFree& pending) {
		if (!all && pending.open) {
			if (!m_frontier || !m_gate.ClosedBefore(pending.mark)) return false;
			pending.frontier = m_frontier();
			pending.open = false;
		}
		if (!all && !runtime::Reached(pending.frontier, m_reached)) return false;
		if (pending.chunk) FreeLocked(*pending.chunk, pending.size);
		if (pending.owner) owners.push_back(std::move(pending.owner));
		return true;
	});
	if (owners.empty()) return;
	if (m_deleter) m_deleter->Post(std::make_shared<Owners>(std::move(owners)), "owners released after the GPU");
	else std::ranges::move(owners, std::back_inserter(m_dropped));
}

void FrameArena::Trim() {
	Owners dropped;
	std::scoped_lock lock(m_mutex);
	RetirePendingLocked(false);
	dropped.swap(m_dropped);
	// Empty chunks are kept by bytes, never by time: per kind (run, pinned, oversize in arena memory, oversize in host memory),
	// at most as many bytes as the kind has in use, or kKeptFloorBytes when it uses less. The working set can change by that much
	// without new chunks, and a kind no longer used shrinks to the floor at once. The current chunks always stay, and so does the
	// most recently used other empty chunk of each kind: the next runs take it at once. The rest are kept most recently used
	// first, so a client that takes a large region every frame keeps its chunk, and chunks of sizes no longer asked for go before
	// it. What goes is freed through the GPU-done path. Chunks Prewarm made or kept for a client's next size are neither counted nor
	// freed: they wait for that size, and the next Prewarm of another size gives them back to these rules.
	constexpr uint64_t kKeptFloorBytes[4] = {4ull << 20, 4ull << 20, 32ull << 20, 64ull << 20};
	const auto kindOf = [](const Chunk& chunk) -> size_t {
		return chunk.oversize ? (chunk.memory == OversizeMemory::Host ? 3 : 2) : chunk.pinned ? 1 : 0;
	};
	uint64_t inUse[4] = {};
	std::vector<Chunk*> empty;
	for (const auto& chunk : m_chunks) {
		if (chunk->live != 0) inUse[kindOf(*chunk)] += chunk->capacity;
		else if (chunk.get() != m_current && chunk.get() != m_currentPinned && !chunk->prewarmed) empty.push_back(chunk.get());
	}
	std::sort(empty.begin(), empty.end(), [](const Chunk* a, const Chunk* b) { return a->lastTaken > b->lastTaken; });
	uint64_t kept[4] = {};
	bool spareKept[4] = {false, false, false, false};
	std::vector<Chunk*> freed;
	for (Chunk* chunk : empty) {
		const size_t kind = kindOf(*chunk);
		if (auto& spare = spareKept[kind]; !spare) {
			spare = true;
			continue;
		}
		if (kept[kind] + chunk->capacity <= (std::max)(inUse[kind], kKeptFloorBytes[kind])) {
			kept[kind] += chunk->capacity;
			continue;
		}
		freed.push_back(chunk);
	}
	if (freed.empty()) return;
	std::sort(freed.begin(), freed.end());
	std::erase_if(m_chunks, [&](std::unique_ptr<Chunk>& chunk) {
		if (!std::binary_search(freed.begin(), freed.end(), chunk.get())) return false;
		m_stats.chunks -= 1;
		m_stats.chunkBytes -= chunk->capacity;
		if (chunk->oversize) m_stats.oversizeChunks -= 1;
		else if (chunk->pinned) m_stats.pinnedChunks -= 1;
		m_stats.trimmed += 1;
		return true;
	});
}

FrameArena::Stats FrameArena::TakeStats() {
	std::scoped_lock lock(m_mutex);
	auto stats = m_stats;
	m_stats.peakLiveBytes = m_stats.liveBytes;
	m_stats.trimmed = 0;
	return stats;
}

} // namespace org
