#include "Render/LatchBlock.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "OpenRenderGraph/Runtime.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi_feature_info.h>
#include <spdlog/spdlog.h>

namespace org {

namespace {
// Every arena block alive. Held while the stable-run walks (ZeroStableRun, ResetStableRun, CopyStableRun) use the blocks they
// found, so none is destroyed under them.
std::mutex& RegistryMutex() {
	static std::mutex mutex;
	return mutex;
}
std::vector<const LatchBlock*>& Registry() {
	static std::vector<const LatchBlock*> blocks;
	return blocks;
}
// By stable lease index: the arena blocks whose region there may be non-zero (a written mark above zero). The walks visit only
// these: a stage's commit copies its staging run every frame, and most blocks are written at neither run. A leaf lock: taken
// inside a block's own mutex and inside RegistryMutex, never around either.
std::mutex& StableMutex() {
	static std::mutex mutex;
	return mutex;
}
std::vector<std::vector<const LatchBlock*>>& LiveBlocks() {
	static std::vector<std::vector<const LatchBlock*>> blocks;
	return blocks;
}
// A block's region at lease became non-zero. Called when its written mark leaves zero, under the block's mutex.
void NoteLive(const LatchBlock* block, uint32_t lease) {
	std::scoped_lock lock(StableMutex());
	auto& lists = LiveBlocks();
	if (lists.size() <= lease) lists.resize(size_t{lease} + 1);
	lists[lease].push_back(block);
}
// A block's region at lease is all zeros again.
void ForgetLive(const LatchBlock* block, uint32_t lease) {
	std::scoped_lock lock(StableMutex());
	auto& lists = LiveBlocks();
	if (lease < lists.size()) std::erase(lists[lease], block);
}
// Takes the live list at lease into `out`, which leaves the list empty.
void TakeLive(uint32_t lease, std::vector<const LatchBlock*>& out) {
	out.clear();
	std::scoped_lock lock(StableMutex());
	auto& lists = LiveBlocks();
	if (lease < lists.size()) out.swap(lists[lease]);
}
// The stable lease indices whose regions are host memory (MarkHostOnlyRun). Read under a block's mutex: a leaf lock.
std::mutex& HostOnlyMutex() {
	static std::mutex mutex;
	return mutex;
}
std::vector<bool>& HostOnly() {
	static std::vector<bool> leases;
	return leases;
}
bool IsHostOnly(uint32_t lease) {
	std::scoped_lock lock(HostOnlyMutex());
	return lease < HostOnly().size() && HostOnly()[lease];
}
}

namespace {
// ORG_LATCH_WRITE_CHECK: 0 off, 1 logs, 2 logs and ends the process. Read once when the module loads, so the checks on every
// host write are a plain load.
int ReadWriteCheckLevel() {
	char value[8]{};
	const DWORD n = GetEnvironmentVariableA("ORG_LATCH_WRITE_CHECK", value, sizeof(value));
	return n && n < sizeof(value) ? std::atoi(value) : 0;
}
// Tested before each call of CheckStableWrite, which runs on every stable write.
const int g_writeCheckLevel = ReadWriteCheckLevel();
int WriteCheckLevel() noexcept { return g_writeCheckLevel; }
std::mutex& ProbeMutex() {
	static std::mutex mutex;
	return mutex;
}
LatchBlock::StableRunProbe& Probe() {
	static LatchBlock::StableRunProbe probe;
	return probe;
}
std::atomic<uint64_t> g_checked{0};
std::atomic<uint64_t> g_events{0};
}

bool LatchBlock::WriteCheckEnabled() noexcept { return WriteCheckLevel() > 0; }

void LatchBlock::SetStableRunProbe(StableRunProbe probe) {
	std::scoped_lock lock(ProbeMutex());
	Probe() = std::move(probe);
}

void LatchBlock::CheckStableWrite(uint32_t lease, const Region& region, uint32_t offset, uint32_t bytes, const char* what) const {
	if (!WriteCheckLevel() || !bytes || !region.buffer) return;
	std::string detail;
	bool done = true;
	{
		std::scoped_lock lock(ProbeMutex());
		if (!Probe()) return;
		done = Probe()(lease, detail);
	}
	const auto checked = g_checked.fetch_add(1, std::memory_order_relaxed) + 1;
	if (done) {
		if ((checked & 0xFFFF) == 0)
			spdlog::info("[ORG] latch write check: {} host writes into stable runs' regions checked, {} while the GPU could still read them",
				checked, g_events.load(std::memory_order_relaxed));
		return;
	}
	const auto events = g_events.fetch_add(1, std::memory_order_relaxed) + 1;
	if (events <= 64)
		spdlog::error("[ORG] latch write check: {} into block '{}' run lease {} (chunk view {}, region offset {}, bytes {}+{}) while its last submission "
			"may still read it: {} (event {}, logged 64 times)",
			what, m_name, lease, region.srvIndex, region.offset, offset, bytes, detail, events);
	if (WriteCheckLevel() >= 2) {
		spdlog::critical("[ORG] latch write check: ORG_LATCH_WRITE_CHECK=2 ends the process");
		spdlog::default_logger()->flush();
		std::abort();
	}
}

void LatchBlock::MarkWritten(StableEntry& entry, uint32_t lease, uint32_t end) const {
	end = (std::min)(end, entry.region.size);
	if (!end) return;
	if (!entry.high) NoteLive(this, lease);
	entry.high = (std::max)(entry.high, end);
}

void LatchBlock::ClearStable(StableEntry& entry, uint32_t lease, const char* what, Owners& released) const {
	const uint32_t bytes = (std::min)(entry.high, entry.region.size);
	if (bytes) {
		if (g_writeCheckLevel) CheckStableWrite(lease, entry.region, 0, bytes, what);
		std::memset(entry.region.mapped, 0, bytes);
	}
	entry.high = 0;
	++entry.clears;
	for (auto& held : entry.owners) released.push_back(std::move(held.second));
	entry.owners.clear();
}

void LatchBlock::ZeroStableRun(uint32_t lease) {
	// Owners go after the locks: a deleter may take any of them.
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	// Only live blocks can hold a non-zero byte or an owner at the lease.
	thread_local std::vector<const LatchBlock*> blocks;
	TakeLive(lease, blocks);
	// No block lock: nothing writes the lease now (see the class comment).
	for (const auto* block : blocks)
		if (auto* entry = block->FindStable(lease)) block->ClearStable(*entry, lease, "ZeroStableRun", released);
}

void LatchBlock::ResetStableRun(uint32_t lease) {
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	thread_local std::vector<const LatchBlock*> blocks;
	thread_local std::vector<const LatchBlock*> kept;
	TakeLive(lease, blocks);
	kept.clear();
	for (const auto* block : blocks) {
		// A Keep block's values stay, and so does its place in the live list.
		if (block->m_unwritten == Unwritten::Keep) {
			kept.push_back(block);
			continue;
		}
		if (auto* entry = block->FindStable(lease)) block->ClearStable(*entry, lease, "ResetStableRun", released);
	}
	if (kept.empty()) return;
	std::scoped_lock lock(StableMutex());
	// Nothing writes the lease while it is reset, so the list is still empty here.
	auto& live = LiveBlocks()[lease];
	live.insert(live.end(), kept.begin(), kept.end());
}

void LatchBlock::VisitStableRuns(const RegionVisitor& visit, bool all) {
	std::scoped_lock registry(RegistryMutex());
	for (const auto* block : Registry()) {
		std::scoped_lock lock(block->m_mutex);
		for (uint32_t lease = 0; lease < kMaxStableLeases; lease += kStableChunk) {
			if (!block->m_stableChunks[lease / kStableChunk].load(std::memory_order_acquire)) continue;
			for (uint32_t i = lease; i < lease + kStableChunk; ++i) {
				const auto* entry = block->FindStable(i);
				if (!entry) continue;
				const auto bytes = (std::min)(entry->high, entry->region.size);
				if (bytes && (all || !entry->region.buffer)) visit(*block, i, {entry->region.mapped, bytes});
			}
		}
	}
}

void LatchBlock::MarkHostOnlyRun(uint32_t lease) {
	std::scoped_lock lock(HostOnlyMutex());
	if (HostOnly().size() <= lease) HostOnly().resize(size_t{lease} + 1);
	HostOnly()[lease] = true;
}

void LatchBlock::CopyStableRun(uint32_t from, uint32_t to) {
	if (from == to) return;
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	// Only the bytes that can differ move: each block's written part at `from`, and the part at `to` a write or an earlier copy
	// left non-zero. Only blocks live at either run hold such bytes, so a stage's clients that staged nothing this frame cost
	// nothing.
	// Reused: a stage's commit copies a run every frame. Callers hold RegistryMutex, so one thread uses them at a time.
	static std::vector<const LatchBlock*> blocks;
	blocks.clear();
	{
		std::scoped_lock lock(StableMutex());
		auto& live = LiveBlocks();
		const auto size = size_t{(std::max)(from, to)} + 1;
		if (live.size() < size) live.resize(size);
		blocks.swap(live[to]);
		blocks.insert(blocks.end(), live[from].begin(), live[from].end());
	}
	std::sort(blocks.begin(), blocks.end());
	blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
	// The blocks left non-zero at `to`, which become its live list.
	static std::vector<const LatchBlock*> nonZero;
	nonZero.clear();
	// No block lock: nothing writes either lease now (see the class comment).
	for (const auto* block : blocks) {
		const StableEntry* source = block->FindStable(from);
		const uint32_t written = source ? source->high : 0u;
		StableEntry* existing = block->FindStable(to);
		const uint32_t left = existing ? existing->high : 0u;
		if (!written && !left) continue;
		auto& target = existing ? *existing : block->Stable(to);
		const uint32_t copied = (std::min)(written, target.region.size);
		const uint32_t dirty = (std::min)(left, target.region.size);
		if (g_writeCheckLevel) block->CheckStableWrite(to, target.region, 0, (std::max)(copied, dirty), "CopyStableRun");
		if (copied) std::memcpy(target.region.mapped, source->region.mapped, copied);
		if (dirty > copied) std::memset(target.region.mapped + copied, 0, dirty - copied);
		target.high = copied;
		++target.clears;
		for (auto& held : target.owners) released.push_back(std::move(held.second));
		target.owners.clear();
		if (source) target.owners = source->owners;
		if (copied) nonZero.push_back(block);
	}
	std::scoped_lock lock(StableMutex());
	auto& live = LiveBlocks()[to];
	// A write at `to` since the swap above (none is allowed while its run is copied) would have noted itself here.
	live.insert(live.end(), nonZero.begin(), nonZero.end());
}

LatchBlock::LatchBlock(std::string name, uint32_t bytesPerRun, Unwritten unwritten)
	: m_name(std::move(name)), m_stride((bytesPerRun + FrameArena::kAlignment - 1) & ~(FrameArena::kAlignment - 1)), m_unwritten(unwritten) {
	if (!bytesPerRun) throw std::invalid_argument("Latch block '" + m_name + "' needs a size");
	auto* runtime = Runtime::Current();
	if (!runtime || !runtime->Arena()) throw std::logic_error("Latch block '" + m_name + "' needs a runtime and its frame arena");
	m_arena = runtime->Arena();
	std::scoped_lock registry(RegistryMutex());
	Registry().push_back(this);
}

std::shared_ptr<LatchBlock> LatchBlock::Create(std::string name, uint32_t bytesPerRun, Unwritten unwritten) {
	return std::make_shared<LatchBlock>(std::move(name), bytesPerRun, unwritten);
}

LatchBlock::LatchBlock(DedicatedTag, std::string name, uint32_t bytes)
	: m_name(std::move(name)), m_stride((bytes + FrameArena::kAlignment - 1) & ~(FrameArena::kAlignment - 1)) {
	if (!bytes) throw std::invalid_argument("Latch block '" + m_name + "' needs a size");
	// The arena keeps what a leased run's writes name until the run retires (Write's owner).
	if (auto* runtime = Runtime::Current()) m_arena = runtime->Arena();
	// No ECS entity: the block is not a graph resource, and a producer's thread may make it. Its last reference may drop on any
	// thread, and its buffer then goes through ORG's deletion path like any other.
	Resource::ScopedECSRegistrationSuppression suppressECS;
	m_buffer = Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, m_stride / 4, 4, false, false, false, FrameArena::DeviceUploadHeap());
	m_buffer->SetName(m_name);
	m_buffer->Materialize();
	void* mapped = nullptr;
	m_buffer->GetAPIResource().Map(&mapped, 0, m_stride);
	if (!mapped) throw std::runtime_error("Latch block '" + m_name + "' could not be mapped");
	m_mapped = static_cast<std::byte*>(mapped);
	std::memset(m_mapped, 0, m_stride);
	m_srvIndex = m_buffer->GetSRVInfo(0).slot.index;
}

std::shared_ptr<LatchBlock> LatchBlock::CreateDedicated(std::string name, uint32_t bytes) {
	return std::make_shared<LatchBlock>(DedicatedTag{}, std::move(name), bytes);
}

LatchBlock::~LatchBlock() {
	if (!m_buffer) {
		std::scoped_lock registry(RegistryMutex());
		std::erase(Registry(), this);
		std::scoped_lock stable(StableMutex());
		for (auto& list : LiveBlocks()) std::erase(list, this);
	}
	if (m_buffer && m_mapped) m_buffer->GetAPIResource().Unmap(0, m_stride);
	// A leased run's region belongs to its lease, which frees it when the run retires. The pinned ones are the block's: they
	// are reused once the GPU is past what was submitted so far, and the owners their values name go then too.
	for (auto& slot : m_stableChunks) {
		std::unique_ptr<StableChunk> chunk(slot.exchange(nullptr));
		if (!chunk) continue;
		for (auto& entry : *chunk) {
			for (auto& held : entry.owners) m_arena->ReleaseAfterGpu(std::move(held.second));
			if (!entry.made.load(std::memory_order_acquire) || !entry.region) continue;
			if (entry.region.buffer) m_arena->FreePinned(entry.region);
			else delete[] entry.region.mapped;
		}
	}
}

LatchBlock::StableEntry* LatchBlock::FindStable(uint32_t lease) const noexcept {
	if (lease >= kMaxStableLeases) return nullptr;
	auto* chunk = m_stableChunks[lease / kStableChunk].load(std::memory_order_acquire);
	if (!chunk) return nullptr;
	auto& entry = (*chunk)[lease % kStableChunk];
	return entry.made.load(std::memory_order_acquire) ? &entry : nullptr;
}

LatchBlock::StableEntry& LatchBlock::Stable(uint32_t lease, bool locked) const {
	if (auto* entry = FindStable(lease)) return *entry;
	if (locked) return MakeStable(lease);
	std::scoped_lock lock(m_mutex);
	return MakeStable(lease);
}

LatchBlock::StableEntry& LatchBlock::MakeStable(uint32_t lease) const {
	if (lease >= kMaxStableLeases)
		throw std::out_of_range("Latch block '" + m_name + "': stable run lease " + std::to_string(lease) + " is past the runtime's slots");
	auto& slot = m_stableChunks[lease / kStableChunk];
	auto* chunk = slot.load(std::memory_order_acquire);
	if (!chunk) {
		chunk = new StableChunk();
		slot.store(chunk, std::memory_order_release);
	}
	auto& entry = (*chunk)[lease % kStableChunk];
	if (!entry.made.load(std::memory_order_relaxed)) {
		if (IsHostOnly(lease)) {
			// Plain zeroed host memory, freed with the block (no buffer: the destructor knows it by that).
			entry.region = Region{nullptr, 0, 0, new std::byte[m_stride]{}, m_stride};
		} else {
			entry.region = m_arena->AllocatePinned(m_stride);
		}
		entry.high = 0;
		entry.made.store(true, std::memory_order_release);
	}
	return entry;
}

LatchBlock::Region LatchBlock::At(const RunRef& run) const {
	// A dedicated block has one region, which every run names.
	if (m_buffer) return Region{m_buffer.get(), m_srvIndex, 0, m_mapped, m_stride};
	if (run.Stable()) {
		const auto region = Stable(run.lease).region;
		// A host-only run's region has no view: a recording that binds it reads view 0 at an offset of host memory.
		if (!region.buffer) {
			static std::atomic<uint32_t> reports{0};
			if (reports.fetch_add(1, std::memory_order_relaxed) < 32)
				spdlog::error("[ORG] latch block '{}': its region of host-only run lease {} was asked for its location, which no GPU work can read. "
					"A recording or a latch word names a staging run instead of the run it submits (logged 32 times)",
					m_name, run.lease);
		}
		return region;
	}
	// A run whose lease retired: its region went back to the arena, which may have handed it to another run. Logged, since the GPU
	// then reads (or the host writes) another run's values. Diagnostic: it names the block and the run.
	if (m_arena->Retired(run)) {
		static std::atomic<uint32_t> reports{ 0 };
		if (reports.fetch_add(1, std::memory_order_relaxed) < 32)
			spdlog::error("[ORG] latch block '{}': run {}/{} asked for its region after its lease retired; that memory may hold another run's values (logged 32 times)",
				m_name, run.lease, run.generation);
	}
	std::scoped_lock lock(m_mutex);
	if (m_runs.size() <= run.lease) m_runs.resize(size_t{run.lease} + 1);
	auto& entry = m_runs[run.lease];
	if (entry.generation != run.generation || !entry.region) {
		entry.region = m_arena->Allocate(run, m_stride);
		entry.generation = run.generation;
	}
	return entry.region;
}

std::span<std::byte> LatchBlock::Bytes(const RunRef& run, uint32_t offset, uint32_t size) const {
	if (uint64_t(offset) + size > m_stride)
		throw std::out_of_range("Latch block '" + m_name + "' bytes past its region");
	if (m_buffer || !run.Stable()) {
		const auto region = At(run);
		return {region.mapped + offset, size};
	}
	std::scoped_lock lock(m_mutex);
	auto& entry = Stable(run.lease, true);
	if (g_writeCheckLevel) CheckStableWrite(run.lease, entry.region, offset, size, "Bytes");
	MarkWritten(entry, run.lease, offset + size);
	return {entry.region.mapped + offset, size};
}

void LatchBlock::Zero(const RunRef& run) const {
	if (m_buffer || !run.Stable()) {
		const auto region = At(run);
		std::memset(region.mapped, 0, region.size);
		return;
	}
	Owners released;
	std::scoped_lock lock(m_mutex);
	auto& entry = Stable(run.lease, true);
	const bool live = entry.high != 0;
	ClearStable(entry, run.lease, "Zero", released);
	if (live) ForgetLive(this, run.lease);
}

void LatchBlock::Write(const RunRef& run, uint32_t offset, std::span<const std::byte> bytes, std::shared_ptr<const void> owner) const {
	if (uint64_t(offset) + bytes.size() > m_stride)
		throw std::out_of_range("Latch block '" + m_name + "' write past its region");
	if (bytes.empty()) owner.reset();
	if (m_buffer || !run.Stable()) {
		const auto region = At(run);
		std::memcpy(region.mapped + offset, bytes.data(), bytes.size());
		if (!owner) return;
		// A dedicated block's one region is read by every run; its client keeps what it names (RecordingContext::Retain).
		if (m_buffer && run.Stable())
			throw std::logic_error("Latch block '" + m_name + "' is dedicated: a stable run's write cannot name an owner");
		if (!m_arena) throw std::logic_error("Latch block '" + m_name + "' has no frame arena to keep a write's owner");
		m_arena->HoldForRun(run, std::move(owner));
		return;
	}
	// The owner a same-offset write replaces goes after the lock: its deleter may take other locks.
	std::shared_ptr<const void> released;
	std::scoped_lock lock(m_mutex);
	auto& entry = Stable(run.lease, true);
	if (g_writeCheckLevel) CheckStableWrite(run.lease, entry.region, offset, static_cast<uint32_t>(bytes.size()), "Write");
	std::memcpy(entry.region.mapped + offset, bytes.data(), bytes.size());
	MarkWritten(entry, run.lease, offset + static_cast<uint32_t>(bytes.size()));
	// The values at this offset are this write's now: an owner an earlier write named there is no longer read.
	auto& owners = entry.owners;
	const auto found = std::find_if(owners.begin(), owners.end(), [&](const auto& held) { return held.first == offset; });
	if (found != owners.end()) {
		released = std::move(found->second);
		if (owner) found->second = std::move(owner);
		else owners.erase(found);
	} else if (owner) {
		owners.emplace_back(offset, std::move(owner));
	}
}

uint64_t LatchBlock::Clears(const RunRef& run) const {
	if (m_buffer || !run.Stable()) return 0;
	// The run's own writer asks, so no walk changes it meanwhile.
	const auto* entry = FindStable(run.lease);
	return entry ? entry->clears : 0;
}

} // namespace org
