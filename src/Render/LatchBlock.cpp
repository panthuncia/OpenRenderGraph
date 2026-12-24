#include "Render/LatchBlock.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>

#include "OpenRenderGraph/Runtime.h"
#include "OpenRenderGraph/ThreadIdentity.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi_feature_info.h>
#include <spdlog/spdlog.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace org {

namespace {
// Every arena block alive, by slot. A block takes a slot when it is made. When it dies it frees the slot, which bumps the
// slot's generation. The live lists name a block by slot and generation, so a walk can tell that a block died after it was
// listed, without the block taking itself out of every list.
// RegistryMutex guards the table. The stable-run walks hold it while they use the blocks they found, so none dies under them.
// Writers take no lock: a writer holds a reference to the block it writes.
std::mutex& RegistryMutex() {
	static auto* mutex = new std::mutex;
	return *mutex;
}
struct RegistrySlot {
	const LatchBlock* block = nullptr;
	uint32_t generation = 0;
};
std::vector<RegistrySlot>& Registry() {
	static auto* slots = new std::vector<RegistrySlot>;
	return *slots;
}
std::vector<uint32_t>& FreeSlots() {
	static auto* slots = new std::vector<uint32_t>;
	return *slots;
}

// The stable lease indices whose regions are host memory (MarkHostOnlyRun). Set once, before any region of the lease is made.
// MakeStable reads it on any thread.
std::array<std::atomic<bool>, LatchBlock::kMaxStableLeases>& HostOnly() {
	static auto* leases = new std::array<std::atomic<bool>, LatchBlock::kMaxStableLeases>{};
	return *leases;
}
bool IsHostOnly(uint32_t lease) {
	return lease < LatchBlock::kMaxStableLeases && HostOnly()[lease].load(std::memory_order_relaxed);
}
// A leased run entry's state: the run's generation above a two-bit phase.
constexpr uint64_t kRunMaking = 1;
constexpr uint64_t kRunReady = 2;
constexpr uint64_t kRunPhaseMask = 3;
constexpr uint64_t RunState(uint32_t generation, uint64_t phase) {
	return (uint64_t{generation} << 2) | phase;
}
// The next value of a stamp. 0 is skipped: an entry starts with 0, which means it was never stamped.
uint32_t NextStamp(uint32_t& stamp) {
	if (++stamp == 0) stamp = 1;
	return stamp;
}
}

// What the host knows of each stable lease index. Only the thread that holds the lease's write window uses an entry (the
// ownership rule in the class comment), so no lock guards it. The array is fixed, so it never moves under a writer of another
// lease.
struct alignas(64) LatchBlock::LeaseState {
	// The arena blocks whose region at the lease may be non-zero. The walks visit only these: a stage's commit copies its
	// staging run every frame, and most blocks are written at neither run. An entry whose block died since is skipped. A block is
	// on the list once: its entry's `listed` stamp matches listStamp.
	std::vector<LiveRef> live;
	uint32_t listStamp = 1;
	// A host-only lease is cleared by moving this on. An entry whose `cleared` stamp is behind reads as zeros, and is cleared when it
	// is next written.
	uint32_t clearStamp = 0;
	// An entry at the lease may hold owners. While it is false, a host-only lease can be cleared without visiting its entries.
	bool mayOwn = false;
};

LatchBlock::LeaseState& LatchBlock::Lease(uint32_t lease) {
	static auto* leases = new std::array<LeaseState, kMaxStableLeases>;
	return (*leases)[lease];
}

bool LatchBlock::Alive(const LiveRef& ref) {
	return ref.slot < Registry().size() && Registry()[ref.slot].generation == ref.generation;
}

namespace {
// ORG_LATCH_WRITE_CHECK: 0 off, 1 logs, 2 logs and ends the process. Read once when the module loads, so the checks on every
// host write are a plain load.
int ReadWriteCheckLevel() {
	const char* value = std::getenv("ORG_LATCH_WRITE_CHECK");
	return value ? std::atoi(value) : 0;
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

// ORG_LATCH_OWNER_CHECK (LatchBlock::OwnerCheckLevel). Read once when the module loads.
int ReadOwnerCheckLevel() {
	if (const char* value = std::getenv("ORG_LATCH_OWNER_CHECK"); value && *value) return std::atoi(value);
#ifdef NDEBUG
	return 0;
#else
	return 1;
#endif
}
const int g_ownerCheckLevel = ReadOwnerCheckLevel();
// By lease index: the thread id that holds the write window, 0 when none, and its nesting depth (only the holder changes it).
std::array<std::atomic<uint32_t>, LatchBlock::kMaxStableLeases> g_leaseWriter{};
std::array<uint32_t, LatchBlock::kMaxStableLeases> g_leaseDepth{};
std::atomic<uint64_t> g_ownerChecks{0};
std::atomic<uint64_t> g_ownerWindows{0};
std::atomic<uint64_t> g_ownerEvents{0};
std::atomic<uint64_t> g_ownerSummaryAt{0};
std::mutex& OwnerReportMutex() {
	static std::mutex mutex;
	return mutex;
}

// The thread's number, and its name where the platform gives it.
std::string ThreadText(uint32_t id) {
	if (!id) return "none";
	std::string name;
#if defined(_WIN32)
	const bool self = id == CurrentThreadNumber();
	HANDLE thread = self ? GetCurrentThread() : OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
	if (thread) {
		PWSTR wide = nullptr;
		if (SUCCEEDED(GetThreadDescription(thread, &wide)) && wide) {
			const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
			if (bytes > 1) {
				name.resize(static_cast<size_t>(bytes) - 1);
				WideCharToMultiByte(CP_UTF8, 0, wide, -1, name.data(), bytes, nullptr, nullptr);
			}
			LocalFree(wide);
		}
		if (!self) CloseHandle(thread);
	}
#endif
	return std::format("{} '{}'", id, name);
}

// The module and offset of an address, or the plain address where the platform doesn't name its module.
std::string AddressText(void* address) {
#if defined(_WIN32)
	HMODULE module = nullptr;
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(address), &module) || !module)
		return std::format("{}", address);
	char path[MAX_PATH]{};
	GetModuleFileNameA(module, path, MAX_PATH);
	const char* name = std::strrchr(path, '\\');
	return std::format("{}+{:#x}", name ? name + 1 : path, reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(module));
#else
	return std::format("{}", address);
#endif
}

// Fills frames with the caller's stack and returns how many it filled. 0 where the platform has no stack walk here.
size_t CallerStack(void* (&frames)[16]) {
#if defined(_WIN32)
	return CaptureStackBackTrace(2, 16, frames, nullptr);
#else
	(void)frames;
	return 0;
#endif
}

// One owner-check event: logged at level 1 for the first 64, at level 2 once per distinct place (what, block, holder kind and
// the caller's stack) with the stack. Level 3 ends the process.
void ReportOwner(uint32_t lease, const char* what, const char* block, bool leased, uint32_t holder, const char* problem) {
	const char* kind = leased ? "leased" : IsHostOnly(lease) ? "staging" : "stable";
	void* frames[16]{};
	const size_t depth = CallerStack(frames);
	const auto events = g_ownerEvents.fetch_add(1, std::memory_order_relaxed) + 1;
	std::scoped_lock lock(OwnerReportMutex());
	if (g_ownerCheckLevel == 1) {
		if (events > 64) return;
		spdlog::error("[ORG] latch owner: {} on {} lease {} (block '{}') from thread {}: {}; holder {} (event {}, logged 64 times)", what, kind, lease,
			block ? block : "", ThreadText(CurrentThreadNumber()), problem, ThreadText(holder), events);
		return;
	}
	static std::unordered_set<uint64_t> seen;
	uint64_t key = std::hash<std::string_view>{}(what) ^ (std::hash<std::string_view>{}(block ? block : "") << 1) ^ (holder ? 0x9e3779b97f4a7c15ull : 0);
	for (size_t i = 0; i < depth && i < 8; ++i) key = key * 1099511628211ull ^ reinterpret_cast<uintptr_t>(frames[i]);
	if (!seen.insert(key).second) return;
	std::string stack;
	for (size_t i = 0; i < depth; ++i) stack += std::format("{}{}", i ? " " : "", AddressText(frames[i]));
	spdlog::error("[ORG] latch owner: {} on {} lease {} (block '{}') from thread {}: {}; holder {} (event {}, distinct {}); stack: {}", what, kind, lease,
		block ? block : "", ThreadText(CurrentThreadNumber()), problem, ThreadText(holder), events, seen.size(), stack);
	if (g_ownerCheckLevel >= 3) {
		spdlog::critical("[ORG] latch owner: ORG_LATCH_OWNER_CHECK=3 ends the process");
		spdlog::default_logger()->flush();
		std::abort();
	}
}

// Once a minute while the check is on: how much it saw.
void OwnerSummary() {
	const auto now = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
	uint64_t at = g_ownerSummaryAt.load(std::memory_order_relaxed);
	if (now < at || !g_ownerSummaryAt.compare_exchange_strong(at, now + 60000, std::memory_order_relaxed)) return;
	if (!at) return;
	spdlog::info("[ORG] latch owner check: {} writes checked, {} windows opened, {} events", g_ownerChecks.load(std::memory_order_relaxed),
		g_ownerWindows.load(std::memory_order_relaxed), g_ownerEvents.load(std::memory_order_relaxed));
}

// The owner check of a write: inline test of the level, then this.
void CheckWriter(uint32_t lease, const char* what, const char* block, bool leased = false) {
	if (lease >= LatchBlock::kMaxStableLeases) return;
	g_ownerChecks.fetch_add(1, std::memory_order_relaxed);
	const uint32_t holder = g_leaseWriter[lease].load(std::memory_order_acquire);
	if (holder == CurrentThreadNumber()) return;
	ReportOwner(lease, what, block, leased, holder, holder ? "another thread holds the lease's write window" : "no write window is open on the lease");
}
}

int LatchBlock::OwnerCheckLevel() noexcept { return g_ownerCheckLevel; }

void LatchBlock::OpenWrites(uint32_t lease) noexcept {
	if (!g_ownerCheckLevel || lease >= kMaxStableLeases) return;
	const uint32_t self = CurrentThreadNumber();
	auto& writer = g_leaseWriter[lease];
	uint32_t holder = writer.load(std::memory_order_acquire);
	if (holder == self) {
		++g_leaseDepth[lease];
		return;
	}
	g_ownerWindows.fetch_add(1, std::memory_order_relaxed);
	OwnerSummary();
	if (holder || !writer.compare_exchange_strong(holder, self, std::memory_order_acq_rel)) {
		try {
			ReportOwner(lease, "OpenWrites", nullptr, false, holder, "another thread holds the lease's write window; this one takes it over");
		} catch (...) {
		}
		writer.store(self, std::memory_order_release);
	}
	g_leaseDepth[lease] = 1;
}

void LatchBlock::CloseWrites(uint32_t lease) noexcept {
	if (!g_ownerCheckLevel || lease >= kMaxStableLeases) return;
	auto& writer = g_leaseWriter[lease];
	const uint32_t holder = writer.load(std::memory_order_acquire);
	if (holder != CurrentThreadNumber()) {
		// Taken over (reported then), or never opened here.
		return;
	}
	if (--g_leaseDepth[lease] == 0) writer.store(0, std::memory_order_release);
}

void LatchBlock::TransferWrites(uint32_t lease) noexcept {
	if (!g_ownerCheckLevel || lease >= kMaxStableLeases) return;
	g_leaseWriter[lease].store(CurrentThreadNumber(), std::memory_order_release);
	g_leaseDepth[lease] = 1;
}

void LatchBlock::CheckOwner(uint32_t lease, const char* what, const char* block) noexcept {
	if (!g_ownerCheckLevel) return;
	try {
		CheckWriter(lease, what, block);
	} catch (...) {
	}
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

void LatchBlock::MarkWritten(const StableEntry& entry, LeaseState& state, uint32_t end) const {
	auto& hot = entry.Hot();
	end = (std::min)(end, hot.size);
	if (!end) return;
	if (hot.listed != state.listStamp) {
		hot.listed = state.listStamp;
		state.live.push_back(LiveRef{this, entry.chunk, m_slot, m_slotGeneration});
	}
	hot.high = (std::max)(hot.high, end);
}

void LatchBlock::Refresh(const StableEntry& entry, uint32_t lease, const LeaseState& state, Owners& released) const {
	auto& hot = entry.Hot();
	if (hot.cleared == state.clearStamp) return;
	hot.cleared = state.clearStamp;
	if (hot.high || hot.owned) ClearStable(entry, lease, "a cleared host-only run's first write", released);
}

void LatchBlock::ClearStable(const StableEntry& entry, uint32_t lease, const char* what, Owners& released) const {
	auto& hot = entry.Hot();
	const uint32_t bytes = (std::min)(hot.high, hot.size);
	if (bytes) {
		if (g_writeCheckLevel) CheckStableWrite(lease, entry.Cold().region, 0, bytes, what);
		std::memset(hot.mapped, 0, bytes);
	}
	hot.high = 0;
	++hot.clears;
	if (!hot.owned) return;
	auto& owners = entry.Cold().owners;
	for (auto& held : owners) released.push_back(std::move(held.second));
	owners.clear();
	hot.owned = false;
}

void LatchBlock::ZeroStableRun(uint32_t lease) {
	if (lease >= kMaxStableLeases) return;
	if (g_ownerCheckLevel) CheckWriter(lease, "ZeroStableRun", nullptr);
	auto& state = Lease(lease);
	if (IsHostOnly(lease) && !state.mayOwn) {
		// Host memory that no GPU work reads, and no owners to let go. Moving the stamps on clears every entry at once: each one
		// reads as zeros until it is written, and its first write clears it (Refresh).
		NextStamp(state.clearStamp);
		NextStamp(state.listStamp);
		state.live.clear();
		return;
	}
	// Owners go after the lock: a deleter may take it.
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	// Only live blocks can hold a non-zero byte or an owner at the lease. The list is this thread's: it holds the lease's window.
	const uint32_t index = lease % kStableChunk;
	for (const auto& ref : state.live) {
		if (!Alive(ref)) continue;
		const StableEntry entry{ref.chunk, index};
		if (entry.Hot().high || entry.Hot().owned) ref.block->ClearStable(entry, lease, "ZeroStableRun", released);
	}
	state.live.clear();
	NextStamp(state.listStamp);
	state.mayOwn = false;
}

void LatchBlock::ResetStableRun(uint32_t lease) {
	if (lease >= kMaxStableLeases) return;
	if (g_ownerCheckLevel) CheckWriter(lease, "ResetStableRun", nullptr);
	auto& state = Lease(lease);
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	const uint32_t index = lease % kStableChunk;
	size_t kept = 0;
	state.mayOwn = false;
	for (const auto& ref : state.live) {
		if (!Alive(ref)) continue;
		const StableEntry entry{ref.chunk, index};
		auto& hot = entry.Hot();
		// A Keep block's values stay, and so does its place in the live list.
		if (ref.block->m_unwritten == Unwritten::Keep) {
			state.live[kept++] = ref;
			state.mayOwn = state.mayOwn || hot.owned;
			continue;
		}
		if (hot.high || hot.owned) ref.block->ClearStable(entry, lease, "ResetStableRun", released);
		hot.listed = 0;
	}
	state.live.resize(kept);
}

void LatchBlock::VisitStableRuns(const RegionVisitor& visit, bool all) {
	std::scoped_lock registry(RegistryMutex());
	for (const auto& slot : Registry()) {
		const auto* block = slot.block;
		if (!block) continue;
		std::scoped_lock lock(block->m_mutex);
		for (uint32_t lease = 0; lease < kMaxStableLeases; lease += kStableChunk) {
			if (!block->m_stableChunks[lease / kStableChunk].load(std::memory_order_acquire)) continue;
			for (uint32_t i = lease; i < lease + kStableChunk; ++i) {
				const auto entry = block->FindStable(i);
				if (!entry) continue;
				const auto& hot = entry.Hot();
				// A lazily cleared entry reads as zeros.
				if (hot.cleared != Lease(i).clearStamp) continue;
				const auto bytes = (std::min)(hot.high, hot.size);
				if (bytes && (all || !entry.Cold().region.buffer)) visit(*block, i, {hot.mapped, bytes});
			}
		}
	}
}

bool LatchBlock::TryVisitRun(const RunRef& run, const RunVisitor& visit) {
	std::unique_lock registry(RegistryMutex(), std::try_to_lock);
	if (!registry) return false;
	if (run.lease >= kMaxStableLeases) return true;
	if (run.Stable()) {
		for (const auto& ref : Lease(run.lease).live) {
			if (!Alive(ref)) continue;
			const auto& hot = StableEntry{ref.chunk, run.lease % kStableChunk}.Hot();
			if (const auto bytes = (std::min)(hot.high, hot.size)) visit(*ref.block, {hot.mapped, bytes});
		}
		return true;
	}
	for (const auto& slot : Registry()) {
		if (!slot.block) continue;
		auto* const chunk = slot.block->m_runChunks[run.lease / kStableChunk].load(std::memory_order_acquire);
		if (!chunk) continue;
		const auto& entry = (*chunk)[run.lease % kStableChunk];
		if (entry.state.load(std::memory_order_acquire) != RunState(run.generation, kRunReady) || !entry.region.mapped) continue;
		visit(*slot.block, {static_cast<const std::byte*>(entry.region.mapped), slot.block->m_stride});
	}
	return true;
}

void LatchBlock::MarkHostOnlyRun(uint32_t lease) {
	if (lease < kMaxStableLeases) HostOnly()[lease].store(true, std::memory_order_relaxed);
}

void LatchBlock::CopyStableRun(uint32_t from, uint32_t to) {
	if (from == to || from >= kMaxStableLeases || to >= kMaxStableLeases) return;
	// The walk moves `from`'s owners and writes `to`: both leases' windows must be this thread's.
	if (g_ownerCheckLevel) {
		CheckWriter(from, "CopyStableRun (from)", nullptr);
		CheckWriter(to, "CopyStableRun (to)", nullptr);
	}
	auto& source = Lease(from);
	auto& target = Lease(to);
	Owners released;
	std::scoped_lock registry(RegistryMutex());
	// Only the bytes that can differ move: each block's written part at `from`, and the part at `to` a write or an earlier copy
	// left non-zero. Only blocks live at either run hold such bytes, so a stage's clients that staged nothing this frame cost
	// nothing.
	// Per thread: two threads may each walk leases of their own at once.
	thread_local std::vector<LiveRef> old;
	old.clear();
	old.swap(target.live);
	const uint32_t stamp = NextStamp(target.listStamp);
	const uint32_t fromIndex = from % kStableChunk;
	bool owned = false;
	// No block lock: nothing writes either lease now (see the class comment).
	// First what was written at `from`. Its entries are listed only once written since its last clear, so none is stale.
	for (const auto& ref : source.live) {
		if (!Alive(ref)) continue;
		const StableEntry staged{ref.chunk, fromIndex};
		auto& written = staged.Hot();
		// Zeroed since it was written: if `to` holds bytes of the block, the second loop clears them.
		if (!written.high && !written.owned) continue;
		const auto* block = ref.block;
		const StableEntry into = block->Stable(to);
		block->Refresh(into, to, target, released);
		auto& hot = into.Hot();
		const uint32_t copied = (std::min)(written.high, hot.size);
		const uint32_t dirty = (std::min)(hot.high, hot.size);
		if (g_writeCheckLevel) block->CheckStableWrite(to, into.Cold().region, 0, (std::max)(copied, dirty), "CopyStableRun");
		if (copied) std::memcpy(hot.mapped, written.mapped, copied);
		if (dirty > copied) std::memset(hot.mapped + copied, 0, dirty - copied);
		hot.high = copied;
		++hot.clears;
		// The owners move. Nothing reads `from` after the copy, until its next clear.
		auto& owners = into.Cold().owners;
		for (auto& held : owners) released.push_back(std::move(held.second));
		owners.clear();
		owners.swap(staged.Cold().owners);
		hot.owned = written.owned;
		written.owned = false;
		owned = owned || hot.owned;
		hot.listed = stamp;
		target.live.push_back(LiveRef{block, into.chunk, ref.slot, ref.generation});
	}
	// Then what `to` held that `from` did not write: it is cleared, and leaves the list.
	const uint32_t toIndex = to % kStableChunk;
	for (const auto& ref : old) {
		if (!Alive(ref)) continue;
		const StableEntry entry{ref.chunk, toIndex};
		auto& hot = entry.Hot();
		if (hot.listed == stamp || (!hot.high && !hot.owned)) continue;
		ref.block->ClearStable(entry, to, "CopyStableRun", released);
	}
	source.mayOwn = false;
	target.mayOwn = owned;
}

LatchBlock::LatchBlock(std::string name, uint32_t bytesPerRun, Unwritten unwritten)
	: m_name(std::move(name)), m_stride((bytesPerRun + FrameArena::kAlignment - 1) & ~(FrameArena::kAlignment - 1)), m_unwritten(unwritten) {
	if (!bytesPerRun) throw std::invalid_argument("Latch block '" + m_name + "' needs a size");
	auto* runtime = Runtime::Current();
	if (!runtime || !runtime->Arena()) throw std::logic_error("Latch block '" + m_name + "' needs a runtime and its frame arena");
	m_arena = runtime->Arena();
	std::scoped_lock registry(RegistryMutex());
	auto& slots = Registry();
	auto& free = FreeSlots();
	if (free.empty()) {
		m_slot = static_cast<uint32_t>(slots.size());
		slots.emplace_back();
	} else {
		m_slot = free.back();
		free.pop_back();
	}
	slots[m_slot].block = this;
	m_slotGeneration = slots[m_slot].generation;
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
	m_constants = std::make_unique<ConstantViews>(*m_buffer, m_stride);
}

std::shared_ptr<LatchBlock> LatchBlock::CreateDedicated(std::string name, uint32_t bytes) {
	return std::make_shared<LatchBlock>(DedicatedTag{}, std::move(name), bytes);
}

LatchBlock::~LatchBlock() {
	if (!m_buffer) {
		// The live lists may still name the block. A walk skips it once its slot's generation moved on.
		std::scoped_lock registry(RegistryMutex());
		auto& slot = Registry()[m_slot];
		slot.block = nullptr;
		++slot.generation;
		FreeSlots().push_back(m_slot);
	}
	if (m_buffer && m_mapped) m_buffer->GetAPIResource().Unmap(0, m_stride);
	// A leased run's region belongs to its lease, which frees it when the run retires. The pinned ones are the block's: they
	// are reused once the GPU is past what was submitted so far, and the owners their values name go then too.
	for (auto& slot : m_runChunks) delete slot.exchange(nullptr);
	for (auto& slot : m_stableChunks) {
		std::unique_ptr<StableChunk> chunk(slot.exchange(nullptr));
		if (!chunk) continue;
		for (uint32_t i = 0; i < kStableChunk; ++i) {
			auto& cold = chunk->cold[i];
			for (auto& held : cold.owners) m_arena->ReleaseAfterGpu(std::move(held.second));
			if (!chunk->hot[i].made.load(std::memory_order_acquire) || !cold.region) continue;
			if (cold.region.buffer) m_arena->FreePinned(cold.region);
			else delete[] cold.region.mapped;
		}
	}
}

LatchBlock::StableEntry LatchBlock::FindStable(uint32_t lease) const noexcept {
	if (lease >= kMaxStableLeases) return {};
	auto* chunk = m_stableChunks[lease / kStableChunk].load(std::memory_order_acquire);
	if (!chunk) return {};
	const uint32_t index = lease % kStableChunk;
	return chunk->hot[index].made.load(std::memory_order_acquire) ? StableEntry{chunk, index} : StableEntry{};
}

LatchBlock::StableEntry LatchBlock::Stable(uint32_t lease) const {
	if (const auto entry = FindStable(lease)) return entry;
	std::scoped_lock lock(m_mutex);
	return MakeStable(lease);
}

LatchBlock::StableEntry LatchBlock::MakeStable(uint32_t lease) const {
	if (lease >= kMaxStableLeases)
		throw std::out_of_range("Latch block '" + m_name + "': stable run lease " + std::to_string(lease) + " is past the runtime's slots");
	auto& slot = m_stableChunks[lease / kStableChunk];
	auto* chunk = slot.load(std::memory_order_acquire);
	if (!chunk) {
		chunk = new StableChunk();
		slot.store(chunk, std::memory_order_release);
	}
	const StableEntry entry{chunk, lease % kStableChunk};
	auto& hot = entry.Hot();
	if (!hot.made.load(std::memory_order_relaxed)) {
		auto& cold = entry.Cold();
		if (IsHostOnly(lease)) {
			// Plain zeroed host memory, freed with the block (no buffer: the destructor knows it by that).
			cold.region = Region{nullptr, 0, 0, new std::byte[m_stride]{}, m_stride};
		} else {
			cold.region = m_arena->AllocatePinned(m_stride);
		}
		hot.mapped = cold.region.mapped;
		hot.size = cold.region.size;
		hot.made.store(true, std::memory_order_release);
	}
	return entry;
}

LatchBlock::Region LatchBlock::At(const RunRef& run) const {
	// A dedicated block has one region, which every run names.
	if (m_buffer) return Region{m_buffer.get(), m_srvIndex, 0, m_mapped, m_stride, m_constants.get()};
	if (run.Stable()) {
		const auto region = Stable(run.lease).Cold().region;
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
	auto& entry = RunSlot(run.lease);
	const uint64_t state = entry.state.load(std::memory_order_acquire);
	if (state == RunState(run.generation, kRunReady)) return entry.region;
	return MakeRun(entry, run, state);
}

uint32_t LatchBlock::ConstantView(const RunRef& run, uint32_t offset) const {
	const auto region = At(run);
	// A host-only run's region has no view. At reports it.
	if (!region.constants) return 0;
	if (offset >= region.size) throw std::out_of_range("Latch block '" + m_name + "' constant view past its region");
	return region.ConstantView(offset);
}

LatchBlock::RunEntry& LatchBlock::RunSlot(uint32_t lease) const {
	if (lease >= kMaxStableLeases)
		throw std::out_of_range("Latch block '" + m_name + "': run lease " + std::to_string(lease) + " is past the runtime's slots");
	auto& slot = m_runChunks[lease / kStableChunk];
	auto* chunk = slot.load(std::memory_order_acquire);
	if (!chunk) {
		// Two threads may make the chunk at once. The one that loses deletes its own.
		auto made = std::make_unique<RunChunk>();
		if (slot.compare_exchange_strong(chunk, made.get(), std::memory_order_acq_rel, std::memory_order_acquire)) chunk = made.release();
	}
	return (*chunk)[lease % kStableChunk];
}

LatchBlock::Region LatchBlock::MakeRun(RunEntry& entry, const RunRef& run, uint64_t state) const {
	const uint64_t ready = RunState(run.generation, kRunReady);
	const uint64_t making = RunState(run.generation, kRunMaking);
	for (;;) {
		if (state == ready) return entry.region;
		if ((state & kRunPhaseMask) == kRunMaking) {
			// Another thread is making a region here. It takes one arena allocation.
			std::this_thread::yield();
			state = entry.state.load(std::memory_order_acquire);
			continue;
		}
		// Empty, or ready for an earlier run of the index: that run's lease retired, and its region went with it.
		if (entry.state.compare_exchange_weak(state, making, std::memory_order_acq_rel, std::memory_order_acquire)) break;
	}
	// Claimed. `state` still holds what the entry was, which it goes back to if no region is made.
	Region region;
	try {
		region = m_arena->Allocate(run, m_stride);
	} catch (...) {
		entry.state.store(state, std::memory_order_release);
		throw;
	}
	if (!region) {
		entry.state.store(state, std::memory_order_release);
		return region;
	}
	entry.region = region;
	entry.state.store(ready, std::memory_order_release);
	return region;
}

std::span<std::byte> LatchBlock::Bytes(const RunRef& run, uint32_t offset, uint32_t size) const {
	if (uint64_t(offset) + size > m_stride)
		throw std::out_of_range("Latch block '" + m_name + "' bytes past its region");
	if (g_ownerCheckLevel && !m_buffer) CheckWriter(run.lease, "Bytes", m_name.c_str(), !run.Stable());
	if (m_buffer || !run.Stable()) {
		const auto region = At(run);
		return {region.mapped + offset, size};
	}
	// No lock: the lease's writer is the only thread that changes its entry (see the class comment).
	Owners released;
	const auto entry = Stable(run.lease);
	auto& state = Lease(run.lease);
	Refresh(entry, run.lease, state, released);
	if (g_writeCheckLevel) CheckStableWrite(run.lease, entry.Cold().region, offset, size, "Bytes");
	MarkWritten(entry, state, offset + size);
	return {entry.Hot().mapped + offset, size};
}

void LatchBlock::Zero(const RunRef& run) const {
	if (g_ownerCheckLevel && !m_buffer) CheckWriter(run.lease, "Zero", m_name.c_str(), !run.Stable());
	if (m_buffer || !run.Stable()) {
		const auto region = At(run);
		std::memset(region.mapped, 0, region.size);
		return;
	}
	// The entry stays on the live list with nothing written. The walks skip it.
	Owners released;
	const auto entry = Stable(run.lease);
	// Clearing whatever the region holds covers a lazy clear too.
	entry.Hot().cleared = Lease(run.lease).clearStamp;
	ClearStable(entry, run.lease, "Zero", released);
}

void LatchBlock::Write(const RunRef& run, uint32_t offset, std::span<const std::byte> bytes, std::shared_ptr<const void> owner) const {
	if (uint64_t(offset) + bytes.size() > m_stride)
		throw std::out_of_range("Latch block '" + m_name + "' write past its region");
	if (bytes.empty()) owner.reset();
	if (g_ownerCheckLevel && !m_buffer) CheckWriter(run.lease, "Write", m_name.c_str(), !run.Stable());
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
	// No lock: the lease's writer is the only thread that changes its entry (see the class comment). A recorder on another thread
	// may make the entry at the same time, and Stable takes the block's lock for that.
	// Owners let go here are dropped on return.
	Owners released;
	const auto entry = Stable(run.lease);
	auto& state = Lease(run.lease);
	Refresh(entry, run.lease, state, released);
	auto& hot = entry.Hot();
	if (g_writeCheckLevel) CheckStableWrite(run.lease, entry.Cold().region, offset, static_cast<uint32_t>(bytes.size()), "Write");
	std::memcpy(hot.mapped + offset, bytes.data(), bytes.size());
	MarkWritten(entry, state, offset + static_cast<uint32_t>(bytes.size()));
	if (!owner && !hot.owned) return;
	// The values at this offset are this write's now: an owner an earlier write named there is no longer read.
	auto& owners = entry.Cold().owners;
	const bool named = static_cast<bool>(owner);
	const auto found = std::find_if(owners.begin(), owners.end(), [&](const auto& held) { return held.first == offset; });
	if (found != owners.end()) {
		released.push_back(std::move(found->second));
		if (owner) found->second = std::move(owner);
		else owners.erase(found);
	} else if (owner) {
		owners.emplace_back(offset, std::move(owner));
	}
	hot.owned = !owners.empty();
	if (named) state.mayOwn = true;
}

uint64_t LatchBlock::Clears(const RunRef& run) const {
	if (m_buffer || !run.Stable()) return 0;
	// The run's own writer asks, so no walk changes it meanwhile.
	const auto entry = FindStable(run.lease);
	if (!entry) return 0;
	const auto& hot = entry.Hot();
	// A lazy clear of a host-only run counts once the entry held bytes. Its next write makes it real.
	const bool pending = hot.cleared != Lease(run.lease).clearStamp && (hot.high || hot.owned);
	return hot.clears + (pending ? 1u : 0u);
}

} // namespace org
