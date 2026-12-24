#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "Render/FrameArena.h"
#include "Render/RunRef.h"

namespace org {

class Buffer;

// Late latching. Some per-execution values would otherwise be baked into a pass's recording: matrices, counts,
// dispatch sizes, frame stamps. Instead, they live in a small host-visible region per run. The pass records only where
// the region is. That location depends on the run, not on the values. So the pass's invocation and its recorded commands
// do not depend on the values, and they can be prepared before the values are known. The host writes the values into the
// run's region just before submission.
//
// A block is a view into the runtime's frame arena (FrameArena, Runtime::Arena). It has no memory of its own:
// - A leased run's region is allocated the first time anything asks for it (At, Offset, Write). The writer (the epoch's
//   beforeSubmit, through GraphHost::CurrentRun) and the recorder (through RecordingContext::Run) name the same run, so
//   whichever comes first allocates it and the other finds it. It is freed when the host retires the run's lease.
// - A stable run's region (a published copy's, or an index outside a lease: RunRef::Stable) is pinned to the index for
//   the block's life, because its recording is submitted again and reads the same place each time.
//
// What a run reads where nothing was written for it:
// - A leased run's region is zeroed when it is allocated, so it reads zeros.
// - A stable run's region follows the block's Unwritten policy. Zero (the default): a host that submits the run again
//   clears it first (ResetStableRun, before the submission's beforeSubmit), so a writer that skips the block leaves zeros,
//   as in a leased run. Keep: the region keeps what was last written to it, across submissions. A writer may then skip
//   bytes that only change with a key of its own (LatchRegionsHeld), and must rewrite them when Clears changes.
// - A run whose values are gathered in a staging run (GraphHost::EpochStagingRun) reads exactly the staging run's regions:
//   CopyStableRun copies what was written there and clears the rest, whatever the policy.
// - A live epoch's kept copy is cleared whole when it is taken again (ZeroStableRun), whatever the policy.
//
// The host tracks how far each stable region may be non-zero, so clearing and copying touch only written bytes. Host writes
// therefore go through Write, WriteValue, Bytes or Zero. At's pointer is for locating the region, never for writing.
//
// A write may name an owner: memory its values point at, such as a staging buffer a shader reads through the region. The
// owner is kept while the GPU may still read the region's values. For a leased run, until the run's lease retires
// (FrameArena::HoldForRun). For a stable run, until the region is next cleared, copied over or written at the same offset,
// which happens only once the run's last submission is done. An owner still held when the block dies goes once the GPU
// reached what was submitted (FrameArena::ReleaseAfterGpu).
//
// One writer per lease. A lease index has at most one writer at a time: the thread that holds the lease's write window.
//  - The host opens a window on the thread that writes a run:
//    - CommitTicket, from the reset of a published copy to the end of beforeSubmit (the render owner),
//    - PrepareTicket, while it clears a live epoch's kept copy (the host's thread),
//    - ExecuteFrame, from the clear of a kept copy to the end of beforePrepare (the owner thread),
//    - UseRun until EndHeldRun, and BeginExternalRun until EndExternalRun.
//    A client that gathers a run's values over a longer span, such as a staging run filled during a frame, opens its own
//    window (OpenWrites, CloseWrites).
//  - Every write to the lease happens inside its window, on the window's thread. That covers Write, WriteValue, Bytes, Zero,
//    RunGate's opens and closes, and the walks ZeroStableRun, ResetStableRun and CopyStableRun. CopyStableRun needs the
//    windows of both its leases.
//  - A window moves to another thread only at a hand-off that already orders the two threads: a ticket passed through the
//    host's mailbox, the start of a task, or a park when render ownership changes (TransferWrites).
//  - Reading a run's values on the CPU (RunGate::IsOpen, Clears) is for the writer while its window is open. Any thread may
//    read them after the window closes and before the next one opens.
//  - Locating a region (At, Offset, SrvIndex) is allowed on any thread at any time. Recorders on other threads do that.
//  ORG_LATCH_OWNER_CHECK reports a write from a thread that does not hold the lease's window.
//
// Contract:
//  - The host writes a run's region only from the run's start (GraphHost::CurrentRun inside its beforeSubmit or
//    ExecuteFrame's beforePrepare, or an external run) until the run is submitted.
//  - Readers see the host writes made before the submission. The memory is host-coherent, and queue submission makes
//    the writes available.
//  - The graph's state tracking ignores the block. It is not a graph resource, and it needs no declaration, barriers
//    or transitions.
//  - Shaders read a region as a ByteAddressBuffer through its view (Region::srvIndex) at its offset, or as a constant buffer
//    through ConstantView. A region is also valid as an indirect-argument buffer and as a copy source (Region::buffer).
//  - A run reference is valid until its lease retires. Never ask for the region of a run whose lease retired.
//  - Writes and the stable-run walks (ZeroStableRun, ResetStableRun, CopyStableRun) take no block's lock, because of the rule
//    above. A stable region, once made, never moves, so writes to other leases of the same block, and recorders locating regions
//    (At) on other threads, don't conflict with them. A block's lock is taken only to make a region. The walks take one global
//    lock each, so no block dies while they use it.
//  - Stable lease indices are below kMaxStableLeases (Runtime::kMaxSlots).
class LatchBlock {
public:
	using Region = FrameArena::Region;
	static constexpr uint32_t kMaxStableLeases = 4096;

	// What a stable run reads in a block that nothing wrote for its submission. See the class comment.
	enum class Unwritten : uint8_t {
		Zero,  // cleared before each submission of a published copy
		Keep,  // the last values written, until the host writes, clears or copies over them
	};

	// bytesPerRun is rounded up to 256, so every region is aligned for any use. Any thread: the block makes nothing until a
	// region is asked for. Needs a runtime (Runtime::Current).
	LatchBlock(std::string name, uint32_t bytesPerRun, Unwritten unwritten = Unwritten::Zero);
	static std::shared_ptr<LatchBlock> Create(std::string name, uint32_t bytesPerRun, Unwritten unwritten = Unwritten::Zero);
	~LatchBlock();
	LatchBlock(const LatchBlock&) = delete;
	LatchBlock& operator=(const LatchBlock&) = delete;

	const std::string& Name() const noexcept { return m_name; }
	uint32_t Stride() const noexcept { return m_stride; }
	Unwritten UnwrittenPolicy() const noexcept { return m_unwritten; }

	// The run's region, allocated on first use, for a recording to locate: its buffer, view and offset. Never write through its
	// pointer: the host's clears and copies would not see the write. A host-only run's region (MarkHostOnlyRun) has no buffer or
	// view, and asking for it here is logged, since no GPU work can read it.
	Region At(const RunRef& run) const;
	uint64_t Offset(const RunRef& run) const { return At(run).offset; }
	uint32_t SrvIndex(const RunRef& run) const { return At(run).srvIndex; }
	// The heap index of a constant buffer view that starts at `offset` (a multiple of ConstantViews::kAlignment) of the run's
	// region, for a shader's CBUFFER entry. The view belongs to the region's memory, so it stays valid as long as the region.
	uint32_t ConstantView(const RunRef& run, uint32_t offset = 0) const;
	// The run's region for the host to write. The whole region counts as written. ORG_LATCH_WRITE_CHECK checks it as a write.
	std::span<std::byte> Bytes(const RunRef& run) const { return Bytes(run, 0, m_stride); }
	// `size` bytes at `offset` of the run's region for the host to write; they count as written. Throws if they do not fit.
	std::span<std::byte> Bytes(const RunRef& run, uint32_t offset, uint32_t size) const;
	// Zeroes the run's region (a stable run's only as far as anything was written to it) and lets go of its owners.
	void Zero(const RunRef& run) const;
	// Copies bytes to the run's region at offset; throws if they do not fit. `owner`, when given, is kept while the GPU may read
	// these values (see the class comment). A stable run's earlier owner at the same offset is let go, owner or not.
	void Write(const RunRef& run, uint32_t offset, std::span<const std::byte> bytes, std::shared_ptr<const void> owner = nullptr) const;
	template<class T> void WriteValue(const RunRef& run, uint32_t offset, const T& value, std::shared_ptr<const void> owner = nullptr) const {
		Write(run, offset, std::as_bytes(std::span<const T, 1>(&value, 1)), std::move(owner));
	}
	// How many times the host cleared or copied over the stable run's region (ZeroStableRun, ResetStableRun, CopyStableRun, Zero).
	// A writer that skips bytes it wrote before (LatchRegionsHeld) writes them again when this changed. 0 for a leased run.
	uint64_t Clears(const RunRef& run) const;

	// A block with a buffer of its own and one region, which every run names: a client's own staging buffer, which the client keeps
	// from reuse while the GPU reads it (RecordingContext::Retain). Its region is zeroed when made. The host never clears it.
	static std::shared_ptr<LatchBlock> CreateDedicated(std::string name, uint32_t bytes);
	// A block from a registration that names how many regions it has (ORGModuleServices' LatchRegistration): 1 makes a dedicated
	// block, whose one region every run reads; any other count a frame arena block, whose regions follow the runs.
	static std::shared_ptr<LatchBlock> Create(std::string name, uint32_t bytes, uint32_t regions, Unwritten unwritten = Unwritten::Zero) {
		return regions == 1 ? CreateDedicated(std::move(name), bytes) : Create(std::move(name), bytes, unwritten);
	}
	bool Dedicated() const noexcept { return static_cast<bool>(m_buffer); }
	// Clears the pinned region of the stable run at lease index `lease` in every arena block, whatever its policy, and lets go of
	// their owners. For a staging run before a frame's values are gathered, and for a live epoch's kept copy before it is reused.
	// The GPU must be done with the lease's last run. A host-only run (MarkHostOnlyRun) whose regions hold no owners is cleared
	// lazily: the call costs the same however many blocks were written. Each region then reads as zeros, and is cleared when it is
	// next written.
	static void ZeroStableRun(uint32_t lease);
	// Clears the pinned region of the stable run at lease index `lease` in every arena block whose policy is Zero, and lets go of
	// their owners. Keep blocks are left as they are. A host calls it before each submission of a published copy, before the
	// submission's beforeSubmit writes the run. The GPU must be done with the lease's last run.
	static void ResetStableRun(uint32_t lease);
	// Makes the pinned regions of the stable run at lease index `to` a copy of those at `from`, in every arena block, whatever its
	// policy. The bytes written at `from` are copied, and the rest of `to` is cleared, so `to` reads exactly what was written for
	// `from`. `from`'s owners move to `to`: nothing may use `from` again until it is next cleared. For a host that gathers a run's
	// values in a staging run before it takes the run (GraphHost::EpochStagingRun): it runs inside the copy's beforeSubmit, after
	// the host's ResetStableRun. The GPU must be done with `to`'s last run.
	static void CopyStableRun(uint32_t from, uint32_t to);
	// The stable run at lease index `lease` is only ever written and read by the host (a staging run, GraphHost::EpochStagingRun): its
	// regions are plain cached host memory, not the arena's GPU-visible memory, so reading them back (CopyStableRun) is cheap. Such a
	// region has no buffer or view; nothing may record GPU work that reads it. Call before any region of the index is made.
	static void MarkHostOnlyRun(uint32_t lease);

	// Diagnostic, ORG_LATCH_WRITE_CHECK=1 (2 also ends the process at the first event). The host's test of a stable run's last
	// submission: it returns false, with the fence values in `detail`, while GPU work that read the lease's regions may still run.
	// Every host write into a stable run's GPU-visible regions (Write, Bytes, CopyStableRun's target, ZeroStableRun,
	// ResetStableRun) asks it, and an event is logged with the block, the region and the run. A host sets it once; an empty function
	// clears it.
	using StableRunProbe = std::function<bool(uint32_t lease, std::string& detail)>;
	static void SetStableRunProbe(StableRunProbe probe);
	static bool WriteCheckEnabled() noexcept;
	// Diagnostic, ORG_LATCH_OWNER_CHECK: 0 off, 1 logs the first events, 2 logs every distinct event with its stack, 3 also ends
	// the process at the first. Default 1 in builds without NDEBUG, else 0. A lease index has at most one writer at a time: the
	// thread that opened a write window on it (OpenWrites, WriteScope). Write, Bytes and Zero on an arena block, and the
	// stable-run walks, report a write from a thread that does not hold the lease's window.
	static int OwnerCheckLevel() noexcept;
	// Opens the calling thread's write window on lease index `lease`. Nests on one thread. Reports a window another thread holds,
	// and takes it over. No-op when the check is off.
	static void OpenWrites(uint32_t lease) noexcept;
	// Closes one level of the calling thread's window on `lease`.
	static void CloseWrites(uint32_t lease) noexcept;
	// A hand-off the caller orders (a render ownership change: the old owner is parked): the calling thread takes the window on
	// `lease` from whichever thread holds it, without a report. Its depth becomes 1.
	static void TransferWrites(uint32_t lease) noexcept;
	// A write window for one scope.
	class WriteScope {
	public:
		explicit WriteScope(uint32_t lease) noexcept : m_lease(lease) { OpenWrites(lease); }
		~WriteScope() { CloseWrites(m_lease); }
		WriteScope(const WriteScope&) = delete;
		WriteScope& operator=(const WriteScope&) = delete;

	private:
		uint32_t m_lease;
	};
	// Reports `what` on lease index `lease` from a thread that does not hold its window. A caller that hands out a run to write
	// (GraphHost::CurrentRun) asks it too. `block` names the block, or null.
	static void CheckOwner(uint32_t lease, const char* what, const char* block) noexcept;

	// Diagnostic. The written bytes of every arena block's stable regions, whose values hold until the region is next cleared. Host-only
	// regions (staging) are plain memory; others are GPU-visible and slow to read, and are visited only with all. Host's writing thread,
	// between runs. visit must not use the blocks.
	using RegionVisitor = std::function<void(const LatchBlock& block, uint32_t lease, std::span<const std::byte> bytes)>;
	static void VisitStableRuns(const RegionVisitor& visit, bool all = false);
	// Diagnostic. What one run holds in every arena block: a stable run's written bytes, a leased run's whole regions. On the run's
	// writing thread, while its window is open. It never waits: it returns false, having visited nothing, while another thread makes
	// or destroys a block. visit must not make or destroy blocks.
	using RunVisitor = std::function<void(const LatchBlock& block, std::span<const std::byte> bytes)>;
	static bool TryVisitRun(const RunRef& run, const RunVisitor& visit);
	// A dedicated block's buffer, its view and its bytes (null, 0 and empty for an arena block).
	const std::shared_ptr<Buffer>& Resource() const noexcept { return m_buffer; }
	uint32_t SrvIndex() const noexcept { return m_srvIndex; }
	std::span<std::byte> Bytes() const noexcept { return {m_mapped, m_mapped ? m_stride : 0u}; }

	struct DedicatedTag {};
	LatchBlock(DedicatedTag, std::string name, uint32_t bytes);

private:
	using Owners = std::vector<std::shared_ptr<const void>>;
	static constexpr uint32_t kStableChunk = 64;
	// What a write or a walk reads of a stable run's region. 32 bytes, so two share a cache line and a chunk's hot parts are packed
	// together. Besides `made`, only the lease's writer uses it.
	struct alignas(32) StableHot {
		std::byte* mapped = nullptr;  // the region's bytes, set when it is made
		uint32_t size = 0;
		// How many bytes from the region's start may be non-zero. Raised by Write, Bytes and CopyStableRun. Reset by the clears.
		uint32_t high = 0;
		// The block is on the lease's live list while this matches the lease's list stamp.
		uint32_t listed = 0;
		// The lease's clear stamp when the bytes were last cleared or written. Behind it, the entry reads as zeros.
		uint32_t cleared = 0;
		uint32_t clears = 0;  // Clears
		// Set once the region is made (under m_mutex). The region never changes after.
		std::atomic<bool> made{false};
		bool owned = false;  // owners is not empty
	};
	static_assert(sizeof(StableHot) == 32);
	// The rest of a stable run's entry: what only locating, the write check and owners use.
	struct StableCold {
		Region region;  // set when it is made, and never changed after
		std::vector<std::pair<uint32_t, std::shared_ptr<const void>>> owners;  // by the offset of the write that named them
	};
	// Stable entries of 64 lease indices. Chunks are made on first use and never move, so an entry is found without a lock.
	struct StableChunk {
		std::array<StableHot, kStableChunk> hot;
		std::array<StableCold, kStableChunk> cold;
	};
	// A stable run's entry: its chunk and its place there. Empty when the region was not made.
	struct StableEntry {
		StableChunk* chunk = nullptr;
		uint32_t index = 0;
		explicit operator bool() const noexcept { return chunk != nullptr; }
		StableHot& Hot() const noexcept { return chunk->hot[index]; }
		StableCold& Cold() const noexcept { return chunk->cold[index]; }
	};
	// A block on a stable lease's live list: the chunk that holds its entry there, and the block's slot in the registry of live
	// blocks. Valid while the slot keeps this generation.
	struct LiveRef {
		const LatchBlock* block = nullptr;
		StableChunk* chunk = nullptr;
		uint32_t slot = 0;
		uint32_t generation = 0;
	};
	// What the host knows of a stable lease index. Defined in LatchBlock.cpp.
	struct LeaseState;
	static LeaseState& Lease(uint32_t lease);
	// Under the registry's lock: whether the listed block is still the one alive in its slot.
	static bool Alive(const LiveRef& ref);

	std::string m_name;
	uint32_t m_stride = 0;
	Unwritten m_unwritten = Unwritten::Zero;
	std::shared_ptr<FrameArena> m_arena;
	// An arena block's slot in the registry of live blocks, and the slot's generation while the block holds it.
	uint32_t m_slot = 0;
	uint32_t m_slotGeneration = 0;
	// Taken to make a region and its chunk, which a writer and a recorder on another thread may do at once. Writes take no lock.
	mutable std::mutex m_mutex;
	// A leased run's region at a lease index. `state` holds the run's generation and a phase: empty, being made, or ready. A thread
	// that finds it ready for its run reads the region without a lock. Otherwise it claims the entry with a compare-and-swap, makes
	// the region and marks it ready. Threads that ask for the same run meanwhile wait for that. Late recording workers locate
	// regions this way while the render thread writes other runs.
	struct RunEntry {
		std::atomic<uint64_t> state{0};
		Region region;  // the run's while `state` says ready for its generation
	};
	using RunChunk = std::array<RunEntry, kStableChunk>;
	// By lease index, the leased run that last asked. Chunks are made on first use and never move.
	mutable std::array<std::atomic<RunChunk*>, kMaxStableLeases / kStableChunk> m_runChunks{};
	// The entry of lease index `lease`, its chunk made if needed. Any thread, no lock.
	RunEntry& RunSlot(uint32_t lease) const;
	// At's slow path for a leased run: waits for, or makes, the run's region. `state` is the entry's state as At read it.
	Region MakeRun(RunEntry& entry, const RunRef& run, uint64_t state) const;
	// Stable entries by lease index, pinned for the block's life.
	mutable std::array<std::atomic<StableChunk*>, kMaxStableLeases / kStableChunk> m_stableChunks{};
	// The stable run's entry at lease index `lease` if its region was made, else empty. Any thread, no lock.
	StableEntry FindStable(uint32_t lease) const noexcept;
	// The stable run's entry at lease index `lease`, its region made (zeroed) if needed. Takes m_mutex only to make it.
	StableEntry Stable(uint32_t lease) const;
	// Under m_mutex.
	StableEntry MakeStable(uint32_t lease) const;
	// Raises the stable entry's written mark to `end`, listing the block live at the lease. The lease's writer.
	void MarkWritten(const StableEntry& entry, LeaseState& state, uint32_t end) const;
	// Clears an entry of a host-only lease that a lazy ZeroStableRun left behind, before its first write. The lease's writer.
	void Refresh(const StableEntry& entry, uint32_t lease, const LeaseState& state, Owners& released) const;
	// Clears the stable entry's written bytes and moves its owners to `released`. The lease's writer.
	void ClearStable(const StableEntry& entry, uint32_t lease, const char* what, Owners& released) const;
	// ORG_LATCH_WRITE_CHECK: asks the probe before a host write into the stable run's region at lease (see SetStableRunProbe).
	void CheckStableWrite(uint32_t lease, const Region& region, uint32_t offset, uint32_t bytes, const char* what) const;
	// A dedicated block's buffer.
	uint32_t m_srvIndex = 0;
	std::shared_ptr<Buffer> m_buffer;
	std::unique_ptr<ConstantViews> m_constants;  // of m_buffer, so it goes first
	std::byte* m_mapped = nullptr;
};

} // namespace org
