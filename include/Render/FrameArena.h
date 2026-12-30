#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <rhi.h>

#include "Render/ConstantViews.h"
#include "Render/RunRef.h"
#include "Render/Runtime/SubmissionFrontier.h"

namespace org {

class Buffer;
namespace runtime { class Deleter; }

// The memory every LatchBlock region lives in: one arena per runtime (Runtime::Arena), host-visible and persistently
// mapped. Shaders read it as a ByteAddressBuffer or, at kAlignment offsets, as a constant buffer (Region::ConstantView). It is also
// valid as an indirect-argument buffer and a copy source.
//
// The arena is made of chunks. A chunk never moves and has one shader resource view, so a region's {view, offset} stays
// valid for its whole life. The arena grows by a chunk when the runs in flight need more, and frees chunks that stayed
// empty for a while (Trim).
//
// Two kinds of regions:
// - A leased run's region (RunRef::Leased) is bump-allocated from the current chunk. It is freed when the host retires
//   the run's lease (ReleaseRun), after the GPU is done with the run. So the arena holds what the runs in flight wrote.
// - A pinned region is kept until its owner frees it. Published copies and runs outside a lease use these
//   (RunRef::Stable), because their recordings are submitted again. Pinned regions live in chunks of their own, so they
//   never hold a run's chunk. A freed pinned region is reused only once the GPU reached the point it was freed at.
// - An oversize region (AcquireOversize) has a chunk of its own, of kChunkBytes or more: a client's staging data, such as
//   vertices or texture rows, which may be larger than a chunk. It starts at the chunk's first byte. It is freed as a
//   pinned region is, when its last holder lets it go, and its chunk is then reused for the next one that fits. Its chunk
//   is in the arena's memory or in host memory (OversizeMemory).
//
// A new chunk is new memory, and the GPU can read new memory only in work submitted after it was made. A batch already
// submitted, waiting on a semaphore the CPU signals later, must not read a region made after its submission: the driver
// maps the memory for later submissions only, and that batch faults. Acquire such a batch's regions before submitting it.
//
// Every region but an oversize one is zeroed when it is allocated. Any thread.
class FrameArena : public std::enable_shared_from_this<FrameArena> {
public:
	static constexpr uint32_t kAlignment = 256;
	static constexpr uint32_t kChunkBytes = 256u * 1024u;
	// Oversize chunks up to this size are a power of two, so close sizes share them. Larger ones round up to kLargeStep.
	static constexpr uint32_t kLargeOversizeBytes = 4u * 1024u * 1024u;
	static constexpr uint32_t kLargeStep = 1024u * 1024u;
	// Oversize chunks of this size and more have a memory allocation of their own (MemoryGroup::MappedLarge): they come in bursts
	// during a load, and in shared blocks the long-lived small chunks made meanwhile would keep the blocks after them.
	static constexpr uint32_t kOwnMemoryBytes = 4u * 1024u * 1024u;

	// The smallest GPU upload heap that DeviceUploadHeap uses. Without resizable BAR a device's host-visible video memory is a
	// BAR window of 256 MB or less. Vulkan still reports it as a GPU upload heap, but the arena alone outgrows it during a load.
	static constexpr uint64_t kMinDeviceUploadHeapBytes = 1024ull * 1024ull * 1024ull;
	// The memory for buffers the host writes and the GPU reads every frame: GPUUpload (device-local) when the device's GPU
	// upload heap is at least kMinDeviceUploadHeapBytes, else Upload (host memory). The arena, latch blocks and CS's engine
	// buffer ring all use it. Decided once.
	static rhi::HeapType DeviceUploadHeap();

	// Where an oversize region's chunk lives.
	// - Arena: the arena's memory, device-local host-visible where the device has it. The GPU reads it at video memory speed, and
	//   the CPU writes it over the bus.
	// - Host: host memory. The CPU writes it at memory speed, the GPU reads it over the bus, and it takes no video memory.
	enum class OversizeMemory : uint8_t { Arena, Host };

	struct Region {
		Buffer* buffer = nullptr;  // the chunk, alive while the region is
		uint32_t srvIndex = 0;     // the chunk's ByteAddressBuffer view
		uint64_t offset = 0;       // the region's first byte in the chunk
		std::byte* mapped = nullptr;
		uint32_t size = 0;
		ConstantViews* constants = nullptr;  // the chunk's constant buffer views
		explicit operator bool() const noexcept { return mapped != nullptr; }
		// The heap index of a constant buffer view that starts `at` bytes into the region (ConstantViews::At).
		uint32_t ConstantView(uint32_t at) const { return constants->At(offset + at); }
	};

	struct Stats {
		uint64_t chunks = 0, chunkBytes = 0;    // every chunk, for runs and pinned
		uint64_t pinnedChunks = 0;
		uint64_t oversizeChunks = 0;
		uint64_t liveBytes = 0, peakLiveBytes = 0;  // bytes in live regions now, and the most since the last TakeStats
		uint64_t pinnedBytes = 0;               // of liveBytes, in pinned regions
		uint64_t liveRegions = 0;
		uint64_t runs = 0;                      // leased runs holding regions now
		uint64_t trimmed = 0;                   // chunks freed since the last TakeStats
	};

	FrameArena();
	~FrameArena();
	FrameArena(const FrameArena&) = delete;
	FrameArena& operator=(const FrameArena&) = delete;

	// How a freed pinned region waits for the GPU: the frontier at the free, and how to test it. Without one, a freed
	// region is reused at once (a runtime shutting down). A region freed while an assignment scope is open takes its
	// frontier at the first later retire after every scope open at the free has closed (runtime::AssignmentGate).
	// The owners of ReleaseAfterGpu go on the deleter's thread, or, without one, on the thread that retires them.
	void SetFrontier(std::function<runtime::SubmissionFrontier()> frontier, runtime::PointReached reached,
		runtime::AssignmentGate gate = {}, std::shared_ptr<runtime::Deleter> deleter = {});

	// A zeroed region of `bytes` (rounded up to kAlignment) for the run. A leased run's is freed with its lease
	// (ReleaseRun). A stable run's is pinned: the caller frees it with FreePinned.
	Region Allocate(const RunRef& run, uint32_t bytes);
	Region AllocatePinned(uint32_t bytes);
	// The region is reused once the GPU reached what was submitted until now.
	void FreePinned(const Region& region);
	// Keeps `owner` until the leased run's lease retires (ReleaseRun), for memory the run's latch values name. A stable run never
	// retires, so it is refused (std::invalid_argument): its holder keeps the owner itself and lets it go through ReleaseAfterGpu.
	void HoldForRun(const RunRef& run, std::shared_ptr<const void> owner);
	// Lets `owner` go once the GPU reached what was submitted until now, as FreePinned does for a region. A driver free can block, so
	// it goes on the runtime's deleter thread.
	void ReleaseAfterGpu(std::shared_ptr<const void> owner);
	// An oversize region of at least `bytes`, in a chunk of its own in `memory`: the smallest empty oversize chunk there that
	// holds it and is at most twice the size a new one would be, else a new one (kChunkBytes or the next power of two, past
	// kLargeOversizeBytes the next kLargeStep). Its offset
	// is 0, so the chunk's view reads it from its start. It is not zeroed. The last holder frees it, through FreePinned, so the
	// holder must be what the GPU work that reads it retains (RecordingContext::Retain). Throws when it cannot be made. The arena
	// must be owned by a shared_ptr.
	std::shared_ptr<const Region> AcquireOversize(uint64_t bytes, OversizeMemory memory = OversizeMemory::Arena);
	// The host retired the run's lease: its regions are free.
	void ReleaseRun(uint32_t lease, uint32_t generation);
	// Whether the run's lease retired: a region asked for it now would be memory the arena hands to other runs. A stable run
	// never retires. Any thread, without the arena's lock.
	bool Retired(const RunRef& run) const noexcept;

	// Makes empty oversize chunks ahead of a client's next, larger region size, so the thread that later takes them does not make
	// them: chunks for regions of `bytes` in `memory`, as many as the arena has chunks there for regions of `likeBytes` (the count
	// the client's current size needed). It runs the driver allocations on the calling thread, without the arena's lock. Its chunks,
	// and empty ones of that size already there, stay until a region takes them or the next Prewarm names another size: Trim
	// leaves them alone. One call at a time; a call while another runs does nothing. Returns how many chunks it made. Any thread.
	uint32_t Prewarm(uint64_t bytes, uint64_t likeBytes, OversizeMemory memory = OversizeMemory::Arena);
	// Makes empty oversize chunks for regions of `bytes` in `memory` until `count` empty ones are there, for a client that takes
	// several regions of one size and is about to take more. It reserves nothing: Trim treats the chunks as any empty chunk. It runs
	// the driver allocations on the calling thread, without the arena's lock. Shares Prewarm's one-call-at-a-time rule. Returns how
	// many chunks it made. Any thread.
	uint32_t PrewarmEmpty(uint64_t bytes, uint32_t count, OversizeMemory memory = OversizeMemory::Arena);

	// Frees empty chunks past what the arena keeps: per kind, one spare and empty bytes up to what the kind has in use (or a small
	// floor), the most recently used first. The host calls it once a frame.
	void Trim();

	Stats TakeStats();

private:
	struct Chunk;
	struct RunRegions {
		uint32_t generation = 0;
		std::vector<std::pair<Chunk*, uint32_t>> regions;  // the chunk and the region's size
		std::vector<std::shared_ptr<const void>> owners;   // HoldForRun's, let go with the regions
	};
	struct PendingFree {
		Chunk* chunk = nullptr;  // null for an owner alone (ReleaseAfterGpu)
		uint32_t size = 0;
		runtime::SubmissionFrontier frontier;
		bool open = false;  // freed while an assignment scope was open: frontier is not taken yet
		uint64_t mark = 0;  // the gate's mark at the free, for an open one
		std::shared_ptr<const void> owner;
	};
	using Owners = std::vector<std::shared_ptr<const void>>;

	enum class Kind : uint8_t { Run, Pinned, Oversize };
	// A new chunk, not in the arena yet. Takes no lock. number names it.
	std::unique_ptr<Chunk> MakeChunk(uint32_t bytes, Kind kind, OversizeMemory memory, size_t number);
	Chunk* AddChunkLocked(std::unique_ptr<Chunk> chunk);
	Chunk* MakeChunkLocked(uint32_t bytes, Kind kind, OversizeMemory memory = OversizeMemory::Arena);
	Region TakeLocked(bool pinned, uint32_t bytes, Chunk** taken = nullptr);
	void FreeLocked(Chunk& chunk, uint32_t size);
	void ReleaseRunLocked(RunRegions& run);
	void RetirePendingLocked(bool all);

	mutable std::mutex m_mutex;
	std::vector<std::unique_ptr<Chunk>> m_chunks;
	Chunk* m_current = nullptr;        // where leased runs bump-allocate
	Chunk* m_currentPinned = nullptr;  // where pinned regions bump-allocate
	std::vector<RunRegions> m_runs;    // by lease index
	// By lease index: the newest generation whose run retired (ReleaseRun). Generations only grow, so a run at or below it is over.
	static constexpr uint32_t kRetiredSlots = 4096;
	std::unique_ptr<std::atomic<uint32_t>[]> m_retired = std::make_unique<std::atomic<uint32_t>[]>(kRetiredSlots);
	std::vector<PendingFree> m_pending;
	// Owners let go under m_mutex. The caller destroys them after it unlocks: an owner's last reference may free an oversize
	// region (FreePinned), which takes the lock again.
	Owners m_dropped;
	std::function<runtime::SubmissionFrontier()> m_frontier;
	runtime::PointReached m_reached;
	runtime::AssignmentGate m_gate;
	std::shared_ptr<runtime::Deleter> m_deleter;
	Stats m_stats{};
	uint64_t m_takes = 0;  // counts regions put into chunks, for Chunk::lastTaken
	std::atomic<bool> m_prewarming{false};  // a Prewarm runs
};

} // namespace org
