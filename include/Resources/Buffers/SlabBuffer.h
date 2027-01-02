#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <rhi.h>

namespace org {

class Buffer;

// Slabs in a row, by their number in the buffer.
struct SlabRun {
	uint32_t first = 0;
	uint32_t count = 0;
	bool operator==(const SlabRun&) const = default;
};

// Where Acquire puts a run. An owner with runs of two lengths takes the short ones from the end, and starts the long ones at multiples of their
// length: then no more places for long ones are lost than have a short one in them.
struct SlabPlace {
	uint32_t every = 1;     // the run starts at a multiple of that
	bool atTheEnd = false;  // the highest place with room, not the lowest
};

// What the memory is for. Memory with acceleration structures in it must not be in another buffer at the same time. Each slab buffer
// makes heaps of its own and shares them with nobody, so this can't happen between two of them.
enum class SlabUse : uint8_t { Buffer, AccelerationStructure };

struct SlabBufferDesc {
	std::string name;
	// The size of the address range. It takes no video memory by itself.
	uint64_t limitBytes = 0;
	// A multiple of 64 KiB. Each run gets a heap of its own, so what it gives back is free at once.
	uint32_t slabBytes = 0;
	SlabUse use = SlabUse::Buffer;
	bool unorderedAccess = true;
	std::optional<rhi::ResidencyPriority> residencyPriority;
};

struct SlabFigures {
	uint64_t limitBytes = 0;
	uint64_t mappedBytes = 0;    // ready for the owner
	uint64_t mappingBytes = 0;   // asked for, on its way
	uint64_t retiringBytes = 0;  // released, still holding memory
	uint64_t mappedSlabs = 0;    // since the start
	uint64_t releasedSlabs = 0;  // since the start
	uint64_t failedSlabs = 0;    // since the start
	uint64_t refusedBytes = 0;   // since the start, what failed because the device was out of memory
	// The worker's time for the slabs mapped since the start.
	double heapMs = 0.0;
	double mapMs = 0.0;          // waiting for the mappings, which runs asked for together share
	double longestMs = 0.0;      // one batch of runs, from the first heap to the reached fence
	// From Acquire to memory the owner can use, the longest so far.
	double longestWaitMs = 0.0;
	// False where the device has no reserved buffers. Then the whole limit has memory from the start.
	bool onDemand = true;
};

// What a slab buffer needs from the device. A test brings its own.
class SlabMemory {
public:
	struct Given {
		bool ok = false;
		double heapMs = 0.0;
	};
	virtual ~SlabMemory() = default;
	// Worker thread. Gives the run a heap and asks for the mapping. Nobody may use the memory before Settle. On failure no slab of the
	// run has any. Throws OutOfMemory when that is because the device refused the memory.
	virtual Given Give(SlabRun run) = 0;
	// Worker thread, once no queue uses the slabs. Asks for the memory to be taken away.
	virtual void Take(SlabRun run) = 0;
	// Worker thread. Returns once every queue sees what Give and Take asked for; the heaps taken away are free then. False: nobody
	// knows whether they do.
	virtual bool Settle() { return true; }
	// Any thread. Calls back once every queue is past the work submitted so far, on any thread.
	virtual void AfterEveryQueue(std::function<void()> then) = 0;
	virtual const std::shared_ptr<Buffer>& Resource() const = 0;
	virtual bool OnDemand() const = 0;
};

/**
 * @brief A buffer with a fixed address range whose memory comes and goes in slabs.
 *
 * The buffer has one address and one set of descriptors for its whole life, and is an ordinary graph resource. Addresses inside it stay
 * valid while its slabs come and go. So data on the GPU may keep them. A slab's life:
 *
 *   absent -> Acquire -> mapping -> TakeReady -> the owner uses it -> Release -> retiring -> absent
 *
 * Heaps are made, mapped and freed on a worker thread that all slab buffers share. Runs that wait for it together share the wait for
 * the queue that maps them. No call waits for the worker.
 *
 * The owner must not touch a slab before TakeReady names it. It must stop all new use before Release. Work submitted before
 * Release may still read the slab.
 *
 * It knows nothing of what is in a slab. SlabDrain (ORGModuleServices) decides which slabs to ask for and which to empty.
 *
 * Except for Figures, one thread at a time calls it.
 */
class SlabBuffer {
public:
	// Needs the device. A device without reserved buffers gets an ordinary buffer of the whole limit. Every call still works then, but gives
	// no memory back.
	explicit SlabBuffer(const SlabBufferDesc& desc);
	SlabBuffer(const SlabBufferDesc& desc, std::shared_ptr<SlabMemory> memory);
	// Waits for the run the worker is at, if it is one of this buffer. The buffer and its heaps go once the GPU is done with them.
	~SlabBuffer();
	SlabBuffer(const SlabBuffer&) = delete;
	SlabBuffer& operator=(const SlabBuffer&) = delete;

	uint32_t SlabCount() const noexcept { return m_slabCount; }
	uint32_t SlabBytes() const noexcept { return m_slabBytes; }

	// Asks for memory for that many slabs in a row. Nothing without room.
	std::optional<SlabRun> Acquire(uint32_t slabs = 1, SlabPlace place = {});
	// Whether Acquire would find room.
	bool Fits(uint32_t slabs, SlabPlace place = {}) const;
	// Gives slabs back, a whole run or a part of one, whose memory is free when the rest has gone too. They must have been ready.
	void Release(SlabRun run);
	// The runs that got their memory since the last call, as they were acquired.
	std::vector<SlabRun> TakeReady();
	// The runs that got no memory since the last call. From now on they are absent again.
	std::vector<SlabRun> TakeFailed();

	const std::shared_ptr<Buffer>& Resource() const noexcept { return m_memory->Resource(); }
	// Any thread.
	SlabFigures Figures() const;

	struct State;

private:
	class Worker;
	std::optional<uint32_t> Room(uint32_t slabs, SlabPlace place) const; // under the state's lock
	uint32_t m_slabCount = 0;
	uint32_t m_slabBytes = 0;
	std::shared_ptr<SlabMemory> m_memory;
	std::shared_ptr<Worker> m_worker;
	std::shared_ptr<State> m_state;
};

} // namespace org
