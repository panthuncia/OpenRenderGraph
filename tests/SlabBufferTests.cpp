// The slab buffer's bookkeeping against a device made up here (no GPU): random requests against a model, memory taken away only after every
// queue has passed, heaps that can't be made, and heaps that never serve two buffers.
#include "Resources/Buffers/SlabBuffer.h"
#include "Resources/OutOfMemory.h"
#include "TestSupport.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <thread>

using namespace org;

namespace {

constexpr uint32_t kSlabBytes = 4u << 20;

// Every heap alive, by number, with what it may hold. Shared by all buffers of a test, as a device is.
struct Heaps {
	std::mutex mutex;
	std::map<uint64_t, SlabUse> alive;
	uint64_t next = 0;
	std::atomic<bool> atWork{ false };
};

// Calls back only when the test says the queues have passed.
class FakeMemory final : public SlabMemory {
public:
	FakeMemory(Heaps& heaps, SlabUse use, uint32_t slabs, bool onDemand = true) : m_heaps(heaps), m_use(use), m_onDemand(onDemand), m_mapped(slabs) {}
	~FakeMemory() override {
		std::scoped_lock lock(m_heaps.mutex);
		for (const auto heap : m_mapped)
			if (heap) m_heaps.alive.erase(heap);
	}

	Given Give(SlabRun run) override {
		ENSURE(!m_heaps.atWork.exchange(true));  // one run at a time, whichever buffer it is for
		if (hold) std::this_thread::sleep_for(std::chrono::milliseconds(20));
		std::scoped_lock lock(m_mutex, m_heaps.mutex);
		if (refuseNext.exchange(false)) {
			m_heaps.atWork = false;
			throw OutOfMemory("no heap", run.count * kSlabBytes);
		}
		const bool ok = failNext == 0 || --failNext != 0;
		for (uint32_t slab = run.first; ok && slab < run.first + run.count; ++slab) {
			ENSURE(m_mapped[slab] == 0);  // a slab gets one heap
			m_mapped[slab] = ++m_heaps.next;
			ENSURE(m_heaps.alive.emplace(m_mapped[slab], m_use).second);
		}
		m_heaps.atWork = false;
		if (ok)
			for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) m_unsettled.insert(slab);
		return { ok, 0.5 };
	}
	bool Settle() override {
		std::scoped_lock lock(m_mutex);
		if (!m_unsettled.empty()) ++settles;
		m_unsettled.clear();
		return true;
	}
	void Take(SlabRun run) override {
		std::scoped_lock lock(m_mutex, m_heaps.mutex);
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) {
			ENSURE(m_mapped[slab] != 0);
			ENSURE(m_passed.erase(slab) == 1);  // never before every queue has passed
			ENSURE(m_heaps.alive.at(m_mapped[slab]) == m_use);
			m_heaps.alive.erase(std::exchange(m_mapped[slab], 0));
		}
	}
	void AfterEveryQueue(std::function<void()> then) override {
		std::scoped_lock lock(m_mutex);
		m_waiting.push_back(std::move(then));
	}
	const std::shared_ptr<Buffer>& Resource() const override { return m_resource; }
	bool OnDemand() const override { return m_onDemand; }

	// The queues pass what was released first.
	void Pass(SlabRun run) {
		std::function<void()> then;
		{
			std::scoped_lock lock(m_mutex);
			ENSURE(!m_waiting.empty());
			then = std::move(m_waiting.front());
			m_waiting.erase(m_waiting.begin());
			for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) m_passed.insert(slab);
		}
		then();
	}
	bool Mapped(uint32_t slab) {
		std::scoped_lock lock(m_mutex);
		return m_mapped[slab] != 0 && !m_unsettled.contains(slab);
	}

	std::atomic<uint32_t> failNext{ 0 };  // n: the n-th run from now gets no heap
	std::atomic<bool> refuseNext{ false };    // the next run is refused its memory
	std::atomic<bool> hold{ false };      // the worker is slow
	std::atomic<uint32_t> settles{ 0 };   // waits for mappings

private:
	Heaps& m_heaps;
	const SlabUse m_use;
	const bool m_onDemand;
	std::mutex m_mutex;
	std::vector<uint64_t> m_mapped;
	std::set<uint32_t> m_passed, m_unsettled;
	std::vector<std::function<void()>> m_waiting;
	std::shared_ptr<Buffer> m_resource;
};

SlabBufferDesc Desc(uint32_t slabs, SlabUse use = SlabUse::Buffer) { return { .name = "test", .limitBytes = uint64_t{ slabs } * kSlabBytes, .slabBytes = kSlabBytes, .use = use }; }

template <class Done>
bool WaitFor(Done done) {
	const test::Deadline deadline;
	while (!done()) {
		if (deadline.Passed()) return false;
		std::this_thread::yield();
	}
	return true;
}

bool Settled(const SlabBuffer& buffer) { return WaitFor([&] { return buffer.Figures().mappingBytes == 0; }); }

int RandomAgainstModel(uint32_t seed) {
	std::mt19937 random(seed);
	Heaps heaps;
	constexpr uint32_t kSlabs = 24;
	// Two buffers of different use on one device and one worker.
	struct Side {
		std::shared_ptr<FakeMemory> memory;
		std::unique_ptr<SlabBuffer> buffer;
		std::vector<char> model = std::vector<char>(kSlabs, 'a');  // mapped, retiring, anything else
		std::vector<SlabRun> ready, retiring;
	};
	Side sides[2];
	for (uint32_t i = 0; i < 2; ++i) {
		const SlabUse use = i ? SlabUse::AccelerationStructure : SlabUse::Buffer;
		sides[i].memory = std::make_shared<FakeMemory>(heaps, use, kSlabs);
		sides[i].buffer = std::make_unique<SlabBuffer>(Desc(kSlabs, use), sides[i].memory);
	}
	const auto fill = [](Side& side, SlabRun run, char from, char to) {
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) {
			ENSURE(from ? side.model[slab] == from : side.model[slab] != 'm');
			side.model[slab] = to;
		}
	};
	for (uint32_t step = 0; step < 4000; ++step) {
		Side& side = sides[random() % 2];
		// Sometimes ahead of the worker, sometimes not.
		if (random() % 4 == 0) CHECK(Settled(*side.buffer));
		for (const auto run : side.buffer->TakeReady()) {
			fill(side, run, 0, 'm');
			side.ready.push_back(run);
		}
		(void)side.buffer->TakeFailed();
		switch (random() % 4) {
		case 0:
		case 1: {
			const uint32_t want = 1 + random() % 3;
			if (random() % 8 == 0) side.memory->failNext = 1;
			if (const auto run = side.buffer->Acquire(want, { .every = random() % 2 ? want : 1, .atTheEnd = random() % 2 == 0 })) {
				CHECK(run->count == want && run->first + want <= kSlabs);
				fill(side, *run, 0, 'c');
			}
			break;
		}
		case 2: {
			if (side.ready.empty()) break;
			const size_t pick = random() % side.ready.size();
			SlabRun run = side.ready[pick];
			side.ready.erase(side.ready.begin() + pick);
			// Sometimes only the front of a run.
			if (run.count > 1 && random() % 2) {
				side.ready.push_back({ run.first + 1, run.count - 1 });
				run.count = 1;
			}
			fill(side, run, 'm', 'r');
			side.buffer->Release(run);
			side.retiring.push_back(run);
			break;
		}
		default: {
			if (side.retiring.empty()) break;
			const SlabRun run = side.retiring.front();
			for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) CHECK(side.memory->Mapped(slab));
			side.retiring.erase(side.retiring.begin());
			side.memory->Pass(run);
			break;
		}
		}
		for (uint32_t slab = 0; slab < kSlabs; ++slab)
			if (side.model[slab] == 'm') CHECK(side.memory->Mapped(slab));
	}
	for (Side& side : sides) {
		while (!side.retiring.empty()) {
			const SlabRun run = side.retiring.front();
			side.retiring.erase(side.retiring.begin());
			side.memory->Pass(run);
		}
		CHECK(Settled(*side.buffer));
		CHECK(WaitFor([&] { return side.buffer->Figures().retiringBytes == 0; }));
		const auto figures = side.buffer->Figures();
		for (const auto run : side.buffer->TakeReady()) side.ready.push_back(run);
		uint64_t held = 0;
		for (const auto run : side.ready) held += run.count;
		CHECK(figures.mappedBytes == held * kSlabBytes);
		CHECK(figures.mappedSlabs - figures.releasedSlabs == held);
		CHECK(figures.failedSlabs != 0 && figures.releasedSlabs > 50);
	}
	uint64_t held = 0;
	for (Side& side : sides) {
		held += side.buffer->Figures().mappedBytes / kSlabBytes;
	}
	CHECK(heaps.alive.size() == held);
	for (Side& side : sides) {
		side.buffer.reset();
		side.memory.reset();
	}
	CHECK(heaps.alive.empty());
	return 0;
}

int MemoryWaitsForTheQueues() {
	Heaps heaps;
	auto memory = std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 2);
	SlabBuffer buffer(Desc(2), memory);
	const auto run = buffer.Acquire(2);
	CHECK(run && *run == SlabRun{ 0, 2 });
	CHECK(!buffer.Acquire());
	CHECK(Settled(buffer) && buffer.TakeReady().size() == 1);
	buffer.Release(*run);
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	CHECK(memory->Mapped(0) && memory->Mapped(1));
	CHECK(!buffer.Acquire());  // still held
	CHECK(buffer.Figures().retiringBytes == 2ull * kSlabBytes);
	memory->Pass(*run);
	CHECK(WaitFor([&] { return buffer.Figures().retiringBytes == 0; }));
	CHECK(!memory->Mapped(0) && heaps.alive.empty());
	const auto again = buffer.Acquire();
	CHECK(again && again->first == 0);
	bool thrown = false;
	try { buffer.Release({ 1, 1 }); } catch (const std::logic_error&) { thrown = true; }
	CHECK(thrown);
	return 0;
}

// Runs come from either end, and what Fits says is what Acquire finds.
int BothEnds() {
	Heaps heaps;
	SlabBuffer buffer(Desc(8), std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 8));
	const auto at = [&](uint32_t slabs, bool atTheEnd) { const auto run = buffer.Acquire(slabs, { .atTheEnd = atTheEnd }); return run && run->count == slabs ? static_cast<int>(run->first) : -1; };
	CHECK(buffer.Fits(8) && !buffer.Fits(9));
	CHECK(at(2, false) == 0 && at(1, true) == 7 && at(2, true) == 5);
	CHECK(buffer.Fits(3) && !buffer.Fits(4) && at(4, false) == -1 && at(4, true) == -1);
	CHECK(buffer.Fits(2, { .every = 2 }) && !buffer.Fits(3, { .every = 4 }) && !buffer.Fits(3, { .every = 4, .atTheEnd = true }));
	CHECK(at(3, true) == 2 && !buffer.Fits(1) && at(1, false) == -1);
	CHECK(Settled(buffer));
	return 0;
}

int FailedHeap() {
	Heaps heaps;
	auto memory = std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 4);
	SlabBuffer buffer(Desc(4), memory);
	memory->failNext = 1;
	CHECK(buffer.Acquire(2).has_value() && Settled(buffer));
	CHECK(buffer.TakeReady().empty());
	const auto failed = buffer.TakeFailed();
	CHECK(failed.size() == 1 && failed[0] == SlabRun{ 0, 2 });
	CHECK(buffer.Figures().failedSlabs == 2 && buffer.Figures().mappedBytes == 0);
	const auto run = buffer.Acquire(2);
	CHECK(run && run->first == 0 && Settled(buffer) && buffer.TakeReady().size() == 1);
	return 0;
}

// The device refuses a heap: the owner is told as of any failure, the figures say how much was refused, and the worker goes on.
int RefusedHeap() {
	Heaps heaps;
	auto memory = std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 4);
	SlabBuffer buffer(Desc(4), memory);
	memory->refuseNext = true;
	CHECK(buffer.Acquire(2).has_value() && Settled(buffer));
	CHECK(buffer.TakeReady().empty());
	const auto failed = buffer.TakeFailed();
	CHECK(failed.size() == 1 && failed[0] == SlabRun{ 0, 2 });
	CHECK(buffer.Figures().failedSlabs == 2 && buffer.Figures().refusedBytes == 2 * uint64_t{ kSlabBytes });
	memory->failNext = 1;  // another failure is no refusal
	CHECK(buffer.Acquire().has_value() && Settled(buffer) && buffer.TakeFailed().size() == 1);
	CHECK(buffer.Figures().failedSlabs == 3 && buffer.Figures().refusedBytes == 2 * uint64_t{ kSlabBytes });
	CHECK(buffer.Acquire(4).has_value() && Settled(buffer) && buffer.TakeReady().size() == 1);
	return 0;
}

// Runs asked for while the worker is busy wait for the mapping queue together.
int RunsShareTheWait() {
	Heaps heaps;
	auto memory = std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 12);
	SlabBuffer buffer(Desc(12), memory);
	memory->hold = true;
	for (uint32_t i = 0; i < 12; ++i) CHECK(buffer.Acquire().has_value());
	CHECK(Settled(buffer) && buffer.TakeReady().size() == 12);
	CHECK(memory->settles <= 2);  // the first may have been under way alone
	return 0;
}

// A slab buffer goes while work of it is queued, at work, and waiting for the queues.
int GoneWithWorkLeft() {
	Heaps heaps;
	auto memory = std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 8);
	SlabRun released{};
	{
		SlabBuffer buffer(Desc(8), memory);
		released = *buffer.Acquire();
		CHECK(Settled(buffer) && buffer.TakeReady().size() == 1);
		buffer.Release(released);
		memory->hold = true;
		for (int i = 0; i < 6; ++i) CHECK(buffer.Acquire().has_value());
	}
	memory->Pass(released);
	memory.reset();
	CHECK(WaitFor([&] { std::scoped_lock lock(heaps.mutex); return heaps.alive.empty(); }));
	return 0;
}

int BadSizes() {
	Heaps heaps;
	const auto refused = [&](uint64_t limit, uint32_t slab) {
		try {
			SlabBuffer buffer({ .name = "bad", .limitBytes = limit, .slabBytes = slab }, std::make_shared<FakeMemory>(heaps, SlabUse::Buffer, 1));
		} catch (const std::invalid_argument&) {
			return true;
		}
		return false;
	};
	CHECK(refused(0, 65536) && refused(65536, 0) && refused(65536 * 3, 65536 * 2) && refused(100000, 50000));
	return 0;
}

} // namespace

int main() {
	for (uint32_t seed = 1; seed <= 12; ++seed)
		if (const int line = RandomAgainstModel(seed)) return line;
	if (const int line = MemoryWaitsForTheQueues()) return line;
	if (const int line = BothEnds()) return line;
	if (const int line = FailedHeap()) return line;
	if (const int line = RefusedHeap()) return line;
	if (const int line = GoneWithWorkLeft()) return line;
	if (const int line = BadSizes()) return line;
	return 0;
}
