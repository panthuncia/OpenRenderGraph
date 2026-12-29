#include "Resources/Buffers/SlabBuffer.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace org {

namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::duration time) { return std::chrono::duration<double, std::milli>(time).count(); }

// Failed: got no memory. Not given out again until the owner has been told, so a slab names one request at a time.
enum class Slab : uint8_t { Absent, Mapping, Mapped, Retiring, Failed };

} // namespace

struct SlabBuffer::State {
	mutable std::mutex mutex;
	std::condition_variable idle;
	std::vector<Slab> slabs;
	std::vector<SlabRun> ready, failed;
	SlabFigures figures;
	uint64_t slabBytes = 0;
	bool working = false;  // the worker is at one of its runs
	bool closed = false;   // the slab buffer is gone: queued work does nothing

	void Set(SlabRun run, Slab to) {
		const uint64_t bytes = run.count * slabBytes;
		const auto held = [&](Slab state) -> uint64_t* {
			switch (state) {
			case Slab::Mapping: return &figures.mappingBytes;
			case Slab::Mapped: return &figures.mappedBytes;
			case Slab::Retiring: return &figures.retiringBytes;
			default: return nullptr;
			}
		};
		if (auto* from = held(slabs[run.first])) *from -= bytes;
		if (auto* now = held(to)) *now += bytes;
		std::fill_n(slabs.begin() + run.first, run.count, to);
	}
	bool All(SlabRun run, Slab state) const {
		if (!run.count || run.first >= slabs.size() || run.count > slabs.size() - run.first) return false;
		return std::all_of(slabs.begin() + run.first, slabs.begin() + run.first + run.count, [&](Slab slab) { return slab == state; });
	}
};

// One thread for all slab buffers of the process. It ends with the last of them.
class SlabBuffer::Worker {
public:
	static std::shared_ptr<Worker> Shared() {
		static std::mutex mutex;
		static std::weak_ptr<Worker> shared;
		std::scoped_lock lock(mutex);
		auto worker = shared.lock();
		if (!worker) shared = worker = std::make_shared<Worker>();
		return worker;
	}
	Worker() : m_thread([this](std::stop_token stop) { Run(stop); }) {}

	// Runs the job for a slab buffer, unless that one is gone by then.
	void Post(std::shared_ptr<State> state, std::function<void()> job) {
		{
			std::scoped_lock lock(m_mutex);
			m_jobs.push_back({ std::move(state), std::move(job) });
		}
		m_wake.notify_one();
	}

private:
	struct Job {
		std::shared_ptr<State> state;
		std::function<void()> run;
	};

	void Run(std::stop_token stop) {
		for (;;) {
			Job job;
			{
				std::unique_lock lock(m_mutex);
				if (!m_wake.wait(lock, stop, [&] { return !m_jobs.empty(); })) return;
				job = std::move(m_jobs.front());
				m_jobs.pop_front();
			}
			{
				std::scoped_lock lock(job.state->mutex);
				if (job.state->closed) continue;
				job.state->working = true;
			}
			job.run();
			// What the job holds goes before the slab buffer's destructor goes on.
			job.run = {};
			{
				std::scoped_lock lock(job.state->mutex);
				job.state->working = false;
			}
			job.state->idle.notify_all();
		}
	}

	std::mutex m_mutex;
	std::condition_variable_any m_wake;
	std::deque<Job> m_jobs;
	std::jthread m_thread;  // last, so it ends before the rest goes
};

SlabBuffer::SlabBuffer(const SlabBufferDesc& desc, std::shared_ptr<SlabMemory> memory)
	: m_slabBytes(desc.slabBytes), m_memory(std::move(memory)), m_worker(Worker::Shared()), m_state(std::make_shared<State>()) {
	if (!desc.slabBytes || desc.slabBytes % rhi::kBufferTileBytes || desc.limitBytes < desc.slabBytes || desc.limitBytes % desc.slabBytes)
		throw std::invalid_argument("Slab buffer '" + desc.name + "': the limit must be whole slabs, and a slab whole 64 KiB tiles");
	m_slabCount = static_cast<uint32_t>(desc.limitBytes / desc.slabBytes);
	m_state->slabs.assign(m_slabCount, Slab::Absent);
	m_state->slabBytes = desc.slabBytes;
	m_state->figures.limitBytes = desc.limitBytes;
	m_state->figures.onDemand = m_memory->OnDemand();
}

SlabBuffer::~SlabBuffer() {
	std::unique_lock lock(m_state->mutex);
	m_state->closed = true;
	m_state->idle.wait(lock, [&] { return !m_state->working; });
}

std::optional<SlabRun> SlabBuffer::Acquire(uint32_t slabs) {
	if (!slabs) return {};
	SlabRun run{};
	{
		std::scoped_lock lock(m_state->mutex);
		uint32_t length = 0;
		for (uint32_t slab = 0; slab < m_slabCount && length < slabs; ++slab) length = m_state->slabs[slab] == Slab::Absent ? length + 1 : (run.first = slab + 1, 0);
		if (length < slabs) return {};
		run.count = slabs;
		m_state->Set(run, Slab::Mapping);
	}
	m_worker->Post(m_state, [state = m_state.get(), memory = m_memory, run, asked = Clock::now()] {
		const auto start = Clock::now();
		const auto given = memory->Give(run);
		const auto end = Clock::now();
		std::scoped_lock lock(state->mutex);
		auto& figures = state->figures;
		state->Set(run, given.ok ? Slab::Mapped : Slab::Failed);
		(given.ok ? state->ready : state->failed).push_back(run);
		(given.ok ? figures.mappedSlabs : figures.failedSlabs) += run.count;
		figures.heapMs += given.heapMs;
		figures.mapMs += given.mapMs;
		figures.longestMs = std::max(figures.longestMs, Ms(end - start));
		figures.longestWaitMs = std::max(figures.longestWaitMs, Ms(end - asked));
	});
	return run;
}

void SlabBuffer::Release(SlabRun run) {
	{
		std::scoped_lock lock(m_state->mutex);
		if (!m_state->All(run, Slab::Mapped)) throw std::logic_error("A slab was released that has no memory");
		m_state->Set(run, Slab::Retiring);
		m_state->figures.releasedSlabs += run.count;
	}
	// The wait may outlive this object. Then nothing is left to do: the heaps go with the buffer.
	m_memory->AfterEveryQueue([weak = std::weak_ptr(m_state), worker = std::weak_ptr(m_worker), memory = std::weak_ptr(m_memory), run] {
		auto state = weak.lock();
		auto thread = worker.lock();
		auto held = memory.lock();
		if (!state || !thread || !held) return;
		auto* target = state.get();
		thread->Post(std::move(state), [target, held = std::move(held), run] {
			held->Take(run);
			std::scoped_lock lock(target->mutex);
			target->Set(run, Slab::Absent);
		});
	});
}

std::vector<SlabRun> SlabBuffer::TakeReady() {
	std::scoped_lock lock(m_state->mutex);
	return std::exchange(m_state->ready, {});
}

std::vector<SlabRun> SlabBuffer::TakeFailed() {
	std::scoped_lock lock(m_state->mutex);
	auto failed = std::exchange(m_state->failed, {});
	for (const SlabRun run : failed) m_state->Set(run, Slab::Absent);
	return failed;
}

SlabFigures SlabBuffer::Figures() const {
	std::scoped_lock lock(m_state->mutex);
	return m_state->figures;
}

} // namespace org
