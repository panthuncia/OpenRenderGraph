// One producer's events come in push order, also when some of them found the ring full and went to the stack beside it.

#include "Render/Runtime/EventQueue.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <utility>
#include <vector>

namespace {
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL: line %d: %s\n", __LINE__, #x); ++failures; } } while (false)

// The ring has room again while a drain visits it: what is pushed then goes into the ring, until it is full once more.
void PushedDuringDrain() {
	org::runtime::EventQueue<int, 2> queue;
	queue.Push(1);
	queue.Push(2);
	std::vector<int> found;
	const auto take = [&](int event) { found.push_back(event); };
	queue.Drain([&](int event) {
		take(event);
		if (event != 2) return;
		queue.Push(3);
		queue.Push(4);
	});
	queue.Drain(take);
	CHECK((found == std::vector<int>{1, 2, 3, 4}) && queue.Spilled() == 1);
}

// An event whose thread stops while it writes the event into its cell.
struct Event {
	static inline thread_local bool t_stops = false;
	static inline std::atomic<bool> stopped{false}, resume{false};
	int number = 0;

	Event() = default;
	explicit Event(int value) : number(value) {}
	Event(Event&&) = default;
	Event& operator=(Event&& other) noexcept {
		if (std::exchange(t_stops, false)) {
			stopped = true;
			stopped.notify_one();
			resume.wait(false);
		}
		number = other.number;
		return *this;
	}
};

// The events behind a cell that is still being written wait for it, and so do those that did not fit into the ring after them.
void BehindUnwrittenCell(bool pops) {
	org::runtime::EventQueue<Event, 2> queue;
	Event::stopped = Event::resume = false;
	std::thread other([&] {
		Event::t_stops = true;
		queue.Push(Event(1));
	});
	Event::stopped.wait(false);
	queue.Push(Event(2));
	queue.Push(Event(3));
	std::vector<int> found;
	const auto take = [&] {
		Event event;
		if (pops) while (queue.Pop(event)) found.push_back(event.number);
		else queue.Drain([&](Event&& drained) { found.push_back(drained.number); });
	};
	take();
	CHECK(found.empty() && queue.Count() == 3);
	Event::resume = true;
	Event::resume.notify_one();
	other.join();
	take();
	CHECK((found == std::vector<int>{1, 2, 3}) && queue.Empty());
}

void Threads(bool pops) {
	constexpr int kThreads = 4, kEach = 50000;
	org::runtime::EventQueue<int, 64> queue;
	std::atomic<int> running{kThreads};
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t)
		threads.emplace_back([&, t] {
			for (int i = 0; i < kEach; ++i) queue.Push(t * kEach + i);
			--running;
		});
	std::vector<int> next(kThreads);
	bool ordered = true;
	const auto take = [&] {
		const auto visit = [&](int event) { ordered &= event % kEach == next[event / kEach]++; };
		int event = 0;
		if (pops) while (queue.Pop(event)) visit(event);
		else queue.Drain(visit);
	};
	while (running) take();
	for (auto& thread : threads) thread.join();
	take();
	CHECK(ordered && std::ranges::all_of(next, [](int count) { return count == kEach; }) && queue.Empty());
}
}

int main() {
	PushedDuringDrain();
	for (const bool pops : {false, true}) {
		BehindUnwrittenCell(pops);
		Threads(pops);
	}
	if (failures) return 1;
	std::puts("event queue: ok");
	return 0;
}
