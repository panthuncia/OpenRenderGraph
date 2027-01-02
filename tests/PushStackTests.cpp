// The stacks give each push to exactly one take, in push order per thread, and their teardown frees or leaves what is left. A push that
// has returned is seen by the next take, even while another thread is stopped inside a push of its own.

#include "Render/Runtime/PushStack.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <utility>
#include <vector>

namespace {
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL: line %d: %s\n", __LINE__, #x); ++failures; } } while (false)

struct Item {
	static inline int alive = 0;
	int number = 0;
	Item* next = nullptr;
	explicit Item(int value) : number(value) { ++alive; }
	~Item() { --alive; }
};
struct Counted {
	static inline int alive = 0;
	Counted() { ++alive; }
	Counted(Counted&&) noexcept { ++alive; }
	~Counted() { --alive; }
};
using Items = org::runtime::IntrusiveStack<Item, &Item::next>;

void Order() {
	Items items;
	items.Push(new Item(1));
	auto* second = new Item(2);
	auto* third = new Item(3);
	third->next = second;
	items.PushChain(third, second);
	std::vector<int> found;
	CHECK(items.Drain([&](Item* item) { found.push_back(item->number); delete item; }) == 3);
	CHECK((found == std::vector<int>{1, 2, 3}) && items.Empty() && Item::alive == 0);

	items.Push(new Item(4));
	items.Push(new Item(5));
	Item* newest = items.TakeAll();
	CHECK(newest->number == 5 && newest->next->number == 4 && !newest->next->next);
	delete newest->next;
	delete newest;
}

void Teardown() {
	{
		Items freed;
		freed.Push(new Item(1));
	}
	CHECK(Item::alive == 0);
	Item kept(2);
	{
		org::runtime::IntrusiveStack<Item, &Item::next, org::runtime::QueueTeardown::Leak> left;
		left.Push(&kept);
	}
	CHECK(Item::alive == 1);

	{
		org::runtime::PushStack<Counted> values;
		values.Push(Counted{});
	}
	CHECK(Counted::alive == 0);
	{
		org::runtime::PushStack<Counted, org::runtime::QueueTeardown::Leak> values;
		values.Push(Counted{});
	}
	CHECK(Counted::alive == 1);
}

// A value whose owner can stop at any one of the moves a push makes, as a preempted thread would.
struct Stopping {
	static inline thread_local int t_stopAt = 0;  // counts the thread's moves down to the one that stops
	static inline std::atomic<bool> stopped{false}, resume{false};
	int number = 0;
	explicit Stopping(int value) : number(value) {}
	Stopping(Stopping&& other) noexcept {
		if (t_stopAt && !--t_stopAt) {
			Stop();
			resume.wait(false);
		}
		number = std::exchange(other.number, 0);
	}
	static void Stop() {
		stopped = true;
		stopped.notify_one();
	}
};

// Returns false once a push makes fewer moves than `move`.
bool StoppedPush(int move) {
	org::runtime::PushStack<Stopping> stack;
	Stopping::stopped = Stopping::resume = false;
	std::atomic<bool> ended{false};
	std::thread other([&] {
		Stopping value(1);
		Stopping::t_stopAt = move;
		stack.Push(std::move(value));
		ended = true;
		Stopping::Stop();
	});
	Stopping::stopped.wait(false);
	const bool inside = !ended;

	stack.Push(Stopping(2));
	std::vector<int> found;
	const auto take = [&](Stopping&& value) { found.push_back(value.number); };
	stack.Drain(take);
	CHECK(std::find(found.begin(), found.end(), 2) != found.end());

	Stopping::resume = true;
	Stopping::resume.notify_one();
	other.join();
	stack.Drain(take);
	CHECK(found.size() == 2);
	return inside;
}

// Several threads push a value and then its event. Every value arrives once, each thread's in its push order, and whoever takes an event
// finds its value.
void Threads() {
	constexpr int kThreads = 4, kEach = 20000;
	org::runtime::PushStack<std::pair<int, int>> values, events;
	std::vector<int> next(kThreads, 0);
	std::atomic<int> producing{kThreads};
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t)
		threads.emplace_back([&, t] {
			for (int i = 0; i < kEach; ++i) {
				values.Push({t, i});
				events.Push({t, i});
			}
			producing.fetch_sub(1);
		});
	bool ordered = true, found = true;
	std::size_t taken = 0;
	std::vector<int> last(kThreads, -1);
	const auto take = [&] {
		taken += events.Drain([&](std::pair<int, int>&& event) { last[event.first] = event.second; });
		values.Drain([&](std::pair<int, int>&& value) { ordered = ordered && value.second == next[value.first]++; });
		for (int t = 0; t < kThreads; ++t) found = found && last[t] < next[t];
	};
	while (producing.load()) take();
	for (auto& thread : threads) thread.join();
	take();
	bool all = taken == std::size_t(kThreads) * kEach;
	for (const int count : next) all = all && count == kEach;
	CHECK(ordered && found && all && values.Empty() && events.Empty());
}
}

int main() {
	Order();
	Teardown();
	int moves = 1;
	while (StoppedPush(moves)) ++moves;
	CHECK(moves > 1);
	Threads();
	if (failures) return 1;
	std::puts("push stack: ok");
	return 0;
}
