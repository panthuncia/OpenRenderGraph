// The stacks give each push to exactly one take, in push order per thread, and their teardown frees or leaves what is left.

#include "Render/Runtime/PushStack.h"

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

// Several threads push and two take. Every value arrives once, and each thread's values arrive in its push order.
void Threads() {
	constexpr int kThreads = 4, kEach = 20000;
	org::runtime::PushStack<std::pair<int, int>> stack;
	std::vector<int> next(kThreads, 0);
	std::atomic<bool> ordered{true};
	std::atomic<int> producing{kThreads};
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t)
		threads.emplace_back([&, t] {
			for (int i = 0; i < kEach; ++i) stack.Push({t, i});
			producing.fetch_sub(1);
		});
	const auto take = [&] {
		stack.Drain([&](std::pair<int, int>&& value) {
			if (value.second != next[value.first]++) ordered = false;
		});
	};
	while (producing.load()) take();
	for (auto& thread : threads) thread.join();
	take();
	bool all = true;
	for (const int count : next) all = all && count == kEach;
	CHECK(ordered && all && stack.Empty());
}
}

int main() {
	Order();
	Teardown();
	Threads();
	if (failures) return 1;
	std::puts("push stack: ok");
	return 0;
}
