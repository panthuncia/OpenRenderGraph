// Uploads posted from any thread (UploadInstance::PostQueue): what a thread publishes after its post must find the post drained, also
// while another thread is stopped in the middle of a post of its own.

#include "Managers/UploadInstance.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

using org::UploadInstance;

namespace {
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL: line %d: %s\n", __LINE__, #x); ++failures; } } while (false)

// A value whose thread can stop at any one of the moves a post makes, as a preempted thread would.
struct Post {
	static inline thread_local int t_stopAt = 0;  // counts the thread's moves down to the one that stops
	static inline std::atomic<bool> stopped{false}, resume{false};
	int number = 0;

	Post() = default;
	explicit Post(int value) : number(value) {}
	Post(Post&& other) noexcept { Take(other); }
	Post& operator=(Post&& other) noexcept {
		Take(other);
		return *this;
	}
	void Take(Post& other) {
		if (t_stopAt && !--t_stopAt) {
			stopped = true;
			stopped.notify_one();
			resume.wait(false);
		}
		number = std::exchange(other.number, 0);
	}
};

// False once a post makes fewer moves than `move`.
bool StoppedPost(int move) {
	UploadInstance::PostQueue<Post> posts;
	Post::stopped = Post::resume = false;
	std::atomic<bool> ended{false};
	std::thread other([&] {
		Post value(1);
		Post::t_stopAt = move;
		posts.Push(std::move(value));
		ended = true;
		Post::stopped = true;
		Post::stopped.notify_one();
	});
	Post::stopped.wait(false);
	const bool inside = !ended;

	posts.Push(Post(2));
	CHECK(!posts.Empty());
	std::vector<int> found;
	const auto take = [&](Post&& post) { found.push_back(post.number); };
	posts.Drain(take);
	CHECK(std::ranges::find(found, 2) != found.end());

	Post::resume = true;
	Post::resume.notify_one();
	other.join();
	posts.Drain(take);
	CHECK(found.size() == 2 && posts.Empty());
	return inside;
}

// Each thread's posts come once and in their order, those left at the end are freed.
void Threads() {
	constexpr int kThreads = 4, kEach = 20000;
	UploadInstance::PostQueue<std::unique_ptr<int>> posts;
	std::atomic<int> running{kThreads};
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t)
		threads.emplace_back([&, t] {
			for (int i = 0; i < kEach; ++i) posts.Push(std::make_unique<int>(t * kEach + i));
			--running;
		});
	std::vector<int> next(kThreads);
	bool ordered = true;
	const auto take = [&](std::unique_ptr<int>&& post) { ordered &= *post % kEach == next[*post / kEach]++; };
	while (running) posts.Drain(take);
	for (auto& thread : threads) thread.join();
	posts.Drain(take);
	CHECK(ordered && std::ranges::all_of(next, [](int count) { return count == kEach; }));
	posts.Push(std::make_unique<int>(0));
}
}

int main() {
	int moves = 1;
	while (StoppedPost(moves)) ++moves;
	CHECK(moves > 1);
	Threads();
	if (failures) return 1;
	std::printf("posted uploads: ok, stopped at each of %d moves of a post\n", moves - 1);
	return 0;
}
