// The wait for device memory (OpenRenderGraph/MemoryGate.h): when it tries again, when it gives up, and which threads wait.
// No device.

#include "OpenRenderGraph/MemoryGate.h"
#include "TestSupport.h"

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>

#include <rhi_freed_memory.h>

namespace {
using namespace std::chrono_literals;
using org::OutOfMemory;
using org::memory::MemoryPatience;
using org::memory::Need;
using Clock = MemoryPatience::Clock;

constexpr uint64_t kMiB = 1ull << 20;

// The next try is due once as much came free as was refused, or after the retry time without any.
int TestDue() {
	const Clock::time_point start{};
	MemoryPatience patience(Need::Must);
	CHECK(patience.Refused(100, 4 * kMiB, start));
	CHECK(patience.WaitsFor() == 100 + 4 * kMiB);
	CHECK(!patience.Due(100, start));
	CHECK(!patience.Due(100 + 4 * kMiB - 1, start + 1ms));
	CHECK(patience.Due(100 + 4 * kMiB, start + 1ms));
	CHECK(patience.Due(100, start + MemoryPatience::kRetry));
	// A refusal of an unknown size waits for any release.
	MemoryPatience unknown(Need::Must);
	CHECK(unknown.Refused(7, 0, start));
	CHECK(!unknown.Due(7, start) && unknown.Due(8, start));
	return 0;
}

// What the caller must have waits while memory comes free, and up to the longest wait.
int TestMustGivesUp() {
	const Clock::time_point start{};
	MemoryPatience still(Need::Must);
	CHECK(still.Refused(0, kMiB, start));
	CHECK(still.Refused(0, kMiB, start + MemoryPatience::kNothingFreed - 1ms));
	CHECK(!still.Refused(0, kMiB, start + MemoryPatience::kNothingFreed));
	CHECK(still.Waited(start + 3s) == 3s);

	MemoryPatience moving(Need::Must);
	uint64_t freed = 0;
	CHECK(moving.Refused(freed, kMiB, start));
	for (auto at = 10s; at < MemoryPatience::kMostForMust; at += 10s) CHECK(moving.Refused(++freed, kMiB, start + at));
	CHECK(!moving.Refused(++freed, kMiB, start + MemoryPatience::kMostForMust));
	return 0;
}

// What the caller can do without waits no longer than without a release, and not at all after another such wait was in vain.
int TestDispensableGivesUp() {
	const Clock::time_point start{};
	MemoryPatience patience(Need::CanDoWithout);
	CHECK(patience.Refused(0, kMiB, start));
	CHECK(patience.Refused(1, kMiB, start + 10s));
	CHECK(!patience.Refused(2, kMiB, start + MemoryPatience::kNothingFreed));
	CHECK(!MemoryPatience(Need::CanDoWithout, true).Refused(0, kMiB, start));
	CHECK(MemoryPatience(Need::Must, true).Refused(0, kMiB, start));
	return 0;
}

std::atomic<int64_t> g_wanted{0};
std::atomic<int64_t> g_mostWanted{0};
std::atomic<int> g_relieved{0};

// A waiting thread goes on when another one frees memory, and says what it wants meanwhile.
int TestWaitsForRelease() {
	org::memory::SetGateHost({.mayWait = [](Need) noexcept { return true; }, .wanted = [](int64_t bytes) noexcept {
		if ((g_wanted += bytes) > g_mostWanted) g_mostWanted = g_wanted.load();
	}});
	std::atomic<bool> room{false};
	std::atomic<int> tries{0};
	std::jthread other([&] {
		while (tries == 0) std::this_thread::yield();
		room = true;
		rhi::NoteFreedMemory(4 * kMiB);
	});
	const int made = org::memory::WithMemory("a texture", Need::Must, [&] {
		++tries;
		if (!room) throw OutOfMemory("refused", 4 * kMiB);
		return 5;
	});
	CHECK(made == 5 && tries >= 2);
	CHECK(g_mostWanted == static_cast<int64_t>(4 * kMiB) && g_wanted == 0);
	return 0;
}

// A thread that may not wait frees what it can and tries once more. Other errors go through at once.
int TestMayNotWait() {
	org::memory::SetGateHost({.mayWait = [](Need) noexcept { return false; }, .relieve = []() noexcept { ++g_relieved; }});
	int tries = 0;
	bool thrown = false;
	try {
		(void)org::memory::WithMemory("a texture", Need::Must, [&]() -> int {
			++tries;
			throw OutOfMemory("refused", 3 * kMiB);
		});
	} catch (const OutOfMemory& e) {
		thrown = e.bytes == 3 * kMiB && std::string(e.what()).starts_with("refused");
	}
	CHECK(thrown && tries == 2 && g_relieved == 1);
	tries = 0;
	thrown = false;
	try {
		(void)org::memory::WithMemory("a texture", Need::Must, [&]() -> int {
			++tries;
			throw std::runtime_error("another error");
		});
	} catch (const OutOfMemory&) {
	} catch (const std::runtime_error&) {
		thrown = true;
	}
	CHECK(thrown && tries == 1 && g_relieved == 1);
	return 0;
}

} // namespace

int main() {
	int failures = 0;
	failures += TestDue();
	failures += TestMustGivesUp();
	failures += TestDispensableGivesUp();
	failures += TestWaitsForRelease();
	failures += TestMayNotWait();
	if (failures) {
		std::printf("%d memory gate test(s) failed\n", failures);
		return 1;
	}
	std::printf("Memory gate tests passed\n");
	return 0;
}
