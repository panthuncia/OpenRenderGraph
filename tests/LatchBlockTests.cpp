// Latch blocks (LatchBlock) under the one-writer-per-lease rule: writes from several threads to different leases of one
// block, walks that meet a block that died while it was listed, lazy clears of a host-only run, owners that move with a copy,
// and leased regions located from several threads at once. Needs a runtime with a frame arena (Runtime::Current).

#include "OpenRenderGraph/Runtime.h"
#include "Render/LatchBlock.h"
#include "TestSupport.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace {
// Lease indices of their own, away from the ones other tests use.
constexpr uint32_t kWriterA = 3100;
constexpr uint32_t kWriterB = 3101;
constexpr uint32_t kDeadFrom = 3110;
constexpr uint32_t kDeadTo = 3111;
constexpr uint32_t kStaging = 3120;
constexpr uint32_t kCopy = 3121;
constexpr uint32_t kOwnerStaging = 3130;
constexpr uint32_t kOwnerCopy = 3131;
constexpr uint32_t kLeased = 3140;
constexpr uint32_t kVisited = 3150;

uint32_t Read(const org::LatchBlock& block, const org::RunRef& run, uint32_t offset) {
	uint32_t value = 0;
	std::memcpy(&value, block.Bytes(run, offset, 4).data(), sizeof(value));
	return value;
}

void Put(const org::LatchBlock& block, const org::RunRef& run, uint32_t offset, uint32_t value, std::shared_ptr<const void> owner = nullptr) {
	block.WriteValue(run, offset, value, std::move(owner));
}

// Two threads write different leases of one block at once, and a third locates regions of other leases (which makes them).
int TestConcurrentWriters() {
	auto block = org::LatchBlock::Create("test.latch.writers", 256);
	const auto a = org::RunRef::Unleased(kWriterA);
	const auto b = org::RunRef::Unleased(kWriterB);
	constexpr uint32_t kWrites = 500000;
	std::atomic<bool> go{false};
	const auto writer = [&](org::RunRef run, uint32_t salt) {
		org::LatchBlock::WriteScope window(run.lease);
		while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
		for (uint32_t i = 0; i < kWrites; ++i) {
			const uint32_t slot = i % 64;
			Put(*block, run, slot * 4, i ^ salt);
			if ((i & 0xFFFF) == 0) {
				block->Zero(run);
				org::LatchBlock::ZeroStableRun(run.lease);
			}
		}
	};
	const auto locator = [&] {
		while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
		for (uint32_t lease = 3150; lease < 3214; ++lease) (void)block->At(org::RunRef::Unleased(lease));
	};
	std::thread first(writer, a, 0x1000u);
	std::thread second(writer, b, 0x2000u);
	std::thread third(locator);
	go.store(true, std::memory_order_release);
	first.join();
	second.join();
	third.join();
	// The last write to each slot stays, with no torn value from the other lease.
	for (uint32_t slot = 0; slot < 64; ++slot) {
		uint32_t last = kWrites - 1;
		while (last % 64 != slot) --last;
		org::LatchBlock::WriteScope windowA(kWriterA);
		CHECK(Read(*block, a, slot * 4) == (last ^ 0x1000u));
		org::LatchBlock::WriteScope windowB(kWriterB);
		CHECK(Read(*block, b, slot * 4) == (last ^ 0x2000u));
	}
	// Each lease's live list names the block once: a copy carries its bytes, and a clear of the source leaves the copy alone.
	{
		org::LatchBlock::WriteScope from(kWriterA);
		org::LatchBlock::WriteScope to(kWriterB);
		org::LatchBlock::CopyStableRun(kWriterA, kWriterB);
		CHECK(Read(*block, b, 4) == Read(*block, a, 4));
		org::LatchBlock::ZeroStableRun(kWriterA);
		CHECK(Read(*block, a, 4) == 0);
		CHECK(Read(*block, b, 4) != 0);
		org::LatchBlock::ZeroStableRun(kWriterB);
		CHECK(Read(*block, b, 4) == 0);
	}
	return 0;
}

// A block that dies while a lease lists it is skipped by the walks, even when a new block takes its registry slot.
int TestDeadBlockSkipped() {
	org::LatchBlock::WriteScope from(kDeadFrom);
	org::LatchBlock::WriteScope to(kDeadTo);
	auto dying = org::LatchBlock::Create("test.latch.dying", 64);
	Put(*dying, org::RunRef::Unleased(kDeadFrom), 0, 7);
	Put(*dying, org::RunRef::Unleased(kDeadTo), 0, 9);
	// Destroyed on another thread, as a deleter would.
	std::thread([&] { dying.reset(); }).join();
	auto replacement = org::LatchBlock::Create("test.latch.replacement", 64);
	Put(*replacement, org::RunRef::Unleased(kDeadTo), 4, 11);
	org::LatchBlock::CopyStableRun(kDeadFrom, kDeadTo);
	// The replacement wrote `to` but not `from`, so the copy clears it.
	CHECK(Read(*replacement, org::RunRef::Unleased(kDeadTo), 4) == 0);
	Put(*replacement, org::RunRef::Unleased(kDeadFrom), 8, 13);
	org::LatchBlock::CopyStableRun(kDeadFrom, kDeadTo);
	CHECK(Read(*replacement, org::RunRef::Unleased(kDeadTo), 8) == 13);
	org::LatchBlock::ResetStableRun(kDeadTo);
	org::LatchBlock::ZeroStableRun(kDeadFrom);
	CHECK(Read(*replacement, org::RunRef::Unleased(kDeadTo), 8) == 0);
	return 0;
}

// A host-only run is cleared lazily. The copy carries exactly what was written since the last clear, and a block written
// before the clear but not after reads as zeros, at the source and in the copy.
int TestLazyStagingClear() {
	org::LatchBlock::MarkHostOnlyRun(kStaging);
	auto first = org::LatchBlock::Create("test.latch.staged.first", 64);
	auto second = org::LatchBlock::Create("test.latch.staged.second", 64);
	const auto staging = org::RunRef::Unleased(kStaging);
	const auto copy = org::RunRef::Unleased(kCopy);
	org::LatchBlock::WriteScope from(kStaging);
	org::LatchBlock::WriteScope to(kCopy);

	org::LatchBlock::ZeroStableRun(kStaging);
	Put(*first, staging, 0, 1);
	Put(*first, staging, 16, 2);
	org::LatchBlock::CopyStableRun(kStaging, kCopy);
	CHECK(Read(*first, copy, 0) == 1 && Read(*first, copy, 16) == 2);
	const auto clearsBefore = first->Clears(staging);

	// The next frame stages only the second block, and only part of the first.
	org::LatchBlock::ZeroStableRun(kStaging);
	CHECK(first->Clears(staging) == clearsBefore + 1);
	Put(*second, staging, 0, 3);
	org::LatchBlock::CopyStableRun(kStaging, kCopy);
	CHECK(Read(*first, copy, 0) == 0 && Read(*first, copy, 16) == 0);
	CHECK(Read(*second, copy, 0) == 3);

	org::LatchBlock::ZeroStableRun(kStaging);
	Put(*first, staging, 16, 4);
	// The write cleared what the first block held before the lazy clear.
	CHECK(Read(*first, staging, 0) == 0 && Read(*first, staging, 16) == 4);
	CHECK(first->Clears(staging) == clearsBefore + 1);
	org::LatchBlock::CopyStableRun(kStaging, kCopy);
	CHECK(Read(*first, copy, 0) == 0 && Read(*first, copy, 16) == 4);
	CHECK(Read(*second, copy, 0) == 0);
	org::LatchBlock::ZeroStableRun(kStaging);
	org::LatchBlock::ZeroStableRun(kCopy);
	return 0;
}

// The copy moves the staging run's owners to the target, and lets go of the target's older ones.
int TestOwnersMove() {
	org::LatchBlock::MarkHostOnlyRun(kOwnerStaging);
	auto block = org::LatchBlock::Create("test.latch.owners", 64);
	const auto staging = org::RunRef::Unleased(kOwnerStaging);
	const auto copy = org::RunRef::Unleased(kOwnerCopy);
	org::LatchBlock::WriteScope from(kOwnerStaging);
	org::LatchBlock::WriteScope to(kOwnerCopy);

	auto firstOwner = std::make_shared<int>(1);
	const std::weak_ptr<int> first = firstOwner;
	Put(*block, staging, 0, 5, std::move(firstOwner));
	org::LatchBlock::CopyStableRun(kOwnerStaging, kOwnerCopy);
	CHECK(!first.expired());
	// The staging run gave its owner away, so its clear is lazy and keeps nothing.
	org::LatchBlock::ZeroStableRun(kOwnerStaging);
	CHECK(!first.expired());

	auto secondOwner = std::make_shared<int>(2);
	const std::weak_ptr<int> second = secondOwner;
	Put(*block, staging, 0, 6, std::move(secondOwner));
	org::LatchBlock::CopyStableRun(kOwnerStaging, kOwnerCopy);
	CHECK(first.expired() && !second.expired());
	CHECK(Read(*block, copy, 0) == 6);

	// A staging run that keeps an owner (its commit never came) is cleared in full, owners and all.
	auto thirdOwner = std::make_shared<int>(3);
	const std::weak_ptr<int> third = thirdOwner;
	org::LatchBlock::ZeroStableRun(kOwnerStaging);
	Put(*block, staging, 0, 7, std::move(thirdOwner));
	org::LatchBlock::ZeroStableRun(kOwnerStaging);
	CHECK(third.expired());
	org::LatchBlock::ZeroStableRun(kOwnerCopy);
	CHECK(second.expired());
	return 0;
}

// Several threads locate one leased run's region at once and all get the region the first made. The next run of the index
// gets a new one.
int TestLeasedLocate() {
	auto* runtime = org::Runtime::Current();
	auto block = org::LatchBlock::Create("test.latch.leased", 64);
	const org::RunRef run{kLeased, 1, org::RunRef::kNoCopy};
	std::vector<org::LatchBlock::Region> found(8);
	std::atomic<bool> go{false};
	std::vector<std::thread> threads;
	for (size_t i = 0; i < found.size(); ++i)
		threads.emplace_back([&, i] {
			while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
			found[i] = block->At(run);
		});
	go.store(true, std::memory_order_release);
	for (auto& thread : threads) thread.join();
	for (const auto& region : found) CHECK(region && region.mapped == found.front().mapped && region.offset == found.front().offset);
	{
		org::LatchBlock::WriteScope window(kLeased);
		Put(*block, run, 0, 21);
		CHECK(Read(*block, run, 0) == 21);
	}
	runtime->Arena()->ReleaseRun(kLeased, 1);
	const org::RunRef next{kLeased, 2, org::RunRef::kNoCopy};
	const auto region = block->At(next);
	CHECK(region);
	org::LatchBlock::WriteScope window(kLeased);
	CHECK(Read(*block, next, 0) == 0);
	runtime->Arena()->ReleaseRun(kLeased, 2);
	return 0;
}

// What a run holds, for a diagnostic: the bytes a stable run wrote, a leased run's whole region, and no other run's.
int TestVisitRun() {
	auto* runtime = org::Runtime::Current();
	auto block = org::LatchBlock::Create("test.latch.visit", 256);
	const auto bytesOf = [&](const org::RunRef& run) {
		std::vector<uint32_t> words;
		const bool visited = org::LatchBlock::TryVisitRun(run, [&](const org::LatchBlock& each, std::span<const std::byte> bytes) {
			if (&each != block.get()) return;
			words.resize(bytes.size() / 4);
			std::memcpy(words.data(), bytes.data(), words.size() * 4);
		});
		return visited ? words : std::vector<uint32_t>{ 0xFFFFFFFF };
	};
	const auto stable = org::RunRef::Unleased(kVisited);
	{
		org::LatchBlock::WriteScope window(kVisited);
		Put(*block, stable, 0, 11);
		Put(*block, stable, 8, 13);
		CHECK((bytesOf(stable) == std::vector<uint32_t>{ 11, 0, 13 }));
	}
	CHECK(bytesOf(org::RunRef::Unleased(kVisited + 1)).empty());
	const org::RunRef leased{ kVisited + 2, 1, org::RunRef::kNoCopy };
	{
		org::LatchBlock::WriteScope window(leased.lease);
		Put(*block, leased, 4, 17);
		const auto words = bytesOf(leased);
		CHECK(words.size() == 64 && words[1] == 17);
	}
	runtime->Arena()->ReleaseRun(leased.lease, 1);
	return 0;
}
}

int TestLatchBlocks() {
	CHECK(org::Runtime::Current());
	if (const auto failure = TestConcurrentWriters()) return failure;
	if (const auto failure = TestDeadBlockSkipped()) return failure;
	if (const auto failure = TestLazyStagingClear()) return failure;
	if (const auto failure = TestOwnersMove()) return failure;
	if (const auto failure = TestLeasedLocate()) return failure;
	if (const auto failure = TestVisitRun()) return failure;
	return 0;
}
