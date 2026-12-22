#pragma once

#include "OpenRenderGraph/Capture.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace org::capture {

// The last Capacity values that any threads pushed. A new one replaces the oldest, so the memory is fixed. No lock and no wait: a read
// leaves out what is being replaced meanwhile.
template <class T, size_t Capacity>
class LastValues {
	static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(uint64_t) == 0 && (Capacity & (Capacity - 1)) == 0);
	static constexpr size_t kWords = sizeof(T) / sizeof(uint64_t);

public:
	void Push(const T& value) noexcept {
		const auto at = m_next.fetch_add(1, std::memory_order_relaxed);
		auto& slot = m_slots[at & (Capacity - 1)];
		std::array<uint64_t, kWords> words;
		std::memcpy(words.data(), &value, sizeof(T));
		// Another thread, a whole ring behind, still writes this slot: the value is left out, so none is ever half of two.
		auto stamp = slot.stamp.load(std::memory_order_relaxed);
		if (stamp == kWriting || !slot.stamp.compare_exchange_strong(stamp, kWriting, std::memory_order_relaxed)) return;
		std::atomic_thread_fence(std::memory_order_release);
		for (size_t i = 0; i < kWords; ++i) slot.words[i].store(words[i], std::memory_order_relaxed);
		slot.stamp.store(at + 1, std::memory_order_release);
	}

	// Oldest first. lost: how many were pushed before the first one returned.
	std::vector<T> Read(uint64_t& lost) const {
		const auto end = m_next.load(std::memory_order_acquire);
		std::vector<T> values;
		lost = end > Capacity ? end - Capacity : 0;
		values.reserve(static_cast<size_t>(end - lost));
		for (auto at = lost; at < end; ++at) {
			const auto& slot = m_slots[at & (Capacity - 1)];
			if (slot.stamp.load(std::memory_order_acquire) != at + 1) continue;
			std::array<uint64_t, kWords> words;
			for (size_t i = 0; i < kWords; ++i) words[i] = slot.words[i].load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.stamp.load(std::memory_order_relaxed) != at + 1) continue;
			std::memcpy(&values.emplace_back(), words.data(), sizeof(T));
		}
		return values;
	}

private:
	static constexpr uint64_t kWriting = UINT64_MAX;
	struct Slot {
		std::atomic<uint64_t> stamp{ 0 };  // its value's number, from 1. 0: none yet
		std::array<std::atomic<uint64_t>, kWords> words{};
	};
	std::array<Slot, Capacity> m_slots{};
	std::atomic<uint64_t> m_next{ 0 };
};

// The thread that submits a ticket.
void NoteRun(const SubmittedRun& run) noexcept;

}  // namespace org::capture
