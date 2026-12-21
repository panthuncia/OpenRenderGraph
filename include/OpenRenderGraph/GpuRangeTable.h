#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace org {

/**
 * Which ranges of GPU memory are handed out, and how far each queue has been submitted. This is the part of the memory ledger
 * that is cheap enough for every build: a range is written when it is allocated or freed, and a submission stores one number.
 * Nothing here is touched per command, per list or per resource use.
 *
 * It answers "who owns these bytes" and "which submissions could still use bytes released now" (all up to Position()). It cannot
 * say when bytes were last used: only GpuMemoryLedger, which observes every list, can. Today only that ledger holds a table, so
 * builds without it have none.
 *
 * Not synchronized: its holder locks.
 */
class GpuRangeTable {
public:
	static constexpr size_t kQueues = 3;  // rhi::QueueKind: graphics, compute, copy
	using Points = std::array<uint64_t, kQueues>;

	struct Range {
		uint64_t offset = 0, size = 0;
		uint32_t owner = 0;  // the holder's number for who asked for it; 0 for unknown
	};

	// A range handed out. One already at the offset is replaced.
	void Allocate(uint64_t space, uint64_t offset, uint64_t size, uint32_t owner = 0) {
		auto& ranges = m_spaces[space];
		const auto at = Find(ranges, offset);
		if (at != ranges.end() && at->offset == offset) {
			m_bytes -= at->size;
			*at = { offset, size, owner };
		} else {
			ranges.insert(at, { offset, size, owner });
			++m_count;
		}
		m_bytes += size;
	}

	// The range at an offset goes back. Returns what it was, if it was known.
	std::optional<Range> Free(uint64_t space, uint64_t offset) {
		const auto found = m_spaces.find(space);
		if (found == m_spaces.end()) return std::nullopt;
		const auto at = Find(found->second, offset);
		if (at == found->second.end() || at->offset != offset) return std::nullopt;
		const Range range = *at;
		found->second.erase(at);
		if (found->second.empty()) m_spaces.erase(found);
		--m_count;
		m_bytes -= range.size;
		return range;
	}

	// Names the owner of the range at an offset. A heap no allocator divides has no range yet: this makes one.
	void SetOwner(uint64_t space, uint64_t offset, uint64_t size, uint32_t owner) {
		auto& ranges = m_spaces[space];
		const auto at = Find(ranges, offset);
		if (at != ranges.end() && at->offset == offset) at->owner = owner;
		else Allocate(space, offset, size, owner);
	}

	// The heap goes, with all its ranges.
	void FreeSpace(uint64_t space) {
		const auto found = m_spaces.find(space);
		if (found == m_spaces.end()) return;
		m_count -= found->second.size();
		for (const auto& range : found->second) m_bytes -= range.size;
		m_spaces.erase(found);
	}

	// A space's ranges by offset.
	const std::vector<Range>& Ranges(uint64_t space) const {
		static const std::vector<Range> none;
		const auto found = m_spaces.find(space);
		return found != m_spaces.end() ? found->second : none;
	}

	void Submitted(size_t queue, uint64_t point) noexcept {
		if (queue < kQueues) m_position[queue] = (std::max)(m_position[queue], point);
	}
	// The newest point submitted to each queue: bytes released now are free once every queue has completed it.
	const Points& Position() const noexcept { return m_position; }

	uint64_t Count() const noexcept { return m_count; }
	uint64_t Bytes() const noexcept { return m_bytes; }

private:
	static std::vector<Range>::iterator Find(std::vector<Range>& ranges, uint64_t offset) {
		return std::ranges::lower_bound(ranges, offset, {}, &Range::offset);
	}

	std::unordered_map<uint64_t, std::vector<Range>> m_spaces;
	Points m_position{};
	uint64_t m_count = 0, m_bytes = 0;
};

} // namespace org
