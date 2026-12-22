#include "AliasOrder.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <tuple>

namespace org::persistent {

namespace {

constexpr uint32_t kNone = UINT32_MAX;

// The pairs of ranges that share bytes, as positions in ranges, each with the lower resource first.
std::vector<std::pair<uint32_t, uint32_t>> SharedBytes(std::span<const AliasedRange> ranges) {
	std::vector<uint32_t> byOffset(ranges.size());
	std::iota(byOffset.begin(), byOffset.end(), 0u);
	std::ranges::sort(byOffset, [&](uint32_t l, uint32_t r) {
		if (ranges[l].heap != ranges[r].heap) return std::less<const void*>{}(ranges[l].heap, ranges[r].heap);
		return std::tie(ranges[l].offset, ranges[l].resource) < std::tie(ranges[r].offset, ranges[r].resource);
	});
	std::vector<std::pair<uint32_t, uint32_t>> pairs;
	for (size_t i = 0; i < byOffset.size(); ++i) {
		const auto& a = ranges[byOffset[i]];
		if (!a.size) continue;
		for (size_t j = i + 1; j < byOffset.size(); ++j) {
			const auto& b = ranges[byOffset[j]];
			if (b.heap != a.heap || b.offset >= a.offset + a.size) break;
			if (!b.size) continue;
			if (a.resource < b.resource) pairs.emplace_back(byOffset[i], byOffset[j]);
			else pairs.emplace_back(byOffset[j], byOffset[i]);
		}
	}
	return pairs;
}

// For every pass of the schedule, which of the watched passes run before it: one row of bits per pass.
class EarlierPasses {
public:
	EarlierPasses(const compiler::Schedule& graph, std::span<const uint32_t> watched) :
		m_column(graph.structure->passes.size(), kNone), m_words((watched.size() + 63) / 64), m_rows(m_column.size() * m_words) {
		for (uint32_t i = 0; i < watched.size(); ++i) m_column[watched[i]] = i;
		const auto count = static_cast<uint32_t>(m_column.size());

		// The passes that run right before each pass, as one list with a start per pass.
		std::vector<std::pair<uint32_t, uint32_t>> steps(graph.schedulingEdges.begin(), graph.schedulingEdges.end());
		std::vector<uint32_t> last(graph.structure->queues.size(), kNone);
		for (const auto& batch : graph.batches) {
			auto& previous = last.at(batch.queue);
			for (const auto pass : batch.passes) {
				if (previous != kNone) steps.emplace_back(previous, pass);
				previous = pass;
			}
		}
		std::vector<uint32_t> start(count + 1), before(steps.size());
		for (const auto& [from, to] : steps) ++start[to + 1];
		std::partial_sum(start.begin(), start.end(), start.begin());
		auto next = start;
		for (const auto& [from, to] : steps) before[next[to]++] = from;

		// In the schedule's topological order every row is complete before a later pass reads it, so one walk is enough.
		std::vector<uint32_t> order(graph.topologicalOrder.begin(), graph.topologicalOrder.end());
		std::vector<uint32_t> position(count, kNone);
		bool complete = order.size() == count;
		for (uint32_t i = 0; complete && i < count; ++i) {
			complete = order[i] < count && position[order[i]] == kNone;
			if (complete) position[order[i]] = i;
		}
		if (!complete) {
			order.resize(count);
			std::iota(order.begin(), order.end(), 0u);
			position = order;
		}
		const bool forward = std::ranges::all_of(steps, [&](const auto& step) { return position[step.first] < position[step.second]; });
		// A step against that order (a schedule built by hand, or one with a cycle) needs further walks, until a walk adds nothing.
		for (bool added = true; added;) {
			added = false;
			for (const auto pass : order)
				for (auto i = start[pass]; i < start[pass + 1]; ++i) added |= Add(pass, before[i]);
			if (forward) break;
		}
	}

	// Whether every pass of first runs before every pass of second. The passes of first are watched ones.
	bool AllBefore(std::span<const uint32_t> first, std::span<const uint32_t> second) const {
		return std::ranges::all_of(second, [&](uint32_t later) {
			const auto* row = m_rows.data() + size_t{later} * m_words;
			return std::ranges::all_of(first, [&](uint32_t earlier) {
				const auto column = m_column[earlier];
				return (row[column / 64] >> (column % 64) & 1) != 0;
			});
		});
	}

private:
	// earlier runs right before pass: so does everything before earlier. Returns whether pass's row changed.
	bool Add(uint32_t pass, uint32_t earlier) {
		auto* row = m_rows.data() + size_t{pass} * m_words;
		const auto* source = m_rows.data() + size_t{earlier} * m_words;
		uint64_t added = 0;
		for (size_t word = 0; word < m_words; ++word) {
			added |= source[word] & ~row[word];
			row[word] |= source[word];
		}
		if (const auto column = m_column[earlier]; column != kNone) {
			const auto bit = uint64_t{1} << (column % 64);
			added |= bit & ~row[column / 64];
			row[column / 64] |= bit;
		}
		return added != 0;
	}

	std::vector<uint32_t> m_column;  // by pass: its bit in a row, kNone for a pass that is not watched
	size_t m_words;
	std::vector<uint64_t> m_rows;
};

}  // namespace

std::optional<std::pair<uint32_t, uint32_t>> FindUnorderedAliases(const compiler::Schedule& graph, std::span<const AliasedRange> ranges) {
	const auto pairs = SharedBytes(ranges);
	if (pairs.empty()) return std::nullopt;
	std::vector<uint32_t> watched;
	for (const auto& [a, b] : pairs)
		for (const auto index : {a, b}) watched.insert(watched.end(), ranges[index].passes.begin(), ranges[index].passes.end());
	std::ranges::sort(watched);
	watched.erase(std::unique(watched.begin(), watched.end()), watched.end());
	const EarlierPasses earlier(graph, watched);
	std::optional<std::pair<uint32_t, uint32_t>> refused;
	for (const auto& [a, b] : pairs) {
		const std::pair candidate{ranges[a].resource, ranges[b].resource};
		if (refused && *refused <= candidate) continue;
		if (!earlier.AllBefore(ranges[a].passes, ranges[b].passes) && !earlier.AllBefore(ranges[b].passes, ranges[a].passes)) refused = candidate;
	}
	return refused;
}

}  // namespace org::persistent
