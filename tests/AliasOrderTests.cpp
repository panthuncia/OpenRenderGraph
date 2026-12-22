// The check that keeps resources in shared memory apart in time (AliasOrder.h), against a plain transitive closure over all passes.
#include "AliasOrder.h"
#include "TestSupport.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

using namespace org::compiler;
using namespace org::persistent;

namespace {
using Pair = std::optional<std::pair<uint32_t, uint32_t>>;

// The rule written out: a byte per pair of passes, closed over every pass in between. It takes the cube of the pass count.
Pair Reference(const Schedule& graph, const std::vector<AliasedRange>& ranges) {
	const size_t count = graph.structure->passes.size();
	std::vector<uint8_t> ordered(count * count);
	for (const auto& [from, to] : graph.schedulingEdges) ordered[from * count + to] = 1;
	std::vector<uint32_t> last(graph.structure->queues.size(), UINT32_MAX);
	for (const auto& batch : graph.batches) {
		auto& previous = last.at(batch.queue);
		for (const auto pass : batch.passes) {
			if (previous != UINT32_MAX) ordered[previous * count + pass] = 1;
			previous = pass;
		}
	}
	for (size_t k = 0; k < count; ++k)
		for (size_t i = 0; i < count; ++i)
			if (ordered[i * count + k])
				for (size_t j = 0; j < count; ++j) ordered[i * count + j] |= ordered[k * count + j];
	for (size_t i = 0; i < ranges.size(); ++i)
		for (size_t j = i + 1; j < ranges.size(); ++j) {
			const auto &x = ranges[i], &y = ranges[j];
			if (!x.size || !y.size || x.heap != y.heap || x.offset >= y.offset + y.size || y.offset >= x.offset + x.size) continue;
			bool before = true, after = true;
			for (const auto u : x.passes)
				for (const auto v : y.passes) {
					before &= ordered[u * count + v] != 0;
					after &= ordered[v * count + u] != 0;
				}
			if (!before && !after) return std::pair{x.resource, y.resource};
		}
	return std::nullopt;
}

struct Case {
	Schedule graph;
	std::vector<AliasedRange> ranges;
};

// A random schedule. Its passes run in the random order `order`, and every edge goes forward in it, except for the odd cycle.
Case MakeCase(std::mt19937& rng, uint32_t count, uint32_t rangeCount, bool cycle) {
	const auto below = [&](uint32_t limit) { return static_cast<uint32_t>(rng() % limit); };
	Case out;
	auto structure = std::make_shared<GraphCompileStructure>();
	structure->passes.resize(count);
	structure->queues.resize(1 + below(3));
	std::vector<uint32_t> order(count);
	std::iota(order.begin(), order.end(), 0u);
	std::ranges::shuffle(order, rng);
	const uint32_t edges = count > 1 ? below(count * 2) : 0;
	for (uint32_t i = 0; i < edges; ++i) {
		const auto a = below(count), b = below(count);
		if (a != b) out.graph.schedulingEdges.emplace_back(order[std::min(a, b)], order[std::max(a, b)]);
	}
	if (cycle && count > 1) out.graph.schedulingEdges.emplace_back(order[count - 1], order[below(count - 1)]);
	// Batches: runs of passes on one queue. Some schedules have few passes per queue, so much of the order comes from the edges.
	for (const auto pass : order) {
		if (below(4) == 0) continue;  // in no batch: ordered by its edges alone
		const auto queue = below(static_cast<uint32_t>(structure->queues.size()));
		if (out.graph.batches.empty() || out.graph.batches.back().queue != queue || below(5) == 0) {
			out.graph.batches.emplace_back();
			out.graph.batches.back().queue = queue;
		}
		out.graph.batches.back().passes.push_back(pass);
	}
	// The check must not depend on the topological order being there, or being right.
	out.graph.topologicalOrder = order;
	if (below(8) == 0) out.graph.topologicalOrder.clear();
	else if (below(8) == 0) std::ranges::shuffle(out.graph.topologicalOrder, rng);
	static const int heaps[2]{};
	for (uint32_t i = 0; i < rangeCount; ++i) {
		AliasedRange range{i * 2 + 1, &heaps[below(2)], below(12) * 64ull, below(4) * 64ull, {}};
		// Uses close together in the order, so that pairs are often apart in time.
		const auto first = below(count), span = 1 + below(std::max(1u, count / 8));
		for (uint32_t at = first; at < std::min(count, first + span); ++at)
			if (below(3)) range.passes.push_back(order[at]);
		std::ranges::sort(range.passes);
		out.ranges.push_back(std::move(range));
	}
	out.graph.structure = std::move(structure);
	return out;
}

double Milliseconds(std::chrono::steady_clock::time_point begin) {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}
}  // namespace

int main() {
	std::mt19937 rng(20231);
	uint32_t accepted = 0, refused = 0;
	for (uint32_t round = 0; round < 20000; ++round) {
		const auto test = MakeCase(rng, 1 + rng() % 90, 1 + rng() % 8, round % 16 == 0);
		const auto expected = Reference(test.graph, test.ranges);
		CHECK(FindUnorderedAliases(test.graph, test.ranges) == expected);
		++(expected ? refused : accepted);
	}
	std::printf("random schedules: %u accepted, %u refused\n", accepted, refused);
	CHECK(accepted > 2000 && refused > 2000);

	// The size of a graph with a user interface in it: over a thousand passes, most of them one after another on one queue.
	for (const bool overlap : {false, true}) {
		constexpr uint32_t kPasses = 1081;
		Schedule graph;
		auto structure = std::make_shared<GraphCompileStructure>();
		structure->passes.resize(kPasses);
		structure->queues.resize(2);
		graph.structure = structure;
		graph.batches.resize(2);
		graph.batches[1].queue = 1;
		for (uint32_t pass = 0; pass < kPasses; ++pass) {
			graph.topologicalOrder.push_back(pass);
			graph.batches[pass % 10 == 9].passes.push_back(pass);
			// Each pass of the second queue waits for the one before it, and the next one waits for it.
			if (pass && (pass % 10 == 9 || pass % 10 == 0)) graph.schedulingEdges.emplace_back(pass - 1, pass);
		}
		static const int heap = 0;
		std::vector<AliasedRange> ranges;
		for (uint32_t i = 0; i < 28; ++i) {
			AliasedRange range{i, &heap, (i % 4) * 1024ull, 1024, {}};
			for (uint32_t pass = i * 38; pass < i * 38 + 30; ++pass) range.passes.push_back(pass);
			ranges.push_back(std::move(range));
		}
		if (overlap) ranges[9].passes.push_back(ranges[13].passes[4]);
		auto begin = std::chrono::steady_clock::now();
		const auto expected = Reference(graph, ranges);
		const auto reference = Milliseconds(begin);
		begin = std::chrono::steady_clock::now();
		const auto found = FindUnorderedAliases(graph, ranges);
		std::printf("%u passes: closure %.2f ms, alias order %.3f ms\n", kPasses, reference, Milliseconds(begin));
		CHECK(found == expected && found.has_value() == overlap);
		CHECK(!overlap || *found == std::pair(9u, 13u));
	}
	std::puts("Alias order tests passed");
	return 0;
}
