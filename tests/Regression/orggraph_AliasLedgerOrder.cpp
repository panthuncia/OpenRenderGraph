// Review 2026-12-26, orggraph-F1. No device.
//
// AliasAccessAdmissionLedger::Commit numbers the aliased resources whose last use lies in one batch in resource-index order (the order
// of Schedule::aliasFinalResourcesByBatch), not in the order the batch's passes use them. The next execution then takes the wrong
// occupant for the latest one: the resource used first, whose bytes the last one overwrote, is not activated, so its first use gets no
// barrier after the previous execution's work on the same bytes.
//
// Two aliased buffers share all their bytes. One batch on one queue uses "early" in pass 0 and "late" in pass 1.
// Expected, from ExecutionState.h: Resolve "returns the aliased backings that replace an occupant (they enter from Undefined)", and from
// Prepare's aliased-buffer branch: a first use waits for the memory's previous occupant, of this graph or of an earlier execution.
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/GraphCompiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

using namespace org::compiler;

namespace {

constexpr int kBroken = 2;

struct Outcome {
	bool valid = false;           // the graph compiled to one batch, early before late, and the first execution met no occupant
	bool earlyActivated = false;  // second execution
	bool lateActivated = false;
	bool earlyHasBarrier = false;  // any barrier on "early" before its first pass, in the second execution
};

CompileStateUse WriteUse(uint32_t resource) {
	return CompileStateUse{resource, CompileRange{},
		CompileResourceState{static_cast<uint64_t>(rhi::ResourceAccessType::UnorderedAccess), 0, static_cast<uint64_t>(rhi::ResourceSyncState::ComputeShading), true}};
}

bool Names(const std::vector<rhi::BufferBarrier>& barriers, rhi::ResourceHandle buffer) {
	return std::ranges::any_of(barriers, [&](const auto& barrier) {
		return barrier.buffer.index == buffer.index && barrier.buffer.generation == buffer.generation
			&& barrier.beforeSync == rhi::ResourceSyncState::All;
	});
}

bool Contains(const std::vector<rhi::ResourceHandle>& handles, rhi::ResourceHandle handle) {
	return std::ranges::any_of(handles, [&](const auto& h) { return h.index == handle.index && h.generation == handle.generation; });
}

// Runs the graph twice. earlyIndex: the compiler's resource index of the buffer pass 0 writes, the other one is pass 1's.
Outcome Run(uint32_t earlyIndex) {
	const uint32_t lateIndex = 1 - earlyIndex;
	GraphCompileInput input;
	auto& structure = input.structure;
	structure.resourceIDs = {101, 102};
	structure.resourceShapes = {{1, 1, false}, {1, 1, false}};
	structure.queues = {{0, true}};
	for (uint32_t i = 0; i < 2; ++i) {
		const uint32_t resource = i ? lateIndex : earlyIndex;
		CompilePass pass;
		pass.originalOrder = i;
		pass.preparedPassIndex = i;
		pass.accesses = {{resource, true}};
		pass.entryStates = {WriteUse(resource)};
		structure.passes.push_back(std::move(pass));
	}
	// As the alias planner orders every user of the earlier occupant before every user of the later one.
	structure.placementEdges = {{0, 1}};
	CompileWorkspace workspace;
	std::atomic_bool cancelled{false};
	const auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
	Outcome out;
	if (!graph || !graph->stateValidationError.empty() || graph->batches.size() != 1
		|| graph->batches[0].passes != std::vector<uint32_t>{0, 1}) return out;

	const auto* heap = reinterpret_cast<const org::AliasHeapGeneration*>(uintptr_t{1});  // an identity only
	std::vector<PreparedBackingState> backings(2);
	for (uint32_t i = 0; i < 2; ++i) {
		backings[i].graphResourceID = 101 + i;
		backings[i].resource.index = 61 + i;
		backings[i].resource.generation = 1;
		backings[i].shape = {1, 1, false};
		backings[i].aliasHeapIdentity = heap;
		backings[i].aliasOffset = 0;
		backings[i].aliasSize = 256;
	}
	const auto early = backings[earlyIndex].resource, late = backings[lateIndex].resource;

	AliasAccessAdmissionLedger ledger;
	const std::array queues{ExecutionTimelinePoint{11, 0}};
	std::vector<std::vector<ExecutionTimelinePoint>> waits(1);
	const bool firstClear = ledger.Resolve(*graph, backings, queues, waits).empty();
	GraphExecutionTimeline submitted;
	submitted.batches.resize(1);
	submitted.batches[0].signal = {11, 1};
	ledger.Commit(*graph, backings, submitted);

	waits.assign(1, {});
	const auto activated = ledger.Resolve(*graph, backings, queues, waits);
	out.earlyActivated = Contains(activated, early);
	out.lateActivated = Contains(activated, late);
	const BackingStateAdmissionLedger states;
	const auto plan = states.Prepare(*graph, backings, activated);
	if (plan.batches.size() != 1 || plan.batches[0].beforePass.size() != 2) return out;
	out.earlyHasBarrier = Names(plan.batches[0].buffers, early) || Names(plan.batches[0].beforePass[0].buffers, early);
	// Within one execution the second occupant always waits for the first.
	out.valid = firstClear && Names(plan.batches[0].beforePass[1].buffers, late);
	return out;
}

}  // namespace

int main() try {
	// Resource indices in the order of use: what the ledger assumes.
	const auto control = Run(0);
	if (!control.valid || !control.earlyActivated || !control.earlyHasBarrier) {
		std::printf("CONTROL broken: valid %d, first-used buffer activated %d, has a barrier %d\n", control.valid, control.earlyActivated,
			control.earlyHasBarrier);
		return kBroken;
	}
	const auto inverse = Run(1);
	if (!inverse.valid) {
		std::printf("CONTROL broken: the inverse graph did not compile to one batch in authored order\n");
		return kBroken;
	}
	std::printf("CONTROL ok\n");
	// The same graph with the two resource indices exchanged.
	if (!inverse.earlyActivated || !inverse.earlyHasBarrier) {
		std::printf("BUG orggraph-F1: expected the first-used buffer activated 1 with a barrier 1 (as in the control), got activated %d, "
			"barrier %d (the last-used buffer, which nothing overwrote, activated %d)\n",
			inverse.earlyActivated, inverse.earlyHasBarrier, inverse.lateActivated);
		return 1;
	}
	std::printf("PASS orggraph-F1\n");
	return 0;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return kBroken;
}
