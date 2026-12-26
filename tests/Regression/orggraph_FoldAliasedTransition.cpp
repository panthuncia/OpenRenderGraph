// Review 2026-12-26, orggraph-F3. No device.
//
// FoldBarriersOfSkipped moves a skipped pass's barriers into the before batch of the next pass that runs. When that pass takes over the
// memory of a texture the skipped pass transitions, the old occupant's layout transition and the new occupant's discarding transition
// land in one barrier batch. The plan had them in two.
// Expected, from FoldBarriersOfSkipped's own comment: "barriers of one batch are unordered against each other", so it returns false for
// overlapping ranges of one resource. Two textures on the same bytes are the same case. Either refusing the fold or leaving the two in
// different batches, the old occupant's first, passes this test.
//
// Pass 0 renders to T1, pass 1 (skipped) samples T1, pass 2 renders to T2.
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/GraphCompiler.h"
#include "Render/RenderGraph/RhiExecution.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

using namespace org::compiler;
using A = rhi::ResourceAccessType;
using L = rhi::ResourceLayout;
using S = rhi::ResourceSyncState;
using Batches = std::vector<PreparedBatchBarriers::BeforePass>;

namespace {

CompileStateUse Use(uint32_t resource, A access, L layout, S sync, bool write) {
	return CompileStateUse{resource, CompileRange{},
		CompileResourceState{static_cast<uint64_t>(access), static_cast<uint64_t>(layout), static_cast<uint64_t>(sync), write}};
}

// The place of the first barrier on the texture in execution order (before 0, after 0, before 1, ...), or -1. from: where to start.
int Position(const Batches& before, const Batches& after, rhi::ResourceHandle texture, int from = 0) {
	for (int i = from; i < static_cast<int>(before.size()) * 2; ++i) {
		const auto& batch = i % 2 ? after[i / 2] : before[i / 2];
		if (std::ranges::any_of(batch.textures, [&](const auto& barrier) { return barrier.texture == texture; })) return i;
	}
	return -1;
}

struct Outcome {
	bool valid = false;       // the plan has T1's second transition ahead of T2's barrier, in another batch
	bool folded = false;      // FoldBarriersOfSkipped's answer
	bool sameBatch = false;   // T1's transition and T2's barrier in one batch, after the fold
};

Outcome Run(bool shared) {
	GraphCompileInput input;
	auto& structure = input.structure;
	structure.resourceIDs = {101, 102};
	structure.resourceShapes = {{1, 1, true}, {1, 1, true}};
	structure.queues = {{0, true}};
	const CompileStateUse uses[] = {
		Use(0, A::RenderTarget, L::RenderTarget, S::RenderTarget, true),
		Use(0, A::ShaderResource, L::ShaderResource, S::PixelShading, false),
		Use(1, A::RenderTarget, L::RenderTarget, S::RenderTarget, true),
	};
	for (uint32_t i = 0; i < 3; ++i) {
		CompilePass pass;
		pass.originalOrder = i;
		pass.preparedPassIndex = i;
		pass.accesses = {{uses[i].resource, uses[i].state.write}};
		pass.entryStates = {uses[i]};
		structure.passes.push_back(std::move(pass));
	}
	// As the alias planner orders the users of two occupants. The control keeps the edges, so only the memory differs.
	structure.placementEdges = {{0, 2}, {1, 2}};
	CompileWorkspace workspace;
	std::atomic_bool cancelled{false};
	const auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
	Outcome out;
	if (!graph || !graph->states.complete || graph->batches.size() != 1 || graph->batches[0].passes != std::vector<uint32_t>{0, 1, 2}) return out;

	const auto* heap = reinterpret_cast<const org::AliasHeapGeneration*>(uintptr_t{1});  // an identity only
	std::vector<PreparedBackingState> backings(2);
	for (uint32_t i = 0; i < 2; ++i) {
		backings[i].graphResourceID = 101 + i;
		backings[i].resource.index = 61 + i;
		backings[i].resource.generation = 1;
		backings[i].shape = {1, 1, true};
		backings[i].aliasHeapIdentity = heap;
		backings[i].aliasOffset = shared ? 0 : i * 65536;
		backings[i].aliasSize = 65536;
	}
	const auto first = backings[0].resource, second = backings[1].resource;
	const BackingStateAdmissionLedger ledger;
	const auto plan = ledger.Prepare(*graph, backings);
	if (plan.batches.size() != 1 || plan.batches[0].beforePass.size() != 3 || plan.batches[0].afterPass.size() != 3) return out;
	const auto& before = plan.batches[0].beforePass;
	const auto& after = plan.batches[0].afterPass;
	// T1's entry comes before pass 0. Its next barrier is the transition for the skipped pass.
	const int read = Position(before, after, first, 1), takeover = Position(before, after, second);
	out.valid = read > 0 && takeover > read;

	Batches foldedBefore, foldedAfter;
	size_t removed = 0;
	out.folded = FoldBarriersOfSkipped(before, after, {0, 1, 0}, foldedBefore, foldedAfter, removed);
	if (out.folded) {
		const int movedTakeover = Position(foldedBefore, foldedAfter, second);
		// The transition may also be left out by a fix. What must not happen is the same batch, or a later one.
		out.sameBatch = movedTakeover >= 0 && Position(foldedBefore, foldedAfter, first, movedTakeover) >= 0;
	}
	return out;
}

}  // namespace

int main() try {
	const auto apart = Run(false);
	const auto shared = Run(true);
	if (!apart.valid || !apart.folded || !shared.valid) {
		std::printf("CONTROL broken: textures apart: plan valid %d, folded %d; sharing memory: plan valid %d\n", apart.valid, apart.folded, shared.valid);
		return 2;
	}
	std::printf("CONTROL ok\n");
	if (shared.sameBatch) {
		std::printf("BUG orggraph-F3: expected the old occupant's transition in a batch before the new occupant's discard (as planned), "
			"got both in one unordered batch\n");
		return 1;
	}
	std::printf("PASS orggraph-F3\n");
	return 0;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
