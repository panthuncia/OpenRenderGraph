// Review 2026-12-26, orggraph-F2. No device.
//
// Two passes of one execution that write one buffer in the same state get no barrier between them, unless the state is unordered
// access: BackingStateAdmissionLedger::Prepare's intra-execution path asks NeedsWholeBufferBarrier alone, which says no for equal states.
// Between two executions the same pair does get one (the entry path adds "|| Writes(before) || Writes(after)").
// Expected, from the comment on NeedsEntryTextureBarrier in ExecutionState.cpp: "two render passes on one target, or two copies into one
// buffer, are not ordered by queue order alone". The same two passes need the same order whether an execution boundary lies between them.
//
// Render targets are left out: D3D12 orders them without a barrier, Vulkan does not (CompileQueue::orderRenderTargets, WaitGroupTests).
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/GraphCompiler.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

using namespace org::compiler;
using A = rhi::ResourceAccessType;
using S = rhi::ResourceSyncState;

namespace {

struct Outcome {
	bool valid = false;   // compiled to one batch of both passes, in order
	bool within = false;  // a barrier on the buffer before pass 1
	bool across = false;  // an entry barrier on it in the second execution
};

bool Names(const std::vector<rhi::BufferBarrier>& barriers, rhi::ResourceHandle buffer) {
	return std::ranges::any_of(barriers, [&](const auto& barrier) { return barrier.buffer == buffer; });
}

Outcome Run(uint64_t access, uint64_t sync) {
	const CompileResourceState state{access, 0, sync, true};
	GraphCompileInput input;
	auto& structure = input.structure;
	structure.resourceIDs = {101};
	structure.resourceShapes = {{1, 1, false}};
	structure.queues = {{0, true}};
	for (uint32_t i = 0; i < 2; ++i) {
		CompilePass pass;
		pass.originalOrder = i;
		pass.preparedPassIndex = i;
		pass.accesses = {{0u, true}};
		pass.entryStates = {CompileStateUse{0u, CompileRange{}, state}};
		structure.passes.push_back(std::move(pass));
	}
	CompileWorkspace workspace;
	std::atomic_bool cancelled{false};
	const auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
	Outcome out;
	if (!graph || !graph->states.complete || graph->batches.size() != 1 || graph->batches[0].passes != std::vector<uint32_t>{0, 1}) return out;

	std::vector<PreparedBackingState> backings(1);
	backings[0].graphResourceID = 101;
	backings[0].resource.index = 61;
	backings[0].resource.generation = 1;
	backings[0].shape = {1, 1, false};
	const CompileResourceState common{static_cast<uint64_t>(A::Common), 0, static_cast<uint64_t>(S::All), false};
	backings[0].regions = std::make_shared<const std::vector<PreparedStateRegion>>(
		std::vector<PreparedStateRegion>{{CompileRange{}, common}});

	BackingStateAdmissionLedger ledger;
	const auto first = ledger.Prepare(*graph, backings);
	if (first.batches.size() != 1 || first.batches[0].beforePass.size() != 2) return out;
	out.within = Names(first.batches[0].beforePass[1].buffers, backings[0].resource);
	ledger.CommitBatches(first.batches, backings, 0);
	const auto second = ledger.Prepare(*graph, backings);
	if (second.batches.size() != 1) return out;
	out.across = Names(second.batches[0].buffers, backings[0].resource);
	out.valid = true;
	return out;
}

}  // namespace

int main() try {
	const auto unordered = Run(static_cast<uint64_t>(A::UnorderedAccess), static_cast<uint64_t>(S::ComputeShading));
	if (!unordered.valid || !unordered.within || !unordered.across) {
		std::printf("CONTROL broken: unordered access valid %d, barrier within an execution %d, across executions %d\n", unordered.valid,
			unordered.within, unordered.across);
		return 2;
	}
	struct Case {
		const char* name;
		uint64_t access, sync;
	};
	const Case cases[] = {
		{"acceleration structure build (PassBuilder::AccelerationStructureBuild)",
			static_cast<uint64_t>(A::RaytracingAccelerationStructureWrite) | static_cast<uint64_t>(A::RaytracingAccelerationStructureRead),
			static_cast<uint64_t>(S::BuildRaytracingAccelerationStructure)},
		{"copy destination", static_cast<uint64_t>(A::CopyDest), static_cast<uint64_t>(S::Copy)},
	};
	Outcome outcomes[2];
	for (int i = 0; i < 2; ++i) {
		outcomes[i] = Run(cases[i].access, cases[i].sync);
		if (!outcomes[i].valid || !outcomes[i].across) {
			std::printf("CONTROL broken: %s valid %d, barrier across executions %d\n", cases[i].name, outcomes[i].valid, outcomes[i].across);
			return 2;
		}
	}
	std::printf("CONTROL ok\n");
	int result = 0;
	for (int i = 0; i < 2; ++i) {
		if (outcomes[i].within) continue;
		std::printf("BUG orggraph-F2: %s twice: expected a barrier before the second pass (as across two executions), got none\n", cases[i].name);
		result = 1;
	}
	if (!result) std::printf("PASS orggraph-F2\n");
	return result;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
