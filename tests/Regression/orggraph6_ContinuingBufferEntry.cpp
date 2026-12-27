// Review round 6, orggraph6-F1. No device.
//
// A placed buffer whose contents continue from an earlier execution (PreparedBackingState::aliasContinues) enters from the state the
// ledger holds. When another occupant took its bytes since (an alias activation), its first use has to wait for that occupant. The body
// may be recorded already, from a plan made while nothing had taken the bytes, so the wait has to be in the entry barriers, which
// every submission records again. On a queue where only barriers order submissions (CompileQueue::orderRenderTargets, Vulkan),
// BackingStateAdmissionLedger::Prepare puts the wait in the body (beforePass), which an entry-only admission drops: nothing waits.
// Expected, from ExecutionState.h: "aliasContinues ... enters from the state the ledger holds, in its batch's entry barriers", and
// "beforePass and afterPass depend on the compiled graph alone".
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/GraphCompiler.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <memory>
#include <span>
#include <utility>
#include <vector>

using namespace org::compiler;
using A = rhi::ResourceAccessType;
using L = rhi::ResourceLayout;
using S = rhi::ResourceSyncState;

namespace {

struct Outcome {
	bool valid = false;
	bool untouchedEntry = false;  // nothing took the bytes: the entry waits for the buffer's own last use
	bool takenEntry = false;      // another occupant took them: the entry waits for everything before it
	bool body = false;            // the body recorded earlier waits for everything before it
};

bool WaitsForAll(const std::vector<rhi::TextureBarrier>& barriers, rhi::ResourceHandle handle) {
	return std::ranges::any_of(barriers, [&](const auto& barrier) { return barrier.texture == handle && barrier.beforeSync == S::All; });
}
bool WaitsForAll(const std::vector<rhi::BufferBarrier>& barriers, rhi::ResourceHandle handle) {
	return std::ranges::any_of(barriers, [&](const auto& barrier) { return barrier.buffer == handle && barrier.beforeSync == S::All; });
}

Outcome Run(bool texture, bool vulkanQueue) {
	const CompileResourceState write{static_cast<uint64_t>(A::UnorderedAccess), texture ? static_cast<uint64_t>(L::UnorderedAccess) : 0,
		static_cast<uint64_t>(S::ComputeShading), true};
	GraphCompileInput input;
	auto& structure = input.structure;
	structure.resourceIDs = {101};
	structure.resourceShapes = {{1, 1, texture}};
	structure.queues = {{0, true}};
	structure.queues[0].orderRenderTargets = vulkanQueue;
	CompilePass pass;
	pass.accesses = {{0u, true}};
	pass.entryStates = {CompileStateUse{0u, CompileRange{}, write}};
	structure.passes.push_back(std::move(pass));
	CompileWorkspace workspace;
	std::atomic_bool cancelled{false};
	const auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
	Outcome out;
	if (!graph || !graph->states.complete || graph->batches.size() != 1) return out;

	std::vector<PreparedBackingState> backings(1);
	auto& backing = backings[0];
	backing.graphResourceID = 101;
	backing.resource.index = 61;
	backing.resource.generation = 1;
	backing.shape = {1, 1, texture};
	backing.aliasPoolID = 7;
	backing.aliasSize = 65536;
	backing.aliasContinues = true;
	const CompileResourceState common{static_cast<uint64_t>(A::Common), texture ? static_cast<uint64_t>(L::Common) : 0, static_cast<uint64_t>(S::All), false};
	backing.regions = std::make_shared<const std::vector<PreparedStateRegion>>(std::vector<PreparedStateRegion>{{CompileRange{}, common}});
	const auto handle = backing.resource;

	// An execution of the frame before: the ledger holds the buffer's state from here on.
	BackingStateAdmissionLedger ledger;
	const auto first = ledger.Prepare(*graph, backings);
	if (first.batches.size() != 1) return out;
	ledger.CommitBatches(first.batches, backings, 0);
	if (!ledger.Holds(handle)) return out;

	// The body's plan (SynchronousAdmission::PreparePlan), then two submissions of it (PrepareAtSubmission: the entry alone).
	const auto body = ledger.Prepare(*graph, backings);
	const auto untouched = ledger.Prepare(*graph, backings, {}, true);
	const auto taken = ledger.Prepare(*graph, backings, std::span<const rhi::ResourceHandle>(&handle, 1), true);
	if (body.batches.size() != 1 || body.batches[0].beforePass.size() != 1 || untouched.batches.size() != 1 || taken.batches.size() != 1) return out;
	if (texture) {
		out.untouchedEntry = true;  // an unordered access texture in its own layout: not what this test asks
		out.takenEntry = WaitsForAll(taken.batches[0].textures, handle);
		out.body = WaitsForAll(body.batches[0].beforePass[0].textures, handle);
	} else {
		out.untouchedEntry = std::ranges::any_of(untouched.batches[0].buffers, [&](const auto& barrier) { return barrier.buffer == handle; });
		out.takenEntry = WaitsForAll(taken.batches[0].buffers, handle);
		out.body = WaitsForAll(body.batches[0].beforePass[0].buffers, handle);
	}
	out.valid = true;
	return out;
}

}  // namespace

int main() try {
	const auto d3d12Buffer = Run(false, false), vulkanTexture = Run(true, true), vulkanBuffer = Run(false, true);
	if (!d3d12Buffer.valid || !d3d12Buffer.untouchedEntry || !d3d12Buffer.takenEntry || !vulkanTexture.valid || !vulkanTexture.takenEntry
		|| !vulkanBuffer.valid || !vulkanBuffer.untouchedEntry) {
		std::printf("CONTROL broken: D3D12 buffer valid %d entry %d taken %d; Vulkan texture valid %d taken %d; Vulkan buffer valid %d entry %d\n",
			d3d12Buffer.valid, d3d12Buffer.untouchedEntry, d3d12Buffer.takenEntry, vulkanTexture.valid, vulkanTexture.takenEntry,
			vulkanBuffer.valid, vulkanBuffer.untouchedEntry);
		return 2;
	}
	std::printf("CONTROL ok\n");
	if (!vulkanBuffer.takenEntry && !vulkanBuffer.body) {
		std::printf("BUG orggraph6-F1: expected a barrier after the memory's other occupant in the entry (or in the recorded body), got none\n");
		return 1;
	}
	std::printf("PASS orggraph6-F1\n");
	return 0;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
