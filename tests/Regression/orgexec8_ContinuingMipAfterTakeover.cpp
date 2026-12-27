// Review round 8, orgexec-F1. No device.
//
// A frame-placed texture that two epochs use: the first epoch enters it from Undefined and writes mip 0, the later one
// continues it (PreparedBackingState::aliasContinues) and writes mip 1. Between two frames another transient takes the texture's
// bytes. In the next frame the first epoch discards mip 0 and becomes the occupant again, so the later epoch is not an alias
// activation. Mip 1 then enters from the state the ledger kept from the frame before, although its bytes were the other
// transient's in between: no discard, on memory that was never initialized for it.
// Expected, from ExecutionState.h (aliasContinues): "It enters from Undefined only when another occupant took its bytes since its
// last use". Mip 1's last use was before the other occupant.
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/GraphCompiler.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace org::compiler;
using A = rhi::ResourceAccessType;
using L = rhi::ResourceLayout;
using S = rhi::ResourceSyncState;

namespace {

constexpr uint64_t kTimeline = 9;

// Only an identity: the ledgers compare it and never read it.
alignas(16) unsigned char g_heap[16];

// A graph of one pass that writes one mip of one two-mip texture.
std::shared_ptr<const Schedule> WriteMip(uint64_t id, uint32_t mip) {
	const CompileResourceState write{static_cast<uint64_t>(A::UnorderedAccess), static_cast<uint64_t>(L::UnorderedAccess),
		static_cast<uint64_t>(S::ComputeShading), true};
	GraphCompileInput input;
	auto& structure = input.structure;
	structure.resourceIDs = {id};
	structure.resourceShapes = {{2, 1, true}};
	structure.queues = {{0, true}};
	CompilePass pass;
	pass.accesses = {{0u, true}};
	pass.entryStates = {CompileStateUse{0u, CompileRange{mip, 1, 0, 1}, write}};
	structure.passes.push_back(std::move(pass));
	CompileWorkspace workspace;
	std::atomic_bool cancelled{false};
	auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
	if (!graph || !graph->states.complete || graph->batches.size() != 1) throw std::runtime_error("a test graph did not compile to one batch");
	return graph;
}

PreparedBackingState Placed(uint64_t id, uint32_t handle, bool continues) {
	PreparedBackingState backing;
	backing.graphResourceID = id;
	backing.resource.index = handle;
	backing.resource.generation = 1;
	backing.shape = {2, 1, true};
	backing.aliasHeapIdentity = reinterpret_cast<const org::AliasHeapGeneration*>(g_heap);
	backing.aliasPoolID = 7;
	backing.aliasSize = 65536;
	backing.aliasContinues = continues;
	const CompileResourceState fresh{static_cast<uint64_t>(A::None), static_cast<uint64_t>(L::Undefined), static_cast<uint64_t>(S::None), false};
	backing.regions = std::make_shared<const std::vector<PreparedStateRegion>>(
		std::vector<PreparedStateRegion>{{CompileRange{0, 2, 0, 1}, fresh}});
	return backing;
}

struct Entry {
	bool activated = false;  // the alias ledger says another occupant took the bytes
	bool discards = false;   // the written mip enters from Undefined
};

// The ledgers of one device, used as SynchronousAdmission uses them.
struct Ledgers {
	BackingStateAdmissionLedger states;
	AliasAccessAdmissionLedger aliases;
	uint64_t value = 0;

	Entry Execute(const Schedule& graph, const PreparedBackingState& backing, uint32_t mip) {
		const std::vector<PreparedBackingState> backings{backing};
		const std::vector<ExecutionTimelinePoint> queues{{kTimeline, value}};
		std::vector<std::vector<ExecutionTimelinePoint>> waits(1);
		const auto activated = aliases.Resolve(graph, backings, queues, waits);
		const auto plan = states.Prepare(graph, backings, activated);
		if (plan.batches.size() != 1 || plan.batches[0].beforePass.size() != 1) throw std::runtime_error("an unexpected barrier plan");
		const auto discards = [&](const std::vector<rhi::TextureBarrier>& barriers) {
			return std::ranges::any_of(barriers, [&](const rhi::TextureBarrier& barrier) {
				return barrier.texture == backing.resource && barrier.range.baseMip <= mip && mip < barrier.range.baseMip + barrier.range.mipCount
					&& barrier.beforeLayout == L::Undefined && barrier.discard;
			});
		};
		const Entry entry{!activated.empty(), discards(plan.batches[0].textures) || discards(plan.batches[0].beforePass[0].textures)};
		states.CommitBatches(plan.batches, backings, 0);
		GraphExecutionTimeline execution;
		execution.batches.resize(1);
		execution.batches[0].signal = {kTimeline, ++value};
		aliases.Commit(graph, backings, execution);
		return entry;
	}
};

}  // namespace

int main() try {
	const auto writeMip0 = WriteMip(101, 0), writeMip1 = WriteMip(101, 1), writeOther = WriteMip(102, 0);
	const auto first = Placed(101, 61, false), later = Placed(101, 61, true), other = Placed(102, 62, false);

	// Control: the first epoch does not run in the second frame. The later epoch itself takes the bytes back and discards mip 1.
	Ledgers skipped;
	skipped.Execute(*writeMip0, first, 0);
	skipped.Execute(*writeMip1, later, 1);
	skipped.Execute(*writeOther, other, 0);
	const auto alone = skipped.Execute(*writeMip1, later, 1);

	// The case: the first epoch runs, and takes the bytes back with mip 0.
	Ledgers ledgers;
	ledgers.Execute(*writeMip0, first, 0);
	ledgers.Execute(*writeMip1, later, 1);
	ledgers.Execute(*writeOther, other, 0);
	const auto mip0 = ledgers.Execute(*writeMip0, first, 0);
	const auto mip1 = ledgers.Execute(*writeMip1, later, 1);

	if (!alone.activated || !alone.discards || !mip0.activated || !mip0.discards || mip1.activated) {
		std::printf("CONTROL broken: later epoch alone: activated %d discards %d; first epoch: activated %d discards %d; later epoch after it: activated %d\n",
			alone.activated, alone.discards, mip0.activated, mip0.discards, mip1.activated);
		return 2;
	}
	std::printf("CONTROL ok\n");
	if (!mip1.discards) {
		std::printf("BUG orgexec-F1: expected mip 1 to enter from Undefined after another transient used its bytes, got its state of the frame before\n");
		return 1;
	}
	std::printf("PASS orgexec-F1\n");
	return 0;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
