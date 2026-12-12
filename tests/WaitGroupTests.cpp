// Order and barriers of the compiler (no device): which reads share a state step, which passes wait together, which passes keep
// their order when the others are shuffled, and a check of the barriers the admission plans against a model of what each use needs.
#include "ScheduleChecks.h"
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/RhiExecution.h"

#include <cstdio>
#include <random>

using namespace org::compiler;
using A = rhi::ResourceAccessType;
using L = rhi::ResourceLayout;
using S = rhi::ResourceSyncState;

namespace {
int failures = 0;
#define CHECK(condition) \
	do { \
		if (!(condition)) { \
			std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures; \
		} \
	} while (false)

CompileResourceState State(A access, L layout, S sync, bool write = false) {
	return {static_cast<uint64_t>(access), static_cast<uint64_t>(layout), static_cast<uint64_t>(sync), write};
}
const CompileResourceState kWrite = State(A::UnorderedAccess, L::UnorderedAccess, S::ComputeShading, true);
const CompileResourceState kTarget = State(A::RenderTarget, L::RenderTarget, S::RenderTarget, true);
const CompileResourceState kPixel = State(A::ShaderResource, L::ShaderResource, S::PixelShading);
const CompileResourceState kCompute = State(A::ShaderResource, L::ShaderResource, S::ComputeShading);
const CompileResourceState kCopy = State(A::CopySource, L::CopySource, S::Copy);
const CompileResourceState kIndirect = State(A::IndirectArgument, L::Common, S::ExecuteIndirect);

struct Graph {
	GraphCompileInput input;
	std::shared_ptr<const Schedule> schedule;

	uint32_t Resource(CompileResourceShape shape = {1, 1, true}) {
		input.structure.resourceIDs.push_back(input.structure.resourceIDs.size() + 1);
		input.structure.resourceShapes.push_back(shape);
		return static_cast<uint32_t>(input.structure.resourceIDs.size() - 1);
	}
	struct Use {
		uint32_t resource;
		CompileResourceState state;
		CompileRange range{};
	};
	uint32_t Pass(std::initializer_list<Use> uses, uint32_t queue = 0) { return Pass(std::vector<Use>(uses), queue); }
	uint32_t Pass(const std::vector<Use>& uses, uint32_t queue = 0) {
		CompilePass pass;
		pass.originalOrder = static_cast<uint32_t>(input.structure.passes.size());
		pass.preparedPassIndex = pass.originalOrder;
		pass.compatibleQueueSlots = {queue};
		pass.preferredQueueSlot = queue;
		for (const auto& use : uses) {
			pass.accesses.push_back({use.resource, use.state.write});
			pass.entryStates.push_back({use.resource, use.range, use.state});
		}
		input.structure.passes.push_back(std::move(pass));
		return static_cast<uint32_t>(input.structure.passes.size() - 1);
	}
	const Schedule& Compile() {
		NormalizeCompileInput(input);
		CompileWorkspace workspace;
		std::atomic_bool cancelled{false};
		const auto owned = std::make_shared<const GraphCompileInput>(input);
		schedule = CompileGraph(owned, workspace, cancelled);
		const auto order = ValidateSymbolicSchedule(*owned, *schedule), states = ValidateSymbolicStates(*owned, *schedule);
		if (!order.empty() || !states.empty()) std::printf("schedule: %s, states: %s (%s)\n", order.c_str(), states.c_str(), schedule->states.fallbackReason.c_str());
		CHECK(order.empty() && states.empty() && schedule->states.complete);
		CHECK(CheckConflicts(*schedule) && CheckStates(*schedule));
		return *schedule;
	}
};

// What the GPU has done to one mip of one slice, and what it can see of it.
struct Cell {
	uint64_t layout = 0;
	bool written = false;
	uint64_t writeSync = 0, writeAccess = 0;  // the last write
	uint64_t seenSync = 0, seenAccess = 0;    // the stages and accesses that see it
	struct Read {
		uint64_t sync;
		uint64_t orderedBefore;  // the stages that wait for it
	};
	std::vector<Read> reads;  // since the last write
};

// Runs a one-queue schedule's passes with the barriers the admission plans for them. False when a use finds a layout it did not ask
// for, reads what it cannot see, or overtakes a use it has to wait for. skips: the passes that do not run, whose barriers go to the
// next pass that does. Empty: every pass runs.
bool BarriersCover(const Schedule& graph, size_t& barrierBatches, const std::vector<uint8_t>& skips = {}) {
	const auto& structure = *graph.structure;
	std::vector<PreparedBackingState> backings;
	for (uint32_t resource = 0; resource < structure.resourceIDs.size(); ++resource) {
		const auto& shape = structure.resourceShapes[resource];
		PreparedBackingState backing;
		backing.graphResourceID = structure.resourceIDs[resource];
		backing.resource.index = resource + 10;
		backing.resource.generation = 1;
		backing.shape = shape;
		backing.regions = std::make_shared<const std::vector<PreparedStateRegion>>(std::vector<PreparedStateRegion>{
			{{0, shape.mips, 0, shape.slices}, State(A::Common, L::Common, S::All)}});
		backings.push_back(std::move(backing));
	}
	BackingStateAdmissionLedger ledger;
	const auto plan = ledger.Prepare(graph, backings);
	std::vector<std::vector<Cell>> cells;
	for (const auto& shape : structure.resourceShapes) {
		cells.emplace_back(size_t{shape.mips} * shape.slices);
		for (auto& cell : cells.back()) cell.layout = shape.hasLayout ? static_cast<uint64_t>(L::Common) : 0;
	}
	bool ok = true;
	// Barriers of one batch do not see each other: each starts from what the cell was before the batch.
	const auto barriers = [&](const std::vector<rhi::TextureBarrier>& textures, const std::vector<rhi::BufferBarrier>& buffers) {
		if (textures.empty() && buffers.empty()) return;
		++barrierBatches;
		const auto before = cells;
		const auto apply = [&](uint32_t resource, uint32_t mip, uint32_t slice, uint64_t beforeSync, uint64_t beforeAccess, uint64_t afterSync,
								uint64_t afterAccess, uint64_t beforeLayout, uint64_t afterLayout, bool texture) {
			const auto index = size_t{slice} * structure.resourceShapes[resource].mips + mip;
			const auto& from = before[resource][index];
			auto& cell = cells[resource][index];
			if (texture && from.layout != beforeLayout) ok = false;
			const bool everything = (beforeSync & static_cast<uint64_t>(S::All)) != 0;
			if (from.written && (everything || (!(from.writeSync & ~beforeSync) && !(from.writeAccess & ~beforeAccess)) || (from.seenSync & beforeSync))) {
				cell.seenSync |= afterSync;
				cell.seenAccess |= afterAccess;
			} else if (from.written && texture && beforeLayout != afterLayout) ok = false;
			for (size_t read = 0; read < from.reads.size(); ++read)
				if (everything || ((from.reads[read].sync | from.reads[read].orderedBefore) & beforeSync)) cell.reads[read].orderedBefore |= afterSync;
			if (texture) cell.layout = afterLayout;
		};
		for (const auto& barrier : textures)
			for (uint32_t slice = barrier.range.baseLayer; slice < barrier.range.baseLayer + barrier.range.layerCount; ++slice)
				for (uint32_t mip = barrier.range.baseMip; mip < barrier.range.baseMip + barrier.range.mipCount; ++mip)
					apply(barrier.texture.index - 10, mip, slice, static_cast<uint64_t>(barrier.beforeSync), barrier.beforeAccess,
						static_cast<uint64_t>(barrier.afterSync), barrier.afterAccess, static_cast<uint64_t>(barrier.beforeLayout),
						static_cast<uint64_t>(barrier.afterLayout), true);
		for (const auto& barrier : buffers)
			apply(barrier.buffer.index - 10, 0, 0, static_cast<uint64_t>(barrier.beforeSync), barrier.beforeAccess,
				static_cast<uint64_t>(barrier.afterSync), barrier.afterAccess, 0, 0, false);
	};
	for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
		auto planned = plan.batches[batch];
		if (!skips.empty()) {
			std::vector<uint8_t> skipped;
			for (const auto pass : graph.batches[batch].passes) skipped.push_back(skips[pass]);
			decltype(planned.beforePass) before, after;
			size_t removed = 0;
			if (FoldBarriersOfSkipped(planned.beforePass, planned.afterPass, skipped, before, after, removed)) {
				planned.beforePass = std::move(before);
				planned.afterPass = std::move(after);
			}
		}
		barriers(planned.textures, planned.buffers);
		barriers(planned.acquired, {});
		for (uint32_t position = 0; position < graph.batches[batch].passes.size(); ++position) {
			barriers(planned.beforePass[position].textures, planned.beforePass[position].buffers);
			const auto pass = graph.batches[batch].passes[position];
			static const std::vector<CompileStateUse> none;
			for (const auto& use : skips.empty() || !skips[pass] ? structure.passes[pass].entryStates : none) {
				const auto& shape = structure.resourceShapes[use.resource];
				for (uint32_t slice = use.range.slice; slice < use.range.slice + use.range.slices; ++slice)
					for (uint32_t mip = use.range.mip; mip < use.range.mip + use.range.mips; ++mip) {
						auto& cell = cells[use.resource][size_t{slice} * shape.mips + mip];
						if (shape.hasLayout && cell.layout != use.state.layout) ok = false;
						// The admission makes no barrier between two writes in one state, except of unordered access.
						const bool same = use.state.write && cell.reads.empty() && use.state.sync == cell.writeSync
							&& use.state.access == cell.writeAccess && use.state.access != kWrite.access;
						if (cell.written && !same && ((use.state.sync & ~cell.seenSync) || (use.state.access & ~cell.seenAccess))) ok = false;
						if (use.state.write) {
							for (const auto& read : cell.reads) if (use.state.sync & ~read.orderedBefore) ok = false;
							cell.reads.clear();
							cell.written = true;
							cell.writeSync = use.state.sync;
							cell.writeAccess = use.state.access;
							cell.seenSync = cell.seenAccess = 0;
						} else cell.reads.push_back({use.state.sync, 0});
					}
			}
			barriers(planned.afterPass[position].textures, planned.afterPass[position].buffers);
		}
	}
	return ok;
}

void ReadGroups() {
	{
		Graph graph;
		const auto texture = graph.Resource();
		graph.Pass({{texture, kTarget}});
		const auto first = graph.Pass({{texture, kPixel}});
		const auto second = graph.Pass({{texture, kCompute}});
		const auto next = graph.Pass({{texture, kWrite}});
		const auto& schedule = graph.Compile();
		const auto& steps = schedule.states.steps;
		CHECK(steps.size() == 3);
		if (steps.size() != 3) return;
		// One step for both reads, with both stages. The write waits for both.
		CHECK(steps[1].pass == first && steps[1].lastPass == second);
		CHECK(steps[1].after.sync == (kPixel.sync | kCompute.sync) && steps[1].after.layout == kPixel.layout);
		CHECK(steps[2].pass == next && steps[2].before == steps[1].after && steps[2].previousPass == second);
		CHECK((schedule.barrierPositionByPass == std::vector<uint32_t>{0, 1, 1, 3}));
		size_t batches = 0;
		CHECK(BarriersCover(schedule, batches));
	}
	{
		// Another layout, or another queue: a step of its own, in order.
		Graph layouts;
		const auto texture = layouts.Resource();
		layouts.Pass({{texture, kTarget}});
		layouts.Pass({{texture, kPixel}});
		layouts.Pass({{texture, kCopy}});
		CHECK(layouts.Compile().states.steps.size() == 3);
		CHECK((layouts.schedule->barrierPositionByPass == std::vector<uint32_t>{0, 1, 2}));
		Graph queues;
		queues.input.structure.queues = {{0, true}, {0, true}};
		const auto shared = queues.Resource();
		queues.Pass({{shared, kTarget}});
		queues.Pass({{shared, kCompute}});
		queues.Pass({{shared, kCompute}}, 1);
		CHECK(queues.Compile().states.steps.size() == 3 && queues.schedule->relativeWaits.size() == 1);
	}
	{
		// Reads of a buffer with nothing in common but being reads.
		Graph graph;
		const auto buffer = graph.Resource({1, 1, false});
		graph.Pass({{buffer, kWrite}});
		graph.Pass({{buffer, kIndirect}});
		graph.Pass({{buffer, kCopy}});
		const auto& schedule = graph.Compile();
		CHECK(schedule.states.steps.size() == 2 && schedule.states.steps.back().after.access == (kIndirect.access | kCopy.access));
		size_t batches = 0;
		CHECK(BarriersCover(schedule, batches) && batches == 1);
	}
}

void WaitGroups() {
	// Two independent chains, one pass of each in turn: each pair waits once.
	Graph graph;
	const auto a = graph.Resource(), b = graph.Resource();
	graph.Pass({{a, kTarget}});
	graph.Pass({{b, kWrite}});
	graph.Pass({{a, kPixel}});
	graph.Pass({{b, kCompute}});
	graph.Pass({{a, kTarget}});
	graph.Pass({{b, kWrite}});
	const auto& schedule = graph.Compile();
	CHECK((schedule.barrierPositionByPass == std::vector<uint32_t>{0, 0, 2, 2, 4, 4}));
	size_t batches = 0;
	CHECK(BarriersCover(schedule, batches) && batches == 3);

	// An authored edge and memory shared with an earlier pass's resource keep a pass's barriers where it is.
	Graph edges;
	const auto c = edges.Resource(), d = edges.Resource(), e = edges.Resource();
	edges.Pass({{c, kTarget}});
	edges.Pass({{d, kTarget}});
	edges.Pass({{e, kTarget}});
	edges.input.structure.explicitEdges = {{0, 1}};
	edges.input.structure.placementEdges = {{1, 2}};
	CHECK((edges.Compile().barrierPositionByPass == std::vector<uint32_t>{0, 1, 2}));
}

void RandomGraphs() {
	std::mt19937 random(0x0a7e);
	std::mt19937_64 seeds(0x0a7e);
	size_t shared = 0, hoisted = 0;
	for (uint32_t iteration = 0; iteration < 400; ++iteration) {
		Graph graph;
		const bool queues = iteration % 4 == 3;
		if (queues) graph.input.structure.queues = {{0, true}, {0, true}};
		for (uint32_t i = 0; i < 8; ++i) graph.Resource(i < 3 ? CompileResourceShape{1, 1, false} : CompileResourceShape{1 + i % 3, 1 + i % 2, true});
		for (uint32_t i = 0; i < 24; ++i) {
			std::vector<Graph::Use> uses;
			for (uint32_t use = random() % 4; use-- > 0;) {
				const auto resource = random() % 8;
				if (std::ranges::any_of(uses, [&](const auto& other) { return other.resource == resource; })) continue;
				const auto& shape = graph.input.structure.resourceShapes[resource];
				static const std::array textures{kTarget, kWrite, kPixel, kCompute, kPixel, kCompute, kCopy};
				static const std::array buffers{kWrite, kCompute, kPixel, kIndirect, kCopy};
				CompileRange range{random() % shape.mips, 1, random() % shape.slices, 1};
				if (random() % 2) range = {0, shape.mips, 0, shape.slices};
				uses.push_back({resource, shape.hasLayout ? textures[random() % textures.size()] : buffers[random() % buffers.size()], range});
			}
			graph.Pass(uses, queues ? random() % 2 : 0);
			graph.input.structure.passes.back().recordAtExecution = random() % 6 == 0;
			graph.input.structure.passes.back().keepOrder = random() % 8 == 0;
		}
		// Every other graph shuffled: CheckConflicts then has the conflicting passes in authored order, and the barriers cover the new one.
		if (iteration % 2) graph.input.structure.shuffleSeed = seeds();
		const auto& schedule = graph.Compile();
		for (const auto& step : schedule.states.steps) shared += step.lastPass != step.pass;
		for (uint32_t pass = 0; pass < schedule.positionByPass.size(); ++pass) hoisted += schedule.barrierPositionByPass[pass] != schedule.positionByPass[pass];
		size_t batches = 0;
		if (!queues) {
			CHECK(BarriersCover(schedule, batches));
			std::vector<uint8_t> skips(schedule.positionByPass.size());
			for (auto& skip : skips) skip = random() % 3 == 0;
			CHECK(BarriersCover(schedule, batches, skips));
		}
		if (failures) { std::printf("iteration %u\n", iteration); return; }
	}
	CHECK(shared > 100 && hoisted > 100);
}

// Whether `first` runs before `second` on a one-queue schedule.
bool Before(const Schedule& graph, uint32_t first, uint32_t second) {
	return std::pair{graph.batchByPass[first], graph.positionByPass[first]} < std::pair{graph.batchByPass[second], graph.positionByPass[second]};
}

void KeptOrder() {
	// Passes with nothing in common but that some keep their order.
	size_t moved = 0;
	for (uint64_t seed = 0; seed < 50; ++seed) {
		Graph graph;
		graph.input.structure.shuffleSeed = seed;
		std::vector<uint32_t> kept;
		for (uint32_t i = 0; i < 12; ++i) {
			const auto pass = graph.Pass({{graph.Resource(), kTarget}});
			if (i % 3) continue;
			graph.input.structure.passes[pass].keepOrder = true;
			kept.push_back(pass);
		}
		// An authored edge turns two of the kept passes around.
		graph.input.structure.explicitEdges = {{kept[2], kept[1]}};
		std::swap(kept[1], kept[2]);
		const auto& schedule = graph.Compile();
		for (size_t i = 1; i < kept.size(); ++i) CHECK(Before(schedule, kept[i - 1], kept[i]));
		for (uint32_t i = 1; i < 12; ++i) moved += seed && Before(schedule, i, i - 1);
		// A pass that keeps its order waits for the one before it, so it starts a wait group.
		CHECK(schedule.barrierPositionByPass[kept[1]] > schedule.positionByPass[kept[0]]);
		Graph again;
		again.input = graph.input;
		CHECK(again.Compile().topologicalOrder == schedule.topologicalOrder);
	}
	CHECK(moved > 100);
}

// The checks refuse what they are there to find.
void BrokenPlans() {
	Graph graph;
	const auto texture = graph.Resource();
	graph.Pass({{texture, kTarget}});
	graph.Pass({{texture, kPixel}});
	graph.Pass({{texture, kCompute}});
	const auto& schedule = graph.Compile();
	size_t batches = 0;
	auto early = schedule;
	early.barrierPositionByPass[1] = 0;
	CHECK(!ValidateSymbolicSchedule(graph.input, early).empty() && !BarriersCover(early, batches));
	auto narrow = schedule;
	narrow.states.steps[1].after.sync = kPixel.sync;
	CHECK(!ValidateSymbolicStates(graph.input, narrow).empty() && !CheckStates(narrow) && !BarriersCover(narrow, batches));
	auto wide = schedule;
	wide.states.steps[1].after.sync |= static_cast<uint64_t>(S::Copy);
	CHECK(!ValidateSymbolicStates(graph.input, wide).empty());
}
}

int main() {
	ReadGroups();
	WaitGroups();
	RandomGraphs();
	KeptOrder();
	BrokenPlans();
	if (failures) return 1;
	std::puts("wait groups: ok");
	return 0;
}
