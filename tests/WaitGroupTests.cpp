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
const CompileResourceState kCopyWrite = State(A::CopyDest, L::CopyDest, S::Copy, true);
const CompileResourceState kDepth = State(A::DepthReadWrite, L::DepthReadWrite, S::DepthStencil, true);
const CompileResourceState kIndirect = State(A::IndirectArgument, L::Common, S::ExecuteIndirect);

// As a buffer has it: no layout.
CompileResourceState StateOfBuffer(CompileResourceState state) {
	state.layout = 0;
	return state;
}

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
	uint32_t writeBatch = 0;
	uint64_t seenSync = 0, seenAccess = 0;    // the stages and accesses that see it
	struct Read {
		uint64_t sync;
		uint64_t orderedBefore;  // the stages that wait for it
		uint32_t batch;
	};
	std::vector<Read> reads;  // since the last write
};

// Runs a schedule's passes with the barriers the admission plans for them. False when a use finds a layout it did not ask for, reads
// what it cannot see, or overtakes a use it has to wait for. A queue knows its own uses: those of another queue are ordered by a
// timeline wait, which also orders what that queue ran before. skips: the passes that do not run, whose barriers go to the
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
	std::vector<std::vector<Cell>> empty;
	for (const auto& shape : structure.resourceShapes) {
		empty.emplace_back(size_t{shape.mips} * shape.slices);
		for (auto& cell : empty.back()) cell.layout = shape.hasLayout ? static_cast<uint64_t>(L::Common) : 0;
	}
	std::vector<std::vector<std::vector<Cell>>> cellsByQueue(structure.queues.size(), empty);
	// The batches a batch starts after because a timeline wait says so.
	std::vector<std::vector<bool>> waited(graph.batches.size(), std::vector<bool>(graph.batches.size()));
	for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
		const auto take = [&](uint32_t from) { for (uint32_t i = 0; i < batch; ++i) if (waited[from][i]) waited[batch][i] = true; };
		for (uint32_t earlier = 0; earlier < batch; ++earlier) if (graph.batches[earlier].queue == graph.batches[batch].queue) take(earlier);
		for (const auto& wait : graph.relativeWaits) {
			if (wait.consumerBatch != batch) continue;
			for (uint32_t i = 0; i <= wait.producerBatch; ++i)
				if (graph.batches[i].queue == graph.batches[wait.producerBatch].queue) { waited[batch][i] = true; take(i); }
		}
	}
	bool ok = true;
	uint32_t queue = 0, running = 0;
	// Barriers of one batch do not see each other: each starts from what the cell was before the batch.
	const auto barriers = [&](const std::vector<rhi::TextureBarrier>& textures, const std::vector<rhi::BufferBarrier>& buffers) {
		if (textures.empty() && buffers.empty()) return;
		++barrierBatches;
		auto& cells = cellsByQueue[queue];
		const auto before = cells;
		const auto apply = [&](uint32_t resource, uint32_t mip, uint32_t slice, uint64_t beforeSync, uint64_t beforeAccess, uint64_t afterSync,
								uint64_t afterAccess, uint64_t beforeLayout, uint64_t afterLayout, bool texture, bool acquire) {
			const auto index = size_t{slice} * structure.resourceShapes[resource].mips + mip;
			const auto& from = before[resource][index];
			auto& cell = cells[resource][index];
			// An acquire repeats the other queue's release.
			if (texture && from.layout != (acquire ? afterLayout : beforeLayout)) ok = false;
			const bool everything = (beforeSync & static_cast<uint64_t>(S::All)) != 0;
			if (from.written && (everything || waited[running][from.writeBatch] || (!(from.writeSync & ~beforeSync) && !(from.writeAccess & ~beforeAccess)) || (from.seenSync & beforeSync))) {
				cell.seenSync |= afterSync;
				cell.seenAccess |= afterAccess;
			} else if (from.written && texture && beforeLayout != afterLayout) ok = false;
			for (size_t read = 0; read < from.reads.size(); ++read)
				if (everything || waited[running][from.reads[read].batch] || ((from.reads[read].sync | from.reads[read].orderedBefore) & beforeSync)) cell.reads[read].orderedBefore |= afterSync;
			if (texture) for (auto& other : cellsByQueue) other[resource][index].layout = afterLayout;
		};
		for (const auto& barrier : textures)
			for (uint32_t slice = barrier.range.baseLayer; slice < barrier.range.baseLayer + barrier.range.layerCount; ++slice)
				for (uint32_t mip = barrier.range.baseMip; mip < barrier.range.baseMip + barrier.range.mipCount; ++mip)
					apply(barrier.texture.index - 10, mip, slice, static_cast<uint64_t>(barrier.beforeSync), barrier.beforeAccess,
						static_cast<uint64_t>(barrier.afterSync), barrier.afterAccess, static_cast<uint64_t>(barrier.beforeLayout),
						static_cast<uint64_t>(barrier.afterLayout), true, barrier.queueOwnership == rhi::QueueOwnership::Acquire);
		// The backends drop a buffer's change of owner: its queues share it.
		for (const auto& barrier : buffers) if (barrier.queueOwnership == rhi::QueueOwnership::None)
			apply(barrier.buffer.index - 10, 0, 0, static_cast<uint64_t>(barrier.beforeSync), barrier.beforeAccess,
				static_cast<uint64_t>(barrier.afterSync), barrier.afterAccess, 0, 0, false, false);
	};
	for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
		auto planned = plan.batches[batch];
		queue = graph.batches[batch].queue;
		running = batch;
		if (!skips.empty()) {
			std::vector<uint8_t> skipped;
			for (const auto pass : graph.batches[batch].passes) skipped.push_back(skips[pass]);
			decltype(planned.beforePass) before, after;
			size_t removed = 0;
			if (FoldBarriersOfSkipped(planned.beforePass, planned.afterPass, skipped, before, after, removed, nullptr,
					structure.queues[queue].orderRenderTargets)) {
				planned.beforePass = std::move(before);
				planned.afterPass = std::move(after);
			}
		}
		barriers(planned.textures, planned.buffers);
		barriers(planned.acquired, {});
		for (uint32_t position = 0; position < graph.batches[batch].passes.size(); ++position) {
			barriers(planned.beforePass[position].acquires, {});
			barriers(planned.beforePass[position].textures, planned.beforePass[position].buffers);
			const auto pass = graph.batches[batch].passes[position];
			static const std::vector<CompileStateUse> none;
			for (const auto& use : skips.empty() || !skips[pass] ? structure.passes[pass].entryStates : none) {
				const auto& shape = structure.resourceShapes[use.resource];
				for (uint32_t slice = use.range.slice; slice < use.range.slice + use.range.slices; ++slice)
					for (uint32_t mip = use.range.mip; mip < use.range.mip + use.range.mips; ++mip) {
						const auto index = size_t{slice} * shape.mips + mip;
						auto& cell = cellsByQueue[queue][use.resource][index];
						if (shape.hasLayout && cell.layout != use.state.layout) ok = false;
						// Render targets are in order without a barrier, where the queue says so.
						const bool same = use.state.write && cell.reads.empty() && use.state.sync == cell.writeSync
							&& use.state.access == cell.writeAccess && use.state.access == kTarget.access && !structure.queues[queue].orderRenderTargets;
						if (cell.written && !same && !waited[batch][cell.writeBatch] && ((use.state.sync & ~cell.seenSync) || (use.state.access & ~cell.seenAccess))) ok = false;
						if (use.state.write) {
							for (const auto& read : cell.reads) if (!waited[batch][read.batch] && (use.state.sync & ~read.orderedBefore)) ok = false;
							// What another queue did before is ordered before this write, so what waits for the write waits for that too.
							for (auto& other : cellsByQueue) other[use.resource][index] = {.layout = other[use.resource][index].layout};
							cell.written = true;
							cell.writeSync = use.state.sync;
							cell.writeAccess = use.state.access;
							cell.writeBatch = batch;
							cell.seenSync = cell.seenAccess = 0;
						} else cell.reads.push_back({use.state.sync, 0, batch});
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
		for (auto& queue : graph.input.structure.queues) queue.orderRenderTargets = iteration % 3 == 0;
		for (uint32_t i = 0; i < 8; ++i) graph.Resource(i < 3 ? CompileResourceShape{1, 1, false} : CompileResourceShape{1 + i % 3, 1 + i % 2, true});
		for (uint32_t i = 0; i < 24; ++i) {
			std::vector<Graph::Use> uses;
			for (uint32_t use = random() % 4; use-- > 0;) {
				const auto resource = random() % 8;
				if (std::ranges::any_of(uses, [&](const auto& other) { return other.resource == resource; })) continue;
				const auto& shape = graph.input.structure.resourceShapes[resource];
				static const std::array textures{kTarget, kWrite, kPixel, kCompute, kPixel, kCompute, kCopy, kCopyWrite, kDepth};
				static const std::array buffers{kWrite, kCompute, kPixel, kIndirect, kCopy, kCopyWrite};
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
		// The same for the order by level, under a limit on memory.
		else if (iteration % 8 >= 4) {
			graph.input.structure.orderByLevel = true;
			for (uint32_t i = 0; i < 8; ++i) graph.input.structure.transients.push_back({random() % 3 * 1024, random() % 2});
		}
		const auto& schedule = graph.Compile();
		CHECK(schedule.transientPeak <= schedule.authoredTransientPeak + schedule.authoredTransientPeak / 20);
		for (const auto& step : schedule.states.steps) shared += step.lastPass != step.pass;
		for (uint32_t pass = 0; pass < schedule.positionByPass.size(); ++pass) hoisted += schedule.barrierPositionByPass[pass] != schedule.positionByPass[pass];
		size_t batches = 0;
		CHECK(BarriersCover(schedule, batches));
		if (!queues) {
			std::vector<uint8_t> skips(schedule.positionByPass.size());
			for (auto& skip : skips) skip = random() % 3 == 0;
			CHECK(BarriersCover(schedule, batches, skips));
		}
		if (failures) { std::printf("iteration %u\n", iteration); return; }
	}
	CHECK(shared > 100 && hoisted > 100);
}

// What a queue does with a buffer between two uses on another queue. Reads on different queues do not wait for each other, so the
// other queue's timeline does not order the two uses.
void BuffersAcrossQueues() {
	const auto queues = [](Graph& graph) {
		graph.input.structure.queues = {{0, true}, {0, true}};
		return graph.Resource({1, 1, false});
	};
	size_t batches = 0;
	{
		// The write waits for the read on its own queue, not only for the last one.
		Graph graph;
		const auto buffer = queues(graph);
		graph.Pass({{buffer, kWrite}});
		// In a batch of its own, or the other queue would wait for it along with the first write.
		graph.input.structure.passes[graph.Pass({{buffer, kPixel}})].recordAtExecution = true;
		graph.Pass({{buffer, kCompute}}, 1);
		graph.Pass({{buffer, kWrite}});
		CHECK(BarriersCover(graph.Compile(), batches));
	}
	{
		// The second read sees what its own queue wrote.
		Graph graph;
		const auto buffer = queues(graph);
		graph.Pass({{buffer, kWrite}}, 1);
		graph.Pass({{buffer, kPixel}});
		graph.Pass({{buffer, kCompute}}, 1);
		CHECK(BarriersCover(graph.Compile(), batches));
	}
	{
		// Each queue's first use has to see what earlier executions did: it waits for their queues, and for its own.
		Graph graph;
		const auto buffer = queues(graph);
		graph.Pass({{buffer, kPixel}});
		graph.Pass({{buffer, kCompute}}, 1);
		const auto& schedule = graph.Compile();
		CHECK(schedule.incomingBoundaryAccessesByBatch[0].size() == 1 && schedule.incomingBoundaryAccessesByBatch[1].size() == 1);
		PreparedBackingState backing;
		backing.graphResourceID = 1;
		backing.resource = {10, 1};
		backing.shape = {1, 1, false};
		const auto waitsForAll = [](const std::vector<rhi::BufferBarrier>& barriers, const CompileResourceState& use) {
			return std::ranges::any_of(barriers, [&](const auto& barrier) {
				return barrier.queueOwnership == rhi::QueueOwnership::None && barrier.beforeSync == S::All && barrier.beforeAccess == A::Common
					&& static_cast<uint64_t>(barrier.afterSync) == use.sync && static_cast<uint64_t>(barrier.afterAccess) == use.access;
			});
		};
		BackingStateAdmissionLedger ledger;
		CHECK(waitsForAll(ledger.Prepare(schedule, std::span(&backing, 1)).batches[1].beforePass[0].buffers, kCompute));
		// The ledger knows the last use alone. After a read on the other queue, this one may have uses of its own it has to wait for.
		ledger.SeedUniform(backing.resource, backing.shape, StateOfBuffer(kCompute), 1);
		CHECK(waitsForAll(ledger.Prepare(schedule, std::span(&backing, 1)).batches[0].buffers, kPixel));
	}
}

// A read of one mip widens the step it shares with another mip, which a write has left by then. The write still waits for the whole
// step: an entry that finds the texture in that state already has no barrier, so nothing else waits for the earlier execution's reads.
void StepWidenedAfterItWasLeft() {
	Graph graph;
	const auto texture = graph.Resource({2, 1, true});
	graph.Pass({{texture, kPixel, {0, 2, 0, 1}}});
	const auto write = graph.Pass({{texture, kWrite, {0, 1, 0, 1}}});
	graph.Pass({{texture, kCompute, {1, 1, 0, 1}}});
	const auto& schedule = graph.Compile();
	const uint64_t both = kPixel.sync | kCompute.sync;
	CHECK(schedule.states.steps.size() == 2 && schedule.states.steps[0].after.sync == both);
	PreparedBackingState backing;
	backing.graphResourceID = 1;
	backing.resource = {10, 1};
	backing.shape = {2, 1, true};
	// The earlier execution read both mips in both stages.
	auto read = kPixel;
	read.sync = both;
	BackingStateAdmissionLedger ledger;
	ledger.SeedUniform(backing.resource, backing.shape, read, 0);
	const auto plan = ledger.Prepare(schedule, std::span(&backing, 1));
	CHECK(plan.batches.size() == 1 && plan.batches[0].textures.empty());
	const auto& before = plan.batches[0].beforePass[schedule.barrierPositionByPass[write]].textures;
	CHECK(before.size() == 1 && static_cast<uint64_t>(before[0].beforeSync) == both);
}

// A transient buffer's first use waits for what used its memory before it.
void TransientBuffers() {
	Graph graph;
	const auto first = graph.Resource({1, 1, false}), second = graph.Resource({1, 1, false});
	graph.Pass({{first, kWrite}});
	graph.Pass({{second, kWrite}});
	graph.input.structure.placementEdges = {{0, 1}};
	const auto& schedule = graph.Compile();
	std::vector<PreparedBackingState> backings(2);
	for (uint32_t i = 0; i < 2; ++i) {
		backings[i].graphResourceID = i + 1;
		backings[i].resource = {10 + i, 1};
		backings[i].shape = {1, 1, false};
		backings[i].aliasSize = 256;
	}
	const auto plan = BackingStateAdmissionLedger{}.Prepare(schedule, backings);
	// Nothing used the first one's memory before.
	CHECK(plan.batches[0].buffers.empty() && plan.batches[0].beforePass[0].buffers.empty());
	// An earlier execution did: the wait is in the entry, which a recording does not keep.
	const auto after = BackingStateAdmissionLedger{}.Prepare(schedule, backings, std::span(&backings[0].resource, 1));
	CHECK(after.batches[0].buffers.size() == 1 && after.batches[0].buffers[0].buffer.index == 10 && after.batches[0].beforePass[0].buffers.empty());
	const auto& barriers = plan.batches[0].beforePass[1].buffers;
	CHECK(barriers.size() == 1 && barriers[0].buffer.index == 11 && barriers[0].beforeSync == S::All && barriers[0].afterSync == S::ComputeShading);
	// Where a barrier alone orders submissions in a row, each execution waits for the one before it: once per buffer, in the body.
	graph.input.structure.queues[0].orderRenderTargets = true;
	const auto& ordering = graph.Compile();
	for (const bool taken : {false, true}) {
		const auto every = BackingStateAdmissionLedger{}.Prepare(ordering, backings,
			taken ? std::span<const rhi::ResourceHandle>(&backings[0].resource, 1) : std::span<const rhi::ResourceHandle>{});
		CHECK(every.batches[0].buffers.empty());
		for (uint32_t i = 0; i < 2; ++i) {
			const auto& own = every.batches[0].beforePass[i].buffers;
			CHECK(own.size() == 1 && own[0].buffer.index == 10 + i && own[0].beforeSync == S::All && own[0].afterSync == S::ComputeShading);
		}
	}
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

// What can run at once runs together: the order by level puts independent chains side by side, however they are authored.
void LevelOrder() {
	Graph graph;
	for (uint32_t chain = 0; chain < 3; ++chain) {
		const auto a = graph.Resource(), b = graph.Resource();
		graph.Pass({{a, kTarget}});
		graph.Pass({{a, kPixel}, {b, kTarget}});
		graph.Pass({{b, kPixel}, {graph.Resource(), kTarget}});
	}
	graph.input.structure.orderByLevel = true;
	const auto& schedule = graph.Compile();
	CHECK((schedule.topologicalOrder == std::vector<uint32_t>{0, 3, 6, 1, 4, 7, 2, 5, 8}));
	CHECK((schedule.barrierPositionByPass == std::vector<uint32_t>{0, 3, 6, 0, 3, 6, 0, 3, 6}));

	// Passes recorded another way go last in one level and first in the next: the two levels share their batches.
	for (const auto pass : {3u, 4u, 5u}) graph.input.structure.passes[pass].recordAtExecution = true;
	const auto& recorded = graph.Compile();
	CHECK((recorded.topologicalOrder == std::vector<uint32_t>{0, 6, 3, 4, 1, 7, 2, 8, 5}) && recorded.batches.size() == 4);

	// Memory is placed for an order, and that order stays the one the compiler makes.
	graph.input.structure.placementEdges = {{1, 8}, {7, 5}};
	CHECK(graph.Compile().topologicalOrder == (std::vector<uint32_t>{0, 6, 3, 4, 1, 7, 2, 8, 5}));
}

// A graph of compute passes gains the same, on one queue or two.
void LevelOrderCompute() {
	Graph graph;
	const auto buffer = [&] { return graph.Resource({1, 1, false}); };
	for (uint32_t chain = 0; chain < 4; ++chain) {
		const auto a = buffer(), b = buffer();
		graph.Pass({{a, kWrite}});
		graph.Pass({{a, kCompute}, {b, kWrite}});
		graph.Pass({{b, kCompute}, {buffer(), kWrite}});
	}
	const auto groups = [](const Schedule& schedule) {
		uint32_t count = 0;
		for (uint32_t pass = 0; pass < schedule.positionByPass.size(); ++pass) count += schedule.barrierPositionByPass[pass] == schedule.positionByPass[pass];
		return count;
	};
	size_t batches = 0;
	const auto authored = graph.Compile();
	CHECK(groups(authored) == 9 && authored.authoredTransientPeak == 0 && BarriersCover(authored, batches));
	graph.input.structure.orderByLevel = true;
	CHECK(groups(graph.Compile()) == 3 && BarriersCover(graph.Compile(), batches));
	// The passes of each queue follow each other in a level, so the batches stay few.
	graph.input.structure.queues = {{0, true}, {0, true}};
	for (uint32_t pass = 6; pass < 12; ++pass) {
		graph.input.structure.passes[pass].compatibleQueueSlots = {1};
		graph.input.structure.passes[pass].preferredQueueSlot = 1;
	}
	CHECK(graph.Compile().batches.size() == 4 && BarriersCover(graph.Compile(), batches));
}

// An early pass keeps what it makes in memory until it is used.
void LevelOrderMemory() {
	const auto chains = [](uint64_t bytes) {
		Graph graph;
		const auto target = graph.Resource();
		for (uint32_t chain = 0; chain < 4; ++chain) {
			const auto a = graph.Resource();
			graph.Pass({{a, kTarget}});
			graph.Pass({{a, kPixel}, {target, kTarget}});
		}
		graph.input.structure.orderByLevel = true;
		graph.input.structure.transients.assign(graph.input.structure.resourceIDs.size(), {bytes});
		graph.input.structure.transients[target].bytes = 100 * bytes;
		return graph;
	};
	// Four small ones side by side are within the limit.
	auto fits = chains(1);
	const auto& together = fits.Compile();
	CHECK(together.authoredTransientPeak == 101 && together.transientPeak == 104 && Before(together, 6, 1));
	// Four large ones are not, so each waits until the one before it is done with its memory.
	auto one = chains(100);
	one.input.structure.transients[0] = {};
	const auto& single = one.Compile();
	CHECK(single.authoredTransientPeak == 100 && single.transientPeak == 100 && Before(single, 1, 2) && Before(single, 5, 6));
	// A large one that comes later, on top of the early ones: the order goes back to the authored one.
	auto large = chains(1);
	large.input.structure.transients[0].bytes = 10;
	const auto& held = large.Compile();
	CHECK(held.authoredTransientPeak == 11 && held.transientPeak == 11 && !Before(held, 2, 1) && !Before(held, 4, 3));
	// Memory of one heap does not make up for that of another: the four and the target's are separate here.
	auto apart = chains(1);
	apart.input.structure.transients[0] = {100, 1};
	CHECK(apart.Compile().authoredTransientPeak == 101 && apart.Compile().transientPeak == 104);
	// What is read before it is written keeps its memory to itself, whatever the order.
	auto kept = chains(100);
	kept.input.structure.transients[0] = {};
	for (auto& pass : kept.input.structure.passes) if (pass.entryStates.size() == 1) pass.entryStates[0].state = kPixel, pass.accesses[0].write = false;
	CHECK(kept.Compile().authoredTransientPeak == 0);
	// The sizes stay with their resources, whatever order a host lists those in.
	auto listed = chains(100);
	listed.input.structure.transients[0] = {};
	std::reverse(listed.input.structure.resourceIDs.begin(), listed.input.structure.resourceIDs.end());
	CHECK(listed.Compile().authoredTransientPeak == 100 && !listed.input.structure.transients.back().bytes);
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
	BuffersAcrossQueues();
	StepWidenedAfterItWasLeft();
	TransientBuffers();
	RandomGraphs();
	KeptOrder();
	LevelOrder();
	LevelOrderCompute();
	LevelOrderMemory();
	BrokenPlans();
	if (failures) return 1;
	std::puts("wait groups: ok");
	return 0;
}
