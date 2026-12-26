// Review round 4, area pgraph: random graphs over several frames, checked by a small model of the GPU that shares no code with the
// planner. No device.
//
// One or two graph programs share a sequencer, a set of queues and (for transients) the same heaps. Between frames, passes and
// resources come and go, resources are resized, rebound, swapped and shared, and transients are packed again. Each execution runs
// through the open path (Prepare, Readmit, Commit) or the ticket path (a body kept from PreparePlan, PrepareAtSubmission, Commit), some
// with skipped passes. The model then replays the submitted batches: waits, entry barriers, pass barriers and the passes' own uses.
//
// Usage: pgraph_frames <mode> [seed] [cases]
//   d3d12, vulkan      every property but the three below
//   ownership-ticket   (Vulkan) queue-family ownership of textures in ticket executions
//   ownership-alias    (Vulkan) the same for aliased textures
//   reentry            (Vulkan) a transient buffer whose memory nothing else took: its uses against its own previous execution. On D3D12
//                      each batch is an ExecuteCommandLists call of its own here, and the next one waits for its work.
// Exit: 0 pass, 1 bug, 2 the model misses planted errors or a graph could not be made.
#include "Render/RenderGraph/ExecutionState.h"
#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/RenderGraph/RhiExecution.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace org::persistent;
using namespace org::compiler;
using A = rhi::ResourceAccessType;
using L = rhi::ResourceLayout;
using S = rhi::ResourceSyncState;

namespace {

template<class T> uint64_t U(T value) { return static_cast<uint64_t>(value); }

struct StateDef {
	const char* name;
	uint64_t access, layout, sync;
	bool write;
	uint32_t queues;  // bit per queue slot
	bool texture, buffer;
	bool clears;  // overwrites everything: what was there does not matter
};
const std::array<StateDef, 14> kStates{{
	{"target", U(A::RenderTarget), U(L::RenderTarget), U(S::RenderTarget), true, 1, true, false, false},
	{"targetClear", U(A::RenderTargetClear), U(L::RenderTargetClear), U(S::RenderTarget), true, 1, true, false, true},
	{"depth", U(A::DepthReadWrite), U(L::DepthReadWrite), U(S::DepthStencil), true, 1, true, false, false},
	{"depthRead", U(A::DepthRead), U(L::DepthRead), U(S::DepthStencil), false, 1, true, false, false},
	{"uav", U(A::UnorderedAccess), U(L::UnorderedAccess), U(S::ComputeShading), true, 3, true, true, false},
	{"uavPixel", U(A::UnorderedAccess), U(L::UnorderedAccess), U(S::PixelShading), true, 1, true, true, false},
	{"uavClear", U(A::UnorderedAccessClear), U(L::UnorderedAccess), U(S::ClearUnorderedAccessView), true, 3, true, true, true},
	{"srvPixel", U(A::ShaderResource), U(L::ShaderResource), U(S::PixelShading), false, 1, true, true, false},
	{"srv", U(A::ShaderResource), U(L::ShaderResource), U(S::ComputeShading), false, 3, true, true, false},
	{"copySource", U(A::CopySource), U(L::CopySource), U(S::Copy), false, 7, true, true, false},
	{"copyDest", U(A::CopyDest), U(L::CopyDest), U(S::Copy), true, 7, true, true, false},
	{"indirect", U(A::IndirectArgument), 0, U(S::ExecuteIndirect), false, 3, false, true, false},
	{"constant", U(A::ConstantBuffer), 0, U(S::ComputeShading), false, 3, false, true, false},
	{"vertex", U(A::VertexBuffer), 0, U(S::VertexShading), false, 1, false, true, false},
}};
constexpr int kUav = 4, kSrvPixel = 7, kSrv = 8;
const uint64_t kAll = U(S::All), kCommonAccess = U(A::Common);
constexpr uint64_t kUnit = 65536;
constexpr int64_t kUndefined = -1;

bool HasAll(uint64_t sync, uint64_t needed) { return (sync & kAll) || !(needed & ~sync); }
bool HasAccess(uint64_t access, uint64_t needed) { return (access & kCommonAccess) || !(needed & ~access); }

struct Failure {
	std::string property, text;
};

struct Heap {
	std::shared_ptr<const org::AliasHeapGeneration> generation;
	uint64_t pool = 0;
	std::vector<int> owner;  // backing whose bytes a unit holds, -1: none
};

// ---- The model of the GPU ----

struct Read {
	int batch;
	uint32_t queue;
	uint64_t sync, before;  // before: the stages that wait for it, by barriers of its queue
	int execution;
};
struct Cell {
	uint64_t layout = 0;
	int64_t token = 0;      // the contents
	bool written = false, transition = false;
	int batch = -1;         // of the last write
	int execution = -1;     // and its execution
	uint32_t queue = 0;
	uint64_t sync = 0, access = 0, seenSync = 0, seenAccess = 0;
	std::vector<Read> reads;  // since the last write
	int owner = -1;           // Vulkan: the queue whose family owns it
	bool pending = false;     // Vulkan: released, not acquired
	int pendingBatch = -1;
	uint32_t pendingQueue = 0;
	rhi::QueueKind pendingPeer = rhi::QueueKind::Graphics;
	L pendingBefore = L::Undefined, pendingAfter = L::Undefined;
};
struct Access {
	int batch;
	uint32_t queue;
	uint64_t sync, seq;
};
struct Backing {
	rhi::ResourceHandle handle;
	CompileResourceShape shape;
	bool texture = false;
	std::shared_ptr<const void> owner;
	std::shared_ptr<const std::vector<PreparedStateRegion>> regions;
	int heap = -1;
	uint64_t offset = 0, size = 0;  // units
	std::vector<Cell> cells;
	std::vector<int64_t> expected;  // what the authored order leaves in each cell
	std::vector<Access> log;        // accesses since it took its bytes
	uint64_t allSeq = 0, allAfter = 0;  // the last barrier on it that waits for everything on its queue, and the stages that wait for that
	uint32_t allQueue = 0;
	int lastExecution = -1;
};

struct Expectation {
	int64_t before = 0, after = 0;
};
struct SimUse {
	int backing;
	CompileRange range;
	int state;
	int exitState;
	std::vector<Expectation> cells;  // in Visit's order
};

rhi::QueueKind KindOf(uint32_t queue) {
	return queue == 0 ? rhi::QueueKind::Graphics : queue == 1 ? rhi::QueueKind::Compute : rhi::QueueKind::Copy;
}

struct Gpu {
	bool vulkan = false;
	std::vector<Heap> heaps;
	std::vector<Backing> backings;
	std::map<uint32_t, int> byHandle;
	struct Batch {
		uint32_t queue;
		std::vector<uint64_t> before;  // bit per batch that finished, with its writes visible, before this one starts
	};
	std::vector<Batch> batches;
	std::map<uint64_t, std::vector<std::pair<uint64_t, int>>> signals;  // timeline -> (value, batch), rising
	int completed = 0;                                                  // batches the CPU has seen finished
	uint64_t seq = 0;
	int current = -1, execution = 0;
	uint32_t queue = 0;
	bool ticket = false;
	std::vector<Failure> failures;
	std::string where;

	// A failing seed runs again with a trace: every barrier, read and write of every texture, and what the plan had for it.
	struct Event {
		uint32_t texture;
		CompileRange range;
		std::string text;
	};
	bool traced = false;
	std::vector<Event> trace;
	size_t traceEnd = 0;           // the events before the first failure of `traceProperty`
	std::string traceProperty;
	const char* source = "";       // where the barriers come from
	void Note(uint32_t texture, CompileRange range, std::string text) {
		if (traced && !traceEnd) trace.push_back({texture, range, "batch " + std::to_string(current) + " q" + std::to_string(queue) + " " + text});
	}
	static std::string BarrierText(const rhi::TextureBarrier& barrier) {
		return "layout " + std::to_string(U(barrier.beforeLayout)) + " to " + std::to_string(U(barrier.afterLayout)) + ", stages " + std::to_string(U(barrier.beforeSync)) + " to "
			+ std::to_string(U(barrier.afterSync)) + (barrier.queueOwnership == rhi::QueueOwnership::Release ? ", release" : barrier.queueOwnership == rhi::QueueOwnership::Acquire ? ", acquire" : "");
	}
	void NoteAll(const std::vector<rhi::TextureBarrier>& barriers, const std::string& what) {
		if (traced) for (const auto& barrier : barriers)
			Note(barrier.texture.index, {barrier.range.baseMip, barrier.range.mipCount, barrier.range.baseLayer, barrier.range.layerCount}, what + ": " + BarrierText(barrier));
	}
	void Fail(std::string property, const std::string& text) {
		if (traced && !traceEnd && property == traceProperty) traceEnd = trace.size();
		if (failures.size() < 200) failures.push_back({std::move(property), where + ": " + text});
	}
	bool Ordered(int batch) const {
		const auto& bits = batches[current].before;
		return size_t(batch) / 64 < bits.size() && (bits[batch / 64] >> (batch % 64) & 1);
	}
	void Begin(uint32_t queueSlot, const std::vector<ExecutionTimelinePoint>& waits) {
		current = int(batches.size());
		queue = queueSlot;
		Batch batch{queueSlot, std::vector<uint64_t>(current / 64 + 1)};
		const auto merge = [&](const std::vector<uint64_t>& from) { for (size_t i = 0; i < from.size(); ++i) batch.before[i] |= from[i]; };
		for (int i = 0; i < completed; ++i) batch.before[i / 64] |= uint64_t{1} << (i % 64);
		for (int i = current; i-- > 0;) if (batches[i].queue == queueSlot) { merge(batches[i].before); break; }
		for (const auto wait : waits) {
			int found = -1;
			bool submitted = wait.value == 0;
			for (const auto& [value, index] : signals[wait.timeline]) {
				if (value <= wait.value) found = index;
				if (value >= wait.value) submitted = true;
			}
			if (!submitted) Fail("wait", "waits for timeline " + std::to_string(wait.timeline) + " at " + std::to_string(wait.value) + ", which nothing submitted signals");
			if (found < 0) continue;
			merge(batches[found].before);
			for (int i = 0; i <= found; ++i) if (batches[i].queue == batches[found].queue) batch.before[i / 64] |= uint64_t{1} << (i % 64);
		}
		batches.push_back(std::move(batch));
	}
	void Signal(ExecutionTimelinePoint point) {
		auto& values = signals[point.timeline];
		if (!values.empty() && values.back().first >= point.value) Fail("wait", "a timeline's signals do not rise");
		values.push_back({point.value, current});
	}
	std::string Name(const Backing& backing) const { return (backing.texture ? "texture " : "buffer ") + std::to_string(backing.handle.index); }
	template<class F> void Visit(const Backing& backing, CompileRange range, F&& fn) {
		size_t n = 0;
		for (uint32_t slice = range.slice; slice < range.slice + range.slices; ++slice)
			for (uint32_t mip = range.mip; mip < range.mip + range.mips; ++mip) fn(size_t{slice} * backing.shape.mips + mip, n++);
	}
	void Log(Backing& backing, uint64_t sync) {
		if (backing.heap < 0) return;
		++seq;
		if (!backing.log.empty() && backing.log.back().batch == current && backing.log.back().sync == sync) backing.log.back().seq = seq;
		else backing.log.push_back({current, queue, sync, seq});
	}
	bool OwnsMemory(const Backing& backing) const {
		if (backing.heap < 0) return true;
		const int self = int(&backing - backings.data());
		for (uint64_t unit = backing.offset; unit < backing.offset + backing.size; ++unit)
			if (unit >= heaps[backing.heap].owner.size() || heaps[backing.heap].owner[unit] != self) return false;
		return true;
	}
	// The backing's bytes become its own. waits(access): the previous occupant's access is over by now.
	template<class F> void TakeMemory(Backing& backing, F&& waits) {
		const int self = int(&backing - backings.data());
		auto& owner = heaps[backing.heap].owner;
		if (owner.size() < backing.offset + backing.size) owner.resize(backing.offset + backing.size, -1);
		std::set<int> others;
		for (uint64_t unit = backing.offset; unit < backing.offset + backing.size; ++unit) {
			if (owner[unit] >= 0 && owner[unit] != self) others.insert(owner[unit]);
			owner[unit] = self;
		}
		for (const int other : others)
			for (const auto& access : backings[other].log)
				if (!waits(access)) {
					Fail("alias", Name(backing) + " takes memory of " + Name(backings[other]) + " while batch " + std::to_string(access.batch) + " (queue "
						+ std::to_string(access.queue) + ") may still use it");
					break;
				}
		backing.log.clear();
	}
	// Whether a barrier's first scope holds the cell's last write, and a read.
	bool CoversWrite(const Cell& cell, uint64_t sync, uint64_t access) const {
		if (!cell.written || Ordered(cell.batch)) return true;
		if (cell.queue != queue) return false;
		if ((sync & kAll) || (cell.seenSync & sync) || ((cell.seenSync & kAll) && sync)) return true;
		return !cell.transition && !(cell.sync & ~sync) && HasAccess(access, cell.access);
	}
	bool CoversRead(const Read& read, uint64_t sync) const {
		return Ordered(read.batch) || (read.queue == queue && ((sync & kAll) || (read.before & kAll) || ((read.sync | read.before) & sync)));
	}
	void LegalStages(uint64_t sync, const char* side, const Backing& backing) {
		uint64_t legal = ~uint64_t{0};
		if (queue == 1) legal = kAll | U(S::ComputeShading) | U(S::Copy) | U(S::ExecuteIndirect) | U(S::ClearUnorderedAccessView);
		if (queue == 2) legal = kAll | U(S::Copy);
		if (sync & ~legal) Fail("stages", Name(backing) + ": a barrier on queue " + std::to_string(queue) + " names stages " + std::to_string(sync) + " " + side);
	}
	void LegalLayout(L layout, const char* side, const Backing& backing) {
		bool legal = true;
		if (queue == 1) legal = layout != L::RenderTarget && layout != L::RenderTargetClear && layout != L::DepthReadWrite && layout != L::DepthRead && layout != L::DepthStencilClear;
		if (queue == 2) legal = layout == L::Undefined || layout == L::Common || (vulkan && (layout == L::CopySource || layout == L::CopyDest));
		if (!legal) Fail("stages", Name(backing) + ": a barrier on queue " + std::to_string(queue) + " names layout " + std::to_string(U(layout)) + " " + side);
	}
	std::string Ownership(const Backing& backing) const { return backing.heap >= 0 ? "ownership-alias" : ticket ? "ownership-ticket" : "ownership"; }

	void Texture(const rhi::TextureBarrier& barrier, std::set<std::pair<int, size_t>>& touched) {
		using Q = rhi::QueueOwnership;
		// D3D12 has no queue families: the acquire that repeats a release does nothing there.
		if (!vulkan && barrier.queueOwnership == Q::Acquire && barrier.afterLayout == L::Common) return;
		const auto known = byHandle.find(barrier.texture.index);
		if (known == byHandle.end() || !backings[known->second].texture) return Fail("handle", "a texture barrier on unknown handle " + std::to_string(barrier.texture.index));
		auto& backing = backings[known->second];
		const CompileRange range{barrier.range.baseMip, barrier.range.mipCount, barrier.range.baseLayer, barrier.range.layerCount};
		if (!range.mips || !range.slices || range.mip + range.mips > backing.shape.mips || range.slice + range.slices > backing.shape.slices)
			return Fail("handle", Name(backing) + ": a barrier outside the texture");
		const uint64_t beforeSync = U(barrier.beforeSync), afterSync = U(barrier.afterSync);
		if (barrier.queueOwnership != Q::Acquire) {
			LegalStages(beforeSync, "before", backing);
			LegalLayout(barrier.beforeLayout, "before", backing);
		}
		LegalStages(afterSync, "after", backing);
		LegalLayout(barrier.afterLayout, "after", backing);
		const bool discard = barrier.discard || barrier.beforeLayout == L::Undefined;
		if (discard && backing.heap >= 0 && !OwnsMemory(backing))
			TakeMemory(backing, [&](const Access& access) {
				return Ordered(access.batch) || (access.queue == queue && ((beforeSync & kAll) || !(access.sync & ~beforeSync)));
			});
		else if (!OwnsMemory(backing)) Fail("memory", Name(backing) + ": a barrier while its memory holds another resource");
		Visit(backing, range, [&](size_t index, size_t) {
			if (!touched.insert({known->second, index}).second) Fail("unordered", Name(backing) + ": two barriers of one group on cell " + std::to_string(index));
			auto& cell = backing.cells[index];
			if (vulkan && !backing.shape.commonLayoutOnly) {
				if (barrier.queueOwnership == Q::Acquire) {
					const bool repeats = cell.pending && cell.pendingPeer == KindOf(queue) && KindOf(cell.pendingQueue) == barrier.ownershipPeer
						&& cell.pendingBefore == barrier.beforeLayout && cell.pendingAfter == barrier.afterLayout && Ordered(cell.pendingBatch);
					if (!repeats && cell.token != kUndefined) Fail(Ownership(backing), Name(backing) + " cell " + std::to_string(index) + ": an acquire on queue "
						+ std::to_string(queue) + " that repeats no release");
					cell.pending = false;
					cell.owner = int(queue);
					if (barrier.afterLayout == L::Common) return;  // the transfer's other half: the release made the transition
				} else if (discard) {
					cell.pending = false;
					cell.owner = int(queue);
				} else Owned(backing, cell, index);
			}
			if (!discard && cell.layout != U(barrier.beforeLayout))
				Fail("layout", Name(backing) + " cell " + std::to_string(index) + ": a barrier from layout " + std::to_string(U(barrier.beforeLayout)) + ", but it is in " + std::to_string(cell.layout));
			const bool changes = discard || barrier.beforeLayout != barrier.afterLayout;
			const bool write = CoversWrite(cell, beforeSync, barrier.beforeAccess);
			if (changes) {
				const Read* missed = nullptr;
				for (const auto& read : cell.reads) if (!missed && !CoversRead(read, beforeSync)) missed = &read;
				if (!write || missed) Fail("race", Name(backing) + (backing.heap >= 0 ? " (transient)" : "") + " cell " + std::to_string(index) + ": a layout change on queue "
					+ std::to_string(queue) + " (layout " + std::to_string(U(barrier.beforeLayout)) + " to " + std::to_string(U(barrier.afterLayout)) + ", from stages "
					+ std::to_string(beforeSync) + (barrier.queueOwnership == Q::Release ? ", a release" : "") + ") in batch " + std::to_string(current)
					+ " that does not wait for the last " + (write ? "read (batch " + std::to_string(missed->batch) + ", queue " + std::to_string(missed->queue)
					+ ", stages " + std::to_string(missed->sync) + ")" : "write (batch " + std::to_string(cell.batch) + ", queue " + std::to_string(cell.queue) + ")"));
				if (discard) cell.token = kUndefined;
				cell.layout = U(barrier.afterLayout);
				cell.written = cell.transition = true;
				cell.batch = current;
				cell.execution = execution;
				cell.queue = queue;
				cell.sync = cell.access = 0;
				cell.seenSync = afterSync;
				cell.seenAccess = barrier.afterAccess;
				cell.reads.clear();
			} else {
				if (write && cell.queue == queue) { cell.seenSync |= afterSync; cell.seenAccess |= barrier.afterAccess; }
				for (auto& read : cell.reads) if (read.queue == queue && CoversRead(read, beforeSync)) read.before |= afterSync;
			}
			if (vulkan && barrier.queueOwnership == Q::Release && !backing.shape.commonLayoutOnly) {
				cell.pending = true;
				cell.pendingBatch = current;
				cell.pendingQueue = queue;
				cell.pendingPeer = barrier.ownershipPeer;
				cell.pendingBefore = barrier.beforeLayout;
				cell.pendingAfter = barrier.afterLayout;
			}
		});
		Log(backing, afterSync ? afterSync : kAll);
	}
	void Owned(Backing& backing, Cell& cell, size_t index) {
		if (cell.token != kUndefined && (cell.pending || (cell.owner >= 0 && cell.owner != int(queue))))
			Fail(Ownership(backing), Name(backing) + " cell " + std::to_string(index) + ": used on queue " + std::to_string(queue) + ", but queue "
				+ std::to_string(cell.pending ? cell.pendingQueue : uint32_t(cell.owner)) + (cell.pending ? " released it and nothing acquired it" : " owns it"));
		cell.pending = false;
		cell.owner = int(queue);
	}
	// Barriers of one group are unordered against each other: each starts from what was there before the group.
	void Barriers(const std::vector<rhi::TextureBarrier>& textures, const std::vector<rhi::BufferBarrier>& buffers) {
		std::set<std::pair<int, size_t>> touched;
		NoteAll(textures, std::string("barrier (") + source + ")");
		for (const auto& barrier : textures) Texture(barrier, touched);
		std::map<int, Cell> before;
		for (const auto& barrier : buffers) {
			if (barrier.queueOwnership != rhi::QueueOwnership::None) continue;  // graph buffers are shared by the queues: both backends drop it
			const auto known = byHandle.find(barrier.buffer.index);
			if (known == byHandle.end() || backings[known->second].texture) { Fail("handle", "a buffer barrier on unknown handle " + std::to_string(barrier.buffer.index)); continue; }
			auto& backing = backings[known->second];
			const uint64_t beforeSync = U(barrier.beforeSync), afterSync = U(barrier.afterSync);
			LegalStages(beforeSync, "before", backing);
			LegalStages(afterSync, "after", backing);
			auto& cell = backing.cells[0];
			const auto& from = before.try_emplace(known->second, cell).first->second;
			if (from.queue == queue && CoversWrite(from, beforeSync, barrier.beforeAccess)) { cell.seenSync |= afterSync; cell.seenAccess |= barrier.afterAccess; }
			for (size_t i = 0; i < from.reads.size(); ++i)
				if (from.reads[i].queue == queue && CoversRead(from.reads[i], beforeSync)) cell.reads[i].before |= afterSync;
			if (beforeSync & kAll) { backing.allSeq = ++seq; backing.allAfter = afterSync; backing.allQueue = queue; }
			// A barrier that starts at stages which wait for everything carries the wait on (its first pass may have been skipped).
			else if (backing.allQueue == queue && ((backing.allAfter & kAll) || (backing.allAfter & beforeSync))) backing.allAfter |= afterSync;
		}
	}
	void Pass(const std::vector<SimUse>& uses) {
		for (const auto& use : uses) {
			auto& backing = backings[use.backing];
			const auto& state = kStates[use.state];
			if (backing.texture) Note(backing.handle.index, use.range, std::string("use ") + state.name + ", stages " + std::to_string(state.sync)
				+ (use.exitState >= 0 ? std::string(", left as ") + kStates[use.exitState].name : std::string()));
			const bool first = backing.lastExecution != execution;
			backing.lastExecution = execution;
			if (!OwnsMemory(backing)) {
				// Only a buffer's first use of an execution takes memory without a barrier that says so.
				if (backing.texture || !first) Fail("memory", Name(backing) + " is used as " + state.name + " while its memory holds another resource");
				TakeMemory(backing, [&](const Access& access) {
					return Ordered(access.batch) || (access.queue == queue && backing.allQueue == queue && backing.allSeq > access.seq && HasAll(backing.allAfter, state.sync));
				});
			}
			Visit(backing, use.range, [&](size_t index, size_t n) {
				auto& cell = backing.cells[index];
				const auto& expected = use.cells[n];
				const auto cellName = [&] { return Name(backing) + " cell " + std::to_string(index) + " used as " + state.name + " on queue " + std::to_string(queue); };
				if (backing.texture) {
					const uint64_t layout = backing.shape.commonLayoutOnly || (!vulkan && queue == 2) ? U(L::Common) : state.layout;
					if (cell.layout != layout) Fail("layout", cellName() + ": it is in layout " + std::to_string(cell.layout) + ", not " + std::to_string(layout));
					if (vulkan && !backing.shape.commonLayoutOnly) Owned(backing, cell, index);
				}
				// Against an earlier execution of a transient buffer: a property of its own, which D3D12's separate submissions hold.
				const bool transient = !backing.texture && backing.heap >= 0;
				const auto race = [&](int other) { return transient && other != execution ? "reentry" : "race"; };
				const auto submitted = [&](int other, uint32_t otherQueue) { return !vulkan && transient && other != execution && otherQueue == queue; };
				const auto kind = [&] { return backing.heap >= 0 ? std::string(" (transient)") : std::string(); };
				// D3D12 keeps one target's writes in order without a barrier.
				const bool targets = !vulkan && cell.written && !cell.transition && state.write && cell.queue == queue && cell.reads.empty() && cell.sync == state.sync
					&& cell.access == state.access && (state.access & (U(A::RenderTarget) | U(A::RenderTargetClear)));
				if (cell.written && !targets && !Ordered(cell.batch) && !submitted(cell.execution, cell.queue)
					&& (cell.queue != queue || !HasAll(cell.seenSync, state.sync) || !HasAccess(cell.seenAccess, state.access)))
					Fail(race(cell.execution), cellName() + kind() + ": it does not wait for the last write (batch " + std::to_string(cell.batch) + ", queue " + std::to_string(cell.queue) + ")");
				if (expected.before != kUndefined && !state.clears && cell.token != expected.before)
					Fail("content", cellName() + ": it finds contents " + std::to_string(cell.token) + ", not " + std::to_string(expected.before));
				if (state.write) {
					for (const auto& read : cell.reads)
						if (!Ordered(read.batch) && !submitted(read.execution, read.queue) && (read.queue != queue || !HasAll(read.before, state.sync))) {
							Fail(race(read.execution), cellName() + kind() + ": it does not wait for a read (batch " + std::to_string(read.batch) + ", queue " + std::to_string(read.queue) + ")");
							break;
						}
					cell.written = true;
					cell.transition = false;
					cell.batch = current;
					cell.execution = execution;
					cell.queue = queue;
					cell.sync = state.sync;
					cell.access = state.access;
					cell.seenSync = cell.seenAccess = 0;
					cell.reads.clear();
					cell.token = expected.after;
				} else if (cell.reads.empty() || cell.reads.back().batch != current || cell.reads.back().sync != state.sync || cell.reads.back().before)
					cell.reads.push_back({current, queue, state.sync, 0, execution});
				if (use.exitState >= 0) {
					// The pass itself takes it to this state after its use.
					const auto& exit = kStates[use.exitState];
					cell.layout = exit.layout;
					cell.written = cell.transition = true;
					cell.sync = cell.access = 0;
					cell.seenSync = exit.sync;
					cell.seenAccess = exit.access;
					cell.reads.clear();
				}
			});
			Log(backing, use.exitState >= 0 ? kAll : state.sync);
		}
	}
};

// ---- Random programs ----

struct Limits {
	uint32_t passes = 9, frames = 8, resources = 7, programs = 2;
};

struct Use {
	int resource;
	CompileRange range;
	int state;
	int exitState = -1;
};
struct Pass {
	PassId id;
	uint32_t order = 0, queue = 0;
	bool isolate = false, late = false, keep = false, isNew = true, dirty = false;
	std::vector<Use> uses;
};
struct Resource {
	bool live = true, transient = false, isNew = true, shapeDirty = false, bindDirty = false;
	bool texture = false;
	CompileResourceShape shape;
	uint64_t units = 1;
	ResourceSlotId slot;
	int backing = -1;
};
struct Body {
	std::shared_ptr<const SelectedPublication> publication;
	std::vector<std::vector<PreparedBatchBarriers::BeforePass>> before, after;
};
struct Program {
	GraphProgram program;
	SynchronousAdmission admission;
	ExecutionTimelineAdmission timelines;
	std::vector<Resource> resources;
	std::vector<Pass> passes;
	std::vector<PassId> removedPasses;
	std::vector<ResourceSlotId> removedSlots;
	std::vector<std::pair<uint32_t, uint32_t>> edges, newEdges;  // by authored order, which names a pass for life
	std::vector<uint8_t> slotActive;
	std::array<int, 2> heaps{};
	std::shared_ptr<const SelectedPublication> selected;
	std::vector<Body> bodies;
	bool byLevel = false, alone = false, withTransients = false, configured = false;
	uint64_t shuffle = 0;
	Program(std::vector<ExecutionTimelinePoint> queues, std::shared_ptr<ResourceSequencer> sequencer)
		: admission(4, {}, std::move(sequencer)), timelines(std::move(queues), 4096) {}
};

enum class Sabotage { None, Barriers, Waits };

class World {
public:
	World(uint64_t seed, Limits limits, bool vulkan, Sabotage sabotage) : m_random(seed), m_limits(limits), m_sabotage(sabotage), m_sequencer(std::make_shared<ResourceSequencer>()) {
		gpu.vulkan = vulkan;
	}
	Gpu gpu;
	std::vector<std::string> log;
	size_t executions = 0, tickets = 0, skippedPasses = 0, aliasPairs = 0, crossQueue = 0;
	bool broken = false;  // a call threw

	void Run() {
		try {
			Start();
			for (uint32_t frame = 0; frame < m_limits.frames; ++frame) {
				for (size_t i = 0; i < m_programs.size(); ++i) {
					auto& program = *m_programs[i];
					gpu.where = "frame " + std::to_string(frame) + " program " + std::to_string(i);
					if (frame && Chance(45)) { EditStructure(program); Build(program); }
					else if (frame && Chance(25)) EditBindings(program);
					if (Chance(90)) Execute(program, frame, true);
				}
				if (Chance(40)) Retire();
			}
		} catch (const std::exception& error) {
			broken = true;
			gpu.Fail("throw", error.what());
		}
	}

private:
	std::mt19937_64 m_random;
	Limits m_limits;
	Sabotage m_sabotage;
	std::shared_ptr<ResourceSequencer> m_sequencer;
	std::vector<std::unique_ptr<Program>> m_programs;
	std::vector<CompileQueue> m_queues;
	CompileWorkspace m_workspace;
	std::atomic_bool m_cancelled{false};
	uint32_t m_nextHandle = 10;
	int64_t m_nextToken = 1;
	bool m_sharedTimelines = false;

	uint32_t Pick(uint64_t count) { return uint32_t(m_random() % count); }
	bool Chance(uint32_t percent) { return Pick(100) < percent; }

	void Start() {
		const uint32_t queues = 1 + Pick(3);
		for (uint32_t i = 0; i < queues; ++i) m_queues.push_back({0, true, !gpu.vulkan && i == 2, gpu.vulkan});
		m_sharedTimelines = Chance(50);
		if (Chance(50)) m_workspace.SetScheduleCache(std::make_shared<ScheduleCache>(4));
		const uint32_t programs = 1 + Pick(m_limits.programs);
		for (int kind = 0; kind < 2; ++kind) NewHeap();
		log.push_back(std::string(gpu.vulkan ? "vulkan, " : "d3d12, ") + std::to_string(queues) + " queues, " + std::to_string(programs) + " programs, "
			+ (m_sharedTimelines ? "shared timelines" : "own timelines"));
		for (uint32_t i = 0; i < programs; ++i) {
			std::vector<ExecutionTimelinePoint> points;
			for (uint32_t queue = 0; queue < queues; ++queue) points.push_back({(m_sharedTimelines ? 100ull : 100ull * (i + 1)) + queue, 0});
			m_programs.push_back(std::make_unique<Program>(points, m_sequencer));
			auto& program = *m_programs.back();
			program.heaps = {0, 1};
			const uint32_t resources = 1 + Pick(m_limits.resources), passes = 1 + Pick(m_limits.passes);
			for (uint32_t n = 0; n < resources; ++n) AddResource(program);
			for (uint32_t n = 0; n < passes; ++n) AddPass(program, (n + 1) * 1000);
			Flags(program);
			Edges(program);
			Build(program);
		}
	}
	int NewHeap() {
		const auto owner = std::make_shared<const uint64_t>(gpu.heaps.size());
		Heap heap;
		heap.generation = std::shared_ptr<const org::AliasHeapGeneration>(owner, reinterpret_cast<const org::AliasHeapGeneration*>(owner.get()));
		heap.pool = gpu.heaps.size() + 1;
		gpu.heaps.push_back(std::move(heap));
		return int(gpu.heaps.size()) - 1;
	}
	int NewBacking(const Resource& resource, int heap = -1, uint64_t offset = 0) {
		Backing backing;
		backing.handle = {m_nextHandle++, 1 + Pick(2)};
		backing.shape = resource.shape;
		backing.texture = resource.texture;
		backing.owner = std::make_shared<const uint32_t>(backing.handle.index);
		backing.regions = std::make_shared<const std::vector<PreparedStateRegion>>(std::vector<PreparedStateRegion>{
			{{0, resource.shape.mips, 0, resource.shape.slices}, {kCommonAccess, resource.texture ? U(L::Common) : 0, Chance(50) ? kAll : 0, false}}});
		backing.heap = heap;
		backing.offset = offset;
		backing.size = heap < 0 ? 0 : resource.units;
		backing.cells.resize(size_t{resource.shape.mips} * resource.shape.slices);
		for (auto& cell : backing.cells) { cell.layout = resource.texture ? U(L::Common) : 0; cell.token = heap < 0 ? 0 : kUndefined; }
		backing.expected.assign(backing.cells.size(), heap < 0 ? 0 : kUndefined);
		gpu.byHandle[backing.handle.index] = int(gpu.backings.size());
		gpu.backings.push_back(std::move(backing));
		return int(gpu.backings.size()) - 1;
	}
	BindingVersion Binding(int index, uint32_t slot) const {
		const auto& backing = gpu.backings[index];
		auto state = std::make_shared<PreparedBackingState>();
		state->graphResourceID = uint64_t{slot} + 1;
		state->resource = backing.handle;
		state->shape = backing.shape;
		state->regions = backing.regions;
		if (backing.heap >= 0) {
			state->aliasHeap = gpu.heaps[backing.heap].generation;
			state->aliasHeapIdentity = state->aliasHeap.get();
			state->aliasPoolID = gpu.heaps[backing.heap].pool;
			state->aliasOffset = backing.offset * kUnit;
			state->aliasSize = backing.size * kUnit;
		}
		BindingVersion binding;
		binding.identity = (uint64_t{backing.handle.generation} << 32) | backing.handle.index;
		binding.backingRevision = 1;
		binding.shape = backing.shape;
		binding.owner = backing.owner;
		binding.admission = std::move(state);
		return binding;
	}
	void RandomShape(Resource& resource) {
		resource.shape = resource.texture ? CompileResourceShape{1 + Pick(3), 1 + Pick(2), true, Chance(12)} : CompileResourceShape{1, 1, false, false};
		resource.units = 1 + Pick(6);
	}
	void AddResource(Program& program) {
		Resource resource;
		resource.texture = Chance(60);
		resource.transient = Chance(45);
		RandomShape(resource);
		if (!resource.transient && Chance(35)) {
			// A resource of another program, on the same sequencer.
			for (const auto& other : m_programs) for (const auto& theirs : other->resources)
				if (other.get() != &program && theirs.live && !theirs.transient && theirs.texture == resource.texture && !Bound(program, theirs.backing)) {
					resource.shape = theirs.shape;
					resource.backing = theirs.backing;
				}
		}
		if (resource.backing < 0) resource.backing = NewBacking(resource);
		program.resources.push_back(resource);
	}
	bool Bound(const Program& program, int backing) const {
		return std::ranges::any_of(program.resources, [&](const Resource& resource) { return resource.live && resource.backing == backing; });
	}
	int RandomState(uint32_t queue, bool texture, bool write) {
		std::vector<int> states;
		for (int i = 0; i < int(kStates.size()); ++i)
			if ((kStates[i].queues >> queue & 1) && (texture ? kStates[i].texture : kStates[i].buffer) && kStates[i].write == write) states.push_back(i);
		return states[Pick(states.size())];
	}
	CompileRange RandomRange(const CompileResourceShape& shape) {
		if (Chance(55)) return {0, shape.mips, 0, shape.slices};
		const uint32_t mip = Pick(shape.mips), slice = Pick(shape.slices);
		return {mip, 1 + Pick(shape.mips - mip), slice, 1 + Pick(shape.slices - slice)};
	}
	void RandomUses(Program& program, Pass& pass) {
		pass.uses.clear();
		pass.dirty = true;
		std::vector<int> live;
		for (int i = 0; i < int(program.resources.size()); ++i) if (program.resources[i].live) live.push_back(i);
		if (live.empty() || Chance(6)) return;
		std::set<int> used;
		for (uint32_t n = 1 + Pick(3); n-- > 0;) {
			const int index = live[Pick(live.size())];
			const auto& resource = program.resources[index];
			if (!used.insert(resource.backing).second) continue;
			if (resource.texture && resource.shape.mips > 1 && pass.queue < 2 && Chance(15)) {
				// A mip from the one above it.
				const uint32_t mip = Pick(resource.shape.mips - 1);
				pass.uses.push_back({index, {mip, 1, 0, resource.shape.slices}, kSrv});
				pass.uses.push_back({index, {mip + 1, 1, 0, resource.shape.slices}, kUav});
				continue;
			}
			Use use{index, RandomRange(resource.shape), RandomState(pass.queue, resource.texture, Chance(45))};
			if (resource.texture && !resource.transient && !resource.shape.commonLayoutOnly && pass.queue < 2 && kStates[use.state].write && Chance(10))
				use.exitState = pass.queue == 0 && Chance(50) ? kSrvPixel : kSrv;
			pass.uses.push_back(use);
		}
	}
	void AddPass(Program& program, uint32_t order) {
		Pass pass;
		pass.order = order;
		pass.queue = Chance(55) ? 0 : Pick(m_queues.size());
		pass.isolate = Chance(10);
		pass.late = Chance(15);
		pass.keep = Chance(15);
		RandomUses(program, pass);
		const auto at = std::ranges::find_if(program.passes, [&](const Pass& other) { return other.order > order; });
		program.passes.insert(at, std::move(pass));  // kept in authored order
	}
	void Flags(Program& program) {
		program.byLevel = Chance(30);
		program.shuffle = !program.byLevel && Chance(35) ? 1 + Pick(1000000) : 0;
		program.alone = Chance(12);
		program.withTransients = Chance(50);
		program.configured = false;
	}
	void Edges(Program& program) {
		if (program.passes.size() < 2 || !Chance(35)) return;
		const uint32_t first = Pick(program.passes.size() - 1), second = first + 1 + Pick(program.passes.size() - first - 1);
		const std::pair edge{program.passes[first].order, program.passes[second].order};
		if (std::ranges::find(program.edges, edge) == program.edges.end() && std::ranges::find(program.newEdges, edge) == program.newEdges.end()) program.newEdges.push_back(edge);
	}

	void EditStructure(Program& program) {
		for (uint32_t edits = 1 + Pick(3); edits-- > 0;) switch (Pick(11)) {
			case 0: case 1: {
				const uint32_t at = Pick(program.passes.size() + 1);
				const uint32_t low = at ? program.passes[at - 1].order : 0, high = at < program.passes.size() ? program.passes[at].order : low + 2000;
				if (high - low > 1) AddPass(program, low + (high - low) / 2);
				break;
			}
			case 2:
				if (program.passes.size() > 1) {
					const uint32_t at = Pick(program.passes.size());
					const uint32_t order = program.passes[at].order;
					if (!program.passes[at].isNew) program.removedPasses.push_back(program.passes[at].id);
					program.passes.erase(program.passes.begin() + at);
					for (auto* edges : {&program.edges, &program.newEdges}) std::erase_if(*edges, [&](auto edge) { return edge.first == order || edge.second == order; });
				}
				break;
			case 3: RandomUses(program, program.passes[Pick(program.passes.size())]); break;
			case 4: case 5: Resize(program, Pick(program.resources.size())); break;
			case 6: AddResource(program); break;
			case 7: RemoveResource(program, Pick(program.resources.size())); break;
			case 8: Flags(program); break;
			case 9: Edges(program); break;
			case 10: Rebind(program); break;
		}
	}
	void Resize(Program& program, int index) {
		auto& resource = program.resources[index];
		if (!resource.live) return;
		RandomShape(resource);
		resource.backing = NewBacking(resource);
		resource.shapeDirty = true;
		for (auto& pass : program.passes) for (auto& use : pass.uses) if (use.resource == index) {
			pass.dirty = true;
			// A pass that names two mips of it now uses one range of it.
			const int state = use.state;
			std::erase_if(pass.uses, [&](const Use& other) { return other.resource == index; });
			pass.uses.push_back({index, RandomRange(resource.shape), state});
			break;
		}
	}
	void RemoveResource(Program& program, int index) {
		auto& resource = program.resources[index];
		if (!resource.live || std::ranges::count_if(program.resources, [](const Resource& other) { return other.live; }) < 2) return;
		resource.live = false;
		if (!resource.isNew) program.removedSlots.push_back(resource.slot);
		for (auto& pass : program.passes) if (std::erase_if(pass.uses, [&](const Use& use) { return use.resource == index; })) pass.dirty = true;
	}
	// Changes which backing slots have, not the graph's declarations: a new backing, two swapped, or two slots on one.
	bool Rebind(Program& program) {
		std::vector<int> own;
		for (int i = 0; i < int(program.resources.size()); ++i) if (program.resources[i].live && !program.resources[i].transient) own.push_back(i);
		if (own.empty()) return false;
		auto& first = program.resources[own[Pick(own.size())]];
		if (Chance(35)) {
			first.backing = NewBacking(first);
			first.bindDirty = true;
			return true;
		}
		std::vector<int> same;
		for (const int i : own) if (&program.resources[i] != &first && program.resources[i].texture == first.texture && program.resources[i].shape == first.shape && program.resources[i].backing != first.backing) same.push_back(i);
		if (same.empty()) return false;
		auto& second = program.resources[same[Pick(same.size())]];
		const int a = first.backing, b = second.backing;
		first.backing = b;
		if (Chance(60)) second.backing = a;
		// No pass may use one backing through two slots.
		for (const auto& pass : program.passes) for (const auto& x : pass.uses) for (const auto& y : pass.uses)
			if (x.resource != y.resource && program.resources[x.resource].backing == program.resources[y.resource].backing) {
				first.backing = a;
				second.backing = b;
				return false;
			}
		first.bindDirty = second.bindDirty = true;
		return true;
	}
	void EditBindings(Program& program) {
		if (!Rebind(program)) return;
		auto edit = program.program.BeginEdit();
		for (auto& resource : program.resources) if (std::exchange(resource.bindDirty, false) && resource.live) {
			edit.ReplaceBinding(resource.slot, Binding(resource.backing, resource.slot.index));
			log.push_back("slot " + std::to_string(resource.slot.index) + " bound to " + std::to_string(gpu.backings[resource.backing].handle.index));
		}
		const bool sharing = !edit.SharingChanges().empty();
		std::shared_ptr<const SelectedPublication> ready;
		try { ready = edit.Build(m_workspace, m_cancelled); }
		catch (const std::exception& error) {
			// Slots that share a backing now can contradict the order the transients were placed for. As the host does: place again.
			const std::string text = error.what();
			const bool placement = (text.find("contains a cycle") != std::string::npos && text.find("(placement)") != std::string::npos)
				|| text.find("overlapping unordered lifetimes") != std::string::npos;
			if (!sharing || !placement) throw;
			log.push_back("placed again: " + text);
			edit.ClearPlacementOrderings();
			const auto unplaced = edit.Build(m_workspace, m_cancelled, false);
			if (!unplaced) throw std::logic_error("a build was cancelled");
			Place(program, edit, *unplaced->executable->graph);
			ready = edit.Build(m_workspace, m_cancelled);
		}
		Install(program, edit, std::move(ready));
	}
	void Install(Program& program, const GraphEditTransaction& edit, std::shared_ptr<const SelectedPublication> ready) {
		if (!ready || !program.program.Install(edit, ready)) throw std::logic_error("a build was not installed");
		program.selected = program.program.Select();
		const auto& executable = *program.selected->executable;
		if (!executable.graph->states.complete) throw std::logic_error("no state plan: " + executable.graph->states.fallbackReason);
		const auto order = ValidateSymbolicSchedule(*executable.compileInput, *executable.graph);
		const auto states = ValidateSymbolicStates(*executable.compileInput, *executable.graph);
		if (!order.empty() || !states.empty()) gpu.Fail("validate", order + " " + states);
	}
	// A transient has no contents at the start: the first pass that uses it writes all of it.
	void FixTransients(Program& program) {
		for (int index = 0; index < int(program.resources.size()); ++index) {
			const auto& resource = program.resources[index];
			if (!resource.live || !resource.transient) continue;
			for (auto& pass : program.passes) {
				const auto use = std::ranges::find(pass.uses, index, &Use::resource);
				if (use == pass.uses.end()) continue;
				const CompileRange all{0, resource.shape.mips, 0, resource.shape.slices};
				const bool once = std::ranges::count(pass.uses, index, &Use::resource) == 1;
				if (once && kStates[use->state].write && use->range == all) break;
				const int state = kStates[use->state].write ? use->state : RandomState(pass.queue, resource.texture, true);
				std::erase_if(pass.uses, [&](const Use& other) { return other.resource == index; });
				pass.uses.push_back({index, all, state});
				pass.dirty = true;
				break;
			}
		}
	}
	static CompileResourceState StateOf(const StateDef& state, bool texture) { return {state.access, texture ? state.layout : 0, state.sync, state.write}; }

	void Build(Program& program) {
		FixTransients(program);
		auto edit = program.program.BeginEdit();
		if (!program.selected) edit.SetQueues(m_queues);
		if (!std::exchange(program.configured, true)) {
			edit.SetOrderByLevel(program.byLevel);
			edit.SetShuffleSeed(program.shuffle);
			edit.SetOnePassPerBatch(program.alone);
		}
		const auto declaration = [](const Pass& pass) {
			CompilePass result;
			result.compatibleQueueSlots = {pass.queue};
			result.preferredQueueSlot = pass.queue;
			result.forceBatchIsolation = pass.isolate;
			result.recordAtExecution = pass.late;
			result.keepOrder = pass.keep;
			return result;
		};
		for (const auto pass : std::exchange(program.removedPasses, {})) edit.RemovePass(pass);
		for (auto& pass : program.passes) if (!pass.isNew && pass.dirty) edit.ReplacePass(pass.id, declaration(pass));
		for (const auto slot : std::exchange(program.removedSlots, {})) { edit.RemoveResource(slot); program.slotActive[slot.index] = 0; }
		for (auto& resource : program.resources) {
			const bool shape = std::exchange(resource.shapeDirty, false), bind = std::exchange(resource.bindDirty, false);
			if (!resource.live) continue;
			if (std::exchange(resource.isNew, false)) {
				// The lowest retired slot, or a new one: the backing names its slot.
				const uint32_t slot = uint32_t(std::ranges::find(program.slotActive, uint8_t{0}) - program.slotActive.begin());
				if (slot == program.slotActive.size()) program.slotActive.push_back(0);
				program.slotActive[slot] = 1;
				resource.slot = edit.AddResource(resource.shape, Binding(resource.backing, slot));
				if (resource.slot.index != slot) throw std::logic_error("the test expected another slot");
			} else if (shape) edit.ReplaceResourceContract(resource.slot, resource.shape, Binding(resource.backing, resource.slot.index));
			else if (bind) edit.ReplaceBinding(resource.slot, Binding(resource.backing, resource.slot.index));
		}
		for (auto& pass : program.passes) {
			const bool added = std::exchange(pass.isNew, false);
			if (added) pass.id = edit.AddPass(declaration(pass), pass.order);
			if (!added && !pass.dirty) continue;
			pass.dirty = false;
			for (const auto& use : pass.uses) {
				const auto& resource = program.resources[use.resource];
				const auto token = edit.Declare(pass.id, resource.slot, use.range, StateOf(kStates[use.state], resource.texture));
				if (use.exitState >= 0) edit.DeclarePostcondition(token, use.range, StateOf(kStates[use.exitState], true));
			}
		}
		for (const auto edge : std::exchange(program.newEdges, {})) {
			const auto find = [&](uint32_t order) { return std::ranges::find(program.passes, order, &Pass::order)->id; };
			edit.AddOrdering(find(edge.first), find(edge.second));
			program.edges.push_back(edge);
		}
		std::vector<CompileTransient> sizes(program.withTransients ? program.slotActive.size() : 0);
		for (const auto& resource : program.resources)
			if (!sizes.empty() && resource.live && resource.transient) sizes[resource.slot.index] = {resource.units * kUnit, uint32_t(resource.texture)};
		edit.SetTransients(sizes);
		edit.ClearPlacementOrderings();
		const auto unplaced = edit.Build(m_workspace, m_cancelled, false);
		if (!unplaced) throw std::logic_error("a build was cancelled");
		Place(program, edit, *unplaced->executable->graph);
		Install(program, edit, edit.Build(m_workspace, m_cancelled));
		Describe(program);
	}
	// What the host's alias planner does: lifetimes by the schedule, a packing, and every user of the earlier of two resources that
	// share bytes ahead of every user of the later.
	void Place(Program& program, GraphEditTransaction& edit, const Schedule& graph) {
		std::map<uint32_t, uint32_t> rank;  // by pass slot
		uint32_t next = 0;
		for (const auto& batch : graph.batches) for (const auto pass : batch.passes) rank[graph.structure->passes[pass].preparedPassIndex] = next++;
		struct Item { int resource; uint32_t first = UINT32_MAX, last = 0; uint64_t offset = 0; std::vector<PassId> users; };
		for (int kind = 0; kind < 2; ++kind) {
			if (Chance(8)) program.heaps[kind] = NewHeap();
			const int heap = program.heaps[kind];
			std::vector<Item> items;
			for (int index = 0; index < int(program.resources.size()); ++index) {
				const auto& resource = program.resources[index];
				if (!resource.live || !resource.transient || int(resource.texture) != kind) continue;
				Item item{index};
				for (const auto& pass : program.passes) if (std::ranges::find(pass.uses, index, &Use::resource) != pass.uses.end()) {
					const auto position = rank.at(pass.id.index);
					item.first = (std::min)(item.first, position);
					item.last = (std::max)(item.last, position);
					item.users.push_back(pass.id);
				}
				if (!item.users.empty()) items.push_back(std::move(item));
			}
			std::ranges::sort(items, {}, &Item::first);
			std::set<std::pair<uint32_t, uint32_t>> ordered;
			for (size_t i = 0; i < items.size(); ++i) {
				auto& item = items[i];
				const auto units = program.resources[item.resource].units;
				const auto overlaps = [&](const Item& other) {
					return item.offset < other.offset + program.resources[other.resource].units && other.offset < item.offset + units;
				};
				// The lowest offset clear of everything alive with it.
				for (bool moved = true; moved;) {
					moved = false;
					for (size_t j = 0; j < i; ++j)
						if (items[j].last >= item.first && items[j].first <= item.last && overlaps(items[j])) { item.offset = items[j].offset + program.resources[items[j].resource].units; moved = true; }
				}
				for (size_t j = 0; j < i; ++j) if (overlaps(items[j])) {
					++aliasPairs;
					const auto& earlier = items[j].last < item.first ? items[j] : item;
					const auto& later = items[j].last < item.first ? item : items[j];
					for (const auto a : earlier.users) for (const auto b : later.users)
						if (ordered.insert({a.index, b.index}).second) edit.AddPlacementOrdering(a, b);
				}
				auto& resource = program.resources[item.resource];
				const auto& now = gpu.backings[resource.backing];
				if (now.heap == heap && now.offset == item.offset && now.size == units) continue;
				resource.backing = NewBacking(resource, heap, item.offset);
				edit.ReplaceBinding(resource.slot, Binding(resource.backing, resource.slot.index));
			}
		}
	}
	void Describe(const Program& program) {
		std::string flags = program.byLevel ? "by level" : program.shuffle ? "shuffled" : "authored order";
		if (program.alone) flags += ", one pass per batch";
		log.push_back("graph (" + flags + "):");
		for (const auto& pass : program.passes) {
			std::string line = "  pass " + std::to_string(pass.id.index) + " q" + std::to_string(pass.queue) + (pass.isolate ? " isolated" : "") + (pass.late ? " late" : "") + (pass.keep ? " keepOrder" : "") + ":";
			for (const auto& use : pass.uses) {
				const auto& backing = gpu.backings[program.resources[use.resource].backing];
				line += " " + gpu.Name(backing) + "[m" + std::to_string(use.range.mip) + "+" + std::to_string(use.range.mips) + " s" + std::to_string(use.range.slice) + "+" + std::to_string(use.range.slices) + "] "
					+ kStates[use.state].name + (use.exitState >= 0 ? std::string("->") + kStates[use.exitState].name : std::string())
					+ (backing.heap >= 0 ? " (heap " + std::to_string(backing.heap) + " at " + std::to_string(backing.offset) + "+" + std::to_string(backing.size) + ")" : std::string()) + ";";
			}
			log.push_back(line);
		}
		for (const auto& edge : program.edges) log.push_back("  order " + std::to_string(edge.first) + " before " + std::to_string(edge.second));
	}

	std::vector<ExecutionTimelinePoint> Points(Program& program) {
		if (m_sharedTimelines) for (uint32_t queue = 0; queue < m_queues.size(); ++queue) {
			const auto found = gpu.signals.find(program.timelines.Submitted()[queue].timeline);
			if (found != gpu.signals.end() && !found->second.empty()) program.timelines.AdvanceTo(queue, found->second.back().first);
		}
		const auto submitted = program.timelines.Submitted();
		return {submitted.begin(), submitted.end()};
	}
	const Body& BodyOf(Program& program) {
		for (const auto& body : program.bodies) if (body.publication == program.selected) return body;
		if (program.bodies.size() > 3) program.bodies.erase(program.bodies.begin());
		const auto plan = program.admission.PreparePlan(program.selected, Points(program));
		Body body{program.selected, {}, {}};
		for (const auto& batch : plan.Barriers().batches) { body.before.push_back(batch.beforePass); body.after.push_back(batch.afterPass); }
		program.bodies.push_back(std::move(body));
		return program.bodies.back();
	}
	void Execute(Program& program, uint32_t frame, bool nest) {
		const auto publication = program.selected;
		const auto& executable = *publication->executable;
		const auto& graph = *executable.graph;
		const bool ticket = Chance(50);
		++executions;
		tickets += ticket;
		std::map<uint32_t, const Pass*> bySlot;
		for (const auto& pass : program.passes) bySlot[pass.id.index] = &pass;

		Body body;
		FrameAdmission admission;
		if (ticket) {
			body = BodyOf(program);
			admission = program.admission.PrepareAtSubmission(publication, Points(program));
		} else {
			admission = program.admission.Prepare(publication, Points(program));
			for (const auto& batch : admission.Barriers().batches) { body.before.push_back(batch.beforePass); body.after.push_back(batch.afterPass); }
			if (Chance(60)) {
				// Another graph may run between the preparation and the submission.
				if (nest && m_programs.size() > 1 && Chance(60)) {
					const auto where = gpu.where;
					Execute(*m_programs[m_programs[0].get() == &program ? 1 : 0], frame, false);
					gpu.where = where;
				}
				program.admission.Readmit(admission);
			}
		}
		(void)Points(program);  // catch up with the other graph's signals
		gpu.ticket = ticket;
		++gpu.execution;

		// The passes that skip this run.
		std::vector<std::vector<uint8_t>> skips(graph.batches.size());
		std::set<uint32_t> skipped;
		const bool some = Chance(25);
		for (size_t batch = 0; batch < graph.batches.size(); ++batch) for (const auto pass : graph.batches[batch].passes) {
			// A pass that leaves a texture in a state of its own has to run: the plan counts on it.
			const auto declared = bySlot.find(graph.structure->passes[pass].preparedPassIndex);
			const bool leaves = declared != bySlot.end() && std::ranges::any_of(declared->second->uses, [](const Use& use) { return use.exitState >= 0; });
			const bool skip = some && !leaves && Chance(30);
			skips[batch].push_back(skip);
			if (skip) skipped.insert(graph.structure->passes[pass].preparedPassIndex);
		}
		skippedPasses += skipped.size();
		const auto untouched = skipped.empty() ? UntouchedResources{} : FindUntouched(graph, admission.backings, skips);
		admission.unmoved = untouched.indices;

		// What the authored order says each running pass finds and leaves.
		std::map<uint32_t, std::vector<SimUse>> uses;
		for (const auto& resource : program.resources) if (resource.live && gpu.backings[resource.backing].heap >= 0)
			std::ranges::fill(gpu.backings[resource.backing].expected, kUndefined);
		for (const auto& pass : program.passes) {
			auto& out = uses[pass.id.index];
			if (skipped.contains(pass.id.index)) continue;
			for (const auto& use : pass.uses) {
				SimUse sim{program.resources[use.resource].backing, use.range, use.state, use.exitState, {}};
				auto& backing = gpu.backings[sim.backing];
				gpu.Visit(backing, use.range, [&](size_t cell, size_t) {
					Expectation expected{backing.expected[cell], backing.expected[cell]};
					if (kStates[use.state].write) expected.after = backing.expected[cell] = m_nextToken++;
					sim.cells.push_back(expected);
				});
				out.push_back(std::move(sim));
			}
		}
		std::string line = std::string(ticket ? "run as a ticket" : "run open") + (skipped.empty() ? "" : ", skipping");
		for (const auto pass : skipped) line += " " + std::to_string(pass);
		log.push_back(gpu.where + ": " + line);

		const auto dropped = [&] { return m_sabotage == Sabotage::Barriers && Chance(30); };
		const auto keepTextures = [&](std::vector<rhi::TextureBarrier> barriers) {
			std::erase_if(barriers, [&](const auto& barrier) { return untouched.Holds(barrier.texture) || dropped(); });
			return barriers;
		};
		const auto keepBuffers = [&](std::vector<rhi::BufferBarrier> barriers) {
			std::erase_if(barriers, [&](const auto& barrier) { return untouched.Holds(barrier.buffer) || dropped(); });
			return barriers;
		};
		// The releases go ahead, each on its queue, and their consumers wait for them.
		const auto& plan = admission.Barriers();
		for (const auto& release : plan.releases) {
			const auto textures = keepTextures(release.textures);
			if (textures.empty()) continue;
			const auto signal = program.timelines.SubmitOutside(release.queue);
			gpu.Begin(release.queue, {});
			gpu.source = "a release ahead";
			gpu.Barriers(textures, {});
			gpu.Signal(signal);
			for (const auto consumer : release.consumers) admission.incomingWaits.at(consumer).push_back(signal);
		}
		const auto timeline = program.timelines.Prepare(executable.executionLayout->bundle, admission.incomingWaits);
		std::map<uint32_t, int> batchOf;
		std::map<uint32_t, uint32_t> orderOf;
		uint32_t position = 0;
		for (uint32_t batch = 0; batch < graph.batches.size(); ++batch) {
			const auto& passes = graph.batches[batch].passes;
			auto waits = timeline->batches[batch].waits;
			if (m_sabotage == Sabotage::Waits) waits.clear();
			crossQueue += waits.size();
			gpu.Begin(graph.batches[batch].queue, waits);
			// The plan as it is, before what is left out or folded.
			if (gpu.traced) {
				const auto& planned = plan.batches[batch];
				for (size_t i = 0; i < planned.committedStates.size(); ++i)
					gpu.Note(planned.committedResources[i].index, planned.committedStates[i].range, "  commits layout " + std::to_string(planned.committedStates[i].state.layout)
						+ ", stages " + std::to_string(planned.committedStates[i].state.sync) + (untouched.HoldsIndex(planned.committedIndices[i]) ? " (left out: untouched)" : ""));
				gpu.NoteAll(planned.textures, "  planned entry");
				gpu.NoteAll(planned.acquired, "  planned entry, acquired");
				for (size_t at = 0; at < passes.size(); ++at) {
					const std::string of = " pass " + std::to_string(graph.structure->passes[passes[at]].preparedPassIndex) + (skips[batch][at] ? " (skipped)" : "");
					gpu.NoteAll(body.before.at(batch).at(at).acquires, "  planned acquire at" + of);
					gpu.NoteAll(body.before.at(batch).at(at).textures, "  planned before" + of);
					gpu.NoteAll(body.after.at(batch).at(at).textures, "  planned after" + of);
				}
			}
			gpu.source = "entry";
			gpu.Barriers(keepTextures(plan.batches[batch].textures), keepBuffers(plan.batches[batch].buffers));
			gpu.Barriers(keepTextures(plan.batches[batch].acquired), {});
			gpu.source = "body";
			auto before = body.before.at(batch), after = body.after.at(batch);
			if (std::ranges::find(skips[batch], uint8_t{1}) != skips[batch].end() || !untouched.Empty()) {
				std::vector<PreparedBatchBarriers::BeforePass> foldedBefore, foldedAfter;
				size_t removed = 0;
				if (FoldBarriersOfSkipped(before, after, skips[batch], foldedBefore, foldedAfter, removed, &untouched, m_queues[graph.batches[batch].queue].orderRenderTargets)) {
					before = std::move(foldedBefore);
					after = std::move(foldedAfter);
				} else {
					DropUntouchedBarriers(before, untouched);
					DropUntouchedBarriers(after, untouched);
				}
			}
			for (size_t at = 0; at < passes.size(); ++at) {
				const auto slot = graph.structure->passes[passes[at]].preparedPassIndex;
				batchOf[slot] = gpu.current;
				orderOf[slot] = position++;
				gpu.Barriers(keepTextures(before.at(at).acquires), {});
				gpu.Barriers(keepTextures(before.at(at).textures), keepBuffers(before.at(at).buffers));
				if (!bySlot.contains(slot)) gpu.Fail("passes", "the schedule runs a pass the graph does not have");
				else gpu.Pass(uses[slot]);
				gpu.Barriers(keepTextures(after.at(at).textures), keepBuffers(after.at(at).buffers));
			}
			gpu.Signal(timeline->batches[batch].signal);
			program.timelines.CommitBatch(timeline->submission, batch);
		}
		if (orderOf.size() != program.passes.size() || position != program.passes.size()) gpu.Fail("passes", "the schedule does not run every pass once");
		else CheckOrder(program, batchOf, orderOf);
		program.admission.Commit(admission, *timeline);
	}
	// Orders a graph asks for beside its resources: authored edges, and keepOrder passes of one queue.
	void CheckOrder(const Program& program, std::map<uint32_t, int>& batchOf, std::map<uint32_t, uint32_t>& orderOf) {
		const auto after = [&](const Pass& first, const Pass& second) {
			if (orderOf[first.id.index] > orderOf[second.id.index]) return false;
			if (first.queue == second.queue) return true;
			gpu.current = batchOf[second.id.index];
			return gpu.Ordered(batchOf[first.id.index]);
		};
		for (const auto& edge : program.edges) {
			const auto& first = *std::ranges::find(program.passes, edge.first, &Pass::order);
			const auto& second = *std::ranges::find(program.passes, edge.second, &Pass::order);
			if (!after(first, second)) gpu.Fail("order", "pass " + std::to_string(second.id.index) + " does not wait for pass " + std::to_string(first.id.index) + ", which an edge puts first");
		}
		const Pass* last[3] = {};
		for (const auto& pass : program.passes) if (pass.keep) {
			if (last[pass.queue] && !after(*last[pass.queue], pass)) gpu.Fail("order", "keepOrder passes of one queue changed places");
			last[pass.queue] = &pass;
		}
	}
	void Retire() {
		if (gpu.batches.empty()) return;
		gpu.completed = (std::max)(gpu.completed, int(Pick(gpu.batches.size() + 1)));
		for (auto& program : m_programs) {
			std::vector<ExecutionTimelinePoint> points;
			for (const auto submitted : program->timelines.Submitted()) {
				uint64_t reached = 0;
				for (const auto& [value, batch] : gpu.signals[submitted.timeline]) if (batch < gpu.completed) reached = value;
				points.push_back({submitted.timeline, (std::min)(reached, program->admission.Submitted(submitted.timeline))});
			}
			program->admission.RetireCompleted(points);
		}
	}
};

// The smallest case found that breaks the same property.
void Shrink(const std::string& property, bool vulkan, uint64_t seed, uint64_t failing) {
	for (const Limits limits : {Limits{2, 1, 1, 1}, Limits{2, 2, 1, 1}, Limits{3, 2, 2, 1}, Limits{3, 3, 2, 1}, Limits{4, 3, 3, 1}, Limits{3, 3, 2, 2}, Limits{5, 4, 4, 2}})
		for (uint64_t i = 0; i < 150; ++i) {
			World world(seed + i, limits, vulkan, Sabotage::None);
			world.Run();
			const auto found = std::ranges::find(world.gpu.failures, property, &Failure::property);
			if (found == world.gpu.failures.end()) continue;
			std::printf("  small case: seed %llu, passes %u, frames %u, resources %u, programs %u: %s\n", static_cast<unsigned long long>(seed + i), limits.passes, limits.frames,
				limits.resources, limits.programs, found->text.c_str());
			const size_t lines = (std::min)(world.log.size(), size_t{40});
			for (size_t line = 0; line < lines; ++line) std::printf("    %.400s\n", world.log[line].c_str());
			return;
		}
	World world(failing, {}, vulkan, Sabotage::None);
	world.gpu.traced = true;
	world.gpu.traceProperty = property;
	world.Run();
	const auto found = std::ranges::find(world.gpu.failures, property, &Failure::property);
	if (found == world.gpu.failures.end()) return;
	std::printf("  no smaller case found: seed %llu: %s\n", static_cast<unsigned long long>(failing), found->text.c_str());
	if (property == "throw") {
		// No texture to follow: the last graphs and edits before the call that threw.
		for (size_t line = world.log.size() - (std::min)(world.log.size(), size_t{60}); line < world.log.size(); ++line)
			std::printf("    %.400s\n", world.log[line].c_str());
		return;
	}
	// The failure's texture and cell are in its text; the cell's events before it, oldest first.
	const auto number = [&](const char* name) {
		const auto at = found->text.find(name);
		return at == std::string::npos ? 0u : uint32_t(std::strtoul(found->text.c_str() + at + std::string(name).size(), nullptr, 10));
	};
	const uint32_t texture = number("texture "), cell = number(" cell ");
	const auto known = world.gpu.byHandle.find(texture);
	if (known == world.gpu.byHandle.end()) return;
	const uint32_t mips = world.gpu.backings[known->second].shape.mips, mip = cell % mips, slice = cell / mips;
	std::vector<const Gpu::Event*> events;
	for (size_t i = 0; i < world.gpu.traceEnd; ++i) {
		const auto& event = world.gpu.trace[i];
		if (event.texture == texture && mip >= event.range.mip && mip < event.range.mip + event.range.mips && slice >= event.range.slice && slice < event.range.slice + event.range.slices)
			events.push_back(&event);
	}
	for (size_t i = events.size() - (std::min)(events.size(), size_t{60}); i < events.size(); ++i)
		std::printf("    [m%u+%u s%u+%u] %.250s\n", events[i]->range.mip, events[i]->range.mips, events[i]->range.slice, events[i]->range.slices, events[i]->text.c_str());
	// The graphs and runs that name the texture, up to the failing run.
	const std::string run = found->text.substr(0, found->text.find(':')) + ": run", name = "texture " + std::to_string(texture) + "[";
	size_t shown = 0;
	for (const auto& line : world.log) {
		if (line.find(name) != std::string::npos || line.find(": run") != std::string::npos || line.starts_with("graph") || line.starts_with("slot")) {
			if (++shown > 90) break;
			std::printf("    %.300s\n", line.c_str());
		}
		if (line.starts_with(run)) break;
	}
}

// Planted errors: the model has to see most of them, and nothing may throw.
bool Control(bool vulkan) {
	size_t seen[2] = {}, cases = 0;
	for (uint64_t seed = 1; seed <= 60; ++seed, ++cases) {
		World barriers(seed, {}, vulkan, Sabotage::Barriers), waits(seed, {}, vulkan, Sabotage::Waits);
		barriers.Run();
		waits.Run();
		const auto caught = [](const World& world) {
			return std::ranges::any_of(world.gpu.failures, [](const Failure& failure) {
				return failure.property == "race" || failure.property == "layout" || failure.property == "content" || failure.property == "alias";
			});
		};
		seen[0] += caught(barriers);
		seen[1] += caught(waits);
	}
	std::printf("control: dropped barriers seen in %zu of %zu cases, dropped waits in %zu\n", seen[0], cases, seen[1]);
	// A third of the cases have one queue, and so few waits to drop.
	if (seen[0] < 35 || seen[1] < 15) { std::puts("CONTROL broken: the model misses planted errors"); return false; }
	std::puts("CONTROL ok");
	return true;
}

int Main(int argc, char** argv) {
	const std::string mode = argc > 1 ? argv[1] : "d3d12";
	const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 0x9a4;
	const uint64_t cases = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 3000;
	const std::set<std::string> apart{"ownership-ticket", "ownership-alias", "reentry"};
	const bool vulkan = mode != "d3d12";
	if (mode != "d3d12" && mode != "vulkan" && !apart.contains(mode)) { std::printf("unknown mode %s\n", mode.c_str()); return 2; }
	const auto wanted = [&](const std::string& property) { return apart.contains(mode) ? property == mode : !apart.contains(property); };
	if (!Control(vulkan)) return 2;

	const auto start = std::chrono::steady_clock::now();
	std::map<std::string, size_t> failed;
	std::map<std::string, uint64_t> firstSeed;
	size_t executions = 0, tickets = 0, skipped = 0, pairs = 0, waits = 0, ran = 0;
	for (uint64_t i = 0; i < cases; ++i, ++ran) {
		if (argc <= 3 && std::chrono::steady_clock::now() - start > std::chrono::seconds(9)) break;
		World world(seed + i, {}, vulkan, Sabotage::None);
		world.Run();
		executions += world.executions;
		tickets += world.tickets;
		skipped += world.skippedPasses;
		pairs += world.aliasPairs;
		waits += world.crossQueue;
		std::set<std::string> here;
		for (const auto& failure : world.gpu.failures) {
			// What follows the first failure of a case may come from it.
			if (!wanted(failure.property) || !here.insert(failure.property).second) continue;
			firstSeed.try_emplace(failure.property, seed + i);
			if (++failed[failure.property] <= 10)
				std::printf("BUG pgraph-frames-%s: expected none, got (seed %llu) %.500s\n", failure.property.c_str(), static_cast<unsigned long long>(seed + i), failure.text.c_str());
		}
	}
	std::printf("%s: %zu cases, %zu executions (%zu tickets), %zu skipped passes, %zu pairs of transients on the same bytes, %zu waits\n", mode.c_str(), ran, executions, tickets,
		skipped, pairs, waits);
	for (const auto& [property, count] : failed) {
		std::printf("%s: %zu cases\n", property.c_str(), count);
		Shrink(property, vulkan, seed, firstSeed[property]);
	}
	if (!failed.empty()) return 1;
	if (ran >= 100 && (!tickets || !skipped || !pairs || !waits)) { std::puts("CONTROL broken: the cases do not reach every path"); return 2; }
	return 0;
}

}  // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	try {
		return Main(argc, argv);
	} catch (const std::exception& error) {
		std::printf("SETUP failed: %s\n", error.what());
		return 2;
	}
}
