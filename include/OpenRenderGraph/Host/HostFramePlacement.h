#pragma once

// Where epochs sit in the frame, the textures they share within it, and how the frame's transients are placed.
// GraphHost keeps its names for these as aliases.

#include <cstdint>
#include <string>
#include <vector>

#include "Render/RenderGraph/FrameAliasArena.h"

namespace org {

/** @brief An epoch's place in the frame (SetFramePositions). */
struct FramePosition {
	uint32_t epoch = 0;
	uint32_t position = 0;  // the stage's place in the frame; epochs of one stage share it
	bool ownTransients = false;  // the epoch's own transients go in the frame alias arena, in a range for its position
};

/** @brief A frame transient's label and span (GraphHost::FrameTransientOf). */
struct FrameTransientInfo {
	std::string label;
	AliasSpan span = AliasSpan::None();
};

/** @brief A frame transient group (GraphHost::FrameTransientGroups). */
struct FrameTransientGroup {
	std::string label;
	AliasSpan span = AliasSpan::None();
	std::vector<std::string> members;
};

/**
 * @brief Frame placement: every epoch graph's alias plan publishes a usage summary (PlacementSummary). The host keeps the
 * latest of each epoch, and a worker thread of its own computes a placement of the whole frame from them
 * (FramePlacementVersion) once they have been quiet for settleMilliseconds. Each new layout is logged with what it would
 * need against today's pools and frame arena.
 */
struct FramePlacementSettings {
	// Graphs place their transients from the frame placement (off by default). Each epoch graph's alias plan takes the
	// current version. A candidate the version covers goes at the version's offset in its blocks, instead of in the graph's
	// own pools, the shared arena or the frame arena. Everything else stays on those paths. A new version is taken in place:
	// each graph places again from it at its next preparation, before it records. Off: graphs place exactly as without it.
	// - The first plan with candidates makes the first version at once from the summaries so far, and places from it. A
	//   later epoch's first plan fits its candidates into the version's free bytes; what it leaves uncovered (a resource an
	//   earlier epoch shares with it) makes the next version at once, which that plan places from. Without a plan, the
	//   worker thread makes none until every epoch with a frame position (SetFramePositions; without positions, every epoch
	//   of the order) has a summary.
	// - A candidate's key is its name, memory description and ordinal among the graph's candidates with the same name and
	//   description, so a rebuilt graph's new resources find their entries. Several epochs' uses are one resource only when
	//   they are one object (its identity).
	bool enabled = false;
	// Epochs that may run more than once a frame. A resource several epochs use spans the whole slot of a repeated epoch
	// at either end of its lifetime. Epochs given several tickets ahead (SetEpochTicketsAhead) count as repeated too.
	std::vector<uint32_t> repeatedEpochs;
	// Beam search instead of the greedy packings.
	bool beamSearch = false;
	// One log line per resource and per epoch slot with each new layout. Also a memory breakdown every memoryLogSeconds: each
	// frame placement heap (reserved against packed bytes, generation, what holds it), the frame arena and the shared pools.
	bool logLifetimes = false;
	uint32_t settleMilliseconds = 250;
	// Frame placement heaps: a heap is made at its need, a heap that grows takes the larger of its need and heapHeadroom times
	// its old capacity, and a heap more than heapShrinkFactor times its need with headroom is replaced by a smaller one.
	double heapHeadroom = 1.25;
	double heapShrinkFactor = 2.0;
	// Once the versions have been quiet this long, heaps larger than their need (headroom, an unused class) are trimmed to
	// it: the current layout is published again with exact heaps, under a new id. 0: never.
	uint32_t heapTrimMilliseconds = 2000;
	// The memory breakdown's period while logLifetimes is set, in seconds. 0: never.
	uint32_t memoryLogSeconds = 10;
};

/** @brief What a frame placement the epoch's attached graph's latest alias plan took. Owner thread. */
struct EpochFramePlacementUse {
	bool planned = false;  // its graph has made an alias plan
	uint64_t version = 0;  // the version it placed from, 0 for none
	uint64_t placed = 0;   // the candidates it placed from it
};

}  // namespace org
