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
	// Graphs place their transients from the frame placement (off by default), at its offsets in its blocks instead of in their
	// own pools, the shared arena or the frame arena. Everything it does not place stays on those paths. Off: graphs place
	// exactly as without it. Set it before the first build.
	//
	// The application decides when a new layout takes effect, so every graph it changes switches in the same frame. The host only
	// proposes layouts (GraphHost::ProposedFramePlacement). The application builds the epochs a proposal changes for it
	// (BuildForPlacement), stages them, and attaches them together, which adopts it. Until then every graph keeps the layout it was
	// built with, and transients that layout doesn't know go into its free bytes or the graph's own pools.
	// - Versioned resources move by new versions that the application makes at the proposal's places
	//   (FramePlacementVersion::ChangedVersions, MaterializeAtPlacement) and adopts with the attach.
	// - Other resources that several epochs use keep memory of their own: placing one again would move it under a graph that still
	//   runs. Several epochs' uses are one resource only when they are one object (its identity).
	// - A candidate's key is its name, memory description and ordinal among the graph's candidates with the same name and
	//   description, so a rebuilt graph's new resources find their entries.
	bool enabled = false;
	// Epochs that may run more than once a frame. A resource several epochs use spans the whole slot of a repeated epoch
	// at either end of its lifetime. Epochs given several tickets ahead (SetEpochTicketsAhead) count as repeated too.
	std::vector<uint32_t> repeatedEpochs;
	// Beam search instead of the greedy packings.
	bool beamSearch = false;
	// One log line per resource and per epoch slot with each new layout. Also a memory breakdown every memoryLogSeconds: each
	// frame placement block (its bytes, what holds it), the frame arena and the shared pools.
	bool logLifetimes = false;
	uint32_t settleMilliseconds = 250;
	// The first layout waits for a summary of every frame epoch, but no longer than this once the summaries are quiet: an
	// epoch the scene never runs has no graph, and one whose graph cannot build reports nothing.
	uint32_t missingEpochMilliseconds = 3000;
	// The least time from one adoption to the next proposal, so that a load or a resize gives few of them.
	uint32_t restMilliseconds = 2000;
	// Layouts leave resources in place and grow by adding blocks, which leaves gaps. Once the layouts have been quiet this long and
	// the gaps are worth it (FramePlacementVersion::Fragmented), the host proposes one that empties a block. When memory is short
	// (GraphHost::SetFramePlacementMemoryShort) it neither waits for quiet nor for large gaps. 0: never.
	uint32_t compactMilliseconds = 5000;
	// The memory breakdown's period while logLifetimes is set, in seconds. 0: never.
	uint32_t memoryLogSeconds = 10;
	// A development check: logs each epoch submitted with the old place of a resource that moved, and how long it went on
	// (GraphHost::FramePlacementStaleUses counts them). It walks every submission's bindings.
	bool checkUses = false;

	// The settings ORG's switches ask for (OpenRenderGraph/Switches.h), the rest at their defaults: ORG_FRAME_PLACEMENT ("0" turns
	// it off, any other value on; unset: `enabledByDefault`) and ORG_FRAME_PLACEMENT_LOG (logLifetimes and checkUses).
	static FramePlacementSettings FromSwitches(bool enabledByDefault);
};

/** @brief What a frame placement the epoch's attached graph's latest alias plan took. Owner thread. */
struct EpochFramePlacementUse {
	bool planned = false;  // its graph has made an alias plan
	uint64_t version = 0;  // the version it placed from, 0 for none
	uint64_t placed = 0;   // the candidates it placed from it
};

}  // namespace org
