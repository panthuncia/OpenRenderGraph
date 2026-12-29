#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "Resources/AliasingPlacement.h"

namespace org {

/**
 * @brief One alias candidate of an epoch graph's alias plan, as the graph's last structural build saw it.
 *
 * A host uses these to place transients across the whole frame (FramePlacementVersion).
 */
struct PlacementUse {
	// Stable across builds of the epoch's graph: a hash of the resource's name, its memory description (size, alignment,
	// memory class, backends) and its ordinal among the graph's candidates with the same name and description, in first-use
	// order. A new build makes new resources, so their identities change, but their keys do not. Unique in the summary.
	uint64_t key = 0;
	// The resource's identity (Resource::GetGlobalResourceID plus one; 0 for none), or its slot's for a version of a versioned
	// resource (IVersionedResource::SlotID plus one). Graphs of several epochs that use one
	// resource give the same identity, so it is matched across epochs by identity, never by name.
	uint64_t objectId = 0;
	std::string name;
	// Pass ranks within the epoch's schedule, inclusive.
	uint32_t firstRank = 0, lastRank = 0;
	// False: the first use in this epoch reads. In the frame's first epoch that uses it, that is a previous-frame read.
	bool firstUseWrites = false;
	// False when the pass of the first use may skip its writes (ExternalPassDesc::mayNotWrite).
	bool writeGuaranteed = false;
	// Its contents cross the runs of a repeated epoch (Resource::SetContentAcrossRuns). The host spans the whole slot of each
	// epoch that uses it, so it has one lifetime over every run. The host also spans the whole slot of a repeated epoch for a
	// resource several epochs use.
	bool loopCrossing = false;
	// The graph's planner would place it in an automatic pool on one backend, if its first use wrote. False for manual pools,
	// resources shared between devices, resources used on several backends, scores below the threshold and auto aliasing off.
	bool eligible = false;
	// Why it is not eligible, or the graph's own exclusion. Empty otherwise.
	std::string exclusion;
	uint64_t size = 0, alignment = 1;
	// 1 buffers, 2 render target and depth textures, 3 other textures. The planner's pools keep them apart.
	uint8_t memoryClass = 0;
	uint64_t backendMask = 0;
	bool versioned = false;  // a version of a versioned resource
};

/** @brief A resource placed from a frame placement that is still at that placement (FramePlacedResidents). */
struct FramePlacedResident {
	const AliasHeapGeneration* heap = nullptr;  // the heap generation it lies in
	std::string name;
	uint64_t offset = 0, size = 0;
	uint32_t epoch = UINT32_MAX;  // the epoch whose graph placed it
};

/**
 * @brief Every resource that an epoch graph's alias plan placed from a frame placement and that is still there. Each one keeps
 * its heap generation alive. Any thread.
 */
std::vector<FramePlacedResident> FramePlacedResidents();

/** @brief Where an epoch graph's own transients go today. */
enum class PlacementMemory : uint8_t {
	SharedArena,   // the host's shared alias arena: every such epoch packs from offset 0 of the same pools
	PrivatePools,  // pools of the graph's own
	FrameArena,    // a range of the frame alias arena reserved for the epoch's frame position
};

/**
 * @brief What one epoch graph's structural build publishes about its alias candidates (RenderGraph::
 * SetPlacementSummaryObserver).
 */
struct PlacementSummary {
	uint32_t epoch = UINT32_MAX;
	// Passes in the epoch's schedule. Ranks run from 0 to rankCount - 1.
	uint32_t rankCount = 0;
	PlacementMemory memory = PlacementMemory::PrivatePools;
	// The passes' names by rank, for logs. Not in the hash.
	std::vector<std::string> passNames;
	// One per candidate, sorted by key. Each key appears once (Finish merges repeated keys and makes them ineligible).
	std::vector<PlacementUse> uses;
	// What this graph's own pools needed in its plan, by memory class (index 1 to 3), and in total.
	std::array<uint64_t, 4> pooledBytesByClass{};
	uint64_t pooledBytes = 0;
	// The bytes this graph placed from a frame placement (FramePlacementVersion) in its plan.
	uint64_t framePlacedBytes = 0;
	// A hash of the epoch, the ranks and the uses. Two summaries with the same hash lead to the same frame placement.
	uint64_t hash = 0;

	/** @brief Sorts the uses, merges repeated keys and sets hash. Call it once the summary is filled in. */
	void Finish();
};

class FramePlacementVersion;

/** @brief What a frame placement is computed from. */
struct FramePlacementInputs {
	// The epochs in the order the frame runs them. Epochs with a summary and not in the order follow it, in ascending order.
	std::vector<uint32_t> epochOrder;
	// Epochs that may run more than once a frame. A resource that several epochs use spans the whole slot of each repeated
	// epoch at its ends.
	std::vector<uint32_t> repeatedEpochs;
	std::vector<std::shared_ptr<const PlacementSummary>> summaries;
	// Beam search instead of the greedy packings (alias::PackBeamSearch).
	bool beamSearch = false;
	// The layout in use. Its resources keep their places where they can, so a change elsewhere moves nothing else, and its blocks keep
	// their memory. Null: everything is packed afresh.
	std::shared_ptr<const FramePlacementVersion> previous;
	// Blocks of `previous` (their pool ids) that everything leaves, so their memory goes (FramePlacementVersion::Compact).
	std::vector<uint64_t> emptied;
};

/** @brief One memory block of a frame placement. Its memory never grows or moves. */
struct FramePlacementBlock {
	uint64_t backendMask = 0;
	uint8_t memoryClass = 0;
	uint64_t capacity = 0, alignment = 1;
	// Its identity: layouts whose blocks have the same one place in the same memory. Also for memory statistics and the alias ledger.
	uint64_t poolID = 0;
	uint32_t members = 0;
};

/** @brief The memory of one block (FramePlacementMemory::Heaps). */
struct FramePlacementHeapInfo {
	uint8_t memoryClass = 0;
	uint64_t backendMask = 0;
	uint64_t capacity = 0, poolID = 0;
	bool current = false;  // false: no layout in use or on its way has the block, and what is still placed in it keeps it alive
	// Owners of the heap now: the placements made in it, the bindings and recordings that hold them, and FramePlacementMemory's own
	// reference to a current one.
	long references = 0;
	const AliasHeapGeneration* identity = nullptr;
};

/**
 * @brief The memory of the blocks of one host's layouts.
 *
 * A block is made when something is first placed in it. Layouts that have the same block (Block::poolID) share its memory, so a graph
 * still on the layout before and one on the next may place over the same bytes. The alias ledger orders their uses, as for any
 * placed resource. The host names the blocks it keeps. Another block's memory goes with the last placement made in it.
 *
 * Any thread.
 */
class FramePlacementMemory {
public:
	using HeapInfo = FramePlacementHeapInfo;

	FramePlacementMemory() = default;
	~FramePlacementMemory();
	FramePlacementMemory(const FramePlacementMemory&) = delete;
	FramePlacementMemory& operator=(const FramePlacementMemory&) = delete;
	/** @brief The block's memory, allocated when there is none. versionID is for the log. Throws on failure. */
	std::shared_ptr<const AliasHeapGeneration> Acquire(const FramePlacementBlock& block, uint64_t versionID);
	/** @brief Keeps the memory of these blocks (pool ids) while nothing is placed in it, and no longer that of others. */
	void Keep(const std::vector<uint64_t>& poolIDs);
	/** @brief The kept blocks' memory, in bytes. */
	uint64_t Bytes() const;
	/** @brief The memory of every block, the kept ones first, then those only placements keep alive. */
	std::vector<HeapInfo> Heaps() const;

private:
	struct Heap {
		FramePlacementBlock block;
		bool kept = false;
		TrackedHandle allocation;                           // while kept
		std::shared_ptr<const AliasHeapGeneration> keeper;  // while kept
		std::weak_ptr<const AliasHeapGeneration> heap;
	};
	mutable std::mutex m_mutex;
	std::map<uint64_t, Heap> m_heaps;  // by pool id
};

/**
 * @brief One placement of every alias candidate of a frame, across all its epoch graphs.
 *
 * The frame's timeline is the epochs in order, each a slot holding its ranks. A resource's lifetime is the union of its
 * uses across epochs. The resources are packed per memory class and backend set, so two resources share
 * bytes only when their lifetimes do not overlap in the frame. A resource several epochs use is placed only when it is
 * versioned: a graph that placed it for itself would move it under the others.
 *
 * The first layout has one block per memory class and backend set. A later one keeps the blocks of the one before and adds a
 * block for what does not fit, so growing moves nothing. Compact empties blocks again.
 *
 * A version is immutable once computed. Its blocks' memory is made when a graph first places into one (AcquireBlock).
 *
 * Deterministic: the same inputs give the same layout and the same LayoutHash.
 */
class FramePlacementVersion {
public:
	/** @brief An epoch's slot in the frame's timeline. */
	struct Slot {
		uint32_t epoch = 0;
		uint32_t base = 0;       // the timeline position of the epoch's rank 0
		uint32_t rankCount = 0;
		bool repeated = false;
		PlacementMemory memory = PlacementMemory::PrivatePools;
	};
	using Block = FramePlacementBlock;
	/** @brief A resource's ranks in one epoch. */
	struct Use {
		uint32_t epoch = 0;
		uint32_t firstRank = 0, lastRank = 0;
		bool firstUseWrites = false;
		uint64_t key = 0;  // its key in that epoch's summary
	};
	/**
	 * @brief One resource and where it goes. Uses of several epochs are one entry when they name the same resource (its
	 * identity), never by name: two epochs' resources with the same key but different identities are two entries.
	 */
	struct Entry {
		uint64_t key = 0;  // its key in its first epoch's summary
		uint64_t objectId = 0;  // PlacementUse::objectId when the summaries were taken
		std::string name;
		uint64_t size = 0, alignment = 1;
		uint8_t memoryClass = 0;
		uint64_t backendMask = 0;
		std::vector<Use> uses;  // in frame order
		uint32_t frameFirst = 0, frameLast = 0;  // its lifetime on the frame's timeline, inclusive
		bool placed = false;
		uint32_t block = UINT32_MAX;
		uint64_t offset = 0;
		// Its contents cross runs (PlacementUse::loopCrossing): its lifetime spans the whole slot of every epoch that uses it.
		bool acrossRuns = false;
		bool versioned = false;  // a versioned resource: objectId is its slot's id and 1
		// Why it is not placed. Empty when placed.
		std::string reason;
		// Left out by a diagnostic switch (ORG_FRAME_PLACEMENT_EXCLUDE or _EXCLUDE_NAMES).
		bool excluded = false;
		bool MultiEpoch() const noexcept { return uses.size() > 1; }
		// The use in an epoch, or null.
		const Use* UseIn(uint32_t epoch) const noexcept;
	};

	/**
	 * @brief The ORG_FRAME_PLACEMENT_EXCLUDE_MODE switch: true when each entry a diagnostic switch leaves out takes an alias pool of
	 * its own in its graph, so exactly one resource moves out of the shared bytes; false when it joins its graph's own pools.
	 */
	static bool ExcludedGetOwnPool();
	/**
	 * @brief The ORG_FRAME_PLACEMENT_PAD switch in bytes (0 when unset): every block is this much larger, and what is placed in it
	 * starts this far in. Layouts then differ while the set of resources stays the same.
	 */
	static uint64_t PadBytes();

	/** @brief Computes the placement. id: the version's number. */
	static std::shared_ptr<FramePlacementVersion> Compute(const FramePlacementInputs& inputs, uint64_t id);
	/**
	 * @brief The same resources with one block of inputs.previous emptied: the one that gives back the most memory for each epoch that has
	 * to change, in gaps of the other blocks or in a smaller new one. When no single block can go, all blocks of one memory class and
	 * backend set are packed anew. Null when nothing gives back at least `least` bytes.
	 */
	static std::shared_ptr<FramePlacementVersion> Compact(FramePlacementInputs inputs, uint64_t id, uint64_t least);

	FramePlacementVersion() = default;
	FramePlacementVersion(const FramePlacementVersion&) = delete;
	FramePlacementVersion& operator=(const FramePlacementVersion&) = delete;

	uint64_t Id() const noexcept { return m_id; }
	const std::vector<Slot>& Slots() const noexcept { return m_slots; }
	const std::vector<Block>& Blocks() const noexcept { return m_blocks; }
	const std::vector<Entry>& Entries() const noexcept { return m_entries; }
	/** @brief The entry for an epoch's key (PlacementUse::key), or null. */
	const Entry* Find(uint64_t key, uint32_t epoch) const noexcept;
	/** @brief The entry for a resource identity (PlacementUse::objectId), or null. */
	const Entry* FindObject(uint64_t objectId) const noexcept;
	/** @brief The blocks Compact emptied (FramePlacementInputs::emptied). Empty for any other layout. */
	const std::vector<uint64_t>& Emptied() const noexcept { return m_emptied; }
	/**
	 * @brief Whether this layout only finishes what the one before it began: it closes gaps, or no graph reported other uses since
	 * that one was adopted. Then its cause is older than that adoption. The host's FramePlacement tells (SetOnlyOlderReports).
	 */
	bool ContinuesBase() const noexcept { return !m_emptied.empty() || m_onlyOlderReports; }
	/** @brief Before the version is shared. */
	void SetOnlyOlderReports(bool only) noexcept { m_onlyOlderReports = only; }
	/**
	 * @brief The epochs that have a resource in another place here than in `from` (null: no layout), in ascending order. Placed or no
	 * longer placed counts, and so does sharing it with other epochs or no longer. A graph of any other epoch runs the same on both.
	 */
	std::vector<uint32_t> ChangedEpochs(const FramePlacementVersion* from) const;
	/** @brief A versioned resource that is in another place in one layout than in another (ChangedVersions). */
	struct ChangedVersion {
		uint64_t slotID = 0;  // IVersionedResource::SlotID
		bool placed = false;  // false: its versions get memory of their own
		std::string name;
	};
	/**
	 * @brief The versioned resources that need a new version when this layout replaces `from` (null: no layout): made at its place
	 * (MaterializeAtPlacement), or in memory of its own when this layout doesn't place it.
	 */
	std::vector<ChangedVersion> ChangedVersions(const FramePlacementVersion* from) const;
	/** @brief The id of the layout this one was computed from (FramePlacementInputs::previous), 0 for none. */
	uint64_t BaseId() const noexcept { return m_baseId; }
	/** @brief Whether an epoch has a slot. */
	bool HasEpoch(uint32_t epoch) const noexcept;
	/** @brief A hash of the slots, blocks and entries. It leaves the id out, so two versions with one layout match. */
	uint64_t LayoutHash() const noexcept { return m_layoutHash; }
	/**
	 * @brief A hash of where the placed resources are, and of nothing else: not their ranks, their identities or what is not placed.
	 * While it stays the same, no resource has to move.
	 */
	uint64_t PlacementHash() const noexcept { return m_placementHash; }
	/** @brief What the blocks would need if they were packed afresh. Less than Bytes when keeping resources in place left gaps. */
	uint64_t FreshBytes() const noexcept { return m_freshBytes; }
	/** @brief The gaps are worth moving resources for: the blocks are more than 10% and 32 MiB larger than a fresh packing. */
	bool Fragmented() const noexcept;
	/** @brief The blocks' capacities, in total and by memory class. */
	uint64_t Bytes() const noexcept;
	uint64_t BytesOfClass(uint8_t memoryClass) const noexcept;
	/** @brief The step of the frame at which the placed resources of one memory class need the most. */
	struct Peak {
		uint32_t position = 0;          // on the frame's timeline; the first one with this many bytes
		uint64_t bytes = 0;             // what lives there. The blocks are at least this large: packing may leave gaps
		std::vector<uint32_t> entries;  // indices in Entries() of what lives there, largest first
	};
	Peak PeakOfClass(uint8_t memoryClass) const;
	/** @brief The block's memory (FramePlacementMemory::Acquire). Any thread. Throws for a block the version does not have. */
	std::shared_ptr<const AliasHeapGeneration> AcquireBlock(uint32_t block) const;
	/** @brief Where its blocks' memory comes from. Before any AcquireBlock. */
	void SetMemory(std::shared_ptr<FramePlacementMemory> memory) { m_memory = std::move(memory); }

private:
	bool SamePlace(const Entry& entry, const FramePlacementVersion& other, const Entry& there) const;
	uint64_t m_id = 0;
	uint64_t m_baseId = 0;
	bool m_onlyOlderReports = false;  // SetOnlyOlderReports
	std::vector<uint64_t> m_emptied;
	uint64_t m_layoutHash = 0;
	uint64_t m_placementHash = 0;
	uint64_t m_freshBytes = 0;
	std::vector<Slot> m_slots;
	std::vector<Block> m_blocks;
	std::vector<Entry> m_entries;
	std::map<std::pair<uint64_t, uint32_t>, uint32_t> m_entryByKey;  // by key and epoch
	std::unordered_map<uint64_t, uint32_t> m_entryByObject;
	std::shared_ptr<FramePlacementMemory> m_memory;  // SetMemory
};

/**
 * @brief Gives a resource that has no memory yet the place a layout has for a versioned resource, so it can be made that
 * resource's next version. False, with nothing done, when the layout doesn't place it or the resource has another size or kind of
 * memory than the layout planned for. The resource keeps the block's heap alive. Any thread; throws when it can't be made.
 */
bool MaterializeAtPlacement(const FramePlacementVersion& placement, uint64_t slotID, Resource& resource);

/** @brief The layout a graph was built for. The host moves it on when a newer one changes nothing for it. */
struct FramePlacementPin {
	std::atomic<std::shared_ptr<const FramePlacementVersion>> version;
};

}  // namespace org
