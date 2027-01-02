#include "Render/RenderGraph/FramePlacement.h"

#include <algorithm>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#include <spdlog/spdlog.h>

#include "AliasPacking.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Resources/OutOfMemory.h"
#include "OpenRenderGraph/GpuLedger.h"
#include "OpenRenderGraph/Switches.h"
#include "Render/RenderGraph/Aliasing/RenderGraphAliasingSubsystem.h"
#include "Resources/MemoryStatisticsComponents.h"

namespace org {

namespace {
// Pool ids of frame placement blocks: apart from the planner's pools and the frame alias arena's blocks.
constexpr uint64_t kFramePlacementPoolBase = 0xF9A0000000000000ull;
constexpr uint64_t kBlockGranularity = 64ull * 1024ull;

struct Hasher {
	uint64_t h = 0xcbf29ce484222325ull;
	void Mix(uint64_t value) noexcept {
		h ^= value;
		h *= 0x100000001b3ull;
		h ^= h >> 29;
	}
};

uint64_t AlignUp(uint64_t value, uint64_t alignment) {
	return alignment <= 1 ? value : (value + alignment - 1) / alignment * alignment;
}

// The diagnostic switches that change what is placed and where. Read once: a test sets them for the whole run.
struct PlacementSwitches {
	// Memory classes left out (bit 1 << class: 2 buffers, 4 render-target or depth textures, 8 other textures), 16 versioned
	// resources, 32 resources several epochs use.
	uint64_t excludeMask = 0;
	std::vector<std::string> excludeNames;  // left out when the name contains one of these
	bool ownPool = false;
	uint64_t pad = 0;
};

const PlacementSwitches& Switches() {
	static const PlacementSwitches switches = [] {
		PlacementSwitches out;
		out.excludeMask = runtime::SwitchNumber("ORG_FRAME_PLACEMENT_EXCLUDE").value_or(0);
		if (const auto names = runtime::SwitchValue("ORG_FRAME_PLACEMENT_EXCLUDE_NAMES")) {
			for (size_t at = 0; at <= names->size();) {
				const size_t end = (std::min)(names->find(',', at), names->size());
				if (end > at) out.excludeNames.push_back(names->substr(at, end - at));
				at = end + 1;
			}
		}
		out.ownPool = runtime::SwitchNumber("ORG_FRAME_PLACEMENT_EXCLUDE_MODE").value_or(0) == 1;
		out.pad = AlignUp(runtime::SwitchNumber("ORG_FRAME_PLACEMENT_PAD").value_or(0), 64) * 1024;
		if (out.excludeMask || !out.excludeNames.empty())
			spdlog::info("Frame placement: diagnostic exclusion: class mask {:#x}, {} names, excluded entries go to {}", out.excludeMask,
				out.excludeNames.size(), out.ownPool ? "an alias pool of their own" : "their graph's pools");
		if (out.pad) spdlog::info("Frame placement: diagnostic padding: blocks {} KiB larger, entries shifted by it", out.pad / 1024);
		return out;
	}();
	return switches;
}

// Why the diagnostic switches leave an entry out, or null.
const char* ExcludedBy(const FramePlacementVersion::Entry& entry) {
	const auto& switches = Switches();
	if ((switches.excludeMask >> alias::AliasClassKind(entry.memoryClass)) & 1) return "excluded by class (ORG_FRAME_PLACEMENT_EXCLUDE)";
	if ((switches.excludeMask & 16) && entry.versioned) return "excluded as versioned (ORG_FRAME_PLACEMENT_EXCLUDE)";
	if ((switches.excludeMask & 32) && entry.MultiEpoch()) return "excluded as used by several epochs (ORG_FRAME_PLACEMENT_EXCLUDE)";
	for (const auto& name : switches.excludeNames)
		if (entry.name.find(name) != std::string::npos) return "excluded by name (ORG_FRAME_PLACEMENT_EXCLUDE_NAMES)";
	return nullptr;
}

// Logs each excluded resource once per run, so a test's log names exactly what moved.
void LogExcluded(const FramePlacementVersion::Entry& entry) {
	static std::mutex mutex;
	static std::set<std::string> logged;
	std::lock_guard lock(mutex);
	if (logged.insert(entry.name).second)
		spdlog::info("Frame placement: '{}' (class {}, {} bytes, {} epochs) {}; it goes to {}", entry.name, entry.memoryClass, entry.size,
			entry.uses.size(), entry.reason, Switches().ownPool ? "an alias pool of its own" : "its graph's pools");
}

// Where a layout puts the members of one memory class and backend set.
struct Packed {
	std::vector<FramePlacementVersion::Block> blocks;  // the previous layout's that still hold something, then at most one new one
	std::vector<std::pair<uint32_t, uint64_t>> places;  // per member, its block in blocks and its offset, or UINT32_MAX
};

// Packs members into the previous layout's blocks, then a new one. A block's memory never grows or moves, so what stays in its block at
// its offset keeps its memory. Members that cannot keep their place, and new ones, go to the lowest free offset of the first block they
// fit in, largest first. What fits in none shares a new block. Two members conflict when their lifetimes meet.
Packed PackAround(const std::vector<FramePlacementVersion::Entry*>& members, const FramePlacementInputs& inputs, uint32_t newOrdinal) {
	using Entry = FramePlacementVersion::Entry;
	Packed packed;
	packed.places.assign(members.size(), {UINT32_MAX, 0});
	const auto index = [&](size_t i) -> const Entry& { return *members[i]; };
	const auto meet = [&](size_t a, size_t b) {
		return index(a).frameFirst <= index(b).frameLast && index(b).frameFirst <= index(a).frameLast;
	};
	const auto* previous = inputs.previous.get();
	std::unordered_map<uint32_t, uint32_t> carried;  // the previous layout's block: its index here
	if (previous)
		for (uint32_t b = 0; b < previous->Blocks().size(); ++b) {
			const auto& block = previous->Blocks()[b];
			if (block.memoryClass != index(0).memoryClass || block.backendMask != index(0).backendMask
				|| std::ranges::find(inputs.emptied, block.poolID) != inputs.emptied.end()) continue;
			carried.emplace(b, static_cast<uint32_t>(packed.blocks.size()));
			packed.blocks.push_back(block);
		}
	std::vector<size_t> order(members.size());
	for (size_t i = 0; i < order.size(); ++i) order[i] = i;
	// A resource of more epochs keeps its place first, as moving it makes more graphs build again.
	std::ranges::sort(order, [&](size_t a, size_t b) {
		return std::tuple(index(b).uses.size(), index(b).size, index(a).key, a) < std::tuple(index(a).uses.size(), index(a).size, index(b).key, b);
	});
	std::vector<std::vector<size_t>> placed(packed.blocks.size());
	std::vector<size_t> rest;
	std::unordered_set<const Entry*> claimed;
	for (const auto i : order) {
		const auto& entry = index(i);
		// The same resource by any of its uses: the epoch it was first used in may be another one now.
		const Entry* was = nullptr;
		if (previous)
			for (const auto& use : entry.uses)
				if ((was = previous->Find(use.key, use.epoch))) break;
		const auto block = was && was->placed ? carried.find(was->block) : carried.end();
		const bool keeps = block != carried.end() && was->size == entry.size && was->alignment == entry.alignment
			&& std::ranges::none_of(placed[block->second], [&](size_t other) {
				   const auto offset = packed.places[other].second;
				   return meet(i, other) && was->offset < offset + index(other).size && offset < was->offset + entry.size;
			   })
			&& claimed.insert(was).second;
		if (!keeps) {
			rest.push_back(i);
			continue;
		}
		packed.places[i] = {block->second, was->offset};
		placed[block->second].push_back(i);
	}
	std::ranges::stable_sort(rest, [&](size_t a, size_t b) { return index(a).size > index(b).size; });
	std::vector<size_t> left, inTheWay;
	for (const auto i : rest) {
		bool found = false;
		for (uint32_t b = 0; b < packed.blocks.size() && !found; ++b) {
			if (packed.blocks[b].alignment < index(i).alignment) continue;
			inTheWay.clear();
			for (const auto other : placed[b])
				if (meet(i, other)) inTheWay.push_back(other);
			std::ranges::sort(inTheWay, {}, [&](size_t other) { return packed.places[other].second; });
			uint64_t offset = AlignUp(Switches().pad, index(i).alignment);
			for (const auto other : inTheWay) {
				if (offset + index(i).size <= packed.places[other].second) break;
				offset = (std::max)(offset, AlignUp(packed.places[other].second + index(other).size, index(i).alignment));
			}
			if (offset + index(i).size > packed.blocks[b].capacity) continue;
			packed.places[i] = {b, offset};
			placed[b].push_back(i);
			found = true;
		}
		if (!found) left.push_back(i);
	}
	if (!left.empty()) {
		std::ranges::sort(left);
		std::vector<alias::PackingItem> items;
		items.reserve(left.size());
		for (const auto i : left) items.push_back({index(i).size, index(i).alignment, index(i).frameFirst, index(i).frameLast, index(i).key});
		const auto fresh = inputs.beamSearch ? alias::PackBeamSearch(items) : alias::PackGreedy(items);
		if (fresh.heapEnd) {
			FramePlacementVersion::Block block;
			block.backendMask = index(0).backendMask;
			block.memoryClass = index(0).memoryClass;
			block.alignment = (std::max)(fresh.alignment, kBlockGranularity);
			const uint64_t shift = AlignUp(Switches().pad, block.alignment);
			block.capacity = AlignUp(fresh.heapEnd + shift, kBlockGranularity);
			// The same for two layouts computed from one that add the same block, so either finds the other's memory.
			Hasher identity;
			for (const auto part : {previous ? previous->Id() : uint64_t{0}, uint64_t{newOrdinal}, block.backendMask, uint64_t{block.memoryClass},
					 block.capacity, block.alignment})
				identity.Mix(part);
			block.poolID = kFramePlacementPoolBase | (identity.h & 0xFFFFFFFFFFFFull);
			placed.emplace_back();
			for (size_t i = 0; i < left.size(); ++i) {
				packed.places[left[i]] = {static_cast<uint32_t>(packed.blocks.size()), fresh.offsets[i] + shift};
				placed.back().push_back(left[i]);
			}
			packed.blocks.push_back(block);
		}
	}
	// A block nothing is left in goes.
	std::vector<uint32_t> kept(packed.blocks.size(), UINT32_MAX);
	uint32_t count = 0;
	for (uint32_t b = 0; b < packed.blocks.size(); ++b) {
		if (placed[b].empty()) continue;
		packed.blocks[b].members = static_cast<uint32_t>(placed[b].size());
		packed.blocks[count] = packed.blocks[b];
		kept[b] = count++;
	}
	packed.blocks.resize(count);
	for (auto& [block, offset] : packed.places)
		if (block != UINT32_MAX) block = kept[block];
	return packed;
}
}  // namespace

void PlacementSummary::Finish() {
	std::sort(uses.begin(), uses.end(), [](const PlacementUse& a, const PlacementUse& b) {
		if (a.key != b.key) return a.key < b.key;
		return a.firstRank < b.firstRank;
	});
	// Two candidates of one graph with the same key cannot be told apart by the host. Their ranks merge, and neither is
	// eligible, so both stay on the graph's own path.
	std::vector<PlacementUse> merged;
	merged.reserve(uses.size());
	for (auto& use : uses) {
		if (!merged.empty() && merged.back().key == use.key) {
			auto& kept = merged.back();
			kept.firstRank = (std::min)(kept.firstRank, use.firstRank);
			kept.lastRank = (std::max)(kept.lastRank, use.lastRank);
			kept.eligible = false;
			kept.exclusion = "key not unique in the graph";
			continue;
		}
		merged.push_back(std::move(use));
	}
	uses = std::move(merged);
	Hasher hasher;
	hasher.Mix(epoch);
	hasher.Mix(rankCount);
	hasher.Mix(static_cast<uint64_t>(memory));
	for (const auto& use : uses) {
		hasher.Mix(use.key);
		// A new resource under a key changes the summary, so the host computes again: the version matches uses of several
		// epochs by identity.
		hasher.Mix(use.objectId);
		hasher.Mix(use.firstRank);
		hasher.Mix(use.lastRank);
		hasher.Mix((use.firstUseWrites ? 1u : 0u) | (use.writeGuaranteed ? 2u : 0u) | (use.loopCrossing ? 4u : 0u) | (use.eligible ? 8u : 0u)
			| (use.versioned ? 16u : 0u));
		hasher.Mix(use.size);
		hasher.Mix(use.alignment);
		hasher.Mix(use.memoryClass);
		hasher.Mix(use.backendMask);
	}
	hash = hasher.h;
}

const FramePlacementVersion::Use* FramePlacementVersion::Entry::UseIn(uint32_t epoch) const noexcept {
	for (const auto& use : uses)
		if (use.epoch == epoch) return &use;
	return nullptr;
}

FramePlacementVersion::Peak FramePlacementVersion::PeakOfClass(uint8_t memoryClass) const {
	const auto counts = [&](const Entry& entry) { return entry.placed && alias::AliasClassKind(entry.memoryClass) == memoryClass; };
	// The live bytes change where a lifetime begins and one position after it ends.
	std::map<uint32_t, int64_t> changes;
	for (const auto& entry : m_entries) {
		if (!counts(entry)) continue;
		changes[entry.frameFirst] += static_cast<int64_t>(entry.size);
		changes[entry.frameLast + 1] -= static_cast<int64_t>(entry.size);
	}
	Peak peak;
	int64_t live = 0;
	for (const auto& [position, change] : changes) {
		live += change;
		if (live <= static_cast<int64_t>(peak.bytes)) continue;
		peak.bytes = static_cast<uint64_t>(live);
		peak.position = position;
	}
	if (peak.bytes == 0) return peak;
	for (uint32_t i = 0; i < m_entries.size(); ++i)
		if (counts(m_entries[i]) && m_entries[i].frameFirst <= peak.position && peak.position <= m_entries[i].frameLast) peak.entries.push_back(i);
	std::ranges::stable_sort(peak.entries, std::ranges::greater{}, [&](uint32_t i) { return m_entries[i].size; });
	return peak;
}

std::shared_ptr<FramePlacementVersion> FramePlacementVersion::Compute(const FramePlacementInputs& inputs, uint64_t id) {
	auto version = std::make_shared<FramePlacementVersion>();
	version->m_id = id;
	if (inputs.previous) version->m_baseId = inputs.previous->Id();

	// The slots: the epochs in frame order, then epochs not in the order. Each slot holds the epoch's ranks, with one free
	// position after it, so the last rank of one epoch and the first of the next never coincide.
	std::map<uint32_t, std::shared_ptr<const PlacementSummary>> byEpoch;
	for (const auto& summary : inputs.summaries)
		if (summary) byEpoch[summary->epoch] = summary;
	std::vector<uint32_t> order;
	for (const auto epoch : inputs.epochOrder)
		if (byEpoch.contains(epoch) && std::ranges::find(order, epoch) == order.end()) order.push_back(epoch);
	for (const auto& [epoch, summary] : byEpoch)
		if (std::ranges::find(order, epoch) == order.end()) order.push_back(epoch);
	uint32_t base = 0;
	std::unordered_map<uint32_t, size_t> slotOf;
	for (const auto epoch : order) {
		const auto& summary = *byEpoch.at(epoch);
		Slot slot;
		slot.epoch = epoch;
		slot.base = base;
		slot.rankCount = summary.rankCount;
		slot.repeated = std::ranges::find(inputs.repeatedEpochs, epoch) != inputs.repeatedEpochs.end();
		slot.memory = summary.memory;
		slotOf.emplace(epoch, version->m_slots.size());
		version->m_slots.push_back(slot);
		base += (std::max)(summary.rankCount, 1u) + 1;
	}

	// One entry per resource, its uses in frame order. Uses of several epochs are one resource when they have one identity
	// (PlacementUse::objectId): resources several epochs' graphs share are the same objects. A key is unique within an epoch
	// only, and two epochs' resources with one name are two resources. A use without an identity is a resource of its epoch.
	struct Pending {
		Entry entry;
		std::string ineligible;
		bool firstWriteGuaranteed = false;
		bool loopCrossing = false;
		bool versioned = false;
		size_t firstSlot = 0;
	};
	// (identity, key, epoch): (identity, 0, 0) for a use with an identity, (0, key, epoch) otherwise.
	std::map<std::tuple<uint64_t, uint64_t, uint32_t>, Pending> byKey;
	for (const auto epoch : order) {
		for (const auto& use : byEpoch.at(epoch)->uses) {
			const auto group = use.objectId ? std::tuple(use.objectId, uint64_t{0}, 0u) : std::tuple(uint64_t{0}, use.key, epoch);
			auto [found, inserted] = byKey.try_emplace(group);
			auto& pending = found->second;
			if (inserted) {
				pending.entry.key = use.key;
				pending.entry.objectId = use.objectId;
				pending.firstSlot = slotOf.at(epoch);
				pending.entry.name = use.name;
				pending.entry.size = use.size;
				pending.entry.alignment = (std::max<uint64_t>)(use.alignment, 1);
				pending.entry.memoryClass = use.memoryClass;
				pending.entry.backendMask = use.backendMask;
				pending.firstWriteGuaranteed = use.writeGuaranteed;
			}
			pending.entry.uses.push_back({epoch, use.firstRank, use.lastRank, use.firstUseWrites, use.key});
			pending.loopCrossing = pending.loopCrossing || use.loopCrossing;
			pending.versioned = pending.versioned || use.versioned;
			if (!use.eligible && pending.ineligible.empty())
				pending.ineligible = "epoch " + std::to_string(epoch) + ": " + (use.exclusion.empty() ? std::string("not eligible") : use.exclusion);
		}
	}

	// Lifetimes on the frame's timeline, and whether each entry may be placed.
	for (auto& [key, pending] : byKey) {
		auto& entry = pending.entry;
		const auto& first = entry.uses.front();
		const auto& last = entry.uses.back();
		const auto& firstSlot = version->m_slots[slotOf.at(first.epoch)];
		const auto& lastSlot = version->m_slots[slotOf.at(last.epoch)];
		entry.frameFirst = firstSlot.base + first.firstRank;
		entry.frameLast = lastSlot.base + last.lastRank;
		// A resource several epochs use, at an end that is a repeated epoch, crosses that epoch's runs. It spans the whole
		// slot there. A resource whose contents cross runs spans the whole slots at both ends, whether or not the host lists
		// the epoch as repeated: the mark says it repeats.
		entry.acrossRuns = pending.loopCrossing;
		entry.versioned = pending.versioned;
		const bool spansSlots = entry.MultiEpoch() || pending.loopCrossing;
		if (spansSlots && (firstSlot.repeated || pending.loopCrossing)) entry.frameFirst = firstSlot.base;
		if (spansSlots && (lastSlot.repeated || pending.loopCrossing))
			entry.frameLast = lastSlot.base + (std::max)(lastSlot.rankCount, 1u) - 1;
		if (!pending.ineligible.empty()) entry.reason = pending.ineligible;
		else if (!first.firstUseWrites)
			entry.reason = "previous-frame read: its first use in frame order (epoch " + std::to_string(first.epoch) + ") reads";
		else if (!pending.firstWriteGuaranteed)
			entry.reason = "its first writer in frame order (epoch " + std::to_string(first.epoch) + ") may not write";
		else if (entry.MultiEpoch() && !pending.versioned) entry.reason = "used by several epochs, and not versioned";
		else if (const char* excluded = ExcludedBy(entry)) {
			entry.reason = excluded;
			entry.excluded = true;
			LogExcluded(entry);
		} else entry.placed = true;
	}

	// The entries in an order that does not depend on identities: by their first epoch in frame order, then by key (unique in an
	// epoch). So a rebuild that makes new resources under the same keys gives the same layout.
	std::vector<Pending*> sorted;
	sorted.reserve(byKey.size());
	for (auto& [group, pending] : byKey) sorted.push_back(&pending);
	std::sort(sorted.begin(), sorted.end(), [](const Pending* a, const Pending* b) {
		return std::tuple(a->firstSlot, a->entry.key) < std::tuple(b->firstSlot, b->entry.key);
	});

	// Pack per memory class and backend set, as the planner's pools are kept apart.
	std::map<std::pair<uint64_t, uint8_t>, std::vector<Entry*>> groups;
	for (auto* pending : sorted) {
		if (pending->entry.placed) groups[{pending->entry.backendMask, pending->entry.memoryClass}].push_back(&pending->entry);
	}
	for (auto& [group, members] : groups) {
		std::sort(members.begin(), members.end(), [](const Entry* a, const Entry* b) {
			return std::tuple(a->frameFirst, ~a->size, a->frameLast, a->key) < std::tuple(b->frameFirst, ~b->size, b->frameLast, b->key);
		});
		std::vector<alias::PackingItem> items;
		items.reserve(members.size());
		for (const auto* entry : members) items.push_back({entry->size, entry->alignment, entry->frameFirst, entry->frameLast, entry->key});
		const auto fresh = inputs.beamSearch ? alias::PackBeamSearch(items) : alias::PackGreedy(items);
		version->m_freshBytes += AlignUp(fresh.heapEnd, kBlockGranularity);
		const auto firstBlock = static_cast<uint32_t>(version->m_blocks.size());
		const auto packed = PackAround(members, inputs, firstBlock);
		version->m_blocks.insert(version->m_blocks.end(), packed.blocks.begin(), packed.blocks.end());
		for (size_t i = 0; i < members.size(); ++i) {
			if (packed.places[i].first == UINT32_MAX) continue;
			members[i]->block = firstBlock + packed.places[i].first;
			members[i]->offset = packed.places[i].second;
		}
	}
	// A pack that produced no block (only empty resources) leaves them unplaced.
	for (auto& [key, pending] : byKey)
		if (pending.entry.placed && pending.entry.block == UINT32_MAX) {
			pending.entry.placed = false;
			pending.entry.reason = "no bytes";
		}

	version->m_entries.reserve(sorted.size());
	for (auto* pending : sorted) {
		const auto index = static_cast<uint32_t>(version->m_entries.size());
		for (const auto& use : pending->entry.uses) version->m_entryByKey.emplace(std::pair(use.key, use.epoch), index);
		if (pending->entry.objectId) version->m_entryByObject.emplace(pending->entry.objectId, index);
		version->m_entries.push_back(std::move(pending->entry));
	}

	Hasher hasher;
	for (const auto& slot : version->m_slots) {
		hasher.Mix(slot.epoch);
		hasher.Mix(slot.base);
		hasher.Mix(slot.rankCount);
		hasher.Mix(slot.repeated ? 1 : 0);
	}
	for (const auto& block : version->m_blocks) {
		hasher.Mix(block.backendMask);
		hasher.Mix(block.memoryClass);
		hasher.Mix(block.capacity);
		hasher.Mix(block.alignment);
		hasher.Mix(block.poolID);
	}
	for (const auto& entry : version->m_entries) {
		hasher.Mix(entry.key);
		// The identity only where it decides what the version does: a resource several epochs share. A rebuild that makes an
		// epoch's own resources again keeps the layout.
		if (entry.MultiEpoch()) hasher.Mix(entry.objectId);
		hasher.Mix((entry.placed ? 1 : 0) | (entry.acrossRuns ? 2 : 0));
		hasher.Mix(entry.block);
		hasher.Mix(entry.offset);
		hasher.Mix(entry.frameFirst);
		hasher.Mix(entry.frameLast);
		for (const auto& use : entry.uses) {
			hasher.Mix(use.epoch);
			hasher.Mix(use.firstRank);
			hasher.Mix(use.lastRank);
		}
	}
	version->m_layoutHash = hasher.h;

	Hasher places;
	for (const auto& entry : version->m_entries) {
		if (!entry.placed) continue;
		for (const auto& use : entry.uses) {
			places.Mix(use.epoch);
			places.Mix(use.key);
		}
		places.Mix(version->m_blocks[entry.block].poolID);
		places.Mix(entry.offset);
		places.Mix(entry.size);
		places.Mix(entry.alignment);
	}
	version->m_placementHash = places.h;
	return version;
}

bool FramePlacementVersion::ExcludedGetOwnPool() {
	return Switches().ownPool;
}

uint64_t FramePlacementVersion::PadBytes() {
	return Switches().pad;
}

bool FramePlacementVersion::Fragmented() const noexcept {
	const auto bytes = Bytes();
	return bytes > m_freshBytes + (uint64_t{32} << 20) && bytes > m_freshBytes + m_freshBytes / 10;
}

std::shared_ptr<FramePlacementVersion> FramePlacementVersion::Compact(FramePlacementInputs inputs, uint64_t id, uint64_t least) {
	if (!inputs.previous) return nullptr;
	inputs.emptied.clear();
	const auto as = Compute(inputs, id);
	std::shared_ptr<FramePlacementVersion> best;
	double bestGain = 0.0;
	const auto consider = [&] {
		auto version = Compute(inputs, id);
		if (version->Bytes() + (std::max<uint64_t>)(least, 1) > as->Bytes()) return;
		const auto epochs = version->ChangedEpochs(inputs.previous.get()).size();
		const auto gain = static_cast<double>(as->Bytes() - version->Bytes()) / static_cast<double>((std::max<size_t>)(epochs, 1));
		if (gain <= bestGain) return;
		bestGain = gain;
		version->m_emptied = inputs.emptied;
		best = std::move(version);
	};
	for (const auto& block : as->m_blocks) {
		inputs.emptied = {block.poolID};
		consider();
	}
	// No block can be emptied for a gain by itself: all of one kind of memory at once, which holds twice its memory for a moment.
	if (best) return best;
	std::map<std::pair<uint64_t, uint8_t>, std::vector<uint64_t>> kinds;
	for (const auto& block : as->m_blocks) kinds[{block.backendMask, block.memoryClass}].push_back(block.poolID);
	for (auto& [kind, blocks] : kinds) {
		if (blocks.size() < 2) continue;
		inputs.emptied = std::move(blocks);
		consider();
	}
	return best;
}

const FramePlacementVersion::Entry* FramePlacementVersion::Find(uint64_t key, uint32_t epoch) const noexcept {
	const auto found = m_entryByKey.find(std::pair(key, epoch));
	return found == m_entryByKey.end() ? nullptr : &m_entries[found->second];
}

const FramePlacementVersion::Entry* FramePlacementVersion::FindObject(uint64_t objectId) const noexcept {
	if (!objectId) return nullptr;
	const auto found = m_entryByObject.find(objectId);
	return found == m_entryByObject.end() ? nullptr : &m_entries[found->second];
}

// Whether an entry of this layout is where an entry of another one was: a block both have is the same memory.
bool FramePlacementVersion::SamePlace(const Entry& entry, const FramePlacementVersion& other, const Entry& there) const {
	return entry.offset == there.offset && entry.size == there.size && entry.alignment == there.alignment
		&& m_blocks[entry.block].poolID == other.m_blocks[there.block].poolID;
}

std::vector<FramePlacementVersion::ChangedVersion> FramePlacementVersion::ChangedVersions(const FramePlacementVersion* from) const {
	std::vector<ChangedVersion> changed;
	if (from == this) return changed;
	for (const auto& entry : m_entries) {
		if (!entry.versioned || !entry.placed) continue;
		const auto* other = from ? from->FindObject(entry.objectId) : nullptr;
		if (!other || !other->placed || !SamePlace(entry, *from, *other)) changed.push_back({entry.objectId - 1, true, entry.name});
	}
	if (from)
		for (const auto& entry : from->m_entries) {
			if (!entry.versioned || !entry.placed) continue;
			const auto* now = FindObject(entry.objectId);
			if (!now || !now->placed) changed.push_back({entry.objectId - 1, false, entry.name});
		}
	return changed;
}

std::vector<uint32_t> FramePlacementVersion::ChangedEpochs(const FramePlacementVersion* from) const {
	std::vector<uint32_t> changed;
	if (from == this) return changed;
	const auto note = [&](const FramePlacementVersion& a, const FramePlacementVersion* b) {
		for (const auto& entry : a.m_entries)
			for (const auto& use : entry.uses) {
				const auto* other = b ? b->Find(use.key, use.epoch) : nullptr;
				const bool otherPlaced = other && other->placed;
				if (!entry.placed && !otherPlaced) continue;
				const bool same = entry.placed && otherPlaced && (&a == this ? SamePlace(entry, *b, *other) : SamePlace(*other, a, entry))
					&& entry.acrossRuns == other->acrossRuns && entry.MultiEpoch() == other->MultiEpoch()
					&& (entry.uses.front().epoch == use.epoch) == (other->uses.front().epoch == use.epoch)
					&& (entry.uses.back().epoch == use.epoch) == (other->uses.back().epoch == use.epoch);
				if (!same) changed.push_back(use.epoch);
			}
	};
	note(*this, from);
	if (from) note(*from, this);
	std::ranges::sort(changed);
	changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
	return changed;
}

bool FramePlacementVersion::HasEpoch(uint32_t epoch) const noexcept {
	return std::ranges::any_of(m_slots, [&](const Slot& slot) { return slot.epoch == epoch; });
}

uint64_t FramePlacementVersion::Bytes() const noexcept {
	uint64_t bytes = 0;
	for (const auto& block : m_blocks) bytes += block.capacity;
	return bytes;
}

uint64_t FramePlacementVersion::BytesOfClass(uint8_t memoryClass) const noexcept {
	uint64_t bytes = 0;
	for (const auto& block : m_blocks)
		if (alias::AliasClassKind(block.memoryClass) == memoryClass) bytes += block.capacity;
	return bytes;
}

std::shared_ptr<const AliasHeapGeneration> FramePlacementVersion::AcquireBlock(uint32_t blockIndex) const {
	if (blockIndex >= m_blocks.size()) throw std::out_of_range("A frame placement has no such block");
	if (!m_memory) throw std::logic_error("A frame placement without block memory places nothing");
	return m_memory->Acquire(m_blocks[blockIndex], m_id);
}

namespace {
void GiveUp(TrackedHandle& allocation) noexcept {
	if (!allocation.GetAllocation()) return;
	try {
		DeletionManager::GetInstance().MarkForDelete(std::move(allocation), "RenderGraph frame placement block");
	} catch (...) {
	}
}
}  // namespace

FramePlacementMemory::~FramePlacementMemory() {
	for (auto& [poolID, heap] : m_heaps) GiveUp(heap.allocation);
}

std::shared_ptr<const AliasHeapGeneration> FramePlacementMemory::Acquire(const FramePlacementBlock& block, uint64_t versionID) {
	std::lock_guard lock(m_mutex);
	std::erase_if(m_heaps, [&](const auto& entry) { return entry.first != block.poolID && !entry.second.kept && entry.second.heap.expired(); });
	auto& record = m_heaps[block.poolID];
	if (auto heap = record.heap.lock()) return heap;
	rhi::ma::AllocationDesc allocDesc{};
	allocDesc.heapType = rhi::HeapType::DeviceLocal;
	allocDesc.flags = alias::AliasBlockAllocationFlags();
	allocDesc.extraHeapFlags = alias::AliasClassHeapFlags(block.memoryClass);
	rhi::ResourceAllocationInfo allocInfo{};
	allocInfo.alignment = block.alignment;
	allocInfo.sizeInBytes = block.capacity;
	allocInfo.systemMemoryTypes = alias::AliasClassSystemMemoryTypes(block.memoryClass);
	AllocationTrackDesc trackDesc(0);
	trackDesc.attach
		.Set<MemoryStatisticsComponents::ResourceName>({"RenderGraph Frame Placement"})
		.Set<MemoryStatisticsComponents::ResourceType>({rhi::ResourceType::Unknown})
		.Set<MemoryStatisticsComponents::ResourceUsage>({"RenderGraph alias pools"})
		.Set<MemoryStatisticsComponents::AliasingPool>({block.poolID});
	TrackedHandle allocation;
	if (const auto result = DeviceManager::GetInstance().AllocateMemoryTracked(allocDesc, allocInfo, allocation, trackDesc); !rhi::IsOk(result))
		ThrowNotMade(result, "Failed to allocate frame placement memory", block.capacity);
	// Frame targets and per-frame working memory: over the OS budget, the costliest to leave in system memory.
	DeviceManager::GetInstance().SetResidencyPriority(allocation, rhi::ResidencyPriorityHigh);
	gpu_ledger::NoteOwner(allocation.GetAllocation(),
		[&] { return std::format("FramePlacement block {:#x} class {} version {}", block.poolID, block.memoryClass, versionID); });
	const auto heap = AliasHeapGeneration::Capture(allocation, 1);
	record.block = block;
	record.heap = heap;
	if (record.kept) {
		record.keeper = heap;
		record.allocation = std::move(allocation);
	} else GiveUp(allocation);  // the placements made in it keep it alive through their leases
	spdlog::info("Frame placement {}: block {:#x} allocated: class={} capacity={} resources={}", versionID, block.poolID, block.memoryClass,
		block.capacity, block.members);
	return heap;
}

void FramePlacementMemory::Keep(const std::vector<uint64_t>& poolIDs) {
	std::lock_guard lock(m_mutex);
	for (auto& [poolID, heap] : m_heaps) {
		if (!heap.kept || std::ranges::find(poolIDs, poolID) != poolIDs.end()) continue;
		heap.kept = false;
		if (heap.keeper)
			spdlog::info("Frame placement: block {:#x} let go: class={} capacity={}", poolID, heap.block.memoryClass, heap.block.capacity);
		heap.keeper.reset();
		GiveUp(heap.allocation);
	}
	for (const auto poolID : poolIDs) {
		auto& heap = m_heaps[poolID];
		heap.kept = true;
		if (!heap.keeper) heap.keeper = heap.heap.lock();
	}
	std::erase_if(m_heaps, [](const auto& entry) { return !entry.second.kept && entry.second.heap.expired(); });
}

uint64_t FramePlacementMemory::Bytes() const {
	std::lock_guard lock(m_mutex);
	uint64_t bytes = 0;
	for (const auto& [poolID, heap] : m_heaps)
		if (heap.kept && heap.keeper) bytes += heap.block.capacity;
	return bytes;
}

std::vector<FramePlacementMemory::HeapInfo> FramePlacementMemory::Heaps() const {
	std::lock_guard lock(m_mutex);
	std::vector<HeapInfo> out;
	for (const auto& [poolID, record] : m_heaps) {
		const auto heap = record.heap.lock();
		if (!heap) continue;
		HeapInfo info;
		info.memoryClass = record.block.memoryClass;
		info.backendMask = record.block.backendMask;
		info.capacity = record.block.capacity;
		info.poolID = poolID;
		info.current = record.kept;
		// Less the reference taken here.
		info.references = heap.use_count() - 1;
		info.identity = heap.get();
		out.push_back(info);
	}
	std::ranges::stable_partition(out, [](const HeapInfo& info) { return info.current; });
	return out;
}

}  // namespace org
