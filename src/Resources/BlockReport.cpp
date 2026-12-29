#include "Resources/BlockReport.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <list>
#include <mutex>
#include <new>
#include <span>

#include <rhi_allocator.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeviceManager.h"
#include "Render/PublicationBindingBundle.h"
#include "Resources/AllocationRelease.h"
#include "Resources/BackedResource.h"
#include "Resources/Mover.h"
#include "Resources/RangePool.h"
#include "Resources/Relocation.h"
#include "Resources/Resource.h"

namespace org::relocation {

namespace {

using Clock = std::chrono::steady_clock;
using Stays = BlockReport::Stays;
using Fate = BlockReport::Fate;

double MillisecondsSince(Clock::time_point from) noexcept { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

// 0 for an invalid handle.
uint64_t KeyOf(rhi::ResourceHandle handle) noexcept { return handle.valid() ? (uint64_t{handle.generation} << 32) | handle.index : 0; }

double Megabytes(uint64_t bytes) noexcept { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

struct Listings {
    std::mutex mutex;
    std::list<std::pair<const KeeperListing*, std::function<void(Keepers&)>>> entries;
};
Listings& GetListings() {
    static auto* listings = new Listings();  // never destroyed: a listing may go with a static object
    return *listings;
}

} // namespace

const char* StaysName(Stays value) noexcept {
    switch (value) {
    case Stays::No: return "may move";
    case Stays::UntilGpuDone: return "waits for the GPU";
    case Stays::Held: return "held for now";
    case Stays::Written: return "written";
    case Stays::Pinned: return "pinned";
    case Stays::NativeHandle: return "native handle in use";
    case Stays::NoWay: return "no move can copy it";
    case Stays::NoPolicy: return "no policy";
    case Stays::Kept: return "left behind, still kept";
    case Stays::Idle: return "idle in a pool";
    default: return "unknown";
    }
}

const char* FateName(Fate value) noexcept {
    switch (value) {
    case Fate::Empty: return "empty";
    case Fate::Released: return "released";
    case Fate::Blocked: return "blocked";
    case Fate::NoHole: return "no hole";
    case Fate::Takes: return "takes others";
    default: return "unknown";
    }
}

// ---- who keeps what ----

struct Keepers::Entry {
    // Its version, as the first keeper gave it. Held, so its references are counted on a live object.
    std::shared_ptr<const BackingVersion> version;
    std::vector<BlockReport::Keeper> names;
    std::vector<const ResourceBindingSnapshot*> bindings;  // each listed once, however many keepers share it
    uint32_t references = 0;                               // to the version, by the bindings and by the keepers that gave it itself
};

Keepers::Keepers() = default;
Keepers::~Keepers() = default;

Keepers::Entry& Keepers::EntryOf(uint64_t nativeResource) {
    auto& entry = m_entries[nativeResource];
    if (!entry) entry = std::make_unique<Entry>();
    return *entry;
}

void Keepers::Name(Entry& entry, std::string_view who, Keep keep) {
    for (const auto& known : entry.names)
        if (known.who == who && known.keep == keep) return;
    entry.names.push_back({std::string(who), keep});
}

void Keepers::Add(std::string_view who, const std::shared_ptr<const BackingVersion>& version, Keep keep) {
    const auto key = version ? KeyOf(version->allocation.resource.GetHandle()) : 0;
    if (!key) return;
    auto& entry = EntryOf(key);
    if (!entry.version) entry.version = version;
    if (entry.version == version) ++entry.references;
    Name(entry, who, keep);
}

void Keepers::Add(std::string_view who, const std::shared_ptr<const ResourceBindingSnapshot>& binding, Keep keep) {
    const auto key = binding ? KeyOf(binding->resource.GetHandle()) : 0;
    if (!key) return;
    auto& entry = EntryOf(key);
    if (const auto& version = binding->backingVersion) {
        if (!entry.version) entry.version = version;
        if (entry.version == version && std::ranges::find(entry.bindings, binding.get()) == entry.bindings.end()) {
            entry.bindings.push_back(binding.get());
            entry.references += binding->VersionReferences();
        }
    }
    Name(entry, who, keep);
}

void Keepers::Add(std::string_view who, Resource& resource, Keep keep) {
    if (const auto key = KeyOf(resource.GetAPIResource().GetHandle())) Name(EntryOf(key), who, keep);
}

void Keepers::Add(std::string_view who, rhi::ma::Allocation& allocation, Keep keep) {
    if (const auto key = KeyOf(allocation.GetResource().GetHandle())) Name(EntryOf(key), who, keep);
}

KeeperListing::KeeperListing(std::function<void(Keepers&)> list) {
    auto& listings = GetListings();
    std::scoped_lock lock(listings.mutex);
    listings.entries.emplace_back(this, std::move(list));
}

KeeperListing::~KeeperListing() {
    auto& listings = GetListings();
    std::scoped_lock lock(listings.mutex);
    std::erase_if(listings.entries, [&](const auto& entry) { return entry.first == this; });
}

// ---- reading ----

struct BlockReader {
    struct Allocation {
        rhi::ma::Allocation* allocation = nullptr;
        uint64_t offset = 0, size = 0;
    };
    BlockReport report;
    std::vector<Allocation> allocations;  // every block's, in the blocks' order
    std::vector<size_t> firsts;           // by block
    std::unordered_map<std::string_view, uint32_t> families;
    // References taken while the frees wait. They may be the last ones, so they go after it.
    std::vector<std::shared_ptr<const void>> taken;
    bool failed = false;
    const void* compacted = DeviceManager::GetInstance().CompactedPool();

    // Under a block vector's read lock: only plain values are copied.
    static void Visit(void* context, const rhi::ma::BlockVisit& visited, const rhi::ma::BlockAllocationVisit* allocations, uint32_t count) {
        auto& self = *static_cast<BlockReader*>(context);
        if (self.failed) return;
        try {
            BlockReport::Block block;
            block.pool = visited.vector;
            block.spillPool = visited.spillPool;
            block.groupPool = visited.pool && visited.pool != self.compacted;
            block.size = visited.size;
            block.used = visited.usedBytes;
            block.drainingSeconds = visited.draining ? visited.drainingSeconds : -1.0;
            self.firsts.push_back(self.allocations.size());
            self.report.blocks.push_back(std::move(block));
            for (uint32_t i = 0; i < count; ++i) self.allocations.push_back({allocations[i].allocation, allocations[i].offset, allocations[i].size});
        } catch (...) {
            self.failed = true;
        }
    }

    uint32_t FamilyIndex(const char* label) {
        const std::string_view name = label && *label ? label : "(no owner label)";
        const auto [found, added] = families.try_emplace(name, static_cast<uint32_t>(report.families.size()));
        if (added) report.families.push_back({.name = std::string(name)});
        return found->second;
    }

    // With the frees waiting, so the allocation and its record live.
    BlockReport::Resident Read(const Allocation& entry, Keepers& keepers) {
        BlockReport::Resident resident;
        resident.offset = entry.offset;
        resident.size = entry.size;
        resident.stays = Stays::NoPolicy;
        resident.family = FamilyIndex(entry.allocation ? entry.allocation->GetOwner() : nullptr);
        if (!entry.allocation) return resident;
        auto& allocation = *entry.allocation;
        const auto key = KeyOf(allocation.GetResource().GetHandle());
        if (const auto* name = allocation.GetName()) resident.name = name;
        resident.alignment = (std::max<uint64_t>)(allocation.GetAlignment(), 1);

        const auto listed = key ? keepers.m_entries.find(key) : keepers.m_entries.end();
        auto* kept = listed == keepers.m_entries.end() ? nullptr : listed->second.get();
        const auto has = [&](Keep keep) { return kept && std::ranges::any_of(kept->names, [&](const auto& name) { return name.keep == keep; }); };
        const auto* record = allocation.GetOwnerRecord<RelocationRecord>();
        if (record) {
            resident.buffer = record->IsBuffer();
            const auto weak = record->OwnerWeak();
            auto owner = weak.lock();
            auto version = kept ? kept->version : nullptr;
            // The references to the version that are told apart here: this function's, the list's, and the resource's own.
            long known = 1;
            if (version) ++known;
            BackingVersionOwner::KnownVersion current;
            if (owner) {
                if (resident.name.empty()) resident.name = owner->GetName();
                for (size_t reason = 0; reason < resident.holds.size(); ++reason) resident.holds[reason] = owner->Holds(static_cast<HoldReason>(reason));
                if (auto* versions = dynamic_cast<BackingVersionOwner*>(owner.get())) current = versions->GetKnownVersion();
                if (current.version && KeyOf(current.version->allocation.resource.GetHandle()) != key) current = {};
                if (!version) version = current.version;
                if (version && version == current.version) known += current.kept ? 2 : 1;
            }
            // A pointer that was never set compares equal to an empty one, and an expired one does not.
            const std::weak_ptr<Resource> never;
            const bool gone = !owner && (weak.owner_before(never) || never.owner_before(weak));
            if (gone || record->MovedAway() || (version && version->MovedAway())) {
                if (version) {
                    if (kept) known += static_cast<long>(kept->references);
                    resident.unknownKeepers = static_cast<uint32_t>((std::max)(version.use_count() - known, 0L));
                    resident.leftSeconds = version->LeftSeconds();
                } else if (!kept) {
                    resident.unknownKeepers = 1;
                }
                // Not moved in place, so the resource still has this memory: a pool does, or somebody who has the resource.
                const bool ownerHasIt = owner && !record->MovedAway();
                if (ownerHasIt) {
                    resident.resourceHeld = static_cast<uint32_t>(owner.use_count() - 1);
                    if (!kept) resident.unknownKeepers = (std::max)(resident.unknownKeepers, 1u);
                }
                resident.stays = has(Keep::Idle) ? Stays::Idle
                    : has(Keep::UntilDropped) || resident.unknownKeepers || ownerHasIt ? Stays::Kept : Stays::UntilGpuDone;
                if (kept) resident.keepers = kept->names;
            } else if (has(Keep::Idle)) {
                resident.stays = Stays::Idle;
                resident.keepers = kept->names;
            } else if (resident.holds[static_cast<size_t>(HoldReason::NativeHandle)]) {
                resident.stays = Stays::NativeHandle;
            } else if (has(Keep::ForAMove) || (version && version->State() == VersionState::Prepared)) {
                resident.stays = Stays::Held;
                if (kept) resident.keepers = kept->names;
            } else if (record->GetClass() == Class::Pinned) {
                resident.stays = Stays::Pinned;
            } else if (IgnoreReason why{}; owner && record->ReversionWeak().expired() && !KindMayMove(*owner, &why)) {
                resident.stays = why == IgnoreReason::Pinned ? Stays::Pinned : Stays::NoWay;
            } else if (record->GetClass() == Class::Written) {
                resident.stays = Stays::Written;
            } else if (owner) {
                resident.stays = owner->Held() ? Stays::Held : Stays::No;
            }
            taken.push_back(std::move(owner));
            taken.push_back(std::move(current.version));
        } else if (has(Keep::Idle)) {
            resident.stays = Stays::Idle;
            resident.keepers = kept->names;
        }
        return resident;
    }
};

BlockReport ReadBlocks(Keepers& keepers) {
    BT_ZONE_SCOPE("ORG.Relocation.ReadBlocks");
    auto* allocator = DeviceManager::GetInstance().GetAllocator();
    if (!allocator) return {};
    {
        auto& listings = GetListings();
        std::scoped_lock lock(listings.mutex);
        for (const auto& [listing, list] : listings.entries) list(keepers);
    }
    Service::Get().ListKept(keepers);
    Mover::Get().ListKept(keepers);

    BlockReader reader;
    auto& report = reader.report;
    const auto start = Clock::now();
    {
        // Every free waits, so each allocation and record listed lives until it is read.
        ReleaseHold hold;
        (void)allocator->VisitBlocks(rhi::MemorySegmentGroup::Local, &BlockReader::Visit, &reader);
        if (reader.failed) throw std::bad_alloc();
        for (size_t b = 0; b < report.blocks.size(); ++b) {
            const size_t end = b + 1 < report.blocks.size() ? reader.firsts[b + 1] : reader.allocations.size();
            auto& residents = report.blocks[b].residents;
            residents.reserve(end - reader.firsts[b]);
            for (size_t a = reader.firsts[b]; a < end; ++a) residents.push_back(reader.Read(reader.allocations[a], keepers));
        }
    }
    report.readMilliseconds = MillisecondsSince(start);
    rhi::ma::Budget local{}, nonLocal{};
    allocator->GetBudget(&local, &nonLocal);
    report.budgetBytes = local.budgetBytes;
    report.usageBytes = local.usageBytes;
    report.buffersMove = Mover::Get().SharedBuffersMove();
    if (const auto* pool = RangePool::Active()) report.ranges = pool->MakeReport().Lines();
    return std::move(report);
}

// ---- what would be released ----

namespace {

struct Hole {
    uint32_t block = 0;
    uint64_t offset = 0, size = 0;
};

// The free ranges of a block. What only waits for the GPU counts as free. The residents are sorted by offset.
template <typename Add>
void ForEachHole(const BlockReport::Block& block, Add add) {
    uint64_t cursor = 0;
    for (const auto& resident : block.residents) {
        if (resident.stays == Stays::UntilGpuDone) continue;
        if (resident.offset > cursor) add(cursor, resident.offset - cursor);
        cursor = (std::max)(cursor, resident.offset + resident.size);
    }
    if (block.size > cursor) add(cursor, block.size - cursor);
}

uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept { return (value + alignment - 1) / alignment * alignment; }

// What a resident does in a plan: it stays, it needs a place in another block, or it is freed.
enum class Leaves : uint8_t { No, Moves, Freed };

struct Plan {
    std::vector<Fate> fates;  // by the report's blocks
    std::vector<BlockReport::FailedPlacement> failed;
    BlockReport::Released released;
};

// Empties the sparsest blocks of a pool first, each into the fullest blocks that have a hole. A block goes only when everything in it
// has a place, and a block that took something stays. No move opens a block.
template <typename Leaving>
Plan PlanWith(const BlockReport& report, std::span<const uint32_t> pool, Leaving leaving) {
    Plan plan;
    plan.fates.assign(report.blocks.size(), Fate::Empty);
    struct Source {
        uint32_t block = 0;
        uint64_t moves = 0;
        bool blocked = false;
    };
    std::vector<Source> sources;
    std::vector<Hole> holes;  // the fullest block's first, and each block's together
    std::vector<uint32_t> fullest(pool.begin(), pool.end());
    std::ranges::stable_sort(fullest, std::ranges::greater{}, [&](uint32_t index) { return report.blocks[index].used; });
    for (const auto index : fullest) {
        const auto& block = report.blocks[index];
        ForEachHole(block, [&](uint64_t offset, uint64_t size) { holes.push_back({index, offset, size}); });
        if (block.residents.empty()) continue;
        Source source{index};
        for (const auto& resident : block.residents) {
            const auto leaves = leaving(resident);
            source.blocked |= leaves == Leaves::No;
            if (leaves == Leaves::Moves) source.moves += resident.size;
        }
        if (source.blocked) plan.fates[index] = Fate::Blocked;
        else sources.push_back(source);
    }
    std::ranges::stable_sort(sources, {}, &Source::moves);
    for (const auto& source : sources) {
        auto& fate = plan.fates[source.block];
        if (fate == Fate::Takes) continue;
        const auto& residents = report.blocks[source.block].residents;
        std::vector<uint32_t> movers;
        for (uint32_t i = 0; i < residents.size(); ++i)
            if (leaving(residents[i]) == Leaves::Moves) movers.push_back(i);
        // The large ones have the fewest places to go.
        std::ranges::stable_sort(movers, std::ranges::greater{}, [&](uint32_t i) { return residents[i].size; });
        auto left = holes;
        std::erase_if(left, [&](const Hole& hole) { return hole.block == source.block; });
        std::vector<uint32_t> took;
        fate = Fate::Released;
        for (const auto index : movers) {
            const auto& resident = residents[index];
            // The smallest hole that fits, of the fullest block that has one.
            size_t best = left.size();
            uint64_t largest = 0;
            for (size_t h = 0; h < left.size() && (best == left.size() || left[h].block == left[best].block); ++h) {
                const auto& hole = left[h];
                largest = (std::max)(largest, hole.size);
                if (AlignUp(hole.offset, resident.alignment) + resident.size <= hole.offset + hole.size && (best == left.size() || hole.size < left[best].size))
                    best = h;
            }
            if (best == left.size()) {
                fate = Fate::NoHole;
                if (plan.failed.empty()) plan.failed.push_back({source.block, index, largest});
                break;
            }
            const auto hole = left[best];
            const auto at = AlignUp(hole.offset, resident.alignment);
            took.push_back(hole.block);
            left[best] = {hole.block, at + resident.size, hole.offset + hole.size - at - resident.size};
            if (at > hole.offset) left.insert(left.begin() + static_cast<ptrdiff_t>(best), {hole.block, hole.offset, at - hole.offset});
        }
        if (fate != Fate::Released) continue;
        holes = std::move(left);
        // A blocked block takes others too, but what blocks it is why it stays.
        for (const auto block : took)
            if (plan.fates[block] != Fate::Blocked) plan.fates[block] = Fate::Takes;
        ++plan.released.blocks;
        plan.released.bytes += report.blocks[source.block].size;
    }
    return plan;
}

// A buffer stays while the mover leaves the shared blocks' buffers, whatever the report thinks of it otherwise.
Leaves Today(const BlockReport& report, const BlockReport::Resident& resident) noexcept {
    if (resident.buffer && !report.buffersMove && resident.stays != Stays::UntilGpuDone) return Leaves::No;
    switch (resident.stays) {
    case Stays::No:
    case Stays::Held: return Leaves::Moves;
    case Stays::UntilGpuDone: return Leaves::Freed;
    default: return Leaves::No;
    }
}

using Kind = BlockReport::Kind;

Kind KindOf(const BlockReport::Resident& resident) noexcept {
    if (resident.buffer) return Kind::Buffer;
    switch (resident.stays) {
    case Stays::NativeHandle: return Kind::NativeHandle;
    case Stays::Pinned: return Kind::Pinned;
    case Stays::Written: return Kind::Written;
    case Stays::No:
    case Stays::Held: return Kind::Moves;
    default: return Kind::Other;
    }
}

} // namespace

void PlanReleases(BlockReport& report) {
    BT_ZONE_SCOPE("ORG.Relocation.PlanReleases");
    const auto start = Clock::now();
    report.empty = report.now = report.ifWritten = report.ifKeptLetGo = report.ifIdleTrimmed = report.ifAll = report.ifFixedApart = report.ifOnlyMovable = {};
    report.sharedKinds = {};
    report.sharedBlocks = 0;
    report.sharedBytes = report.sharedUsed = 0;
    report.failedPlacements.clear();
    report.unknownBytes = 0;
    report.oldestLeftSeconds = 0;
    for (auto& family : report.families) family = {.name = std::move(family.name)};
    std::unordered_map<uint32_t, std::vector<uint32_t>> pools;
    std::vector<uint32_t> seenIn(report.families.size(), UINT32_MAX);
    for (uint32_t b = 0; b < report.blocks.size(); ++b) {
        auto& block = report.blocks[b];
        pools[block.pool].push_back(b);
        std::ranges::sort(block.residents, {}, &BlockReport::Resident::offset);
        block.largestHole = 0;
        ForEachHole(block, [&](uint64_t, uint64_t size) { block.largestHole = (std::max)(block.largestHole, size); });
        for (const auto& resident : block.residents) {
            auto& family = report.families[resident.family];
            family.bytes += resident.size;
            family.bytesBy[static_cast<size_t>(resident.stays)] += resident.size;
            if (std::exchange(seenIn[resident.family], b) != b) ++family.blocks;
            if (resident.unknownKeepers) report.unknownBytes += resident.size;
            report.oldestLeftSeconds = (std::max)(report.oldestLeftSeconds, resident.leftSeconds);
        }
        if (block.residents.empty()) {
            ++report.empty.blocks;
            report.empty.bytes += block.size;
        }
    }
    const auto add = [](BlockReport::Released& to, const BlockReport::Released& more) {
        to.blocks += more.blocks;
        to.bytes += more.bytes;
    };
    for (uint32_t b = 0; b < report.blocks.size(); ++b) {
        const auto& block = report.blocks[b];
        if (block.spillPool || block.groupPool) continue;
        ++report.sharedBlocks;
        report.sharedBytes += block.size;
        report.sharedUsed += block.used;
        std::array<bool, static_cast<size_t>(Kind::Count)> seen{};
        for (const auto& resident : block.residents) {
            const auto kind = static_cast<size_t>(KindOf(resident));
            auto& figures = report.sharedKinds[kind];
            figures.bytes += resident.size;
            ++figures.count;
            if (!std::exchange(seen[kind], true)) ++figures.blocks;
        }
    }
    for (const auto& [pool, blocks] : pools) {
        if (!report.blocks[blocks.front()].spillPool && !report.blocks[blocks.front()].groupPool) {
            // Gone from these blocks rather than moved: the estimate keeps today's layout, with their ranges free.
            const auto apart = [&](bool alsoStaying) {
                return PlanWith(report, blocks, [&](const BlockReport::Resident& resident) {
                    switch (KindOf(resident)) {
                    case Kind::Buffer:
                    case Kind::NativeHandle: return Leaves::Freed;
                    case Kind::Pinned:
                    case Kind::Written: return alsoStaying ? Leaves::Freed : Today(report, resident);
                    default: return Today(report, resident);
                    }
                });
            };
            add(report.ifFixedApart, apart(false).released);
            add(report.ifOnlyMovable, apart(true).released);
        }
        // Today's plan, with one kind that stays today leaving too.
        const auto besides = [&](Stays what, Leaves leaves) {
            return PlanWith(report, blocks, [&](const BlockReport::Resident& resident) { return resident.stays == what ? leaves : Today(report, resident); });
        };
        const auto now = PlanWith(report, blocks, [&](const BlockReport::Resident& resident) { return Today(report, resident); });
        const auto written = besides(Stays::Written, Leaves::Moves);
        const auto all = PlanWith(report, blocks, [](const BlockReport::Resident& resident) {
            return resident.stays == Stays::UntilGpuDone || resident.stays == Stays::Kept || resident.stays == Stays::Idle ? Leaves::Freed : Leaves::Moves;
        });
        add(report.now, now.released);
        add(report.ifWritten, written.released);
        add(report.ifKeptLetGo, besides(Stays::Kept, Leaves::Freed).released);
        add(report.ifIdleTrimmed, besides(Stays::Idle, Leaves::Freed).released);
        add(report.ifAll, all.released);
        report.failedPlacements.insert(report.failedPlacements.end(), now.failed.begin(), now.failed.end());
        std::vector<uint8_t> writes(report.families.size(), 0), pins(report.families.size(), 0);
        for (const auto b : blocks) {
            report.blocks[b].now = now.fates[b];
            report.blocks[b].ifWritten = written.fates[b];
            for (const auto& resident : report.blocks[b].residents) {
                if (resident.stays == Stays::Written) writes[resident.family] = 1;
                if (resident.stays == Stays::Pinned) pins[resident.family] = 1;
            }
        }
        const auto alone = [&](uint32_t f, Stays what, uint32_t& released, uint64_t& bytes) {
            const auto plan = PlanWith(report, blocks, [&](const BlockReport::Resident& resident) {
                return resident.stays == what && resident.family == f ? Leaves::Moves : Today(report, resident);
            });
            // It may release fewer: a block chosen now can take the holes that two others needed.
            if (plan.released.bytes <= now.released.bytes) return;
            bytes += plan.released.bytes - now.released.bytes;
            released += plan.released.blocks - (std::min)(now.released.blocks, plan.released.blocks);
        };
        for (uint32_t f = 0; f < writes.size(); ++f) {
            auto& family = report.families[f];
            if (writes[f]) alone(f, Stays::Written, family.releasedIfWritten, family.releasedIfWrittenBytes);
            if (pins[f]) alone(f, Stays::Pinned, family.releasedIfPinned, family.releasedIfPinnedBytes);
        }
    }
    report.planMilliseconds = MillisecondsSince(start);
}

std::vector<std::string> BlockReport::Lines(size_t mostBlocks) const {
    std::vector<std::string> lines;
    uint64_t bytes = 0, used = 0, idle = empty.bytes;
    for (const auto& block : blocks) {
        bytes += block.size;
        used += block.used;
    }
    for (const auto& family : families) idle += family.bytesBy[static_cast<size_t>(Stays::Idle)];
    lines.push_back(std::format("{} blocks, {:.0f} MB, {:.0f} MB used, {:.0f} MB idle (pools and empty blocks); the process uses {:.0f} of its {:.0f} MB budget; "
                                "the host held still {:.2f} ms, frees waited {:.2f} ms, planned in {:.2f} ms",
        blocks.size(), Megabytes(bytes), Megabytes(used), Megabytes(idle), Megabytes(usageBytes), Megabytes(budgetBytes), stillMilliseconds,
        readMilliseconds, planMilliseconds));
    lines.insert(lines.end(), ranges.begin(), ranges.end());
    const auto released = [](const Released& value) { return std::format("{} ({:.0f} MB)", value.blocks, Megabytes(value.bytes)); };
    lines.push_back(std::format("blocks that moves would release: {} today; {} if everything written could move; {} if what was left behind were let go; "
                                "{} if idle storage were trimmed; {} if everything could. Empty already: {}",
        released(now), released(ifWritten), released(ifKeptLetGo), released(ifIdleTrimmed), released(ifAll), released(empty)));
    if (sharedBlocks) {
        static constexpr const char* kKindNames[] = {"buffers", "textures with a native handle", "pinned textures", "written textures", "textures that may move", "other"};
        std::string kinds;
        for (size_t k = 0; k < sharedKinds.size(); ++k)
            if (sharedKinds[k].count)
                kinds += std::format("{}{} {:.1f} MB ({} in {} blocks)", kinds.empty() ? "" : "; ", kKindNames[k], Megabytes(sharedKinds[k].bytes), sharedKinds[k].count,
                    sharedKinds[k].blocks);
        lines.push_back(std::format("shared blocks: {} blocks, {:.0f} MB, {:.0f} MB used{}: {}", sharedBlocks, Megabytes(sharedBytes), Megabytes(sharedUsed),
            buffersMove ? "" : ", buffers stay", kinds));
        lines.push_back(std::format("shared blocks that moves would release with buffers and native-handle textures in blocks of their own: {}; with the pinned and "
                                    "written textures too: {}",
            released(ifFixedApart), released(ifOnlyMovable)));
    }
    if (unknownBytes || oldestLeftSeconds > 0)
        lines.push_back(std::format("left behind: the oldest {:.1f} s ago; {:.1f} MB have a keeper nobody named", oldestLeftSeconds, Megabytes(unknownBytes)));
    for (size_t reason = 0; reason < static_cast<size_t>(HoldReason::Count); ++reason) {
        uint32_t count = 0;
        uint64_t held = 0;
        for (const auto& block : blocks)
            for (const auto& resident : block.residents)
                if (resident.holds[reason]) {
                    ++count;
                    held += resident.size;
                }
        if (count) lines.push_back(std::format("held by {}: {} allocations, {:.1f} MB", HoldReasonName(static_cast<HoldReason>(reason)), count, Megabytes(held)));
    }
    for (const auto& entry : pending)
        lines.push_back(std::format("the GPU has not finished: {} at {} of {}", entry.queue, entry.completed, entry.submitted));
    for (const auto& failed : failedPlacements) {
        const auto& resident = blocks[failed.block].residents[failed.resident];
        lines.push_back(std::format("pool {}: block {} is the next to empty, but '{}' ({}, {:.2f} MB) fits nowhere: the largest hole elsewhere is {:.2f} MB",
            blocks[failed.block].pool, failed.block, resident.name, FamilyOf(resident).name, Megabytes(resident.size), Megabytes(failed.largestHole)));
    }
    std::vector<const Family*> sorted;
    for (const auto& family : families)
        if (family.bytes) sorted.push_back(&family);
    std::ranges::sort(sorted, [](const Family* a, const Family* b) {
        return a->releasedIfWrittenBytes != b->releasedIfWrittenBytes ? a->releasedIfWrittenBytes > b->releasedIfWrittenBytes : a->bytes > b->bytes;
    });
    for (const auto* family : sorted) {
        std::string by;
        for (size_t i = 0; i < family->bytesBy.size(); ++i)
            if (family->bytesBy[i]) by += std::format("{}{} {:.1f}", by.empty() ? "" : ", ", StaysName(static_cast<Stays>(i)), Megabytes(family->bytesBy[i]));
        lines.push_back(std::format("family '{}': {:.1f} MB in {} blocks ({}); if its written ones could move: {} more blocks, {:.0f} MB", family->name,
            Megabytes(family->bytes), family->blocks, by, family->releasedIfWritten, Megabytes(family->releasedIfWrittenBytes)));
        if (family->releasedIfPinned)
            lines.back() += std::format("; if its pinned ones could: {} more blocks, {:.0f} MB", family->releasedIfPinned, Megabytes(family->releasedIfPinnedBytes));
    }
    size_t listed = 0, unlisted = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& block = blocks[b];
        // A nearly empty block is worth a line whatever keeps it: the names say what to give memory of its own, or a class that may move.
        const bool thin = block.used && block.used < block.size / 4;
        if (block.ifWritten != Fate::Blocked && block.ifWritten != Fate::NoHole && !thin) continue;
        if (listed == mostBlocks) {
            ++unlisted;
            continue;
        }
        ++listed;
        auto line = std::format("block {} (pool {}{}): {:.1f} of {:.0f} MB used, largest hole {:.2f} MB{}; today {}; with the written ones moving {}", b, block.pool,
            block.spillPool ? ", spill" : "", Megabytes(block.used), Megabytes(block.size), Megabytes(block.largestHole),
            block.drainingSeconds >= 0 ? std::format(", draining for {:.0f} s", block.drainingSeconds) : "", FateName(block.now), FateName(block.ifWritten));
        // The largest of those that don't leave, and what is held for now.
        std::vector<const Resident*> staying;
        for (const auto& resident : block.residents)
            if (resident.stays == Stays::Held || resident.stays > Stays::Written || (thin && resident.stays == Stays::Written)) staying.push_back(&resident);
        std::ranges::sort(staying, std::ranges::greater{}, &Resident::size);
        constexpr size_t kNamed = 6;
        for (size_t i = 0; i < staying.size() && i < kNamed; ++i) {
            const auto& resident = *staying[i];
            line += std::format("; '{}' ({}) {:.2f} MB {}", resident.name, FamilyOf(resident).name, Megabytes(resident.size), StaysName(resident.stays));
            std::string by;
            const auto name = [&](std::string_view who) { by.append(by.empty() ? " by " : ", ").append(who); };
            for (const auto& keeper : resident.keepers) name(keeper.who);
            for (size_t reason = 0; reason < resident.holds.size(); ++reason)
                if (resident.holds[reason]) name(HoldReasonName(static_cast<HoldReason>(reason)));
            if (resident.unknownKeepers) name(std::format("{} nobody named", resident.unknownKeepers));
            line += by;
            if (resident.leftSeconds > 0) line += std::format(", for {:.1f} s", resident.leftSeconds);
            if (resident.resourceHeld) line += std::format(" (its resource is held {} times)", resident.resourceHeld);
        }
        if (staying.size() > kNamed) line += std::format("; {} more", staying.size() - kNamed);
        lines.push_back(std::move(line));
    }
    if (unlisted) lines.push_back(std::format("{} more blocks stay", unlisted));
    return lines;
}

} // namespace org::relocation
