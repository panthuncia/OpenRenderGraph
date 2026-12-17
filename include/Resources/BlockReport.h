#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "Resources/RelocationHold.h"

namespace rhi::ma {
class Allocation;
}

namespace org {
class Resource;
struct BackingVersion;
struct ResourceBindingSnapshot;
}

// Why the allocator's blocks of video memory are not given back: what lives in each, what keeps it there, and which blocks would go if
// more of it could move. Memory that a resource has to itself is in no block: on D3D12, every render and depth target's.
// A development tool (GraphHost::ReportBlocks, ORG_BLOCK_REPORT). Nothing is gathered until a report is made.
namespace org::relocation {

// How long a keeper keeps memory.
enum class Keep : uint8_t {
    UntilDropped,  // Until it decides to let go: a recording, a cache, a list of old versions.
    UntilGpuDone,  // Until the GPU is past a point that is already known.
    ForAMove,      // It is the destination of a move that is not published yet.
    Idle,          // It is a pool's storage that nobody uses.
};

// Who keeps which memory, as the keepers name themselves for one report.
class Keepers {
public:
    Keepers();
    ~Keepers();
    Keepers(const Keepers&) = delete;
    Keepers& operator=(const Keepers&) = delete;

    void Add(std::string_view who, const std::shared_ptr<const BackingVersion>& version, Keep keep = Keep::UntilDropped);
    void Add(std::string_view who, const std::shared_ptr<const ResourceBindingSnapshot>& binding, Keep keep = Keep::UntilDropped);
    void Add(std::string_view who, Resource& resource, Keep keep);
    void Add(std::string_view who, rhi::ma::Allocation& allocation, Keep keep);

private:
    friend struct BlockReader;
    struct Entry;
    Entry& EntryOf(uint64_t nativeResource);
    static void Name(Entry& entry, std::string_view who, Keep keep);
    std::unordered_map<uint64_t, std::unique_ptr<Entry>> m_entries;  // by native resource
};

// Lists what its owner keeps, for every report made while this lives: for a cache or a pool the graphs don't know. A report calls the
// function on the host's owner thread. Declare it after what the function reads, so it goes first.
class KeeperListing {
public:
    explicit KeeperListing(std::function<void(Keepers&)> list);
    ~KeeperListing();
    KeeperListing(const KeeperListing&) = delete;
    KeeperListing& operator=(const KeeperListing&) = delete;
};

struct BlockReport {
    // Why an allocation doesn't leave its block.
    enum class Stays : uint8_t {
        No,            // It may move as things are.
        UntilGpuDone,  // Only work that the GPU has not finished uses it. It goes by itself.
        Held,          // An upload, outside work or a move's preparation holds it for now. It may move soon.
        Written,       // Passes write it (Class::Written).
        Pinned,        // Class::Pinned.
        NativeHandle,  // Somebody uses its native handle.
        NoWay,         // A kind of resource no move can copy (KindMayMove), whatever its class.
        NoPolicy,      // Nothing says whether it may move: it has no owner record, or the record names no resource.
        Kept,          // A move or a newer version left it behind, or its resource is gone, and somebody still keeps it.
        Idle,          // A pool keeps it for later. Trimming the pool frees it.
        Count
    };
    struct Keeper {
        std::string who;
        Keep keep = Keep::UntilDropped;
    };
    struct Resident {
        uint32_t family = 0;  // in `families`
        std::string name;
        uint64_t offset = 0, size = 0, alignment = 1;
        Stays stays = Stays::No;
        bool buffer = false;
        std::array<uint32_t, static_cast<size_t>(HoldReason::Count)> holds{};
        std::vector<Keeper> keepers;  // of what is left behind, idle, or a move's destination
        // Of what is left behind: references to its version that no keeper named. 1 when there is no version to ask and no keeper.
        // A cache or a recording that shares a named one's snapshot isn't seen.
        uint32_t unknownKeepers = 0;
        // Of what is left behind: how often its resource is held, which keeps the memory too. When nobody named keeps the memory either,
        // it counts as one unknown keeper.
        uint32_t resourceHeld = 0;
        double leftSeconds = 0;  // since its version was left behind, 0 when it was not
    };
    enum class Fate : uint8_t {
        Empty,     // It holds nothing: the allocator keeps it, and trimming frees it.
        Released,  // Everything in it fits into the other blocks.
        Blocked,   // Something in it does not leave. It may take others.
        NoHole,    // Everything may leave, but something fits into no hole of the other blocks.
        Takes,     // It takes what leaves the released blocks.
    };
    struct Block {
        uint32_t pool = 0;  // Blocks with the same number share a pool: only they take each other's allocations.
        bool spillPool = false;
        bool groupPool = false;  // a memory group's pool (MemoryGroup) whose blocks the mover leaves alone: all but StaticTextures
        uint64_t size = 0, used = 0, largestHole = 0;
        double drainingSeconds = -1;  // since new allocations avoid it, below 0 when they don't
        std::vector<Resident> residents;
        Fate now = Fate::Blocked;        // with what may move today
        Fate ifWritten = Fate::Blocked;  // if everything that is Written could move too
    };
    struct Family {  // an owner label of the allocator's
        std::string name;
        uint32_t blocks = 0;  // It has something in this many.
        uint64_t bytes = 0;
        std::array<uint64_t, static_cast<size_t>(Stays::Count)> bytesBy{};
        // The blocks released besides today's if what it has Written could move, and nothing else.
        uint32_t releasedIfWritten = 0;
        uint64_t releasedIfWrittenBytes = 0;
        // The same for what it has Pinned.
        uint32_t releasedIfPinned = 0;
        uint64_t releasedIfPinnedBytes = 0;
    };
    struct Released {
        uint32_t blocks = 0;
        uint64_t bytes = 0;
    };
    // The allocation that keeps the next block of a pool from being released, for want of a hole.
    struct FailedPlacement {
        uint32_t block = 0, resident = 0;
        uint64_t largestHole = 0;  // in the blocks that could take it
    };
    struct Pending {
        std::string queue;
        uint64_t completed = 0, submitted = 0;
    };

    std::vector<Family> families;
    std::vector<Block> blocks;
    Released empty;  // blocks that hold nothing
    // What moves would release: today, and with one thing more.
    Released now, ifWritten, ifKeptLetGo, ifIdleTrimmed;
    Released ifAll;  // with everything movable or let go: the packing alone decides
    // The shared blocks if what never moves had blocks of its own: buffers (while the mover leaves them) and textures with a native
    // handle; then also the pinned and written textures, which leaves only what may move.
    Released ifFixedApart, ifOnlyMovable;
    // The shared blocks' residents by kind, and how many blocks have one of the kind.
    enum class Kind : uint8_t { Buffer, NativeHandle, Pinned, Written, Moves, Other, Count };
    struct KindFigures {
        uint64_t bytes = 0;
        uint32_t count = 0, blocks = 0;
    };
    std::array<KindFigures, static_cast<size_t>(Kind::Count)> sharedKinds{};
    uint32_t sharedBlocks = 0;
    uint64_t sharedBytes = 0, sharedUsed = 0;
    bool buffersMove = false;  // the mover's shared pool moves buffers
    std::vector<FailedPlacement> failedPlacements;  // with what may move today, one a pool at most
    std::vector<Pending> pending;                   // the queues with work that the GPU has not finished
    uint64_t budgetBytes = 0, usageBytes = 0;
    uint64_t unknownBytes = 0;     // of what has a keeper nobody named
    double oldestLeftSeconds = 0;  // the longest that a version left behind has been kept
    std::vector<std::string> ranges;  // the range pool's own report (RangePool::Report), whose pages are in no block
    double stillMilliseconds = 0;  // the host's threads held still
    double readMilliseconds = 0;   // of them, with frees waiting
    double planMilliseconds = 0;

    const Family& FamilyOf(const Resident& resident) const { return families[resident.family]; }
    // For a log: the totals, the families by what their moves would release, and each block that stays although everything Written
    // moved, with what keeps it.
    std::vector<std::string> Lines(size_t mostBlocks = 64) const;
};
const char* StaysName(BlockReport::Stays value) noexcept;
const char* FateName(BlockReport::Fate value) noexcept;

// The host's owner thread, with the host's other threads held still. Reads the blocks and who keeps what is in them. Empty without an
// allocator.
BlockReport ReadBlocks(Keepers& keepers);
// Any thread. Fills what follows from the residents: the fates, the families' figures, what would be released.
void PlanReleases(BlockReport& report);

} // namespace org::relocation
