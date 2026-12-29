#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/SubmissionFrontier.h"
#include "Resources/RelocationRecord.h"

namespace org {
class BufferBase;
struct BackingVersion;
class Resource;
class ExternalClient;
class GpuTextureBacking;
class GpuBufferBacking;
}

// Resource relocation: a resource keeps its identity (Resource*, global ID, versioned slot) while its backing moves to new
// memory.
//
// Relocations come from sources (IRelocationSource). Service::Commit takes them at the frame boundary, on the GraphHost owner
// thread, and for each one:
// 1. queues the copy of the old backing into the new one, when the relocation asks for it (the relocation batch), and a wait for it
//    on every queue, behind everything the host has queued for submission,
// 2. at the first later commit that finds both submitted, swaps the backing under BackedResource::BackingMutex, which bumps the backing
//    generation. In between readers go on with the old backing, and nothing writes it: a hold, a class other than ReadOnly or another
//    backing calls the move off,
// 3. writes the descriptors of the new backing to new slots, while frames in flight keep the old ones,
// 4. lets go of the version it left (BackingVersion), behind the descriptor manager's frontier one commit later. The version owns the
//    old memory, its descriptor slots and its view ref pair, so they go with its last holder: a recording, a run, or that frontier.
//    Nothing that can name a slot outlives them, except readers that kept a raw index, which must follow within that frame,
// 5. appends an entry to the journal, which clients that cache bindless indices read once a frame.
// So a commit waits for no other thread. Only a move of contents that may change after the copy, or that are in the new storage only
// (Relocation::unwritten is false), is copied and switched in one commit, behind a drain of the host's queued submissions.
namespace org::relocation {

class Keepers;  // Resources/BlockReport.h

// Who produced a relocation.
enum class Source : uint8_t {
    External,  // Another API moved a resource it owns, which ORG imported, and already copied the data.
    Owner,     // An owner that rebuilt its resource itself (streaming windows).
    Stress,    // The ORG_RELOCATION_STRESS debug switch.
    Mover,     // The mover (relocation::Mover): Static backings compacted during play, prepared on its worker.
    Replaced,  // Not a relocation: a planner placed the resource anew, or its owner gave it another backing. Its contents did not move along.
    Count
};
const char* SourceName(Source value) noexcept;

// One move of one resource's backing.
//
// What each source fills in:
// - External: resource (an ExternalTextureResource or ExternalBufferResource), next (the new storage, imported), ready (the other
//   API's copy), retired (whose deleter gives the other API its storage back).
// - Graph resources made again (MakeGraphRelocation, the stress switch): resource, fromGeneration, nextTexture or nextBuffer,
//   copyTarget.
// - Re-versions (IReversion, the mover): resource, copyTarget (a resource of its own over the new memory), adopt.
struct Relocation {
    Relocation();
    ~Relocation();
    Relocation(Relocation&&) noexcept;
    Relocation& operator=(Relocation&&) noexcept;

    // Stable identity: Resource::GetGlobalResourceID. Filled from `resource` when 0.
    uint64_t resourceID = 0;
    // The resource that moves.
    std::shared_ptr<Resource> resource;
    // The backing generation the relocation was made for (BackedResource::GetBackingGeneration). Commit skips it when the
    // backing changed since. 0: not checked (imports, whose sources do not know it).
    uint64_t fromGeneration = 0;
    // The generation after the move. Set by Commit.
    uint64_t toGeneration = 0;
    // Imports: the new native resource.
    rhi::ResourcePtr next;
    // Graph resources: the new backing object, made with the same description.
    std::unique_ptr<GpuTextureBacking> nextTexture;
    std::unique_ptr<GpuBufferBacking> nextBuffer;
    // When set, Commit copies the resource's current backing into this resource in the relocation batch, before the switch.
    // It names the new storage.
    std::shared_ptr<Resource> copyTarget;
    // Keeps memory that another API lent for the old backing. The version the move leaves holds it.
    std::shared_ptr<const void> retired;
    // The GPU point after which the new storage holds the data, when another queue or API copied it. Every queue the
    // graphs use waits for it before their next work. Invalid when nothing needs waiting for. Source::External cannot call its move
    // off, so when the wait or the switch must wait for a later commit, the service keeps the relocation (and retired with it) and
    // tries again at each commit.
    runtime::SubmittedPoint ready{};
    // The size of the old backing, for the counters. Commit fills it from the owner record when 0.
    uint64_t sizeBytes = 0;
    // A re-version: nothing switches in place. The relocation batch copies resource into copyTarget, a resource of its own, and leaves
    // both in Common. Then Commit calls adopt on the owner thread, where the owner makes its users take copyTarget; false calls the
    // move off. resource keeps its memory and descriptors until its owner and its users let it go, so the commit retires nothing of it.
    // The journal entry names both.
    std::function<bool()> adopt;
    // A re-version whose old resource must not be used once its users have the new one: it is written, so work that still named it would
    // read or write lost contents. copyTarget is prepared first (BackedResource::PrepareBackingVersion). Adopting the move makes it
    // current and revokes the old version, and recordings that bound the old one are refused from then on. When something holds the
    // resource (relocation::Hold) the move is left for later: the relocation goes back to its source whole (EndCommit), and copyTarget stays prepared.
    // Any other refusal abandons copyTarget.
    bool strict = false;
    // Nothing writes the resource's contents any more, so the copy may run frames before the switch. The source promises it for a
    // resource it re-versions. A graph resource's class says so (Class::ReadOnly), and Commit checks it again at the switch.
    bool unwritten = false;
    // Buffers: the device addresses before and after the move, set by Commit when it adopts the move. 0 when the buffer has
    // none, and for textures.
    uint64_t oldAddress = 0;
    uint64_t newAddress = 0;
    Source source = Source::Owner;
    // Imports: its place among the moves the service was given, set by Commit. Of two moves of one resource the later one is where the
    // contents are.
    uint64_t foreignOrder = 0;
    // Set by Commit when it will not adopt the relocation (its resource is gone, its backing changed, its copy failed, or a queue
    // could not be made to wait for the copy). A source reads it in EndCommit.
    bool skipped = false;
};

// Resources that trade places in memory without keeping their contents (Service::AdoptSet). One may take the bytes another leaves, so
// they switch together or not at all. Nothing is copied: whoever made the new places orders the first use of each after the last use of
// what was there before.
struct DiscardMoves {
    struct Member {
        std::shared_ptr<Resource> from;  // may still be used until the set is adopted, and never after
        std::shared_ptr<Resource> to;    // a resource of its own at the new place, prepared first (BackedResource::PrepareBackingVersion)
    };
    std::vector<Member> members;
    // Makes every member's users take its new resource. False calls the set off, and then it must have changed nothing.
    std::function<bool()> adopt;
    Source source = Source::Owner;
};

// A producer of relocations. Registered with Service::AddSource.
class IRelocationSource {
public:
    virtual ~IRelocationSource() = default;
    // Owner thread, once per commit, repeated while it fills the whole span: the relocations ready now, written into out
    // from its start. Returns how many it wrote. A source decides what may move (MayMove); Commit only skips moves whose
    // resource is gone, whose backing changed, or whose kind it cannot move.
    virtual size_t Poll(std::span<Relocation> out) = 0;
    // Owner thread, once per commit, before the first Poll.
    virtual void BeginCommit() {}
    // Owner thread, once for what Poll returned in one commit, in the order of the commits: what became of them, after the backings
    // switched. That is a later commit than the one that polled them, or the host's end, when the copies were queued (Service::Commit).
    // Each relocation's toGeneration is set when it was adopted, and skipped when it was not.
    virtual void EndCommit(std::span<Relocation> polled) { (void)polled; }
};

// Whether a backing with this record may move now. When it may not, why says why.
bool MayMove(const RelocationRecord* record, IgnoreReason* why = nullptr) noexcept;

// What the resource itself adds to MayMove. A PerFrame or Mapped buffer (MemoryGroup) never moves (Pinned). A depth-stencil or
// multisampled texture and an externally immutable resource can't be copied by the follow path (Unsupported). Whoever keeps a buffer's
// address or view ref without following its moves must say so with the buffer's class: a ref names the memory it was taken from.
bool KindMayMove(Resource& resource, IgnoreReason* why = nullptr);

// The journal of committed relocations: what moved, and to which backing generation. Clients that cache a resource's bindless
// index or raw handle read it once a frame with a cursor of their own and refresh what moved. An entry only names things, so it keeps
// no memory alive. It is no permission either: whether work may still run is its versions' to say (BackingVersion::MaySubmit).
struct JournalEntry {
    uint64_t sequence = 0;
    uint64_t resourceID = 0;
    // A re-version: the resource that took resourceID's place, which keeps its backing and its indices for those who still use it.
    // 0 for a move in place.
    uint64_t replacementID = 0;
    // The backing generations before and after. Those of two resources, for a re-version.
    uint64_t fromGeneration = 0;
    uint64_t toGeneration = 0;
    // The compatibility generations' numbers before and after (CompatibilityGeneration). They differ after a strict move: what was
    // made from any earlier backing may no longer be used.
    uint64_t fromCompatibility = 0;
    uint64_t toCompatibility = 0;
    Source reason = Source::Owner;
    // Buffers: the device address before and after the move, so a client that wrote the old address into GPU data can rebase
    // it (new = old + (newAddress - oldAddress) for an address inside the buffer). 0 when the buffer has none, and for textures.
    uint64_t oldAddress = 0;
    uint64_t newAddress = 0;
    // Entries with the same number, not 0, switched together (DiscardMoves). One Read returns all of them.
    uint64_t set = 0;
};

class RelocationJournal {
public:
    explicit RelocationJournal(size_t capacity = 4096) : m_entries(capacity ? capacity : 1) {}
    // Any thread. The entry's sequence is set here. Never allocates: the moves it tells of have happened.
    void Append(JournalEntry entry) noexcept { Append(std::span(&entry, 1)); }
    // The same for several, which no reader sees a part of. Sets their sequences.
    void Append(std::span<JournalEntry> entries) noexcept;
    // Any thread. The sequence the next entry gets. A new client starts its cursor here.
    uint64_t Head() const noexcept { return m_head.load(std::memory_order_acquire); }
    // Any thread. The sequence after the last move in place, the only kind that gives a resource other indices and another handle.
    // A cache of those holds while it stands, however many re-versions commit.
    uint64_t InPlaceHead() const noexcept { return m_inPlaceHead.load(std::memory_order_acquire); }
    // Any thread. False, with the cursor moved to Head(), when nothing moved in place since it.
    bool MovedInPlace(uint64_t& cursor) const noexcept {
        const auto head = Head();  // first, so a move after it is found the next time
        if (InPlaceHead() > cursor) return true;
        cursor = head;
        return false;
    }
    // Any thread. Appends the entries from `cursor` on to `out`, and moves `cursor` to Head(). Returns false when entries
    // after `cursor` were dropped (the journal keeps its last `capacity` entries). The client then re-reads everything it
    // caches; `out` still holds the entries that are kept.
    bool Read(uint64_t& cursor, std::vector<JournalEntry>& out) const;

private:
    mutable std::mutex m_mutex;
    std::vector<JournalEntry> m_entries;  // a ring: an entry is at its sequence modulo the size
    std::atomic<uint64_t> m_head{0};
    std::atomic<uint64_t> m_inPlaceHead{0};
};

// What a commit needs from the host. GraphHost::CommitRelocations fills it from its graphs.
struct CommitContext {
    // Submits the relocation batch (the copies). Required when any relocation has a copyTarget. A client of relocation's own
    // (RenderGraph::GetRelocationClient), so the batch never waits for the room other external work takes in a client: the
    // commit holds the uploader lock-out meanwhile.
    ExternalClient* client = nullptr;
    // The client's graphics queue slot.
    uint32_t copySlot = 0;
    // Every queue the graphs run on. Each waits for the relocations' ready points and for the relocation batch (the fence-after,
    // in every mode) before its next work, and only then are the moves adopted. When one of these waits cannot be submitted, no move
    // that depends on it is adopted.
    std::vector<rhi::Queue> queues;
    // Queues the relocation batch's submission behind every submission the host still holds, for the thread that submits them, so the
    // batch is admitted to the ledgers in the order the GPU runs it: after the frame's epochs, whose barriers would otherwise start
    // from states the batch already changed. Never waits: false, with nothing queued, when there is no room. The host runs what it
    // queued before anything in this context goes. Null: each batch is submitted by the commit itself, after beforeSubmit.
    std::function<bool(std::function<void()>)> enqueue;
    // Puts every submission the host still holds on the device's queues (GraphHost::DrainSubmissions), and says whether it waited
    // for another thread. Called before a batch that this commit submits itself.
    std::function<bool()> beforeSubmit;
    // For the overlap check: how many submissions the host still holds ahead of the commit after beforeSubmit. Must be 0.
    std::function<size_t()> submissionsAhead;
    // The queue fence's first half: the points the relocation batch waits for (every queue's latest submitted value, the
    // uploader's included), read just before the batch, on the thread that submits it. Null: none. A host that runs its graphs in another API's stream passes
    // null: work on its off-stream queues may wait for stream points that API has not submitted yet, so a batch in the stream
    // that waited for them could wait on itself. The second half (each queue in `queues` waits for the batch) does not depend
    // on it.
    std::function<std::vector<rhi::TimelinePoint>()> fencePoints;
};

class Service {
public:
    static Service& Get();

    // Any thread. A source is polled at every commit until it is removed.
    void AddSource(std::shared_ptr<IRelocationSource> source);
    void RemoveSource(const IRelocationSource* source);

    // Owner thread, at the frame boundary before any preparation (GraphHost::SealSubmitted calls it through
    // GraphHost::CommitRelocations): switches the moves of the oldest batch whose copies are submitted, and queues the copies of the
    // moves the sources have now. Returns how many relocations were switched. Never runs inside a preparation.
    size_t Commit(const CommitContext& context);

    // Owner thread, outside a preparation: switches every member of the set now, or none. Adopting revokes the old versions, so
    // recordings and tickets that bound one are refused from then on. Null when it switched. Otherwise why not, with every old version
    // still current and every new one still prepared, so the caller may try again: Held (something holds a member), Busy (another
    // move of a member is under way), Unsupported (a member has no prepared destination or no usable source, or is named twice),
    // Stale (adopt said no) or Failed (adopt threw).
    std::optional<IgnoreReason> AdoptSet(const DiscardMoves& set);

    // The overlap check (ORG_RELOCATION_OVERLAP_CHECK, a development switch read once; SetOverlapCheck overrides it). While it
    // is on, each of these is logged as an error and counted (OverlapMisses):
    // - a commit with submissions still held ahead of it (CommitContext::submissionsAhead),
    // - a relocation batch that takes an old backing without waiting for an earlier access to it on another queue
    //   (ExternalClient::SetExclusiveCheck),
    // - an uploader copy recorded while a commit switches its resource (the lock-out failed), or recorded before a move and
    //   submitted after it (NoteUploadRecorded, NoteUploadSubmitted),
    // - a move of a resource outside the ledgers' reach: an import, a mapped or per-frame buffer, or one with an attached API
    //   representation.
    // Any thread.
    void SetOverlapCheck(bool on) noexcept;
    bool OverlapCheck() const noexcept { return m_overlapCheck.load(std::memory_order_acquire); }
    uint64_t OverlapMisses() const noexcept;

    // ORG_RELOCATION_POISON, a development switch read once (SetPoison overrides it): the memory a move leaves is filled with a
    // pattern (0x7FC00000, a quiet NaN as a float) once its retirement frees it, and kept for kPoisonCommits commits after the
    // fill is done before it is freed. A late reader of the old backing then reads the pattern. Memory that cannot take a buffer
    // placed over it (a committed allocation) is freed unfilled and counted. Any thread.
    void SetPoison(bool on) noexcept;
    // Owner thread, after the GPU is idle and the host's threads have ended (host shutdown): calls off the moves not switched yet, and
    // frees everything poisoned and kept, and the relocation batch timestamps' query pool and readback buffer.
    void ReleasePoisoned() noexcept;

    // The uploader, as it records a copy that names the resource (its native resource taken now). Returns what
    // NoteUploadSubmitted takes. Any thread; nothing while the overlap check is off.
    uint64_t NoteUploadRecorded(Resource& resource, const char* what) noexcept;
    // The uploader, as it records a copy of the resource: the GPU point after which the resource's last move is done, while the GPU
    // has not reached it. The copy's batch waits for it. Any thread.
    bool MoveInFlight(const Resource& resource, rhi::TimelinePoint& point) noexcept;

    // What the commits that queued or switched relocations cost since the last call. The parts are the owner thread's time of one
    // commit each, except the last two. A commit without relocations reads the clock once and records nothing. Owner thread.
    struct CommitTimings {
        struct Part {
            double average = 0, p50 = 0, p95 = 0, p99 = 0, max = 0;  // milliseconds
        };
        uint64_t commits = 0;
        uint64_t queued = 0;    // relocations whose copies they queued
        uint64_t switched = 0;  // relocations they switched
        uint64_t waits = 0;     // how often one waited for another thread (CommitContext::beforeSubmit)
        Part total;   // all of Commit
        Part poll;    // the sources' polls and the stress switch's preparation
        Part wait;    // CommitContext::beforeSubmit
        Part queue;   // checking the moves and queuing the batch, or submitting it when the commit does that itself
        Part change;  // the switches, the journal, the retirements and EndCommit
        Part submit;  // recording and submitting one batch and the queues' waits, on the thread that submits
        Part gpu;     // one batch's copies on the GPU, from timestamps
    };
    CommitTimings TakeCommitTimings();
    // The uploader, just before it submits the copy NoteUploadRecorded saw. Any thread.
    void NoteUploadSubmitted(Resource& resource, uint64_t recorded, const char* what) noexcept;

    // Any thread.
    const RelocationJournal& Journal() const noexcept { return m_journal; }
    // Any thread: a resource was given another backing without a relocation (BackingVersionOwner::TakeBacking). For the journal's readers
    // it moved in place.
    void NoteReplaced(JournalEntry entry) noexcept { m_journal.Append(entry); }

    // Owner thread, for a report: the old versions it has not let go of yet, and the poisoned memory.
    void ListKept(Keepers& keepers) const;

    // The ORG_RELOCATION_STRESS debug switch: each commit makes this many ReadOnly graph backings again at a new
    // allocation, copies them in the relocation batch and commits the moves. The environment variable is read
    // once; SetStress overrides it. 0 is off. Any thread.
    void SetStress(uint32_t perCommit) noexcept;
    // The stress switch's seed (ORG_RELOCATION_STRESS_SEED, read once; the clock without it): where its turn through the
    // candidates starts. Logged when stress is on, so a run can be repeated. Set it before the first commit. Owner thread.
    void SetStressSeed(uint64_t seed) noexcept;
    // Reads again the relocation switches the switch source sets (org::runtime::SetSwitchSource calls it). Before the first commit.
    void RereadSwitches() noexcept;
    uint32_t Stress() const noexcept { return m_stress.load(std::memory_order_acquire); }

    // A resource was marked ReadOnly (BackedResource::SetRelocationClass). The stress switch picks from those marked while it is on, so
    // it costs nothing while it is off. Any thread.
    void NoteReadOnly(const std::shared_ptr<Resource>& resource);

    ~Service();

private:
    Service();
    struct Candidates;
    struct Poison;
    struct GpuTimer;
    // Owner thread: reads the timestamps of relocation batches the GPU finished into m_timings.
    void ReadGpuTimes() noexcept;
    // Owner thread, at each commit: fills what was parked for poisoning since, and frees what has been kept long enough.
    void ProcessPoison(const CommitContext& context) noexcept;
    // Owner thread, at each commit: while a development switch is on (stress, the overlap check, poison), every
    // kVerificationLogCommits commits, a line with what moved, why moves were left, the misses and the poison counts.
    void LogVerification() noexcept;
    uint64_t m_commits = 0;  // owner thread
    // Appends up to `count` relocations of resources marked ReadOnly, taken in turn (the stress switch).
    void MakeStressRelocations(uint32_t count, std::vector<Relocation>& out);
    // The moves of one commit, from its polls to their switch.
    struct Batch;
    // Owner thread: checks the batch's moves, and marks those that may go on as queued.
    void CheckMoves(Batch& batch);
    // The thread that submits: the copies of the moves that still stand, and then every queue's wait for them.
    void RunBatch(Batch& batch) noexcept;
    bool SubmitCopies(Batch& batch);
    // Owner thread, once the batch ran: switches the moves nothing called off, and tells the sources. Returns how many.
    size_t SwitchBatch(Batch& batch);
    // Owner thread: none of its moves happens. Its copies ran, or were never queued.
    void CallOff(Batch& batch) noexcept;
    // Owner thread: a foreign move that must wait for a later commit. Its source sees it skipped.
    void PostponeForeign(Relocation& relocation, IgnoreReason reason);
    void NoteOverlapMiss(const char* format, std::string_view name, std::string_view detail = {}) noexcept;
    // Owner thread. Switches a resource to its new backing in place, with the journal entry. `left` is its current version. What the
    // relocation is done with stays in it. False with why when it did not switch. timesUnsealed: the record's count when the copy was
    // queued. A resource written since is not moved. Null for a move without such a count.
    bool SwitchInPlace(Relocation& relocation, std::shared_ptr<const BackingVersion> left, const uint32_t* timesUnsealed, IgnoreReason& why);
    // Owner thread. The re-version at `index`: its owner takes the new resource, and the journal names both. False when it did not.
    bool AdoptReversion(Batch& batch, size_t index);
    // Owner thread, at the start of a commit: the foreign moves earlier commits had to leave. Returns how many were adopted.
    size_t AdoptForeignWaiting(const CommitContext& context);
    // Keeps a foreign move for the next commit. With another one of the same resource that waits already, the later of the two
    // (Relocation::foreignOrder) is kept, whichever came here first.
    void KeepForeign(Relocation&& relocation);

    std::mutex m_sourcesMutex;
    std::vector<std::shared_ptr<IRelocationSource>> m_sources;
    RelocationJournal m_journal;
    uint64_t m_lastSet = 0;  // owner thread
    mutable std::shared_mutex m_movedMutex;
    // The relocating set, under m_movedMutex: per resource in a commit's relocation batch, the batch's signal (invalid until it is
    // submitted). A resource leaves once the GPU reached it. The uploader's batches wait for it (MoveInFlight). RunBatch holds the mutex
    // while it submits: an upload that called a move off too late for the copy then finds the point here.
    struct Relocating {
        rhi::Timeline timeline;
        uint64_t value = 0;
    };
    std::unordered_map<uint64_t, Relocating> m_relocating;
    std::atomic<size_t> m_relocatingCount{0};  // m_relocating's size, so the uploader skips the lock while it is empty
    std::atomic<bool> m_overlapCheck{false};
    std::atomic<uint64_t> m_overlapMisses{0};
    // The stress switch's seed (ORG_RELOCATION_STRESS_SEED, or the clock): where its turn through the candidates starts.
    uint64_t m_stressSeed = 0;
    std::atomic<uint32_t> m_stress{0};
    uint64_t m_stressCommits = 0;  // owner thread: the commits it still runs for (ORG_RELOCATION_STRESS_FRAMES), 0 for no end
    std::unique_ptr<Candidates> m_candidates;
    std::unique_ptr<Poison> m_poison;  // owner thread
    std::unique_ptr<GpuTimer> m_gpuTimer;  // owner thread
    struct Timings;
    std::unique_ptr<Timings> m_timings;  // owner thread
    // Batches whose copies are queued or submitted and whose moves did not switch yet, in their order. Owner thread.
    std::deque<std::unique_ptr<Batch>> m_batches;
    std::unordered_set<uint64_t> m_underWay;  // the resources of their moves: a second move of one waits for the first
    // The versions the last commit's moves left. A reader that pins no version and wrote an old index into data catches up by the next
    // commit, which retires them behind the frontier it takes. That covers the frame in between. Owner thread.
    struct LeftVersion;
    std::vector<LeftVersion> m_left;
    std::vector<std::weak_ptr<const std::vector<LeftVersion>>> m_retiring;  // what earlier commits retired, until the GPU is past it
    // Foreign moves whose wait could not be submitted, or whose resource something held. At most one per resource. Owner thread.
    std::vector<Relocation> m_foreignWaiting;
    uint64_t m_foreignOrder = 0;  // Relocation::foreignOrder of the last one polled
};

inline Service& GetService() { return Service::Get(); }

// Makes a relocation of a graph resource that has a backing of its own (a PixelBuffer, or a BufferBase): a new backing of the
// same description, and a copy of the current backing into it in the relocation batch. Null when the resource may not move
// now (MayMove) or cannot move this way: no backing of its own, placed in an alias heap, multisampled,
// depth-stencil, externally immutable, or represented on other devices. why says which.
// With Source::Mover the new backing goes only into a hole of a block that stays, and why says NoRoom without one.
// Any thread: it takes the resource's backing mutex only while it reads the backing and makes the new one (the mover prepares on
// its worker). The caller hands the result to a commit (from a source's Poll), which checks the generation again.
std::unique_ptr<Relocation> MakeGraphRelocation(const std::shared_ptr<Resource>& resource, Source source, IgnoreReason* why = nullptr);

} // namespace org::relocation
