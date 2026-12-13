#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/SubmissionFrontier.h"
#include "Resources/RelocationRecord.h"

namespace org {
class BufferBase;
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
// 1. copies the old backing into the new one, when the relocation asks for it (the relocation batch),
// 2. swaps the backing under BackedResource::BackingMutex, which bumps the backing generation,
// 3. writes the descriptors of the new backing to new slots, while frames in flight keep the old ones,
// 4. lets go of the version it left (BackingVersion), behind the descriptor manager's frontier one commit later. The version owns the
//    old memory, its descriptor slots and its view ref pair, so they go with its last holder: a recording, a run, or that frontier.
//    Nothing that can name a slot outlives them, except readers that kept a raw index, which must follow within that frame,
// 5. appends an entry to the journal, which clients that cache bindless indices read once a frame.
namespace org::relocation {

class Keepers;  // Resources/BlockReport.h

// Who produced a relocation.
enum class Source : uint8_t {
    External,  // Another API moved a resource it owns, which ORG imported, and already copied the data.
    Owner,     // An owner that rebuilt its resource itself (streaming windows).
    Stress,    // The ORG_RELOCATION_STRESS debug switch.
    Mover,     // The mover (relocation::Mover): Static backings compacted during play, prepared on its worker.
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
// - Re-versions (IReversion, the mover): resource, copyTarget (a resource of its own over the new memory), adopt, nextHeap.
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
    // The heap the new memory lives in, for the mover's placement check (re-versions; the mover reads a new backing's itself).
    rhi::HeapHandle nextHeap{};
    // Buffers: the device addresses before and after the move, set by Commit when it adopts the move. 0 when the buffer has
    // none, and for textures.
    uint64_t oldAddress = 0;
    uint64_t newAddress = 0;
    Source source = Source::Owner;
    // Set by Commit when it will not adopt the relocation (its resource is gone, its backing changed, its copy failed, or a queue
    // could not be made to wait for the copy). A source reads it in EndCommit.
    bool skipped = false;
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
    // Owner thread, once per commit in which Poll returned any: what became of them, after the backings switched. Each relocation's
    // toGeneration is set when it was adopted, and skipped when it was not. Not called when the commit threw.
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
};

class RelocationJournal {
public:
    explicit RelocationJournal(size_t capacity = 4096) : m_entries(capacity ? capacity : 1) {}
    // Owner thread (Service::Commit). The entry's sequence is set here. Never allocates: the moves it tells of have happened.
    void Append(JournalEntry entry) noexcept;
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
    // Called once per commit that has relocations, after the sources were polled and before anything is recorded. The host
    // puts every submission it still holds on the device's queues here (GraphHost::DrainSubmissions), so the relocation batch
    // is admitted to the ledgers in the order the GPU runs it: after the frame's epochs, whose barriers would otherwise start
    // from states the batch already changed.
    std::function<void()> beforeSubmit;
    // For the overlap check: how many submissions the host still holds ahead of the commit after beforeSubmit. Must be 0.
    std::function<size_t()> submissionsAhead;
    // The queue fence's first half: the points the relocation batch waits for (every queue's latest submitted value, the
    // uploader's included), read after beforeSubmit. Null: none. A host that runs its graphs in another API's stream passes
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
    // GraphHost::CommitRelocations). Returns how many relocations were committed. Never runs inside a preparation.
    size_t Commit(const CommitContext& context);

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
    // Owner thread, after the GPU is idle (host shutdown): frees everything poisoned and kept, and the relocation batch timestamps'
    // query pool and readback buffer.
    void ReleasePoisoned() noexcept;

    // The uploader, as it records a copy that names the resource (its native resource taken now). Returns what
    // NoteUploadSubmitted takes. Any thread; nothing while the overlap check is off.
    uint64_t NoteUploadRecorded(Resource& resource, const char* what) noexcept;
    // The uploader, as it records a copy of the resource: the GPU point after which the resource's last move is done, while the GPU
    // has not reached it. The copy's batch waits for it. Any thread.
    bool MoveInFlight(const Resource& resource, rhi::TimelinePoint& point) noexcept;

    // What commits that had relocations cost since the last call: the pickup on the owner thread and the relocation batch's copies
    // on the GPU (timestamps around them, read once the GPU is past them). Owner thread.
    struct CommitTimings {
        uint64_t commits = 0;  // commits that had relocations
        uint64_t moves = 0;    // relocations they committed
        double totalMsSum = 0, totalMsMax = 0;    // Commit, from the first poll to the end
        double pollMsSum = 0, pollMsMax = 0;      // the sources' polls and the stress switch's preparation (on this thread)
        double drainMsSum = 0, drainMsMax = 0;    // CommitContext::beforeSubmit
        double submitMsSum = 0, submitMsMax = 0;  // recording and submitting the relocation batch and the queues' waits
        double adoptMsSum = 0, adoptMsMax = 0;    // the switches, the journal and the retirements
        uint64_t gpuSamples = 0;
        double gpuMsSum = 0, gpuMsMax = 0;        // the relocation batch's copies on the GPU
    };
    CommitTimings TakeCommitTimings() noexcept;
    // The uploader, just before it submits the copy NoteUploadRecorded saw. Any thread.
    void NoteUploadSubmitted(Resource& resource, uint64_t recorded, const char* what) noexcept;

    // Any thread.
    const RelocationJournal& Journal() const noexcept { return m_journal; }

    // Owner thread, for a report: the old versions it has not let go of yet, and the poisoned memory.
    void ListKept(Keepers& keepers) const;

    // The ORG_RELOCATION_STRESS debug switch: each commit makes this many ReadOnly graph backings again at a new
    // allocation, copies them in the relocation batch and commits the moves. The environment variable is read
    // once; SetStress overrides it. 0 is off. Any thread.
    void SetStress(uint32_t perCommit) noexcept;
    // The stress switch's seed (ORG_RELOCATION_STRESS_SEED, read once; the clock without it): where its turn through the
    // candidates starts. Logged when stress is on, so a run can be repeated. Set it before the first commit. Owner thread.
    void SetStressSeed(uint64_t seed) noexcept;
    uint32_t Stress() const noexcept { return m_stress.load(std::memory_order_acquire); }

    // A resource was marked ReadOnly (BackedResource::SetRelocationClass). The stress switch picks from these. Any thread.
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
    // Records and submits the relocation batch: one copy per relocation that has a copyTarget, after `fence`. done: the
    // batch's last signal. Returns false when the submission failed; the relocations are then ignored.
    bool SubmitCopies(const CommitContext& context, std::span<Relocation*> copies, std::span<const rhi::TimelinePoint> fence,
        std::pair<rhi::Timeline, uint64_t>& done);
    void NoteOverlapMiss(const char* format, std::string_view name, std::string_view detail = {}) noexcept;
    // Owner thread. Switches a resource to its new backing in place, with the journal entry and the retirement. False with why, and
    // only the new backing retired, when it did not switch.
    bool SwitchInPlace(Relocation& relocation, IgnoreReason& why);
    // Owner thread, at the start of a commit: the foreign moves earlier commits had to leave. Returns how many were adopted.
    size_t AdoptForeignWaiting(const CommitContext& context);
    // Keeps a foreign move for the next commit, in place of an older one of the same resource that still waits.
    void KeepForeign(Relocation&& relocation);

    std::mutex m_sourcesMutex;
    std::vector<std::shared_ptr<IRelocationSource>> m_sources;
    RelocationJournal m_journal;
    mutable std::shared_mutex m_movedMutex;
    // The relocating set, under m_movedMutex: per resource in a commit's relocation batch, the batch's signal (invalid until it is
    // submitted). A resource leaves once the GPU reached it. The uploader's batches wait for it (MoveInFlight).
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
    std::unique_ptr<Candidates> m_candidates;
    std::unique_ptr<Poison> m_poison;  // owner thread
    std::unique_ptr<GpuTimer> m_gpuTimer;  // owner thread
    CommitTimings m_timings;  // owner thread
    // The versions the last commit's moves left. A reader that pins no version and wrote an old index into data catches up by the next
    // commit, which retires them behind the frontier it takes. That covers the frame in between. Owner thread.
    struct LeftVersion;
    std::vector<LeftVersion> m_left;
    std::vector<std::weak_ptr<const std::vector<LeftVersion>>> m_retiring;  // what earlier commits retired, until the GPU is past it
    // Foreign moves whose wait could not be submitted, or whose resource something held. At most one per resource. Owner thread.
    std::vector<Relocation> m_foreignWaiting;
};

inline Service& GetService() { return Service::Get(); }

// Makes a relocation of a graph resource that has a backing of its own (a PixelBuffer, or a BufferBase): a new backing of the
// same description, and a copy of the current backing into it in the relocation batch. Null when the resource may not move
// now (MayMove) or cannot move this way: no backing of its own, placed in an alias heap, multisampled,
// depth-stencil, externally immutable, or represented on other devices. why says which.
// Any thread: it takes the resource's backing mutex only while it reads the backing and makes the new one (the mover prepares on
// its worker). The caller hands the result to a commit (from a source's Poll), which checks the generation again.
std::unique_ptr<Relocation> MakeGraphRelocation(const std::shared_ptr<Resource>& resource, Source source, IgnoreReason* why = nullptr);

} // namespace org::relocation
