#include "Resources/Relocation.h"
#include "OpenRenderGraph/Switches.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include <rhi_helpers.h>

#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Resources/AllocationRelease.h"
#include "Managers/Singletons/DeviceManager.h"
#include "OpenRenderGraph/ExternalClient.h"
#include "Resources/Buffers/DynamicBufferBase.h"
#include "Resources/DynamicResource.h"
#include "Resources/BlockReport.h"
#include "Resources/ExternalBackingResource.h"
#include "Resources/ExternalBufferResource.h"
#include "Resources/ExternalTextureResource.h"
#include "Resources/GPUBacking/GPUTextureBacking.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Resources/PixelBuffer.h"
#include "Resources/QueuePoints.h"
#include "Resources/Resource.h"
#include "Resources/ResourceStateTracker.h"
#include "Resources/RelocationHold.h"

namespace org::relocation {

Relocation::Relocation() = default;
Relocation::~Relocation() = default;
Relocation::Relocation(Relocation&&) noexcept = default;
Relocation& Relocation::operator=(Relocation&&) noexcept = default;

const char* HoldReasonName(HoldReason value) noexcept {
    switch (value) {
    case HoldReason::Upload: return "upload";
    case HoldReason::OutsideWork: return "work outside the graphs";
    case HoldReason::NativeHandle: return "native handle";
    default: return "unknown";
    }
}

Hold::Hold(std::shared_ptr<Resource> resource, HoldReason reason) noexcept : m_resource(std::move(resource)), m_reason(reason) {
    // The resource that moves, not the slot that names it.
    if (auto* slot = dynamic_cast<DynamicResource*>(m_resource.get()))
        if (auto named = slot->GetResource()) m_resource = std::move(named);
    if (m_resource) m_resource->AddHold(m_reason);
}
Hold::Hold(Hold&& other) noexcept : m_resource(std::exchange(other.m_resource, nullptr)), m_reason(other.m_reason) {}
Hold& Hold::operator=(Hold&& other) noexcept {
    if (this != &other) {
        Reset();
        m_resource = std::exchange(other.m_resource, nullptr);
        m_reason = other.m_reason;
    }
    return *this;
}
Hold::~Hold() { Reset(); }
void Hold::Reset() noexcept {
    if (m_resource) m_resource->DropHold(m_reason);
    m_resource.reset();
}
bool Hold::Ready() const noexcept { return !m_resource || !m_resource->Relocating(); }

const char* SourceName(Source value) noexcept {
    switch (value) {
    case Source::External: return "External";
    case Source::Owner: return "Owner";
    case Source::Stress: return "Stress";
    case Source::Mover: return "Mover";
    case Source::Replaced: return "Replaced";
    default: return "Unknown";
    }
}

bool MayMove(const RelocationRecord* record, IgnoreReason* why) noexcept {
    IgnoreReason reason = IgnoreReason::Count;
    if (!record) reason = IgnoreReason::NoRecord;
    else if (record->GetClass() == Class::Pinned) reason = IgnoreReason::Pinned;
    else if (record->GetClass() == Class::Written) reason = IgnoreReason::Written;
    if (reason == IgnoreReason::Count) return true;
    if (why) *why = reason;
    return false;
}

bool KindMayMove(Resource& resource, IgnoreReason* why) {
    IgnoreReason reason = IgnoreReason::Count;
    // An externally immutable resource gets no barriers from the ledgers, so the copy could not move it to CopySource.
    if (resource.GetGraphOwnership() == Resource::GraphOwnership::ExternalImmutableShaderResource
        || resource.GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid()) {
        reason = IgnoreReason::Unsupported;
    } else if (auto* texture = dynamic_cast<PixelBuffer*>(&resource)) {
        // A copy cannot carry a multisampled texture. On D3D12 it copies one plane, so a depth-stencil texture would lose its stencil.
        const auto& description = texture->GetDescription();
        if (description.sampleCount > 1 || description.hasDSV) reason = IgnoreReason::Unsupported;
    } else if (auto* buffer = dynamic_cast<BufferBase*>(&resource)) {
        if (!MemoryGroupMayMove(buffer->GetMemoryGroup())) reason = IgnoreReason::Pinned;
        // A copy of the bytes is not a copy of the acceleration structures in them, and the GPU data that names them holds their addresses.
        else if (buffer->IsAccelerationStructureStorage()) reason = IgnoreReason::Unsupported;
        else if (!buffer->IsMaterialized()) reason = IgnoreReason::Unsupported;
    } else {
        reason = IgnoreReason::Unsupported;
    }
    if (reason == IgnoreReason::Count) return true;
    if (why) *why = reason;
    return false;
}

// ---- journal ----

void RelocationJournal::Append(std::span<JournalEntry> entries) noexcept {
    std::scoped_lock lock(m_mutex);
    auto head = m_head.load(std::memory_order_relaxed);
    for (auto& entry : entries) {
        entry.sequence = head++;
        m_entries[entry.sequence % m_entries.size()] = entry;
        // Before the head: whoever sees the head past this entry (MovedInPlace) sees what kind it is.
        if (!entry.replacementID) m_inPlaceHead.store(entry.sequence + 1, std::memory_order_release);
    }
    m_head.store(head, std::memory_order_release);
}

bool RelocationJournal::Read(uint64_t& cursor, std::vector<JournalEntry>& out) const {
    std::scoped_lock lock(m_mutex);
    const auto head = m_head.load(std::memory_order_relaxed);
    const uint64_t oldest = head - (std::min<uint64_t>)(head, m_entries.size());
    const bool complete = cursor >= oldest;
    for (auto sequence = (std::max)(cursor, oldest); sequence < head; ++sequence)
        out.push_back(m_entries[sequence % m_entries.size()]);
    cursor = head;
    return complete;
}

// ---- service ----

namespace {

// How many relocations one Poll call may return.
constexpr size_t kPollBatch = 64;

uint64_t HandleKey(rhi::Resource resource) noexcept {
    const auto handle = resource.GetHandle();
    return (uint64_t{handle.generation} << 32) | handle.index;
}

// A resource's current native resource, or an invalid handle when it has none.
rhi::ResourceHandle CurrentHandle(Resource& resource) noexcept {
    try {
        return resource.GetAPIResource().GetHandle();
    } catch (const std::exception&) {
        return {};
    }
}

// A native buffer's device address. 0 without one.
uint64_t DeviceAddressOf(rhi::ResourceHandle buffer) noexcept {
    if (!buffer.valid()) return 0;
    return DeviceManager::GetInstance().GetDevice().GetBufferDeviceAddress({buffer, 0});
}

// What a relocation is done with: the old backing's object or a new one nobody took, the copy target, what the source lent, and the
// version the copy read when the move did not leave it. They go once the GPU reached the frontier taken when they are retired. The
// memory a move left stays with its version.
struct RetiredParts {
    std::unique_ptr<GpuTextureBacking> texture;
    std::unique_ptr<GpuBufferBacking> buffer;
    rhi::ResourcePtr next;
    std::shared_ptr<Resource> copyTarget;
    std::shared_ptr<const void> retired;
    std::shared_ptr<const BackingVersion> read;

    explicit RetiredParts(Relocation& relocation, std::shared_ptr<const BackingVersion> version = {}) noexcept
        : texture(std::move(relocation.nextTexture)), buffer(std::move(relocation.nextBuffer)), next(std::move(relocation.next)),
          copyTarget(std::move(relocation.copyTarget)), retired(std::move(relocation.retired)), read(std::move(version)) {}
};

// Ends a resource's switch whatever ends the scope: the uploader waits for that end.
struct Switching {
    Resource& resource;
    ~Switching() { resource.EndRelocation(); }
};

// One frontier for all of them: taking one is a lock and a look at every queue.
void Retire(std::vector<RetiredParts>&& parts) {
    if (!parts.empty()) DescriptorHeapManager::GetInstance().RetireRelocated(std::make_shared<std::vector<RetiredParts>>(std::move(parts)));
}

// Switches the resource to its new backing. `from` is the generation it moved away from. False with why when it did not
// switch.
bool Adopt(Relocation& relocation, uint64_t& from, IgnoreReason& why) {
    Resource* resource = relocation.resource.get();
    if (auto* texture = dynamic_cast<PixelBuffer*>(resource)) {
        if (!relocation.nextTexture || relocation.nextBuffer || relocation.next) { why = IgnoreReason::Unsupported; return false; }
        from = relocation.fromGeneration ? relocation.fromGeneration : texture->GetBackingGeneration();
        if (!texture->AdoptRelocatedBacking(relocation.nextTexture, from)) { why = IgnoreReason::Stale; return false; }
        relocation.toGeneration = texture->GetBackingGeneration();
        return true;
    }
    if (auto* buffer = dynamic_cast<BufferBase*>(resource)) {
        if (!relocation.nextBuffer || relocation.nextTexture || relocation.next) { why = IgnoreReason::Unsupported; return false; }
        from = relocation.fromGeneration ? relocation.fromGeneration : buffer->GetBackingGeneration();
        if (!buffer->AdoptRelocatedBacking(relocation.nextBuffer, from)) {
            // The backing changed, or the new one could not have a view ref pair.
            why = buffer->GetBackingGeneration() == from ? IgnoreReason::Failed : IgnoreReason::Stale;
            return false;
        }
        relocation.toGeneration = buffer->GetBackingGeneration();
        return true;
    }
    if (auto* backing = dynamic_cast<ExternalBackingResource*>(resource)) {
        if (!relocation.nextBuffer || relocation.nextTexture || relocation.next) { why = IgnoreReason::Unsupported; return false; }
        from = relocation.fromGeneration ? relocation.fromGeneration : backing->GetBackingGeneration();
        if (!backing->AdoptRelocatedBacking(relocation.nextBuffer, from)) { why = IgnoreReason::Stale; return false; }
        relocation.toGeneration = backing->GetBackingGeneration();
        return true;
    }
    // Imports. Their snapshots name the backing by its handle (PublicationBindingBundle::Capture), so the generations here
    // are handle keys. RefreshShared rotates the descriptors and retires the old native resource itself.
    if (auto* imported = dynamic_cast<ExternalTextureResource*>(resource)) {
        if (!relocation.next) { why = IgnoreReason::Unsupported; return false; }
        from = HandleKey(imported->GetAPIResource());
        if (relocation.fromGeneration && relocation.fromGeneration != from) { why = IgnoreReason::Stale; return false; }
        const TextureDescription description = imported->GetDescription();
        if (!imported->RefreshShared(std::move(relocation.next), description, imported->CommonLayoutOnly())) {
            why = IgnoreReason::Failed;
            return false;
        }
        relocation.toGeneration = HandleKey(imported->GetAPIResource());
        return true;
    }
    if (auto* imported = dynamic_cast<ExternalBufferResource*>(resource)) {
        if (!relocation.next) { why = IgnoreReason::Unsupported; return false; }
        from = HandleKey(imported->GetAPIResource());
        if (relocation.fromGeneration && relocation.fromGeneration != from) { why = IgnoreReason::Stale; return false; }
        const auto views = imported->GetViews();
        if (!imported->RefreshShared(std::move(relocation.next), imported->GetByteSize(), views)) {
            why = IgnoreReason::Failed;
            return false;
        }
        relocation.toGeneration = HandleKey(imported->GetAPIResource());
        return true;
    }
    why = IgnoreReason::Unsupported;
    return false;
}

// The resource a relocation batch copies into: a view of a new backing's native resource with the moving resource's shape.
// It does not own the native resource. It keeps the new backing's allocation lease, so the native resource outlives every
// use of this wrapper. Its state starts as a new resource's (Undefined for a texture, Common for a buffer), which is where
// the ledgers seed a backing they do not know yet.
class CopyTarget final : public Resource {
public:
    CopyTarget(rhi::Resource resource, Resource& like, std::shared_ptr<const void> lease)
        : m_resource(resource), m_lease(std::move(lease)) {
        m_hasLayout = like.HasLayout();
        m_mipLevels = (std::max)(1u, like.GetMipLevels());
        m_arraySize = (std::max)(1u, like.GetArraySize());
        m_hasDescription = like.TryGetRHIResourceDesc(m_description);
        // The description's pointers name the moving resource's storage. A copy needs neither.
        m_description.castableFormats = {};
        m_description.debugName = nullptr;
        if (!like.TryGetBufferByteSize(m_bufferBytes)) m_bufferBytes = 0;
        const ResourceState initial = m_hasLayout
            ? ResourceState{rhi::ResourceAccessType::None, rhi::ResourceLayout::Undefined, rhi::ResourceSyncState::None}
            : ResourceState{rhi::ResourceAccessType::Common, rhi::ResourceLayout::Common, rhi::ResourceSyncState::All};
        m_tracker = SymbolicTracker(RangeSpec{}, initial);
        name = like.GetName() + " (relocation target)";
    }

    rhi::Resource GetAPIResource() override { return m_resource; }
    rhi::BarrierBatch GetEnhancedBarrierGroup(RangeSpec range, rhi::ResourceAccessType previousAccess, rhi::ResourceAccessType nextAccess,
        rhi::ResourceLayout previousLayout, rhi::ResourceLayout nextLayout, rhi::ResourceSyncState previousSync,
        rhi::ResourceSyncState nextSync) override {
        rhi::BarrierBatch batch{};
        if (!m_hasLayout) {
            m_bufferBarrier = rhi::BufferBarrier{
                .buffer = m_resource.GetHandle(),
                .offset = 0,
                .size = UINT64_MAX,
                .beforeSync = previousSync,
                .afterSync = nextSync,
                .beforeAccess = previousAccess,
                .afterAccess = nextAccess};
            batch.buffers = {&m_bufferBarrier};
            return batch;
        }
        const auto resolved = ResolveRangeSpec(range, m_mipLevels, m_arraySize);
        m_textureBarrier = {};
        m_textureBarrier.beforeAccess = previousAccess;
        m_textureBarrier.afterAccess = nextAccess;
        m_textureBarrier.beforeLayout = previousLayout;
        m_textureBarrier.afterLayout = nextLayout;
        m_textureBarrier.beforeSync = previousSync;
        m_textureBarrier.afterSync = nextSync;
        m_textureBarrier.range = {resolved.firstMip, resolved.mipCount, resolved.firstSlice, resolved.sliceCount};
        m_textureBarrier.texture = m_resource.GetHandle();
        batch.textures = {&m_textureBarrier};
        return batch;
    }
    SymbolicTracker* GetStateTracker() override { return &m_tracker; }
    bool TryGetRHIResourceDesc(rhi::ResourceDesc& outDesc) const override {
        if (!m_hasDescription) return false;
        outDesc = m_description;
        return true;
    }
    bool TryGetBufferByteSize(uint64_t& outByteSize) const override {
        if (m_hasLayout) return false;
        outByteSize = m_bufferBytes;
        return true;
    }

private:
    rhi::Resource m_resource;
    std::shared_ptr<const void> m_lease;
    SymbolicTracker m_tracker;
    rhi::ResourceDesc m_description{};
    bool m_hasDescription = false;
    uint64_t m_bufferBytes = 0;
    rhi::TextureBarrier m_textureBarrier{};
    rhi::BufferBarrier m_bufferBarrier{};
};

} // namespace

std::unique_ptr<Relocation> MakeGraphRelocation(const std::shared_ptr<Resource>& resource, Source source, IgnoreReason* why) {
    const auto fail = [&](IgnoreReason reason) -> std::unique_ptr<Relocation> {
        if (why) *why = reason;
        return nullptr;
    };
    if (!resource) return fail(IgnoreReason::Expired);
    auto* backed = dynamic_cast<BackedResource*>(resource.get());
    if (!backed) return fail(IgnoreReason::Unsupported);
    IgnoreReason reason = IgnoreReason::Failed;
    // Placed backings have no record of their own, so they stop here as NoRecord.
    if (!MayMove(backed->CurrentRelocationRecord(), &reason)) return fail(reason);
    if (!KindMayMove(*resource, &reason)) return fail(reason);
    auto relocation = std::make_unique<Relocation>();
    relocation->resource = resource;
    relocation->resourceID = resource->GetGlobalResourceID();
    relocation->fromGeneration = backed->GetBackingGeneration();
    relocation->source = source;
    relocation->unwritten = true;
    const bool compaction = source == Source::Mover;
    try {
        // The copy target is a short-lived wrapper. It needs no memory statistics entity.
        Resource::ScopedECSRegistrationSuppression noEntity;
        if (auto* texture = dynamic_cast<PixelBuffer*>(resource.get())) {
            auto next = texture->MakeRelocationBacking(compaction);
            if (!next) return fail(IgnoreReason::NoRecord);
            relocation->copyTarget = std::make_shared<CopyTarget>(next->GetAPIResource(), *resource, next->CaptureAllocationLease());
            relocation->nextTexture = std::move(next);
        } else if (auto* buffer = dynamic_cast<BufferBase*>(resource.get())) {
            auto next = buffer->MakeRelocationBacking(compaction);
            if (!next) return fail(IgnoreReason::NoRecord);
            // Made here as a rule, so the switch only looks it up.
            if (auto device = DeviceManager::GetInstance().GetDevice(); device.HasBufferViewRef(buffer->GetAPIResource().GetHandle()))
                (void)device.GetBufferViewRef({next->GetAPIResource().GetHandle(), 0});
            relocation->copyTarget = std::make_shared<CopyTarget>(next->GetAPIResource(), *resource, next->CaptureAllocationLease());
            relocation->nextBuffer = std::move(next);
        } else {
            return fail(IgnoreReason::Unsupported);
        }
    } catch (const NoRoom&) {
        return fail(IgnoreReason::NoRoom);
    } catch (const std::exception& error) {
        spdlog::warn("ORG relocation: making a new backing for '{}' failed: {}", resource->GetName(), error.what());
        return fail(IgnoreReason::Failed);
    }
    if (auto* record = backed->CurrentRelocationRecord()) relocation->sizeBytes = record->SizeBytes();
    // The backing changed while the new one was made: the copy would read the wrong backing.
    if (backed->GetBackingGeneration() != relocation->fromGeneration) return fail(IgnoreReason::Stale);
    return relocation;
}

// Resources marked ReadOnly, for the stress switch. Taken in turn, so each one moves now and then.
struct Service::Candidates {
    struct Entry {
        uint64_t id = 0;
        std::weak_ptr<Resource> resource;
    };
    std::mutex mutex;
    std::vector<Entry> resources;
    std::unordered_set<uint64_t> ids;
    size_t next = 0;
    bool seeded = false;
    void Remove(size_t index) {
        ids.erase(resources[index].id);
        if (index + 1 != resources.size()) resources[index] = std::move(resources.back());
        resources.pop_back();
    }
};

static bool HasReadyPoint(const Relocation& relocation) noexcept { return relocation.ready.timeline.IsValid() && relocation.ready.value; }

// A move another API made, which it cannot take back: the resource's contents are in the new storage only.
static bool MustFollow(const Relocation& relocation) noexcept { return relocation.source == Source::External && HasReadyPoint(relocation); }

static std::shared_ptr<const BackingVersion> VersionOf(const std::shared_ptr<Resource>& resource) {
    return resource ? CaptureBackingVersion(*resource) : nullptr;
}

// Poisoning (SetPoison). Owner thread.
struct Service::Poison {
    // How many commits a filled allocation is kept after its fill is done.
    static constexpr uint32_t kCommits = 8;
    static constexpr uint64_t kPatternBytes = 4ull << 20;
    struct Kept {
        PoisonedRelease release;
        rhi::ResourcePtr alias;  // the buffer placed over the allocation's memory, which the fill writes
        rhi::Timeline timeline;
        uint64_t value = 0;
        uint32_t commits = 0;
    };
    std::vector<Kept> kept;
    rhi::ResourcePtr pattern;  // upload memory holding the pattern
    uint64_t filled = 0, filledBytes = 0, unfilled = 0;
};

// Timestamps around each relocation batch's copies (Service::CommitTimings). Owner thread.
struct Service::GpuTimer {
    static constexpr uint32_t kSlots = 16;
    rhi::QueryPoolPtr pool;
    rhi::ResourcePtr readback;  // two ticks per slot
    uint64_t ticksPerSecond = 0;
    bool unavailable = false;
    struct Pending {
        uint32_t slot = 0;
        bool submitted = false;  // its batch ran, up to the point
        rhi::Timeline timeline;
        uint64_t value = 0;
    };
    std::vector<Pending> pending;
    uint32_t next = 0;
    // A free slot, or kSlots when all of them wait for the GPU. Makes the pool on first use.
    uint32_t Acquire() noexcept {
        if (unavailable) return kSlots;
        if (!pool) {
            auto device = DeviceManager::GetInstance().GetDevice();
            rhi::QueryPoolDesc desc;
            desc.type = rhi::QueryType::Timestamp;
            desc.count = kSlots * 2;
            ticksPerSecond = device.GetTimestampCalibration(rhi::QueueKind::Graphics).ticksPerSecond;
            auto buffer = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kSlots * 2 * sizeof(uint64_t), rhi::HeapType::Readback,
                {}, "ORG relocation timestamps");
            if (!ticksPerSecond || rhi::Failed(device.CreateQueryPool(desc, pool)) || !pool || pool->GetQueryResultInfo().elementSize != sizeof(uint64_t)
                || rhi::Failed(device.CreateCommittedResource(buffer, readback)) || !readback) {
                spdlog::warn("ORG relocation: no timestamps for the relocation batch; its GPU time is not reported");
                unavailable = true;
                pool.Reset();
                readback.Reset();
                return kSlots;
            }
        }
        for (uint32_t tried = 0; tried < kSlots; ++tried) {
            const uint32_t slot = (next + tried) % kSlots;
            if (std::none_of(pending.begin(), pending.end(), [&](const Pending& entry) { return entry.slot == slot; })) {
                next = (slot + 1) % kSlots;
                pending.push_back({.slot = slot});
                return slot;
            }
        }
        return kSlots;
    }
    // The batch that took the slot ran, up to `progress` of its queue. With an invalid one it wrote nothing.
    void Submitted(uint32_t slot, const rhi::QueueProgress& progress) noexcept {
        const auto found = std::ranges::find(pending, slot, &Pending::slot);
        if (found == pending.end()) return;
        if (progress.timeline.IsValid()) *found = {slot, true, progress.timeline, progress.submitted};
        else pending.erase(found);
    }
};

// The samples of CommitTimings' parts.
struct Service::Timings {
    static constexpr size_t kMost = 1 << 14;  // each part keeps its latest ones
    struct Samples {
        std::vector<float> values;
        uint64_t count = 0;
        void Add(double milliseconds) {
            const auto value = static_cast<float>(milliseconds);
            if (values.size() < kMost) values.push_back(value);
            else values[count % kMost] = value;
            ++count;
        }
        CommitTimings::Part Summary() {
            CommitTimings::Part part;
            if (values.empty()) return part;
            std::ranges::sort(values);
            const auto at = [&](double share) { return static_cast<double>(values[static_cast<size_t>(share * static_cast<double>(values.size() - 1) + 0.5)]); };
            for (const auto value : values) part.average += value;
            part.average /= static_cast<double>(values.size());
            part.p50 = at(0.50);
            part.p95 = at(0.95);
            part.p99 = at(0.99);
            part.max = values.back();
            return part;
        }
    };
    uint64_t commits = 0, queued = 0, switched = 0, waits = 0;
    Samples total, poll, wait, queue, change, submit, gpu;
};

using Clock = std::chrono::steady_clock;
static double MsSince(Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

// Counted as awaiting retirement until the service lets go of it.
struct Service::LeftVersion {
    LeftVersion(std::shared_ptr<const BackingVersion> left, uint64_t size) noexcept : version(std::move(left)), bytes(size) {
        detail::NoteAwaitingRetirement(bytes);
    }
    LeftVersion(LeftVersion&& other) noexcept : version(std::move(other.version)), bytes(other.bytes) {}
    LeftVersion& operator=(LeftVersion&&) = delete;
    ~LeftVersion() {
        if (version) detail::NoteRetired(bytes);
    }
    std::shared_ptr<const BackingVersion> version;
    uint64_t bytes = 0;
};

// The owner thread makes a batch and lets go of it. While its state is Queued the thread that submits has it: it reads the plan and
// writes the outcome, which the owner reads once the state is Submitted.
struct Service::Batch {
    enum class State : uint8_t { Preparing, Queued, Submitted };
    struct Polled {
        std::shared_ptr<IRelocationSource> source;
        size_t first = 0, last = 0;  // the moves it returned
    };
    // The owner thread's, beside each move.
    struct Standing {
        bool live = true;
        bool marked = false;     // Resource::QueueMove succeeded
        bool postponed = false;  // a strict move a hold keeps back: it goes back to its source whole
        // What the copy reads. It keeps the record. Null for a move without a copy.
        std::shared_ptr<const BackingVersion> read;
        const RelocationRecord* record = nullptr;
        uint32_t timesUnsealed = 0;
    };
    struct Copy {
        size_t move = 0;
        Resource* resource = nullptr;  // for its lock-out only: it may have another backing by now
        uint64_t resourceID = 0;
        rhi::ResourceHandle from, to;
        uint64_t bytes = 0;  // a buffer's size; 0 for a texture
        uint32_t mips = 1, slices = 1;
        bool leftOut = false;  // the outcome: the move was called off before the copy
    };
    std::vector<Relocation> moves;
    std::vector<Standing> standing;
    std::vector<Polled> polled;
    bool calledOff = false;
    std::atomic<State> state{State::Preparing};
    // The plan.
    std::vector<Copy> copies;
    std::shared_ptr<ExternalClient::Exclusive> taken;  // two accesses per copy, in their order
    std::vector<rhi::TimelinePoint> ready;             // the moves' own ready points
    ExternalClient* client = nullptr;
    uint32_t copySlot = 0;
    std::vector<rhi::Queue> queues;
    std::function<std::vector<rhi::TimelinePoint>()> fencePoints;
    uint32_t timerSlot = GpuTimer::kSlots;
    rhi::QueryPoolHandle timestamps;
    rhi::ResourceHandle timestampReadback;
    // The outcome.
    bool copied = true;              // false: the copies' submission failed
    bool waiting = true;             // false: some queue doesn't wait for the data
    rhi::QueueProgress progress{};   // the copies are done at it. Invalid when nothing was submitted
    double submitMs = 0;

    void Refuse(size_t index, IgnoreReason reason) noexcept {
        auto& move = standing[index];
        if (!move.live) return;
        move.live = false;
        if (move.marked) moves[index].resource->CallOffMove();
        moves[index].skipped = true;
        detail::NoteIgnored(reason);
    }
};

Service::Service() : m_candidates(std::make_unique<Candidates>()), m_poison(std::make_unique<Poison>()), m_gpuTimer(std::make_unique<GpuTimer>()),
                     m_timings(std::make_unique<Timings>()) {
    // Debug switches, read once through ORG's switch source (OpenRenderGraph/Switches.h) like its other ones. SetStress overrides it.
    if (const auto stress = ::org::runtime::SwitchNumber("ORG_RELOCATION_STRESS")) {
        const auto parsed = (std::min)(*stress, uint64_t{4096});
        m_stress.store(static_cast<uint32_t>(parsed), std::memory_order_release);
        if (parsed) spdlog::info("ORG relocation: ORG_RELOCATION_STRESS moves {} ReadOnly backings at each commit", parsed);
    }
    m_stressCommits = ::org::runtime::SwitchNumber("ORG_RELOCATION_STRESS_FRAMES").value_or(0);
    // The seed sets where the stress switch's turn through the candidates starts, so a failing run can be repeated.
    if (const auto seed = ::org::runtime::SwitchValue("ORG_RELOCATION_STRESS_SEED"); seed && !seed->empty())
        m_stressSeed = std::strtoull(seed->c_str(), nullptr, 10);
    else
        m_stressSeed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    if (m_stress.load(std::memory_order_acquire))
        spdlog::info("ORG relocation: stress seed {} (ORG_RELOCATION_STRESS_SEED repeats it)", m_stressSeed);
    if (::org::runtime::SwitchOn("ORG_RELOCATION_OVERLAP_CHECK")) SetOverlapCheck(true);
    if (::org::runtime::SwitchOn("ORG_RELOCATION_POISON")) SetPoison(true);
}

void Service::RereadSwitches() noexcept {
    // Only the switches the source sets: an unset one leaves what the service has.
    if (const auto commits = ::org::runtime::SwitchNumber("ORG_RELOCATION_STRESS_FRAMES")) m_stressCommits = *commits;
    if (const auto seed = ::org::runtime::SwitchValue("ORG_RELOCATION_STRESS_SEED"); seed && !seed->empty())
        SetStressSeed(std::strtoull(seed->c_str(), nullptr, 10));
    if (const auto stress = ::org::runtime::SwitchValue("ORG_RELOCATION_STRESS"); stress && !stress->empty())
        SetStress(static_cast<uint32_t>((std::min)(std::strtoull(stress->c_str(), nullptr, 10), 4096ull)));
    if (const auto check = ::org::runtime::SwitchValue("ORG_RELOCATION_OVERLAP_CHECK"); check && !check->empty())
        SetOverlapCheck(::org::runtime::SwitchOn("ORG_RELOCATION_OVERLAP_CHECK"));
    if (const auto poison = ::org::runtime::SwitchValue("ORG_RELOCATION_POISON"); poison && !poison->empty())
        SetPoison(::org::runtime::SwitchOn("ORG_RELOCATION_POISON"));
}

void Service::SetPoison(bool on) noexcept {
    if (on && !PoisonEnabled())
        spdlog::info("ORG relocation: poisoning is on: memory a move leaves is filled with 0x7FC00000 when freed, and kept {} commits",
            Poison::kCommits);
    relocation::SetPoison(on);
}

void Service::ProcessPoison(const CommitContext& context) noexcept {
    auto& poison = *m_poison;
    // What was kept long enough goes, the buffer placed over it first.
    std::erase_if(poison.kept, [](Poison::Kept& kept) {
        ++kept.commits;
        if (kept.commits <= Poison::kCommits) return false;
        if (kept.timeline.IsValid() && kept.timeline.GetCompletedValue() < kept.value) return false;
        kept.alias.Reset();
        detail::NotePoisonKept(-1, -static_cast<int64_t>(kept.release.allocation ? kept.release.allocation->GetSize() : 0));
        relocation::ReleasePoisoned(std::move(kept.release));
        return true;
    });
    auto taken = TakePoisoned();
    if (taken.empty()) return;
    BT_ZONE_SCOPE("ORG.Relocation.Poison");
    auto device = DeviceManager::GetInstance().GetDevice();
    try {
        if (!poison.pattern) {
            auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, Poison::kPatternBytes, rhi::HeapType::Upload, {}, "ORG relocation poison pattern");
            if (rhi::Failed(device.CreateCommittedResource(desc, poison.pattern)) || !poison.pattern)
                throw std::runtime_error("the pattern buffer could not be made");
            void* data = nullptr;
            poison.pattern->Map(&data);
            if (!data) throw std::runtime_error("the pattern buffer could not be mapped");
            auto* words = static_cast<uint32_t*>(data);
            std::fill(words, words + Poison::kPatternBytes / sizeof(uint32_t), 0x7FC00000u);
            poison.pattern->Unmap(0, Poison::kPatternBytes);
        }
        std::vector<Poison::Kept> fills;
        fills.reserve(taken.size());
        for (auto& release : taken) {
            Poison::Kept kept;
            const auto* allocation = release.allocation.Get();
            const auto heap = allocation ? allocation->GetHeap() : rhi::HeapHandle{};
            if (heap.valid()) {
                auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, allocation->GetSize(), rhi::HeapType::DeviceLocal, {}, "ORG relocation poison");
                if (rhi::Failed(device.CreatePlacedResource(heap, allocation->GetOffset(), desc, kept.alias))) kept.alias.Reset();
            }
            kept.release = std::move(release);
            if (!kept.alias) {
                ++poison.unfilled;
                basic_telemetry::AddCounter("ORG.Relocation.PoisonUnfilled");
                relocation::ReleasePoisoned(std::move(kept.release));
                continue;
            }
            fills.push_back(std::move(kept));
        }
        if (fills.empty()) return;
        if (!context.client) throw std::runtime_error("the commit has no external client to fill on");
        const auto pattern = poison.pattern->GetHandle();
        const auto signal = context.client->Submit(context.copySlot, {}, [&](rhi::CommandList& list) {
            for (const auto& kept : fills) {
                const auto to = kept.alias->GetHandle();
                const uint64_t bytes = kept.release.allocation->GetSize();
                for (uint64_t offset = 0; offset < bytes; offset += Poison::kPatternBytes)
                    list.CopyBufferRegion(to, offset, pattern, 0, (std::min)(Poison::kPatternBytes, bytes - offset));
            }
        }, {}, {}, {}, false);
        // Kept against the graphics queue's progress, which lives with the device. The client's own timeline goes with its graph,
        // which a rebuild may replace while the fill is kept.
        (void)signal;
        const auto progress = QueueProgressOf(context.queues, context.copySlot);
        for (auto& kept : fills) {
            kept.timeline = progress.timeline;
            kept.value = progress.submitted;
            ++poison.filled;
            poison.filledBytes += kept.release.allocation->GetSize();
            detail::NotePoisonKept(1, static_cast<int64_t>(kept.release.allocation->GetSize()));
            poison.kept.push_back(std::move(kept));
        }
        basic_telemetry::AddCounter("ORG.Relocation.Poisoned", static_cast<int64_t>(fills.size()));
    } catch (const std::exception& error) {
        // Whatever was not handed to the GPU is freed unfilled. Kept entries already filled stay.
        spdlog::error("ORG relocation: poisoning {} freed allocations failed: {}", taken.size(), error.what());
        for (auto& release : taken)
            if (release.allocation) relocation::ReleasePoisoned(std::move(release));
    }
}

void Service::ReleasePoisoned() noexcept {
    // The GPU is idle: what the last commits held for their followers goes now, while the device is alive.
    while (!m_batches.empty()) {
        const auto batch = std::move(m_batches.front());
        m_batches.pop_front();
        CallOff(*batch);
    }
    m_left.clear();
    m_foreignWaiting.clear();
    auto& poison = *m_poison;
    for (auto& kept : poison.kept) {
        if (kept.timeline.IsValid()) (void)kept.timeline.HostWait(kept.value);
        kept.alias.Reset();
        detail::NotePoisonKept(-1, -static_cast<int64_t>(kept.release.allocation ? kept.release.allocation->GetSize() : 0));
        relocation::ReleasePoisoned(std::move(kept.release));
    }
    poison.kept.clear();
    for (auto& release : TakePoisoned()) relocation::ReleasePoisoned(std::move(release));
    poison.pattern.Reset();
    // The timestamps' pool and readback are device objects: they go while the device is alive. A later device makes new ones.
    for (auto& entry : m_gpuTimer->pending)
        if (entry.timeline.IsValid()) (void)entry.timeline.HostWait(entry.value);
    m_gpuTimer = std::make_unique<GpuTimer>();
    if (poison.filled || poison.unfilled)
        spdlog::info("ORG relocation: poisoned {} freed allocations ({} MB), {} could not be filled", poison.filled,
            poison.filledBytes >> 20, poison.unfilled);
}

void Service::ListKept(Keepers& keepers) const {
    // The next commit retires these, and then they wait for the GPU.
    for (const auto& left : m_left) keepers.Add("the last commit", left.version, Keep::UntilGpuDone);
    for (const auto& batch : m_retiring)
        if (const auto retiring = batch.lock())
            for (const auto& left : *retiring) keepers.Add("an earlier commit", left.version, Keep::UntilGpuDone);
    for (const auto& batch : m_batches)
        for (const auto& move : batch->moves) {
            constexpr std::string_view who = "a move under way";
            if (move.copyTarget) keepers.Add(who, *move.copyTarget, Keep::ForAMove);
            if (auto* allocation = move.nextTexture ? move.nextTexture->GetAllocation() : move.nextBuffer ? move.nextBuffer->GetAllocation() : nullptr)
                keepers.Add(who, *allocation, Keep::ForAMove);
        }
    for (const auto& kept : m_poison->kept)
        if (kept.release.allocation) keepers.Add("poisoning", *kept.release.allocation.Get(), Keep::UntilGpuDone);
}

Service::~Service() = default;

void Service::SetStress(uint32_t perCommit) noexcept {
    if (perCommit && !m_stress.exchange(perCommit, std::memory_order_acq_rel))
        spdlog::info("ORG relocation: stress moves {} ReadOnly backings at each commit, seed {} (ORG_RELOCATION_STRESS_SEED repeats it)",
            perCommit, m_stressSeed);
    m_stress.store(perCommit, std::memory_order_release);
}

void Service::SetStressSeed(uint64_t seed) noexcept {
    m_stressSeed = seed;
    if (Stress()) spdlog::info("ORG relocation: stress seed {}", seed);
}

void Service::SetOverlapCheck(bool on) noexcept {
    if (on && !m_overlapCheck.load(std::memory_order_acquire))
        spdlog::info("ORG relocation: the overlap check is on (admission order, exclusive waits, uploader accesses)");
    m_overlapCheck.store(on, std::memory_order_release);
    ExternalClient::SetExclusiveCheck(on);
}

uint64_t Service::OverlapMisses() const noexcept {
    return m_overlapMisses.load(std::memory_order_acquire) + ExternalClient::ExclusiveCheckMisses();
}

void Service::NoteOverlapMiss(const char* format, std::string_view name, std::string_view detail) noexcept {
    const auto misses = m_overlapMisses.fetch_add(1, std::memory_order_acq_rel) + 1;
    basic_telemetry::AddCounter("ORG.Relocation.OverlapMisses");
    if (misses > 32) return;
    try {
        spdlog::error("{}", std::vformat(std::string("ORG overlap check: ") + format, std::make_format_args(name, detail)));
    } catch (...) {
    }
}

uint64_t Service::NoteUploadRecorded(Resource& resource, const char* what) noexcept {
    if (!OverlapCheck()) return 0;
    auto* backed = dynamic_cast<BackedResource*>(&resource);
    const uint64_t generation = backed ? backed->GetBackingGeneration() : 0;
    // The lock-out waited out any switch before the native resource was taken (Resource::WaitWhileRelocating). A move whose copy is
    // still on the GPU is covered by the batch's wait (MoveInFlight).
    if (resource.Relocating())
        NoteOverlapMiss("the uploader records {} for '{}' while a commit switches its backing", what ? what : "a copy", resource.GetName());
    // Never 0 while the check is on, so NoteUploadSubmitted tells a recorded generation from none.
    return generation + 1;
}

void Service::NoteUploadSubmitted(Resource& resource, uint64_t recorded, const char* what) noexcept {
    if (!recorded || !OverlapCheck()) return;
    auto* backed = dynamic_cast<BackedResource*>(&resource);
    const uint64_t generation = backed ? backed->GetBackingGeneration() : 0;
    if (generation + 1 != recorded)
        NoteOverlapMiss("the uploader submits {} for '{}' recorded against a backing that moved since", what ? what : "a copy", resource.GetName());
}

bool Service::MoveInFlight(const Resource& resource, rhi::TimelinePoint& point) noexcept {
    if (m_relocatingCount.load(std::memory_order_acquire) == 0) return false;
    std::shared_lock lock(m_movedMutex);
    const auto found = m_relocating.find(resource.GetGlobalResourceID());
    if (found == m_relocating.end()) return false;
    auto timeline = found->second.timeline;  // a handle; its queries are not const
    if (!timeline.IsValid() || timeline.GetCompletedValue() >= found->second.value) return false;
    point = {timeline.GetHandle(), found->second.value};
    return true;
}

Service::CommitTimings Service::TakeCommitTimings() {
    ReadGpuTimes();
    auto samples = std::exchange(*m_timings, {});
    return {.commits = samples.commits, .queued = samples.queued, .switched = samples.switched, .waits = samples.waits,
        .total = samples.total.Summary(), .poll = samples.poll.Summary(), .wait = samples.wait.Summary(), .queue = samples.queue.Summary(),
        .change = samples.change.Summary(), .submit = samples.submit.Summary(), .gpu = samples.gpu.Summary()};
}

void Service::ReadGpuTimes() noexcept {
    auto& timer = *m_gpuTimer;
    if (timer.pending.empty() || !timer.readback) return;
    std::erase_if(timer.pending, [&](GpuTimer::Pending& entry) {
        if (!entry.submitted || (entry.timeline.IsValid() && entry.timeline.GetCompletedValue() < entry.value)) return false;
        void* mapped = nullptr;
        const uint64_t offset = uint64_t{entry.slot} * 2 * sizeof(uint64_t);
        timer.readback->Map(&mapped, offset, 2 * sizeof(uint64_t));
        if (mapped) {
            // Map returns the start of the mapped range.
            const auto* ticks = static_cast<const uint64_t*>(mapped);
            if (ticks[1] >= ticks[0] && entry.timeline.IsValid()) {
                const double ms = static_cast<double>(ticks[1] - ticks[0]) * 1000.0 / static_cast<double>(timer.ticksPerSecond);
                m_timings->gpu.Add(ms);
            }
            timer.readback->Unmap(0, 0);
        }
        return true;
    });
}

void Service::NoteReadOnly(const std::shared_ptr<Resource>& resource) {
    if (!resource || !Stress()) return;
    const auto id = resource->GetGlobalResourceID();
    std::scoped_lock lock(m_candidates->mutex);
    if (m_candidates->ids.insert(id).second) m_candidates->resources.push_back({id, resource});
}

void Service::MakeStressRelocations(uint32_t count, std::vector<Relocation>& out) {
    BT_ZONE_SCOPE("ORG.Relocation.Stress");
    std::vector<std::shared_ptr<Resource>> picked;
    {
        std::scoped_lock lock(m_candidates->mutex);
        auto& candidates = *m_candidates;
        // One pass over the list at most, from where the last commit stopped. Gone resources leave the list.
        const size_t size = candidates.resources.size();
        // The first turn starts where the seed says.
        if (!candidates.seeded && size) {
            candidates.next = static_cast<size_t>(m_stressSeed % size);
            candidates.seeded = true;
        }
        for (size_t seen = 0; seen < size && picked.size() < count && !candidates.resources.empty(); ++seen) {
            if (candidates.next >= candidates.resources.size()) candidates.next = 0;
            auto resource = candidates.resources[candidates.next].resource.lock();
            if (!resource) {
                candidates.Remove(candidates.next);
                continue;
            }
            ++candidates.next;
            auto* backed = dynamic_cast<BackedResource*>(resource.get());
            if (!backed || backed->GetRelocationClass() != Class::ReadOnly) continue;
            picked.push_back(std::move(resource));
        }
    }
    for (const auto& resource : picked) {
        IgnoreReason why = IgnoreReason::Failed;
        auto relocation = MakeGraphRelocation(resource, Source::Stress, &why);
        if (!relocation) {
            detail::NoteIgnored(why);
            continue;
        }
        out.push_back(std::move(*relocation));
    }
}

namespace {
std::atomic<Service*> g_service{nullptr};
}

Service& Service::Get() {
    // Never destroyed: retirements may run during static destruction.
    static auto* service = [] {
        auto* made = new Service();
        g_service.store(made, std::memory_order_release);
        return made;
    }();
    return *service;
}

namespace detail {
void RereadSwitches() {
    if (auto* service = g_service.load(std::memory_order_acquire)) service->RereadSwitches();
}
}

void Service::AddSource(std::shared_ptr<IRelocationSource> source) {
    if (!source) return;
    std::scoped_lock lock(m_sourcesMutex);
    m_sources.push_back(std::move(source));
}

void Service::RemoveSource(const IRelocationSource* source) {
    std::scoped_lock lock(m_sourcesMutex);
    std::erase_if(m_sources, [&](const auto& entry) { return entry.get() == source; });
}

bool Service::SubmitCopies(Batch& batch) {
    if (batch.copies.empty()) return true;
    if (!batch.client || !batch.taken) {
        spdlog::error("ORG relocation: {} moves need a copy, and the commit has no external client to submit it", batch.copies.size());
        return false;
    }
    BT_ZONE_SCOPE("ORG.Relocation.SubmitCopies");
    // Held until the batch's point is in m_relocating. An upload that comes to hold a resource calls its move off. When that is too late
    // for the check below, the upload waits here and finds the point, so it writes the old backing behind the copy's read of it.
    std::unique_lock lock(m_movedMutex);
    std::erase_if(m_relocating, [](const auto& entry) {
        auto timeline = entry.second.timeline;  // a handle; its queries are not const
        return timeline.IsValid() && timeline.GetCompletedValue() >= entry.second.value;
    });
    // Before the check, so that a hold the check misses sees it.
    m_relocatingCount.store(m_relocating.size() + batch.copies.size(), std::memory_order_release);
    struct Settle {
        Service& service;
        ~Settle() { service.m_relocatingCount.store(service.m_relocating.size(), std::memory_order_release); }
    } settle{*this};
    size_t standing = 0;
    for (size_t i = 0; i < batch.copies.size(); ++i) {
        auto& copy = batch.copies[i];
        copy.leftOut = !copy.resource->MoveQueued();
        if (copy.leftOut) {
            ExternalClient::LeaveOut(*batch.taken, i * 2);
            ExternalClient::LeaveOut(*batch.taken, i * 2 + 1);
        } else {
            ++standing;
        }
    }
    if (!standing) return true;
    // One submission that takes every backing whole and exclusively (ExternalClient::SubmitExclusive). Its barriers and waits are read
    // from the ledgers' cells of the batch's backings, so the cost is per resource and nothing is compiled. It waits for every earlier
    // reader and writer of them on every queue, and every later access waits for it.
    // The batch's own barriers after the copies take every texture to Common, as the ledgers record it, and a full memory barrier (all
    // commands, all memory) ends it. The full barrier makes the copies visible to every later command on this queue, in this submission
    // or a later one, whether or not it declares the resource (a bindless read of a material texture, another API's draws on a shared
    // queue). Readers on other queues are ordered by the queues' waits (RunBatch). So the next graph that uses a moved resource starts
    // from Common and waits for this batch. Common is also the state that work outside the ledgers takes a tracked resource to rest in
    // between graphs (an application's own handle on the native resource, bindless reads of a sealed texture): a moved resource left in
    // CopyDest would be used in the wrong state there, and so would a re-version's old resource, which its readers keep reading
    // until they follow.
    std::vector<rhi::TextureBarrier> textureBarriers;
    for (const auto& copy : batch.copies)
        for (const bool source : {true, false}) {
            if (copy.leftOut || copy.bytes) continue;
            rhi::TextureBarrier barrier;
            barrier.texture = source ? copy.from : copy.to;
            // Every subresource copied. The default range is the first mip of the first slice.
            barrier.range = {.baseMip = 0, .mipCount = copy.mips, .baseLayer = 0, .layerCount = copy.slices};
            barrier.beforeSync = rhi::ResourceSyncState::Copy;
            barrier.afterSync = rhi::ResourceSyncState::All;
            barrier.beforeAccess = source ? rhi::ResourceAccessType::CopySource : rhi::ResourceAccessType::CopyDest;
            barrier.afterAccess = rhi::ResourceAccessType::Common;
            barrier.beforeLayout = source ? rhi::ResourceLayout::CopySource : rhi::ResourceLayout::CopyDest;
            barrier.afterLayout = rhi::ResourceLayout::Common;
            textureBarriers.push_back(barrier);
        }
    const rhi::GlobalBarrier fullBarrier = rhi::FullMemoryBarrier();
    rhi::BarrierBatch exitBarriers{};
    exitBarriers.textures = {textureBarriers.data(), static_cast<uint32_t>(textureBarriers.size())};
    exitBarriers.globals = {&fullBarrier, 1u};
    // Timestamps around the copies, for CommitTimings. The barriers the client adds run in a list of their own before them.
    const bool timed = batch.timerSlot < GpuTimer::kSlots;
    try {
        const auto fence = batch.fencePoints ? batch.fencePoints() : std::vector<rhi::TimelinePoint>{};
        (void)batch.client->SubmitExclusive(batch.copySlot, *batch.taken, [&](rhi::CommandList& list) {
            if (timed) {
                list.ResetQueries(batch.timestamps, batch.timerSlot * 2, 2);
                list.WriteTimestamp(batch.timestamps, batch.timerSlot * 2, rhi::Stage::Top);
            }
            for (const auto& copy : batch.copies) {
                if (copy.leftOut) continue;
                if (copy.bytes) {
                    list.CopyBufferRegion(copy.to, 0, copy.from, 0, copy.bytes);
                    continue;
                }
                // A zero extent copies the whole subresource, a 3D texture's every depth slice included (depth defaults to 1).
                for (uint32_t slice = 0; slice < copy.slices; ++slice)
                    for (uint32_t mip = 0; mip < copy.mips; ++mip) {
                        rhi::TextureCopyRegion to{copy.to, mip, slice};
                        rhi::TextureCopyRegion from{copy.from, mip, slice};
                        to.depth = 0;
                        from.depth = 0;
                        list.CopyTextureRegion(to, from);
                    }
            }
            list.Barriers(exitBarriers);
            if (timed) {
                list.WriteTimestamp(batch.timestamps, batch.timerSlot * 2 + 1, rhi::Stage::Bottom);
                list.ResolveQueryData(batch.timestamps, batch.timerSlot * 2, 2, batch.timestampReadback, uint64_t{batch.timerSlot} * 2 * sizeof(uint64_t));
            } }, {}, fence);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: the relocation batch of {} copies failed: {}", standing, error.what());
        return false;
    }
    basic_telemetry::AddCounter("ORG.Relocation.Copies", static_cast<int64_t>(standing));
    // The graphics queue's progress names the batch. It lives with the device, where the client's timeline goes with its graph.
    batch.progress = QueueProgressOf(batch.queues, batch.copySlot);
    if (!batch.progress.timeline.IsValid()) {
        spdlog::error("ORG relocation: the graphics queue names no point for the relocation batch of {} copies", standing);
        batch.waiting = false;
        return true;
    }
    for (const auto& copy : batch.copies)
        if (!copy.leftOut) m_relocating[copy.resourceID] = {batch.progress.timeline, batch.progress.submitted};
    return true;
}

void Service::RunBatch(Batch& batch) noexcept {
    BT_ZONE_SCOPE("ORG.Relocation.RunBatch");
    const auto start = Clock::now();
    try {
        batch.copied = SubmitCopies(batch);
        // Every queue the graphs use waits, before its next work, for the data another queue or API copied, and for the batch, in every
        // mode: the switches publish the moved resources' new indices only after it, so a reader on another queue that could have learnt
        // one is submitted behind the wait, whatever the ledgers know. It makes the batch wait for nothing, so it cannot cycle where the
        // graphs run in another API's stream either. On Vulkan the wait is carried into each queue's next submission, which may come
        // after a rebuild.
        auto waits = batch.ready;
        if (batch.progress.timeline.IsValid()) waits.push_back({batch.progress.timeline.GetHandle(), batch.progress.submitted});
        if (!SubmitWaits(batch.queues, waits)) batch.waiting = false;
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: submitting a relocation batch failed: {}", error.what());
        batch.waiting = false;
    }
    batch.submitMs = MsSince(start);
    // The last use of the batch here: from now on the owner thread may drop it.
    batch.state.store(Batch::State::Submitted, std::memory_order_release);
}

void Service::LogVerification() noexcept {
    constexpr uint64_t kVerificationLogCommits = 600;
    if (++m_commits % kVerificationLogCommits != 0) return;
    if (!Stress() && !OverlapCheck() && !PoisonEnabled()) return;
    try {
        const auto stats = GetStats();
        std::string ignored;
        for (size_t i = 0; i < stats.ignored.size(); ++i)
            if (stats.ignored[i])
                ignored += std::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), stats.ignored[i]);
        size_t candidates = 0;
        {
            std::scoped_lock lock(m_candidates->mutex);
            candidates = m_candidates->resources.size();
        }
        const auto& poison = *m_poison;
        spdlog::info("ORG relocation: after {} commits: {} moved ({} MB), {} retired, {} awaiting retirement; left: {}; stress candidates {}; "
                     "overlap misses {}; poisoned {} ({} MB), {} kept, {} unfilled",
            m_commits, stats.moved, stats.movedBytes >> 20, stats.retired, stats.awaitingRetirement, ignored.empty() ? "none" : ignored,
            candidates, OverlapMisses(), poison.filled, poison.filledBytes >> 20, poison.kept.size(), poison.unfilled);
    } catch (...) {
    }
}

bool Service::SwitchInPlace(Relocation& relocation, std::shared_ptr<const BackingVersion> left, const uint32_t* timesUnsealed, IgnoreReason& why) {
    uint64_t from = 0;
    bool adopted = false;
    auto* owner = dynamic_cast<BackingVersionOwner*>(relocation.resource.get());
    uint64_t byteSize = 0;
    const bool isBuffer = relocation.resource->TryGetBufferByteSize(byteSize);
    // The record of the backing the move leaves, marked once the move is adopted so its free is poisoned.
    auto* backed = dynamic_cast<BackedResource*>(relocation.resource.get());
    RelocationRecord* leftRecord = nullptr;
    try {
        // An owner may have pinned the resource since the move was prepared, or started to write it. Asked under the mutex the class is
        // set under: whoever pinned it before the switch keeps the backing, and whoever pins it after the switch finds the new one.
        // Another API's move has happened already, so it is followed whatever the class says.
        auto* mutex = owner ? owner->BackingMutex() : nullptr;
        const auto lock = mutex ? std::unique_lock(*mutex) : std::unique_lock<std::recursive_mutex>{};
        leftRecord = backed ? backed->CurrentRelocationRecord() : nullptr;
        // Made now if nobody captured it, so it owns what the switch takes away from the resource.
        if (!left && owner) left = owner->CaptureBackingVersion();
        if (!left) why = IgnoreReason::Unsupported;
        else if (timesUnsealed && (!leftRecord || leftRecord->TimesUnsealed() != *timesUnsealed)) why = IgnoreReason::Written;
        else if (relocation.source == Source::External || !leftRecord || MayMove(leftRecord, &why)) adopted = Adopt(relocation, from, why);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: moving '{}' failed: {}", relocation.resource->GetName(), error.what());
    }
    if (!adopted) return false;
    if (relocation.retired) left->HoldLentStorage(std::move(relocation.retired));
    if (isBuffer) {
        relocation.oldAddress = DeviceAddressOf(left->allocation.resource.GetHandle());
        relocation.newAddress = DeviceAddressOf(CurrentHandle(*relocation.resource));
    }
    if (leftRecord) leftRecord->MarkMovedAway();
    const uint64_t compatibility = owner->CompatibilityNumber();
    m_journal.Append({.resourceID = relocation.resourceID, .fromGeneration = from, .toGeneration = relocation.toGeneration,
        .fromCompatibility = compatibility, .toCompatibility = compatibility, .reason = relocation.source,
        .oldAddress = relocation.oldAddress, .newAddress = relocation.newAddress});
    detail::NoteMoved(relocation.sizeBytes);
    m_left.emplace_back(std::move(left), relocation.sizeBytes);
    return true;
}

void Service::PostponeForeign(Relocation& relocation, IgnoreReason reason) {
    Relocation left;
    left.resource = relocation.resource;
    left.resourceID = relocation.resourceID;
    left.source = relocation.source;
    left.sizeBytes = relocation.sizeBytes;
    left.skipped = true;
    detail::NoteIgnored(reason);
    KeepForeign(std::exchange(relocation, std::move(left)));
}

void Service::KeepForeign(Relocation&& relocation) {
    const auto waiting = std::ranges::find(m_foreignWaiting, relocation.resource.get(), [](const Relocation& each) { return each.resource.get(); });
    if (waiting == m_foreignWaiting.end()) {
        m_foreignWaiting.push_back(std::move(relocation));
        return;
    }
    // The later move may wait already: it was refused while the older one was under way, and that one failed after it.
    if (relocation.foreignOrder < waiting->foreignOrder) std::swap(relocation, *waiting);
    // The resource goes straight to the newest storage. It still uses the storage the older move leaves, and the API may still read
    // the one in between, so both are let go with the newest move.
    struct Skipped {
        std::shared_ptr<const void> left, between;
        rhi::ResourcePtr next;
    };
    relocation.retired = std::make_shared<Skipped>(std::move(waiting->retired), std::move(relocation.retired), std::move(waiting->next));
    *waiting = std::move(relocation);
}

size_t Service::AdoptForeignWaiting(const CommitContext& context) {
    if (m_foreignWaiting.empty()) return 0;
    if (context.beforeSubmit && context.beforeSubmit()) ++m_timings->waits;
    std::vector<rhi::TimelinePoint> waits;
    for (const auto& relocation : m_foreignWaiting)
        waits.push_back({relocation.ready.timeline.GetHandle(), relocation.ready.value});
    if (!SubmitWaits(context.queues, waits)) return 0;
    size_t adopted = 0;
    std::vector<RetiredParts> parts;
    parts.reserve(m_foreignWaiting.size());
    m_left.reserve(m_left.size() + m_foreignWaiting.size());
    std::erase_if(m_foreignWaiting, [&](Relocation& relocation) {
        if (!relocation.resource->QueueMove() || !relocation.resource->TryBeginRelocation()) return false;
        {
            const Switching switching{*relocation.resource};
            IgnoreReason why = IgnoreReason::Failed;
            if (SwitchInPlace(relocation, nullptr, nullptr, why)) ++adopted;
            else detail::NoteIgnored(why);
        }
        parts.emplace_back(relocation);
        return true;
    });
    Retire(std::move(parts));
    detail::NoteJournalHead(m_journal.Head());
    return adopted;
}

void Service::CheckMoves(Batch& batch) {
    const bool check = OverlapCheck();
    std::vector<ExternalClient::Access> accesses;
    for (size_t i = 0; i < batch.moves.size(); ++i) {
        auto& relocation = batch.moves[i];
        auto& standing = batch.standing[i];
        if (!relocation.resource) {
            batch.Refuse(i, IgnoreReason::Expired);
            continue;
        }
        auto& resource = *relocation.resource;
        if (!relocation.resourceID) relocation.resourceID = resource.GetGlobalResourceID();
        if (relocation.strict) {
            // Recordings may be bound to the destination already. Only its version's state keeps them from running early.
            const auto to = relocation.copyTarget ? VersionOf(relocation.copyTarget) : nullptr;
            const auto from = VersionOf(relocation.resource);
            if (!relocation.adopt || !to || to->State() != VersionState::Prepared || !from || !from->MaySubmit()) {
                batch.Refuse(i, IgnoreReason::Unsupported);
                continue;
            }
        }
        // A held resource (relocation::Hold) stays where it is, and whoever comes to hold this one from here on calls the move off. One
        // move of a resource at a time: the mark doesn't say whose it is.
        const bool first = m_underWay.insert(relocation.resourceID).second;
        standing.marked = first && resource.QueueMove();
        if (!standing.marked) {
            if (first) m_underWay.erase(relocation.resourceID);
            const auto why = first ? IgnoreReason::Held : IgnoreReason::Busy;
            if (MustFollow(relocation)) {
                PostponeForeign(relocation, why);
                standing.live = false;
                continue;
            }
            standing.postponed = relocation.strict;
            batch.Refuse(i, why);
            continue;
        }
        // The class after the mark: from here on a change of it shows in the record's count.
        auto* owner = dynamic_cast<BackingVersionOwner*>(&resource);
        auto* backed = dynamic_cast<BackedResource*>(&resource);
        IgnoreReason why = IgnoreReason::Count;
        {
            auto* mutex = owner ? owner->BackingMutex() : nullptr;
            const auto lock = mutex ? std::unique_lock(*mutex) : std::unique_lock<std::recursive_mutex>{};
            const auto* record = backed ? backed->CurrentRelocationRecord() : nullptr;
            if (record && !relocation.sizeBytes) relocation.sizeBytes = record->SizeBytes();
            if (backed && !relocation.adopt && !relocation.fromGeneration) relocation.fromGeneration = backed->GetBackingGeneration();
            if (relocation.fromGeneration && backed && backed->GetBackingGeneration() != relocation.fromGeneration) {
                why = IgnoreReason::Stale;
            } else if (relocation.copyTarget) {
                if (owner) standing.read = owner->CaptureBackingVersion();
                if (relocation.unwritten && record && MayMove(record, &why)) {
                    standing.record = record;
                    standing.timesUnsealed = record->TimesUnsealed();
                }
            }
        }
        if (why != IgnoreReason::Count) {
            batch.Refuse(i, why);
            continue;
        }
        if (HasReadyPoint(relocation)) batch.ready.push_back({relocation.ready.timeline.GetHandle(), relocation.ready.value});
        if (!relocation.copyTarget) continue;
        // No move of a resource outside the ledgers' reach. The sources filter these out. A re-version switches nothing in place: its old
        // resource keeps its memory for every user outside the ledgers.
        if (check && !relocation.adopt) {
            const char* outside = nullptr;
            if (resource.GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid()) outside = "an attached API representation";
            else if (dynamic_cast<ExternalTextureResource*>(&resource) || dynamic_cast<ExternalBufferResource*>(&resource)) outside = "an import";
            else if (auto* buffer = dynamic_cast<BufferBase*>(&resource);
                     buffer && !MemoryGroupMayMove(buffer->GetMemoryGroup()))
                outside = "a mapped or per-frame buffer";
            if (outside) NoteOverlapMiss("a commit moves '{}', {}", resource.GetName(), outside);
        }
        Batch::Copy copy{.move = i, .resource = &resource, .resourceID = relocation.resourceID};
        copy.from = standing.read ? standing.read->allocation.resource.GetHandle() : CurrentHandle(resource);
        copy.to = CurrentHandle(*relocation.copyTarget);
        if (!resource.TryGetBufferByteSize(copy.bytes)) copy.bytes = 0;
        copy.mips = (std::max)(1u, resource.GetMipLevels());
        copy.slices = (std::max)(1u, resource.GetArraySize());
        batch.copies.push_back(copy);
        accesses.push_back({&resource, RangeSpec{}, {rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy}, true});
        accesses.push_back({relocation.copyTarget.get(), RangeSpec{}, {rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}, true});
    }
    if (batch.copies.empty()) return;
    try {
        batch.taken = ExternalClient::Take(accesses);
        // Another thread may have given a resource another backing in between.
        for (size_t i = 0; i < batch.copies.size(); ++i)
            if (const auto move = batch.copies[i].move; ExternalClient::TakenVersion(*batch.taken, i * 2) != batch.standing[move].read)
                batch.Refuse(move, IgnoreReason::Stale);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: a relocation batch of {} copies cannot be made: {}", batch.copies.size(), error.what());
        for (const auto& copy : batch.copies) batch.Refuse(copy.move, IgnoreReason::Failed);
        batch.copies.clear();
        return;
    }
    auto& timer = *m_gpuTimer;
    batch.timerSlot = timer.Acquire();
    if (batch.timerSlot < GpuTimer::kSlots) {
        batch.timestamps = timer.pool->GetHandle();
        batch.timestampReadback = timer.readback->GetHandle();
    }
}

bool Service::AdoptReversion(Batch& batch, size_t index) {
    auto& relocation = batch.moves[index];
    const auto& read = batch.standing[index].read;
    auto* left = dynamic_cast<BackingVersionOwner*>(relocation.resource.get());
    auto* taken = dynamic_cast<BackingVersionOwner*>(relocation.copyTarget.get());
    // The resource was given another backing since the copy.
    if (read && left->CaptureBackingVersion() != read) return false;
    // The owner makes its users take the new resource. The old one keeps its memory for them meanwhile.
    if (!relocation.adopt()) return false;
    // Nothing new is prepared until the commit returns, so what the owner published in between is checked against these states.
    JournalEntry entry{.resourceID = relocation.resourceID, .replacementID = relocation.copyTarget ? relocation.copyTarget->GetGlobalResourceID() : 0,
        .reason = relocation.source};
    if (taken && left) {
        entry.fromGeneration = left->GetBackingGeneration();
        entry.toGeneration = taken->GetBackingGeneration();
        entry.fromCompatibility = left->CompatibilityNumber();
        taken->TakePlaceOf(*left, relocation.strict);
        entry.toCompatibility = taken->CompatibilityNumber();
    }
    uint64_t bytes = 0;
    if (entry.replacementID && relocation.resource->TryGetBufferByteSize(bytes)) {
        entry.oldAddress = relocation.oldAddress = DeviceAddressOf(CurrentHandle(*relocation.resource));
        entry.newAddress = relocation.newAddress = DeviceAddressOf(CurrentHandle(*relocation.copyTarget));
    }
    // Without a copy target there is nothing to name.
    if (entry.replacementID) m_journal.Append(entry);
    relocation.toGeneration = 1;
    detail::NoteMoved(relocation.sizeBytes);
    return true;
}

std::optional<IgnoreReason> Service::AdoptSet(const DiscardMoves& set) {
    BT_ZONE_SCOPE("ORG.Relocation.AdoptSet");
    if (set.members.empty() || !set.adopt) return IgnoreReason::Unsupported;
    const auto refuse = [](IgnoreReason why) {
        detail::NoteIgnored(why);
        return why;
    };
    std::vector<JournalEntry> entries;
    entries.reserve(set.members.size());
    std::unordered_set<const Resource*> named;
    for (const auto& member : set.members) {
        const auto from = VersionOf(member.from), to = VersionOf(member.to);
        if (!from || !from->MaySubmit() || !to || to->State() != VersionState::Prepared || !named.insert(member.from.get()).second
            || !named.insert(member.to.get()).second)
            return refuse(IgnoreReason::Unsupported);
        if (m_underWay.contains(member.from->GetGlobalResourceID())) return refuse(IgnoreReason::Busy);
    }
    // Whoever comes to hold a marked member waits or sees the new resource. Every mark goes when this returns.
    struct Marks {
        std::span<const DiscardMoves::Member> members;
        size_t count = 0;
        ~Marks() {
            for (const auto& member : members.first(count)) member.from->EndRelocation();
        }
    } marks{set.members};
    for (const auto& member : set.members) {
        if (!member.from->QueueMove()) return refuse(IgnoreReason::Held);
        if (!member.from->TryBeginRelocation()) {
            member.from->CallOffMove();
            return refuse(IgnoreReason::Held);
        }
        ++marks.count;
    }
    try {
        if (!set.adopt()) return refuse(IgnoreReason::Stale);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: adopting a set of {} moves failed: {}", set.members.size(), error.what());
        return refuse(IgnoreReason::Failed);
    }
    const uint64_t number = ++m_lastSet;
    for (const auto& member : set.members) {
        auto& left = dynamic_cast<BackingVersionOwner&>(*member.from);
        auto& taken = dynamic_cast<BackingVersionOwner&>(*member.to);
        JournalEntry entry{.resourceID = member.from->GetGlobalResourceID(), .replacementID = member.to->GetGlobalResourceID(),
            .fromGeneration = left.GetBackingGeneration(), .toGeneration = taken.GetBackingGeneration(),
            .fromCompatibility = left.CompatibilityNumber(), .reason = set.source, .set = number};
        taken.TakePlaceOf(left, true);
        entry.toCompatibility = taken.CompatibilityNumber();
        uint64_t bytes = 0;
        if (member.from->TryGetBufferByteSize(bytes)) {
            entry.oldAddress = DeviceAddressOf(CurrentHandle(*member.from));
            entry.newAddress = DeviceAddressOf(CurrentHandle(*member.to));
        }
        detail::NoteMoved(0);  // nothing is copied
        entries.push_back(entry);
    }
    m_journal.Append(entries);
    detail::NoteJournalHead(m_journal.Head());
    return std::nullopt;
}

size_t Service::SwitchBatch(Batch& batch) {
    BT_ZONE_SCOPE("ORG.Relocation.Switch");
    // The sources learn what became of their moves, also when the switch fails: the moves it didn't come to didn't happen.
    struct Tell {
        Service& service;
        Batch& batch;
        size_t next = 0;  // the first move not done with
        ~Tell() {
            for (; next < batch.moves.size(); ++next) {
                if (next < batch.standing.size()) {
                    if (batch.standing[next].marked) service.m_underWay.erase(batch.moves[next].resourceID);
                    batch.Refuse(next, IgnoreReason::Failed);
                } else {
                    batch.moves[next].skipped = true;
                }
            }
            for (const auto& entry : batch.polled)
                try {
                    entry.source->EndCommit(std::span<Relocation>(batch.moves.data() + entry.first, entry.last - entry.first));
                } catch (const std::exception& error) {
                    spdlog::error("ORG relocation: a source failed on the end of its moves: {}", error.what());
                }
        }
    } tell{*this, batch};
    batch.standing.resize(batch.moves.size());
    batch.taken.reset();  // it holds the resources too
    if (batch.timerSlot < GpuTimer::kSlots) m_gpuTimer->Submitted(batch.timerSlot, batch.progress);
    for (const auto& copy : batch.copies)
        if (copy.leftOut) batch.Refuse(copy.move, IgnoreReason::Held);
    std::vector<RetiredParts> parts;
    parts.reserve(batch.moves.size());
    m_left.reserve(m_left.size() + batch.moves.size());
    size_t switched = 0;
    for (size_t i = 0; i < batch.moves.size(); ++i) {
        tell.next = i;
        auto& relocation = batch.moves[i];
        auto& standing = batch.standing[i];
        IgnoreReason why = IgnoreReason::Count;
        // A queue that doesn't wait for the data may read the new backing before it is there. The batch may have run all the same: the
        // destinations are retired behind it, and the uploader goes on waiting for it, since it reads the sources.
        if (batch.calledOff || (relocation.copyTarget && !batch.copied) || (!batch.waiting && (relocation.copyTarget || HasReadyPoint(relocation)))) {
            why = IgnoreReason::Failed;
        } else if (standing.live && !relocation.adopt && relocation.resource.use_count() == 1) {
            why = IgnoreReason::Expired;  // nobody else has the resource any more
        } else if (standing.live && !relocation.resource->TryBeginRelocation()) {
            why = IgnoreReason::Held;
            standing.postponed = relocation.strict;
        } else if (standing.live) {
            // From here to the end of the switch, whoever comes to hold the resource takes neither backing.
            bool adopted = false;
            {
                const Switching switching{*relocation.resource};
                if (!relocation.adopt) {
                    why = IgnoreReason::Failed;
                    adopted = SwitchInPlace(relocation, standing.read, standing.record ? &standing.timesUnsealed : nullptr, why);
                } else if (standing.record && standing.record->TimesUnsealed() != standing.timesUnsealed) {
                    why = IgnoreReason::Written;
                } else {
                    why = IgnoreReason::Stale;
                    try {
                        adopted = AdoptReversion(batch, i);
                    } catch (const std::exception& error) {
                        spdlog::error("ORG relocation: re-versioning '{}' failed: {}", relocation.resource->GetName(), error.what());
                    }
                }
            }
            if (adopted) {
                ++switched;
                why = IgnoreReason::Count;
                // In place, the version it left goes a commit later (m_left).
                if (!relocation.adopt) standing.read.reset();
            }
        }
        if (standing.marked) m_underWay.erase(relocation.resourceID);
        if (why != IgnoreReason::Count && standing.live && MustFollow(relocation)) {
            relocation.resource->CallOffMove();
            PostponeForeign(relocation, why);
            standing.live = false;
            continue;
        }
        if (why != IgnoreReason::Count) batch.Refuse(i, why);
        if (!standing.live) {
            if (standing.postponed) continue;
            if (relocation.strict && relocation.copyTarget)
                if (const auto to = VersionOf(relocation.copyTarget)) (void)to->Advance(VersionState::Abandoned);
        }
        parts.emplace_back(relocation, std::move(standing.read));
    }
    tell.next = batch.moves.size();
    // The frontier taken here covers the copies, which were submitted before.
    Retire(std::move(parts));
    detail::NoteJournalHead(m_journal.Head());
    basic_telemetry::AddCounter("ORG.Relocation.Moved", static_cast<int64_t>(switched));
    if (batch.submitMs > 0) m_timings->submit.Add(batch.submitMs);
    return switched;
}

void Service::CallOff(Batch& batch) noexcept {
    batch.calledOff = true;
    try {
        (void)SwitchBatch(batch);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: calling off a batch failed: {}", error.what());
    }
}

size_t Service::Commit(const CommitContext& context) {
    BT_ZONE_SCOPE("ORG.Relocation.Commit");
    const auto commitStart = Clock::now();
    auto& timings = *m_timings;
    bool worked = false;
    size_t switched = 0, queued = 0;
    double changeMs = 0, pollMs = 0, waitMs = 0, queueMs = 0;
    if (!m_left.empty()) {
        auto retiring = std::make_shared<std::vector<LeftVersion>>(std::exchange(m_left, {}));
        std::erase_if(m_retiring, [](const auto& earlier) { return earlier.expired(); });
        m_retiring.push_back(retiring);
        DescriptorHeapManager::GetInstance().RetireRelocated(std::move(retiring));
    }
    const auto switchSubmitted = [&](size_t most) {
        const auto start = Clock::now();
        for (; most && !m_batches.empty() && m_batches.front()->state.load(std::memory_order_acquire) == Batch::State::Submitted; --most) {
            const auto batch = std::move(m_batches.front());
            m_batches.pop_front();
            switched += SwitchBatch(*batch);
            worked = true;
        }
        changeMs += MsSince(start);
    };
    // Before the polls: a source then finds its resources where its earlier moves put them. One batch a commit, so that batches that
    // piled up behind a slow submission don't add up in one frame.
    if (!m_batches.empty()) switchSubmitted(1);
    ProcessPoison(context);
    LogVerification();
    ReadGpuTimes();
    std::vector<std::shared_ptr<IRelocationSource>> sources;
    {
        std::scoped_lock lock(m_sourcesMutex);
        sources = m_sources;
    }
    // Before the polls, for the same reason.
    const size_t followed = AdoptForeignWaiting(context);

    auto owned = std::make_unique<Batch>();
    try {
        auto& batch = *owned;
        auto& pending = batch.moves;
        const auto pollStart = Clock::now();
        for (const auto& source : sources) source->BeginCommit();
        for (const auto& source : sources) {
            // Named before it gives anything out, so it hears about every move it gave, whatever fails below.
            batch.polled.push_back({source, pending.size(), pending.size()});
            for (;;) {
                const size_t base = pending.size();
                pending.resize(base + kPollBatch);
                const size_t written = (std::min)(source->Poll(std::span<Relocation>(pending.data() + base, kPollBatch)), kPollBatch);
                pending.resize(base + written);
                batch.polled.back().last = pending.size();
                if (written < kPollBatch) break;
            }
            if (batch.polled.back().first == batch.polled.back().last) batch.polled.pop_back();
        }
        if (const auto stress = Stress()) {
            MakeStressRelocations(stress, pending);
            if (m_stressCommits && --m_stressCommits == 0) {
                spdlog::info("ORG relocation: the stress switch stops (ORG_RELOCATION_STRESS_FRAMES)");
                SetStress(0);
            }
        }
        pollMs = MsSince(pollStart);
        if (!pending.empty()) {
            worked = true;
            // A newer move of a resource whose older one still waits takes the older one's place, and has its chance in this commit.
            for (auto& relocation : pending) {
                if (relocation.source != Source::External || !relocation.resource) continue;
                relocation.foreignOrder = ++m_foreignOrder;
                const auto older = std::ranges::find(m_foreignWaiting, relocation.resource.get(), [](const Relocation& waiting) { return waiting.resource.get(); });
                if (older == m_foreignWaiting.end()) continue;
                if (!HasReadyPoint(relocation)) relocation.ready = older->ready;  // reached no later than its own data
                KeepForeign(std::move(relocation));
                relocation = std::move(*older);
                m_foreignWaiting.erase(older);
            }
            batch.standing.resize(pending.size());
            batch.client = context.client;
            batch.copySlot = context.copySlot;
            batch.queues = context.queues;
            batch.fencePoints = context.fencePoints;
            // Either way the copies go behind everything the host still holds, so the ledgers see them in GPU order. A batch that can't
            // wait for its switch goes behind a drain, and before CheckMoves, so what the host held has let go of its resources.
            const bool now = !context.enqueue || !std::ranges::all_of(pending, &Relocation::unwritten);
            if (now) {
                const auto start = Clock::now();
                if (context.beforeSubmit && context.beforeSubmit()) ++timings.waits;
                waitMs = MsSince(start);
                if (OverlapCheck() && context.submissionsAhead)
                    if (const auto ahead = context.submissionsAhead())
                        NoteOverlapMiss("a commit runs with {} submissions held ahead of it{}", std::to_string(ahead));
            }
            const auto queueStart = Clock::now();
            const auto enqueue = [&] {
                try {
                    return context.enqueue([this, &batch] { RunBatch(batch); });
                } catch (const std::exception& error) {
                    spdlog::error("ORG relocation: queuing a batch failed: {}", error.what());
                    return false;
                }
            };
            CheckMoves(batch);
            queued = batch.copies.size();
            // From here it is in m_batches until it switched. The closure below uses it meanwhile.
            m_batches.push_back(std::move(owned));
            if (batch.copies.empty() && batch.ready.empty()) {
                batch.state.store(Batch::State::Submitted, std::memory_order_release);
            } else if (now) {
                RunBatch(batch);
            } else if (batch.state.store(Batch::State::Queued, std::memory_order_release); !enqueue()) {
                for (size_t i = 0; i < batch.moves.size(); ++i) batch.Refuse(i, IgnoreReason::Busy);
                queued = 0;
                batch.state.store(Batch::State::Submitted, std::memory_order_release);
            }
            queueMs = MsSince(queueStart);
            // The batch, and those before it, which the drain submitted.
            if (now) switchSubmitted(m_batches.size());
        }
    } catch (...) {
        if (owned) CallOff(*owned);
        throw;
    }
    if (worked) {
        ++timings.commits;
        timings.queued += queued;
        timings.switched += switched;
        timings.poll.Add(pollMs);
        timings.wait.Add(waitMs);
        timings.queue.Add(queueMs);
        timings.change.Add(changeMs);
        timings.total.Add(MsSince(commitStart));
    }
    return switched + followed;
}

} // namespace org::relocation
