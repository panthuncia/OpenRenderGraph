#include "Resources/Relocation.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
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
#include "Resources/BlockReport.h"
#include "Resources/ExternalBackingResource.h"
#include "Resources/ExternalBufferResource.h"
#include "Resources/ExternalTextureResource.h"
#include "Resources/GPUBacking/GPUTextureBacking.h"
#include "Resources/GPUBacking/GpuBufferBacking.h"
#include "Resources/PixelBuffer.h"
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
        if (buffer->GetMemoryGroup() == MemoryGroup::PerFrame || buffer->GetMemoryGroup() == MemoryGroup::Mapped) reason = IgnoreReason::Pinned;
        else if (!buffer->IsMaterialized()) reason = IgnoreReason::Unsupported;
    } else {
        reason = IgnoreReason::Unsupported;
    }
    if (reason == IgnoreReason::Count) return true;
    if (why) *why = reason;
    return false;
}

// ---- journal ----

void RelocationJournal::Append(JournalEntry entry) noexcept {
    std::scoped_lock lock(m_mutex);
    entry.sequence = m_head.load(std::memory_order_relaxed);
    m_entries[entry.sequence % m_entries.size()] = entry;
    // Before the head: whoever sees the head past this entry (MovedInPlace) sees what kind it is.
    if (!entry.replacementID) m_inPlaceHead.store(entry.sequence + 1, std::memory_order_release);
    m_head.store(entry.sequence + 1, std::memory_order_release);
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

// What a relocation is done with: the old backing's object or a new one nobody took, the copy target, and what the source lent. They
// go once the GPU reached the frontier taken now. The memory a move left stays with its version.
struct RetiredParts {
    std::unique_ptr<GpuTextureBacking> texture;
    std::unique_ptr<GpuBufferBacking> buffer;
    rhi::ResourcePtr next;
    std::shared_ptr<Resource> copyTarget;
    std::shared_ptr<const void> retired;
};

void Retire(Relocation& relocation) {
    auto parts = std::make_shared<RetiredParts>();
    parts->texture = std::move(relocation.nextTexture);
    parts->buffer = std::move(relocation.nextBuffer);
    parts->next = std::move(relocation.next);
    parts->copyTarget = std::move(relocation.copyTarget);
    parts->retired = std::move(relocation.retired);
    DescriptorHeapManager::GetInstance().RetireRelocated(std::move(parts));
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
    std::mutex mutex;
    std::vector<std::weak_ptr<Resource>> resources;
    std::unordered_set<uint64_t> ids;
    size_t next = 0;
    bool seeded = false;
};

// Makes every queue the graphs use wait for the points before its next work. False when one of them could not.
static bool SubmitWaits(const CommitContext& context, std::span<const rhi::TimelinePoint> waits) {
    if (waits.empty()) return true;
    bool every = true;
    for (auto queue : context.queues) {
        if (!queue) continue;
        rhi::SubmitDesc submit{};
        submit.waits = {waits.data(), static_cast<uint32_t>(waits.size())};
        if (const auto result = queue.Submit({}, submit); result != rhi::Result::Ok) {
            every = false;
            spdlog::error("ORG relocation: a queue's wait for moved resources ({} points) failed: {}", waits.size(), rhi::ResultName(result));
        }
    }
    return every;
}

static bool HasReadyPoint(const Relocation& relocation) noexcept { return relocation.ready.timeline.IsValid() && relocation.ready.value; }

// A move another API made, which it cannot take back: the resource's contents are in the new storage only.
static bool MustFollow(const Relocation& relocation) noexcept { return relocation.source == Source::External && HasReadyPoint(relocation); }

static std::shared_ptr<const BackingVersion> VersionOf(const std::shared_ptr<Resource>& resource) {
    return resource ? CaptureBackingVersion(*resource) : nullptr;
}

// The progress (everything submitted so far) of the queue the relocation submission runs on (copySlot, the graphics queue),
// from the commit's queues, which are in slot order. It lives with the device, unlike the client's timeline.
static rhi::QueueProgress QueueProgressOf(const CommitContext& context) noexcept {
    if (context.copySlot >= context.queues.size() || !context.queues[context.copySlot]) return {};
    return context.queues[context.copySlot].Progress();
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
                return slot;
            }
        }
        return kSlots;
    }
};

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

Service::Service() : m_candidates(std::make_unique<Candidates>()), m_poison(std::make_unique<Poison>()), m_gpuTimer(std::make_unique<GpuTimer>()) {
    // A debug switch, read once from the environment like ORG's other ones. SetStress overrides it.
    if (const auto* value = std::getenv("ORG_RELOCATION_STRESS")) {
        const auto parsed = (std::min)(std::strtoul(value, nullptr, 10), 4096ul);
        m_stress.store(static_cast<uint32_t>(parsed), std::memory_order_release);
        if (parsed) spdlog::info("ORG relocation: ORG_RELOCATION_STRESS moves {} ReadOnly backings at each commit", parsed);
    }
    // The seed sets where the stress switch's turn through the candidates starts, so a failing run can be repeated.
    if (const auto* value = std::getenv("ORG_RELOCATION_STRESS_SEED"); value && *value)
        m_stressSeed = std::strtoull(value, nullptr, 10);
    else
        m_stressSeed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    if (m_stress.load(std::memory_order_acquire))
        spdlog::info("ORG relocation: stress seed {} (ORG_RELOCATION_STRESS_SEED repeats it)", m_stressSeed);
    if (const auto* value = std::getenv("ORG_RELOCATION_OVERLAP_CHECK"); value && *value && *value != '0') SetOverlapCheck(true);
    if (const auto* value = std::getenv("ORG_RELOCATION_POISON"); value && *value && *value != '0') SetPoison(true);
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
        const auto progress = QueueProgressOf(context);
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
        spdlog::error(fmt::runtime(std::string("ORG overlap check: ") + format), name, detail);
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

Service::CommitTimings Service::TakeCommitTimings() noexcept {
    ReadGpuTimes();
    return std::exchange(m_timings, {});
}

void Service::ReadGpuTimes() noexcept {
    auto& timer = *m_gpuTimer;
    if (timer.pending.empty() || !timer.readback) return;
    std::erase_if(timer.pending, [&](GpuTimer::Pending& entry) {
        if (entry.timeline.IsValid() && entry.timeline.GetCompletedValue() < entry.value) return false;
        void* mapped = nullptr;
        const uint64_t offset = uint64_t{entry.slot} * 2 * sizeof(uint64_t);
        timer.readback->Map(&mapped, offset, 2 * sizeof(uint64_t));
        if (mapped) {
            // Map returns the start of the mapped range.
            const auto* ticks = static_cast<const uint64_t*>(mapped);
            if (ticks[1] >= ticks[0] && entry.timeline.IsValid()) {
                const double ms = static_cast<double>(ticks[1] - ticks[0]) * 1000.0 / static_cast<double>(timer.ticksPerSecond);
                ++m_timings.gpuSamples;
                m_timings.gpuMsSum += ms;
                m_timings.gpuMsMax = (std::max)(m_timings.gpuMsMax, ms);
            }
            timer.readback->Unmap(0, 0);
        }
        return true;
    });
}

void Service::NoteReadOnly(const std::shared_ptr<Resource>& resource) {
    if (!resource) return;
    std::scoped_lock lock(m_candidates->mutex);
    if (!m_candidates->ids.insert(resource->GetGlobalResourceID()).second) return;
    m_candidates->resources.push_back(resource);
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
            auto resource = candidates.resources[candidates.next].lock();
            if (!resource) {
                candidates.resources.erase(candidates.resources.begin() + static_cast<std::ptrdiff_t>(candidates.next));
                continue;
            }
            ++candidates.next;
            auto* backed = dynamic_cast<BackedResource*>(resource.get());
            if (!backed || backed->GetRelocationClass() != Class::ReadOnly) continue;
            picked.push_back(std::move(resource));
        }
        // The ID set only stops duplicates. It is rebuilt once gone resources have left the list.
        if (candidates.ids.size() > candidates.resources.size()) {
            candidates.ids.clear();
            for (const auto& weak : candidates.resources)
                if (const auto resource = weak.lock()) candidates.ids.insert(resource->GetGlobalResourceID());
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

Service& Service::Get() {
    // Never destroyed: retirements may run during static destruction.
    static auto* service = new Service();
    return *service;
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

bool Service::SubmitCopies(const CommitContext& context, std::span<Relocation*> copies, std::span<const rhi::TimelinePoint> fence,
    std::pair<rhi::Timeline, uint64_t>& done) {
    if (copies.empty()) return true;
    if (!context.client) {
        spdlog::error("ORG relocation: {} moves need a copy, and the commit has no external client to submit it", copies.size());
        return false;
    }
    BT_ZONE_SCOPE("ORG.Relocation.SubmitCopies");
    // One submission that takes every backing whole and exclusively (ExternalClient::SubmitExclusive). Its barriers and waits are read
    // from the ledgers' cells of the batch's backings, so the cost is per resource and nothing is compiled:
    // - each old backing goes from the state its last user left it in to CopySource, after every earlier reader and writer of it on
    //   every queue. Every later access waits for the batch,
    // - each new backing has no ledger entry yet, so it enters from its creation state to CopyDest.
    // The batch's own barriers after the copies take every backing to Common, as the ledgers record it, and a full memory barrier
    // (all commands, all memory) ends it. Common carries no access on Vulkan, so the per-resource barriers only make the copies
    // available; the full barrier makes them visible to every later command on this queue, in this submission or a later one,
    // whether or not it declares the resource (a bindless read of a material texture, another API's draws on a shared queue). Readers on
    // other queues are ordered by the fence-after in Commit. So the next graph that uses a moved resource starts from Common and
    // waits for this batch. Common is also the state that work outside the ledgers takes a tracked resource to rest in between
    // graphs (an application's own handle on the native resource, bindless reads of a sealed texture): a moved resource left in
    // CopyDest would be used in the wrong state there, and so would a re-version's old resource, which its readers keep reading
    // until they follow.
    const ResourceState copySource{rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy};
    const ResourceState copyDest{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy};
    struct Copy {
        rhi::ResourceHandle from, to;
        uint64_t bytes = 0;  // a buffer's size; 0 for a texture
        uint32_t mips = 1, slices = 1;
    };
    std::vector<ExternalClient::Access> accesses;
    std::vector<Copy> plan;
    accesses.reserve(copies.size() * 2);
    plan.reserve(copies.size());
    for (auto* relocation : copies) {
        auto& resource = *relocation->resource;
        auto& target = *relocation->copyTarget;
        Copy copy;
        copy.from = resource.GetAPIResource().GetHandle();
        copy.to = target.GetAPIResource().GetHandle();
        if (!resource.TryGetBufferByteSize(copy.bytes)) copy.bytes = 0;
        copy.mips = (std::max)(1u, resource.GetMipLevels());
        copy.slices = (std::max)(1u, resource.GetArraySize());
        plan.push_back(copy);
        accesses.push_back({&resource, RangeSpec{}, copySource, true});
        accesses.push_back({&target, RangeSpec{}, copyDest, true});
    }
    // After the copies: every backing to Common, and the full memory barrier.
    std::vector<rhi::TextureBarrier> textureBarriers;
    std::vector<rhi::BufferBarrier> bufferBarriers;
    for (const auto& copy : plan)
        for (const bool source : {true, false}) {
            const auto access = source ? rhi::ResourceAccessType::CopySource : rhi::ResourceAccessType::CopyDest;
            if (copy.bytes) {
                rhi::BufferBarrier barrier;
                barrier.buffer = source ? copy.from : copy.to;
                barrier.beforeSync = rhi::ResourceSyncState::Copy;
                barrier.afterSync = rhi::ResourceSyncState::All;
                barrier.beforeAccess = access;
                barrier.afterAccess = rhi::ResourceAccessType::Common;
                bufferBarriers.push_back(barrier);
                continue;
            }
            rhi::TextureBarrier barrier;
            barrier.texture = source ? copy.from : copy.to;
            // Every subresource copied. The default range is the first mip of the first slice.
            barrier.range = {.baseMip = 0, .mipCount = copy.mips, .baseLayer = 0, .layerCount = copy.slices};
            barrier.beforeSync = rhi::ResourceSyncState::Copy;
            barrier.afterSync = rhi::ResourceSyncState::All;
            barrier.beforeAccess = access;
            barrier.afterAccess = rhi::ResourceAccessType::Common;
            barrier.beforeLayout = source ? rhi::ResourceLayout::CopySource : rhi::ResourceLayout::CopyDest;
            barrier.afterLayout = rhi::ResourceLayout::Common;
            textureBarriers.push_back(barrier);
        }
    const rhi::GlobalBarrier fullBarrier = rhi::FullMemoryBarrier();
    rhi::BarrierBatch exitBarriers{};
    exitBarriers.textures = {textureBarriers.data(), static_cast<uint32_t>(textureBarriers.size())};
    exitBarriers.buffers = {bufferBarriers.data(), static_cast<uint32_t>(bufferBarriers.size())};
    exitBarriers.globals = {&fullBarrier, 1u};
    // Timestamps around the copies, for CommitTimings. The barriers the client adds run in a list of their own before them.
    auto& timer = *m_gpuTimer;
    const uint32_t timerSlot = timer.Acquire();
    const bool timed = timerSlot < GpuTimer::kSlots;
    try {
        const auto signal = context.client->SubmitExclusive(context.copySlot, accesses, [&](rhi::CommandList& list) {
            if (timed) {
                list.ResetQueries(timer.pool->GetHandle(), timerSlot * 2, 2);
                list.WriteTimestamp(timer.pool->GetHandle(), timerSlot * 2, rhi::Stage::Top);
            }
            for (const auto& copy : plan) {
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
                list.WriteTimestamp(timer.pool->GetHandle(), timerSlot * 2 + 1, rhi::Stage::Bottom);
                list.ResolveQueryData(timer.pool->GetHandle(), timerSlot * 2, 2, timer.readback->GetHandle(), uint64_t{timerSlot} * 2 * sizeof(uint64_t));
            } }, {}, fence);
        done = {signal.timeline, signal.value};
        // Read against the graphics queue's progress, which lives with the device, not the client's timeline.
        if (timed)
            if (const auto progress = QueueProgressOf(context); progress.timeline.IsValid())
                timer.pending.push_back({timerSlot, progress.timeline, progress.submitted});
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: the relocation batch of {} copies failed: {}", copies.size(), error.what());
        return false;
    }
    basic_telemetry::AddCounter("ORG.Relocation.Copies", static_cast<int64_t>(copies.size()));
    return true;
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
                ignored += fmt::format("{}{} {}", ignored.empty() ? "" : ", ", IgnoreReasonName(static_cast<IgnoreReason>(i)), stats.ignored[i]);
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

bool Service::SwitchInPlace(Relocation& relocation, IgnoreReason& why) {
    uint64_t from = 0;
    bool adopted = false;
    // Made now if nobody captured it, so it owns what the switch takes away from the resource.
    auto* owner = dynamic_cast<BackingVersionOwner*>(relocation.resource.get());
    std::shared_ptr<const BackingVersion> left;
    uint64_t byteSize = 0;
    const bool isBuffer = relocation.resource->TryGetBufferByteSize(byteSize);
    const uint64_t oldAddress = isBuffer ? DeviceAddressOf(CurrentHandle(*relocation.resource)) : 0;
    // The record of the backing the move leaves, marked once the move is adopted so its free is poisoned.
    auto* backed = dynamic_cast<BackedResource*>(relocation.resource.get());
    auto* leftRecord = backed ? backed->CurrentRelocationRecord() : nullptr;
    try {
        left = owner ? owner->CaptureBackingVersion() : nullptr;
        // An owner may have pinned the resource since the move was prepared, or started to write it. Asked under the mutex the class is
        // set under: whoever pinned it before the switch keeps the backing, and whoever pins it after the switch finds the new one.
        // Another API's move has happened already, so it is followed whatever the class says.
        auto* mutex = owner ? owner->BackingMutex() : nullptr;
        const auto lock = mutex ? std::unique_lock(*mutex) : std::unique_lock<std::recursive_mutex>{};
        if (!left) why = IgnoreReason::Unsupported;
        else if (relocation.source == Source::External || !leftRecord || MayMove(leftRecord, &why)) adopted = Adopt(relocation, from, why);
    } catch (const std::exception& error) {
        spdlog::error("ORG relocation: moving '{}' failed: {}", relocation.resource->GetName(), error.what());
    }
    if (!adopted) {
        Retire(relocation);
        return false;
    }
    if (relocation.retired) left->HoldLentStorage(std::move(relocation.retired));
    if (isBuffer) {
        relocation.oldAddress = oldAddress;
        relocation.newAddress = DeviceAddressOf(CurrentHandle(*relocation.resource));
    }
    if (leftRecord) leftRecord->MarkMovedAway();
    const uint64_t compatibility = owner->CompatibilityNumber();
    m_journal.Append({.resourceID = relocation.resourceID, .fromGeneration = from, .toGeneration = relocation.toGeneration,
        .fromCompatibility = compatibility, .toCompatibility = compatibility, .reason = relocation.source,
        .oldAddress = relocation.oldAddress, .newAddress = relocation.newAddress});
    detail::NoteMoved(relocation.sizeBytes);
    Retire(relocation);
    m_left.emplace_back(std::move(left), relocation.sizeBytes);
    return true;
}

void Service::KeepForeign(Relocation&& relocation) {
    const auto older = std::ranges::find(m_foreignWaiting, relocation.resource.get(), [](const Relocation& waiting) { return waiting.resource.get(); });
    if (older == m_foreignWaiting.end()) {
        m_foreignWaiting.push_back(std::move(relocation));
        return;
    }
    // The resource goes straight to the newest storage. It still uses the storage the older move leaves, and the API may still read
    // the one in between, so both are let go with the newest move.
    struct Skipped {
        std::shared_ptr<const void> left, between;
        rhi::ResourcePtr next;
    };
    relocation.retired = std::make_shared<Skipped>(std::move(older->retired), std::move(relocation.retired), std::move(older->next));
    *older = std::move(relocation);
}

size_t Service::AdoptForeignWaiting(const CommitContext& context) {
    if (m_foreignWaiting.empty()) return 0;
    if (context.beforeSubmit) context.beforeSubmit();
    std::vector<rhi::TimelinePoint> waits;
    for (const auto& relocation : m_foreignWaiting)
        waits.push_back({relocation.ready.timeline.GetHandle(), relocation.ready.value});
    if (!SubmitWaits(context, waits)) return 0;
    size_t adopted = 0;
    std::erase_if(m_foreignWaiting, [&](Relocation& relocation) {
        if (!relocation.resource->TryBeginRelocation()) return false;
        IgnoreReason why = IgnoreReason::Failed;
        if (SwitchInPlace(relocation, why)) ++adopted;
        else detail::NoteIgnored(why);
        relocation.resource->EndRelocation();
        return true;
    });
    detail::NoteJournalHead(m_journal.Head());
    return adopted;
}

size_t Service::Commit(const CommitContext& context) {
    BT_ZONE_SCOPE("ORG.Relocation.Commit");
    if (!m_left.empty()) {
        auto retiring = std::make_shared<std::vector<LeftVersion>>(std::exchange(m_left, {}));
        std::erase_if(m_retiring, [](const auto& earlier) { return earlier.expired(); });
        m_retiring.push_back(retiring);
        DescriptorHeapManager::GetInstance().RetireRelocated(std::move(retiring));
    }
    // What earlier batches held for the GPU goes now: the next batch may be a long time away.
    if (context.client) context.client->Retire();
    ProcessPoison(context);
    LogVerification();
    ReadGpuTimes();
    using Clock = std::chrono::steady_clock;
    const auto msSince = [](Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); };
    const auto commitStart = Clock::now();
    std::vector<std::shared_ptr<IRelocationSource>> sources;
    {
        std::scoped_lock lock(m_sourcesMutex);
        sources = m_sources;
    }
    // Before the polls: a source that looks at its resource's storage then finds the move it offered earlier.
    const size_t followed = AdoptForeignWaiting(context);
    std::vector<Relocation> pending;
    // Per source that returned any, the range of `pending` it wrote, for EndCommit.
    struct Polled {
        IRelocationSource* source = nullptr;
        size_t first = 0, last = 0;
    };
    std::vector<Polled> polled;
    for (const auto& source : sources) source->BeginCommit();
    for (const auto& source : sources) {
        const size_t first = pending.size();
        for (;;) {
            const size_t base = pending.size();
            pending.resize(base + kPollBatch);
            const size_t written = (std::min)(source->Poll(std::span<Relocation>(pending.data() + base, kPollBatch)), kPollBatch);
            pending.resize(base + written);
            if (written < kPollBatch) break;
        }
        if (pending.size() > first) polled.push_back({source.get(), first, pending.size()});
    }
    if (const auto stress = Stress()) MakeStressRelocations(stress, pending);
    if (pending.empty()) return followed;
    const double pollMs = msSince(commitStart);

    // A newer move of a resource whose older one still waits takes the older one's place, and has its chance in this commit.
    for (auto& relocation : pending) {
        if (relocation.source != Source::External || !relocation.resource) continue;
        const auto older = std::ranges::find(m_foreignWaiting, relocation.resource.get(), [](const Relocation& waiting) { return waiting.resource.get(); });
        if (older == m_foreignWaiting.end()) continue;
        if (!HasReadyPoint(relocation)) relocation.ready = older->ready;  // reached no later than its own data
        KeepForeign(std::move(relocation));
        relocation = std::move(*older);
        m_foreignWaiting.erase(older);
    }

    // The relocation batch goes behind everything the host still holds, so the ledgers see it in GPU order.
    const auto drainStart = Clock::now();
    if (context.beforeSubmit) context.beforeSubmit();
    const double drainMs = msSince(drainStart);
    const bool check = OverlapCheck();
    if (check && context.submissionsAhead)
        if (const auto ahead = context.submissionsAhead())
            NoteOverlapMiss("a commit runs with {} submissions held ahead of it{}", std::to_string(ahead));
    // The queue fence: the batch waits for every queue's latest submission.
    const auto fence = context.fencePoints ? context.fencePoints() : std::vector<rhi::TimelinePoint>{};

    // Moves whose resource is gone, or whose backing changed since they were made, are skipped.
    std::vector<uint8_t> live(pending.size(), 1);
    const auto ignore = [&](size_t index, IgnoreReason reason) {
        live[index] = 0;
        pending[index].skipped = true;
        detail::NoteIgnored(reason);
    };
    for (size_t i = 0; i < pending.size(); ++i) {
        auto& relocation = pending[i];
        if (!relocation.resource) {
            ignore(i, IgnoreReason::Expired);
            continue;
        }
        if (!relocation.resourceID) relocation.resourceID = relocation.resource->GetGlobalResourceID();
        auto* backed = dynamic_cast<BackedResource*>(relocation.resource.get());
        if (!relocation.sizeBytes && backed)
            if (auto* record = backed->CurrentRelocationRecord()) relocation.sizeBytes = record->SizeBytes();
        if (relocation.fromGeneration && backed && backed->GetBackingGeneration() != relocation.fromGeneration) {
            ignore(i, IgnoreReason::Stale);
            continue;
        }
        if (relocation.strict) {
            // Recordings may be bound to the destination already. Only its version's state keeps them from running early.
            const auto to = relocation.copyTarget ? VersionOf(relocation.copyTarget) : nullptr;
            const auto from = VersionOf(relocation.resource);
            if (!relocation.adopt || !to || to->State() != VersionState::Prepared || !from || !from->MaySubmit())
                ignore(i, IgnoreReason::Unsupported);
        }
    }
    // A foreign move that must wait for a later commit. Its source sees it skipped.
    const auto keepForeign = [&](size_t index, IgnoreReason reason) {
        auto& relocation = pending[index];
        Relocation left;
        left.resource = relocation.resource;
        left.resourceID = relocation.resourceID;
        left.source = relocation.source;
        left.sizeBytes = relocation.sizeBytes;
        KeepForeign(std::exchange(relocation, std::move(left)));
        ignore(index, reason);
    };

    // The lock-out. After the drain, so what the host held for submission has let go of its resources. A held resource (relocation::Hold)
    // stays where it is. One taken here is marked relocating until the commit ends, and whoever comes to hold it meanwhile takes neither
    // backing. Nothing below waits for a holder: the relocation client has room of its own, and the fence names only submitted points.
    std::vector<Resource*> lockedOut;
    lockedOut.reserve(pending.size());
    std::vector<uint8_t> postponed(pending.size(), 0);  // strict moves a hold keeps back: they go back to their source whole
    struct LockOut {
        std::vector<Resource*>& resources;
        ~LockOut() {
            for (auto* resource : resources) resource->EndRelocation();
        }
    } lockOut{lockedOut};
    for (size_t i = 0; i < pending.size(); ++i) {
        if (!live[i]) continue;
        if (pending[i].resource->TryBeginRelocation()) {
            lockedOut.push_back(pending[i].resource.get());
        } else if (MustFollow(pending[i])) {
            keepForeign(i, IgnoreReason::Held);
        } else {
            postponed[i] = pending[i].strict;
            ignore(i, IgnoreReason::Held);
        }
    }

    // 1. The relocation batch: one submission on the graphics queue, before the frame's first graph submission.
    std::vector<Relocation*> copies;
    std::vector<size_t> copyIndices;
    for (size_t i = 0; i < pending.size(); ++i)
        if (live[i] && pending[i].copyTarget) {
            copies.push_back(&pending[i]);
            copyIndices.push_back(i);
        }
    // No move of a resource outside the ledgers' reach. The sources filter these out.
    if (check)
        for (auto* relocation : copies) {
            // A re-version switches nothing in place: its old resource keeps its memory for every user outside the ledgers.
            if (relocation->adopt)
                continue;
            auto& resource = *relocation->resource;
            const char* outside = nullptr;
            if (resource.GetAttachedAPIRepresentation(BackendInstanceId::Primary).IsValid()) outside = "an attached API representation";
            else if (dynamic_cast<ExternalTextureResource*>(&resource) || dynamic_cast<ExternalBufferResource*>(&resource)) outside = "an import";
            else if (auto* buffer = dynamic_cast<BufferBase*>(&resource);
                     buffer && (buffer->GetMemoryGroup() == MemoryGroup::PerFrame || buffer->GetMemoryGroup() == MemoryGroup::Mapped))
                outside = "a mapped or per-frame buffer";
            if (outside) NoteOverlapMiss("a commit moves '{}', {}", resource.GetName(), outside);
        }
    // The relocating set: the uploader's batches wait for the relocation batch (MoveInFlight).
    if (!copies.empty()) {
        std::unique_lock lock(m_movedMutex);
        std::erase_if(m_relocating, [](const auto& entry) {
            auto timeline = entry.second.timeline;  // a handle; its queries are not const
            return timeline.IsValid() && timeline.GetCompletedValue() >= entry.second.value;
        });
        for (auto* relocation : copies) m_relocating[relocation->resourceID] = {};
        m_relocatingCount.store(m_relocating.size(), std::memory_order_release);
    }
    const auto submitStart = Clock::now();
    std::pair<rhi::Timeline, uint64_t> done{};
    if (!copies.empty() && !SubmitCopies(context, copies, fence, done))
        for (const auto index : copyIndices) ignore(index, IgnoreReason::Failed);
    if (!copies.empty()) {
        // The graphics queue's progress, not the client's timeline, which goes with its graph.
        const auto progress = QueueProgressOf(context);
        std::unique_lock lock(m_movedMutex);
        for (auto* relocation : copies) {
            if (done.first.IsValid() && progress.timeline.IsValid()) m_relocating[relocation->resourceID] = {progress.timeline, progress.submitted};
            else m_relocating.erase(relocation->resourceID);
        }
        m_relocatingCount.store(m_relocating.size(), std::memory_order_release);
    }

    // 2. Every queue the graphs use waits, before its next work, for the data another queue or API copied, and for the batch. The
    // second is the fence-after, in every mode: the adoptions below publish the moved resources' new indices only after it, so a
    // reader on another queue that could have learnt one is submitted behind the wait, whatever the ledgers know. It makes the batch
    // wait for nothing, so it cannot cycle in guest either. The graphics queue's progress names the batch, and lives with the device:
    // the client's timeline goes with its graph, and on Vulkan the wait is carried into each queue's next submission, which may come
    // after a rebuild.
    std::vector<rhi::TimelinePoint> waits;
    for (size_t i = 0; i < pending.size(); ++i)
        if (live[i] && HasReadyPoint(pending[i])) waits.push_back({pending[i].ready.timeline.GetHandle(), pending[i].ready.value});
    bool waiting = true;
    if (done.first.IsValid()) {
        const auto progress = QueueProgressOf(context);
        waiting = progress.timeline.IsValid();
        if (waiting) waits.push_back({progress.timeline.GetHandle(), progress.submitted});
        else spdlog::error("ORG relocation: the graphics queue names no point for the relocation batch of {} copies", copies.size());
    }
    waiting = SubmitWaits(context, waits) && waiting;
    if (!waiting) {
        // A queue may run its next work before the data is there, so nothing that depends on the data is adopted. The batch did run:
        // the destinations are retired behind it, and the uploader goes on waiting for it, since it reads the sources.
        for (size_t i = 0; i < pending.size(); ++i) {
            if (!live[i] || (!pending[i].copyTarget && !HasReadyPoint(pending[i]))) continue;
            if (MustFollow(pending[i])) {
                keepForeign(i, IgnoreReason::Failed);
                continue;
            }
            ignore(i, IgnoreReason::Failed);
        }
    }

    const double submitMs = msSince(submitStart);
    const auto adoptStart = Clock::now();
    // 3. The switch, and the retirement of what each move leaves behind. The retirement is queued after the relocation
    // batch was submitted, so its frontier covers the copies.
    size_t committed = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        auto& relocation = pending[i];
        if (!live[i]) {
            if (postponed[i]) continue;
            if (relocation.strict && relocation.copyTarget)
                if (const auto to = VersionOf(relocation.copyTarget)) (void)to->Advance(VersionState::Abandoned);
            // A new backing a failed batch may name: it goes behind the frontier too.
            Retire(relocation);
            continue;
        }
        if (relocation.adopt) {
            // A re-version: the owner makes its users take the new resource. The old one keeps its memory for them meanwhile.
            auto* left = dynamic_cast<BackingVersionOwner*>(relocation.resource.get());
            auto* taken = dynamic_cast<BackingVersionOwner*>(relocation.copyTarget.get());
            bool adopted = false;
            try {
                adopted = relocation.adopt();
            } catch (const std::exception& error) {
                spdlog::error("ORG relocation: re-versioning '{}' failed: {}", relocation.resource->GetName(), error.what());
            }
            // Nothing is submitted until the commit returns, so what the owner published in between is checked against these states.
            if (adopted) {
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
            }
            if (!adopted) {
                if (const auto destination = VersionOf(relocation.copyTarget)) (void)destination->Advance(VersionState::Abandoned);
                ignore(i, IgnoreReason::Stale);
                Retire(relocation);
                continue;
            }
            relocation.toGeneration = 1;
            detail::NoteMoved(relocation.sizeBytes);
            Retire(relocation);
            ++committed;
            continue;
        }
        IgnoreReason why = IgnoreReason::Failed;
        if (SwitchInPlace(relocation, why)) ++committed;
        else ignore(i, why);
    }
    // 4. The sources learn what became of their moves.
    for (const auto& entry : polled)
        entry.source->EndCommit(std::span<Relocation>(pending.data() + entry.first, entry.last - entry.first));
    detail::NoteJournalHead(m_journal.Head());
    basic_telemetry::AddCounter("ORG.Relocation.Moved", static_cast<int64_t>(committed));
    const double adoptMs = msSince(adoptStart);
    const double totalMs = msSince(commitStart);
    ++m_timings.commits;
    m_timings.moves += committed;
    m_timings.totalMsSum += totalMs;
    m_timings.totalMsMax = (std::max)(m_timings.totalMsMax, totalMs);
    m_timings.pollMsSum += pollMs;
    m_timings.pollMsMax = (std::max)(m_timings.pollMsMax, pollMs);
    m_timings.drainMsSum += drainMs;
    m_timings.drainMsMax = (std::max)(m_timings.drainMsMax, drainMs);
    m_timings.submitMsSum += submitMs;
    m_timings.submitMsMax = (std::max)(m_timings.submitMsMax, submitMs);
    m_timings.adoptMsSum += adoptMs;
    m_timings.adoptMsMax = (std::max)(m_timings.adoptMsMax, adoptMs);
    return committed + followed;
}

} // namespace org::relocation
