#include "Resources/RelocationRecord.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include <rhi_allocator.h>

#include "Resources/AllocationRelease.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Resources/BackedResource.h"
#include "Resources/DynamicResource.h"
#include "Resources/GoneBackings.h"
#include "Resources/Relocation.h"
#include "Resources/Resource.h"

namespace org::relocation {

namespace {

struct Counters {
    std::atomic<uint64_t> moved{0}, movedBytes{0};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(IgnoreReason::Count)> ignored{};
    std::atomic<uint64_t> retired{0}, retiredBytes{0};
    std::atomic<uint64_t> awaiting{0}, awaitingBytes{0};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(Class::Count)> records{};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(Class::Count)> recordBytes{};
    std::atomic<uint64_t> journalHead{0};
    std::atomic<int64_t> poisonKept{0}, poisonKeptBytes{0};
};

// Never destroyed: records can outlive static destruction order.
Counters& TheCounters() noexcept {
    static auto* counters = new Counters();
    return *counters;
}

size_t IndexOf(Class value) noexcept {
    const auto index = static_cast<size_t>(value);
    return index < static_cast<size_t>(Class::Count) ? index : static_cast<size_t>(Class::Pinned);
}

} // namespace

const char* ClassName(Class value) noexcept {
    switch (value) {
    case Class::ReadOnly: return "ReadOnly";
    case Class::Written: return "Written";
    case Class::Pinned: return "Pinned";
    default: return "Unknown";
    }
}

const char* IgnoreReasonName(IgnoreReason value) noexcept {
    switch (value) {
    case IgnoreReason::NoRecord: return "NoRecord";
    case IgnoreReason::Pinned: return "Pinned";
    case IgnoreReason::Written: return "Written";
    case IgnoreReason::Expired: return "Expired";
    case IgnoreReason::Stale: return "Stale";
    case IgnoreReason::Unsupported: return "Unsupported";
    case IgnoreReason::Failed: return "Failed";
    case IgnoreReason::Held: return "Held";
    case IgnoreReason::NoRoom: return "NoRoom";
    case IgnoreReason::Busy: return "Busy";
    default: return "Unknown";
    }
}

RelocationRecord::RelocationRecord(Class initial, uint64_t resourceID, uint64_t sizeBytes, bool buffer) noexcept
    : m_class(initial), m_resourceID(resourceID), m_sizeBytes(sizeBytes), m_buffer(buffer) {
    auto& counters = TheCounters();
    counters.records[IndexOf(initial)].fetch_add(1, std::memory_order_relaxed);
    counters.recordBytes[IndexOf(initial)].fetch_add(sizeBytes, std::memory_order_relaxed);
}

RelocationRecord::~RelocationRecord() {
    auto& counters = TheCounters();
    const auto index = IndexOf(GetClass());
    counters.records[index].fetch_sub(1, std::memory_order_relaxed);
    counters.recordBytes[index].fetch_sub(m_sizeBytes, std::memory_order_relaxed);
}

void RelocationRecord::SetClass(Class value) noexcept {
    if (value != Class::ReadOnly) m_timesUnsealed.fetch_add(1, std::memory_order_acq_rel);
    const auto previous = m_class.exchange(value, std::memory_order_acq_rel);
    if (previous == value) return;
    auto& counters = TheCounters();
    counters.records[IndexOf(previous)].fetch_sub(1, std::memory_order_relaxed);
    counters.recordBytes[IndexOf(previous)].fetch_sub(m_sizeBytes, std::memory_order_relaxed);
    counters.records[IndexOf(value)].fetch_add(1, std::memory_order_relaxed);
    counters.recordBytes[IndexOf(value)].fetch_add(m_sizeBytes, std::memory_order_relaxed);
}

std::shared_ptr<Resource> RelocationRecord::Owner() const {
    std::scoped_lock lock(m_ownerMutex);
    return m_owner.lock();
}

std::weak_ptr<Resource> RelocationRecord::OwnerWeak() const {
    std::scoped_lock lock(m_ownerMutex);
    return m_owner;
}

void RelocationRecord::SetOwner(std::weak_ptr<Resource> owner) {
    std::scoped_lock lock(m_ownerMutex);
    m_owner = std::move(owner);
}

void RelocationRecord::SetReversion(std::weak_ptr<IReversion> reversion) {
    std::scoped_lock lock(m_ownerMutex);
    m_reversion = std::move(reversion);
}

std::weak_ptr<IReversion> RelocationRecord::ReversionWeak() const {
    std::scoped_lock lock(m_ownerMutex);
    return m_reversion;
}

RelocationRecord* RecordOf(const rhi::ma::Allocation* allocation) noexcept {
    return allocation ? static_cast<RelocationRecord*>(allocation->GetPrivateData()) : nullptr;
}

namespace {
struct SealedWrites {
    std::mutex mutex;
    SealedWriteHandler handler;
    std::unordered_set<uint64_t> reported;  // global resource IDs
};
SealedWrites& TheSealedWrites() {
    static SealedWrites sealed;
    return sealed;
}
}  // namespace

void SetSealedWriteHandler(SealedWriteHandler handler) {
    auto& sealed = TheSealedWrites();
    std::scoped_lock lock(sealed.mutex);
    sealed.handler = std::move(handler);
}

void ReportSealedWrite(const Resource& resource, std::string_view what) {
    auto& sealed = TheSealedWrites();
    SealedWriteHandler handler;
    {
        std::scoped_lock lock(sealed.mutex);
        if (!sealed.reported.insert(resource.GetGlobalResourceID()).second) return;
        handler = sealed.handler;
    }
    const auto message = "ORG relocation: '" + resource.GetName() + "' is sealed (Static), but " + std::string(what) +
        ". A sealed resource may move at any time, so a write to it can land in memory it has left";
    if (handler) handler(message);
    else spdlog::error("{}", message);
}

Stats GetStats() noexcept {
    auto& counters = TheCounters();
    Stats stats;
    stats.moved = counters.moved.load(std::memory_order_relaxed);
    stats.movedBytes = counters.movedBytes.load(std::memory_order_relaxed);
    for (size_t i = 0; i < stats.ignored.size(); ++i) stats.ignored[i] = counters.ignored[i].load(std::memory_order_relaxed);
    stats.retired = counters.retired.load(std::memory_order_relaxed);
    stats.retiredBytes = counters.retiredBytes.load(std::memory_order_relaxed);
    stats.awaitingRetirement = counters.awaiting.load(std::memory_order_relaxed);
    stats.awaitingRetirementBytes = counters.awaitingBytes.load(std::memory_order_relaxed);
    for (size_t i = 0; i < stats.records.size(); ++i) {
        stats.records[i] = counters.records[i].load(std::memory_order_relaxed);
        stats.recordBytes[i] = counters.recordBytes[i].load(std::memory_order_relaxed);
    }
    stats.journalHead = counters.journalHead.load(std::memory_order_relaxed);
    stats.poisonKept = static_cast<uint64_t>((std::max)(int64_t{0}, counters.poisonKept.load(std::memory_order_relaxed)));
    stats.poisonKeptBytes = static_cast<uint64_t>((std::max)(int64_t{0}, counters.poisonKeptBytes.load(std::memory_order_relaxed)));
    return stats;
}

namespace detail {

void NoteMoved(uint64_t bytes) noexcept {
    auto& counters = TheCounters();
    counters.moved.fetch_add(1, std::memory_order_relaxed);
    counters.movedBytes.fetch_add(bytes, std::memory_order_relaxed);
}

void NoteIgnored(IgnoreReason reason) noexcept {
    const auto index = static_cast<size_t>(reason);
    if (index < static_cast<size_t>(IgnoreReason::Count))
        TheCounters().ignored[index].fetch_add(1, std::memory_order_relaxed);
}

void NoteAwaitingRetirement(uint64_t bytes) noexcept {
    auto& counters = TheCounters();
    counters.awaiting.fetch_add(1, std::memory_order_relaxed);
    counters.awaitingBytes.fetch_add(bytes, std::memory_order_relaxed);
}

void NoteRetired(uint64_t bytes) noexcept {
    auto& counters = TheCounters();
    counters.awaiting.fetch_sub(1, std::memory_order_relaxed);
    counters.awaitingBytes.fetch_sub(bytes, std::memory_order_relaxed);
    counters.retired.fetch_add(1, std::memory_order_relaxed);
    counters.retiredBytes.fetch_add(bytes, std::memory_order_relaxed);
}

void NoteJournalHead(uint64_t head) noexcept {
    TheCounters().journalHead.store(head, std::memory_order_relaxed);
}

void NotePoisonKept(int64_t count, int64_t bytes) noexcept {
    auto& counters = TheCounters();
    counters.poisonKept.fetch_add(count, std::memory_order_relaxed);
    counters.poisonKeptBytes.fetch_add(bytes, std::memory_order_relaxed);
}

} // namespace detail

// ---- allocation release ----

namespace {

struct ReleaseGate {
    // Live holds.
    std::atomic<uint32_t> holds{0};
    // Frees that checked the holds and may be freeing now. A new hold waits for them.
    std::atomic<uint32_t> releasing{0};
    std::mutex parkedMutex;
    std::vector<std::pair<rhi::ma::AllocationPtr, std::unique_ptr<RelocationRecord>>> parked;
    uint64_t parkedBytes = 0;
    // Poisoning (SetPoison): moved-away allocations waiting for the owner thread's pattern fill. Under parkedMutex.
    std::atomic<bool> poison{false};
    std::vector<PoisonedRelease> poisoned;
};

// Never destroyed: allocations can be freed during static destruction.
ReleaseGate& Gate() noexcept {
    static auto* gate = new ReleaseGate();
    return *gate;
}

} // namespace

void SetPoison(bool on) noexcept { Gate().poison.store(on, std::memory_order_release); }
bool PoisonEnabled() noexcept { return Gate().poison.load(std::memory_order_acquire); }

std::vector<PoisonedRelease> TakePoisoned() noexcept {
    auto& gate = Gate();
    std::vector<PoisonedRelease> taken;
    std::scoped_lock lock(gate.parkedMutex);
    taken.swap(gate.poisoned);
    return taken;
}

namespace {
void ReleaseThroughHolds(rhi::ma::AllocationPtr allocation, std::unique_ptr<RelocationRecord> record) noexcept;
}

void ReleasePoisoned(PoisonedRelease release) noexcept {
    ReleaseThroughHolds(std::move(release.allocation), std::move(release.record));
}

void ReleaseAllocation(rhi::ma::AllocationPtr allocation, std::unique_ptr<RelocationRecord> record) noexcept {
    if (allocation) GoneBackings::Process().Note(allocation->GetResource());
    auto& gate = Gate();
    if (allocation && record && record->MovedAway() && gate.poison.load(std::memory_order_acquire)) {
        try {
            std::scoped_lock lock(gate.parkedMutex);
            gate.poisoned.reserve(gate.poisoned.size() + 1);  // may throw; the push below then cannot
            gate.poisoned.push_back({std::move(record), std::move(allocation)});
            return;
        } catch (...) {
            // Out of memory for the list: freed below without the pattern.
        }
    }
    ReleaseThroughHolds(std::move(allocation), std::move(record));
}

namespace {
void ReleaseThroughHolds(rhi::ma::AllocationPtr allocation, std::unique_ptr<RelocationRecord> record) noexcept {
    auto& gate = Gate();
    // The two counters work like a two-flag lock. A free announces itself, then checks the holds. A hold counts itself, then
    // waits until no free is announced. So either the free sees the hold and parks, or the hold waits for the free to finish.
    gate.releasing.fetch_add(1, std::memory_order_seq_cst);
    if (gate.holds.load(std::memory_order_seq_cst) == 0) {
        // The allocation goes before its record, so the allocation never points at a freed record.
        allocation.Reset();
        record.reset();
        gate.releasing.fetch_sub(1, std::memory_order_seq_cst);
        return;
    }
    gate.releasing.fetch_sub(1, std::memory_order_seq_cst);
    try {
        std::scoped_lock lock(gate.parkedMutex);
        const uint64_t bytes = allocation ? allocation->GetSize() : 0;
        gate.parked.emplace_back(std::move(allocation), std::move(record));
        gate.parkedBytes += bytes;
    } catch (...) {
        // Out of memory for the list. Freeing now is the only choice left.
        allocation.Reset();
        record.reset();
    }
}

} // namespace

ReleaseHold::ReleaseHold() {
    auto& gate = Gate();
    gate.holds.fetch_add(1, std::memory_order_seq_cst);
    while (gate.releasing.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
}

ReleaseHold::~ReleaseHold() {
    auto& gate = Gate();
    std::vector<std::pair<rhi::ma::AllocationPtr, std::unique_ptr<RelocationRecord>>> parked;
    {
        // Under the list's lock, so a free that parks now lands in the list taken here or sees no hold.
        std::scoped_lock lock(gate.parkedMutex);
        if (gate.holds.fetch_sub(1, std::memory_order_seq_cst) != 1) return;
        parked.swap(gate.parked);
        gate.parkedBytes = 0;
    }
    for (auto& [allocation, record] : parked) {
        allocation.Reset();
        record.reset();
    }
}

ParkedReleases GetParkedReleases() noexcept {
    auto& gate = Gate();
    std::scoped_lock lock(gate.parkedMutex);
    return {gate.parked.size(), gate.parkedBytes};
}

} // namespace org::relocation

namespace org {

const char* VersionStateName(VersionState value) noexcept {
    switch (value) {
    case VersionState::Prepared: return "prepared";
    case VersionState::Current: return "current";
    case VersionState::Replica: return "replica";
    case VersionState::Revoked: return "revoked";
    case VersionState::Abandoned: return "abandoned";
    }
    return "unknown";
}

bool BackingVersion::Advance(VersionState next) const noexcept {
    auto state = m_state.load(std::memory_order_acquire);
    for (;;) {
        const bool follows = state == VersionState::Prepared ? next == VersionState::Current || next == VersionState::Abandoned
            : state == VersionState::Current && next == VersionState::Replica;
        if (!follows) return false;
        if (m_state.compare_exchange_weak(state, next, std::memory_order_acq_rel, std::memory_order_acquire)) break;
    }
    // After the state, so a check that read the new serial reads the new state too.
    if (next == VersionState::Abandoned) s_strictSerial.fetch_add(1, std::memory_order_acq_rel);
    if (next != VersionState::Current) {
        m_leftAt.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
        s_supersededSerial.fetch_add(1, std::memory_order_acq_rel);
    }
    return true;
}

double BackingVersion::LeftSeconds() const noexcept {
    const auto at = m_leftAt.load(std::memory_order_relaxed);
    if (!at) return 0;
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch() - std::chrono::steady_clock::duration(at)).count();
}

void BackingVersion::Join(std::shared_ptr<const CompatibilityGeneration> compatibility) const {
    if (m_compatibility.load(std::memory_order_relaxed) == compatibility.get()) return;
    const auto* joined = compatibility.get();
    m_held.push_back(std::move(compatibility));
    m_compatibility.store(joined, std::memory_order_release);
}

uint64_t BackingVersion::DeviceAddress() const noexcept {
    if (!allocation.bufferByteSize) return 0;
    return DeviceManager::GetInstance().GetDevice().GetBufferDeviceAddress({allocation.resource.GetHandle(), 0});
}

rhi::BufferViewRef BackingVersion::ViewRef(uint64_t byteOffset) const noexcept {
    if (!allocation.bufferByteSize) return {};
    return DeviceManager::GetInstance().GetDevice().GetBufferViewRef({allocation.resource.GetHandle(), byteOffset});
}

namespace {
std::unique_lock<std::recursive_mutex> LockBacking(BackingVersionOwner& owner) {
    auto* mutex = owner.BackingMutex();
    return mutex ? std::unique_lock(*mutex) : std::unique_lock<std::recursive_mutex>{};
}
} // namespace

std::shared_ptr<const BackingVersion> BackingVersionOwner::PublishedVersion(uint64_t generation) const {
    return m_publishedGeneration == generation ? m_publishedVersion.lock() : nullptr;
}

const std::shared_ptr<CompatibilityGeneration>& BackingVersionOwner::Compatibility() {
    if (!m_compatibility) m_compatibility = std::make_shared<CompatibilityGeneration>(1);
    return m_compatibility;
}

std::shared_ptr<const BackingVersion> BackingVersionOwner::MakeVersion(uint64_t generation, VersionState state) {
    auto snapshot = CaptureBackingAllocation(true);
    auto version = snapshot ? std::make_shared<const BackingVersion>(std::move(snapshot), state) : nullptr;
    if (version) version->Join(Compatibility());
    m_publishedGeneration = generation;
    m_publishedVersion = version;
    m_keptVersion = KeepsBackingVersion() ? version : nullptr;
    return version;
}

CapturedBacking BackingVersionOwner::CaptureBacking() {
    const auto backing = LockBacking(*this);
    const auto generation = GetBackingGeneration();
    std::scoped_lock lock(m_publicationMutex);
    CapturedBacking captured;
    captured.version = PublishedVersion(generation);
    if (!captured.version) captured.version = MakeVersion(generation, m_leftBehind ? VersionState::Replica : VersionState::Current);
    if (!captured.version) return {};
    auto views = CaptureBackingViews();
    auto& slots = captured.version->m_slots;
    if (views.slots && (slots.empty() || slots.back() != views.slots)) slots.push_back(std::move(views.slots));
    captured.views = std::move(views.views);
    return captured;
}

BackingVersionOwner::KnownVersion BackingVersionOwner::GetKnownVersion() {
    const auto backing = LockBacking(*this);
    const auto generation = GetBackingGeneration();
    std::scoped_lock lock(m_publicationMutex);
    KnownVersion known{.version = PublishedVersion(generation)};
    known.kept = known.version && m_keptVersion == known.version;
    return known;
}

void BackingVersionOwner::LeaveBacking() {
    std::shared_ptr<const BackingVersion> version, kept;  // freed without the lock
    std::scoped_lock lock(m_publicationMutex);
    kept = std::move(m_keptVersion);
    version = m_publishedVersion.lock();
    // Left twice before it took another one: what was bound is the first.
    if (!m_left || !m_left->captured)
        m_left = Left{.generation = version ? m_publishedGeneration : 0, .address = version ? version->DeviceAddress() : 0, .captured = static_cast<bool>(version)};
    if (version) version->Advance(VersionState::Replica);
    m_publishedVersion.reset();
    m_publishedGeneration = UINT64_MAX;
}

void BackingVersionOwner::TakeBacking(uint64_t resourceID, rhi::ResourceHandle buffer) {
    std::scoped_lock lock(m_publicationMutex);
    if (!m_left) return;
    const auto left = *std::exchange(m_left, std::nullopt);
    // Nobody can know the address of a buffer whose backing was never captured. A texture's native handle is also taken without a capture.
    if (buffer.valid() && !left.captured) return;
    const auto compatibility = Compatibility()->number;
    relocation::Service::Get().NoteReplaced({.resourceID = resourceID, .fromGeneration = left.generation, .toGeneration = GetBackingGeneration(),
        .fromCompatibility = compatibility, .toCompatibility = compatibility, .reason = relocation::Source::Replaced, .oldAddress = left.address,
        .newAddress = buffer.valid() ? DeviceManager::GetInstance().GetDevice().GetBufferDeviceAddress({buffer, 0}) : 0});
}

void BackingVersionOwner::MoveBackingVersion(uint64_t fromGeneration) {
    std::shared_ptr<const BackingVersion> left, kept;  // freed without the lock
    std::scoped_lock lock(m_publicationMutex);
    left = PublishedVersion(fromGeneration);
    kept = std::move(m_keptVersion);
    if (left) left->Advance(VersionState::Replica);
    m_publishedVersion.reset();
    m_publishedGeneration = UINT64_MAX;
}

void BackingVersionOwner::TakePlaceOf(BackingVersionOwner& from, bool strict) {
    std::shared_ptr<CompatibilityGeneration> left;
    {
        std::scoped_lock lock(from.m_publicationMutex);
        left = from.Compatibility();
        from.m_leftBehind = true;
        if (const auto version = from.m_publishedVersion.lock()) version->Advance(VersionState::Replica);
    }
    {
        std::scoped_lock lock(m_publicationMutex);
        m_compatibility = strict ? std::make_shared<CompatibilityGeneration>(left->number + 1) : left;
        // The generation first: whoever sees the version current sees what it is current in.
        if (const auto version = m_publishedVersion.lock()) {
            version->Join(m_compatibility);
            version->Advance(VersionState::Current);
        }
    }
    if (!strict) return;
    left->ended.store(true, std::memory_order_release);
    BackingVersion::s_strictSerial.fetch_add(1, std::memory_order_acq_rel);
    BackingVersion::s_supersededSerial.fetch_add(1, std::memory_order_acq_rel);
}

uint64_t BackingVersionOwner::CompatibilityNumber() {
    std::scoped_lock lock(m_publicationMutex);
    return Compatibility()->number;
}

void BackingVersionOwner::RenewBackingVersion() {
    std::shared_ptr<const BackingVersion> kept;  // freed without the lock
    std::scoped_lock lock(m_publicationMutex);
    const auto version = m_publishedVersion.lock();
    const bool ended = m_compatibility && m_compatibility->ended.load(std::memory_order_acquire);
    if (!m_leftBehind && !ended && (!version || version->State() == VersionState::Current)) return;
    // A destination its owner never published nor called off.
    if (version) version->Advance(VersionState::Abandoned);
    kept = std::move(m_keptVersion);
    m_publishedVersion.reset();
    m_publishedGeneration = UINT64_MAX;
    m_leftBehind = false;
    m_compatibility = std::make_shared<CompatibilityGeneration>(m_compatibility ? m_compatibility->number + 1 : 1);
}

bool BackingVersionOwner::PrepareBackingVersion() {
    if (!KeepsBackingVersion()) return false;
    const auto backing = LockBacking(*this);
    const auto generation = GetBackingGeneration();
    std::scoped_lock lock(m_publicationMutex);
    // A version that only this owner holds is bound nowhere. Only captures add holders, and they wait for this lock.
    if (const auto version = PublishedVersion(generation); version && (version->State() != VersionState::Current || version.use_count() != 2))
        return false;
    if (!MakeVersion(generation, VersionState::Prepared)) return false;
    // Recordings made from here on may bind it, and a recording is checked only once the serial has moved past it.
    BackingVersion::s_strictSerial.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

std::shared_ptr<const BackingVersion> CaptureBackingVersion(Resource& resource) {
    if (auto* dynamic = dynamic_cast<DynamicResource*>(&resource)) {
        const auto concrete = dynamic->GetResource();
        return concrete ? CaptureBackingVersion(*concrete) : nullptr;
    }
    auto* owner = dynamic_cast<BackingVersionOwner*>(&resource);
    return owner ? owner->CaptureBackingVersion() : nullptr;
}

void BackedResource::SetRelocationClass(relocation::Class value) {
    std::unique_lock<std::recursive_mutex> lock;
    if (auto* mutex = BackingMutex()) lock = std::unique_lock(*mutex);
    if (m_handedOut) return;
    m_relocationClass.store(static_cast<uint8_t>(value), std::memory_order_release);
    if (auto* record = relocation::RecordOf(RelocationAllocation())) record->SetClass(value);
    if (lock) lock.unlock();
    // A ReadOnly resource is a candidate for the stress switch. A resource not owned by a shared_ptr yet (still in its
    // constructor) is not registered.
    if (value == relocation::Class::ReadOnly)
        if (auto* resource = dynamic_cast<Resource*>(this))
            if (auto owned = resource->weak_from_this().lock()) relocation::Service::Get().NoteReadOnly(owned);
}

std::shared_ptr<const BackingVersion> BackedResource::PinBacking() {
    // The switch asks for the class and changes the backing under this mutex, so the version captured below is the one that stays.
    std::unique_lock<std::recursive_mutex> lock;
    if (auto* mutex = BackingMutex()) lock = std::unique_lock(*mutex);
    SetRelocationClass(relocation::Class::Pinned);
    m_handedOut = true;
    return CaptureBackingVersion();
}

relocation::RelocationRecord* BackedResource::CurrentRelocationRecord() noexcept {
    std::unique_lock<std::recursive_mutex> lock;
    if (auto* mutex = BackingMutex()) lock = std::unique_lock(*mutex);
    return relocation::RecordOf(RelocationAllocation());
}

void BackedResource::ApplyRelocationClass(uint64_t resourceID) noexcept {
    auto* record = relocation::RecordOf(RelocationAllocation());
    if (!record) return;
    record->SetResourceID(resourceID);
    if (const auto value = GetRelocationClass()) record->SetClass(*value);
    // The weak pointer is empty while the resource is still in its constructor. Its factory calls NoteRelocationOwner later.
    if (auto* resource = dynamic_cast<Resource*>(this)) {
        auto owner = resource->weak_from_this();
        if (!owner.expired()) record->SetOwner(std::move(owner));
    }
}

void BackedResource::NoteRelocationOwner() {
    std::unique_lock<std::recursive_mutex> lock;
    if (auto* mutex = BackingMutex()) lock = std::unique_lock(*mutex);
    auto* record = relocation::RecordOf(RelocationAllocation());
    if (!record) return;
    if (auto* resource = dynamic_cast<Resource*>(this)) record->SetOwner(resource->weak_from_this());
}

} // namespace org
