#include "Render/Runtime/StagedUploadBatch.h"

#include <algorithm>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <rhi_helpers.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeletionManager.h"
#include "Resources/Buffers/Buffer.h"

#include <algorithm>
#include <atomic>

namespace org::runtime {

std::shared_ptr<StagedUploadBatch> StagedUploadBatch::Create(size_t pageSize) {
    return std::shared_ptr<StagedUploadBatch>(new StagedUploadBatch(pageSize ? pageSize : size_t{4} << 20));
}

StagedUploadBatch::~StagedUploadBatch() {
    for (auto& page : m_pages)
        if (page.buffer && page.mapped) page.buffer->GetAPIResource().Unmap(0, page.capacity);
}

std::byte* StagedUploadBatch::Allocate(size_t size, size_t alignment, std::shared_ptr<Buffer>& outPage, size_t& outOffset) {
    const auto alignUp = [alignment](size_t value) { return (value + alignment - 1) / alignment * alignment; };
    while (m_current < m_pages.size() && alignUp(m_pages[m_current].used) + size > m_pages[m_current].capacity) ++m_current;
    if (m_current == m_pages.size()) {
        Page page;
        page.capacity = (std::max)(m_pageSize, size);
        page.buffer = Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Upload, page.capacity, false);
        page.buffer->SetName("org.staged-uploads");
        void* mapped = nullptr;
        page.buffer->GetAPIResource().Map(&mapped, 0, page.capacity);
        if (!mapped) throw std::runtime_error("Staged upload page could not be mapped");
        page.mapped = static_cast<std::byte*>(mapped);
        m_pages.push_back(std::move(page));
    }
    auto& page = m_pages[m_current];
    outOffset = alignUp(page.used);
    page.used = outOffset + size;
    outPage = page.buffer;
    return page.mapped + outOffset;
}

void StagedUploadBatch::HoldTarget(const UploadTarget& target) {
    if (target.kind == UploadTarget::Kind::PinnedShared) m_holds.emplace_back(target.pinned, relocation::HoldReason::Upload);
}

std::byte* StagedUploadBatch::Stage(UploadTarget target, size_t dstOffset, size_t size) {
    return Add(std::move(target), dstOffset, size, false);
}

std::byte* StagedUploadBatch::Add(UploadTarget target, size_t dstOffset, size_t size, bool owned) {
    if (!size) return nullptr;
    if (m_entries.empty() || m_entries.back().target != target) HoldTarget(target);
    // Copies want 16-byte aligned sources for every backend's fast path.
    const auto aligned = (size + 15) & ~size_t{15};
    std::shared_ptr<Buffer> pageBuffer;
    size_t offset = 0;
    std::byte* const staging = Allocate(aligned, 16, pageBuffer, offset);
    auto& page = m_pages[m_current];
    // Consecutive array or journal ranges are often staged one element at a time. Keep them as one copy when
    // both the source and the destination are contiguous. This greatly reduces command-recording work. It does
    // not change ordering, and it never merges across the alignment padding between non-aligned writes.
    if (!m_entries.empty()) {
        auto& previous = m_entries.back();
        if (previous.target == target && previous.page == page.buffer && previous.owned == owned &&
            previous.dstOffset + previous.size == dstOffset && previous.pageOffset + previous.size == offset) {
            previous.size += size;
        } else {
            m_entries.push_back({std::move(target), dstOffset, size, page.buffer, offset, owned});
        }
    } else {
        m_entries.push_back({std::move(target), dstOffset, size, page.buffer, offset, owned});
    }
    m_bytes += size;
    return staging;
}

bool StagedUploadBatch::StageTexture(UploadTarget target, rhi::Format format, uint32_t width, uint32_t height, uint32_t depthOrLayers,
    uint32_t mips, uint32_t arraySize, std::span<const rhi::helpers::SubresourceData> subresources) {
    if (subresources.empty()) return false;
    const rhi::Span<const rhi::helpers::SubresourceData> sources{subresources.data(), static_cast<uint32_t>(subresources.size())};
    const auto plan = rhi::helpers::PlanTextureUploadSubresources(format, width, height, depthOrLayers, mips, arraySize, sources);
    if (plan.totalSize == 0 || plan.footprints.empty()) return false;
    // Placed footprints start at 512-byte multiples (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT).
    TextureEntry entry;
    size_t offset = 0;
    std::byte* const staging = Allocate(static_cast<size_t>(plan.totalSize), 512, entry.page, offset);
    rhi::helpers::WriteTextureUploadSubresources(plan, sources, staging, 0);
    HoldTarget(target);
    entry.target = std::move(target);
    entry.mips = (std::max)(mips, 1u);
    entry.layers = (std::max)(arraySize, 1u);
    entry.copies.reserve(plan.footprints.size());
    for (const auto& footprint : plan.footprints)
        entry.copies.push_back({footprint.mip, footprint.arraySlice, footprint.zSlice,
            {offset + footprint.offset, footprint.rowPitch, footprint.width, footprint.height, footprint.depth}});
    m_textures.push_back(std::move(entry));
    m_bytes += static_cast<size_t>(plan.totalSize);
    return true;
}

std::byte* StagedUploadBatch::Stage(UploadTarget target, size_t dstOffset, const void* data, size_t size) {
    auto* staging = Stage(std::move(target), dstOffset, size);
    if (staging) std::memcpy(staging, data, size);
    return staging;
}

void StagedUploadBatch::StageOwned(UploadTarget target, size_t dstOffset, const void* data, size_t size, size_t paddedSize,
    std::shared_ptr<const StagedOwner> owner) {
    if (!size || paddedSize < size || !owner) throw std::invalid_argument("An owned upload needs bytes, an owner and a padded size not below its size");
    auto* staging = Add(std::move(target), dstOffset, paddedSize, true);
    std::memcpy(staging, data, size);
    std::memset(staging + size, 0, paddedSize - size);
    m_owners.push_back(std::move(owner));
    m_owned = true;
}

void StagedUploadBatch::ReleaseTargets() noexcept {
    m_holds.clear();
    if (!m_owned) return;
    RetireOwners(std::exchange(m_owners, {}));
    for (auto& entry : m_entries)
        if (entry.owned) entry.target = {};
    m_owned = false;
}

StagedOwners StagedUploadBatch::TakeOwners(std::span<const std::shared_ptr<StagedUploadBatch>> batches) {
    StagedOwners owners;
    for (const auto& batch : batches) {
        if (!batch || batch->m_owners.empty()) continue;
        if (owners.empty()) owners = std::exchange(batch->m_owners, {});
        else owners.insert(owners.end(), std::make_move_iterator(batch->m_owners.begin()), std::make_move_iterator(batch->m_owners.end()));
        batch->m_owners.clear();
    }
    return owners;
}

void StagedUploadBatch::RetireOwners(StagedOwners&& owners) {
    if (owners.empty()) return;
    struct Copies {
        StagedOwners owners;
        ~Copies() {
            for (const auto& owner : owners) owner->Copied();
        }
    };
    auto copies = std::make_shared<Copies>();
    copies->owners = std::move(owners);
    DeletionManager::GetInstance().MarkForRelease(std::move(copies));
}

namespace {
// Every batch's resets: the clock TrimIdle measures idleness by.
std::atomic<uint64_t> s_resets{0};
}

void StagedUploadBatch::ReleasePagesFrom(size_t kept) noexcept {
    for (size_t i = kept; i < m_pages.size(); ++i)
        if (m_pages[i].buffer && m_pages[i].mapped) m_pages[i].buffer->GetAPIResource().Unmap(0, m_pages[i].capacity);
    if (kept < m_pages.size()) m_pages.resize(kept);
}

void StagedUploadBatch::TrimIdle() noexcept {
    ForgetPayload();
    if (m_pages.empty() || s_resets.load(std::memory_order_relaxed) - m_lastReset < kIdleResets) return;
    ReleasePagesFrom(0);
    m_current = 0;
    for (auto& recent : m_recentPages) recent = 0;
}

void StagedUploadBatch::Reset() {
    // Pages fill in order, so the payload just over used the pages up to its last used one. One too small for a large entry is
    // passed over and stays empty.
    uint32_t filled = static_cast<uint32_t>(m_pages.size());
    while (filled > 0 && !m_pages[filled - 1].used) --filled;
    m_recentPages[m_recentAt] = filled;
    m_recentAt = (m_recentAt + 1) % kKeptPayloads;
    uint32_t kept = 0;
    for (const auto recent : m_recentPages) kept = (std::max)(kept, recent);
    ReleasePagesFrom(kept);
    m_lastReset = s_resets.fetch_add(1, std::memory_order_relaxed) + 1;
    for (auto& page : m_pages) page.used = 0;
    m_current = 0;
    ForgetPayload();
}

void StagedUploadBatch::ForgetPayload() noexcept {
    m_entries.clear();
    m_textures.clear();
    m_holds.clear();
    m_owners.clear();
    m_owned = false;
    m_bytes = 0;
}

bool StagedUploadBatch::AppendDestinations(std::span<const std::shared_ptr<StagedUploadBatch>> a_batches, std::vector<rhi::ResourceHandle>& a_out) {
    try {
        for (const auto& batch : a_batches) {
            if (!batch) continue;
            if (!batch->Textures().empty()) return false;
            for (const auto& entry : batch->Entries()) {
                if (entry.target.kind != UploadTarget::Kind::PinnedShared || !entry.target.pinned || !entry.page) return false;
                const auto target = entry.target.pinned->GetAPIResource().GetHandle();
                if (!target.valid()) return false;
                a_out.push_back(target);
            }
        }
    } catch (const std::exception&) {
        return false;  // a target without a backing
    }
    return true;
}

size_t StagedUploadBatch::RecordCopies(rhi::CommandList& a_list, std::span<const std::shared_ptr<StagedUploadBatch>> a_batches, std::string_view a_owner,
    const std::function<bool(rhi::ResourceHandle)>& a_include) {
    BT_ZONE_SCOPE("ORG.Upload.RecordCopies");
    size_t copies = 0;
    const auto release = [&] {
        if (a_include) return;
        for (const auto& batch : a_batches)
            if (batch) batch->ReleaseTargets();
    };
    // Copies in one list are unordered without a barrier. Batches can also overlap. For example, a producer's batch
    // that was never submitted can be followed by its replacement. The later write has to win. So for each backing,
    // track the ranges written since the last barrier, sorted and disjoint. An overlap records a barrier and starts
    // tracking again. The tracking is kept between calls (render thread), so a steady frame allocates nothing.
    struct Written {
        uint64_t key = 0;
        uint64_t size = UINT64_MAX;  // the target buffer's size, for the producer check below
        std::string_view name;
        uint64_t maxEnd = 0;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;  // begin, end
    };
    thread_local std::vector<Written> written;
    thread_local std::unordered_map<uint64_t, uint32_t> writtenIndex;
    uint32_t writtenUsed = 0;
    const auto clearWritten = [&] {
        for (uint32_t i = 0; i < writtenUsed; ++i) written[i].ranges.clear(), written[i].maxEnd = 0;
    };
    // Back-to-back copies into one target from one page, both contiguous, are recorded as one.
    struct Pending {
        rhi::ResourceHandle target, page;
        uint64_t dstOffset = 0, srcOffset = 0, size = 0;
    } pending;
    const auto flushPending = [&] {
        if (!pending.size) return;
        a_list.CopyBufferRegion(pending.target, pending.dstOffset, pending.page, pending.srcOffset, pending.size);
        pending.size = 0;
    };
    const auto ordered = [&] {
        flushPending();
        const auto full = rhi::FullMemoryBarrier();
        rhi::BarrierBatch barriers{};
        barriers.globals = {&full, 1u};
        a_list.Barriers(barriers);
        clearWritten();
    };
    writtenIndex.clear();
    uint32_t last = UINT32_MAX;  // the slot of the last copy's target
    for (const auto& batch : a_batches) {
        if (!batch) continue;
        for (const auto& entry : batch->Entries()) {
            if (entry.target.kind != UploadTarget::Kind::PinnedShared || !entry.target.pinned || !entry.page)
                throw std::logic_error("Recorded staged uploads need pointer targets");
            const auto target = entry.target.pinned->GetAPIResource().GetHandle();
            if (a_include && !a_include(target)) continue;
            const uint64_t begin = entry.dstOffset, end = entry.dstOffset + entry.size;
            const uint64_t key = (uint64_t{target.generation} << 32) | target.index;
            if (last == UINT32_MAX || written[last].key != key) {
                const auto [found, added] = writtenIndex.try_emplace(key, writtenUsed);
                if (added) {
                    if (written.size() == writtenUsed) written.emplace_back();
                    auto& slot = written[writtenUsed++];
                    slot.key = key;
                    slot.maxEnd = 0;
                    slot.ranges.clear();
                    slot.size = UINT64_MAX;
                    slot.name = {};
                    if (const auto* buffer = dynamic_cast<const Buffer*>(entry.target.pinned.get())) {
                        slot.size = buffer->GetSize();
                        slot.name = buffer->GetName();
                    }
                }
                last = found->second;
            }
            auto& slot = written[last];
            if (begin >= slot.maxEnd) {
                // Past everything written: the common case, appended in order.
                slot.ranges.emplace_back(begin, end);
            } else {
                auto after = std::upper_bound(slot.ranges.begin(), slot.ranges.end(), begin,
                    [](uint64_t value, const std::pair<uint64_t, uint64_t>& range) { return value < range.first; });
                const bool overlaps = (after != slot.ranges.end() && after->first < end) || (after != slot.ranges.begin() && std::prev(after)->second > begin);
                if (overlaps) {
                    ordered();
                    slot.ranges.emplace_back(begin, end);
                } else {
                    slot.ranges.insert(after, {begin, end});
                }
            }
            slot.maxEnd = (std::max)(slot.maxEnd, end);
            // A copy past the end of the target's current backing is a bug in the producer, which staged it against another
            // size. The RHI rejects it and the submission fails. So report it here, where the target's name is known.
            if (end > slot.size)
                spdlog::error("{}: staged upload of {} bytes at {} into '{}' is past its {} bytes", a_owner, entry.size, entry.dstOffset, slot.name, slot.size);
            const auto page = entry.page->GetAPIResource().GetHandle();
            if (pending.size && pending.target.index == target.index && pending.target.generation == target.generation
                && pending.page.index == page.index && pending.page.generation == page.generation && pending.dstOffset + pending.size == begin
                && pending.srcOffset + pending.size == entry.pageOffset) {
                pending.size += entry.size;
            } else {
                flushPending();
                pending = {target, page, begin, entry.pageOffset, entry.size};
            }
            ++copies;
        }
    }
    flushPending();
    // Fresh textures: Undefined to CopyDest once each, every copy in order, then Common. A subresource written again is
    // ordered behind its earlier write.
    std::vector<rhi::TextureBarrier> toCopy, toCommon;
    std::unordered_map<uint64_t, size_t> seen;
    for (const auto& batch : a_batches) {
        if (!batch) continue;
        for (const auto& entry : batch->Textures()) {
            if (entry.target.kind != UploadTarget::Kind::PinnedShared || !entry.target.pinned || !entry.page)
                throw std::logic_error("Recorded staged uploads need pointer targets");
            if (a_include) throw std::logic_error("Staged texture uploads cannot be split between lists");
            const auto texture = entry.target.pinned->GetAPIResource().GetHandle();
            const uint64_t key = (uint64_t{texture.generation} << 32) | texture.index;
            if (seen.contains(key)) continue;
            seen.emplace(key, toCopy.size());
            rhi::TextureBarrier barrier{};
            barrier.texture = texture;
            barrier.range = {0, entry.mips, 0, entry.layers};
            barrier.beforeSync = rhi::ResourceSyncState::None;
            barrier.afterSync = rhi::ResourceSyncState::Copy;
            barrier.beforeAccess = rhi::ResourceAccessType::None;
            barrier.afterAccess = rhi::ResourceAccessType::CopyDest;
            barrier.beforeLayout = rhi::ResourceLayout::Undefined;
            barrier.afterLayout = rhi::ResourceLayout::CopyDest;
            barrier.discard = true;
            toCopy.push_back(barrier);
            barrier.beforeSync = rhi::ResourceSyncState::Copy;
            barrier.afterSync = rhi::ResourceSyncState::All;
            barrier.beforeAccess = rhi::ResourceAccessType::CopyDest;
            barrier.afterAccess = rhi::ResourceAccessType::Common;
            barrier.beforeLayout = rhi::ResourceLayout::CopyDest;
            barrier.afterLayout = rhi::ResourceLayout::Common;
            barrier.discard = false;
            toCommon.push_back(barrier);
        }
    }
    if (toCopy.empty()) {
        release();
        return copies;
    }
    a_list.Barriers({.textures = {toCopy.data(), static_cast<uint32_t>(toCopy.size())}});
    std::unordered_set<uint64_t> textureCells;
    for (const auto& batch : a_batches) {
        if (!batch) continue;
        for (const auto& entry : batch->Textures()) {
            const auto texture = entry.target.pinned->GetAPIResource().GetHandle();
            const auto page = entry.page->GetAPIResource().GetHandle();
            for (const auto& copy : entry.copies) {
                const uint64_t cell = ((uint64_t{texture.index} * 4099 + copy.mip) * 8191 + copy.slice) * 8209 + copy.z;
                if (!textureCells.insert(cell).second) {
                    const auto full = rhi::FullMemoryBarrier();
                    a_list.Barriers({.globals = {&full, 1u}});
                    textureCells.clear();
                    textureCells.insert(cell);
                }
                rhi::BufferTextureCopyFootprint region{};
                region.texture = texture;
                region.buffer = page;
                region.mip = copy.mip;
                region.arraySlice = copy.slice;
                region.z = copy.z;
                region.footprint = copy.footprint;
                a_list.CopyBufferToTexture(region);
                ++copies;
            }
        }
    }
    a_list.Barriers({.textures = {toCommon.data(), static_cast<uint32_t>(toCommon.size())}});
    release();
    return copies;
}

} // namespace org::runtime
