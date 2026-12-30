#include <rhi_interop_vulkan.h>
#include "OpenRenderGraph/Switches.h"

#include "Resources/RangePool.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <utility>

#include <rhi_feature_info.h>
#include <spdlog/spdlog.h>

#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Render/Runtime/IUploadService.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/RangePoolCore.h"

namespace org {

namespace {

std::atomic<RangePool*> g_active{nullptr};

bool EnvironmentSwitch(const char* name) {
    return ::org::runtime::SwitchOn(name);
}

// What fits into one buffer, one allocation and one view of the whole buffer.
uint64_t DeviceLimit(rhi::Device device) {
    uint64_t limit = UINT32_MAX;
#if BASICRHI_ENABLE_VULKAN
    if (const auto physical = rhi::vulkan::get_physical_device(device)) {
        VkPhysicalDeviceMaintenance4Properties buffers{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
        VkPhysicalDeviceMaintenance3Properties memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, &buffers};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &memory};
        vkGetPhysicalDeviceProperties2(physical, &properties);
        limit = (std::min)({limit, uint64_t{properties.properties.limits.maxStorageBufferRange}, uint64_t{memory.maxMemoryAllocationSize},
            uint64_t{buffers.maxBufferSize}});
    } else
#endif
    {
        // What D3D12 promises: 128 MB, or a quarter of the video memory up to 2 GB.
        AdapterFeatureInfo adapter{};
        if (device.QueryFeatureInfo(&adapter.header) != rhi::Result::Ok) adapter.dedicatedVideoMemory = 0;
        limit = std::clamp<uint64_t>(adapter.dedicatedVideoMemory / 4, 128ull << 20, 2ull << 30);
    }
    return limit & ~uint64_t{3};
}

// The last holder let go: the range waits for the GPU.
struct EndLease {
    void operator()(const Range* range) const noexcept {
        DeletionManager::GetInstance().MarkForRelease(std::shared_ptr<const Range>(range, &ranges::Core::Free));
    }
};

} // namespace

// ---- ranges and objects ----

Range::~Range() = default;

void Range::HandOut() const noexcept {
    if (m_handedOut.exchange(true, std::memory_order_acq_rel) || !m_page) return;
    m_core->PageOf(*this).handedOut.fetch_add(1, std::memory_order_relaxed);
}

static uint64_t NewContents() noexcept {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

RangeItem::RangeItem(std::shared_ptr<const Range> range, uint64_t bytes, const char* kind)
    : m_current(std::move(range)), m_bytes(bytes), m_contents(NewContents()), m_kind(kind) {
    ranges::Core::Enter(*Current());
}

RangeItem::~RangeItem() { ranges::Core::Leave(*Current()); }

std::shared_ptr<const Range> RangeItem::HandOut() noexcept {
    const ranges::Door door(*this);
    auto range = Current();
    range->HandOut();
    return range;
}

// ---- the core ----

namespace ranges {

Core::Core(RangePool::Desc a_desc, const SizeRule& rule)
    : desc(std::move(a_desc)), checked(desc.check.value_or(EnvironmentSwitch("ORG_RELOCATION_OVERLAP_CHECK"))),
      poisoned(desc.poison.value_or(EnvironmentSwitch("ORG_RELOCATION_POISON"))), table(host, rule),
      device(DeviceManager::GetInstance().GetDevice()), deleter(runtime::Deleter::Shared()), extras(std::make_unique<Extra[]>(Table::kEntries)) {}

Core::~Core() {
    for (auto* note = rewritten.load(std::memory_order_acquire); note;) delete std::exchange(note, note->next);
}

Rewrite::Rewrite(std::shared_ptr<RangeItem> item) : m_item(std::move(item)), m_note(std::make_unique<Rewritten>()) {
    const Door door(*m_item);
    ++m_item->m_writes;
    ++m_item->m_writing;
    range = m_item->Current();
    if (range->m_origin) range->m_origin->written.store(true, std::memory_order_relaxed);
}

Rewrite::~Rewrite() {
    {
        const Door door(*m_item);
        --m_item->m_writing;
    }
    // Before the note, so that who reads it finds the new number.
    m_note->contents = m_item->m_contents.exchange(NewContents(), std::memory_order_acq_rel);
    range->m_core->NoteRewritten(std::move(m_note));
}

PageHost::Storage PageHost::MakeStorage(uint32_t index) {
    const int64_t start = Now();
    Storage storage;
    storage.buffer = Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, core.desc.pageBytes);
    // In the pinned buffers' pool: a page made or dropped is a placement in a block, not a driver allocation or free, and no
    // shared block holds a page the mover can't move. Pinned: every range has the page's address.
    storage.buffer->SetMemoryGroup(MemoryGroup::PinnedBuffers);
    storage.buffer->SetRelocationClass(relocation::Class::Pinned);
    storage.buffer->SetName(std::format("{} page {}", core.desc.name, index));
    storage.buffer->Materialize();
    storage.buffer->NoteRelocationOwner();
    const auto handle = storage.buffer->GetAPIResource().GetHandle();
    storage.ref = core.device.GetBufferViewRef({handle, 0});
    storage.address = core.device.GetBufferDeviceAddress({handle, 0});
    if (!storage.ref) throw std::runtime_error(std::format("{}: a page has no buffer view ref", core.desc.name));
    storage.core = core.shared_from_this();
    core.pageCount.fetch_add(1, std::memory_order_relaxed);
    core.pagesMade.fetch_add(1, std::memory_order_relaxed);
    if (!Core::OnWorker()) {
        core.pagesMadeInline.fetch_add(1, std::memory_order_relaxed);
        const int64_t took = Now() - start;
        auto slowest = core.slowestInline.load(std::memory_order_relaxed);
        while (slowest < took && !core.slowestInline.compare_exchange_weak(slowest, took, std::memory_order_relaxed)) {
        }
    }
    return storage;
}

void PageHost::ReserveWanted() noexcept { core.Wake(); }

void PageHost::DropStorage(Storage storage) {
    core.pageCount.fetch_sub(1, std::memory_order_relaxed);
    // An empty page is not kept for the next one: its buffer marks its memory for deletion when `storage` goes, which frees its
    // PinnedBuffers block. The core may go with `keep`, and this host in it.
    const auto keep = std::move(storage.core);
    storage = {};
}

void PageHost::DropNotes(Note* notes) {
    struct List {
        Note* first;
        explicit List(Note* a_first) : first(a_first) {}
        ~List() {
            while (first) delete std::exchange(first, first->next);
        }
    };
    core.deleter->Post(std::make_shared<List>(notes), "a range page's list");
}

void PageHost::Fault(const char* what) noexcept {
    core.misses.fetch_add(1, std::memory_order_relaxed);
    spdlog::error("{}: {}", core.desc.name, what);
}

std::shared_ptr<const Range> Core::Allocate(uint64_t bytes, const char* kind) {
    const auto choice = table.Rule().Choose(bytes);
    if (choice.where == SizeRule::Where::Refused)
        throw std::length_error(std::format("{}: {} bytes ({}) can't be stored, only 1 to {}", desc.name, bytes, kind, table.Rule().largest));
    return choice.where == SizeRule::Where::Page ? AllocateInPage(choice.bytes, kind) : AllocateOwn(choice.bytes, kind);
}

std::shared_ptr<const Range> Core::AllocateInPage(uint64_t bytes, const char* kind) {
    std::unique_ptr<Range> range(new Range());
    const auto place = table.Append(bytes);
    const auto& storage = place.page->storage;
    range->m_buffer = storage.buffer;
    range->m_offset = place.offset;
    range->m_size = bytes;
    range->m_ref = {storage.ref.viewSlot, static_cast<uint32_t>(storage.ref.byteOffset + place.offset)};
    range->m_address = storage.address + place.offset;
    range->m_core = this;
    range->m_page = place.page;
    range->m_kind = kind;
    if (checked) CheckNew(*range);
    return {range.release(), EndLease{}};
}

std::shared_ptr<const Range> Core::AllocateOwn(uint64_t bytes, const char* kind) {
    if (closed.load(std::memory_order_acquire)) throw std::logic_error(std::format("{}: the pool is closed", desc.name));
    std::unique_ptr<Range> range(new Range());
    auto buffer = Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, bytes);
    // Pinned, so in the pinned buffers' pool, with the pages (a buffer over its block size takes the shared blocks).
    buffer->SetMemoryGroup(MemoryGroup::PinnedBuffers);
    buffer->SetRelocationClass(relocation::Class::Pinned);
    buffer->SetName(std::format("{} {}", desc.name, kind));
    buffer->Materialize();
    buffer->NoteRelocationOwner();
    const auto handle = buffer->GetAPIResource().GetHandle();
    range->m_ref = device.GetBufferViewRef({handle, 0});
    range->m_address = device.GetBufferDeviceAddress({handle, 0});
    if (!range->m_ref) throw std::runtime_error(std::format("{}: a buffer of {} bytes has no buffer view ref", desc.name, bytes));
    range->m_buffer = std::move(buffer);
    range->m_size = bytes;
    range->m_core = this;
    range->m_keep = shared_from_this();
    range->m_kind = kind;
    ownBuffers.fetch_add(1, std::memory_order_relaxed);
    ownBytes.fetch_add(bytes, std::memory_order_relaxed);
    if (checked) CheckNew(*range);
    return {range.release(), EndLease{}};
}

void Core::Free(const Range* range) noexcept {
    auto& core = *range->m_core;
    if (core.poisoned && range->m_page) {
        std::scoped_lock lock(core.poisonMutex);
        if (!core.closed.load(std::memory_order_acquire)) {
            core.toPoison.push_back(range);
            return;
        }
    }
    Release(range);
}

void Core::Release(const Range* range) noexcept {
    auto& core = *range->m_core;
    if (core.checked) core.CheckGone(*range);
    if (!range->m_page) {
        core.ownBuffers.fetch_sub(1, std::memory_order_relaxed);
        core.ownBytes.fetch_sub(range->m_size, std::memory_order_relaxed);
        delete range;
        return;
    }
    auto& page = core.PageOf(*range);
    const uint64_t bytes = range->m_size;
    if (range->HandedOut()) page.handedOut.fetch_sub(1, std::memory_order_relaxed);
    delete range;
    core.table.Release(page, bytes);
}

void Core::Enter(const Range& range) noexcept {
    range.m_current.store(true, std::memory_order_relaxed);
    if (range.m_page) range.m_core->ExtraOf(range).listed.fetch_add(range.m_size, std::memory_order_relaxed);
}

void Core::Leave(const Range& range) noexcept {
    range.m_current.store(false, std::memory_order_relaxed);
    if (range.m_page) range.m_core->ExtraOf(range).listed.fetch_sub(range.m_size, std::memory_order_relaxed);
}

// ---- checks ----

void Core::Miss(const char* what, const Range& range) noexcept {
    misses.fetch_add(1, std::memory_order_relaxed);
    spdlog::error("{}: {} (page {}, offset {}, {} bytes, {})", desc.name, what, range.m_page ? static_cast<int>(table.IndexOf(PageOf(range))) : -1,
        range.m_offset, range.m_size, range.m_kind);
}

// Where a range stands in the list of live ones: a buffer of its own goes by its address.
static std::pair<uint32_t, uint64_t> KeyOf(const Table& table, const Table::Page* page, const Range& range) {
    return page ? std::pair{table.IndexOf(*page), range.Offset()} : std::pair{UINT32_MAX, range.Address()};
}

void Core::CheckNew(const Range& range) {
    const auto [page, at] = KeyOf(table, static_cast<const Table::Page*>(range.m_page), range);
    std::scoped_lock lock(live.mutex);
    auto& ranges = live.pages[page];
    const auto after = ranges.lower_bound(at);
    if (after != ranges.end() && after->first < at + range.m_size) Miss("a new range overlaps the one after it", range);
    if (after != ranges.begin() && std::prev(after)->first + std::prev(after)->second->m_size > at) Miss("a new range overlaps the one before it", range);
    if (range.m_page && at + range.m_size > desc.pageBytes) Miss("a new range ends past its page", range);
    ranges.insert_or_assign(at, &range);
}

void Core::CheckGone(const Range& range) {
    const auto [page, at] = KeyOf(table, static_cast<const Table::Page*>(range.m_page), range);
    std::scoped_lock lock(live.mutex);
    auto& ranges = live.pages[page];
    if (const auto found = ranges.find(at); found != ranges.end() && found->second == &range) ranges.erase(found);
    else Miss("a range goes that wasn't known", range);
}

void Core::CheckCopy(const Range& from, const Range& to) {
    const auto known = [&](const Range& range) {
        const auto [page, at] = KeyOf(table, static_cast<const Table::Page*>(range.m_page), range);
        const auto ranges = live.pages.find(page);
        if (ranges == live.pages.end()) return false;
        const auto found = ranges->second.find(at);
        return found != ranges->second.end() && found->second == &range;
    };
    std::scoped_lock lock(live.mutex);
    if (!known(from)) Miss("a move reads a range that isn't live", from);
    if (!known(to)) Miss("a move writes a range that isn't live", to);
    if (!from.Settled()) Miss("a move reads a range whose upload isn't done", from);
    if (to.Settled()) Miss("a move writes a range that is in use", to);
    if (from.m_size != to.m_size || from.m_page == to.m_page) Miss("a move doesn't fit", from);
}

} // namespace ranges

// ---- the pool ----

RangePool::RangePool(std::shared_ptr<ranges::Core> core) : m_core(std::move(core)) {}

std::shared_ptr<RangePool> RangePool::Create(Desc desc) {
    ranges::SizeRule rule;
    // Offsets have 32 bits, and every range starts at a multiple of 64.
    if (!desc.pageBytes || desc.pageBytes % ranges::SizeRule::kAlignment || desc.pageBytes > (1ull << 31))
        throw std::invalid_argument(std::format("{}: a page can't have {} bytes", desc.name, desc.pageBytes));
    rule.pageBytes = desc.pageBytes;
    rule.largestInPage = (std::min)(desc.largestInPage, desc.pageBytes) & ~(ranges::SizeRule::kAlignment - 1);
    const uint64_t limit = DeviceLimit(DeviceManager::GetInstance().GetDevice());
    rule.largest = (std::min)(desc.largest.value_or(limit), limit);
    auto core = std::make_shared<ranges::Core>(std::move(desc), rule);
    std::shared_ptr<RangePool> pool(new RangePool(core));
    RangePool* none = nullptr;
    if (!g_active.compare_exchange_strong(none, pool.get(), std::memory_order_acq_rel)) throw std::logic_error("There is a range pool already");
    if (rule.largestInPage) core->worker = std::jthread([raw = core.get()](std::stop_token stop) { raw->Work(stop); });
    return pool;
}

RangePool::~RangePool() { Close(); }

void RangePool::Close() noexcept {
    RangePool* self = this;
    g_active.compare_exchange_strong(self, nullptr, std::memory_order_acq_rel);
    m_core->Close();
}


RangePool* RangePool::Active() noexcept { return g_active.load(std::memory_order_acquire); }

std::shared_ptr<const Range> RangePool::Allocate(uint64_t bytes, const char* kind) { return m_core->Allocate(bytes, kind); }

std::shared_ptr<RangeItem> RangePool::MakeItem(std::shared_ptr<const Range> range, uint64_t bytes, const char* kind) {
    if (!range || range->m_core != m_core.get() || bytes > range->m_size) throw std::invalid_argument("An object needs a range of this pool that takes it");
    std::unique_ptr<ranges::PageHost::Note> note;
    if (range->m_page) note = std::make_unique<ranges::PageHost::Note>();
    const auto* const raw = range.get();
    std::shared_ptr<RangeItem> item(new RangeItem(std::move(range), bytes, kind));
    if (note) {
        note->item = item;
        m_core->table.AddNote(m_core->PageOf(*raw), note.release());
    }
    return item;
}

std::shared_ptr<RangeItem> RangePool::Create(const void* data, uint64_t bytes, const char* kind, runtime::IUploadService& uploads,
    std::shared_ptr<const void> note) {
    auto range = Allocate(bytes, kind);
    if (note) range->m_origin = std::make_shared<RangeOrigin>(std::move(note));
    uploads.UploadOwned(data, bytes, range->Size(), runtime::UploadTarget::FromShared(range->Resource()), range->Offset(), range);
    return MakeItem(std::move(range), bytes, kind);
}

void RangePool::Write(const std::shared_ptr<RangeItem>& item, uint64_t offset, const void* data, uint64_t bytes, runtime::IUploadService& uploads) {
    if (!item || !data || !bytes || offset > item->Bytes() || bytes > item->Bytes() - offset)
        throw std::invalid_argument("A write needs bytes that lie in the object");
    const auto write = std::make_shared<ranges::Rewrite>(item);
    const auto& range = *write->range;
    uploads.UploadOwned(data, bytes, bytes, runtime::UploadTarget::FromShared(range.Resource()), range.Offset() + offset, write);
}

uint64_t RangePool::Largest() const noexcept { return m_core->table.Rule().largest; }
size_t RangePool::Commit(const relocation::CommitContext& context) { return m_core->Commit(context); }

RangePool::BatchState RangePool::GetBatchState() const noexcept {
    if (!m_core->busy.load(std::memory_order_acquire)) return BatchState::None;
    switch (m_core->batch->state.load(std::memory_order_acquire)) {
    case ranges::Batch::State::Ready: return BatchState::Ready;
    case ranges::Batch::State::Queued: return BatchState::Queued;
    case ranges::Batch::State::Submitted: return BatchState::Submitted;
    default: return BatchState::Failed;
    }
}

void RangePool::SetPaused(bool paused) noexcept { m_core->paused.store(paused, std::memory_order_release); }
uint64_t RangePool::MovesEnd() const noexcept { return m_core->eventsEnd.load(std::memory_order_acquire); }
uint64_t RangePool::PageBytes() const noexcept { return m_core->pageCount.load(std::memory_order_relaxed) * m_core->desc.pageBytes; }
uint64_t RangePool::Misses() const noexcept { return m_core->misses.load(std::memory_order_relaxed); }

bool RangePool::ReadMoves(uint64_t& cursor, const std::function<void(const RangeMoves&)>& each) const {
    const uint64_t end = MovesEnd();
    constexpr uint64_t kKept = ranges::Core::kKeptMoves;
    bool complete = end - cursor <= kKept;
    for (uint64_t next = complete ? cursor : end - kKept; next < end; ++next) {
        const auto moves = m_core->events[next % kKept].load(std::memory_order_acquire);
        if (moves && moves->sequence == next) each(*moves);
        else complete = false;  // overwritten meanwhile
    }
    cursor = end;
    return complete;
}

std::optional<RangePool::Found> RangePool::Find(rhi::BufferViewRef ref) const {
    auto& core = *m_core;
    for (uint32_t index = 0; index < ranges::Table::kEntries; ++index) {
        auto& page = core.table.Pages()[index];
        if (!core.table.TryRef(page)) continue;
        std::optional<Found> found;
        if (page.storage.ref.viewSlot == ref.viewSlot)
            for (auto* note = page.notes.load(std::memory_order_acquire); note && !found; note = note->next) {
                const auto item = note->item.lock();
                if (!item) continue;
                const auto range = item->Current();
                if (range->Contains(ref, 1)) found = Found{item->Kind(), item->Bytes(), item->Contents(), range->Offset(), index};
            }
        core.table.Unref(page);
        if (found) return found;
    }
    return {};
}

RangePool::Report RangePool::MakeReport() const {
    auto& core = *m_core;
    const int64_t now = ranges::Now();
    const auto since = [now](int64_t then) { return then ? ranges::Milliseconds(now - then) / 1000 : 0.0; };
    Report report;
    report.name = core.desc.name;
    report.pageBytes = core.desc.pageBytes;
    report.ownBuffers = core.ownBuffers.load(std::memory_order_relaxed);
    report.ownBytes = core.ownBytes.load(std::memory_order_relaxed);
    report.batches = core.batches.load(std::memory_order_relaxed);
    report.moved = core.moved.load(std::memory_order_relaxed);
    report.movedBytes = core.movedBytes.load(std::memory_order_relaxed);
    report.failedBatches = core.failedBatches.load(std::memory_order_relaxed);
    report.misses = Misses();
    report.pagesMade = core.pagesMade.load(std::memory_order_relaxed);
    report.pagesMadeInline = core.pagesMadeInline.load(std::memory_order_relaxed);
    report.slowestInlineMilliseconds = ranges::Milliseconds(core.slowestInline.load(std::memory_order_relaxed));
    for (uint32_t index = 0; index < ranges::Table::kEntries; ++index) {
        const auto& entry = core.table.Pages()[index];
        if (!entry.refs.load(std::memory_order_acquire)) continue;
        Page page;
        page.index = index;
        page.state = core.table.IsOpen(entry) ? Page::State::Open : core.table.IsReserve(entry) ? Page::State::Reserve : Page::State::Full;
        page.end = (std::min)(entry.cursor.load(std::memory_order_relaxed), report.pageBytes);
        page.live = entry.live.load(std::memory_order_relaxed);
        page.listed = core.extras[index].listed.load(std::memory_order_relaxed);
        page.handedOut = entry.handedOut.load(std::memory_order_relaxed);
        if (page.live > page.listed) page.leftSeconds = since(core.extras[index].leftAt.load(std::memory_order_relaxed));
        report.pages.push_back(page);
    }
    if (!core.checked) return report;
    std::scoped_lock lock(core.live.mutex);
    std::map<std::string_view, KindBytes> kinds;
    for (const auto& [page, ranges] : core.live.pages)
        for (const auto& [at, range] : ranges) {
            auto& kind = kinds[range->m_kind];
            kind.kind = range->m_kind;
            ++kind.ranges;
            kind.bytes += range->m_size;
            if (!range->m_current.load(std::memory_order_relaxed))
                report.left.push_back({page, range->m_offset, range->m_size, range->m_kind, since(range->m_leftAt.load(std::memory_order_relaxed)),
                    range->HandedOut()});
        }
    for (const auto& [name, kind] : kinds) report.kinds.push_back(kind);
    return report;
}

std::vector<std::string> RangePool::Report::Lines() const {
    const auto mb = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
    uint64_t live = 0, listed = 0;
    for (const auto& page : pages) live += page.live, listed += page.listed;
    std::vector<std::string> lines;
    lines.push_back(std::format("{}: {} pages, {:.1f} MB, {:.1f} MB of ranges in them, {:.1f} MB of it current; {} own buffers, {:.1f} MB", name,
        pages.size(), mb(pages.size() * pageBytes), mb(live), mb(listed), ownBuffers, mb(ownBytes)));
    lines.push_back(std::format("  {} batches moved {} ranges, {:.1f} MB; {} batches failed", batches, moved, mb(movedBytes), failedBatches));
    lines.push_back(std::format("  {} pages made, {} of them by a thread that needed room ({:.2f} ms at most)", pagesMade, pagesMadeInline,
        slowestInlineMilliseconds));
    if (misses) lines.push_back(std::format("  {} FAULTS found by the checks, see the log", misses));
    for (const auto& kind : kinds) lines.push_back(std::format("  {}: {} ranges, {:.1f} MB", kind.kind, kind.ranges, mb(kind.bytes)));
    for (const auto& page : pages) {
        const char* state = page.state == Page::State::Open ? "open" : page.state == Page::State::Reserve ? "reserve" : "full";
        auto line = std::format("  page {} ({}): {:.2f} MB current of {:.2f} MB", page.index, state, mb(page.listed), mb(page.end));
        if (page.live > page.listed) line += std::format(", {:.2f} MB left behind, the last move {:.1f} s ago", mb(page.live - page.listed), page.leftSeconds);
        if (page.handedOut) line += std::format(", {} ranges handed out", page.handedOut);
        lines.push_back(std::move(line));
    }
    for (const auto& range : left)
        lines.push_back(std::format("  left behind: page {} at {}, {} bytes, {}, for {:.1f} s{}", range.page, range.offset, range.size, range.kind,
            range.seconds, range.handedOut ? ", handed out" : ""));
    return lines;
}

} // namespace org
