#include <algorithm>
#include <stdexcept>
#include <utility>

#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "Managers/Singletons/DeletionManager.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/QueuePoints.h"
#include "Resources/RangePoolCore.h"
#include "Resources/Relocation.h"
#include "Render/Capture/Journal.h"

// Empties pages that have many holes. A worker chooses the pages and prepares one batch of moves at a time. The host's frame boundary
// queues the batch, the thread that submits records the copies, and a later boundary switches the objects to their new ranges.
// - Nobody waits for anybody. Copies only read ranges nobody writes any more, and write ranges nobody knows yet.
// - An object is switched only after its copy was submitted and every queue was told to wait for it.
// - An object that was written or handed out since its move was chosen isn't switched: the copy may miss the write.
namespace org::ranges {

namespace {

constexpr auto kIdle = std::chrono::milliseconds(10);
constexpr auto kAfterFailure = std::chrono::seconds(1);
constexpr uint64_t kPatternBytes = 2ull << 20;
thread_local bool t_worker = false;

// Poisoned ranges whose time is over.
struct Gone {
    std::vector<const Range*> ranges;
    ~Gone() {
        for (const auto* range : ranges) Core::Release(range);
    }
};

void LetGo(std::vector<const Range*>&& ranges) {
    if (ranges.empty()) return;
    auto gone = std::make_shared<Gone>();
    gone->ranges = std::move(ranges);
    DeletionManager::GetInstance().MarkForRelease(std::move(gone));
}

} // namespace

std::vector<uint32_t> PagesToEmpty(std::span<const PageLoad> pages, const CompactionRule& rule) {
    uint64_t listed = 0, holes = 0;
    std::vector<const PageLoad*> candidates;
    for (const auto& page : pages) {
        listed += page.listed;
        if (!page.full) holes += rule.pageBytes - page.listed;
        if (!page.full || page.blocked || !page.listed || (page.listed >= rule.pageBytes && !rule.always)) continue;
        holes += rule.pageBytes - page.listed;
        candidates.push_back(&page);
    }
    const uint64_t allowed = listed / 100 * rule.holesPercent + rule.holesSlackBytes;
    std::ranges::sort(candidates, {}, [](const PageLoad* page) { return page->listed; });
    std::vector<uint32_t> chosen;
    for (const auto* page : candidates) {
        if (holes <= allowed && !rule.always) break;
        holes -= rule.pageBytes - page->listed;
        chosen.push_back(page->index);
    }
    return chosen;
}

// ---- the worker ----

bool Core::OnWorker() noexcept { return t_worker; }

void Core::Work(std::stop_token stop) {
    t_worker = true;
    while (!stop.stop_requested()) {
        auto pause = std::chrono::steady_clock::duration(kIdle);
        try {
            table.FillReserve();
            if (!busy.load(std::memory_order_acquire)) (void)Prepare();
        } catch (const std::exception& error) {
            spdlog::error("{}: the compactor couldn't prepare: {}", desc.name, error.what());
            pause = kAfterFailure;
        }
        (void)wake.try_acquire_for(pause);
        waking.store(false, std::memory_order_release);
    }
}

void Core::Wake() noexcept {
    if (!waking.exchange(true, std::memory_order_acq_rel)) wake.release();
}

bool Core::Prepare() {
    BT_ZONE_SCOPE("ORG.Ranges.Prepare");
    auto next = std::make_shared<Batch>();
    if (!paused.load(std::memory_order_acquire)) {
        std::vector<PageLoad> loads;
        for (uint32_t index = 0; index < Table::kEntries; ++index) {
            const auto& page = table.Pages()[index];
            if (!page.refs.load(std::memory_order_relaxed)) continue;
            loads.push_back({index, extras[index].listed.load(std::memory_order_relaxed),
                page.cursor.load(std::memory_order_relaxed) >= desc.pageBytes && !table.IsOpen(page) && !table.IsReserve(page),
                page.handedOut.load(std::memory_order_relaxed) != 0});
        }
        for (const auto index : PagesToEmpty(loads, {desc.pageBytes, desc.holesPercent, desc.holesSlackBytes, desc.always})) {
            Gather(table.Pages()[index], *next);
            if (next->moves.size() >= desc.batchRanges || next->bytes >= desc.batchBytes) break;
        }
    }
    next->events = std::make_shared<RangeMoves>();
    next->events->contents.reserve(next->moves.size());
    if (poisoned) {
        std::scoped_lock lock(poisonMutex);
        const size_t count = (std::min<size_t>)(toPoison.size(), desc.batchRanges);
        next->fills.assign(toPoison.begin(), toPoison.begin() + static_cast<ptrdiff_t>(count));
        toPoison.erase(toPoison.begin(), toPoison.begin() + static_cast<ptrdiff_t>(count));
    }
    if (next->moves.empty() && next->fills.empty()) return false;
    batch = std::move(next);
    busy.store(true, std::memory_order_release);
    return true;
}

void Core::Gather(Table::Page& page, Batch& into) {
    // Only with the reference is it sure that the page is full and stays so: no copy can then be put into the page it comes from.
    if (!table.HoldFull(page)) return;
    struct Hold {
        Core& core;
        Table::Page& page;
        ~Hold() { core.table.Unref(page); }
    } hold{*this, page};
    struct Found {
        std::weak_ptr<RangeItem> item;
        std::shared_ptr<const Range> range;
        uint64_t writes = 0;
    };
    std::vector<Found> found;
    for (const auto* note = page.notes.load(std::memory_order_acquire); note; note = note->next) {
        const auto item = note->item.lock();
        if (!item) continue;
        auto range = item->Current();
        if (range->m_page != &page || !range->Settled() || range->HandedOut()) continue;
        uint64_t writes = 0;
        {
            const Door door(*item);
            if (item->m_writing) continue;  // the copy could run ahead of the upload
            writes = item->m_writes;
        }
        found.push_back({note->item, std::move(range), writes});
    }
    // Neighbours stay neighbours, and their copies become one.
    std::ranges::sort(found, {}, [](const Found& entry) { return entry.range->m_offset; });
    for (auto& entry : found) {
        const uint64_t bytes = entry.range->m_size;
        if (into.moves.size() >= desc.batchRanges || (!into.moves.empty() && into.bytes + bytes > desc.batchBytes)) break;
        auto note = std::make_unique<PageHost::Note>();
        note->item = entry.item;
        auto to = AllocateInPage(bytes, entry.range->m_kind);
        if (to->m_page == &page) {
            Miss("a move would stay in its page", *to);
            break;
        }
        into.moves.push_back({std::move(entry.item), entry.writes, std::move(entry.range), std::move(to), std::move(note)});
        into.bytes += bytes;
    }
}

// ---- the thread that submits ----

void Submission::Run() noexcept {
    ran = true;
    bool submitted = false;
    if (batch->state.load(std::memory_order_acquire) == Batch::State::Queued) {
        try {
            submitted = Submit();
        } catch (const std::exception& error) {
            spdlog::error("{}: a batch of {} moves failed: {}", core->desc.name, batch->moves.size(), error.what());
        }
    }
    End(submitted ? Batch::State::Submitted : Batch::State::Failed);
}

Submission::~Submission() {
    if (!ran) End(Batch::State::Failed);
}

void Submission::End(Batch::State state) noexcept {
    auto expected = Batch::State::Queued;
    if (batch->state.compare_exchange_strong(expected, state, std::memory_order_acq_rel)) return;
    if (expected != Batch::State::Abandoned) return;
    // The pool was closed meanwhile and left the batch to this thread, which knows when it was last used.
    LetGo(std::exchange(batch->fills, {}));
    auto& manager = DeletionManager::GetInstance();
    manager.MarkForRelease(std::move(batch));
    manager.MarkForRelease(std::move(recorder));
}

bool Submission::Submit() {
    BT_ZONE_SCOPE("ORG.Ranges.Submit");
    if (copySlot >= queues.size() || !queues[copySlot]) throw std::runtime_error("there is no graphics queue");
    auto& slots = recorder->slots;
    auto slot = std::ranges::find_if(slots, [](Recorder::Slot& entry) { return entry.timeline.GetCompletedValue() >= entry.value; });
    if (slot == slots.end()) {
        Recorder::Slot made;
        if (rhi::Failed(core->device.CreateCommandAllocator(rhi::QueueKind::Graphics, made.allocator))
            || rhi::Failed(core->device.CreateCommandList(rhi::QueueKind::Graphics, made.allocator.Get(), made.list)))
            throw std::runtime_error("no command list");
        made.list->End();
        slots.push_back(std::move(made));
        slot = std::prev(slots.end());
    }
    slot->allocator->Recycle();
    slot->list->Recycle(slot->allocator.Get());
    // Full barriers on both sides: behind the uploads on this queue, and ahead of every later reader on it.
    const auto full = rhi::FullMemoryBarrier();
    rhi::BarrierBatch barriers{};
    barriers.globals = {&full, 1u};
    slot->list->Barriers(barriers);
    struct Region {
        rhi::ResourceHandle to, from;
        uint64_t toOffset = 0, fromOffset = 0, bytes = 0;
    } region;
    const auto same = [](rhi::ResourceHandle a, rhi::ResourceHandle b) { return a.index == b.index && a.generation == b.generation; };
    const auto flush = [&] {
        if (region.bytes) slot->list->CopyBufferRegion(region.to, region.toOffset, region.from, region.fromOffset, region.bytes);
        region.bytes = 0;
    };
    for (const auto& move : batch->moves) {
        if (core->checked) core->CheckCopy(*move.from, *move.to);
        const auto from = move.from->Resource()->GetAPIResource().GetHandle(), to = move.to->Resource()->GetAPIResource().GetHandle();
        if (region.bytes && same(region.to, to) && same(region.from, from) && region.toOffset + region.bytes == move.to->Offset()
            && region.fromOffset + region.bytes == move.from->Offset()) {
            region.bytes += move.from->Size();
            continue;
        }
        flush();
        region = {to, from, move.to->Offset(), move.from->Offset(), move.from->Size()};
    }
    flush();
    if (!batch->fills.empty()) {
        if (!recorder->pattern) {
            auto pattern = Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::Upload, kPatternBytes);
            pattern->SetName(core->desc.name + " poison");
            void* mapped = nullptr;
            pattern->GetAPIResource().Map(&mapped, 0, kPatternBytes);
            if (!mapped) throw std::runtime_error("the poison pattern couldn't be mapped");
            std::fill_n(static_cast<uint32_t*>(mapped), kPatternBytes / 4, 0x7FC00000u);
            pattern->GetAPIResource().Unmap(0, kPatternBytes);
            recorder->pattern = std::move(pattern);
        }
        const auto pattern = recorder->pattern->GetAPIResource().GetHandle();
        for (const auto* range : batch->fills)
            for (uint64_t at = 0; at < range->Size(); at += kPatternBytes)
                slot->list->CopyBufferRegion(range->Resource()->GetAPIResource().GetHandle(), range->Offset() + at, pattern, 0,
                    (std::min)(kPatternBytes, range->Size() - at));
    }
    slot->list->Barriers(barriers);
    slot->list->End();
    const auto list = slot->list.Get();
    const capture::Naming naming("range compaction");
    if (const auto result = queues[copySlot].Submit({&list, 1}, {}); result != rhi::Result::Ok)
        throw std::runtime_error(std::string("the copies weren't submitted: ") + rhi::ResultName(result));
    // The queue's own progress names the copies. Work that others put on it meanwhile makes the point later, never earlier.
    const auto progress = relocation::QueueProgressOf(queues, copySlot);
    if (!progress.timeline.IsValid()) {
        // Nobody can tell when the list is free again.
        DeletionManager::GetInstance().MarkForRelease(std::make_shared<std::vector<Recorder::Slot>>(std::exchange(slots, {})));
        throw std::runtime_error("the graphics queue names no point for the copies");
    }
    slot->timeline = progress.timeline;
    slot->value = progress.submitted;
    const rhi::TimelinePoint point{progress.timeline.GetHandle(), progress.submitted};
    return relocation::SubmitWaits(queues, {&point, 1});
}

// ---- the owner thread ----

size_t Core::Commit(const relocation::CommitContext& context) {
    BT_ZONE_SCOPE("ORG.Ranges.Commit");
    struct Timer {
        const std::function<void(double, size_t)>& tell;
        int64_t start = 0;
        size_t moved = 0;
        bool worked = false;
        ~Timer() {
            if (tell && worked) tell(Milliseconds(Now() - start), moved);
        }
    } timer{desc.committed};
    if (desc.committed) timer.start = Now();
    if (closed.load(std::memory_order_relaxed)) return 0;
    PublishRewritten();
    if (!filled.empty()) AgePoisoned();
    if (!busy.load(std::memory_order_acquire)) return 0;
    size_t switched = 0;
    timer.worked = batch->state.load(std::memory_order_relaxed) != Batch::State::Queued;
    switch (batch->state.load(std::memory_order_acquire)) {
    case Batch::State::Ready: {
        auto submission = std::make_shared<Submission>();
        submission->core = shared_from_this();
        submission->batch = batch;
        submission->recorder = recorder;
        submission->queues = context.queues;
        submission->copySlot = context.copySlot;
        batch->state.store(Batch::State::Queued, std::memory_order_release);
        if (!context.enqueue) {
            // The queue is used by one thread at a time: what the host still holds goes first.
            if (context.beforeSubmit) (void)context.beforeSubmit();
            submission->Run();
        } else if (!context.enqueue([submission] { submission->Run(); })) {
            // No room. The next commit tries again.
            submission->ran = true;
            batch->state.store(Batch::State::Ready, std::memory_order_release);
        }
        return 0;
    }
    case Batch::State::Queued: return 0;
    case Batch::State::Submitted: switched = timer.moved = Switch(*batch); break;
    default:
        // Nobody saw the new ranges. They become holes.
        failedBatches.fetch_add(1, std::memory_order_relaxed);
        break;
    }
    auto done = std::exchange(batch, {});
    busy.store(false, std::memory_order_release);
    Wake();
    if (!done->fills.empty()) filled.emplace_back(std::exchange(done->fills, {}), kPoisonCommits);
    // The ranges that were left go with it, all in one step.
    DeletionManager::GetInstance().MarkForRelease(std::move(done));
    return switched;
}

size_t Core::Switch(Batch& done) {
    BT_ZONE_SCOPE("ORG.Ranges.Switch");
    const int64_t now = Now();
    uint64_t bytes = 0;
    auto& contents = done.events->contents;
    for (auto& move : done.moves) {
        // Later copies run behind this one on the same queue, so the new range may be moved again.
        move.to->Copied();
        const auto item = move.item.lock();
        if (!item) continue;
        {
            const Door door(*item, std::try_to_lock);
            // The new range goes with the batch, and the page is chosen again later.
            if (!door.held || item->m_writes != move.writes || move.from->HandedOut()) continue;
            Enter(*move.to);
            move.to->m_origin = move.from->m_origin;
            if (move.to->m_origin) move.to->m_origin->moves.fetch_add(1, std::memory_order_relaxed);
            item->m_current.store(move.to, std::memory_order_release);
        }
        Leave(*move.from);
        move.from->m_leftAt.store(now, std::memory_order_relaxed);
        ExtraOf(*move.from).leftAt.store(now, std::memory_order_relaxed);
        table.AddNote(PageOf(*move.to), move.note.release());
        contents.push_back(item->Contents());
        bytes += move.to->m_size;
    }
    const size_t count = contents.size();
    batches.fetch_add(1, std::memory_order_relaxed);
    moved.fetch_add(count, std::memory_order_relaxed);
    movedBytes.fetch_add(bytes, std::memory_order_relaxed);
    // After the switches: who hears of a move finds the new range.
    if (count) Publish(std::move(done.events));
    return count;
}

void Core::Publish(std::shared_ptr<RangeMoves> moves) {
    const uint64_t sequence = eventsEnd.load(std::memory_order_relaxed);
    moves->sequence = sequence;
    events[sequence % kKeptMoves].store(std::move(moves), std::memory_order_release);
    eventsEnd.store(sequence + 1, std::memory_order_release);
}

void Core::NoteRewritten(std::unique_ptr<Rewritten> note) noexcept {
    auto* const raw = note.release();
    raw->next = rewritten.load(std::memory_order_relaxed);
    while (!rewritten.compare_exchange_weak(raw->next, raw, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

void Core::PublishRewritten() {
    if (!rewritten.load(std::memory_order_relaxed)) return;
    auto moves = std::make_shared<RangeMoves>();
    for (auto* note = rewritten.exchange(nullptr, std::memory_order_acquire); note;) {
        const std::unique_ptr<Rewritten> taken(note);
        note = taken->next;
        moves->contents.push_back(taken->contents);
    }
    Publish(std::move(moves));
}

void Core::AgePoisoned() {
    for (auto& entry : filled) --entry.second;
    while (!filled.empty() && !filled.front().second) {
        LetGo(std::move(filled.front().first));
        filled.pop_front();
    }
}

void Core::Close() noexcept {
    const auto self = shared_from_this();
    {
        std::scoped_lock lock(poisonMutex);
        if (closed.exchange(true, std::memory_order_acq_rel)) return;
    }
    if (worker.joinable()) {
        worker.request_stop();
        Wake();
        worker.join();
    }
    auto& manager = DeletionManager::GetInstance();
    LetGo(std::exchange(toPoison, {}));
    for (auto& entry : filled) LetGo(std::move(entry.first));
    filled.clear();
    if (busy.load(std::memory_order_acquire)) {
        // A batch that is queued stays with the thread that submits (Submission::End). Any other is nobody's.
        auto expected = Batch::State::Queued;
        if (!batch->state.compare_exchange_strong(expected, Batch::State::Abandoned, std::memory_order_acq_rel)) {
            LetGo(std::exchange(batch->fills, {}));
            manager.MarkForRelease(std::move(batch));
        }
        batch.reset();
        busy.store(false, std::memory_order_release);
    }
    manager.MarkForRelease(std::exchange(recorder, {}));
    table.Close();
}

} // namespace org::ranges
