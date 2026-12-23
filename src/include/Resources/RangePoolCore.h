#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <unordered_map>

#include "Render/Runtime/Deleter.h"
#include "Resources/RangeAppend.h"
#include "Resources/RangePool.h"

namespace org::ranges {

inline int64_t Now() noexcept { return std::chrono::steady_clock::now().time_since_epoch().count(); }
inline double Milliseconds(int64_t ticks) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::duration(ticks)).count();
}

// What the page table needs from the pool (PageTable's Host).
struct PageHost {
    struct Storage {
        std::shared_ptr<Buffer> buffer;
        rhi::BufferViewRef ref;
        uint64_t address = 0;
        std::shared_ptr<Core> core;  // ranges outlive the pool
    };
    // An object that has, or had, a range in the page.
    struct Note {
        Note* next = nullptr;
        std::weak_ptr<RangeItem> item;
    };
    Core& core;

    Storage MakeStorage(uint32_t index);
    void ReserveWanted() noexcept;
    void DropStorage(Storage storage);
    void DropNotes(Note* notes);
    void Step(ranges::Step) noexcept {}
    void Fault(const char* what) noexcept;
};
using Table = PageTable<PageHost>;

// ---- the compactor's choice, without threads or a device ----

struct PageLoad {
    uint32_t index = 0;
    uint64_t listed = 0;   // the bytes of the objects in it
    bool full = false;     // it takes no more ranges
    bool blocked = false;  // it can't become empty: somebody outside has an address in it
};
struct CompactionRule {
    uint64_t pageBytes = 0;
    uint32_t holesPercent = 10;
    uint64_t holesSlackBytes = 0;
    bool always = false;
};
// The pages to empty, those with the least in them first, until what is left of the holes is within the rule.
// - A page without objects isn't counted. Its ranges are only held by others, and it goes with them. No move makes that faster.
// - The same for a blocked page: nothing can be won there.
// - The open page and the reserve count with their empty space, though they can't be chosen.
// - What objects left behind in a page counts as a hole, since it goes by itself.
std::vector<uint32_t> PagesToEmpty(std::span<const PageLoad> pages, const CompactionRule& rule);

// ---- writes into an object ----

// Held for a few instructions by whoever chooses a range of the object for a write or an outsider, and by who switches it. The owner
// thread doesn't wait for it: it only tries, and drops the move otherwise.
struct Door {
    explicit Door(RangeItem& a_item) noexcept : item(a_item), held(true) {
        while (item.m_door.test_and_set(std::memory_order_acquire)) std::this_thread::yield();
    }
    Door(RangeItem& a_item, std::try_to_lock_t) noexcept : item(a_item), held(!item.m_door.test_and_set(std::memory_order_acquire)) {}
    ~Door() {
        if (held) item.m_door.clear(std::memory_order_release);
    }
    Door(const Door&) = delete;
    Door& operator=(const Door&) = delete;

    RangeItem& item;
    const bool held;
};

// An object whose bytes have changed, by the number they had.
struct Rewritten {
    uint64_t contents = 0;
    Rewritten* next = nullptr;
};

// One write, from the choice of its range until the GPU is past its copy, or until the batch it was staged in is dropped.
struct Rewrite final : runtime::StagedOwner {
    explicit Rewrite(std::shared_ptr<RangeItem> item);
    ~Rewrite() override;
    Rewrite(const Rewrite&) = delete;
    Rewrite& operator=(const Rewrite&) = delete;
    // The batch lets go of its owners right after it told them.
    void Copied() const noexcept override {}

    std::shared_ptr<const Range> range;

private:
    std::shared_ptr<RangeItem> m_item;
    std::unique_ptr<Rewritten> m_note;
};

// ---- a batch of moves ----

struct Move {
    std::weak_ptr<RangeItem> item;
    uint64_t writes = 0;  // the object's, when the move was chosen
    // Both ranges are held until the switch, also when the object goes meanwhile.
    std::shared_ptr<const Range> from, to;
    std::unique_ptr<PageHost::Note> note;  // for the new page's list
};

// The worker makes it, the owner thread queues and switches it, the thread that submits has it while it is Queued.
struct Batch {
    enum class State : uint8_t { Ready, Queued, Submitted, Failed, Abandoned };
    std::atomic<State> state{State::Ready};
    std::vector<Move> moves;
    std::vector<const Range*> fills;  // ranges that went, to be poisoned
    uint64_t bytes = 0;
    std::shared_ptr<RangeMoves> events;
};

// The command lists of the copies. They belong to the pool and not to a graph, so a batch doesn't notice when the graphs are
// rebuilt. Used by one batch at a time.
struct Recorder {
    struct Slot {
        rhi::CommandAllocatorPtr allocator;
        rhi::CommandListPtr list;
        rhi::Timeline timeline;
        uint64_t value = 0;
    };
    std::vector<Slot> slots;
    std::shared_ptr<Buffer> pattern;  // what poisoned ranges are filled with
};

// What a commit hands to the thread that submits.
struct Submission {
    std::shared_ptr<Core> core;
    std::shared_ptr<Batch> batch;
    std::shared_ptr<Recorder> recorder;
    std::vector<rhi::Queue> queues;  // each waits for the copies
    uint32_t copySlot = 0;
    bool ran = false;
    void Run() noexcept;
    // One that never ran, because the host went before: the batch counts as failed.
    ~Submission();
private:
    bool Submit();
    void End(Batch::State state) noexcept;
};

// Everything the pool has. The pool's handle owns it, and so does every page and every own buffer.
struct Core : std::enable_shared_from_this<Core> {
    Core(RangePool::Desc a_desc, const SizeRule& rule);
    ~Core();

    const RangePool::Desc desc;
    const bool checked, poisoned;
    PageHost host{*this};
    Table table;
    rhi::Device device;
    const std::shared_ptr<runtime::Deleter> deleter;

    struct alignas(64) Extra {
        std::atomic<uint64_t> listed{0};  // the bytes of the objects whose current range is in the page
        std::atomic<int64_t> leftAt{0};
    };
    const std::unique_ptr<Extra[]> extras;  // beside the table's pages
    std::atomic<uint32_t> pageCount{0};
    // Pages made by a thread that needed room, instead of by the worker, and the longest one took.
    std::atomic<uint64_t> pagesMade{0}, pagesMadeInline{0};
    std::atomic<int64_t> slowestInline{0};
    std::atomic<uint64_t> ownBuffers{0}, ownBytes{0};
    std::atomic<bool> closed{false};

    std::shared_ptr<const Range> Allocate(uint64_t bytes, const char* kind);
    // `bytes` as SizeRule gave them.
    std::shared_ptr<const Range> AllocateInPage(uint64_t bytes, const char* kind);
    std::shared_ptr<const Range> AllocateOwn(uint64_t bytes, const char* kind);
    // The last holder is gone and the GPU is past the range. Release gives the bytes back. It may end the core.
    static void Free(const Range* range) noexcept;
    static void Release(const Range* range) noexcept;
    void Close() noexcept;

    Table::Page& PageOf(const Range& range) const noexcept { return *static_cast<Table::Page*>(range.m_page); }
    Extra& ExtraOf(const Range& range) const noexcept { return extras[table.IndexOf(PageOf(range))]; }
    // The range became an object's current one, or isn't any more. The caller holds it.
    static void Enter(const Range& range) noexcept;
    static void Leave(const Range& range) noexcept;

    // ---- checks ----
    std::atomic<uint64_t> misses{0};
    struct Live {
        mutable std::mutex mutex;
        std::unordered_map<uint32_t, std::map<uint64_t, const Range*>> pages;
    } live;
    void Miss(const char* what, const Range& range) noexcept;
    void CheckNew(const Range& range);
    void CheckGone(const Range& range);
    void CheckCopy(const Range& from, const Range& to);

    // ---- moves ----
    // `busy`: there is a batch. The worker sets it after `batch`, and the owner thread clears it after it took the batch away.
    std::shared_ptr<Batch> batch;
    std::atomic<bool> busy{false};
    std::atomic<bool> paused{false};
    std::shared_ptr<Recorder> recorder = std::make_shared<Recorder>();
    std::jthread worker;
    std::binary_semaphore wake{0};
    std::atomic<bool> waking{false};
    std::atomic<uint64_t> batches{0}, moved{0}, movedBytes{0}, failedBatches{0};
    static constexpr size_t kKeptMoves = 64;
    std::array<std::atomic<std::shared_ptr<const RangeMoves>>, kKeptMoves> events;
    std::atomic<uint64_t> eventsEnd{0};
    std::atomic<Rewritten*> rewritten{nullptr};  // since the last commit, the newest first

    void Work(std::stop_token stop);
    static bool OnWorker() noexcept;
    bool Prepare();
    void Gather(Table::Page& page, Batch& into);
    void Wake() noexcept;
    size_t Commit(const relocation::CommitContext& context);
    size_t Switch(Batch& done);
    void Publish(std::shared_ptr<RangeMoves> moves);
    // Any thread.
    void NoteRewritten(std::unique_ptr<Rewritten> note) noexcept;
    void PublishRewritten();

    // Ranges that went, for the next batch to fill, and filled ones that stay for some commits more, so that somebody who reads them
    // without holding them is seen.
    static constexpr uint32_t kPoisonCommits = 8;
    std::mutex poisonMutex;
    std::vector<const Range*> toPoison;
    std::deque<std::pair<std::vector<const Range*>, uint32_t>> filled;  // owner thread
    void AgePoisoned();
};

} // namespace org::ranges
