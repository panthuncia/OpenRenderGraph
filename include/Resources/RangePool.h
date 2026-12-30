#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Render/Runtime/StagedUploadBatch.h"

namespace org {

class Buffer;
class Range;
class RangeItem;
class RangePool;

namespace runtime {
class IUploadService;
}
namespace relocation {
struct CommitContext;
}
namespace ranges {
struct Core;
struct Door;
struct PageHost;
struct Rewrite;
}

// Where an object's bytes came from, for whoever has to explain them later. All ranges the object ever has share it. Any thread.
struct RangeOrigin {
    explicit RangeOrigin(std::shared_ptr<const void> creatorsNote) : note(std::move(creatorsNote)) {}
    const std::shared_ptr<const void> note;  // what the creator gave (RangePool::Create)
    std::atomic<uint32_t> moves{0};          // how often the compactor moved it
    std::atomic<bool> written{false};        // RangePool::Write has changed the bytes since
};

// Storage for many small objects that are written once and then nearly always only read, such as meshes. They lie one after the other
// in large device-local buffers (pages), so thousands of them are a few buffers to the device and the allocator.
//
// Three things to know:
// - A Range is a place. It never moves. Whoever keeps its ref or address keeps the range as well. Its bytes are used again only after
//   the last holder let go and the GPU is past everything that was submitted until then.
// - A RangeItem is an object. It has one range at a time (Current), and gets another one when the compactor moves it. The old range
//   stays right for those who hold it, until the object is written again (RangePool::Write).
// - New ranges only go to the end of a page. A worker moves what is left in pages with many holes to the end as well, so that whole
//   pages become empty. The moves are switched at the frame boundary (GraphHost::CommitRelocations).
//
// An object that is too large for a page has a buffer of its own, behind the same Range. It never moves.
class Range final : public runtime::StagedOwner {
public:
    ~Range() override;
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;

    const std::shared_ptr<Buffer>& Resource() const noexcept { return m_buffer; }
    uint64_t Offset() const noexcept { return m_offset; }
    // The bytes it has. At least what was asked for: a range in a page has a multiple of 64.
    uint64_t Size() const noexcept { return m_size; }
    // For shaders (rhi::Device::GetBufferViewRef), with the offset in it.
    rhi::BufferViewRef Ref() const noexcept { return m_ref; }
    uint64_t Address() const noexcept { return m_address; }
    bool InPage() const noexcept { return m_page != nullptr; }
    // Whether `bytes` bytes at the ref lie in this range.
    bool Contains(rhi::BufferViewRef ref, uint64_t bytes) const noexcept {
        return ref.viewSlot == m_ref.viewSlot && ref.byteOffset >= m_ref.byteOffset && uint64_t{ref.byteOffset} + bytes <= uint64_t{m_ref.byteOffset} + m_size;
    }
    // The GPU has written its bytes: only then may they be copied elsewhere.
    bool Settled() const noexcept { return m_settled.load(std::memory_order_acquire); }
    // For somebody outside who keeps the native buffer or address and not the range. The caller keeps the range for him. The page
    // isn't emptied any more as long as the range lives. Any thread.
    void HandOut() const noexcept;
    bool HandedOut() const noexcept { return m_handedOut.load(std::memory_order_acquire); }

    // Null when the object was made without a note.
    const RangeOrigin* Origin() const noexcept { return m_origin.get(); }

    void Copied() const noexcept override { m_settled.store(true, std::memory_order_release); }

private:
    friend class RangeItem;
    friend class RangePool;
    friend struct ranges::Core;
    friend struct ranges::Rewrite;
    Range() = default;

    std::shared_ptr<Buffer> m_buffer;
    uint64_t m_offset = 0, m_size = 0, m_address = 0;
    rhi::BufferViewRef m_ref;
    ranges::Core* m_core = nullptr;
    std::shared_ptr<ranges::Core> m_keep;  // for a buffer of its own. A page keeps the pool's core itself
    void* m_page = nullptr;                // its page, with a reference
    const char* m_kind = "";
    mutable std::shared_ptr<RangeOrigin> m_origin;  // written before its object has the range
    mutable std::atomic<bool> m_settled{false};
    mutable std::atomic<bool> m_handedOut{false};
    mutable std::atomic<bool> m_current{false};  // some object's
    mutable std::atomic<int64_t> m_leftAt{0};  // when its item moved on, steady clock
};

// One object. Whoever holds it keeps the object alive. Whoever uses its bytes holds what Current returned.
class RangeItem {
public:
    ~RangeItem();
    RangeItem(const RangeItem&) = delete;
    RangeItem& operator=(const RangeItem&) = delete;

    // Any thread. Never null.
    std::shared_ptr<const Range> Current() const noexcept { return m_current.load(std::memory_order_acquire); }
    // The size the object was made with.
    uint64_t Bytes() const noexcept { return m_bytes; }
    const char* Kind() const noexcept { return m_kind; }
    // Names the bytes: no two objects ever have the same number, and a move doesn't change it. RangePool::Write gives the object a new
    // one as soon as the GPU is past the write, so what is read under the new number has the written bytes.
    uint64_t Contents() const noexcept { return m_contents.load(std::memory_order_acquire); }
    // Current, for somebody outside who keeps the native buffer or address (Range::HandOut). A move under way is dropped, so the
    // object keeps this range. Any thread.
    std::shared_ptr<const Range> HandOut() noexcept;

private:
    friend class RangePool;
    friend struct ranges::Core;
    friend struct ranges::Door;
    friend struct ranges::Rewrite;
    RangeItem(std::shared_ptr<const Range> range, uint64_t bytes, const char* kind);

    std::atomic<std::shared_ptr<const Range>> m_current;
    const uint64_t m_bytes;
    std::atomic<uint64_t> m_contents;
    const char* const m_kind;
    // What makes a switch and a write, or a hand-out, exclude each other: ranges::Door.
    std::atomic_flag m_door;
    uint64_t m_writes = 0;   // that were begun. Behind the door
    uint32_t m_writing = 0;  // of them, those the GPU isn't past yet. Behind the door
};

// The objects one commit moved, or that were written since the commit before, by RangeItem::Contents. A written object is named by the
// number it had, since that is the one a reader knows.
struct RangeMoves {
    uint64_t sequence = 0;
    std::vector<uint64_t> contents;
};

class RangePool {
public:
    struct Desc {
        std::string name = "ranges";  // pages are called "<name> page 12"
        uint64_t pageBytes = 16ull << 20;
        // Larger objects have a buffer of their own. 0: every object has, and there is no compactor.
        uint64_t largestInPage = 2ull << 20;
        // The largest object. Unset: what the device can hold in one buffer and reach through one view.
        std::optional<uint64_t> largest;
        // The compactor works while the holes it could close are more than this share of the live bytes plus the slack.
        uint32_t holesPercent = 10;
        uint64_t holesSlackBytes = 32ull << 20;
        uint64_t batchBytes = 8ull << 20;
        uint32_t batchRanges = 512;
        // Moves without a need, as a load for tests.
        bool always = false;
        // Development checks. Unset: ORG_RELOCATION_OVERLAP_CHECK and ORG_RELOCATION_POISON.
        // - check: keeps a list of all live ranges and tests each new range and each copy against it.
        // - poison: fills the bytes of a range that went with 0x7FC00000 before its page is used again.
        std::optional<bool> check, poison;
        // For measurements: how long a commit took that switched a batch, or queued one (0 moved).
        std::function<void(double milliseconds, size_t moved)> committed;
    };

    // The process's pool. One at a time. After the runtime is made. Any thread.
    static std::shared_ptr<RangePool> Create(Desc desc);
    static std::shared_ptr<RangePool> Create() { return Create(Desc{}); }
    ~RangePool();
    RangePool(const RangePool&) = delete;
    RangePool& operator=(const RangePool&) = delete;
    // Ends the pool: no new ranges and no moves. Items and ranges stay valid, and each page goes with its last range. A batch under
    // way is dropped: its items keep the ranges they have. Where the host commits, or after the host is gone. The runtime's end does it
    // for a pool that is still open.
    void Close() noexcept;
    // The pool keeps no emptied pages: each goes with its last range, so there is nothing to free. Returns 0. Hosts that free memory
    // under pressure still call it.
    uint64_t ReleaseKeptPages() noexcept { return 0; }

    // Any thread. An object with a copy of `bytes` bytes of `data`, which the next upload brings to the GPU. `kind` is a static string
    // for reports, and `note` is for the caller (Range::Origin). Throws for a size of 0, for one above Largest, and when the memory can't be had.
    std::shared_ptr<RangeItem> Create(const void* data, uint64_t bytes, const char* kind, runtime::IUploadService& uploads,
        std::shared_ptr<const void> note = {});
    // Any thread. Writes `bytes` bytes at `offset` of an object, which the next upload brings to the GPU. A move of the object that is
    // under way is dropped, since its copy may miss them. Readers hear of it through ReadMoves. Throws when they don't lie in the object.
    static void Write(const std::shared_ptr<RangeItem>& item, uint64_t offset, const void* data, uint64_t bytes, runtime::IUploadService& uploads);
    // The two parts of Create, for a caller that stages the bytes itself (StagedUploadBatch::StageOwned with the range as the owner).
    std::shared_ptr<const Range> Allocate(uint64_t bytes, const char* kind = "");
    std::shared_ptr<RangeItem> MakeItem(std::shared_ptr<const Range> range, uint64_t bytes, const char* kind);
    uint64_t Largest() const noexcept;

    // Owner thread, at the frame boundary: switches a batch of moves whose copies are submitted, or queues one that is ready. It waits for
    // nobody. GraphHost::CommitRelocations calls it. Returns how many objects got a new range.
    size_t Commit(const relocation::CommitContext& context);
    // Where the batch under way is. Failed: it will be dropped at the next commit. Owner thread.
    enum class BatchState : uint8_t { None, Ready, Queued, Submitted, Failed };
    BatchState GetBatchState() const noexcept;
    // No more batches for now, for example while a capture runs. One that is under way is finished.
    void SetPaused(bool paused) noexcept;

    // Who keeps refs of objects, or something made from their bytes, asks here what moved and what was written. The cursor starts at
    // MovesEnd, read before the first Current. False when some were missed because the reader was away for more than 64 commits with
    // news: then anything may have moved or been written. Any thread.
    uint64_t MovesEnd() const noexcept;
    bool ReadMoves(uint64_t& cursor, const std::function<void(const RangeMoves&)>& each) const;

    struct Page {
        enum class State : uint8_t { Open, Reserve, Full };
        uint32_t index = 0;
        State state = State::Full;
        uint64_t end = 0;        // used up to here
        uint64_t live = 0;       // the bytes of all ranges in it
        uint64_t listed = 0;     // of them, the current ones of objects
        uint32_t handedOut = 0;  // ranges somebody outside has the address of
        double leftSeconds = 0;  // since an object last moved out, while ranges that were left behind are still there
    };
    struct Left {  // a range whose object moved on or is gone, and that somebody still holds
        uint32_t page = 0;
        uint64_t offset = 0, size = 0;
        const char* kind = "";
        double seconds = 0;  // since the object moved, 0 when it is gone instead
        bool handedOut = false;
    };
    struct KindBytes {
        const char* kind = "";
        uint64_t ranges = 0, bytes = 0;
    };
    struct Report {
        std::string name;
        uint64_t pageBytes = 0;
        std::vector<Page> pages;
        uint64_t ownBuffers = 0, ownBytes = 0;
        uint64_t batches = 0, moved = 0, movedBytes = 0, failedBatches = 0;
        uint64_t misses = 0;  // what the checks found
        // The worker makes pages ahead of time. One that a creating thread had to make itself cost that thread the time.
        uint64_t pagesMade = 0, pagesMadeInline = 0;
        double slowestInlineMilliseconds = 0;
        // With the checks on only.
        std::vector<Left> left;
        std::vector<KindBytes> kinds;

        uint64_t CommittedBytes() const noexcept { return pages.size() * pageBytes + ownBytes; }
        std::vector<std::string> Lines() const;
    };
    Report MakeReport() const;
    // The pages' memory, without a list. Any thread, cheap.
    uint64_t PageBytes() const noexcept;
    // For debugging: which object lies at a ref.
    struct Found {
        const char* kind = "";
        uint64_t bytes = 0, contents = 0, offset = 0;
        uint32_t page = 0;
    };
    std::optional<Found> Find(rhi::BufferViewRef ref) const;
    uint64_t Misses() const noexcept;

    // The pool there is, or null. Where the host commits, and wherever no other thread closes it.
    static RangePool* Active() noexcept;

private:
    explicit RangePool(std::shared_ptr<ranges::Core> core);
    std::shared_ptr<ranges::Core> m_core;
};

} // namespace org
