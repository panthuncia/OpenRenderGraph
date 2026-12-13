#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

// The pages of a range pool and how ranges are appended to them, without a lock and without a device (Resources/RangePool.h is the
// pool itself).
//
// A page is filled from its start to its end and never in between. Bytes are used again only after the whole page is empty. An
// atomic addition on the page's end gives each thread bytes of its own. Who may look at a page is decided by one counter, `refs`:
// - Each range in the page holds one reference.
// - The table holds one while the page is open (new ranges go there) or in reserve (the next page to open).
// - A thread that works on the page holds one meanwhile.
// The entries live as long as the table, so a thread with an old pointer may always read `refs`. It only goes on when it can add a
// reference to a counter that isn't 0.
//
// Two facts carry the whole protocol:
// 1. Whoever holds a reference may add to the page's end, whatever page it is. Either the addition fits and the bytes are the
//    thread's own, or it doesn't and nothing happened.
// 2. A page that is neither open, nor in reserve, nor held by a thread that is about to put it there, has its end past the page.
//    The end never goes down while anybody holds a reference. So a full page stays full until it is empty.
//
// If this ever turns out to be wrong, a mutex around `open`, `reserve` and the addition in Append does the same job. Only the threads
// that append would meet there.
namespace org::ranges {

// Where one step of the protocol ends and the next begins. A test's host pauses there, the pool's does nothing.
enum class Step : uint8_t {
    Loaded,         // Append read the open page.
    Referenced,     // TryRef took a reference.
    Reserved,       // Append added to the end.
    Counted,        // Append counted the bytes as live.
    Full,           // Append found the page full, and has the next one.
    Changed,        // Append put the next page in place, or not.
    Uncounted,      // Release took the bytes off, and still holds its reference.
    Released,       // Unref gave its reference back, and it was the last.
    Reset,          // The page is empty again, and published.
    Closing,        // The page isn't wanted, and is closed again.
    HoldFull,       // HoldFull is about to take its reference.
};

// How an object's size is stored: rounded, and in a page or in a buffer of its own.
struct SizeRule {
    static constexpr uint64_t kAlignment = 64;
    uint64_t pageBytes = 16ull << 20;
    uint64_t largestInPage = 2ull << 20;  // 0: every object gets a buffer of its own
    uint64_t largest = UINT32_MAX;        // what the device can hold in one buffer and reach through one view

    enum class Where : uint8_t { Refused, Page, Own };
    struct Choice {
        Where where = Where::Refused;
        uint64_t bytes = 0;
    };
    // All in 64 bits. The size is compared before it is rounded, so rounding can't wrap.
    constexpr Choice Choose(uint64_t bytes) const noexcept {
        if (!bytes || bytes > largest || bytes > UINT64_MAX / 2) return {};
        const uint64_t inPage = (bytes + kAlignment - 1) & ~(kAlignment - 1);
        if (inPage <= (std::min)(largestInPage, pageBytes)) return {Where::Page, inPage};
        // Views and copies need whole words.
        const uint64_t own = (bytes + 3) & ~uint64_t{3};
        return own <= largest ? Choice{Where::Own, own} : Choice{};
    }
};

// Host: what a page is made of, and what is done with it. Its functions are called without a lock, on any thread.
// - Storage: movable, empty by default.
// - Note: an entry of a page's list, with a `Note* next`.
// - Storage MakeStorage(uint32_t page): may throw.
// - void ReserveWanted(): a page was opened and there is no next one. Called by a thread that wants to append, so it should only tell
//   somebody who can make it (FillReserve).
// - void DropStorage(Storage): the page is gone. It may be the last thing that keeps the host and the table alive.
// - void DropNotes(Note*): a list nobody reads any more. Should not free it here: the thread may be in a hurry.
// - void Step(ranges::Step)
// - void Fault(const char*): a counter is wrong. Nothing unsafe follows from it.
template <class Host>
class PageTable {
public:
    using Storage = typename Host::Storage;
    using Note = typename Host::Note;
    static constexpr uint32_t kEntries = 4096;

    struct alignas(64) Page {
        std::atomic<uint32_t> refs{0};
        std::atomic<bool> taken{false};  // the entry has a page, or is about to
        // The end, where the next range goes. Past the page's size once it is full, by any amount.
        std::atomic<uint64_t> cursor{0};
        std::atomic<uint64_t> live{0};     // the bytes of the ranges in it
        std::atomic<uint32_t> handedOut{0};  // ranges whose native address an outsider has
        std::atomic<Note*> notes{nullptr};   // what was put in, since the page was last empty
        Storage storage{};                   // written before refs is set to 1
    };

    PageTable(Host& host, const SizeRule& rule) : m_host(host), m_rule(rule), m_pages(std::make_unique<Page[]>(kEntries)) {}
    // The table must be closed and every reference gone, or its storage goes without the host hearing of it.
    ~PageTable() = default;
    PageTable(const PageTable&) = delete;
    PageTable& operator=(const PageTable&) = delete;

    struct Place {
        Page* page = nullptr;  // with a reference, which the caller gives back with Release
        uint64_t offset = 0;
    };

    // Room for `bytes`, at the end of the open page. Any thread. It waits for nobody. Throws when no page can be made, when the
    // table is closed, and for a size that no page takes: that would make one page after the other.
    Place Append(uint64_t bytes) {
        if (!bytes || bytes % SizeRule::kAlignment || bytes > (std::min)(m_rule.largestInPage, m_rule.pageBytes))
            throw std::logic_error("A range of " + std::to_string(bytes) + " bytes can't be appended: a page takes multiples of 64 up to "
                + std::to_string((std::min)(m_rule.largestInPage, m_rule.pageBytes)));
        for (;;) {
            Page* page = m_open.load(std::memory_order_acquire);
            m_host.Step(Step::Loaded);
            if (page == Closed()) throw std::logic_error("A range can't be appended: its pool is closed");
            if (!page) {
                Change(nullptr, NextPage());
                continue;
            }
            if (!TryRef(*page)) continue;
            m_host.Step(Step::Referenced);
            const uint64_t at = page->cursor.fetch_add(bytes, std::memory_order_relaxed);
            m_host.Step(Step::Reserved);
            // `at` can be past the page already, so this can't wrap: every addition is small and the counter has 64 bits.
            if (at + bytes <= m_rule.pageBytes) {
                page->live.fetch_add(bytes, std::memory_order_relaxed);
                m_host.Step(Step::Counted);
                return {page, at};
            }
            if (m_open.load(std::memory_order_acquire) == page) {
                // Every thread that gets here makes sure there is a next page. One of them puts it in place.
                Page* next = nullptr;
                try {
                    next = NextPage();
                } catch (...) {
                    Unref(*page);
                    throw;
                }
                m_host.Step(Step::Full);
                if (Change(page, next)) Unref(*page);  // the table's
            }
            Unref(*page);  // this thread's
        }
    }

    // Gives a range's bytes back, and with the last range the page. The bytes are taken off before the reference: after it the page
    // may be in its next life, whose count they are not part of.
    void Release(Page& page, uint64_t bytes) {
        page.live.fetch_sub(bytes, std::memory_order_relaxed);
        m_host.Step(Step::Uncounted);
        Unref(page);
    }

    // A reference on the page, if it has one already.
    bool TryRef(Page& page) noexcept {
        uint32_t refs = page.refs.load(std::memory_order_relaxed);
        // Acquire: sees the empty page as the thread that published it (refs = 1) left it.
        while (refs)
            if (page.refs.compare_exchange_weak(refs, refs + 1, std::memory_order_acquire, std::memory_order_relaxed)) return true;
        return false;
    }

    // Gives a reference back. The last one empties the page.
    void Unref(Page& page) {
        for (;;) {
            if (page.refs.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            m_host.Step(Step::Released);
            // Nobody else can have the page now: no range, no thread, and not the table.
            DropNotes(page);
            if (page.live.load(std::memory_order_relaxed) || page.handedOut.load(std::memory_order_relaxed)) m_host.Fault("an empty page has live bytes");
            page.live.store(0, std::memory_order_relaxed);
            page.handedOut.store(0, std::memory_order_relaxed);
            page.cursor.store(0, std::memory_order_relaxed);
            page.refs.store(1, std::memory_order_release);
            m_host.Step(Step::Reset);
            Page* none = nullptr;
            if (m_reserve.compare_exchange_strong(none, &page, std::memory_order_acq_rel, std::memory_order_acquire)) return;
            // There is a reserve already. A thread with an old pointer may have taken the page for the open one meanwhile and put a
            // range in it. So it is closed first, and then goes only if nobody has.
            page.cursor.fetch_add(m_rule.pageBytes, std::memory_order_relaxed);
            m_host.Step(Step::Closing);
            uint32_t only = 1;
            if (page.refs.compare_exchange_strong(only, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                DropNotes(page);  // of a range that came and went since
                Storage storage = std::move(page.storage);
                page.storage = {};
                page.taken.store(false, std::memory_order_release);
                m_host.DropStorage(std::move(storage));
                return;
            }
            // The last one cleans up, as before. That may be this thread again.
        }
    }

    // Lists something that lies in the page. The caller holds a reference on it, for example through a range.
    void AddNote(Page& page, Note* note) noexcept {
        note->next = page.notes.load(std::memory_order_relaxed);
        while (!page.notes.compare_exchange_weak(note->next, note, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    // For the compactor: a reference on a page that takes no more ranges, and that isn't open or in reserve. The end is read after the
    // reference is taken. Read before, it could be the page's last life's, and the page open again.
    bool HoldFull(Page& page) {
        if (!page.refs.load(std::memory_order_relaxed)) return false;
        m_host.Step(Step::HoldFull);
        if (!TryRef(page)) return false;
        if (page.cursor.load(std::memory_order_relaxed) >= m_rule.pageBytes && m_open.load(std::memory_order_acquire) != &page
            && m_reserve.load(std::memory_order_acquire) != &page)
            return true;
        Unref(page);
        return false;
    }

    // For the compactor: makes the next page ahead of time, once there is an open one.
    void FillReserve() {
        Page* open = m_open.load(std::memory_order_acquire);
        if (open && open != Closed() && !m_reserve.load(std::memory_order_acquire)) Give(*MakePage());
    }

    // No page is open or in reserve from here on, and each page goes with its last range.
    void Close() {
        for (auto* slot : {&m_open, &m_reserve}) {
            Page* page = slot->exchange(Closed(), std::memory_order_acq_rel);
            if (!page || page == Closed()) continue;
            page->cursor.fetch_add(m_rule.pageBytes, std::memory_order_relaxed);
            Unref(*page);
        }
    }

    const SizeRule& Rule() const noexcept { return m_rule; }
    Page* Pages() const noexcept { return m_pages.get(); }
    uint32_t IndexOf(const Page& page) const noexcept { return static_cast<uint32_t>(&page - m_pages.get()); }
    bool IsOpen(const Page& page) const noexcept { return m_open.load(std::memory_order_acquire) == &page; }
    bool IsReserve(const Page& page) const noexcept { return m_reserve.load(std::memory_order_acquire) == &page; }

private:
    // Stands in m_open and m_reserve once the table is closed, so nothing is put there any more. Never looked into.
    Page* Closed() const noexcept { return m_pages.get() + kEntries; }

    Page* NextPage() {
        Page* page = m_reserve.load(std::memory_order_acquire);
        while (page && page != Closed() && !m_reserve.compare_exchange_weak(page, nullptr, std::memory_order_acq_rel, std::memory_order_acquire)) {
        }
        return page && page != Closed() ? page : MakePage();
    }

    // Puts `next`, with the caller's reference on it, in place of `from`. False when another thread was faster. `from` can't have been
    // away and back meanwhile, since the caller holds a reference on it.
    bool Change(Page* from, Page* next) {
        const bool changed = m_open.compare_exchange_strong(from, next, std::memory_order_acq_rel, std::memory_order_acquire);
        m_host.Step(Step::Changed);
        if (!changed) Give(*next);
        else if (!m_reserve.load(std::memory_order_acquire)) m_host.ReserveWanted();
        return changed;
    }

    // The caller's reference goes to the reserve. A page that isn't wanted is closed first, so that the compactor finds it full if a
    // thread with an old pointer put a range in it.
    void Give(Page& page) {
        Page* none = nullptr;
        if (m_reserve.compare_exchange_strong(none, &page, std::memory_order_acq_rel, std::memory_order_acquire)) return;
        page.cursor.fetch_add(m_rule.pageBytes, std::memory_order_relaxed);
        m_host.Step(Step::Closing);
        Unref(page);
    }

    // A new page with one reference, the caller's.
    Page* MakePage() {
        for (uint32_t i = 0; i < kEntries; ++i) {
            Page& page = m_pages[i];
            if (page.taken.load(std::memory_order_relaxed)) continue;
            // Acquire: the storage the entry had before is gone.
            if (page.taken.exchange(true, std::memory_order_acquire)) continue;
            try {
                page.storage = m_host.MakeStorage(i);
            } catch (...) {
                page.taken.store(false, std::memory_order_release);
                throw;
            }
            page.cursor.store(0, std::memory_order_relaxed);
            page.live.store(0, std::memory_order_relaxed);
            page.handedOut.store(0, std::memory_order_relaxed);
            page.refs.store(1, std::memory_order_release);
            return &page;
        }
        throw std::runtime_error("A range pool has no free page entry left");
    }

    void DropNotes(Page& page) {
        if (Note* notes = page.notes.exchange(nullptr, std::memory_order_acquire)) m_host.DropNotes(notes);
    }

    Host& m_host;
    const SizeRule m_rule;
    const std::unique_ptr<Page[]> m_pages;
    std::atomic<Page*> m_open{nullptr};
    std::atomic<Page*> m_reserve{nullptr};
};

} // namespace org::ranges
