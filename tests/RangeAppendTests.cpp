// Appending to the pages of a range pool (Resources/RangeAppend.h): who owns which bytes, and when a page is used again. No device.
//
// - Threads append, free each other's ranges and hold pages as the compactor does, in tiny pages, with random pauses between any two
//   steps. Every byte has one owner at a time, and at the end every page is accounted for.
// - The orders that a wrong protocol fails in, each played through step by step.
// - Which size goes where, up to sizes that wrap 32 bits.

#include "../src/include/Resources/RangeAppend.h"
#include "TestSupport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using org::ranges::SizeRule;
using org::ranges::Step;
constexpr uint64_t kUnit = SizeRule::kAlignment;
constexpr uint64_t kPageBytes = 4096;
constexpr SizeRule kTiny{.pageBytes = kPageBytes, .largestInPage = 1024};

// Counts what the table does, and gives every unit of every page an owner.
struct TestHost {
    struct Note {
        Note* next = nullptr;
        uint32_t range = 0;
    };
    using Storage = std::unique_ptr<std::array<std::atomic<uint32_t>, kPageBytes / kUnit>>;

    Storage MakeStorage(uint32_t) {
        if (failing.load()) throw std::runtime_error("no memory");
        ++made;
        ++alive;
        return std::make_unique<Storage::element_type>();
    }
    void ReserveWanted() {
        ++wanted;
        if (onWanted) onWanted();
    }
    void DropStorage(Storage storage) {
        ENSURE(storage);
        for (auto& owner : *storage) wrong += owner.load() != 0;
        --alive;
    }
    void DropNotes(Note* notes) {
        while (notes) delete std::exchange(notes, notes->next);
    }
    void Step(Step step) {
        if (pauses) {
            thread_local std::minstd_rand rng(std::random_device{}());
            switch (rng() % 16) {
            case 0: std::this_thread::yield(); break;
            case 1: for (volatile int i = 0; i < 200; i = i + 1) {} break;
            case 2: if (rng() % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(1)); break;
            default: break;
            }
        }
        // Call a copy. A test may clear onStep from inside the call, and that destroys the stored function while it runs.
        if (const auto call = onStep) call(step);
    }
    void Fault(const char* what) {
        ++wrong;
        std::fprintf(stderr, "%s\n", what);
    }

    bool pauses = false;
    std::function<void(org::ranges::Step)> onStep;  // single threaded tests only
    std::function<void()> onWanted;                  // the same
    std::atomic<bool> failing{false};
    std::atomic<uint32_t> made{0}, wanted{0};
    std::atomic<int32_t> alive{0};
    std::atomic<uint32_t> wrong{0};
};
using Table = org::ranges::PageTable<TestHost>;

struct Range {
    Table::Place place;
    uint64_t bytes = 0;
    uint32_t id = 0;
    explicit operator bool() const noexcept { return place.page; }
};

void Claim(TestHost& host, Range& range) {
    for (uint64_t unit = range.place.offset / kUnit; unit < (range.place.offset + range.bytes) / kUnit; ++unit)
        host.wrong += (*range.place.page->storage)[unit].exchange(range.id) != 0;
}
Range Take(TestHost& host, Table& table, uint64_t bytes, uint32_t id) {
    Range range{table.Append(bytes), bytes, id};
    Claim(host, range);
    table.AddNote(*range.place.page, new TestHost::Note{nullptr, id});
    return range;
}
void Free(TestHost& host, Table& table, Range& range) {
    if (!range) return;
    for (uint64_t unit = range.place.offset / kUnit; unit < (range.place.offset + range.bytes) / kUnit; ++unit)
        host.wrong += (*range.place.page->storage)[unit].exchange(0) != range.id;
    table.Release(*range.place.page, range.bytes);
    range = {};
}

// At rest: every page has the references and the live bytes of its ranges, and one more reference when it is open or in reserve.
// A page without ranges is one of those two.
bool Accounted(Table& table, const std::vector<Range>& ranges) {
    bool right = true;
    for (uint32_t i = 0; i < Table::kEntries; ++i) {
        auto& page = table.Pages()[i];
        uint64_t live = 0, count = 0;
        for (const auto& range : ranges)
            if (range.place.page == &page) live += range.bytes, ++count;
        const bool kept = table.IsOpen(page) || table.IsReserve(page);
        const bool ok = page.refs.load() == count + kept && page.live.load() == live && page.taken.load() == (count || kept)
            && (!page.taken.load() || kept || page.cursor.load() >= kPageBytes);
        if (!ok)
            std::fprintf(stderr, "page %u: %u references for %llu ranges%s, %llu live bytes for %llu, end %llu\n", i, page.refs.load(), count, kept ? " and the table" : "",
                page.live.load(), live, page.cursor.load());
        right = right && ok;
    }
    return right;
}

int TestThreads(bool reserve, uint32_t seconds) {
    TestHost host;
    Table table(host, kTiny);
    constexpr uint32_t kThreads = 8, kSlots = 256;
    struct Slot {
        std::atomic<Range*> range{nullptr};
    };
    std::array<Slot, kSlots> slots;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> ids{1}, held{0};
    std::atomic<uint64_t> appended{0};
    host.pauses = true;
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < kThreads; ++t)
        threads.emplace_back([&, t] {
            std::minstd_rand rng(t + 1);
            while (!stop.load(std::memory_order_relaxed)) {
                // Now and then nearly everything goes, so that pages empty while they are open, full or just changed.
                const bool clearing = rng() % 8 == 0;
                for (uint32_t i = 0; i < 32; ++i) {
                    Range* next = clearing && rng() % 8 ? nullptr : new Range(Take(host, table, (1 + rng() % (rng() % 4 ? 4 : 16)) * kUnit, ids.fetch_add(1)));
                    appended += next != nullptr;
                    if (Range* old = slots[rng() % kSlots].range.exchange(next)) {
                        Free(host, table, *old);
                        delete old;
                    }
                }
            }
        });
    // What the compactor does besides appending. A page it holds is full and stays so.
    std::thread compactor([&] {
        std::minstd_rand rng(99);
        while (!stop.load(std::memory_order_relaxed)) {
            if (reserve) table.FillReserve();
            for (uint32_t i = 0; i < 64; ++i) {
                auto& page = table.Pages()[i];
                if (!table.HoldFull(page)) continue;
                ++held;
                uint64_t notes = 0;
                for (auto* note = page.notes.load(std::memory_order_acquire); note; note = note->next) notes += note->range != 0;
                // No range it appends can lie in the page it empties.
                Range moved = Take(host, table, kUnit, ids.fetch_add(1));
                host.wrong += moved.place.page == &page || page.cursor.load() < kPageBytes || notes > kPageBytes / kUnit;
                Free(host, table, moved);
                table.Unref(page);
            }
        }
    });
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    // A busy machine makes fewer pages in that time: run on until the checks below have something to check.
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((host.made <= 100 || !held) && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    stop = true;
    for (auto& thread : threads) thread.join();
    compactor.join();
    host.pauses = false;
    std::vector<Range> left;
    for (auto& slot : slots)
        if (Range* range = slot.range.exchange(nullptr)) {
            left.push_back(*range);
            delete range;
        }
    std::printf("threads, %s reserve: %llu ranges, %u pages made, %d left, %u held full, %u wrong\n", reserve ? "with a" : "no", appended.load(), host.made.load(), host.alive.load(),
        held.load(), host.wrong.load());
    CHECK(!host.wrong && appended && held && host.made > 100);
    CHECK(Accounted(table, left));
    for (auto& range : left) Free(host, table, range);
    CHECK(Accounted(table, {}));
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// The last range of a page goes: its bytes come off before the page is used again, so the next life's count is right.
int TestLiveBeforeLastReference() {
    TestHost host;
    Table table(host, kTiny);
    std::vector<Range> first;
    for (uint32_t i = 0; i < 4; ++i) first.push_back(Take(host, table, 1024, i + 1));
    auto* page = first[0].place.page;
    Range second = Take(host, table, 64, 9);  // opens the next page
    CHECK(second.place.page != page);
    for (uint32_t i = 0; i < 3; ++i) Free(host, table, first[i]);
    // Right before the last range lets go of the page, its bytes are off already.
    uint64_t liveThen = UINT64_MAX;
    host.onStep = [&](Step step) { if (step == Step::Released) liveThen = page->live.load(); };
    Free(host, table, first[3]);
    host.onStep = {};
    CHECK(liveThen == 0 && page->live == 0 && table.IsReserve(*page) && !host.wrong);
    CHECK(Accounted(table, {second}));
    Free(host, table, second);
    table.Close();
    CHECK(!host.alive);
    return 0;
}

// The compactor is about to hold a full page. Before it does, the page's last range goes, and the page is open again. It isn't full any
// more, so the compactor leaves it alone.
int TestHoldReadsEndAfterReference() {
    TestHost host;
    Table table(host, kTiny);
    std::vector<Range> ranges;
    for (uint32_t i = 0; i < 4; ++i) ranges.push_back(Take(host, table, 1024, i + 1));
    auto* page = ranges[0].place.page;
    ranges.push_back(Take(host, table, 1024, 5));
    auto* after = ranges.back().place.page;
    bool held = table.HoldFull(*page);
    CHECK(held);
    table.Unref(*page);
    host.onStep = [&](Step step) {
        if (step != Step::HoldFull) return;
        host.onStep = {};
        for (uint32_t i = 0; i < 4; ++i) Free(host, table, ranges[i]);
        for (uint32_t i = 0; i < 4; ++i) ranges[i] = Take(host, table, 1024, i + 10);  // three fill the open page
        ENSURE(table.IsOpen(*page) && ranges[3].place.page == page && ranges[0].place.page == after);
    };
    held = table.HoldFull(*page);
    CHECK(!held && Accounted(table, ranges));
    for (auto& range : ranges) Free(host, table, range);
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// A thread reads the open page and is held up. Meanwhile the page fills up and all that was in it goes, so it is closed, reused or gone.
int TestOldPointer(bool gone) {
    TestHost host;
    Table table(host, kTiny);
    std::vector<Range> ranges;
    ranges.push_back(Take(host, table, 64, 1));
    auto* page = ranges[0].place.page;
    host.onStep = [&](Step step) {
        if (step != Step::Loaded) return;
        host.onStep = {};
        for (uint32_t i = 0; i < 4; ++i) ranges.push_back(Take(host, table, 1024, i + 2));
        ENSURE(!table.IsOpen(*page));
        if (gone) table.FillReserve();
        for (uint32_t i = 0; i < 4; ++i) Free(host, table, ranges[i]);
        ENSURE(page->taken.load() == !gone);
    };
    Range late = Take(host, table, 64, 100);
    // In its next life the old page is as good as any. Gone, it is never touched.
    CHECK(gone ? late.place.page != page : late.place.page == page && table.IsReserve(*page));
    ranges.push_back(late);
    CHECK(Accounted(table, ranges));
    for (auto& range : ranges) Free(host, table, range);
    CHECK(Accounted(table, {}));
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// A page empties and isn't wanted, since there is a reserve. Before it goes, a thread with an old pointer puts a range in it. The page
// must end up full, or nobody would ever empty it.
int TestLateRangeInUnwantedPage() {
    TestHost host;
    Table table(host, kTiny);
    std::vector<Range> ranges;
    for (uint32_t i = 0; i < 4; ++i) ranges.push_back(Take(host, table, 1024, i + 1));
    auto* page = ranges[0].place.page;
    ranges.push_back(Take(host, table, 64, 5));
    table.FillReserve();
    Range late;
    host.onStep = [&](Step step) {
        if (step != Step::Reset) return;
        host.onStep = {};
        // What Append does after it read the open page.
        ENSURE(table.TryRef(*page));
        late = {{page, page->cursor.fetch_add(64)}, 64, 6};
        page->live.fetch_add(64);
        Claim(host, late);
    };
    for (uint32_t i = 0; i < 4; ++i) Free(host, table, ranges[i]);
    ranges.push_back(late);
    CHECK(late && Accounted(table, ranges));
    const bool held = table.HoldFull(*page);
    CHECK(held);
    table.Unref(*page);
    for (auto& range : ranges) Free(host, table, range);
    CHECK(Accounted(table, {}) && host.alive == 2);
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// The page empties while it is open, and while a thread that found it full is about to change it.
int TestEmptyWhileOpen() {
    TestHost host;
    Table table(host, kTiny);
    Range a = Take(host, table, 1024, 1);
    auto* page = a.place.page;
    Free(host, table, a);
    CHECK(table.IsOpen(*page) && page->cursor == 1024 && !page->live);  // its bytes aren't used again before the page is
    std::vector<Range> ranges;
    for (uint32_t i = 0; i < 3; ++i) ranges.push_back(Take(host, table, 1024, i + 2));
    host.onStep = [&](Step step) {
        if (step != Step::Full) return;
        host.onStep = {};
        for (auto& range : ranges) Free(host, table, range);
        ENSURE(table.IsOpen(*page) && page->refs == 2);
    };
    Range b = Take(host, table, 64, 9);
    CHECK(b.place.page != page && table.IsReserve(*page) && !page->cursor);
    CHECK(Accounted(table, {b}));
    Free(host, table, b);
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// No memory for a page: the append fails, nothing is left behind, and it works again afterwards.
int TestNoMemory() {
    TestHost host;
    Table table(host, kTiny);
    std::vector<Range> ranges;
    for (uint32_t i = 0; i < 4; ++i) ranges.push_back(Take(host, table, 1024, i + 1));
    host.failing = true;
    for (int i = 0; i < 3; ++i) {
        bool failed = false;
        try {
            (void)table.Append(64);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        CHECK(failed && Accounted(table, ranges));
    }
    host.failing = false;
    ranges.push_back(Take(host, table, 64, 9));
    CHECK(Accounted(table, ranges));
    // Closed with ranges left: their pages go with them, and nothing is appended any more.
    table.Close();
    CHECK(host.alive == 2);
    bool failed = false;
    try {
        (void)table.Append(64);
    } catch (const std::logic_error&) {
        failed = true;
    }
    CHECK(failed);
    for (auto& range : ranges) Free(host, table, range);
    CHECK(!host.alive && !host.wrong);
    return 0;
}

// Whoever opens the last page there is says so. With somebody who makes the next one then, no append makes a page but the first.
int TestReserveWanted() {
    TestHost host;
    Table table(host, kTiny);
    uint32_t ahead = 0;
    host.onWanted = [&] {
        const auto before = host.made.load();
        table.FillReserve();
        ahead += host.made.load() - before;
    };
    std::vector<Range> ranges;
    for (uint32_t i = 0; i < 40; ++i) ranges.push_back(Take(host, table, 1024, i + 1));
    CHECK(host.made == 11 && ahead == 10 && host.wanted == 10);  // ten pages filled, and the reserve
    // An emptied page is the reserve as well as a new one.
    host.onWanted = {};
    host.wanted = 0;
    ranges.push_back(Take(host, table, 1024, 100));
    CHECK(host.wanted == 1);
    for (uint32_t i = 0; i < 4; ++i) Free(host, table, ranges[i]);
    for (uint32_t i = 0; i < 4; ++i) ranges[i] = Take(host, table, 1024, i + 200);
    CHECK(host.wanted == 2 && host.made == 11);
    for (auto& range : ranges) Free(host, table, range);
    table.Close();
    CHECK(!host.alive && !host.wrong);
    return 0;
}

int TestSizes() {
    using Where = SizeRule::Where;
    constexpr uint64_t MiB = 1ull << 20, G4 = 1ull << 32;
    const SizeRule card{.largest = 2048 * MiB};
    const auto is = [](const SizeRule& rule, uint64_t bytes, Where where, uint64_t rounded) {
        const auto choice = rule.Choose(bytes);
        if (choice.where == where && choice.bytes == rounded) return true;
        std::fprintf(stderr, "%llu bytes: %d, %llu\n", bytes, static_cast<int>(choice.where), choice.bytes);
        return false;
    };
    CHECK(is(card, 0, Where::Refused, 0) && is(card, 1, Where::Page, 64) && is(card, 63, Where::Page, 64) && is(card, 64, Where::Page, 64) && is(card, 65, Where::Page, 128));
    CHECK(is(card, 2 * MiB - 63, Where::Page, 2 * MiB) && is(card, 2 * MiB, Where::Page, 2 * MiB) && is(card, 2 * MiB + 1, Where::Own, 2 * MiB + 4));
    CHECK(is(card, 16 * MiB - 1, Where::Own, 16 * MiB) && is(card, 16 * MiB, Where::Own, 16 * MiB) && is(card, 16 * MiB + 1, Where::Own, 16 * MiB + 4));
    CHECK(is(card, 2048 * MiB, Where::Own, 2048 * MiB) && is(card, 2048 * MiB + 1, Where::Refused, 0));
    for (const uint64_t bytes : {G4 - 64, G4 - 63, G4 - 1, G4, G4 + 64, UINT64_MAX - 62, UINT64_MAX}) CHECK(is(card, bytes, Where::Refused, 0));
    // A device without such a limit: the arithmetic itself.
    const SizeRule wide{.largest = 1ull << 40};
    CHECK(is(wide, G4 - 64, Where::Own, G4 - 64) && is(wide, G4 - 63, Where::Own, G4 - 60) && is(wide, G4 - 1, Where::Own, G4) && is(wide, G4, Where::Own, G4)
        && is(wide, G4 + 64, Where::Own, G4 + 64) && is(wide, UINT64_MAX, Where::Refused, 0));
    const SizeRule least{.largest = 128 * MiB};
    CHECK(is(least, 128 * MiB, Where::Own, 128 * MiB) && is(least, 128 * MiB + 4, Where::Refused, 0));
    // A limit that isn't a whole word can't be passed by rounding.
    CHECK(is(SizeRule{.largest = 128 * MiB + 2}, 128 * MiB + 1, Where::Refused, 0));
    // Every object gets its own buffer.
    CHECK(is(SizeRule{.largestInPage = 0}, 10, Where::Own, 12));

    // Append itself refuses what Choose would never send, at once and without a page.
    TestHost host;
    org::ranges::PageTable<TestHost> table(host, kTiny);
    for (const uint64_t bytes : {uint64_t{0}, kTiny.largestInPage + 64, kPageBytes + 64, uint64_t{10}, G4, G4 - 64}) {
        bool refused = false;
        try {
            (void)table.Append(bytes);
        } catch (const std::logic_error&) {
            refused = true;
        }
        CHECK(refused && !host.made);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const uint32_t seconds = argc > 1 ? static_cast<uint32_t>(std::atoi(argv[1])) : 3;
    int line = TestSizes();
    if (!line) line = TestLiveBeforeLastReference();
    if (!line) line = TestHoldReadsEndAfterReference();
    if (!line) line = TestOldPointer(false);
    if (!line) line = TestOldPointer(true);
    if (!line) line = TestLateRangeInUnwantedPage();
    if (!line) line = TestEmptyWhileOpen();
    if (!line) line = TestNoMemory();
    if (!line) line = TestReserveWanted();
    if (!line) line = TestThreads(false, seconds);
    if (!line) line = TestThreads(true, seconds);
    if (line) std::fprintf(stderr, "FAILED (line %d)\n", line);
    else std::puts("ok");
    return line ? 1 : 0;
}
