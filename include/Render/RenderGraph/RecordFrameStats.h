#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

// Per-frame counts of inline late batch recording, for a host's frame report (CS's stall probe). Off until the host turns them on
// (RecordFrameStats::Enable); then any thread adds to them and the host takes them once per frame (TakeAndReset).
namespace org::diagnostics {

// The thread kind that recorded an inline late batch. Committer: the thread that committed the run (the render thread in CS).
// Worker: a late recording worker. Helped: a thread that ran queued jobs before blocking, or at the frame-start join.
// ByWaiter: a thread that needed the lists and claimed the job itself. AtSubmission: the submission found nothing recorded ahead.
enum class RecordThread : uint8_t { Committer, Worker, Helped, ByWaiter, AtSubmission, kCount };
inline constexpr std::array<const char*, static_cast<size_t>(RecordThread::kCount)> kRecordThreadNames{
    "committer", "worker", "helped", "by_waiter", "at_submission"};

// Why an inline late batch was recorded instead of a kept list being submitted again (PreparedRhiExecutionBatch::InlineMiss).
// KeepOff: ORG_INLINE_KEEP=0 turned keeping off. Other: a run that matched a kept list that could not be used.
enum class RecordMiss : uint8_t {
    NotReplayable, UnstableRun, UnkeyedPassRuns, First, WasUnkeyed, SkipsChanged, UntouchedChanged, KeyChanged, KeepOff, Other, kCount
};
inline constexpr std::array<const char*, static_cast<size_t>(RecordMiss::kCount)> kRecordMissNames{"not-replayable", "unstable-run",
    "unkeyed-pass-runs", "first", "was-unkeyed", "skips-changed", "untouched-changed", "key-changed", "keep-off", "other"};

// ORG_INLINE_KEEP=0: no inline late batch keeps its list for a key; every run records it again. Read once.
inline bool InlineKeepEnabled() noexcept {
    static const bool enabled = [] {
        char* value = nullptr;
        size_t size = 0;
        const bool off = _dupenv_s(&value, &size, "ORG_INLINE_KEEP") == 0 && value && value[0] == '0';
        free(value);
        return !off;
    }();
    return enabled;
}

// One frame's counts, as TakeAndReset returns them. Times in microseconds.
struct RecordFrameCounts {
    uint64_t resolved = 0;  // inline batches resolved (kept or recorded)
    uint64_t kept = 0;      // of those, a kept list submitted again
    std::array<uint64_t, static_cast<size_t>(RecordThread::kCount)> recorded{};
    std::array<uint64_t, static_cast<size_t>(RecordThread::kCount)> recordUs{};
    uint64_t passes = 0;  // passes recorded by those batches
    std::array<uint64_t, static_cast<size_t>(RecordMiss::kCount)> misses{};
    uint64_t reprepares = 0, reprepareUs = 0;    // ORG.Host.ReprepareStaleTicket
    uint64_t ticketWaits = 0, ticketWaitUs = 0;  // ORG.Host.TicketNotReady
    uint64_t recordLateUs = 0;                   // ORG.Host.RecordLate, on the committing thread
    uint64_t revisionRecordings = 0;             // revision copies recorded on the host's thread
    std::string heaviest;                        // the batch with the longest recording: first pass, pass count, miss reason
    uint64_t heaviestUs = 0;
};

class RecordFrameStats {
public:
    enum class Counter : uint8_t { Resolved, Kept, Passes, Reprepares, ReprepareUs, TicketWaits, TicketWaitUs, RecordLateUs, RevisionRecordings, kCount };

    static bool Enabled() noexcept { return State().enabled.load(std::memory_order_relaxed); }
    static void Enable(bool a_on) noexcept { State().enabled.store(a_on, std::memory_order_relaxed); }

    static void Add(Counter a_counter, uint64_t a_value = 1) noexcept {
        State().counters[static_cast<size_t>(a_counter)].fetch_add(a_value, std::memory_order_relaxed);
    }
    static void Miss(RecordMiss a_reason) noexcept { State().misses[static_cast<size_t>(a_reason)].fetch_add(1, std::memory_order_relaxed); }

    // A batch's recording ended on this thread: its passes, its time and its name (built only when it is the frame's longest so far).
    template <class NameFn>
    static void Recorded(uint64_t a_passes, uint64_t a_us, NameFn&& a_name) {
        auto& state = State();
        const auto thread = static_cast<size_t>(CurrentThread());
        state.recorded[thread].fetch_add(1, std::memory_order_relaxed);
        state.recordUs[thread].fetch_add(a_us, std::memory_order_relaxed);
        state.counters[static_cast<size_t>(Counter::Passes)].fetch_add(a_passes, std::memory_order_relaxed);
        if (a_us <= state.heaviestUs.load(std::memory_order_relaxed)) return;
        std::scoped_lock lock(state.heaviestMutex);
        if (a_us <= state.heaviestUs.load(std::memory_order_relaxed)) return;
        state.heaviestUs.store(a_us, std::memory_order_relaxed);
        state.heaviest = a_name();
    }

    static RecordFrameCounts TakeAndReset() {
        auto& state = State();
        RecordFrameCounts out;
        const auto take = [](std::atomic<uint64_t>& a_value) { return a_value.exchange(0, std::memory_order_relaxed); };
        out.resolved = take(state.counters[static_cast<size_t>(Counter::Resolved)]);
        out.kept = take(state.counters[static_cast<size_t>(Counter::Kept)]);
        out.passes = take(state.counters[static_cast<size_t>(Counter::Passes)]);
        out.reprepares = take(state.counters[static_cast<size_t>(Counter::Reprepares)]);
        out.reprepareUs = take(state.counters[static_cast<size_t>(Counter::ReprepareUs)]);
        out.ticketWaits = take(state.counters[static_cast<size_t>(Counter::TicketWaits)]);
        out.ticketWaitUs = take(state.counters[static_cast<size_t>(Counter::TicketWaitUs)]);
        out.recordLateUs = take(state.counters[static_cast<size_t>(Counter::RecordLateUs)]);
        out.revisionRecordings = take(state.counters[static_cast<size_t>(Counter::RevisionRecordings)]);
        for (size_t i = 0; i < out.recorded.size(); ++i) {
            out.recorded[i] = take(state.recorded[i]);
            out.recordUs[i] = take(state.recordUs[i]);
        }
        for (size_t i = 0; i < out.misses.size(); ++i) out.misses[i] = take(state.misses[i]);
        std::scoped_lock lock(state.heaviestMutex);
        out.heaviestUs = state.heaviestUs.exchange(0, std::memory_order_relaxed);
        out.heaviest = std::move(state.heaviest);
        state.heaviest.clear();
        return out;
    }

    // The kind of thread that records inline batches until the scope ends (RecordThread). Unmarked threads are the committer.
    class ThreadScope {
    public:
        explicit ThreadScope(RecordThread a_kind) noexcept : m_previous(std::exchange(CurrentThread(), a_kind)) {}
        ~ThreadScope() { CurrentThread() = m_previous; }
        ThreadScope(const ThreadScope&) = delete;
        ThreadScope& operator=(const ThreadScope&) = delete;

    private:
        RecordThread m_previous;
    };

    // Microseconds from construction to destruction, added to a counter when the stats are on.
    class Timer {
    public:
        explicit Timer(Counter a_counter) noexcept : m_counter(a_counter), m_on(Enabled()) {
            if (m_on) m_start = std::chrono::steady_clock::now();
        }
        ~Timer() {
            if (m_on) Add(m_counter, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - m_start).count()));
        }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;

    private:
        Counter m_counter;
        bool m_on;
        std::chrono::steady_clock::time_point m_start{};
    };

private:
    struct Shared {
        std::atomic<bool> enabled{false};
        std::array<std::atomic<uint64_t>, static_cast<size_t>(Counter::kCount)> counters{};
        std::array<std::atomic<uint64_t>, static_cast<size_t>(RecordThread::kCount)> recorded{};
        std::array<std::atomic<uint64_t>, static_cast<size_t>(RecordThread::kCount)> recordUs{};
        std::array<std::atomic<uint64_t>, static_cast<size_t>(RecordMiss::kCount)> misses{};
        std::atomic<uint64_t> heaviestUs{0};
        std::mutex heaviestMutex;
        std::string heaviest;
    };
    static Shared& State() noexcept {
        static Shared state;
        return state;
    }
    static RecordThread& CurrentThread() noexcept {
        thread_local RecordThread kind = RecordThread::Committer;
        return kind;
    }
};

}  // namespace org::diagnostics
