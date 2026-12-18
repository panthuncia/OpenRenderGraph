#pragma once

#include <atomic>
#include <cstdint>
#include <string_view>

namespace org {

// The recording of inline late batches that the committing thread resolved (RenderGraph::Impl::ResolvePersistentTicketLate)
// and left for another thread. Whichever thread claims it first records it: a late recorder's worker, the committing thread
// before it blocks, or a thread that needs the lists and found nobody on it (JoinLateRecording).
class LateRecordingJob {
public:
    virtual ~LateRecordingJob() = default;
    // Claims it for this thread. False when another thread has.
    bool TryClaim() noexcept {
        uint8_t queued = kQueued;
        return m_state.compare_exchange_strong(queued, kRunning, std::memory_order_acq_rel);
    }
    // After TryClaim returned true: records it, then marks it done and wakes its waiters. What the recording wrote is visible to
    // a thread that sees it done.
    void RunClaimed() noexcept {
        Record();
        m_state.store(kDone, std::memory_order_release);
        m_state.notify_all();
    }
    bool Queued() const noexcept { return m_state.load(std::memory_order_acquire) == kQueued; }
    bool Done() const noexcept { return m_state.load(std::memory_order_acquire) == kDone; }
    // Waits for the thread that claimed it.
    void Wait() const noexcept {
        for (auto state = m_state.load(std::memory_order_acquire); state != kDone; state = m_state.load(std::memory_order_acquire))
            m_state.wait(state, std::memory_order_acquire);
    }

protected:
    virtual void Record() noexcept = 0;

private:
    static constexpr uint8_t kQueued = 0, kRunning = 1, kDone = 2;
    std::atomic<uint8_t> m_state{kQueued};
};

// For a thread that needs the job's lists (the submission's Gather, an abandon): waits for it to be done. A job no thread has
// claimed yet is claimed and recorded here at once (ORG.LateRecord.ByWaiter), so a thread never waits on a job that no thread
// will run. Counts the wait (ORG.LateRecord.JoinWaits, ORG.LateRecord.JoinWaitUs).
void JoinLateRecording(LateRecordingJob& a_job) noexcept;

// Called with a description of the fallback when strict late recording is on (SetLateRecordingStrict). It should end the process.
using LateRecordingFallbackHandler = void (*)(std::string_view a_what);
// Strict late recording: an inline late batch must be recorded by a late recording job. A batch recorded at its submission, or on
// the committing thread because one of its passes does not opt in to workers, is a logic error and a_handler is called with what
// happened. Null turns it off; a fallback is then only counted and logged once. Any thread, at setup.
void SetLateRecordingStrict(LateRecordingFallbackHandler a_handler) noexcept;
// A late batch recorded outside a late recording job (see SetLateRecordingStrict). Counts ORG.LateRecord.Fallbacks.
void NoteLateRecordingFallback(std::string_view a_what) noexcept;

} // namespace org
