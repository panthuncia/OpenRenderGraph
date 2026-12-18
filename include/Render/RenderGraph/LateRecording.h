#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string_view>
#include <utility>

namespace org {

// The recording of inline late batches that the committing thread resolved (RenderGraph::Impl::ResolvePersistentTicketLate)
// and left for another thread. Whichever thread claims it first records it: a late recorder's worker, or a thread that needs
// the lists and found nobody on it (JoinLateRecording).
//
// A job is ready once its gates are open: inputs its passes need that the commit started but may not have finished
// (PreparedPass::WhenRecordable). A worker gets it only then, so no worker waits inside a recording.
class LateRecordingJob {
public:
    virtual ~LateRecordingJob() = default;
    // Before the job is armed: one more gate, opened once by OpenGate.
    void AddGate() noexcept { m_gates.fetch_add(1, std::memory_order_acq_rel); }
    // Any thread, once per AddGate.
    void OpenGate() noexcept {
        if (m_gates.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        auto ready = std::move(m_onReady);
        m_ready.store(true, std::memory_order_release);
        m_ready.notify_all();
        if (ready) ready();
    }
    // Once its gates are added: a_ready (may be empty) runs when the job is ready, at once when it is, on the thread that opens
    // the last gate. Only the first call arms it; a later one only makes sure it is armed.
    void Arm(std::function<void()> a_ready) noexcept {
        if (m_armed.exchange(true, std::memory_order_acq_rel)) return;
        m_onReady = std::move(a_ready);
        OpenGate();
    }
    bool Ready() const noexcept { return m_ready.load(std::memory_order_acquire); }
    // Arms the job if nobody has and waits until it is ready.
    void WaitReady() noexcept {
        Arm(nullptr);
        while (!m_ready.load(std::memory_order_acquire)) m_ready.wait(false, std::memory_order_acquire);
    }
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
    // One for the arming, then one per gate.
    std::atomic<uint32_t> m_gates{1};
    std::atomic<bool> m_armed{false}, m_ready{false};
    // Written by Arm before it opens its own gate, read by the thread that opens the last.
    std::function<void()> m_onReady;
};

// For a thread that needs the job's lists (the submission's Gather, an abandon): waits for it to be done. It first waits until
// the job is ready (its gates); a ready job no thread has claimed yet is then claimed and recorded here (ORG.LateRecord.ByWaiter),
// so a thread never waits on a job that no thread will run. Counts the wait (ORG.LateRecord.JoinWaits, ORG.LateRecord.JoinWaitUs).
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
