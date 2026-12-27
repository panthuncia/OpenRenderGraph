#pragma once

#include <mutex>
#include <string_view>

// The order of a frame's waits, and a check of it.
//
// A frame's work goes one way: the application's own jobs, then the culls and the late recordings that read what those jobs made, then
// the submission thread, then the GPU. Queued GPU work may itself wait for a value those jobs lead to. So a thread
// waits only for stages before its own, and it never waits for late recording, the submission thread or the GPU while it holds the
// runtime's sequencer, which any thread that submits work takes.
//
// With ORG_ENABLE_WAIT_ORDER_CHECK, NoteLateWait reports a wait that breaks this, whether or not it would have blocked this time.
// Without it, everything here is a plain mutex and empty calls.
#ifndef ORG_ENABLE_WAIT_ORDER_CHECK
#define ORG_ENABLE_WAIT_ORDER_CHECK 0
#endif

namespace org::runtime {

struct WaitOrderHooks {
    // Whether the calling thread is in a job the frame's later stages wait for. Null: never.
    bool (*inEarlyJob)() noexcept = nullptr;
    // Called with what went wrong, on the waiting thread, before it waits. Null: it is logged.
    void (*violation)(std::string_view message) = nullptr;
};

#if ORG_ENABLE_WAIT_ORDER_CHECK
// At setup, before the threads it concerns run.
void SetWaitOrderHooks(const WaitOrderHooks& hooks) noexcept;
// Ahead of a wait for late recording, for the submission thread or for the GPU. `what` names the wait.
void NoteLateWait(const char* what) noexcept;
namespace detail {
void NoteSequencer(int change) noexcept;
}
#else
inline void SetWaitOrderHooks(const WaitOrderHooks&) noexcept {}
inline void NoteLateWait(const char*) noexcept {}
namespace detail {
inline void NoteSequencer(int) noexcept {}
}
#endif

// The sequencer's mutex (persistent::ResourceSequencer). It counts how often the calling thread holds it, for the check.
class SequencerMutex {
public:
    void lock() {
        m_mutex.lock();
        detail::NoteSequencer(1);
    }
    bool try_lock() {
        if (!m_mutex.try_lock()) return false;
        detail::NoteSequencer(1);
        return true;
    }
    void unlock() {
        detail::NoteSequencer(-1);
        m_mutex.unlock();
    }

private:
    // Recursive: an execution holds it from its admission through its submission and commit, across the admission's own calls.
    std::recursive_mutex m_mutex;
};
using SequencerLock = std::unique_lock<SequencerMutex>;

} // namespace org::runtime
