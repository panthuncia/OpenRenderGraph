#pragma once

namespace org::runtime {

// Whether this thread is a late recording worker: a thread other than the one that committed the run records an inline late
// batch here (LateRecordingJob). Code that reads the committing thread's state checks it.
inline bool& LateRecordingWorkerFlag() noexcept {
    static thread_local bool on = false;
    return on;
}
inline bool OnLateRecordingWorker() noexcept { return LateRecordingWorkerFlag(); }

// Marks this thread a late recording worker for as long as it lives.
class LateRecordingWorkerScope final {
public:
    LateRecordingWorkerScope() noexcept : m_previous(LateRecordingWorkerFlag()) { LateRecordingWorkerFlag() = true; }
    ~LateRecordingWorkerScope() { LateRecordingWorkerFlag() = m_previous; }
    LateRecordingWorkerScope(const LateRecordingWorkerScope&) = delete;
    LateRecordingWorkerScope& operator=(const LateRecordingWorkerScope&) = delete;

private:
    bool m_previous;
};

// Code that must run on the thread that committed the run was reached on a late recording worker: counts it
// (ORG.LateRecord.WrongThread) and logs it once per a_what. a_what must be a string literal.
void NoteOnLateRecordingWorker(const char* a_what) noexcept;

} // namespace org::runtime
