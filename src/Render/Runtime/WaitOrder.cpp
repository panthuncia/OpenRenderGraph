#include "Render/Runtime/WaitOrder.h"

#if ORG_ENABLE_WAIT_ORDER_CHECK

#include <BasicTelemetry/Telemetry.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <string>

namespace org::runtime {

namespace {
std::atomic<bool (*)() noexcept> g_inEarlyJob{nullptr};
std::atomic<void (*)(std::string_view)> g_violation{nullptr};
thread_local int t_sequencer = 0;
}

void SetWaitOrderHooks(const WaitOrderHooks& hooks) noexcept {
    g_inEarlyJob.store(hooks.inEarlyJob, std::memory_order_release);
    g_violation.store(hooks.violation, std::memory_order_release);
}

void detail::NoteSequencer(int change) noexcept { t_sequencer += change; }

void NoteLateWait(const char* what) noexcept {
    const auto inEarlyJob = g_inEarlyJob.load(std::memory_order_acquire);
    const bool early = inEarlyJob && inEarlyJob();
    if (t_sequencer <= 0 && !early) return;
    basic_telemetry::AddCounter("ORG.WaitOrder.Violations");
    try {
        std::string message = "a thread waits for ";
        message.append(what);
        message.append(t_sequencer > 0 ? " while it holds the sequencer" : " in a job that the frame's submission waits for");
        if (const auto violation = g_violation.load(std::memory_order_acquire)) violation(message);
        else spdlog::error("ORG wait order: {}", message);
    } catch (...) {
    }
}

} // namespace org::runtime

#endif
