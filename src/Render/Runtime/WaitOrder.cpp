#include "Render/Runtime/WaitOrder.h"

#if ORG_ENABLE_WAIT_ORDER_CHECK

#include <BasicTelemetry/Telemetry.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <string>

namespace org::runtime {

namespace {
std::atomic<WaitOrderViolation> g_violation{nullptr};
thread_local int t_sequencer = 0;
}

void SetWaitOrderViolation(WaitOrderViolation violation) noexcept { g_violation.store(violation, std::memory_order_release); }

void detail::NoteSequencer(int change) noexcept { t_sequencer += change; }

void NoteLateWait(const char* what) noexcept {
    if (t_sequencer <= 0) return;
    basic_telemetry::AddCounter("ORG.WaitOrder.Violations");
    try {
        std::string message = "a thread waits for ";
        message.append(what).append(" while it holds the sequencer");
        if (const auto violation = g_violation.load(std::memory_order_acquire)) violation(message);
        else spdlog::error("ORG wait order: {}", message);
    } catch (...) {
    }
}

} // namespace org::runtime

#endif
