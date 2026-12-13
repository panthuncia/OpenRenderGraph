#pragma once

#include <cstdint>
#include <span>

#include <rhi.h>
#include <spdlog/spdlog.h>

namespace org::relocation {

// Makes every queue the graphs use wait for the points before its next work. False when one of them could not.
inline bool SubmitWaits(std::span<const rhi::Queue> queues, std::span<const rhi::TimelinePoint> waits) {
    if (waits.empty()) return true;
    bool every = true;
    for (auto queue : queues) {
        if (!queue) continue;
        rhi::SubmitDesc submit{};
        submit.waits = {waits.data(), static_cast<uint32_t>(waits.size())};
        if (const auto result = queue.Submit({}, submit); result != rhi::Result::Ok) {
            every = false;
            spdlog::error("ORG relocation: a queue's wait for moved resources ({} points) failed: {}", waits.size(), rhi::ResultName(result));
        }
    }
    return every;
}

// The progress (everything submitted so far) of the queue that relocation copies run on (copySlot, the graphics queue), from the
// commit's queues, which are in slot order. It lives with the device, unlike the timeline of a graph's client.
inline rhi::QueueProgress QueueProgressOf(std::span<const rhi::Queue> queues, uint32_t copySlot) noexcept {
    if (copySlot >= queues.size() || !queues[copySlot]) return {};
    return queues[copySlot].Progress();
}

} // namespace org::relocation
