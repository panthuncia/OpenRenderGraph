#include "Resources/DrainPlan.h"

#include <algorithm>

namespace org::relocation {

std::vector<uint32_t> DrainPlan::Choose(std::span<const DrainBlock> blocks, const MoverPoolSettings& settings, uint32_t batchesWithoutProgress,
    Clock::duration rest, Clock::time_point now, const std::function<Clock::duration(uint32_t)>& check) {
    std::unordered_map<uint64_t, uint32_t> byHeap;
    byHeap.reserve(blocks.size());
    for (uint32_t i = 0; i < blocks.size(); ++i) byHeap.emplace(blocks[i].heap, i);
    std::erase_if(m_resting, [&](const auto& entry) {
        const auto found = byHeap.find(entry.first);
        return found == byHeap.end() || entry.second.until <= now || blocks[found->second].live < entry.second.live;
    });

    // What goes on draining.
    for (auto it = m_draining.begin(); it != m_draining.end();) {
        auto& drain = it->second;
        const auto found = byHeap.find(it->first);
        if (found == byHeap.end()) {
            ++m_freed.blocks;
            m_freed.bytes += drain.size;
            it = m_draining.erase(it);
            continue;
        }
        const auto& block = blocks[found->second];
        if (block.live < drain.leastLive) {
            drain.leastLive = block.live;
            drain.batches = 0;
        }
        const bool stuck = drain.batches >= batchesWithoutProgress;
        if (stuck) m_resting[it->first] = {.until = now + rest, .live = drain.leastLive};
        it = stuck || block.stays ? m_draining.erase(it) : std::next(it);
    }

    // The room in the blocks that stay. A block with nothing in it is no room: a move that filled it would keep it from being freed.
    uint64_t size = 0, free = 0, room = 0, need = 0;
    uint32_t active = 0;
    std::vector<uint32_t> draining, candidates;
    for (uint32_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        if (!block.used) continue;
        const uint64_t blockFree = block.size - (std::min)(block.used, block.size);
        size += block.size;
        free += blockFree;
        if (m_draining.contains(block.heap)) {
            draining.push_back(i);
            need += block.live;
            active += block.movable ? 1 : 0;
            continue;
        }
        room += blockFree;
        if (!block.stays && block.movable && !m_resting.contains(block.heap)
            && static_cast<double>(block.live) <= settings.maxFill * static_cast<double>(block.size))
            candidates.push_back(i);
    }
    const auto emptierFirst = [&](uint32_t a, uint32_t b) { return blocks[a].live != blocks[b].live ? blocks[a].live < blocks[b].live : blocks[a].heap < blocks[b].heap; };
    std::ranges::sort(draining, emptierFirst);
    // Others filled the room meanwhile. The fullest block takes allocations again.
    while (need > room && !draining.empty()) {
        const auto& block = blocks[draining.back()];
        need -= block.live;
        room += block.size - (std::min)(block.used, block.size);
        active -= block.movable ? 1 : 0;
        m_draining.erase(block.heap);
        draining.pop_back();
    }

    // One more.
    if (active >= kMostAtOnce || static_cast<double>(free) < settings.startFreeFraction * static_cast<double>(size)) return draining;
    std::ranges::sort(candidates, emptierFirst);
    uint32_t checks = 0;
    for (const auto i : candidates) {
        const auto& block = blocks[i];
        const uint64_t roomAfter = room - (block.size - (std::min)(block.used, block.size));
        if (static_cast<double>(need + block.live) * (1.0 + settings.spare) > static_cast<double>(roomAfter)) continue;
        if (checks++ == kMostChecks) break;
        if (const auto wait = check(i); wait > Clock::duration::zero()) {
            m_resting[block.heap] = {.until = now + wait};
            continue;
        }
        m_draining.emplace(block.heap, Drain{.size = block.size, .leastLive = block.live});
        draining.insert(std::ranges::upper_bound(draining, i, emptierFirst), i);
        break;
    }
    return draining;
}

} // namespace org::relocation
