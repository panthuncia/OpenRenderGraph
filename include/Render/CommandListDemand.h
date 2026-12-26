#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace org {

// How many command lists a pool keeps (CommandListPool). The targets follow the highest demand of the present round and of the
// one before it, so one busy moment, such as a load, is let go again.
//
// A round is measured in finished work: it ends once kUsesPerRound times as many lists came back as the pool owns. So a list
// that is let go and then made again costs one creation for every kUsesPerRound uses at most, and a pool that does nothing
// keeps its lists.
class CommandListDemand {
public:
    // Idle lists kept beyond the most that one generation asked for.
    static constexpr size_t kWarmSlack = 2;
    static constexpr uint64_t kUsesPerRound = 16;

    // One generation asks for this many lists.
    void NoteAsked(size_t count) noexcept { m_present.asked = (std::max)(m_present.asked, count); }
    // The pool needs to own this many lists: those out and in flight, or those it had to make for want of a usable one.
    void NoteNeeded(size_t count) noexcept { m_present.needed = (std::max)(m_present.needed, count); }
    // Lists came back, and the GPU is done with them. owned: every list of the pool. busy: those still out or in flight.
    void NoteReturned(size_t count, size_t owned, size_t busy) noexcept {
        m_returned += count;
        if (m_returned < kUsesPerRound * (std::max<size_t>)(owned, 1)) return;
        m_returned = 0;
        m_before = m_present;
        m_present = {0, busy};
    }

    // The most that one generation asked for. 0 before the first one.
    size_t Asked() const noexcept { return (std::max)(m_present.asked, m_before.asked); }
    // Lists to have idle for the next generation.
    size_t ReadyTarget() const noexcept { return Asked() ? Asked() + kWarmSlack : 0; }
    // Lists to own, the ones still in flight included.
    size_t CapacityTarget() const noexcept {
        return (std::max)({m_present.needed, m_before.needed, ReadyTarget()});
    }

private:
    struct Peaks {
        size_t asked = 0;
        size_t needed = 0;
    };
    Peaks m_present;
    Peaks m_before;
    uint64_t m_returned = 0;
};

} // namespace org
