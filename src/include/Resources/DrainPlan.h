#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

#include "Resources/Mover.h"

// Which blocks of one pool the mover empties. Only the choice: it reads no allocator, so a test can run it.
namespace org::relocation {

// One block of the pool, as the mover found it.
struct DrainBlock {
    uint64_t heap = 0;      // its identity
    uint64_t size = 0;
    uint64_t used = 0;      // what its allocations take
    uint64_t live = 0;      // of that, what is not on its way out already (the copies that moves left, and freed resources)
    uint32_t movable = 0;   // allocations that can move now
    bool stays = false;     // it holds something that cannot move
};

class DrainPlan {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr uint32_t kMostAtOnce = 4;   // blocks with something left to move
    static constexpr uint32_t kMostChecks = 4;   // candidates looked at closely in one plan

    // The pool's blocks that drain from now on, the emptiest first, as indices into `blocks`. A block goes on draining while nothing in
    // it has come to stay, it shrinks, and the other blocks have room for it. At most one more starts: the emptiest that fits with
    // room to spare. `check` looks at that one closely: zero lets it start, and anything else is how long to leave it alone.
    // A block that stopped shrinking is left alone for `rest`, or until something in it is freed after all: what kept it was then only
    // on its way out, such as a resource another one had just replaced.
    std::vector<uint32_t> Choose(std::span<const DrainBlock> blocks, const MoverPoolSettings& settings, uint32_t batchesWithoutProgress,
        Clock::duration rest, Clock::time_point now, const std::function<Clock::duration(uint32_t)>& check);
    // A batch takes what it can from the block.
    void NoteBatch(uint64_t heap) {
        if (const auto found = m_draining.find(heap); found != m_draining.end()) ++found->second.batches;
    }
    // The block cannot be emptied now. It takes allocations again and is left alone until then.
    void Rest(uint64_t heap, Clock::time_point until) {
        m_draining.erase(heap);
        m_resting[heap] = {.until = until};
    }

    struct Freed {
        uint64_t blocks = 0, bytes = 0;
    };
    // Draining blocks that are gone, since the plan was made.
    const Freed& FreedBlocks() const noexcept { return m_freed; }
    size_t Draining() const noexcept { return m_draining.size(); }

private:
    struct Drain {
        uint64_t size = 0;
        uint64_t leastLive = UINT64_MAX;
        uint32_t batches = 0;  // since `live` last fell. `used` follows later, as the frees wait for the GPU
    };
    std::unordered_map<uint64_t, Drain> m_draining;
    struct Resting {
        Clock::time_point until;
        uint64_t live = 0;  // over before `until` once the block's live bytes are fewer than these
    };
    std::unordered_map<uint64_t, Resting> m_resting;
    Freed m_freed;
};

} // namespace org::relocation
