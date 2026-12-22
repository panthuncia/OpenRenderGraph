// Which blocks of a pool the mover empties. No device.

#include "Resources/DrainPlan.h"
#include "TestSupport.h"

#include <algorithm>
#include <random>
#include <set>

using org::relocation::DrainBlock;
using org::relocation::DrainPlan;
using org::relocation::MoverPoolSettings;
using Clock = DrainPlan::Clock;

namespace {
constexpr uint32_t kTries = 3;
constexpr auto kRest = std::chrono::seconds(30);
const auto kFine = [](uint32_t) { return Clock::duration::zero(); };

DrainBlock Block(uint64_t heap, uint64_t used, uint64_t size = 100) { return {.heap = heap, .size = size, .used = used, .live = used, .movable = used ? 1u : 0u}; }
// The heaps that drain.
std::vector<uint64_t> Heaps(DrainPlan& plan, const std::vector<DrainBlock>& blocks, const MoverPoolSettings& settings = {}, Clock::time_point now = {},
    const std::function<Clock::duration(uint32_t)>& check = kFine) {
    std::vector<uint64_t> heaps;
    for (const auto index : plan.Choose(blocks, settings, kTries, kRest, now, check)) heaps.push_back(blocks[index].heap);
    return heaps;
}
using List = std::vector<uint64_t>;

int TestStart() {
    {  // a tenth free, and one block can go only when the others take it with room to spare
        DrainPlan plan;
        CHECK(Heaps(plan, {Block(1, 95), Block(2, 95), Block(3, 90)}).empty());  // 20 of 300
        CHECK(Heaps(plan, {Block(1, 80), Block(2, 80), Block(3, 35)}).empty());  // 35 needs 43.75, and the others have 40
        CHECK(Heaps(plan, {Block(1, 80), Block(2, 80), Block(3, 32)}) == List{3});
    }
    {  // an empty block is no room, and not one to empty
        DrainPlan plan;
        CHECK(Heaps(plan, {Block(1, 90), Block(2, 50), Block(3, 0)}).empty());
    }
    {  // what stays, whatever it is, keeps its block out, and so does the pool's own limit on how full one may be
        DrainPlan plan;
        auto pinned = Block(1, 5);
        pinned.stays = true;
        CHECK(Heaps(plan, {pinned, Block(2, 10), Block(3, 20), Block(4, 60)}) == List{2});
        DrainPlan half;
        CHECK(Heaps(half, {Block(1, 60), Block(2, 0), Block(3, 60), Block(4, 5, 500)}, {.maxFill = 0.005}).empty());
    }
    {  // a held block is looked at again after its wait, and the next one goes meanwhile
        DrainPlan plan;
        const std::vector<DrainBlock> blocks{Block(1, 10), Block(2, 20), Block(3, 80), Block(4, 80)};
        const auto held = [](uint32_t index) -> Clock::duration { return index == 0 ? std::chrono::seconds(2) : Clock::duration::zero(); };
        CHECK(Heaps(plan, blocks, {}, Clock::time_point{}, held) == List{2});
        CHECK(Heaps(plan, blocks, {}, Clock::time_point{std::chrono::seconds(1)}) == List{2});
        CHECK(Heaps(plan, blocks, {}, Clock::time_point{std::chrono::seconds(3)}) == List({1, 2}));
    }
    return 0;
}

int TestGoesOn() {
    {  // it needs no spare room to go on, stops when something comes to stay, and starts no second one without room for both
        DrainPlan plan;
        CHECK(Heaps(plan, {Block(1, 80), Block(2, 80), Block(3, 32)}) == List{3});
        CHECK(Heaps(plan, {Block(1, 85), Block(2, 85), Block(3, 30)}) == List{3});
        CHECK(Heaps(plan, {Block(1, 90), Block(2, 85), Block(3, 30)}).empty());
    }
    {
        DrainPlan plan;
        CHECK(Heaps(plan, {Block(1, 50), Block(2, 80), Block(3, 10)}) == List{3});
        auto pinned = Block(3, 10);
        pinned.stays = true;
        CHECK(Heaps(plan, {Block(1, 90), Block(2, 85), pinned}).empty());
    }
    {  // a block that rests because nothing left it drains again once something does
        DrainPlan plan;
        std::vector<DrainBlock> blocks{Block(1, 50), Block(2, 90), Block(3, 10)};
        CHECK(Heaps(plan, blocks) == List{3});
        for (uint32_t i = 0; i < kTries; ++i) plan.NoteBatch(3);
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}).empty());
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}).empty());
        blocks[2].live = 9;
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}) == List{3});
        plan.Rest(3, Clock::time_point{kRest});
        blocks[2].live = 8;
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}).empty());
    }
    {  // batches that take nothing out of it end it, and it rests; one that does starts the count again
        DrainPlan plan;
        std::vector<DrainBlock> blocks{Block(1, 50), Block(2, 90), Block(3, 10)};
        const auto stay = [&](uint64_t heap) { return Heaps(plan, blocks) == List{heap}; };
        CHECK(stay(3));
        for (uint32_t i = 0; i + 1 < kTries; ++i) plan.NoteBatch(3);
        blocks[2].live = 9;  // what moved is not freed yet
        CHECK(stay(3));
        for (uint32_t i = 0; i + 1 < kTries; ++i) plan.NoteBatch(3);
        CHECK(stay(3));
        plan.NoteBatch(3);
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}).empty());
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}, Clock::time_point{kRest}) == List{3});
        // Everything moved, and the last frees are behind the GPU: it waits, however long.
        blocks[2].live = blocks[2].movable = 0;
        CHECK(stay(3));
        blocks.pop_back();
        CHECK(Heaps(plan, blocks, {.maxFill = 0.4}).empty() && plan.FreedBlocks().blocks == 1 && plan.FreedBlocks().bytes == 100);
    }
    return 0;
}

// A pool that allocates, frees and moves at random, in sizes where space is all that counts. What drains always fits elsewhere, and once
// nothing changes any more the pool ends with nothing left that could go.
int TestRandom(uint32_t seed) {
    std::mt19937 random(seed);
    const auto below = [&](uint32_t limit) { return random() % limit; };
    struct State {
        uint64_t heap;
        uint32_t used;
    };
    constexpr uint32_t kSize = 64;
    std::vector<State> blocks;
    uint64_t nextHeap = 1;
    DrainPlan plan;
    MoverPoolSettings settings{.startFreeFraction = 0.10};
    std::set<uint64_t> draining;
    const auto place = [&](bool move) {
        for (auto& block : blocks)
            if (block.used && block.used < kSize && !draining.contains(block.heap)) {
                ++block.used;
                return true;
            }
        if (move) return false;
        blocks.push_back({nextHeap++, 1});
        return true;
    };
    Clock::time_point now{};
    const auto step = [&]() -> int {
        now += std::chrono::milliseconds(250);
        std::vector<DrainBlock> seen;
        for (const auto& block : blocks) seen.push_back(Block(block.heap, block.used, kSize));
        const auto chosen = plan.Choose(seen, settings, kTries, kRest, now, kFine);
        draining.clear();
        uint64_t need = 0, room = 0;
        for (const auto index : chosen) draining.insert(seen[index].heap);
        for (const auto& block : seen) (draining.contains(block.heap) ? need : room) += draining.contains(block.heap) ? block.used : kSize - block.used;
        CHECK(chosen.size() <= DrainPlan::kMostAtOnce && (chosen.empty() || need <= room));
        uint32_t moves = 8;
        for (const auto index : chosen) {
            plan.NoteBatch(seen[index].heap);
            auto& block = *std::ranges::find(blocks, seen[index].heap, &State::heap);
            for (; moves && block.used; --moves, --block.used) CHECK(place(true));
        }
        std::erase_if(blocks, [](const State& block) { return !block.used; });
        return 0;
    };
    for (int i = 0; i < 400; ++i) {
        const bool grow = (i / 50) % 2 == 0;
        for (uint32_t n = below(40); n--;) {
            if (grow || blocks.empty() || below(4) == 0) (void)place(false);
            else if (auto& block = blocks[below(static_cast<uint32_t>(blocks.size()))]; block.used) --block.used;
        }
        std::erase_if(blocks, [](const State& block) { return !block.used; });
        if (const int line = step()) return line;
    }
    for (int i = 0; i < 400; ++i)
        if (const int line = step()) return line;
    CHECK(draining.empty());
    uint64_t used = 0;
    uint32_t least = kSize;
    for (const auto& block : blocks) {
        used += block.used;
        least = (std::min)(least, block.used);
    }
    const uint64_t free = blocks.size() * kSize - used;
    if (blocks.size() > 1 && free * 10 >= blocks.size() * kSize) CHECK(least * 1.25 > static_cast<double>(free - (kSize - least)));
    CHECK(plan.FreedBlocks().blocks > 0);
    return 0;
}
} // namespace

int main() {
    if (const int line = TestStart()) return line;
    if (const int line = TestGoesOn()) return line;
    for (uint32_t seed = 1; seed <= 200; ++seed)
        if (const int line = TestRandom(seed)) {
            std::fprintf(stderr, "seed %u\n", seed);
            return line;
        }
    std::puts("which blocks drain: ok");
    return 0;
}
