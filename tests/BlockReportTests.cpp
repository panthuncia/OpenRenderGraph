// What a block report says would be released (relocation::PlanReleases), on blocks made up here. No device.

#include "Resources/BlockReport.h"
#include "TestSupport.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using org::relocation::BlockReport;
using Stays = BlockReport::Stays;
using Fate = BlockReport::Fate;

namespace {

constexpr uint64_t MiB = 1ull << 20;

struct Report : BlockReport {
    // A block of 64 MiB whose residents lie one after the other.
    BlockReport::Block& AddBlock(uint32_t pool = 0, uint64_t size = 64 * MiB) {
        blocks.push_back({.pool = pool, .size = size});
        return blocks.back();
    }
    BlockReport::Resident& Put(std::string_view family, uint64_t size, Stays stays = Stays::No) {
        auto& block = blocks.back();
        auto known = std::ranges::find_if(families, [&](const auto& entry) { return entry.name == family; });
        if (known == families.end()) known = families.insert(families.end(), {.name = std::string(family)});
        const uint64_t offset = block.residents.empty() ? 0 : block.residents.back().offset + block.residents.back().size;
        block.residents.push_back({.family = static_cast<uint32_t>(known - families.begin()), .name = std::string(family) + std::to_string(block.residents.size()),
            .offset = offset, .size = size, .alignment = 65536, .stays = stays});
        block.used += size;
        return block.residents.back();
    }
    // Free space of this size, then something that is never moved, so holes don't join.
    void Hole(uint64_t size) {
        Put("wall", 1 * MiB, Stays::Pinned).offset += size;
    }
    const BlockReport::Family& Of(std::string_view family) const { return *std::ranges::find_if(families, [&](const auto& entry) { return entry.name == family; }); }
    bool Says(std::string_view text) const {
        return std::ranges::any_of(Lines(), [&](const std::string& line) { return line.find(text) != std::string::npos; });
    }
};

// Three blocks with 12, 54 and 58 MiB in use: the 8 and the 4 MiB of the first fit into the holes of 10 and 6 MiB.
int TestSparseBlock() {
    Report report;
    report.AddBlock();
    report.Put("small", 4 * MiB);
    report.Put("small", 8 * MiB);
    report.AddBlock();
    report.Put("large", 54 * MiB);
    report.AddBlock();
    report.Put("large", 58 * MiB);
    org::relocation::PlanReleases(report);
    CHECK(report.now.blocks == 1 && report.now.bytes == 64 * MiB && report.blocks[0].now == Fate::Released);
    CHECK(report.blocks[1].now == Fate::Takes && report.blocks[2].now == Fate::Takes && report.failedPlacements.empty());
    CHECK(report.blocks[0].largestHole == 52 * MiB && report.blocks[1].largestHole == 10 * MiB);
    return 0;
}

// As much free space in four holes of 4 MiB takes no 8 MiB. And an old version that a sleeping pass keeps holds the whole block. Both
// causes are told, each alone and together.
int TestBothCauses() {
    Report report;
    report.AddBlock();
    report.Put("window", 8 * MiB);
    report.AddBlock();
    report.Put("large", 40 * MiB, Stays::Pinned);
    for (int i = 0; i < 4; ++i) report.Hole(4 * MiB);
    report.AddBlock(1);
    report.Put("window", 4 * MiB);
    auto& replica = report.Put("history", 4 * MiB, Stays::Kept);
    replica.keepers.push_back({"epoch 3's kept recordings (not run for 900 frames)"});
    replica.unknownKeepers = 2;
    replica.leftSeconds = 15;
    report.AddBlock(1);
    report.Put("large", 40 * MiB, Stays::Pinned);
    org::relocation::PlanReleases(report);
    CHECK(report.now.blocks == 0 && report.blocks[0].now == Fate::NoHole && report.blocks[2].now == Fate::Blocked);
    CHECK(report.failedPlacements.size() == 1 && report.failedPlacements[0].block == 0 && report.failedPlacements[0].largestHole == 4 * MiB);
    CHECK(report.ifKeptLetGo.blocks == 1 && report.ifWritten.blocks == 0 && report.ifAll.blocks == 2);
    CHECK(report.unknownBytes == 4 * MiB && report.oldestLeftSeconds == 15);
    CHECK(report.Says("'window0' (window, 8.00 MB) fits nowhere: the largest hole elsewhere is 4.00 MB"));
    CHECK(report.Says("'history1' (history) 4.00 MB left behind, still kept by epoch 3's kept recordings (not run for 900 frames), 2 nobody named, for 15.0 s"));
    return 0;
}

// What each family's moves would release besides today's, and what no move of written memory changes.
int TestFamilies() {
    Report report;
    report.AddBlock();
    report.Put("history", 10 * MiB, Stays::Written);
    report.AddBlock();
    report.Put("history", 4 * MiB, Stays::Written);
    report.Put("geometry", 8 * MiB, Stays::Written);
    report.AddBlock();
    report.Put("geometry", 22 * MiB, Stays::Written);
    report.Put("engine", 1 * MiB, Stays::NoPolicy);
    report.AddBlock();
    report.Put("streamed", 16 * MiB);
    report.AddBlock();
    report.Put("targets", 20 * MiB, Stays::Pinned);
    org::relocation::PlanReleases(report);
    CHECK(report.now.blocks == 1 && report.blocks[3].now == Fate::Released);
    // Alone, the histories empty the first block. The second needs the geometry too.
    CHECK(report.Of("history").releasedIfWritten == 1 && report.Of("history").releasedIfWrittenBytes == 64 * MiB);
    CHECK(report.Of("geometry").releasedIfWritten == 0 && report.Of("streamed").releasedIfWritten == 0);
    // The pinned targets are alone in their block, and the engine's block has room for them beside the streamed ones.
    CHECK(report.Of("targets").releasedIfPinned == 1 && report.Of("targets").releasedIfPinnedBytes == 64 * MiB && report.Of("history").releasedIfPinned == 0);
    CHECK(report.ifWritten.blocks == 3 && report.blocks[2].ifWritten != Fate::Released);
    CHECK(report.Of("geometry").blocks == 2 && report.Of("geometry").bytes == 30 * MiB);
    CHECK(report.ifAll.blocks == 3);  // 81 MiB need two
    CHECK(report.Says("'engine1' (engine) 1.00 MB no policy"));
    return 0;
}

// Idle storage and empty blocks are told apart from what is in use, a hold doesn't count as a reason to keep the block, and what only
// waits for the GPU is free. Pools don't take from each other.
int TestKinds() {
    Report report;
    report.AddBlock();
    report.AddBlock();
    report.Put("cache", 30 * MiB, Stays::Idle).keepers.push_back({"the window pool", org::relocation::Keep::Idle});
    report.AddBlock();
    auto& held = report.Put("window", 5 * MiB, Stays::Held);
    held.holds[static_cast<size_t>(org::relocation::HoldReason::Upload)] = 1;
    report.AddBlock();
    report.Put("window", 60 * MiB, Stays::UntilGpuDone);
    report.Put("large", 4 * MiB, Stays::Pinned);
    report.AddBlock(1);
    report.Put("window", 2 * MiB);
    org::relocation::PlanReleases(report);
    CHECK(report.empty.blocks == 1 && report.blocks[0].now == Fate::Empty);
    CHECK(report.blocks[2].now == Fate::Released && report.blocks[3].now == Fate::Blocked);  // which takes the window
    CHECK(report.blocks[4].now == Fate::NoHole && report.failedPlacements.size() == 1 && report.failedPlacements[0].largestHole == 0);
    CHECK(report.now.blocks == 1 && report.ifIdleTrimmed.blocks == 2 && report.blocks[1].now == Fate::Blocked);
    CHECK(report.Says("'cache0' (cache) 30.00 MB idle in a pool by the window pool"));
    CHECK(report.Says("held by upload: 1 allocations, 5.0 MB"));
    return 0;
}

// An allocation is placed at its alignment.
int TestAlignment() {
    Report report;
    report.AddBlock();
    report.Put("buffer", 4 * MiB).alignment = 4 * MiB;
    report.AddBlock();
    report.Put("large", 57 * MiB, Stays::Pinned);
    org::relocation::PlanReleases(report);
    CHECK(report.blocks[0].now == Fate::Released);  // at 60 MiB
    report.blocks[1].residents[0].size = report.blocks[1].used = 61 * MiB - 65536;
    org::relocation::PlanReleases(report);
    CHECK(report.blocks[0].now == Fate::NoHole);
    return 0;
}

// A buffer stays while the mover leaves buffers, and a texture another API holds stays always. In blocks of their own, the block
// with them and a movable texture is released; with the pinned and written textures apart too, more go.
int TestFixedApart() {
    Report report;
    report.AddBlock();
    report.Put("texture", 8 * MiB);
    report.Put("buffer", 1 * MiB).buffer = true;
    report.Put("engine", 2 * MiB, Stays::NativeHandle);
    report.AddBlock();
    report.Put("texture", 6 * MiB);
    report.Put("target", 6 * MiB, Stays::Written);
    report.AddBlock();
    report.Put("pinned", 50 * MiB, Stays::Pinned);
    report.AddBlock(5);
    report.blocks.back().groupPool = true;
    report.Put("buffer", 1 * MiB).buffer = true;
    org::relocation::PlanReleases(report);
    CHECK(report.now.blocks == 0 && report.ifFixedApart.blocks == 1 && report.ifOnlyMovable.blocks >= 2);
    CHECK(report.sharedBlocks == 3 && report.sharedKinds[static_cast<size_t>(BlockReport::Kind::Buffer)].count == 1);
    CHECK(report.sharedKinds[static_cast<size_t>(BlockReport::Kind::Moves)].blocks == 2);
    CHECK(report.Says("shared blocks: 3 blocks"));
    report.buffersMove = true;
    org::relocation::PlanReleases(report);
    CHECK(report.blocks[0].now == Fate::Blocked);
    return 0;
}

// About what a game session holds. How long the plan takes is printed, not checked.
int TestLarge() {
    Report report;
    uint64_t seed = 12345;
    const auto next = [&](uint64_t most) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return (seed >> 33) % most;
    };
    constexpr Stays kinds[]{Stays::No, Stays::Written, Stays::Written, Stays::Pinned};
    for (int b = 0; b < 120; ++b) {
        report.AddBlock(static_cast<uint32_t>(b % 4));
        uint64_t offset = 0;
        while (true) {
            const uint64_t size = (1 + next(32)) * (next(8) ? 65536 : MiB);
            offset += next(3) ? 0 : (1 + next(16)) * 65536;
            if (offset + size > 60 * MiB) break;
            report.Put("family " + std::to_string(next(40)), size, next(20) ? kinds[next(2)] : kinds[next(4)]).offset = offset;
            offset += size;
        }
    }
    size_t residents = 0;
    for (const auto& block : report.blocks) residents += block.residents.size();
    org::relocation::PlanReleases(report);
    std::printf("%zu residents in %zu blocks of %zu families: planned in %.2f ms, %u released, %u if written\n", residents, report.blocks.size(),
        report.families.size(), report.planMilliseconds, report.now.blocks, report.ifWritten.blocks);
    CHECK(report.ifAll.blocks > 0);
    return 0;
}

}  // namespace

int main() {
    for (const auto test : {TestSparseBlock, TestBothCauses, TestFamilies, TestKinds, TestAlignment, TestFixedApart, TestLarge})
        if (const int line = test()) return line;
    return 0;
}
