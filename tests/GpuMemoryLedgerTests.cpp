// The GPU memory ledger's checks (OpenRenderGraph/GpuMemoryLedger.h), without a device.
//
// Each test makes a ledger of its own at level 2 with no checker thread, plays tap calls at it the way BasicRHI would
// (heaps, placements, frees, allocator ranges, submissions with bake sets and use streams), runs the checks with Drain and
// reads the census. Every check has a case that must produce its finding and a legal case close to it that must not.
// The ledger is never installed as BasicRHI's tap: nothing else may call it while a test drives it.
//   --only <test>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rhi.h>
#include <spdlog/spdlog.h>

#include "OpenRenderGraph/GpuMemoryLedger.h"
#include "TestSupport.h"

namespace {

using org::GpuMemoryLedger;
using Check = GpuMemoryLedger::Check;

constexpr uint64_t kSpace = rhi::MemorySpaceId(1, 1);
constexpr uint64_t kSpaceSize = 64 * 1024;

uint64_t Object(uint32_t index) {
    return rhi::MemoryObjectId(index, 1);
}

rhi::MemoryProgress Completed(uint64_t graphics, uint64_t compute = 0, uint64_t copy = 0) {
    rhi::MemoryProgress progress;
    progress.completed = { graphics, compute, copy };
    return progress;
}

// Level 2 (the checks), nothing fatal, checks only when the test drains.
std::unique_ptr<GpuMemoryLedger> MakeLedger() {
    GpuMemoryLedger::Settings settings;
    settings.level = 2;
    settings.fatal = false;
    settings.strictCreate = false;
    settings.checkerThread = false;
    auto ledger = std::make_unique<GpuMemoryLedger>(settings);
    rhi::MemorySpace space;
    space.space = kSpace;
    space.size = kSpaceSize;
    space.kinds = 0xF;
    space.backend = "vulkan";
    ledger->SpaceCreated(space);
    return ledger;
}

void Place(GpuMemoryLedger& ledger, uint64_t object, uint64_t offset, uint64_t size, rhi::MemoryObjectKind kind, rhi::ContentLifetime content,
    const char* name, rhi::MemoryProgress progress = {}) {
    rhi::MemoryPlacement placement;
    placement.object = object;
    placement.space = kSpace;
    placement.offset = offset;
    placement.size = size;
    placement.kind = kind;
    placement.content = content;
    placement.name = name;
    placement.progress = progress;
    ledger.Placed(placement);
}

// One use in record order. The ledger takes an occupant's range from its placement, so only the object is named.
rhi::MemoryUse Use(uint64_t object, rhi::MemoryUseKind kind, uint8_t flags = 0, uint32_t call = 0, uint32_t syncBefore = 0) {
    rhi::MemoryUse use;
    use.object = object;
    use.space = kSpace;
    use.kind = kind;
    use.flags = flags;
    use.call = call;
    use.syncBefore = syncBefore;
    return use;
}

rhi::MemoryUse Barrier(uint64_t object, uint32_t call, uint8_t flags = 0, uint32_t syncBefore = 0) {
    return Use(object, rhi::MemoryUseKind::Barrier, flags, call, syncBefore);
}

struct SubmitInfo {
    rhi::QueueKind queue = rhi::QueueKind::Graphics;
    uint64_t point = 0;
    uint64_t seq = 0;
    const char* backend = "vulkan";
    const char* name = "List";
};

// One submission of one list. The bake set is every object the uses touch plus the extra bakes, sorted and once each,
// as BasicRHI's MemoryTapRecord hands it over.
void Submit(GpuMemoryLedger& ledger, const SubmitInfo& info, const std::vector<rhi::MemoryUse>& uses, std::vector<uint64_t> bakes = {}) {
    for (const auto& use : uses)
        if (use.object) bakes.push_back(use.object);
    std::sort(bakes.begin(), bakes.end());
    bakes.erase(std::unique(bakes.begin(), bakes.end()), bakes.end());
    rhi::MemoryList list;
    // The same backend list for every submission, so only the submission tells lists apart, as for a reused allocator list.
    list.list = &ledger;
    list.recording = info.seq;
    list.name = info.name;
    list.bakes = { bakes.data(), static_cast<uint32_t>(bakes.size()) };
    list.uses = { uses.data(), static_cast<uint32_t>(uses.size()) };
    rhi::MemorySubmission submission;
    submission.queue = info.queue;
    submission.point = info.point;
    submission.seq = info.seq;
    submission.backend = info.backend;
    submission.lists = { &list, 1 };
    ledger.Submitted(submission);
}

// Drains the checks and compares every check's count with the expected ones (the rest must be 0).
bool Findings(GpuMemoryLedger& ledger, std::initializer_list<std::pair<Check, uint64_t>> expected) {
    ledger.Drain();
    std::array<uint64_t, GpuMemoryLedger::kChecks> want{};
    for (const auto& [check, count] : expected) want[static_cast<size_t>(check)] = count;
    const auto census = ledger.GetCensus();
    bool same = true;
    for (size_t i = 0; i < GpuMemoryLedger::kChecks; ++i)
        if (census.findings[i] != want[i]) {
            std::fprintf(stderr, "  %s: %llu findings, expected %llu\n", GpuMemoryLedger::CheckName(static_cast<Check>(i)),
                static_cast<unsigned long long>(census.findings[i]), static_cast<unsigned long long>(want[i]));
            same = false;
        }
    return same;
}

constexpr auto kBuffer = rhi::MemoryObjectKind::Buffer;
constexpr auto kTexture = rhi::MemoryObjectKind::Texture;
constexpr auto kTarget = rhi::MemoryObjectKind::TargetTexture;
constexpr auto kTransient = rhi::ContentLifetime::Transient;
constexpr auto kHistory = rhi::ContentLifetime::History;

// ---- CreatedInFlight ----

// A resource placed over bytes whose occupant was submitted at a point the queue has not completed.
int TestCreatedInFlight() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
        Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, {}, { Object(1) });
        Place(*ledger, Object(2), 128, 256, kBuffer, kTransient, "New", Completed(4));
        CHECK(Findings(*ledger, { { Check::CreatedInFlight, 1 } }));
        // Its first use on the queue the old occupant was in flight on: the queue orders the two.
        Submit(*ledger, { rhi::QueueKind::Graphics, 6, 2 }, {}, { Object(2) });
        CHECK(ledger->GetCensus().createsOrdered == 1 && ledger->GetCensus().createsCrossQueue == 0);
    }
    // Each queue counts on its own: graphics far ahead does not cover a use on compute.
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
        Submit(*ledger, { rhi::QueueKind::Compute, 5, 1 }, {}, { Object(1) });
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "New", Completed(100, 4));
        CHECK(Findings(*ledger, { { Check::CreatedInFlight, 1 } }));
        // First used on graphics while the old occupant is in flight on compute: no one queue orders them.
        Submit(*ledger, { rhi::QueueKind::Graphics, 101, 2 }, {}, { Object(2) });
        CHECK(ledger->GetCensus().createsOrdered == 0 && ledger->GetCensus().createsCrossQueue == 1);
    }
    return 0;
}

// The previous occupant's last use is complete, or the bytes do not overlap: nothing to report.
int TestCreatedInFlightLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
        Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, {}, { Object(1) });
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "New", Completed(5));
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
        Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, {}, { Object(1) });
        Place(*ledger, Object(2), 256, 256, kBuffer, kTransient, "Beside", Completed(4));
        CHECK(Findings(*ledger, {}));
    }
    return 0;
}

// ---- SameCall ----

// Two occupants of the same bytes in one barrier call of one list.
int TestSameCall() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 7), Barrier(Object(2), 7) });
    CHECK(Findings(*ledger, { { Check::SameCall, 1 } }));
    return 0;
}

// The same two occupants in separate barrier calls, the second first in its life: no finding.
int TestSameCallLegal() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 7), Barrier(Object(2), 8) });
    CHECK(Findings(*ledger, {}));
    return 0;
}

// ---- FirstUseUninitialized ----

// A texture's first use keeps what another occupant left in its bytes.
int TestFirstUseUninitialized() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
    Place(*ledger, Object(2), 0, 256, kTexture, kTransient, "Texture");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseTexture) });
    CHECK(Findings(*ledger, { { Check::FirstUseUninitialized, 1 } }));
    return 0;
}

// The previous occupant was used and freed before the texture was placed over its bytes: its last use still counts.
int TestFirstUseUninitializedAfterFree() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Freed");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    ledger->Freed(Object(1), Completed(1));
    Place(*ledger, Object(2), 0, 256, kTexture, kTransient, "Texture", Completed(1));
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseTexture) });
    CHECK(Findings(*ledger, { { Check::FirstUseUninitialized, 1 } }));
    return 0;
}

// The same reuse of freed bytes with a discarding first use: legal.
int TestFirstUseUninitializedAfterFreeLegal() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Freed");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    ledger->Freed(Object(1), Completed(1));
    Place(*ledger, Object(2), 0, 256, kTexture, kTransient, "Texture", Completed(1));
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseTexture | rhi::MemoryUseDiscard) });
    CHECK(Findings(*ledger, {}));
    return 0;
}

// A freed occupant's last use is dropped once a live occupant's use covers its bytes; a texture placed there afterwards
// still finds the live occupant's use, so its uninitialized first use is reported once. Which occupant it names is not
// visible here: the covering use is newer than the freed one, so it is the one picked either way.
int TestFirstUseUninitializedAfterCover() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Freed");
    Place(*ledger, Object(2), 0, 512, kBuffer, kTransient, "Covering");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    ledger->Freed(Object(1), Completed(1));
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
    Place(*ledger, Object(3), 0, 256, kTexture, kTransient, "Texture", Completed(2));
    Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Barrier(Object(3), 1, rhi::MemoryUseTexture) });
    CHECK(Findings(*ledger, { { Check::FirstUseUninitialized, 1 } }));
    return 0;
}

// The texture's first use discards (a barrier from UNDEFINED), or binds it with a clear: legal.
int TestFirstUseUninitializedLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
        Place(*ledger, Object(2), 0, 256, kTexture, kTransient, "Texture");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseTexture | rhi::MemoryUseDiscard) });
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
        Place(*ledger, Object(2), 0, 256, kTarget, kTransient, "Target");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 },
            { Use(Object(2), rhi::MemoryUseKind::RenderTarget, rhi::MemoryUseTexture | rhi::MemoryUseTarget | rhi::MemoryUseInitializes | rhi::MemoryUseWrites) });
        CHECK(Findings(*ledger, {}));
    }
    return 0;
}

// D3D12: a discard with no before-sync while the previous occupant's use is in the same submission on the same queue.
int TestFirstUseUninitializedD3D12Sync() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
    Place(*ledger, Object(2), 0, 256, kTarget, kTransient, "Target");
    SubmitInfo info{ rhi::QueueKind::Graphics, 1, 1, "d3d12" };
    Submit(*ledger, info, { Barrier(Object(1), 1, rhi::MemoryUseWrites), Barrier(Object(2), 2, rhi::MemoryUseTexture | rhi::MemoryUseDiscard, 0) });
    CHECK(Findings(*ledger, { { Check::FirstUseUninitialized, 1 } }));
    return 0;
}

// D3D12: the discard waits on a sync, or the previous occupant ran in an earlier submission: legal.
int TestFirstUseUninitializedD3D12SyncLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
        Place(*ledger, Object(2), 0, 256, kTarget, kTransient, "Target");
        SubmitInfo info{ rhi::QueueKind::Graphics, 1, 1, "d3d12" };
        Submit(*ledger, info, { Barrier(Object(1), 1, rhi::MemoryUseWrites), Barrier(Object(2), 2, rhi::MemoryUseTexture | rhi::MemoryUseDiscard, 0x1) });
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Buffer");
        Place(*ledger, Object(2), 0, 256, kTarget, kTransient, "Target");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1, "d3d12" }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2, "d3d12" }, { Barrier(Object(2), 1, rhi::MemoryUseTexture | rhi::MemoryUseDiscard, 0) });
        CHECK(Findings(*ledger, {}));
    }
    return 0;
}

// ---- StaleContents ----

// An occupant whose contents last across frames is read after another occupant used its bytes. Each lasting lifetime.
int TestStaleContents() {
    for (const auto content : { rhi::ContentLifetime::History, rhi::ContentLifetime::Persistent, rhi::ContentLifetime::Static }) {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, content, "Lasting");
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "Alias");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Use(Object(1), rhi::MemoryUseKind::ConstantBuffer) });
        CHECK(Findings(*ledger, { { Check::StaleContents, 1 } }));
    }
    return 0;
}

// The occupant that overwrote the lasting contents was freed before the read: the read is still stale.
int TestStaleContentsAfterFree() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kHistory, "Lasting");
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "Alias");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
    ledger->Freed(Object(2), Completed(2));
    Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Use(Object(1), rhi::MemoryUseKind::ConstantBuffer) });
    CHECK(Findings(*ledger, { { Check::StaleContents, 1 } }));
    return 0;
}

// The same read by a per-frame occupant (contents not expected to last), or by a lasting one that rewrites them first.
int TestStaleContentsLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "PerFrame");
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "Alias");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Use(Object(1), rhi::MemoryUseKind::ConstantBuffer) });
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kHistory, "Lasting");
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "Alias");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Barrier(Object(1), 1, rhi::MemoryUseDiscard | rhi::MemoryUseWrites) });
        CHECK(Findings(*ledger, {}));
    }
    return 0;
}

// ---- Interleave ----

// A per-frame occupant keeps its contents through a barrier although another occupant used its bytes since its last use.
int TestInterleave() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Barrier(Object(1), 1) });
    CHECK(Findings(*ledger, { { Check::Interleave, 1 } }));
    return 0;
}

// The barrier comes from no access (nothing kept), or no other occupant used the bytes in between: legal.
int TestInterleaveLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Barrier(Object(1), 1, rhi::MemoryUseNoAccessBefore) });
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { Barrier(Object(2), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 3 }, { Barrier(Object(1), 1) });
        CHECK(Findings(*ledger, {}));
    }
    return 0;
}

// ---- FreedInFlight ----

// A resource freed, an allocator range given back, and a heap freed while the GPU may still use them.
int TestFreedInFlight() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->Freed(Object(1), Completed(2));
        CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    }
    {
        auto ledger = MakeLedger();
        ledger->AllocatorRange(kSpace, 0, 1024, true, Completed(1));
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->AllocatorRange(kSpace, 0, 1024, false, Completed(2));
        CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    }
    // A heap freed while a live occupant's last use is in flight.
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->SpaceFreed(kSpace, Completed(2));
        CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    }
    // A heap freed under a live occupant whose uses completed is legal, but using the occupant afterwards is a stale bake. The
    // occupant stays counted until it is freed itself.
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        ledger->SpaceFreed(kSpace, Completed(10));
        CHECK(Findings(*ledger, {}));
        CHECK(ledger->GetCensus().occupants == 1);
        Submit(*ledger, { rhi::QueueKind::Graphics, 11, 2 }, {}, { Object(1) });
        CHECK(Findings(*ledger, { { Check::StaleBake, 1 } }));
        ledger->Freed(Object(1), Completed(11));
        CHECK(ledger->GetCensus().occupants == 0);
        CHECK(ledger->GetCensus().occupantBytes == 0);
    }
    return 0;
}

// The same frees once the GPU completed the last use, and a range given back while the GPU's progress is unknown.
int TestFreedInFlightLegal() {
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->Freed(Object(1), Completed(3));
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        ledger->AllocatorRange(kSpace, 0, 1024, true, Completed(1));
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->AllocatorRange(kSpace, 0, 1024, false, Completed(3));
        CHECK(Findings(*ledger, {}));
    }
    // No device told the allocator the progress: nothing can be judged, so nothing is reported.
    {
        auto ledger = MakeLedger();
        ledger->AllocatorRange(kSpace, 0, 1024, true, {});
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->AllocatorRange(kSpace, 0, 1024, false, {});
        CHECK(Findings(*ledger, {}));
    }
    // A range elsewhere in the heap goes back while the occupant is in flight.
    {
        auto ledger = MakeLedger();
        ledger->AllocatorRange(kSpace, 4096, 1024, true, Completed(1));
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->AllocatorRange(kSpace, 4096, 1024, false, Completed(2));
        CHECK(Findings(*ledger, {}));
    }
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
        Submit(*ledger, { rhi::QueueKind::Graphics, 3, 1 }, {}, { Object(1) });
        ledger->Freed(Object(1), Completed(3));
        ledger->SpaceFreed(kSpace, Completed(3));
        CHECK(Findings(*ledger, {}));
        CHECK(ledger->GetCensus().freedTracked == 0);
    }
    return 0;
}

// ---- StaleBake ----

// A list submitted after a resource it touches was freed (a kept list recorded before the free).
int TestStaleBake() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    ledger->Freed(Object(1), Completed(0));
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, {}, { Object(1) });
    CHECK(Findings(*ledger, { { Check::StaleBake, 1 } }));
    CHECK(ledger->GetCensus().staleBakes == 1);
    return 0;
}

// The list is submitted while the resource lives, and the resource is freed once that submission completed.
int TestStaleBakeLegal() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, {}, { Object(1) });
    ledger->Freed(Object(1), Completed(1));
    CHECK(Findings(*ledger, {}));
    CHECK(ledger->GetCensus().staleBakes == 0);
    return 0;
}

// ---- Report ----

// A stall report names the stuck list's occupants and the other occupants of their bytes, and not occupants elsewhere.
int TestReport() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "StuckArgs");
    Place(*ledger, Object(2), 128, 256, kBuffer, kTransient, "AliasNeighbour");
    Place(*ledger, Object(3), 4096, 256, kBuffer, kTransient, "FarAway");
    Submit(*ledger, { rhi::QueueKind::Graphics, 7, 7, "vulkan", "StuckPass" }, {}, { Object(1) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 8, 8, "vulkan", "LaterPass" }, {}, { Object(3) });

    rhi::MemoryStuck stuck;
    stuck.queue = rhi::QueueKind::Graphics;
    stuck.seq = 7;
    stuck.list = "StuckPass";
    stuck.began = "";
    stuck.finished = "";
    stuck.started = true;
    rhi::MemoryReport report;
    report.why = "stall";
    report.stuck = { &stuck, 1 };
    report.readBack = nullptr;  // no device: the report says it could not read back
    const std::string json = ledger->BuildReport(report);

    const auto stuckAt = json.find("\"stuck\":");
    const auto readbacksAt = json.find("\"readbacks\":");
    CHECK(stuckAt != std::string::npos);
    CHECK(readbacksAt != std::string::npos && readbacksAt > stuckAt);
    const std::string_view stuckJson = std::string_view(json).substr(stuckAt, readbacksAt - stuckAt);
    CHECK(stuckJson.find("\"list\":\"StuckPass\"") != std::string_view::npos);
    CHECK(stuckJson.find("\"inHistory\":true") != std::string_view::npos);
    const auto own = stuckJson.find("\"name\":\"StuckArgs\"");
    const auto others = stuckJson.find("\"others\":[");
    const auto neighbour = stuckJson.find("\"name\":\"AliasNeighbour\"");
    CHECK(own != std::string_view::npos);
    CHECK(others != std::string_view::npos && others > own);
    CHECK(neighbour != std::string_view::npos && neighbour > others);
    CHECK(stuckJson.find("FarAway") == std::string_view::npos);
    CHECK(json.find("\"why\":\"stall\"") != std::string::npos);
    CHECK(json.find("the backend cannot read back now") != std::string::npos);
    return 0;
}

struct Test {
    const char* name;
    int (*run)();
};

constexpr Test kTests[] = {
    { "CreatedInFlight", TestCreatedInFlight },
    { "CreatedInFlightLegal", TestCreatedInFlightLegal },
    { "SameCall", TestSameCall },
    { "SameCallLegal", TestSameCallLegal },
    { "FirstUseUninitialized", TestFirstUseUninitialized },
    { "FirstUseUninitializedLegal", TestFirstUseUninitializedLegal },
    { "FirstUseUninitializedAfterFree", TestFirstUseUninitializedAfterFree },
    { "FirstUseUninitializedAfterFreeLegal", TestFirstUseUninitializedAfterFreeLegal },
    { "FirstUseUninitializedAfterCover", TestFirstUseUninitializedAfterCover },
    { "FirstUseUninitializedD3D12Sync", TestFirstUseUninitializedD3D12Sync },
    { "FirstUseUninitializedD3D12SyncLegal", TestFirstUseUninitializedD3D12SyncLegal },
    { "StaleContents", TestStaleContents },
    { "StaleContentsAfterFree", TestStaleContentsAfterFree },
    { "StaleContentsLegal", TestStaleContentsLegal },
    { "Interleave", TestInterleave },
    { "InterleaveLegal", TestInterleaveLegal },
    { "FreedInFlight", TestFreedInFlight },
    { "FreedInFlightLegal", TestFreedInFlightLegal },
    { "StaleBake", TestStaleBake },
    { "StaleBakeLegal", TestStaleBakeLegal },
    { "Report", TestReport },
};

} // namespace

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    // Every finding logs a critical line; the tests count them through the census instead.
    spdlog::set_level(spdlog::level::off);
    int failed = 0;
    for (const auto& test : kTests) {
        if (!only.empty() && only != test.name) continue;
        const int line = test.run();
        if (line) {
            std::fprintf(stderr, "FAILED: %s (line %d)\n", test.name, line);
            ++failed;
        }
    }
    if (failed) return 1;
    std::puts("OpenRenderGraphGpuMemoryLedgerTests passed");
    return 0;
}
