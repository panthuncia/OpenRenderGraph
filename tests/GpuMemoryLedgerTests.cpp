// The GPU memory ledger's checks (OpenRenderGraph/GpuMemoryLedger.h), without a device.
//
// Each test makes a ledger of its own at level 2 with no checker thread, plays tap calls at it the way BasicRHI would
// (heaps, placements, frees, allocator ranges, submissions with their lists' recordings), runs the checks with Drain and
// reads the census. Every check has a case that must produce its finding and a legal case close to it that must not.
// The ledger is never installed as BasicRHI's tap: nothing else may call it while a test drives it.
// The tests of settings that end the process run this program again with --end <mistake> and look at its exit code.
//   --only <test>
//   --cost: instead, prints what the recording and submitting threads pay per call
//   --device <vulkan|d3d12>: instead, the self-test's real mistakes on a real device, through BasicRHI's tap

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <rhi.h>
#include <rhi_debug.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "OpenRenderGraph/GpuLedger.h"
#include "OpenRenderGraph/GpuMemoryLedger.h"
#include "OpenRenderGraph/Switches.h"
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
std::unique_ptr<GpuMemoryLedger> MakeLedger(GpuMemoryLedger::Settings settings = { .level = 2, .checkerThread = false }) {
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

// What a list touched: the objects of its uses, and the extra ones.
rhi::MemoryRecordingRef Record(const char* name, const std::vector<rhi::MemoryUse>& uses, const std::vector<uint64_t>& touched = {}) {
    rhi::MemoryRecordingRef recording;
    recording.Renew(true);
    recording->name = name;
    for (const auto object : touched) recording->Touch(object);
    for (const auto& use : uses) recording->Use(use);
    return recording;
}

void Submit(GpuMemoryLedger& ledger, const SubmitInfo& info, const std::vector<rhi::MemoryRecordingRef>& lists) {
    rhi::MemorySubmission submission;
    submission.queue = info.queue;
    submission.point = info.point;
    submission.seq = info.seq;
    submission.backend = info.backend;
    submission.lists = { lists.data(), static_cast<uint32_t>(lists.size()) };
    ledger.Submitted(submission);
}

// One submission of one list, recorded for it.
void Submit(GpuMemoryLedger& ledger, const SubmitInfo& info, const std::vector<rhi::MemoryUse>& uses, const std::vector<uint64_t>& touched = {}) {
    Submit(ledger, info, std::vector{ Record(info.name, uses, touched) });
}

GpuMemoryLedger::Census Census(GpuMemoryLedger& ledger) {
    ledger.Drain();
    return ledger.GetCensus();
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
        CHECK(Findings(*ledger, {}));
        // Its first use on the queue the old occupant was in flight on: the queue orders the two.
        Submit(*ledger, { rhi::QueueKind::Graphics, 6, 2 }, {}, { Object(2) });
        CHECK(Census(*ledger).createsOrdered == 1 && Census(*ledger).createsCrossQueue == 0);
        CHECK(Findings(*ledger, {}));
    }
    // Each queue counts on its own: graphics far ahead does not cover a use on compute.
    {
        auto ledger = MakeLedger();
        Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
        Submit(*ledger, { rhi::QueueKind::Compute, 5, 1 }, {}, { Object(1) });
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "New", Completed(100, 4));
        CHECK(Findings(*ledger, {}));
        // First used on graphics while the old occupant is in flight on compute: no one queue orders them.
        Submit(*ledger, { rhi::QueueKind::Graphics, 101, 2 }, {}, { Object(2) });
        CHECK(Census(*ledger).createsOrdered == 0 && Census(*ledger).createsCrossQueue == 1);
        CHECK(Findings(*ledger, { { Check::CreatedInFlight, 1 } }));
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
        CHECK(Census(*ledger).occupants == 1);
        Submit(*ledger, { rhi::QueueKind::Graphics, 11, 2 }, {}, { Object(1) });
        CHECK(Findings(*ledger, { { Check::StaleBake, 1 } }));
        ledger->Freed(Object(1), Completed(11));
        CHECK(Census(*ledger).occupants == 0);
        CHECK(Census(*ledger).occupantBytes == 0);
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
    CHECK(Census(*ledger).staleBakes == 1);
    return 0;
}

// The list is submitted while the resource lives, and the resource is freed once that submission completed.
int TestStaleBakeLegal() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, {}, { Object(1) });
    ledger->Freed(Object(1), Completed(1));
    CHECK(Findings(*ledger, {}));
    CHECK(Census(*ledger).staleBakes == 0);
    return 0;
}

// The freed resource's heap is gone too, and its handle index names a newer resource: the list is still found out.
int TestStaleBakeAfterHeap() {
    auto ledger = MakeLedger();
    const uint64_t old = rhi::MemoryObjectId(7, 1), next = rhi::MemoryObjectId(7, 2);
    Place(*ledger, old, 0, 256, kBuffer, kTransient, "Old");
    const auto kept = Record("Kept", { Barrier(old, 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { kept });
    ledger->Freed(old, Completed(1));
    Place(*ledger, next, 1024, 256, kBuffer, kTransient, "Next", Completed(1));
    ledger->SpaceFreed(kSpace, Completed(1));
    CHECK(Findings(*ledger, {}));
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { kept });
    CHECK(Findings(*ledger, { { Check::StaleBake, 1 } }));
    // The newer resource is told apart from the old one.
    ledger->Freed(next, Completed(1));
    CHECK(Census(*ledger).occupants == 0);
    return 0;
}

// ---- DeadHandle ----

// What a pass reads through a descriptor slot: the object the slot's view names, and the one the pass declared.
rhi::MemoryRecordingRef RecordRead(uint64_t named, uint64_t declared) {
    rhi::MemoryRecordingRef recording;
    recording.Renew(true);
    recording->name = "Kept";
    recording->BeginLabel("sky.apply");
    recording->Use(rhi::MemoryUse::DescriptorRead(named, recording->OpenLabel(), { 42, 3, declared, false }));
    recording->EndLabel();
    return recording;
}

void PlaceOwn(GpuMemoryLedger& ledger, uint64_t object, const char* name) {
    rhi::MemoryPlacement placement;
    placement.object = object;
    placement.kind = rhi::MemoryObjectKind::Texture;
    placement.name = name;
    ledger.Placed(placement);
}

const GpuMemoryLedger::Settings kHandles{ .level = 2, .handles = true, .checkerThread = false };

// A kept list goes on reading a texture that was replaced: found once per submission, by this check only.
int TestDeadHandle() {
    auto ledger = MakeLedger(kHandles);
    const uint64_t old = Object(1), next = rhi::MemoryObjectId(1, 2);
    PlaceOwn(*ledger, old, "Depth");
    const auto kept = RecordRead(old, old);
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { kept });
    ledger->Freed(old, Completed(1));
    PlaceOwn(*ledger, next, "Depth");
    CHECK(Findings(*ledger, {}));
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { kept });
    CHECK(Findings(*ledger, { { Check::DeadHandle, 1 } }));
    CHECK(Census(*ledger).handles == 2);
    // The report has the finding's text: the pass, the binding, the slot, and both versions of the resource.
    const std::string json = ledger->BuildReport({ .why = "stall" });
    CHECK(json.find("pass 'sky.apply'") != std::string::npos);
    CHECK(json.find("reads binding 3 through slot 42, which named 'Depth'") != std::string::npos);
    CHECK(json.find("the live resource of that name: 'Depth'") != std::string::npos);
    return 0;
}

// The slot was given to another live resource before the list was recorded. Told once, however often the list is submitted.
int TestDeadHandleOtherResource() {
    auto ledger = MakeLedger(kHandles);
    PlaceOwn(*ledger, Object(1), "Depth");
    PlaceOwn(*ledger, Object(2), "Streamed");
    const auto kept = RecordRead(Object(2), Object(1));
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { kept });
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { kept });
    CHECK(Findings(*ledger, { { Check::DeadHandle, 1 } }));
    return 0;
}

// A texture's next version took over its slot. A kept list still made for the old one is found at each submission, also when its pass
// did not say which resource it declared. A list first submitted after the change reads the new one, and is right.
int TestDeadHandleSlotTakenOver() {
    auto ledger = MakeLedger(kHandles);
    const uint64_t old = Object(1), next = Object(2);
    PlaceOwn(*ledger, old, "Depth");
    PlaceOwn(*ledger, next, "Depth");
    const auto kept = RecordRead(old, old), undeclared = RecordRead(old, 0), ahead = RecordRead(next, next);
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { kept, undeclared });
    CHECK(Findings(*ledger, {}));
    const auto submitAgain = [&](uint64_t seq, const rhi::MemoryRecordingRef& list) {
        const rhi::MemorySlotChange change{ list->number, 42, next };
        rhi::MemorySubmission submission;
        submission.queue = rhi::QueueKind::Graphics;
        submission.point = submission.seq = seq;
        submission.backend = "d3d12";
        submission.lists = { &list, 1 };
        submission.slotChanges = { &change, 1 };
        ledger->Submitted(submission);
    };
    Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { ahead });
    CHECK(Findings(*ledger, {}));
    submitAgain(3, kept);
    CHECK(Findings(*ledger, { { Check::DeadHandle, 1 } }));
    submitAgain(4, kept);
    submitAgain(5, undeclared);
    CHECK(Findings(*ledger, { { Check::DeadHandle, 3 } }));
    return 0;
}

// The texture goes after the list's last submission completed. A null descriptor and an unknown resource say nothing.
int TestDeadHandleLegal() {
    auto ledger = MakeLedger(kHandles);
    PlaceOwn(*ledger, Object(1), "Depth");
    Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { RecordRead(Object(1), Object(1)), RecordRead(0, Object(1)), RecordRead(0, 0), RecordRead(Object(9), 0) });
    ledger->Freed(Object(1), Completed(1));
    CHECK(Findings(*ledger, {}));
    return 0;
}

// The texture goes while a list that reads it is in flight.
int TestDeadHandleInFlight() {
    auto ledger = MakeLedger(kHandles);
    PlaceOwn(*ledger, Object(1), "Depth");
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, { RecordRead(Object(1), Object(1)) });
    ledger->Freed(Object(1), Completed(4));
    CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    return 0;
}

// Memory of its own is followed for its free and its uses, although it shares bytes with nobody.
int TestOwnMemory() {
    auto ledger = MakeLedger();
    rhi::MemoryPlacement placement;
    placement.object = Object(1);
    placement.size = 256;
    placement.name = "Committed";
    ledger->Placed(placement);
    const auto kept = Record("Kept", { Barrier(Object(1), 1, rhi::MemoryUseWrites) });
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, { kept });
    ledger->Freed(Object(1), Completed(4));
    CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    Submit(*ledger, { rhi::QueueKind::Graphics, 6, 2 }, { kept });
    CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 }, { Check::StaleBake, 1 } }));
    return 0;
}

// ---- Recordings ----

// A list reset while the ledger still holds its recording takes another one: what was submitted stays as it was.
int TestRecordingHeld() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "First");
    Place(*ledger, Object(2), 1024, 256, kBuffer, kTransient, "Second");
    auto list = Record("List", { Barrier(Object(1), 1) });
    const auto number = list->number;
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, { list });
    list.Renew(true);
    CHECK(list->number != number && list->objects.empty());
    list->Use(Barrier(Object(2), 1));
    ledger->Freed(Object(1), Completed(4));
    ledger->Freed(Object(2), Completed(4));
    CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    // Nobody else holds it: a reset keeps the recording and gives it a new number.
    const auto* const memory = list.get();
    const auto second = list->number;
    list.Renew(true);
    CHECK(list.get() == memory && list->number != second);
    return 0;
}

// A list that ran another one's recording touched what that one touched, and its barrier calls stay apart from its own.
int TestRecordingRun() {
    auto ledger = MakeLedger();
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B");
    const auto inner = Record("Inner", { Barrier(Object(2), 1) });
    inner->calls = 1;
    auto outer = Record("Outer", { Barrier(Object(1), 1) });
    outer->calls = 1;
    outer->BeginLabel("Bundle");
    outer->Run(*inner, outer->OpenLabel());
    outer->EndLabel();
    CHECK(outer->uses.size() == 2 && outer->uses[1].call == 2 && outer->Label(outer->uses[1].label) == "Bundle");
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, { outer });
    ledger->Freed(Object(2), Completed(4));
    CHECK(Findings(*ledger, { { Check::FreedInFlight, 1 } }));
    return 0;
}

// ---- Threads ----

// Threads create, submit and free while the checker thread runs: nothing is lost, and correct use has no finding.
int TestThreads() {
    auto ledger = MakeLedger({ .level = 2, .checkerThread = true });
    constexpr uint32_t kThreads = 4, kRounds = 2000;
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < kThreads; ++t)
        threads.emplace_back([&, t] {
            // Bytes and points of the thread's own. The same handle index every time, with a new generation.
            for (uint32_t round = 1; round <= kRounds; ++round) {
                const uint64_t object = rhi::MemoryObjectId(t, round);
                const auto done = Completed(uint64_t{ kThreads } * kRounds);
                Place(*ledger, object, t * 1024ull, 1024, kTexture, kTransient, "Texture", done);
                const auto recording = Record("List", { Barrier(object, 1, rhi::MemoryUseTexture | rhi::MemoryUseDiscard), Barrier(object, 2, rhi::MemoryUseTexture) });
                Submit(*ledger, { rhi::QueueKind::Graphics, uint64_t{ t } * kRounds + round, uint64_t{ t } * kRounds + round }, { recording });
                ledger->Freed(object, done);
            }
        });
    for (auto& thread : threads) thread.join();
    CHECK(Findings(*ledger, {}));
    const auto census = Census(*ledger);
    CHECK(census.submissions == uint64_t{ kThreads } * kRounds && census.stamps == census.submissions && census.uses == 2 * census.submissions);
    CHECK(census.occupants == 0 && census.staleBakes == 0);
    return 0;
}

// ---- Levels and settings ----

// Level 1 keeps the table and counts bakes of freed resources, and checks nothing.
int TestLevelOne() {
    auto ledger = MakeLedger({ .level = 1, .checkerThread = false });
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "A");
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, {}, { Object(1) });
    Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "B", Completed(4));
    ledger->Freed(Object(1), Completed(4));
    Submit(*ledger, { rhi::QueueKind::Graphics, 6, 2 }, {}, { Object(1) });
    CHECK(Findings(*ledger, {}));
    CHECK(Census(*ledger).stamps == 1 && Census(*ledger).staleBakes == 1);
    return 0;
}

constexpr int kEnded = 42;    // the ledger ended the process
constexpr int kReturned = 7;  // the faulty call returned

// The mistake, in a process of its own: the call that makes it must not return.
int End(const std::string& mistake) {
    std::signal(SIGABRT, [](int) { std::_Exit(kEnded); });
    GpuMemoryLedger::SetReportDirectory(std::filesystem::temp_directory_path());
    const bool strict = mistake.starts_with("strict");
    // With the checker thread, as in a real run.
    auto ledger = MakeLedger({ .level = static_cast<uint8_t>(mistake == "strict1" ? 1 : 2), .fatal = !strict, .strictCreate = strict });
    Place(*ledger, Object(1), 0, 256, kBuffer, kTransient, "Old");
    Submit(*ledger, { rhi::QueueKind::Graphics, 5, 1 }, {}, { Object(1) });
    if (strict || mistake == "create") {
        Place(*ledger, Object(2), 0, 256, kBuffer, kTransient, "New", Completed(4));
        // The first use decides without the strict switch: on another queue nothing orders it.
        if (!strict) Submit(*ledger, { rhi::QueueKind::Compute, 1, 2 }, {}, { Object(2) });
    } else if (mistake == "free") {
        ledger->Freed(Object(1), Completed(4));
    } else if (mistake == "bake") {
        ledger->Freed(Object(1), Completed(5));
        Submit(*ledger, { rhi::QueueKind::Graphics, 6, 2 }, {}, { Object(1) });
    }
    std::_Exit(kReturned);
}

std::string g_program;

int TestEnds() {
    const auto run = [](const char* mistake) { return std::system(("\"\"" + g_program + "\" --end " + mistake + "\"").c_str()); };
    CHECK(run("create") == kEnded);
    CHECK(run("free") == kEnded);
    CHECK(run("bake") == kEnded);
    CHECK(run("strict") == kEnded);
    CHECK(run("strict1") == kEnded);
    CHECK(run("none") == kReturned);
    return 0;
}

// ---- GpuRangeTable ----

int TestRangeTable() {
    org::GpuRangeTable table;
    table.Allocate(kSpace, 512, 256, 1);
    table.Allocate(kSpace, 0, 256, 2);
    table.SetOwner(kSpace, 512, 256, 3);
    table.SetOwner(kSpace, 1024, 128, 4);  // no range there yet
    const auto& ranges = table.Ranges(kSpace);
    CHECK(ranges.size() == 3 && ranges[0].offset == 0 && ranges[1].offset == 512 && ranges[2].offset == 1024);
    CHECK(ranges[1].owner == 3 && table.Count() == 3 && table.Bytes() == 640);
    const auto freed = table.Free(kSpace, 512);
    CHECK(freed && freed->size == 256 && freed->owner == 3);
    CHECK(!table.Free(kSpace, 512) && !table.Free(kSpace, 100));
    table.FreeSpace(kSpace);
    CHECK(table.Count() == 0 && table.Bytes() == 0 && table.Ranges(kSpace).empty());
    table.Submitted(0, 5);
    table.Submitted(0, 4);
    table.Submitted(2, 9);
    CHECK((table.Position() == org::GpuRangeTable::Points{ 5, 0, 9 }));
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

// A pass whose texture was replaced stops on the GPU: the report has its words, what each names, and the slot of the old version.
rhi::MemoryRecordingRef RecordPush(uint64_t object, uint32_t slot, uint32_t pushed, uint64_t pushedObject) {
    rhi::MemoryRecordingRef recording;
    recording.Renew(true);
    recording->name = "Stopped";
    recording->keepsPushes = true;
    recording->BeginLabel("sky.apply");
    recording->Use(rhi::MemoryUse::DescriptorRead(object, recording->OpenLabel(), { slot, 3, object, false }));
    const uint32_t words[] = { pushed, 7 };
    recording->Push(recording->OpenLabel(), 9, words, 2);
    recording->ResolveSlots([&](uint32_t s) { return s == pushed ? pushedObject : 0; });
    recording->EndLabel();
    return recording;
}

int TestReportWords() {
    const uint64_t old = Object(1), next = rhi::MemoryObjectId(1, 2);
    for (const bool stale : { false, true }) {
        auto ledger = MakeLedger(kHandles);
        PlaceOwn(*ledger, old, "OldDepth");
        Submit(*ledger, { rhi::QueueKind::Graphics, 1, 1 }, { RecordPush(old, 42, 42, old) });
        ledger->Freed(old, Completed(1));
        PlaceOwn(*ledger, next, "NewDepth");
        Submit(*ledger, { rhi::QueueKind::Graphics, 2, 2 }, { RecordPush(next, 50, stale ? 42 : 50, stale ? old : next) });
        rhi::MemoryStuck stuck;
        stuck.seq = 2;
        stuck.list = "Stopped";
        stuck.began = stuck.finished = "sky.apply";
        stuck.started = true;
        rhi::MemoryReport report;
        report.why = "stall";
        report.stuck = { &stuck, 1 };
        const std::string json = ledger->BuildReport(report);
        const auto passes = json.find("\"passes\":[{\"pass\":\"sky.apply\",\"pushes\":[{\"first\":9,");
        const auto declared = json.find("\"declared\":[{\"binding\":3,\"slot\":50,");
        CHECK(passes != std::string::npos && declared != std::string::npos && declared > passes);
        const std::string pushes = json.substr(passes, declared - passes);
        // The word of the declared binding says so. An old one names the resource that is gone instead.
        CHECK((pushes.find("{\"word\":9,\"value\":50,\"binding\":3,") != std::string::npos) == !stale);
        CHECK((pushes.find("{\"word\":9,\"value\":42,\"object\"") != std::string::npos) == stale);
        CHECK((pushes.find("OldDepth") != std::string::npos) == stale);
        CHECK((pushes.find("\"gone\":true") != std::string::npos) == stale);
        CHECK(pushes.find("{\"word\":10,\"value\":7}") != std::string::npos);
        const std::string rest = json.substr(declared);
        const auto others = rest.find("\"others\":[{\"slot\":42,");
        CHECK(others != std::string::npos && rest.find("OldDepth", others) != std::string::npos);
    }
    return 0;
}

// Every kind of mistake, made on a device with BasicRHI's tap in between.
int RunOnDevice(const char* backend) {
    org::runtime::SetSwitchSource([](std::string_view name) -> std::optional<std::string> {
        return name == "ORG_GPU_LEDGER" ? std::optional<std::string>("2") :
            name == "ORG_GPU_LEDGER_HANDLES" ? std::optional<std::string>("1") : std::nullopt;
    });
    CHECK(GpuMemoryLedger::Install());
    rhi::DeviceCreateInfo info{};
    const bool d3d12 = !std::strcmp(backend, "d3d12");
    info.backend = d3d12 ? rhi::Backend::D3D12 : rhi::Backend::Vulkan;
    rhi::DevicePtr device;
    CHECK(rhi::IsOk(d3d12 ? rhi::CreateD3D12Device(info, device) : rhi::CreateVulkanDevice(info, device)));
    CHECK(org::gpu_ledger::RunSelfTest(device.Get()) == GpuMemoryLedger::kChecks);
    return 0;
}

// The words of a list a D3D12 device recorded and finished, reported as if it had stopped. The list only sets constants: no draw reads them.
int WordsOnDevice() {
    org::runtime::SetSwitchSource([](std::string_view name) -> std::optional<std::string> {
        return name == "ORG_GPU_LEDGER" ? std::optional<std::string>("2") :
            name == "ORG_GPU_LEDGER_HANDLES" ? std::optional<std::string>("1") : std::nullopt;
    });
    CHECK(GpuMemoryLedger::Install());
    rhi::DeviceCreateInfo info{};
    info.backend = rhi::Backend::D3D12;
    info.enableCrashMarkers = true;  // a stopped list is known by the markers' submission number
    rhi::DevicePtr devicePtr;
    CHECK(rhi::IsOk(rhi::CreateD3D12Device(info, devicePtr)));
    rhi::Device device = devicePtr.Get();
    rhi::DescriptorHeapPtr heap;
    CHECK(rhi::IsOk(device.CreateDescriptorHeap({ rhi::DescriptorHeapType::CbvSrvUav, 8, true, "Words" }, heap)));
    rhi::ResourcePtr texture;
    CHECK(rhi::IsOk(device.CreateCommittedResource(rhi::helpers::ResourceDesc::Tex2D(rhi::ContentLifetime::Persistent, rhi::Format::R8G8B8A8_UNorm,
        rhi::HeapType::DeviceLocal, 4, 4, 1, 1, 1, rhi::ResourceLayout::Common, nullptr, rhi::RF_None, "Words texture"), texture)));
    rhi::SrvDesc view{};
    view.dimension = rhi::SrvDim::Texture2D;
    view.formatOverride = rhi::Format::R8G8B8A8_UNorm;
    view.tex2D.mipLevels = 1;
    CHECK(rhi::IsOk(device.CreateShaderResourceView({ heap->GetHandle(), 5 }, texture->GetHandle(), view)));
    rhi::PushConstantRangeDesc range{ .visibility = rhi::ShaderStage::AllGraphics, .num32BitValues = 4 };
    rhi::PipelineLayoutPtr layout;
    CHECK(rhi::IsOk(device.CreatePipelineLayout(rhi::PipelineLayoutDesc{ .pushConstants = { &range, 1 } }, layout)));
    rhi::CommandAllocatorPtr allocator;
    rhi::CommandListPtr list;
    CHECK(rhi::IsOk(device.CreateCommandAllocator(rhi::QueueKind::Graphics, allocator)));
    CHECK(rhi::IsOk(device.CreateCommandList(rhi::QueueKind::Graphics, allocator.Get(), list)));
    list->SetName("Words list");
    list->SetDescriptorHeaps(heap->GetHandle(), std::nullopt);
    rhi::debug::Begin(list.Get(), rhi::colors::Gray, "words.pass");
    const rhi::MemoryDescriptor read{ 5, 2, 0, false };
    rhi::NoteDescriptors(list.Get(), { &read, 1 });
    list->BindLayout(layout->GetHandle());
    const uint32_t words[] = { 5, 123456 };
    list->PushConstants(rhi::ShaderStage::AllGraphics, 0, 0, 1, 2, words);
    rhi::debug::End(list.Get());
    list->End();
    auto queue = device.GetQueue(rhi::QueueKind::Graphics);
    const rhi::CommandList lists[] = { list.Get() };
    CHECK(rhi::IsOk(queue.Submit(lists, {})) && rhi::IsOk(device.WaitIdle()));
    std::string json;
    for (uint64_t seq = 0; seq < 4 && json.find("words.pass") == std::string::npos; ++seq) {
        rhi::MemoryStuck stuck;
        stuck.seq = seq;
        stuck.list = "Words list";
        stuck.began = stuck.finished = "words.pass";
        stuck.started = true;
        rhi::MemoryReport report;
        report.why = "test";
        report.stuck = { &stuck, 1 };
        json = GpuMemoryLedger::Get()->BuildReport(report);
        if (json.find("\"inHistory\":true") == std::string::npos) json.clear();
    }
    const auto at = json.find("\"passes\":");
    CHECK(at != std::string::npos);
    std::printf("%.700s\n", json.c_str() + at);
    CHECK(json.find("\"pushes\":[{\"first\":1,\"words\":[{\"word\":1,\"value\":5,\"binding\":2,") != std::string::npos);
    CHECK(json.find("Words texture", at) != std::string::npos);
    CHECK(json.find("{\"word\":2,\"value\":123456}") != std::string::npos);
    return 0;
}

// A slot written between a list's recording and its submission, and again afterwards, on a D3D12 device. No draw reads it.
int SlotsOnDevice() {
    org::runtime::SetSwitchSource([](std::string_view name) -> std::optional<std::string> {
        return name == "ORG_GPU_LEDGER" ? std::optional<std::string>("2") :
            name == "ORG_GPU_LEDGER_HANDLES" ? std::optional<std::string>("1") : std::nullopt;
    });
    CHECK(GpuMemoryLedger::Install());
    rhi::DeviceCreateInfo info{};
    info.backend = rhi::Backend::D3D12;
    rhi::DevicePtr devicePtr;
    CHECK(rhi::IsOk(rhi::CreateD3D12Device(info, devicePtr)));
    rhi::Device device = devicePtr.Get();
    rhi::DescriptorHeapPtr heap;
    CHECK(rhi::IsOk(device.CreateDescriptorHeap({ rhi::DescriptorHeapType::CbvSrvUav, 8, true, "Slots" }, heap)));
    rhi::ResourcePtr textures[2];
    for (auto& texture : textures)
        CHECK(rhi::IsOk(device.CreateCommittedResource(rhi::helpers::ResourceDesc::Tex2D(rhi::ContentLifetime::Persistent, rhi::Format::R8G8B8A8_UNorm,
            rhi::HeapType::DeviceLocal, 4, 4, 1, 1, 1, rhi::ResourceLayout::Common, nullptr, rhi::RF_None, "Slots texture"), texture)));
    const auto write = [&](const rhi::ResourcePtr& texture) {
        rhi::SrvDesc view{};
        view.dimension = rhi::SrvDim::Texture2D;
        view.formatOverride = rhi::Format::R8G8B8A8_UNorm;
        view.tex2D.mipLevels = 1;
        return rhi::IsOk(device.CreateShaderResourceView({ heap->GetHandle(), 5 }, texture->GetHandle(), view));
    };
    const auto idOf = [](const rhi::ResourcePtr& texture) { return rhi::MemoryObjectId(texture->GetHandle().index, texture->GetHandle().generation); };
    rhi::CommandAllocatorPtr allocators[2];
    rhi::CommandListPtr lists[2];
    const auto record = [&](uint32_t which, uint64_t declared) {
        CHECK(rhi::IsOk(device.CreateCommandAllocator(rhi::QueueKind::Graphics, allocators[which])));
        CHECK(rhi::IsOk(device.CreateCommandList(rhi::QueueKind::Graphics, allocators[which].Get(), lists[which])));
        lists[which]->SetDescriptorHeaps(heap->GetHandle(), std::nullopt);
        const rhi::MemoryDescriptor read{ 5, 0, declared, false };
        rhi::NoteDescriptors(lists[which].Get(), { &read, 1 });
        lists[which]->End();
        return 0;
    };
    const auto submit = [&](uint32_t which) {
        const rhi::CommandList submitted[] = { lists[which].Get() };
        return rhi::IsOk(device.GetQueue(rhi::QueueKind::Graphics).Submit(submitted, {})) && rhi::IsOk(device.WaitIdle());
    };
    const auto findings = [] {
        GpuMemoryLedger::Get()->Drain();
        return GpuMemoryLedger::Get()->GetCensus().findings[static_cast<size_t>(Check::DeadHandle)];
    };
    CHECK(write(textures[0]));
    CHECK(record(0, idOf(textures[0])) == 0);
    CHECK(submit(0) && submit(0));
    CHECK(record(1, idOf(textures[1])) == 0);  // recorded ahead: the slot still names the old texture
    CHECK(write(textures[1]));
    CHECK(submit(1) && submit(1));
    CHECK(findings() == 0);
    CHECK(submit(0));  // the old list, again
    CHECK(findings() == 1);
    return 0;
}

// What the hot threads pay: a list that touches 100 objects of 2000, with 160 uses, over and over, with the checker thread on.
int Cost() {
    auto ledger = MakeLedger({ .level = 2 });
    constexpr uint32_t kObjects = 2000, kLists = 20000, kUses = 160, kPerList = 100;
    for (uint32_t i = 0; i < kObjects; ++i) Place(*ledger, Object(i), i * 256ull, 256, kBuffer, kTransient, "Buffer");
    ledger->Drain();
    using Clock = std::chrono::steady_clock;
    Clock::duration recording{}, submitting{};
    rhi::MemoryRecordingRef list;
    for (uint32_t l = 0; l < kLists; ++l) {
        const auto start = Clock::now();
        list.Renew(true);
        for (uint32_t u = 0; u < kUses; ++u) list->Use(Barrier(Object((l * 37 + u % kPerList) % kObjects), u + 1, rhi::MemoryUseWrites));
        const auto recorded = Clock::now();
        Submit(*ledger, { rhi::QueueKind::Graphics, l + 1ull, l + 1ull }, { list });
        submitting += Clock::now() - recorded;
        recording += recorded - start;
    }
    const auto ns = [](Clock::duration time, uint64_t count) { return std::chrono::duration<double, std::nano>(time).count() / count; };
    std::printf("recording: %.1f ns per use; submitting: %.0f ns per submission (the test's own copies included)\n", ns(recording, uint64_t{ kLists } * kUses),
        ns(submitting, kLists));
    const auto census = Census(*ledger);
    std::printf("tap calls: %.0f ns per submission; ledger's thread: %.1f ns per use\n", double(census.tapNanoseconds) / census.submissions,
        double(census.checkerNanoseconds) / census.uses);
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
    { "StaleBakeAfterHeap", TestStaleBakeAfterHeap },
    { "DeadHandle", TestDeadHandle },
    { "DeadHandleOtherResource", TestDeadHandleOtherResource },
    { "DeadHandleSlotTakenOver", TestDeadHandleSlotTakenOver },
    { "DeadHandleLegal", TestDeadHandleLegal },
    { "DeadHandleInFlight", TestDeadHandleInFlight },
    { "OwnMemory", TestOwnMemory },
    { "RecordingHeld", TestRecordingHeld },
    { "RecordingRun", TestRecordingRun },
    { "Threads", TestThreads },
    { "LevelOne", TestLevelOne },
    { "Ends", TestEnds },
    { "RangeTable", TestRangeTable },
    { "Report", TestReport },
    { "ReportWords", TestReportWords },
};

} // namespace

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    g_program = argv[0];
    // Every finding logs a critical line; the tests count them through the census instead.
    spdlog::set_level(spdlog::level::off);
    if (argc == 3 && !std::strcmp(argv[1], "--end")) return End(argv[2]);
    if (argc == 2 && !std::strcmp(argv[1], "--cost")) return Cost();
    if (argc == 2 && !std::strcmp(argv[1], "--words")) return WordsOnDevice() ? 1 : 0;
    if (argc == 2 && !std::strcmp(argv[1], "--slots")) return SlotsOnDevice() ? 1 : 0;
    if (argc == 3 && !std::strcmp(argv[1], "--device")) {
        spdlog::set_level(spdlog::level::info);
        return RunOnDevice(argv[2]) ? 1 : 0;
    }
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
