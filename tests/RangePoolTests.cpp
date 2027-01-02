// The range pool on a device (Resources/RangePool.h): sizes, uploads, when ranges and pages go, and the compactor's moves.
//   --backend vulkan|d3d12    --debug    --only <test>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

#include <Windows.h>

#include <rhi.h>
#include <rhi_allocator.h>
#include <rhi_dx12.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "OpenRenderGraph/DeviceMemory.h"
#include "OpenRenderGraph/GraphHost.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/Runtime/Deleter.h"
#include "Render/Runtime/IUploadService.h"
#include "Render/Runtime/StagedUploadBatch.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/RangePool.h"
#include "Resources/RangePoolCore.h"
#include "Resources/Relocation.h"
#include "TestSupport.h"
#include "TestTaskService.h"

namespace {

using org::RangeItem;
using org::RangePool;
using Lease = std::shared_ptr<const org::Range>;
using Item = std::shared_ptr<RangeItem>;
using BatchState = RangePool::BatchState;
constexpr uint64_t kMB = 1ull << 20;

bool g_d3d12 = false;

// The contents of object `seed`, which nothing else has.
uint8_t ByteOf(uint64_t seed, uint64_t at) noexcept {
    const uint64_t value = (seed * 0x9E3779B97F4A7C15ull) ^ ((at / 8 + 1) * 0xC2B2AE3D27D4EB4Full);
    return static_cast<uint8_t>(value >> (at % 8 * 8));
}
std::vector<uint8_t> BytesOf(uint64_t seed, uint64_t bytes) {
    std::vector<uint8_t> data(bytes);
    for (uint64_t i = 0; i < bytes; ++i) data[i] = ByteOf(seed, i);
    return data;
}

// A graph with a little work, so there is a frame.
struct Bindings {
    org::ResourceBindingToken from, to;
};
class CopyPass final : public org::TypedRenderGraphPass<CopyPass, org::EmptyPassFrameData, Bindings> {
public:
    CopyPass(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
    Bindings Declare(org::PassBuilder& builder) {
        builder.PreferQueue(org::QueueKind::Graphics);
        Bindings bindings;
        bindings.from = builder.CopySource(m_from);
        bindings.to = builder.CopyDestination(m_to);
        return bindings;
    }
    static void Record(const Bindings& bindings, org::PassRecordContext& recording) {
        recording.Commands().CopyBufferRegion(recording.Resolve(bindings.to).GetHandle(), 0, recording.Resolve(bindings.from).GetHandle(), 0, 256);
    }
private:
    std::shared_ptr<org::Buffer> m_from, m_to;
};
class Extension final : public org::RenderGraph::IRenderGraphExtension {
public:
    Extension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
    void GatherStructuralPasses(org::RenderGraph&, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
        out.push_back(org::RenderGraph::ExternalPassDesc::Copy("copy", std::make_shared<CopyPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
    }
private:
    std::shared_ptr<org::Buffer> m_from, m_to;
};

struct World {
    rhi::Device device;
    std::shared_ptr<org::Runtime> runtime;
    std::unique_ptr<org::GraphHost> host;
    std::shared_ptr<RangePool> pool;
    std::shared_ptr<org::Buffer> from, to;
    size_t frames = 0;

    World(rhi::Device a_device, RangePool::Desc desc) : device(a_device) {
        runtime = org::Runtime::Create({.device = device, .backend = g_d3d12 ? rhi::Backend::D3D12 : rhi::Backend::Vulkan,
            .tasks = std::make_shared<org::test::TestTaskService>(2)});
        MakeHost();
        desc.check = true;
        pool = RangePool::Create(std::move(desc));
    }
    ~World() { End(); }
    void MakeHost() {
        from = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
        to = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 256);
        host = std::make_unique<org::GraphHost>(org::GraphHost::Desc{.runtime = runtime, .epochOrder = {0}, .submissionThread = true, .queuedSeals = true});
        host->AddExtension("copy", [this] { return std::make_unique<Extension>(from, to); });
        host->SetAsyncEpochs({0});
        Frame();
    }
    void EndHost() {
        if (!host) return;
        host->SetAsyncEpochs({});
        host->DestroyGraph();
        host.reset();
    }
    void End() {
        (void)device.WaitIdle();
        EndHost();
        pool.reset();
        from.reset();
        to.reset();
        runtime.reset();
    }
    // One frame, with everything submitted at its end unless told otherwise.
    void Frame(bool drain = true) {
        host->SubmitEpoch(0, {});
        host->SealSubmitted();
        if (drain) host->DrainSubmissions("test");
        runtime->RetireDetached();
        runtime->WakeDeleter();
        ++frames;
    }
    // Until the condition holds, with the GPU idle each time. False after the deadline.
    template <class Condition>
    bool Until(Condition condition) {
        const org::test::Deadline deadline;
        while (!condition()) {
            if (deadline.Passed()) return false;
            Frame();
            (void)device.WaitIdle();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }
    void Run(size_t count) {
        for (size_t i = 0; i < count; ++i) {
            Frame();
            (void)device.WaitIdle();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    org::runtime::IUploadService& Uploads() { return *runtime->Uploads(); }
    Item Make(uint64_t seed, uint64_t bytes, const char* kind = "test") { return pool->Create(BytesOf(seed, bytes).data(), bytes, kind, Uploads(), std::make_shared<uint64_t>(seed)); }

    // Copies a range's bytes back through its place in its buffer.
    std::vector<uint8_t> Read(const org::Range& range) {
        rhi::CommandAllocatorPtr allocator;
        rhi::CommandListPtr list;
        ENSURE(device.CreateCommandAllocator(rhi::QueueKind::Graphics, allocator) == rhi::Result::Ok);
        ENSURE(device.CreateCommandList(rhi::QueueKind::Graphics, allocator.Get(), list) == rhi::Result::Ok);
        auto readback = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Readback, range.Size());
        const auto full = rhi::FullMemoryBarrier();
        list->Barriers(rhi::BarrierBatch{.globals = {&full, 1}});
        list->CopyBufferRegion(readback->GetAPIResource().GetHandle(), 0, range.Resource()->GetAPIResource().GetHandle(), range.Offset(), range.Size());
        list->Barriers(rhi::BarrierBatch{.globals = {&full, 1}});
        list->End();
        const rhi::CommandList lists[] = {list.Get()};
        host->DrainSubmissions("test");
        rhi::TimelinePtr timeline;
        ENSURE(device.CreateTimeline(timeline, 0, "test readback") == rhi::Result::Ok);
        const rhi::TimelinePoint signal{timeline->GetHandle(), 1};
        rhi::SubmitDesc submit{};
        submit.signals = {&signal, 1};
        ENSURE(device.GetQueue(rhi::QueueKind::Graphics).Submit(lists, submit) == rhi::Result::Ok);
        ENSURE(timeline->HostWait(1) == rhi::Result::Ok);
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
        void* mapped = nullptr;
        readback->GetAPIResource().Map(&mapped, 0, range.Size());
        ENSURE(mapped);
        std::vector<uint8_t> bytes(static_cast<const uint8_t*>(mapped), static_cast<const uint8_t*>(mapped) + range.Size());
        readback->GetAPIResource().Unmap(0, 0);
        return bytes;
    }
    // The object's bytes, and zeros behind them.
    bool Right(const org::Range& range, uint64_t seed, uint64_t bytes) {
        const auto read = Read(range);
        for (uint64_t i = 0; i < read.size(); ++i)
            if (read[i] != (i < bytes ? ByteOf(seed, i) : 0)) {
                std::fprintf(stderr, "object %llu: byte %llu of %llu is %02x, offset %llu\n", seed, i, bytes, read[i], range.Offset());
                return false;
            }
        return true;
    }
    uint64_t LiveBytes() {
        uint64_t live = 0;
        for (const auto& page : pool->MakeReport().pages) live += page.live;
        return live + pool->MakeReport().ownBytes;
    }
    // Everything was given back: no live byte, and no page but the open one and the reserve.
    bool Empty() {
        const auto report = pool->MakeReport();
        for (const auto& page : report.pages)
            if (page.live || page.listed || page.state == RangePool::Page::State::Full) return false;
        return !report.ownBuffers && report.kinds.empty();
    }
};

// ---- without a device ----

int RunChoice(rhi::Device) {
    using org::ranges::PageLoad;
    using org::ranges::PagesToEmpty;
    const org::ranges::CompactionRule rule{.pageBytes = 100, .holesPercent = 10, .holesSlackBytes = 50};
    CHECK(PagesToEmpty({}, rule).empty());
    // 150 of holes in two pages against 5 and 50: the emptier page goes, and then the other's 60 are still more than allowed.
    const std::vector<PageLoad> two{{0, 40, true}, {1, 10, true}};
    CHECK(PagesToEmpty(two, rule) == std::vector<uint32_t>{1, 0});
    // A page nobody's object is in, though ranges are held in it, is neither chosen nor counted.
    const std::vector<PageLoad> held{{0, 0, true}, {1, 0, true}, {2, 90, true}};
    CHECK(PagesToEmpty(held, rule).empty());
    // Nor is a page with an address outside.
    CHECK(PagesToEmpty(std::vector<PageLoad>{{1, 1, true, true}, {2, 90, true}}, rule).empty());
    // The open page isn't chosen either, but its empty space is memory like any other.
    CHECK(PagesToEmpty(std::vector<PageLoad>{{0, 55, false}, {2, 90, true}}, rule).empty());
    CHECK(PagesToEmpty(std::vector<PageLoad>{{0, 1, false}, {2, 90, true}}, rule) == std::vector<uint32_t>{2});
    // Pages that are nearly full are emptied as well when the holes are too many together.
    std::vector<PageLoad> dense;
    for (uint32_t i = 0; i < 20; ++i) dense.push_back({i, 80, true});
    CHECK(PagesToEmpty(dense, rule).size() == 10);  // 400 of holes, 210 allowed, 20 for each page
    auto always = rule;
    always.always = true;
    CHECK(PagesToEmpty(std::vector<PageLoad>{{0, 100, true}, {1, 0, true}}, always) == std::vector<uint32_t>{0});
    return 0;
}

// ---- sizes ----

int RunSizes(rhi::Device device) {
    World world(device, {});
    const uint64_t sizes[] = {1, 63, 64, 65, 2 * kMB - 63, 2 * kMB, 2 * kMB + 1, 16 * kMB - 1, 16 * kMB, 16 * kMB + 1, 64 * kMB, 64 * kMB + 1, 200 * kMB};
    std::vector<Item> items;
    for (const auto bytes : sizes) items.push_back(world.Make(items.size() + 1, bytes));
    CHECK(world.Until([&] { return std::ranges::all_of(items, [](const Item& item) { return item->Current()->Settled(); }); }));
    for (size_t i = 0; i < items.size(); ++i) {
        const auto range = items[i]->Current();
        CHECK(range->InPage() == (sizes[i] <= 2 * kMB));
        CHECK(items[i]->Bytes() == sizes[i] && range->Size() >= sizes[i] && range->Size() - sizes[i] < 64);
        const auto* record = range->Resource()->CurrentRelocationRecord();
        CHECK(record && record->GetClass() == org::relocation::Class::Pinned);
        CHECK(range->Offset() % 64 == 0 && range->Ref() && range->Address());
        CHECK(world.Right(*range, i + 1, sizes[i]));
        // The cheap question.
        auto ref = range->Ref();
        CHECK(range->Contains(ref, range->Size()) && !range->Contains(ref, range->Size() + 1));
        ref.byteOffset += static_cast<uint32_t>(range->Size());
        CHECK(!range->Contains(ref, 1));
        --ref.byteOffset;
        CHECK(range->Contains(ref, 1) && !range->Contains(ref, 2));
        if (range->InPage()) {
            CHECK(range->Ref().byteOffset == range->Offset());
            const auto found = world.pool->Find(range->Ref());
            CHECK(found && found->contents == items[i]->Contents() && found->bytes == sizes[i]);
        }
    }
    // The page has a block of its own (MemoryGroup::PinnedBuffers), so dropping the page frees the block.
    struct Pages {
        size_t seen = 0, found = 0, besidePage = 0;
        rhi::ResourceHandle page, own;
    } pages;
    pages.page = items[0]->Current()->Resource()->GetAPIResource().GetHandle();
    pages.own = items[6]->Current()->Resource()->GetAPIResource().GetHandle();  // one that is in a block, to see that the search works
    org::DeviceManager::GetInstance().GetAllocator()->VisitBlocks(rhi::MemorySegmentGroup::Local,
        [](void* to, const rhi::ma::BlockVisit&, const rhi::ma::BlockAllocationVisit* allocations, uint32_t count) {
            auto& pages = *static_cast<Pages*>(to);
            size_t used = 0, foundHere = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (!allocations[i].allocation) continue;
                const auto handle = allocations[i].allocation->GetResource().GetHandle();
                pages.seen += handle.index == pages.own.index && handle.generation == pages.own.generation;
                ++used;
                foundHere += handle.index == pages.page.index && handle.generation == pages.page.generation;
            }
            pages.found += foundHere;
            if (foundHere) pages.besidePage += used - foundHere;
        }, &pages);
    if (pages.seen != 1 || pages.found != 1 || pages.besidePage)
        std::fprintf(stderr, "sizes: the blocks hold %zu of the own allocation and %zu of the page, with %zu others beside it\n", pages.seen, pages.found, pages.besidePage);
    CHECK(pages.seen == 1 && pages.found == 1 && !pages.besidePage);

    const auto refused = [&](uint64_t bytes) {
        const auto before = world.pool->PageBytes();
        try {
            (void)world.pool->Allocate(bytes, "refused");
            return false;
        } catch (const std::length_error& error) {
            return world.pool->PageBytes() == before && std::strstr(error.what(), "refused") != nullptr;
        }
    };
    constexpr uint64_t kFour = 1ull << 32;
    for (const uint64_t bytes : {uint64_t{0}, kFour - 64, kFour - 63, kFour - 1, kFour, kFour + 64, UINT64_MAX, world.pool->Largest() + 1}) {
        if (bytes && bytes <= world.pool->Largest()) continue;  // a device that takes buffers this large
        CHECK(refused(bytes));
    }
    items.clear();
    CHECK(world.Until([&] { return world.Empty(); }));
    CHECK(!world.pool->Misses());
    return 0;
}

int RunDeviceLimit(rhi::Device device) {
    World world(device, {.largest = 128 * kMB});
    CHECK(world.pool->Largest() == 128 * kMB);
    bool refused = false;
    try {
        (void)world.pool->Allocate(128 * kMB + 4);
    } catch (const std::length_error&) {
        refused = true;
    }
    CHECK(refused);
    CHECK(world.pool->Allocate(128 * kMB));
    return 0;
}

// The worker makes the next page as soon as one is opened, so only the first is made by the thread that creates.
int RunPagesAhead(rhi::Device device) {
    World world(device, {});
    const auto ready = [&] {
        const auto report = world.pool->MakeReport();
        return std::ranges::any_of(report.pages, [](const auto& page) { return page.state == RangePool::Page::State::Reserve; });
    };
    std::vector<std::shared_ptr<const org::Range>> ranges;
    for (uint32_t page = 0; page < 6; ++page) {
        for (uint32_t i = 0; i < 8; ++i) ranges.push_back(world.pool->Allocate(2 * kMB, "ahead"));
        CHECK(world.Until(ready));
    }
    const auto report = world.pool->MakeReport();
    CHECK(report.pagesMade == 7 && report.pagesMadeInline == 1 && report.slowestInlineMilliseconds > 0);
    return 0;
}

// Every object with a buffer of its own: no page and no compactor.
int RunOwnOnly(rhi::Device device) {
    World world(device, {.largestInPage = 0, .always = true});
    std::vector<Item> items;
    for (uint64_t i = 1; i <= 40; ++i) items.push_back(world.Make(i, i * 777));
    world.Run(10);
    CHECK(!world.pool->PageBytes() && !world.pool->MovesEnd());
    for (uint64_t i = 1; i <= 40; ++i) {
        CHECK(!items[i - 1]->Current()->InPage() && world.Right(*items[i - 1]->Current(), i, i * 777));
    }
    items.clear();
    CHECK(world.Until([&] { return world.Empty(); }));
    return 0;
}

// A large object staged between small ones by four threads, and the staging for it goes.
int RunLargeAmongSmall(rhi::Device device) {
    World world(device, {});
    const auto mapped = [] {
        rhi::ma::Statistics statistics{};
        (void)org::memory::MemoryGroupStatistics(org::MemoryGroup::Mapped, statistics);
        return statistics.allocationBytes;
    };
    constexpr uint64_t kLarge = 40 * kMB;
    struct Made {
        uint64_t seed = 0, bytes = 0;
        Item item;
    };
    std::array<std::vector<Made>, 4> made;
    {
        std::vector<std::jthread> threads;
        for (uint64_t thread = 0; thread < made.size(); ++thread)
            threads.emplace_back([&, thread] {
                std::mt19937 rng(static_cast<uint32_t>(thread));
                for (uint64_t i = 0; i < 200; ++i) {
                    const uint64_t seed = thread * 1000 + i + 1, bytes = thread == 1 && i == 100 ? kLarge : 1 + rng() % 30000;
                    made[thread].push_back({seed, bytes, world.Make(seed, bytes)});
                }
            });
    }
    world.Run(4);
    for (const auto& list : made)
        for (const auto& object : list) CHECK(world.Right(*object.item->Current(), object.seed, object.bytes));
    for (int i = 0; i < 12; ++i) {
        made[0].push_back({});
        made[0].back().item = world.Make(1, 64);  // each takes a batch from the uploader's pool
        world.Run(1);
    }
    CHECK(mapped() < kLarge);
    CHECK(!world.pool->Misses());
    return 0;
}

// The padding behind an object isn't read from the caller.
int RunUnmappedTail(rhi::Device device) {
    World world(device, {});
    SYSTEM_INFO system{};
    GetSystemInfo(&system);
    auto* memory = static_cast<uint8_t*>(VirtualAlloc(nullptr, system.dwPageSize * 2, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    CHECK(memory);
    DWORD old = 0;
    CHECK(VirtualProtect(memory + system.dwPageSize, system.dwPageSize, PAGE_NOACCESS, &old));
    constexpr uint64_t kBytes = 101;
    auto* data = memory + system.dwPageSize - kBytes;
    for (uint64_t i = 0; i < kBytes; ++i) data[i] = ByteOf(7, i);
    const auto item = world.pool->Create(data, kBytes, "tail", world.Uploads());
    world.Run(3);
    CHECK(world.Right(*item->Current(), 7, kBytes));
    VirtualFree(memory, 0, MEM_RELEASE);
    return 0;
}

// ---- uploads ----

// Neighbours in one page, staged one after the other. Each must be held until its copy is done or the batch is dropped.
int RunDroppedUpload(rhi::Device device) {
    World world(device, {});
    const auto stage = [&](org::runtime::StagedUploadBatch& batch, const Lease& range, uint64_t seed) {
        const auto data = BytesOf(seed, 100);
        batch.StageOwned(org::runtime::UploadTarget::FromShared(range->Resource()), range->Offset(), data.data(), 100, range->Size(), range);
    };
    auto batch = org::runtime::StagedUploadBatch::Create(4096);
    std::weak_ptr<const org::Range> watch[2];
    uint64_t offsets[2]{};
    for (int i = 0; i < 2; ++i) {
        const auto range = world.pool->Allocate(100, "staged");
        stage(*batch, range, 1 + i);
        watch[i] = range;
        offsets[i] = range->Offset();
    }
    CHECK(offsets[1] == offsets[0] + 128 && batch->Entries().size() == 1);  // one copy for both
    world.Run(8);
    CHECK(watch[0].lock() && watch[1].lock() && world.LiveBytes() == 256);
    // Dropped: both go, and neither counts as written.
    {
        const auto kept = watch[1].lock();
        batch->Reset();
        CHECK(watch[0].expired());
        world.Run(8);
        CHECK(!kept->Settled());
    }
    CHECK(world.Until([&] { return world.Empty(); }));

    // The memory of the batch is used again, so what is behind an object has to be cleared.
    {
        const auto full = world.pool->Allocate(1024, "staged");
        const auto data = BytesOf(9, 1024);
        batch->StageOwned(org::runtime::UploadTarget::FromShared(full->Resource()), full->Offset(), data.data(), 1024, 1024, full);
        batch->Reset();
    }
    // Submitted: held until the GPU is done, and written then.
    const auto first = world.pool->Allocate(100, "staged"), second = world.pool->Allocate(100, "staged");
    stage(*batch, first, 3);
    stage(*batch, second, 4);
    world.Uploads().SubmitStagedUploads(batch);
    CHECK(!first->Settled());
    CHECK(world.Until([&] { return first->Settled() && second->Settled(); }));
    CHECK(world.Right(*first, 3, 100) && world.Right(*second, 4, 100));
    // The batch is kept for its memory, and keeps no page: it names none any more.
    CHECK(std::ranges::none_of(batch->Entries(), [](const auto& entry) { return static_cast<bool>(entry.target.pinned); }));
    return 0;
}

// Everything goes at once, also what the going of it marks.
int RunDrain(rhi::Device device) {
    World world(device, {.pageBytes = 1 * kMB, .largestInPage = kMB / 4});
    std::vector<Item> items;
    for (uint64_t i = 0; i < 200; ++i) items.push_back(world.Make(i, 30000));
    items.push_back(world.Make(1, 3 * kMB));
    world.Run(4);
    CHECK(world.pool->MakeReport().pages.size() > 4);
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    // A range without a holder still waits for the frames that may read it.
    const auto live = world.LiveBytes();
    items.front().reset();
    CHECK(world.LiveBytes() == live);
    items.clear();
    // What the frames retired may still be with the deleter, which DrainAll doesn't wait for: the runtime's end drains it first, too.
    org::runtime::Deleter::Shared()->Drain();
    org::DeletionManager::GetInstance().DrainAll();
    CHECK(world.Empty());
    const auto waiting = org::DeletionManager::GetInstance().GetStats();
    CHECK(!waiting.ownerCount && !waiting.trackedAllocationCount);
    return 0;
}

// ---- moves ----

struct Object {
    uint64_t seed = 0, bytes = 0;
    Item item;
    Lease held;  // a range it had once
    uint64_t moved = 0;
};

// Objects come and go and are always on the move. Ranges that went are poisoned, so whoever reads one without holding it reads
// nonsense.
int RunMoves(rhi::Device device) {
    World world(device, {.pageBytes = 1 * kMB, .largestInPage = kMB / 8, .always = true, .poison = true});
    std::mt19937 rng(5);
    std::vector<Object> objects;
    uint64_t seed = 0;
    const auto add = [&] {
        const uint64_t bytes = rng() % 50 ? 1 + rng() % 20000 : kMB / 8 + 1 + rng() % kMB;
        objects.push_back({++seed, bytes, world.Make(seed, bytes)});
    };
    for (int i = 0; i < 500; ++i) add();
    uint64_t cursor = world.pool->MovesEnd();
    bool complete = true;
    const auto listen = [&] {
        complete &= world.pool->ReadMoves(cursor, [&](const org::RangeMoves& moves) {
            for (const auto contents : moves.contents)
                for (auto& object : objects) object.moved += object.item->Contents() == contents;
        });
    };
    // The batches are planned on other threads: the frames go on until enough were moved.
    const auto enough = [&] {
        uint64_t twice = 0, elsewhere = 0;
        for (const auto& object : objects) {
            const auto current = object.item->Current();
            twice += current->InPage() && object.moved >= 2;
            elsewhere += object.held && object.held != current;
        }
        return world.pool->MakeReport().batches > 20 && twice > 50 && elsewhere > 10;
    };
    const org::test::Deadline deadline;
    for (int frame = 0; frame < 400 || (!enough() && !deadline.Passed()); ++frame) {
        for (int i = 0; i < 5; ++i) {
            auto& victim = objects[rng() % objects.size()];
            victim = std::move(objects.back());
            objects.pop_back();
            add();
        }
        auto& holder = objects[rng() % objects.size()];
        if (!holder.held) holder.held = holder.item->Current();
        else holder.held.reset();
        world.Frame(frame % 3 != 0);
        listen();
        if (frame % 8 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(complete);
    const auto report = world.pool->MakeReport();
    uint64_t twice = 0, elsewhere = 0;
    for (const auto& object : objects) {
        const auto current = object.item->Current();
        if (!current->InPage()) {
            CHECK(!object.moved);
        } else {
            twice += object.moved >= 2;
        }
        CHECK(world.Right(*current, object.seed, object.bytes));
        // A lease from before the switch still reads the object.
        if (object.held) {
            elsewhere += object.held != current;
            CHECK(world.Right(*object.held, object.seed, object.bytes));
        }
    }
    std::printf("  %llu batches, %llu moved, %llu of %zu objects twice or more, %llu old leases read\n", report.batches, report.moved, twice, objects.size(), elsewhere);
    CHECK(report.batches > 20 && !report.failedBatches && twice > 50 && elsewhere > 10);
    world.pool->SetPaused(true);
    // The lists agree when nothing moves: each current range is in its page's list, and `live` is the sum of the ranges.
    for (auto& object : objects) object.held.reset();
    CHECK(world.Until([&] {
        const auto now = world.pool->MakeReport();
        return world.pool->GetBatchState() == BatchState::None && now.left.empty()
            && std::ranges::all_of(now.pages, [](const auto& page) { return page.live == page.listed; });
    }));
    uint64_t expected = 0, live = 0;
    for (const auto& object : objects) {
        const auto current = object.item->Current();
        if (!current->InPage()) continue;
        expected += current->Size();
        const auto found = world.pool->Find(current->Ref());
        CHECK(found && found->contents == object.item->Contents());
    }
    for (const auto& page : world.pool->MakeReport().pages) live += page.live;
    CHECK(live == expected);
    objects.clear();
    CHECK(world.Until([&] { return world.Empty(); }));
    CHECK(!world.pool->Misses());
    return 0;
}

// Pages full of objects, most of which go. What is left is brought together, and a range somebody keeps for good, or an address
// somebody outside has, costs its page and nothing more.
int RunSettles(rhi::Device device) {
    World world(device, {.pageBytes = 1 * kMB, .largestInPage = kMB / 8, .holesSlackBytes = 2 * kMB});
    world.pool->SetPaused(true);
    std::vector<Object> objects;
    for (uint64_t i = 1; i <= 2000; ++i) objects.push_back({i, 16000, world.Make(i, 16000)});
    const auto own = world.Make(9999, 5 * kMB);
    world.Run(4);
    const auto before = world.pool->PageBytes();
    // One in ten stays. The first page keeps the fewest, so it is the first to be emptied.
    std::vector<Object> kept;
    for (size_t i = 0; i < objects.size(); ++i)
        if (i % 10 == 5 && (i > 64 || i == 5)) kept.push_back(std::move(objects[i]));
    objects.clear();
    const auto held = kept[0].item->Current();        // of the first page
    const auto outside = kept[20].item->Current(), beside = kept[15].item->Current();
    CHECK(beside->Resource() == outside->Resource());
    outside->HandOut();
    const auto ownRange = own->Current();
    world.Run(6);
    world.pool->SetPaused(false);
    CHECK(world.Until([&] {
        // 200 objects of 16000 bytes are 3.1 MB. With 10 % and 2 MB of holes, the open page, the reserve and two pages that are kept.
        return world.pool->PageBytes() <= 10 * kMB;
    }));
    world.Run(10);
    const auto batches = world.pool->MakeReport().batches;
    world.Run(30);
    CHECK(world.pool->MakeReport().batches == batches);  // at rest
    std::printf("  %llu MB of pages before, %llu after, %llu batches\n", before / kMB, world.pool->PageBytes() / kMB, batches);
    CHECK(kept[0].item->Current() != held && kept[20].item->Current() == outside && kept[15].item->Current() == beside && own->Current() == ownRange);
    const auto report = world.pool->MakeReport();
    CHECK(report.left.size() == 1 && report.left[0].seconds > 0 && !report.left[0].handedOut);
    CHECK(std::ranges::count_if(report.pages, [](const auto& page) { return page.handedOut == 1; }) == 1);
    CHECK(world.Right(*held, kept[0].seed, kept[0].bytes));
    // The new range knows what the object was made with, and both count the moves.
    const auto* origin = kept[0].item->Current()->Origin();
    CHECK(origin && origin == held->Origin() && *static_cast<const uint64_t*>(origin->note.get()) == kept[0].seed);
    CHECK(origin->moves.load() >= 1 && !origin->written.load() && !outside->Origin()->moves.load());
    for (const auto& object : kept) CHECK(world.Right(*object.item->Current(), object.seed, object.bytes));
    for (const auto& line : report.Lines()) CHECK(line.find("FAULT") == std::string::npos);
    CHECK(!world.pool->Misses());
    return 0;
}

// Keeps the submission thread busy until it goes.
struct Block {
    std::shared_ptr<std::binary_semaphore> go = std::make_shared<std::binary_semaphore>(0);
    std::shared_ptr<std::atomic<bool>> there = std::make_shared<std::atomic<bool>>(false);
    explicit Block(org::GraphHost& host) {
        host.EnqueueOnSubmitThread([go = go, there = there] {
            there->store(true);
            go->acquire();
        });
        while (!there->load()) std::this_thread::yield();
    }
    void Open() {
        if (go) go->release();
        go.reset();
    }
    ~Block() { Open(); }
};

struct Moving {
    World world;
    std::vector<Object> objects;
    explicit Moving(rhi::Device device) : world(device, {.pageBytes = 1 * kMB, .largestInPage = kMB / 8, .always = true}) {
        world.pool->SetPaused(true);
        for (uint64_t i = 1; i <= 300; ++i) objects.push_back({i, 16000, world.Make(i, 16000)});
        world.Run(6);
    }
    // Brings a batch into that state. No frame runs on. `block` keeps it queued.
    bool Bring(BatchState state, std::optional<Block>& block) {
        world.pool->SetPaused(false);
        const auto wait = [&](BatchState for_) {
            const org::test::Deadline deadline;
            while (world.pool->GetBatchState() != for_)
                if (deadline.Passed()) return false;
            return true;
        };
        if (!wait(BatchState::Ready)) return false;
        world.pool->SetPaused(true);
        if (state == BatchState::Ready) return true;
        if (state == BatchState::Queued) block.emplace(*world.host);
        (void)world.host->CommitRelocations();
        return wait(state);
    }
    std::vector<Lease> Ranges() const {
        std::vector<Lease> ranges;
        for (const auto& object : objects) ranges.push_back(object.item->Current());
        return ranges;
    }
    bool AllRight() {
        for (const auto& object : objects)
            if (object.item && !world.Right(*object.item->Current(), object.seed, object.bytes)) return false;
        return true;
    }
};

// Objects that go while their move is under way, in each state.
int RunGoneWhileMoving(rhi::Device device) {
    for (const auto state : {BatchState::Ready, BatchState::Queued, BatchState::Submitted}) {
        Moving moving(device);
        std::optional<Block> block;
        CHECK(moving.Bring(state, block));
        for (size_t i = 0; i < moving.objects.size(); i += 2) moving.objects[i].item.reset();
        block.reset();
        CHECK(moving.world.Until([&] { return moving.world.pool->MovesEnd() > 0; }));
        CHECK(moving.AllRight());
        CHECK(moving.world.Until([&] { return moving.world.LiveBytes() == 150 * 16000; }));
        moving.objects.clear();
        CHECK(moving.world.Until([&] { return moving.world.Empty(); }));
        CHECK(!moving.world.pool->Misses());
    }
    return 0;
}

// Objects written again, and one handed out, while their move is under way, in each state: they stay where they are, with the written
// bytes and a new number, and readers hear of it.
int RunWritten(rhi::Device device) {
    for (const auto state : {BatchState::Ready, BatchState::Queued, BatchState::Submitted}) {
        Moving moving(device);
        auto& world = moving.world;
        std::optional<Block> block;
        CHECK(moving.Bring(state, block));
        const auto before = moving.Ranges();
        uint64_t cursor = world.pool->MovesEnd();
        std::vector<uint64_t> names, heard;
        for (size_t i = 0; i < moving.objects.size(); i += 2) {
            auto& object = moving.objects[i];
            names.push_back(object.item->Contents());
            object.seed += 1000;
            RangePool::Write(object.item, 0, BytesOf(object.seed, object.bytes).data(), object.bytes, world.Uploads());
        }
        const auto handed = moving.objects[1].item->HandOut();
        block.reset();
        CHECK(world.Until([&] {
            (void)world.pool->ReadMoves(cursor, [&](const org::RangeMoves& moves) { heard.insert(heard.end(), moves.contents.begin(), moves.contents.end()); });
            return world.pool->GetBatchState() == BatchState::None
                && std::ranges::all_of(names, [&](uint64_t name) { return std::ranges::find(heard, name) != heard.end(); });
        }));
        size_t moved = 0;
        for (size_t i = 0; i < moving.objects.size(); ++i) {
            const auto& item = moving.objects[i].item;
            if (i % 2) moved += item->Current() != before[i];
            else CHECK(item->Current() == before[i] && item->Contents() != names[i / 2]);
            CHECK(before[i]->Origin()->written.load() == (i % 2 == 0));
        }
        CHECK(moved && moving.objects[1].item->Current() == handed && handed == before[1]);
        CHECK(moving.AllRight());
        CHECK(!world.pool->Misses());
    }
    return 0;
}

// The copies can't be submitted, or are never run: the objects stay where they are, and both ranges of each move come back.
int RunFailedBatch(rhi::Device device) {
    for (const int how : {0, 1, 2}) {
        Moving moving(device);
        auto& world = moving.world;
        std::optional<Block> block;
        CHECK(moving.Bring(BatchState::Ready, block));
        const auto before = moving.Ranges();
        org::relocation::CommitContext context;
        if (how == 0) context.copySlot = 5;                                                      // no such queue
        else if (how == 1) context.enqueue = [](std::function<void()>) { return true; };         // dropped without running
        else context.enqueue = [](std::function<void()>) { return false; };                      // no room
        CHECK(!world.pool->Commit(context));
        if (how == 2) {
            CHECK(world.pool->GetBatchState() == BatchState::Ready);
            CHECK(world.Until([&] { return world.pool->MovesEnd() == 1; }));
            CHECK(moving.Ranges() != before && moving.AllRight());
            continue;
        }
        CHECK(world.pool->GetBatchState() == BatchState::Failed);
        CHECK(!world.pool->Commit(context));
        CHECK(world.pool->GetBatchState() == BatchState::None && world.pool->MakeReport().failedBatches == 1);
        CHECK(!world.pool->MovesEnd() && moving.Ranges() == before);
        CHECK(world.Until([&] { return world.LiveBytes() == 300 * 16000; }));
        // The next one works.
        world.pool->SetPaused(false);
        CHECK(world.Until([&] { return world.pool->MovesEnd() > 0; }));
        CHECK(moving.AllRight() && !world.pool->Misses());
    }
    return 0;
}

// The graphs are built anew, or the host goes and another comes, while a batch is under way. Its copies belong to no graph, so it ends
// as it would have, or it never ran and nothing is switched.
int RunRebuilt(rhi::Device device) {
    for (const bool newHost : {false, true})
        for (const auto state : {BatchState::Ready, BatchState::Queued, BatchState::Submitted}) {
            Moving moving(device);
            auto& world = moving.world;
            std::optional<Block> block;
            CHECK(moving.Bring(state, block));
            auto before = moving.Ranges();
            std::jthread opens;
            if (block) opens = std::jthread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                block->Open();
            });
            if (newHost) {
                world.EndHost();
            } else {
                world.host->DestroyGraph();
                world.host->RequestRebuild("test");
            }
            if (opens.joinable()) opens.join();
            const auto after = world.pool->GetBatchState();
            CHECK(!world.pool->MovesEnd() && moving.Ranges() == before);
            // Ran or dropped, never in between.
            CHECK(after == (state == BatchState::Ready ? BatchState::Ready : after == BatchState::Failed && state == BatchState::Queued ? after : BatchState::Submitted));
            if (newHost) world.MakeHost();
            const bool failed = after == BatchState::Failed;
            std::printf("  %s, batch %s: %s\n", newHost ? "new host" : "rebuilt graph", state == BatchState::Ready ? "ready" : state == BatchState::Queued ? "queued" : "submitted",
                failed ? "dropped" : "finished");
            if (failed) CHECK(world.Until([&] { return world.pool->GetBatchState() == BatchState::None; }));
            else CHECK(world.Until([&] { return world.pool->MovesEnd() == 1; }));
            CHECK((moving.Ranges() == before) == failed);
            CHECK(moving.AllRight());
            before.clear();
            CHECK(world.Until([&] { return world.LiveBytes() == 300 * 16000; }));
            CHECK(!world.pool->Misses());
        }
    return 0;
}

// The pool is closed, and then the host and the runtime go, while a batch is under way: nothing is switched, and both ranges of each
// move come back. The last case doesn't close it, so the runtime does.
int RunTornDown(rhi::Device device) {
    for (const bool close : {true, false})
        for (const auto state : {BatchState::Ready, BatchState::Queued, BatchState::Submitted}) {
            Moving moving(device);
            auto& world = moving.world;
            std::optional<Block> block;
            CHECK(moving.Bring(state, block));
            auto before = moving.Ranges();
            if (close) {
                world.pool->Close();
                CHECK(moving.Ranges() == before && !world.pool->MovesEnd());
                bool refused = false;
                try {
                    (void)world.pool->Allocate(64);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                CHECK(refused);
                block.reset();
                CHECK(world.Until([&] { return world.LiveBytes() == 300 * 16000; }));
                CHECK(moving.AllRight());
                moving.objects.clear();
            } else {
                block.reset();
                (void)device.WaitIdle();
                world.EndHost();
                CHECK(moving.Ranges() == before);
                moving.objects.clear();
            }
            const auto pool = world.pool;
            const std::weak_ptr<const org::Range> watch = before[0];
            before.clear();
            world.End();
            const auto report = pool->MakeReport();
            CHECK(watch.expired() && report.pages.empty() && !report.ownBuffers && report.kinds.empty() && !report.misses);
            CHECK(!RangePool::Active());
        }
    return 0;
}

// The pool is closed at a random moment while the submission thread may be recording the copies.
int RunClosedWhileRecording(rhi::Device device) {
    std::mt19937 rng(3);
    uint64_t seen[2]{};
    for (int round = 0; round < 40; ++round) {
        Moving moving(device);
        std::optional<Block> block;
        CHECK(moving.Bring(BatchState::Ready, block));
        (void)moving.world.host->CommitRelocations();
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(rng() % (round % 2 ? 300 : 3000));
        while (std::chrono::steady_clock::now() < until) {
        }
        ++seen[moving.world.pool->GetBatchState() == BatchState::Submitted];
        const auto before = moving.Ranges();
        moving.world.pool->Close();
        CHECK(moving.world.Until([&] { return moving.world.LiveBytes() == 300 * 16000; }));
        CHECK(moving.Ranges() == before);
        if (round % 10 == 0) CHECK(moving.AllRight());
        CHECK(!moving.world.pool->Misses());
    }
    std::printf("  closed before the end of the recording %llu times, after it %llu times\n", seen[0], seen[1]);
    CHECK(seen[0]);
    return 0;
}

struct Test {
    const char* name;
    int (*run)(rhi::Device);
};
constexpr Test kTests[] = {
    {"choice", RunChoice}, {"sizes", RunSizes}, {"device limit", RunDeviceLimit}, {"own buffers only", RunOwnOnly}, {"pages ahead", RunPagesAhead},
    {"large among small", RunLargeAmongSmall}, {"unmapped tail", RunUnmappedTail}, {"dropped upload", RunDroppedUpload}, {"drain", RunDrain},
    {"moves", RunMoves}, {"settles", RunSettles}, {"gone while moving", RunGoneWhileMoving}, {"written", RunWritten}, {"failed batch", RunFailedBatch},
    {"rebuilt", RunRebuilt}, {"torn down", RunTornDown}, {"closed while recording", RunClosedWhileRecording},
};

} // namespace

int main(int argc, char** argv) {
    std::string only;
    bool debug = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (name == "--debug") debug = true;
        else if (name == "--backend" && i + 1 < argc) g_d3d12 = !std::strcmp(argv[++i], "d3d12");
        else if (name == "--only" && i + 1 < argc) only = argv[++i];
    }
    spdlog::set_level(spdlog::level::warn);
    rhi::DeviceCreateInfo create{};
    create.backend = g_d3d12 ? rhi::Backend::D3D12 : rhi::Backend::Vulkan;
    create.enableDebug = debug;
    rhi::DevicePtr device;
    if ((g_d3d12 ? rhi::CreateD3D12Device(create, device) : rhi::CreateVulkanDevice(create, device)) != rhi::Result::Ok) {
        std::puts("SKIP: no device");
        return 77;
    }
    for (const auto& test : kTests) {
        if (!only.empty() && only != test.name) continue;
        const auto start = std::chrono::steady_clock::now();
        std::printf("%s\n", test.name);
        std::fflush(stdout);
        int line = -1;
        try {
            line = test.run(device.Get());
        } catch (const std::exception& error) {
            std::fprintf(stderr, "%s\n", error.what());
        }
        if (line) {
            std::fprintf(stderr, "FAILED: %s (line %d)\n", test.name, line);
            return 1;
        }
        std::printf("  passed in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return 0;
}
