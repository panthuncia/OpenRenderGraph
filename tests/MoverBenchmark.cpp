// What moving buffers costs the thread that owns the frame, and what it gives back.
//
// A trace of geometry comes and goes while a host renders: its submission thread finishes tickets, records uploads and presents to a
// window, and is always behind. Each frame boundary commits moves as it does in an application. The run ends with the percentiles of
// the boundary and of the commit's parts, how often a commit waited for another thread, the blocks of the geometry pool, and a check
// of every byte that is left.
//
//   --trace <file>       "S <index> <ms>" starts a step, "- <id>" frees, "+ <id> <bytes> <kind> <alignment>" allocates. Kinds: g geometry,
//                        o other memory, pinned in the shared blocks, w a streamed texture window, which the mover moves within the
//                        spill pool. o without an alignment is left out. Without a trace, a small built-in one runs (the smoke test).
//   --scale <n>          that many geometry buffers for each in the trace
//   --lives same|mixed   the further copies live as long as their original, or as long as another buffer of its step
//   --order game|frees|allocs|<percent>   within a step the frees and allocations are mixed, all frees come first, all allocations come first,
//                        or that share of the frees comes after the allocations ("game": see kFreesLast)
//   --layout own|shared|ranges   geometry in blocks of its own, in the shared blocks, or as ranges in the pages of a range pool, whose compactor
//                        is off, at work (mover) or always at work (steady). --moves is its batch then, and the figures of "geometry" are its pages
//   --load off|mover|steady|stress   geometry stays, the mover moves it, or beside the mover every boundary also moves --moves buffers: prepared
//                        on a thread as the mover's are (steady), or by the commit itself (the service's stress switch)
//   --series <file>      the blocks every half second, with the trace's time
//   --moves <n>          a batch, of each of them
//   --check 0|1          a range pool's checks (on), which add a lock and a search to each new range
//   --settle <s>         how long the run goes on after a trace's last step
//   --backend vulkan|d3d12    --seed <n>    --speed <f>    --novsync    --debug

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Windows.h>

#include <rhi.h>
#include <rhi_allocator.h>
#include <rhi_dx12.h>
#include <rhi_helpers.h>
#include <spdlog/spdlog.h>

#include "OpenRenderGraph/DeviceMemory.h"
#include "OpenRenderGraph/ExternalClient.h"
#include "OpenRenderGraph/GraphHost.h"
#include "OpenRenderGraph/Runtime.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ExternalBufferResource.h"
#include "Resources/Mover.h"
#include "Resources/RangePool.h"
#include "Resources/Relocation.h"
#include "TestSupport.h"
#include "TestTaskService.h"

namespace {

using Clock = std::chrono::steady_clock;
double Milliseconds(Clock::time_point from, Clock::time_point to = Clock::now()) { return std::chrono::duration<double, std::milli>(to - from).count(); }

// How late the frees of a step come beside its allocations. A traced game's blocks fit this share best.
constexpr double kFreesLast = 0.1;

struct Options {
    std::string trace;
    bool d3d12 = false, vsync = true, debug = false, mover = false, steady = false, stress = false;
    bool shared = false, ranges = false, mixedLives = false;
    uint32_t scale = 1, moves = 64, seed = 1;
    double speed = 1.0, settle = 30.0;
    double freesLast = kFreesLast;  // the share of a step's frees that comes after its allocations; below 0 all come before them
    std::string series;
    bool check = true;  // a range pool's checks
};

// Memory whose last user may still be on the GPU, until some frames later.
struct Retired {
    uint64_t frame = 0;
    std::deque<std::pair<uint64_t, std::shared_ptr<const void>>> items;
    void Add(std::shared_ptr<const void> item) { items.emplace_back(frame, std::move(item)); }
    void Next() {
        constexpr uint64_t kFrames = 8;
        for (++frame; !items.empty() && items.front().first + kFrames < frame;) items.pop_front();
    }
};

// A streamed texture's memory: its owner moves it by making it again in the spill pool.
struct Window final : org::relocation::IReversion, std::enable_shared_from_this<Window> {
    struct Storage {
        std::shared_ptr<org::memory::AllocatedResource> memory;
        std::shared_ptr<org::ExternalBufferResource> resource;
    };
    rhi::Device device;
    uint64_t bytes = 0;
    Retired* retired = nullptr;
    uint64_t* moves = nullptr;
    Storage shown;

    static std::shared_ptr<Window> Make(rhi::Device device, uint64_t bytes, Retired& retired, uint64_t& moves) {
        auto window = std::make_shared<Window>();
        window->device = device;
        window->bytes = bytes;
        window->retired = &retired;
        window->moves = &moves;
        auto storage = window->Allocate(false);
        ENSURE(storage.memory);
        window->Show(std::move(storage));
        return window;
    }
    Storage Allocate(bool compaction) const {
        rhi::ma::AllocationDesc allocation{};
        allocation.flags = rhi::ma::AllocationFlagSpillable;
        if (compaction) allocation.flags |= rhi::ma::AllocationFlagCompaction;
        allocation.owner = "windows";
        Storage storage;
        if (org::memory::CreateAllocatedResource(rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Persistent, bytes), allocation, storage.memory, true)
            != rhi::Result::Ok)
            return {};
        storage.resource = org::ExternalBufferResource::CreateShared(rhi::ResourcePtr(device, storage.memory->Resource(), nullptr, storage.memory), bytes);
        return storage;
    }
    void Show(Storage storage) {
        shown = std::move(storage);
        auto& record = *shown.memory->Record();
        record.SetOwner(shown.resource);
        record.SetReversion(weak_from_this());
        record.SetClass(org::relocation::Class::ReadOnly);
    }
    void Retire() { retired->Add(std::make_shared<Storage>(std::move(shown))); }
    std::unique_ptr<org::relocation::Relocation> PrepareReversion(org::relocation::IgnoreReason& why) override {
        auto next = Allocate(true);
        if (!next.memory) {
            why = org::relocation::IgnoreReason::NoRoom;
            return nullptr;
        }
        auto move = std::make_unique<org::relocation::Relocation>();
        move->resource = shown.resource;
        move->copyTarget = next.resource;
        move->sizeBytes = bytes;
        move->adopt = [self = shared_from_this(), next] {
            // Dropped by the application while the copy ran.
            if (!self->shown.memory) return false;
            self->shown.memory->Record()->MarkMovedAway();
            self->Retire();
            self->Show(next);
            ++*self->moves;
            return true;
        };
        return move;
    }
};

struct Item {
    uint64_t bytes = 0;
    char kind = 'o';
    uint32_t alignment = 0;
    std::shared_ptr<org::Buffer> buffer;                  // geometry
    std::shared_ptr<org::RangeItem> range;                // the same, in a range pool
    std::shared_ptr<org::memory::AllocatedResource> memory;  // other memory
    std::shared_ptr<Window> window;
};
struct Event {
    uint32_t item = 0;
    bool gone = false;
    double at = 0;  // seconds
};
struct Workload {
    std::vector<Item> items;
    std::vector<Event> events;
    double end = 0;
    double begin = 0;  // ms, on the trace's clock
};

// Between two listings of the trace the order is not known. Frees and allocations are mixed over the time between them.
Workload Load(const Options& options) {
    std::string builtIn;
    if (options.trace.empty()) {
        std::mt19937 rng(1);
        uint32_t id = 0;
        for (uint32_t step = 0; step < 6; ++step) {
            builtIn += "S " + std::to_string(step) + " " + std::to_string(step * 700) + "\n";
            if (step > 1) for (uint32_t gone = (step - 2) * 1000; gone < (step - 1) * 1000; ++gone) if (gone % 7) builtIn += "- " + std::to_string(gone) + "\n";
            for (uint32_t i = 0; i < 1000; ++i) builtIn += "+ " + std::to_string(id++) + " " + std::to_string(16 + rng() % 40000) + " g\n";
        }
    }
    std::ifstream file(options.trace);
    std::istringstream text(builtIn);
    std::istream& in = options.trace.empty() ? static_cast<std::istream&>(text) : file;
    Workload work;
    std::mt19937 rng(options.seed);
    std::unordered_map<uint64_t, std::vector<uint32_t>> ids;
    std::vector<std::vector<uint32_t>> gone, came;
    std::vector<std::vector<uint32_t>> bornGeometry;  // the originals, by step
    std::vector<std::vector<uint32_t>> copies;        // whose lives are mixed, by step
    std::vector<double> times;
    for (std::string line; std::getline(in, line);) {
        std::istringstream fields(line);
        char operation = 0, kind = 0;
        uint64_t id = 0, bytes = 0;
        fields >> operation >> id;
        if (operation == 'S') {
            double at = 0;
            fields >> at;
            times.push_back(at / 1000);
            gone.emplace_back();
            came.emplace_back();
            bornGeometry.emplace_back();
            copies.emplace_back();
        } else if (operation == '-') {
            gone.back().insert(gone.back().end(), ids[id].begin(), ids[id].end());
            ids.erase(id);
        } else if (operation == '+') {
            uint32_t alignment = 0;
            fields >> bytes >> kind >> alignment;
            if (kind == 'o' && !alignment) continue;
            for (uint32_t i = 0; i < (kind == 'g' ? options.scale : 1); ++i) {
                const auto item = static_cast<uint32_t>(work.items.size());
                if (i && options.mixedLives) copies.back().push_back(item);
                else ids[id].push_back(item);
                if (!i && kind == 'g') bornGeometry.back().push_back(item);
                came.back().push_back(item);
                work.items.push_back({.bytes = ((std::max<uint64_t>)(bytes, 4) + 3) / 4 * 4, .kind = kind, .alignment = alignment});
            }
        }
    }
    if (times.empty()) return work;
    if (options.mixedLives) {
        constexpr uint32_t kStays = UINT32_MAX;
        std::vector<uint32_t> dies(work.items.size(), kStays);
        for (uint32_t step = 0; step < gone.size(); ++step)
            for (const auto item : gone[step]) dies[item] = step;
        for (size_t step = 0; step < copies.size(); ++step)
            for (const auto copy : copies[step])
                if (const auto end = dies[bornGeometry[step][rng() % bornGeometry[step].size()]]; end != kStays) gone[end].push_back(copy);
    }
    const double begin = times[0] - 1;
    for (size_t step = 0; step < times.size(); ++step) {
        auto &in = came[step], &out = gone[step];
        for (size_t i = 0; i < in.size(); ++i) std::swap(in[i], in[(std::min)(in.size() - 1, i + rng() % (64 * options.scale))]);
        std::shuffle(out.begin(), out.end(), rng);
        const double from = step ? times[step - 1] : begin, to = times[step];
        const size_t count = in.size() + out.size();
        const size_t early = out.size() - static_cast<size_t>((std::max)(options.freesLast, 0.0) * static_cast<double>(out.size()));
        for (size_t a = 0, b = 0; a + b < count;) {
            const size_t frees = a < early ? early - a : 0, allocations = in.size() - b;
            const bool free = !allocations || (frees && (options.freesLast < 0 || rng() % (frees + allocations) < frees));
            const uint32_t item = free ? out[a++] : in[b++];
            work.events.push_back({item, free, (from + (to - from) * static_cast<double>(a + b) / static_cast<double>(count) - begin) / options.speed});
        }
    }
    work.begin = begin * 1000;
    work.end = (times.back() - begin) / options.speed;
    return work;
}

// Work for the GPU, and a ticket for the submission thread.
struct LoadBindings {
    org::ResourceBindingToken from, to;
};
constexpr uint64_t kLoadBytes = 128ull << 20;
class LoadPass final : public org::TypedRenderGraphPass<LoadPass, org::EmptyPassFrameData, LoadBindings> {
public:
    LoadPass(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
    LoadBindings Declare(org::PassBuilder& builder) {
        builder.PreferQueue(org::QueueKind::Graphics);
        LoadBindings bindings;
        bindings.from = builder.CopySource(m_from);
        bindings.to = builder.CopyDestination(m_to);
        return bindings;
    }
    static void Record(const LoadBindings& bindings, org::PassRecordContext& recording) {
        const auto from = recording.Resolve(bindings.from).GetHandle(), to = recording.Resolve(bindings.to).GetHandle();
        for (int i = 0; i < 4; ++i) recording.Commands().CopyBufferRegion(to, 0, from, 0, kLoadBytes);
    }
private:
    std::shared_ptr<org::Buffer> m_from, m_to;
};
class LoadExtension final : public org::RenderGraph::IRenderGraphExtension {
public:
    LoadExtension(std::shared_ptr<org::Buffer> from, std::shared_ptr<org::Buffer> to) : m_from(std::move(from)), m_to(std::move(to)) {}
    void GatherStructuralPasses(org::RenderGraph&, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
        out.push_back(org::RenderGraph::ExternalPassDesc::Copy("load", std::make_shared<LoadPass>(m_from, m_to)).PreferQueue(org::QueueKind::Graphics).Epoch(0));
    }
private:
    std::shared_ptr<org::Buffer> m_from, m_to;
};

std::shared_ptr<org::Buffer> MakeBuffer(rhi::HeapType heap, uint64_t bytes, const char* name) {
    auto buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, heap, bytes);
    buffer->SetName(name);
    return buffer;
}

// Every buffer's contents are a piece of one pattern, at a place its number gives.
constexpr uint64_t kPatternBytes = 64ull << 20;
uint32_t PatternWord(uint64_t word) noexcept {
    uint64_t value = word * 0x9E3779B97F4A7C15ull;
    return static_cast<uint32_t>(value ^ (value >> 32));
}
uint64_t PatternOffset(uint32_t item, uint64_t bytes) noexcept { return (uint64_t{item} * 2654435761u) % ((kPatternBytes - bytes) / 4 + 1) * 4; }

LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) { return DefWindowProcW(window, message, wparam, lparam); }

// The window and its swapchain. Present runs on the submission thread.
struct Presenter {
    rhi::Device device;
    HWND window = nullptr;
    rhi::SwapchainPtr swapchain;
    rhi::TimelinePtr timeline;
    uint64_t number = 0;
    bool vsync = true;
    struct Frame {
        rhi::CommandAllocatorPtr allocator;
        rhi::CommandListPtr list;
        uint64_t done = 0;
    };
    std::array<Frame, 4> frames;

    Presenter(rhi::Device a_device, bool a_vsync) : device(a_device), vsync(a_vsync) {
        WNDCLASSW type{};
        type.lpfnWndProc = WindowProc;
        type.hInstance = GetModuleHandleW(nullptr);
        type.lpszClassName = L"ORGMoverBenchmark";
        RegisterClassW(&type);
        window = CreateWindowExW(0, type.lpszClassName, L"ORG mover benchmark", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 320, 240, nullptr, nullptr,
            type.hInstance, nullptr);
        ENSURE(window);
        ShowWindow(window, SW_SHOWNOACTIVATE);
        ENSURE(device.CreateSwapchain(window, 320, 240, rhi::Format::R8G8B8A8_UNorm, 3, true, swapchain) == rhi::Result::Ok);
        ENSURE(device.CreateTimeline(timeline, 0, "benchmark presents") == rhi::Result::Ok);
        for (auto& frame : frames) {
            ENSURE(device.CreateCommandAllocator(rhi::QueueKind::Graphics, frame.allocator) == rhi::Result::Ok);
            ENSURE(device.CreateCommandList(rhi::QueueKind::Graphics, frame.allocator.Get(), frame.list) == rhi::Result::Ok);
            frame.list->End();
        }
        (void)swapchain->SetMaximumFrameLatency(2);
    }
    ~Presenter() {
        (void)device.WaitIdle();
        swapchain.Reset();
        DestroyWindow(window);
    }
    void Present() {
        auto queue = device.GetQueue(rhi::QueueKind::Graphics);
        auto& frame = frames[++number % frames.size()];
        if (frame.done) ENSURE(timeline->HostWait(frame.done) == rhi::Result::Ok);
        frame.allocator->Recycle();
        frame.list->Recycle(frame.allocator.Get());
        rhi::TextureBarrier barrier{};
        barrier.texture = swapchain->Image(swapchain->CurrentImageIndex());
        barrier.range = {0, 1, 0, 1};
        barrier.beforeSync = barrier.afterSync = rhi::ResourceSyncState::All;
        barrier.beforeAccess = rhi::ResourceAccessType::None;
        barrier.afterAccess = rhi::ResourceAccessType::Present;
        barrier.beforeLayout = rhi::ResourceLayout::Undefined;
        barrier.afterLayout = rhi::ResourceLayout::Present;
        barrier.discard = true;
        frame.list->Barriers(rhi::BarrierBatch{.textures = {&barrier, 1}});
        frame.list->End();
        const rhi::TimelinePoint signal{timeline->GetHandle(), number};
        const rhi::CommandList lists[] = {frame.list.Get()};
        rhi::SubmitDesc submit{};
        submit.signals = {&signal, 1};
        if (const auto acquired = swapchain->AcquirePoint(); acquired.value) (void)queue.Wait(acquired);
        ENSURE(queue.Submit(lists, submit) == rhi::Result::Ok);
        frame.done = number;
        rhi::PresentSyncDesc sync{};
        sync.queue = queue;
        sync.wait = signal;
        (void)swapchain->Present(vsync, sync);
    }
};

// A batch for every boundary, prepared on a thread of its own from the sealed buffers in turn.
class SteadySource final : public org::relocation::IRelocationSource {
public:
    explicit SteadySource(uint32_t moves) : m_moves(moves), m_thread([this](std::stop_token stop) { Run(stop); }) {}
    void Add(const std::shared_ptr<org::Buffer>& buffer) {
        std::scoped_lock lock(m_mutex);
        m_buffers.push_back(buffer);
    }
    size_t Poll(std::span<org::relocation::Relocation> out) override {
        if (!m_taken) {
            m_taken.reset(m_ready.exchange(nullptr, std::memory_order_acq_rel));
            m_cursor = 0;
        }
        if (!m_taken) return 0;
        size_t written = 0;
        while (written < out.size() && m_cursor < m_taken->size()) out[written++] = std::move((*m_taken)[m_cursor++]);
        if (m_cursor == m_taken->size()) m_taken.reset();
        return written;
    }
    void EndCommit(std::span<org::relocation::Relocation>) override {}
    ~SteadySource() override {
        m_thread.request_stop();
        m_thread.join();
        delete m_ready.exchange(nullptr);
    }
private:
    using Batch = std::vector<org::relocation::Relocation>;
    void Run(std::stop_token stop) {
        size_t next = 0;
        while (!stop.stop_requested()) {
            if (m_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
                continue;
            }
            auto batch = std::make_unique<Batch>();
            for (size_t tries = 0; batch->size() < m_moves && tries < size_t{4} * m_moves; ++tries) {
                std::shared_ptr<org::Buffer> buffer;
                {
                    std::scoped_lock lock(m_mutex);
                    if (m_buffers.empty()) break;
                    next %= m_buffers.size();
                    buffer = m_buffers[next].lock();
                    if (!buffer) {
                        m_buffers[next] = std::move(m_buffers.back());
                        m_buffers.pop_back();
                        continue;
                    }
                    ++next;
                }
                if (auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner)) batch->push_back(std::move(*move));
            }
            if (batch->empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else m_ready.store(batch.release(), std::memory_order_release);
        }
    }
    const uint32_t m_moves;
    std::mutex m_mutex;
    std::vector<std::weak_ptr<org::Buffer>> m_buffers;
    std::atomic<Batch*> m_ready{nullptr};
    std::unique_ptr<Batch> m_taken;
    size_t m_cursor = 0;
    std::jthread m_thread;
};

// The allocator's video memory blocks by what they are for. The windows' pool isn't a memory group, so the blocks are visited.
struct Blocks {
    struct Pool {
        uint64_t blocks = 0, committed = 0, used = 0, allocations = 0;
    } shared, windows, geometry;
    static Blocks Read(const org::RangePool* ranges = nullptr) {
        struct Context {
            Blocks blocks;
            const rhi::ma::Pool* geometry = nullptr;
        } context;
        auto& devices = org::DeviceManager::GetInstance();
        context.geometry = devices.FindMemoryGroupPool(org::MemoryGroup::Geometry, rhi::HeapType::DeviceLocal);
        devices.GetAllocator()->VisitBlocks(rhi::MemorySegmentGroup::Local, [](void* to, const rhi::ma::BlockVisit& block, const rhi::ma::BlockAllocationVisit*, uint32_t count) {
            auto& into = *static_cast<Context*>(to);
            auto* pool = block.spillPool ? &into.blocks.windows : !block.pool ? &into.blocks.shared : block.pool == into.geometry ? &into.blocks.geometry : nullptr;
            if (!pool) return;
            ++pool->blocks;
            pool->committed += block.size;
            pool->used += block.usedBytes;
            pool->allocations += count;
        }, &context);
        if (ranges) {
            const auto report = ranges->MakeReport();
            auto& pages = context.blocks.geometry;
            pages = {.blocks = report.pages.size(), .committed = report.pages.size() * report.pageBytes + report.ownBytes, .used = report.ownBytes, .allocations = report.moved};
            for (const auto& page : report.pages) pages.used += page.live;
        }
        return context.blocks;
    }
};

struct Figures {
    std::vector<double> values;
    void Print(const char* name) {
        if (values.empty()) return;
        std::ranges::sort(values);
        const auto at = [&](double part) { return values[static_cast<size_t>(part * static_cast<double>(values.size() - 1))]; };
        double sum = 0;
        for (const double value : values) sum += value;
        std::printf("  %-34s n %6zu  mean %7.3f  p50 %7.3f  p95 %7.3f  p99 %7.3f  max %7.3f ms\n", name, values.size(), sum / static_cast<double>(values.size()),
            at(0.5), at(0.95), at(0.99), values.back());
    }
};

int Run(const Options& options, rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    auto work = Load(options);
    CHECK(!work.events.empty());
    const auto loadFrom = MakeBuffer(rhi::HeapType::DeviceLocal, kLoadBytes, "load.from"), loadTo = MakeBuffer(rhi::HeapType::DeviceLocal, kLoadBytes, "load.to");
    const auto pattern = MakeBuffer(rhi::HeapType::Upload, kPatternBytes, "pattern");
    {
        void* mapped = nullptr;
        pattern->GetAPIResource().Map(&mapped, 0, kPatternBytes);
        CHECK(mapped);
        for (uint64_t word = 0; word < kPatternBytes / 4; ++word) static_cast<uint32_t*>(mapped)[word] = PatternWord(word);
        pattern->GetAPIResource().Unmap(0, kPatternBytes);
    }
    std::vector<uint32_t> source;  // the same, for the uploader
    if (options.ranges) {
        source.resize(kPatternBytes / 4);
        for (uint64_t word = 0; word < source.size(); ++word) source[word] = PatternWord(word);
    }
    org::GraphHost host({.runtime = runtime, .epochOrder = {0}, .submissionThread = true, .queuedSeals = true});
    host.AddExtension("load", [&] { return std::make_unique<LoadExtension>(loadFrom, loadTo); });
    host.SetAsyncEpochs({0});
    host.SubmitEpoch(0, {});
    host.SealSubmitted();
    host.DrainSubmissions("the first frame");
    Presenter presenter(device, options.vsync);
    auto& registry = host.Graph()->GetQueueRegistry();
    const auto graphics = static_cast<size_t>(org::ToUnderlying(registry.FindGraphicsSlot()));
    org::ExternalClient::Desc desc{.runtime = runtime, .name = "uploads"};
    for (size_t slot = 0; slot < registry.SlotCount(); ++slot)
        desc.queues.push_back({registry.GetQueue(static_cast<org::QueueSlotIndex>(static_cast<uint8_t>(slot))), slot == graphics ? rhi::QueueKind::Graphics : rhi::QueueKind::Copy});
    auto client = std::make_unique<org::ExternalClient>(std::move(desc));

    auto& service = org::relocation::GetService();
    auto& mover = org::relocation::Mover::Get();
    if (options.stress) service.SetStress(options.moves);
    std::shared_ptr<SteadySource> steady;
    if (options.steady && !options.ranges) service.AddSource(steady = std::make_shared<SteadySource>(options.moves));
    const bool moving = !options.ranges && (options.mover || options.steady || options.stress);
    const bool windows = std::ranges::any_of(work.items, [](const Item& item) { return item.kind == 'w'; });
    if (moving || windows) {
        org::relocation::MoverSettings settings;
        settings.spill.on = windows;
        settings.spill.moveBuffers = true;  // the windows are buffers here
        settings.shared.on = moving && options.shared;
        settings.shared.moveBuffers = true;
        settings.geometry.on = moving && !options.shared;
        settings.shared.maxMovesPerBatch = settings.geometry.maxMovesPerBatch = options.moves;
        mover.Start(settings);
    }
    // What a range pool costs: a commit that switches a batch or queues one, and an object without its staging, by how many there are.
    Figures commitSwitching, commitQueueing, uploading;
    std::array<Figures, 12> creating;
    std::shared_ptr<org::RangePool> pages;
    if (options.ranges) {
        pages = org::RangePool::Create({.name = "geometry", .batchRanges = options.moves, .always = options.steady, .check = options.check, .committed = [&](double milliseconds, size_t moved) {
            (moved ? commitSwitching : commitQueueing).values.push_back(milliseconds);
        }});
        pages->SetPaused(!options.mover && !options.steady);
    }
    Retired retired;
    uint64_t windowMoves = 0, noRef = 0, buffers = 0, buffersPeak = 0;
    std::FILE* series = options.series.empty() ? nullptr : std::fopen(options.series.c_str(), "w");
    if (series) std::fprintf(series, "# ms of the trace, then blocks, committed, used MB and allocations of the shared blocks, the windows' and geometry's; geometry moves, window moves\n");
    double nextSample = 0;
    Blocks atLoad;
    double settled = 0;

    // New buffers are written on the submission thread, and sealed at the first frame that finds them written.
    struct Upload {
        std::vector<uint32_t> items;
        std::vector<std::shared_ptr<org::Buffer>> buffers;
        std::atomic<bool> done{false};
    };
    std::deque<std::shared_ptr<Upload>> uploads;
    std::atomic<uint64_t> presented{0};
    uint64_t frame = 0, peak = 0, live = 0, livePeak = 0;
    double committedSum = 0, usedSum = 0;
    uint64_t samples = 0, committedAtLoad = 0;
    size_t next = 0;
    Figures boundary, boundaryMoving, frames, gaps;
    double churn = 0;
    rhi::ma::Statistics pool{};
    const auto head = service.Journal().Head();
    auto lastHead = head;
    uint64_t lastGeometryMoves = 0;
    auto lastMove = Clock::time_point{};
    (void)service.TakeCommitTimings();
    const auto start = Clock::now();
    const double settle = options.trace.empty() ? 4.0 : options.settle;
    for (double now = 0; now < work.end + settle; now = Milliseconds(start) / 1000) {
        const auto frameStart = Clock::now();
        auto upload = std::make_shared<Upload>();
        for (size_t most = 4096; most && next < work.events.size() && work.events[next].at <= now; ++next, --most) {
            auto& item = work.items[work.events[next].item];
            if (work.events[next].gone) {
                if (item.buffer) live -= item.bytes, --buffers;
                item.buffer.reset();
                if (item.range) live -= item.bytes, --buffers;
                item.range.reset();
                if (item.memory) retired.Add(std::move(item.memory));
                if (item.window) item.window->Retire();
                item.window.reset();
                continue;
            }
            if (item.kind == 'w') {
                item.window = Window::Make(device, item.bytes, retired, windowMoves);
                continue;
            }
            if (item.kind == 'o') {
                // Only its place counts, so no resource is made in it.
                rhi::ma::AllocationPtr allocation;
                ENSURE(org::DeviceManager::GetInstance().GetAllocator()->AllocateMemory({}, {.offset = 0, .alignment = item.alignment, .sizeInBytes = item.bytes}, allocation) == rhi::Result::Ok);
                item.memory = std::make_shared<org::memory::AllocatedResource>(std::move(allocation));
                continue;
            }
            live += item.bytes;
            buffersPeak = (std::max)(buffersPeak, ++buffers);
            if (pages) {
                const auto* bytes = source.data() + PatternOffset(work.events[next].item, item.bytes) / 4;
                const auto before = Clock::now();
                auto range = pages->Allocate(item.bytes, "geometry");
                const auto staging = Clock::now();
                runtime->Uploads()->UploadOwned(bytes, item.bytes, range->Size(), org::runtime::UploadTarget::FromShared(range->Resource()), range->Offset(), range);
                const auto staged = Clock::now();
                item.range = pages->MakeItem(std::move(range), item.bytes, "geometry");
                creating[(std::min<uint64_t>)(buffers / 10000, creating.size() - 1)].values.push_back(1000 * (Milliseconds(before, staging) + Milliseconds(staged)));
                uploading.values.push_back(1000 * Milliseconds(staging, staged));
                continue;
            }
            item.buffer = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, item.bytes);
            if (!options.shared) item.buffer->SetMemoryGroup(org::MemoryGroup::Geometry);
            item.buffer->SetName("geometry " + std::to_string(work.events[next].item));
            item.buffer->Materialize();
            // Shaders find it by a bindless index, as they find geometry. A moved buffer gets another pair.
            noRef += !device.GetBufferViewRef({item.buffer->GetAPIResource().GetHandle(), 0});
            item.buffer->NoteRelocationOwner();
            item.buffer->SetRelocationClass(org::relocation::Class::Written);
            upload->items.push_back(work.events[next].item);
            upload->buffers.push_back(item.buffer);
        }
        livePeak = (std::max)(livePeak, live);
        churn += Milliseconds(frameStart);
        if (!upload->items.empty()) {
            uploads.push_back(upload);
            host.EnqueueOnSubmitThread([&, upload] {
                std::vector<org::ExternalClient::Access> accesses;
                accesses.push_back({pattern.get(), {}, {rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy}});
                for (const auto& buffer : upload->buffers)
                    accesses.push_back({buffer.get(), {}, {rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}});
                for (auto& access : accesses) access.exclusive = true;
                // Not Submit: it compiles the accesses, which is slow for thousands.
                (void)client->SubmitExclusive(static_cast<uint32_t>(graphics), accesses, [&](rhi::CommandList& list) {
                    for (size_t i = 0; i < upload->items.size(); ++i) {
                        const auto bytes = work.items[upload->items[i]].bytes;
                        list.CopyBufferRegion(upload->buffers[i]->GetAPIResource().GetHandle(), 0, pattern->GetAPIResource().GetHandle(), PatternOffset(upload->items[i], bytes), bytes);
                    }
                    const rhi::GlobalBarrier full = rhi::FullMemoryBarrier();
                    list.Barriers(rhi::BarrierBatch{.globals = {&full, 1}});
                });
                upload->done.store(true, std::memory_order_release);
            });
        }
        while (!uploads.empty() && uploads.front()->done.load(std::memory_order_acquire)) {
            for (const auto& buffer : uploads.front()->buffers) {
                buffer->SetRelocationClass(moving ? org::relocation::Class::ReadOnly : org::relocation::Class::Pinned);
                if (steady) steady->Add(buffer);
            }
            uploads.pop_front();
        }
        host.SubmitEpoch(0, {});
        host.EnqueueOnSubmitThread([&] {
            // What an application's thread does besides: recording, other tickets.
            const auto busy = Clock::now();
            while (Milliseconds(busy) < 2.0) {
            }
            presenter.Present();
            presented.fetch_add(1, std::memory_order_release);
        });
        const auto sealStart = Clock::now();
        host.SealSubmitted();
        const double seal = Milliseconds(sealStart);
        const auto geometryMoves = pages ? pages->MovesEnd() : service.Journal().Head() - head - windowMoves;
        boundary.values.push_back(seal);
        if (const auto moved = pages ? pages->MovesEnd() : service.Journal().Head(); moved != lastHead) {
            boundaryMoving.values.push_back(seal);
            if (lastMove != Clock::time_point{}) gaps.values.push_back(Milliseconds(lastMove));
            lastMove = Clock::now();
            lastHead = moved;
        }
        if (geometryMoves != lastGeometryMoves) settled = now - work.end;
        lastGeometryMoves = geometryMoves;
        retired.Next();
        ++frame;
        // Two frames ahead of the presents, as an application's latency limit keeps it. The submission thread always has work.
        while (presented.load(std::memory_order_acquire) + 2 < frame) std::this_thread::sleep_for(std::chrono::microseconds(100));
        runtime->RetireDetached();
        runtime->WakeDeleter();
        if (pages) pool.blockBytes = pages->PageBytes(), pool.allocationBytes = live;
        else (void)org::memory::MemoryGroupStatistics(org::MemoryGroup::Geometry, pool);
        peak = (std::max)(peak, pool.blockBytes);
        if (now >= work.end && !atLoad.shared.blocks) atLoad = Blocks::Read(pages.get());
        if (now < work.end) {
            committedSum += static_cast<double>(pool.blockBytes);
            usedSum += static_cast<double>(pool.allocationBytes);
            ++samples;
            committedAtLoad = pool.blockBytes;
        }
        MSG message{};
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&message);
        frames.values.push_back(Milliseconds(frameStart));
        if (series && now >= nextSample) {
            nextSample = now + 0.5;
            const auto blocks = Blocks::Read(pages.get());
            std::fprintf(series, "%.0f", work.begin + now * options.speed * 1000);
            for (const auto& part : {blocks.shared, blocks.windows, blocks.geometry})
                std::fprintf(series, "  %llu %.1f %.1f %llu", part.blocks, static_cast<double>(part.committed) / 1048576.0, static_cast<double>(part.used) / 1048576.0, part.allocations);
            std::fprintf(series, "  %llu %llu\n", geometryMoves, windowMoves);
        }
    }
    if (series) std::fclose(series);
    const auto atEnd = Blocks::Read(pages.get());
    const auto timings = service.TakeCommitTimings();
    const auto moves = (pages ? pages->MakeReport().moved : service.Journal().Head() - head);
    if (pages) pages->SetPaused(true);
    service.SetStress(0);
    mover.Stop();
    if (steady) service.RemoveSource(steady.get());
    host.DrainSubmissions("the end");
    for (int i = 0; i < 4; ++i) {
        host.SealSubmitted();
        host.DrainSubmissions("the end");
    }
    const auto megabytes = [](double bytes) { return bytes / (1024.0 * 1024.0); };
    std::printf("\n%s, x%u, load %s, %u moves a batch, vsync %s: %llu frames in %.1f s, geometry at most %.0f MB\n", options.d3d12 ? "D3D12" : "Vulkan", options.scale,
        options.ranges ? (options.steady ? "ranges, always" : options.mover ? "ranges" : "ranges, no moves") : options.stress ? "stress" : options.steady ? "steady" : options.mover ? "mover" : "off", options.moves, options.vsync ? "on" : "off", frame, Milliseconds(start) / 1000, megabytes(static_cast<double>(livePeak)));
    boundary.Print("frame boundary, every frame");
    boundaryMoving.Print("frame boundary, moves switched");
    frames.Print("frame");
    gaps.Print("from switch to switch");
    std::printf("  making and dropping buffers took %.1f s\n", churn / 1000);
    commitSwitching.Print("pool commit that switches");
    commitQueueing.Print("pool commit that queues");
    const auto microseconds = [](const std::string& name, Figures& figures) {
        if (figures.values.empty()) return;
        std::ranges::sort(figures.values);
        double sum = 0;
        for (const double value : figures.values) sum += value;
        const auto at = [&](double share) { return figures.values[static_cast<size_t>(share * static_cast<double>(figures.values.size() - 1))]; };
        std::printf("  %-34s n %6zu  mean %7.2f  p50 %7.2f  p95 %7.2f  p99 %7.2f  max %7.0f us\n", name.c_str(), figures.values.size(), sum / static_cast<double>(figures.values.size()),
            at(0.5), at(0.95), at(0.99), figures.values.back());
    };
    for (size_t i = 0; i < creating.size(); ++i) microseconds("a range with " + std::to_string(i * 10) + ",000 alive", creating[i]);
    microseconds("its staging", uploading);
    const auto part = [](const char* name, const org::relocation::Service::CommitTimings::Part& value) {
        std::printf("  %-34s           mean %7.3f  p50 %7.3f  p95 %7.3f  p99 %7.3f  max %7.3f ms\n", name, value.average, value.p50, value.p95, value.p99, value.max);
    };
    if (timings.commits) {
        // The mover logs these figures every ten seconds and starts them again, so in a long run this is the end of it.
        std::printf("  the last commits with moves, %llu: %llu copies queued, %llu switched, %llu waits for another thread\n", timings.commits, timings.queued, timings.switched, timings.waits);
        part("commit", timings.total);
        part("  polls and stress preparation", timings.poll);
        part("  wait", timings.wait);
        part("  queueing", timings.queue);
        part("  switch", timings.change);
        part("batch on the submission thread", timings.submit);
        part("batch on the GPU", timings.gpu);
    }
    std::printf("  geometry pool: committed %.0f MB on average (%.0f MB free in it), at most %.0f, %.0f when the last load is done, %.0f now (%.0f used); %llu moves\n",
        megabytes(committedSum / static_cast<double>(samples)), megabytes((committedSum - usedSum) / static_cast<double>(samples)), megabytes(static_cast<double>(peak)),
        megabytes(static_cast<double>(committedAtLoad)), megabytes(static_cast<double>(pool.blockBytes)), megabytes(static_cast<double>(pool.allocationBytes)), moves);

    const auto poolLine = [&](const char* when, const Blocks& blocks) {
        std::printf("  %s:", when);
        for (const auto& [name, pool] : {std::pair{"shared", blocks.shared}, {"windows", blocks.windows}, {"geometry", blocks.geometry}})
            std::printf(" %s %llu blocks, %.0f MB, %.0f used;", name, pool.blocks, megabytes(static_cast<double>(pool.committed)), megabytes(static_cast<double>(pool.used)));
        const double committed = static_cast<double>(blocks.shared.committed + blocks.windows.committed + blocks.geometry.committed);
        const double used = static_cast<double>(blocks.shared.used + blocks.windows.used + blocks.geometry.used);
        std::printf(" all %.0f MB, %.0f used, %.0f slack\n", megabytes(committed), megabytes(used), megabytes(committed - used));
    };
    poolLine("when the last load is done", atLoad);
    poolLine("at the end", atEnd);
    std::printf("  %llu geometry moves, the last %.1f s after the last load; %llu window moves; at most %llu geometry buffers; %llu got no view slots\n", moves - windowMoves, settled, windowMoves, buffersPeak, noRef);

    // Every buffer left still holds its piece of the pattern.
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    const auto readback = MakeBuffer(rhi::HeapType::Readback, kPatternBytes, "readback");
    rhi::CommandAllocatorPtr readAllocator;
    rhi::CommandListPtr readList;
    rhi::TimelinePtr readDone;
    uint64_t reads = 0;
    if (pages) {
        ENSURE(device.CreateTimeline(readDone, 0, "benchmark readback") == rhi::Result::Ok);
        ENSURE(device.CreateCommandAllocator(rhi::QueueKind::Graphics, readAllocator) == rhi::Result::Ok);
        ENSURE(device.CreateCommandList(rhi::QueueKind::Graphics, readAllocator.Get(), readList) == rhi::Result::Ok);
        readList->End();
        for (const auto& text : pages->MakeReport().Lines())
            if (text.find("  page ") != 0) std::printf("  %s\n", text.c_str());
    }
    uint64_t wrong = 0, checked = 0;
    std::vector<std::pair<uint32_t, uint64_t>> batch;
    uint64_t used = 0;
    const auto flush = [&] {
        if (batch.empty()) return;
        if (pages) {
            readAllocator->Recycle();
            readList->Recycle(readAllocator.Get());
            const rhi::GlobalBarrier full = rhi::FullMemoryBarrier();
            readList->Barriers(rhi::BarrierBatch{.globals = {&full, 1}});
            for (const auto& [item, at] : batch) {
                const auto range = work.items[item].range->Current();
                readList->CopyBufferRegion(readback->GetAPIResource().GetHandle(), at, range->Resource()->GetAPIResource().GetHandle(), range->Offset(), work.items[item].bytes);
            }
            readList->Barriers(rhi::BarrierBatch{.globals = {&full, 1}});
            readList->End();
            const rhi::CommandList lists[] = {readList.Get()};
            const rhi::TimelinePoint signal{readDone->GetHandle(), ++reads};
            rhi::SubmitDesc submit{};
            submit.signals = {&signal, 1};
            ENSURE(device.GetQueue(rhi::QueueKind::Graphics).Submit(lists, submit) == rhi::Result::Ok);
            ENSURE(readDone->HostWait(reads) == rhi::Result::Ok);
        }
        std::vector<org::ExternalClient::Access> accesses;
        accesses.push_back({readback.get(), {}, {rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}});
        if (!pages) for (const auto& [item, at] : batch)
            accesses.push_back({work.items[item].buffer.get(), {}, {rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy}});
        if (!pages) (void)client->Submit(static_cast<uint32_t>(graphics), accesses, [&](rhi::CommandList& list) {
            for (const auto& [item, at] : batch)
                list.CopyBufferRegion(readback->GetAPIResource().GetHandle(), at, work.items[item].buffer->GetAPIResource().GetHandle(), 0, work.items[item].bytes);
        }, {}, {}, {}, false);
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
        void* mapped = nullptr;
        readback->GetAPIResource().Map(&mapped, 0, kPatternBytes);
        ENSURE(mapped);
        for (const auto& [item, at] : batch) {
            const auto bytes = work.items[item].bytes;
            const auto* words = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(mapped) + at);
            const uint64_t first = PatternOffset(item, bytes) / 4;
            bool right = true;
            for (uint64_t word = 0; right && word < bytes / 4; ++word) right = words[word] == PatternWord(first + word);
            ++checked;
            wrong += !right;
        }
        readback->GetAPIResource().Unmap(0, 0);
        batch.clear();
        used = 0;
    };
    for (uint32_t i = 0; i < work.items.size(); ++i) {
        if (!work.items[i].buffer && !work.items[i].range) continue;
        if (used + work.items[i].bytes > kPatternBytes || batch.size() >= 2048) flush();
        batch.emplace_back(i, used);
        used += work.items[i].bytes;
    }
    flush();
    std::printf("  contents: %llu buffers checked, %llu wrong\n", checked, wrong);
    client.reset();
    steady.reset();
    work.items.clear();
    (void)device.WaitIdle();
    retired.items.clear();
    host.SetAsyncEpochs({});
    host.DestroyGraph();
    CHECK(checked && !wrong);
    CHECK(!pages || !pages->Misses());
    CHECK(!timings.waits);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : "";
        if (name == "--novsync") options.vsync = false;
        else if (name == "--debug") options.debug = true;
        else {
            if (name == "--trace") options.trace = value;
            else if (name == "--scale") options.scale = static_cast<uint32_t>(std::atoi(value));
            else if (name == "--load") options.mover = !std::strcmp(value, "mover"), options.steady = !std::strcmp(value, "steady"), options.stress = !std::strcmp(value, "stress");
            else if (name == "--moves") options.moves = static_cast<uint32_t>(std::atoi(value));
            else if (name == "--backend") options.d3d12 = !std::strcmp(value, "d3d12");
            else if (name == "--seed") options.seed = static_cast<uint32_t>(std::atoi(value));
            else if (name == "--speed") options.speed = std::atof(value);
            else if (name == "--layout") options.shared = !std::strcmp(value, "shared"), options.ranges = !std::strcmp(value, "ranges");
            else if (name == "--check") options.check = std::atoi(value) != 0;
            else if (name == "--lives") options.mixedLives = !std::strcmp(value, "mixed");
            else if (name == "--order") options.freesLast = !std::strcmp(value, "game") ? kFreesLast : !std::strcmp(value, "frees") ? -1.0 : !std::strcmp(value, "allocs") ? 1.0 : std::atof(value) / 100.0;
            else if (name == "--settle") options.settle = std::atof(value);
            else if (name == "--series") options.series = value;
            else {
                std::fprintf(stderr, "unknown option %s\n", argv[i]);
                return 1;
            }
            ++i;
        }
    }
    rhi::DeviceCreateInfo create{};
    create.backend = options.d3d12 ? rhi::Backend::D3D12 : rhi::Backend::Vulkan;
    create.enableDebug = options.debug;
    rhi::DevicePtr device;
    if ((options.d3d12 ? rhi::CreateD3D12Device(create, device) : rhi::CreateVulkanDevice(create, device)) != rhi::Result::Ok) {
        std::puts("SKIP: no device");
        return 77;
    }
    auto runtime = org::Runtime::Create({.device = device.Get(), .backend = create.backend, .tasks = std::make_shared<org::test::TestTaskService>(4)});
    int line = -1;
    try {
        line = Run(options, device.Get(), runtime);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    runtime.reset();
    if (line) std::fprintf(stderr, "FAILED (line %d)\n", line);
    std::fflush(nullptr);
    return line ? 1 : 0;
}
