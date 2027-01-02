// Relocation at the submission boundary, on the GPU and for any backend: copy passes only.
//
// A history is written with a counter by each run and read by the next, so a write that lands in memory nobody reads any more shows
// as a counter that is one behind. The scenarios move it while recordings that name its old memory are still around:
// - a strict move: the old recordings are refused or made again, for a revision's recording, a live ticket and a kept one,
// - a destination that is prepared and not published, across a postponed commit and after a cancelled one,
// - a recording made against the destination before its copy ran, from every state the source can be left in,
// - a relaxed move: the old recordings keep running,
// - a commit whose queue waits cannot be installed: nothing it copied is adopted.
// Also here, for its scene: a resource takes the descriptor slots of another one while the submission thread and the GPU are busy.

#include "OpenRenderGraph/ExternalClient.h"
#include "OpenRenderGraph/GraphHost.h"
#include "OpenRenderGraph/Host/HostAccess.h"
#include "OpenRenderGraph/Runtime.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Render/PassBuilders.h"
#include "Render/PublicationBindingBundle.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/Runtime/Deleter.h"
#include "Render/Runtime/StagedUploadBatch.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "OpenRenderGraph/DeviceMemory.h"
#include "Resources/BackedResource.h"
#include "Resources/BlockReport.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/Buffers/VersionedBuffer.h"
#include "Resources/ExternalBufferResource.h"
#include "Resources/KeptSlots.h"
#include "Resources/Mover.h"
#include "Resources/PixelBuffer.h"
#include "Resources/Relocation.h"
#include "Resources/RelocationHold.h"
#include "Resources/VersionedTexture.h"
#include "TestSupport.h"
#include "rhi_helpers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t kCount = 64;
constexpr uint64_t kBytes = kCount * sizeof(uint32_t);
constexpr uint32_t kHistoryEpoch = 0, kTouchEpoch = 1;

bool Write(org::Buffer& buffer, uint32_t value) {
    void* mapped = nullptr;
    buffer.GetAPIResource().Map(&mapped, 0, kBytes);
    if (!mapped) return false;
    auto* words = static_cast<uint32_t*>(mapped);
    for (uint32_t i = 0; i < kCount; ++i) words[i] = value;
    buffer.GetAPIResource().Unmap(0, kBytes);
    return true;
}
// The value every element holds, or 0 when they differ.
uint32_t Read(org::Buffer& buffer) {
    void* mapped = nullptr;
    buffer.GetAPIResource().Map(&mapped, 0, kBytes);
    if (!mapped) return 0;
    const auto* words = static_cast<const uint32_t*>(mapped);
    uint32_t value = words[0];
    for (uint32_t i = 1; i < kCount; ++i) if (words[i] != value) value = 0;
    buffer.GetAPIResource().Unmap(0, 0);
    return value;
}

std::shared_ptr<org::Buffer> MakeBuffer(rhi::HeapType heap, const char* name) {
    auto buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, heap, kBytes);
    buffer->SetName(name);
    return buffer;
}

// The history: one versioned slot, a buffer or a texture.
struct History {
    std::shared_ptr<org::VersionedBuffer> buffer;
    std::shared_ptr<org::VersionedTexture> texture;

    static History Create(bool asTexture) {
        History history;
        if (asTexture) history.texture = org::VersionedTexture::Create(MakeTexture("history.a"));
        else history.buffer = org::VersionedBuffer::Create(MakeBuffer(rhi::HeapType::DeviceLocal, "history.a"));
        return history;
    }
    static std::shared_ptr<org::PixelBuffer> MakeTexture(const char* name) {
        org::TextureDescription description{};
        description.contentLifetime = rhi::ContentLifetime::Transient;
        description.imageDimensions = {{kCount, 1, 0, 0}};
        description.format = rhi::Format::R32_UInt;
        description.channels = 1;
        auto texture = org::PixelBuffer::CreateShared(description);
        texture->SetName(name);
        return texture;
    }
    std::shared_ptr<const org::ResourceVersion> Make(const char* name) const {
        if (texture) return texture->Make(MakeTexture(name));
        return buffer->Make(MakeBuffer(rhi::HeapType::DeviceLocal, name));
    }
    std::shared_ptr<const org::ResourceVersion> Current() const {
        if (texture) return texture->Current();
        return buffer->Current();
    }
    void Adopt(const std::shared_ptr<const org::ResourceVersion>& version) const {
        if (texture) texture->Adopt(std::static_pointer_cast<const org::TextureVersion>(version));
        else buffer->Adopt(std::static_pointer_cast<const org::BufferVersion>(version));
    }
};

org::BackedResource& Backed(const std::shared_ptr<org::Resource>& resource) {
    auto* backed = dynamic_cast<org::BackedResource*>(resource.get());
    ENSURE(backed);
    return *backed;
}
org::VersionState StateOf(const std::shared_ptr<org::Resource>& resource) {
    const auto version = Backed(resource).CaptureBackingVersion();
    ENSURE(version);
    return version->State();
}

// A revision that names a version of the history.
struct HistoryRevision final : org::IHostExecutionData, org::IResourceVersions {
    const void* key = nullptr;
    std::shared_ptr<const org::ResourceVersion> version;
    const void* TryGet(std::type_index type) const noexcept override {
        if (type == std::type_index(typeid(org::IResourceVersions))) return static_cast<const org::IResourceVersions*>(this);
        return nullptr;
    }
    std::shared_ptr<const org::BufferVersion> Find(const org::VersionedBuffer& buffer) const noexcept override {
        return buffer.Key() == key ? std::static_pointer_cast<const org::BufferVersion>(version) : nullptr;
    }
    std::shared_ptr<const org::TextureVersion> FindTexture(const org::VersionedTexture& texture) const noexcept override {
        return texture.Key() == key ? std::static_pointer_cast<const org::TextureVersion>(version) : nullptr;
    }
};

// Changed by a scenario that wants every history pass prepared from scratch.
std::atomic<uint64_t> historyRevision{0};

struct HistoryBindings { org::ResourceBindingToken history, buffer; bool write = false, texture = false; };
// Copies the history into a readback buffer, or the run's counter into the history.
class HistoryPass final : public org::TypedRenderGraphPass<HistoryPass, org::EmptyPassFrameData, HistoryBindings> {
public:
    HistoryPass(History history, std::shared_ptr<org::Buffer> buffer, bool write)
        : m_history(std::move(history)), m_buffer(std::move(buffer)), m_write(write) {}
    // Nothing else of its own changes, so a ticket is stale only for what the graph knows of the memory it bound.
    void Revision(std::vector<uint64_t>& values) const { values.push_back(historyRevision.load()); }
    HistoryBindings Declare(org::PassBuilder& builder) {
        builder.PreferQueue(org::QueueKind::Graphics);
        HistoryBindings bindings;
        bindings.write = m_write;
        bindings.texture = static_cast<bool>(m_history.texture);
        if (m_write) bindings.buffer = builder.CopySource(m_buffer);
        else bindings.buffer = builder.CopyDestination(m_buffer);
        if (m_history.texture) {
            if (m_write) bindings.history = builder.CopyDestination(*m_history.texture).Resource();
            else bindings.history = builder.CopySource(*m_history.texture);
        } else {
            if (m_write) bindings.history = builder.CopyDestination(*m_history.buffer).Resource();
            else bindings.history = builder.CopySource(*m_history.buffer);
        }
        return bindings;
    }
    static void Record(const HistoryBindings& bindings, org::PassRecordContext& recording) {
        const auto history = recording.Resolve(bindings.history).GetHandle();
        const auto buffer = recording.Resolve(bindings.buffer).GetHandle();
        auto& commands = recording.Commands();
        if (!bindings.texture) {
            commands.CopyBufferRegion(bindings.write ? history : buffer, 0, bindings.write ? buffer : history, 0, kBytes);
            return;
        }
        rhi::BufferTextureCopyFootprint copy{};
        copy.texture = history;
        copy.buffer = buffer;
        copy.footprint = {0, static_cast<uint32_t>(kBytes), kCount, 1, 1};
        if (bindings.write) commands.CopyBufferToTexture(copy);
        else commands.CopyTextureToBuffer(copy);
    }
private:
    History m_history;
    std::shared_ptr<org::Buffer> m_buffer;
    bool m_write = false;
};

// Uses the history in another state, on another queue, and leaves it there.
enum class Touch { None, CopyOnGraphics, ShaderOnCompute, CopyOnCopy };
class TouchPass final : public org::TypedRenderGraphPass<TouchPass, org::EmptyPassFrameData, HistoryBindings> {
public:
    TouchPass(History history, Touch touch) : m_history(std::move(history)), m_touch(touch) {}
    org::QueueKind Queue() const {
        return m_touch == Touch::ShaderOnCompute ? org::QueueKind::Compute : m_touch == Touch::CopyOnCopy ? org::QueueKind::Copy : org::QueueKind::Graphics;
    }
    // Nothing of its own changes, so a ticket is stale only for what the graph knows of the memory it bound.
    void Revision(std::vector<uint64_t>&) const {}
    HistoryBindings Declare(org::PassBuilder& builder) {
        builder.PreferQueue(Queue());
        const std::span<const org::SrvView> noViews{};
        if (m_touch == Touch::ShaderOnCompute) {
            if (m_history.texture) builder.ShaderResource(*m_history.texture, noViews);
            else builder.ShaderResource(*m_history.buffer, noViews);
        } else if (m_touch != Touch::None) {
            if (m_history.texture) builder.CopySource(*m_history.texture);
            else builder.CopySource(*m_history.buffer);
        }
        return {};
    }
    static void Record(const HistoryBindings&, org::PassRecordContext&) {}
private:
    History m_history;
    Touch m_touch;
};

class HistoryExtension final : public org::RenderGraph::IRenderGraphExtension {
public:
    HistoryExtension(History history, std::shared_ptr<org::Buffer> counter, std::shared_ptr<org::Buffer> readback, Touch touch)
        : m_history(std::move(history)), m_counter(std::move(counter)), m_readback(std::move(readback)), m_touch(touch) {}
    void GatherStructuralPasses(org::RenderGraph&, std::vector<org::RenderGraph::ExternalPassDesc>& out) override {
        using Pass = org::RenderGraph::ExternalPassDesc;
        out.push_back(Pass::Copy("history.read", std::make_shared<HistoryPass>(m_history, m_readback, false))
            .PreferQueue(org::QueueKind::Graphics).Epoch(kHistoryEpoch));
        out.push_back(Pass::Copy("history.write", std::make_shared<HistoryPass>(m_history, m_counter, true))
            .PreferQueue(org::QueueKind::Graphics).Epoch(kHistoryEpoch));
        if (m_touch == Touch::None) return;
        auto touch = std::make_shared<TouchPass>(m_history, m_touch);
        const auto queue = touch->Queue();
        out.push_back((m_touch == Touch::ShaderOnCompute ? Pass::Compute("history.touch", touch) : Pass::Copy("history.touch", touch))
            .PreferQueue(queue).Epoch(kTouchEpoch));
    }
private:
    History m_history;
    std::shared_ptr<org::Buffer> m_counter, m_readback;
    Touch m_touch;
};

// Hands hand-built relocations to the next commit, and keeps what the commit made of them.
class TestSource final : public org::relocation::IRelocationSource {
public:
    std::vector<org::relocation::Relocation> offers, results;
    size_t Poll(std::span<org::relocation::Relocation> out) override {
        const size_t count = (std::min)(out.size(), offers.size());
        for (size_t i = 0; i < count; ++i) out[i] = std::move(offers[i]);
        offers.erase(offers.begin(), offers.begin() + static_cast<std::ptrdiff_t>(count));
        return count;
    }
    void EndCommit(std::span<org::relocation::Relocation> polled) override {
        results.clear();
        for (auto& relocation : polled) results.push_back(std::move(relocation));
    }
};
struct SourceScope {
    std::shared_ptr<TestSource> source = std::make_shared<TestSource>();
    SourceScope() { org::relocation::GetService().AddSource(source); }
    ~SourceScope() { org::relocation::GetService().RemoveSource(source.get()); }
    TestSource* operator->() const { return source.get(); }
};

// Moves the history from its current version to `next`.
org::relocation::Relocation MakeMove(const History& history, std::shared_ptr<const org::ResourceVersion> next, bool strict) {
    org::relocation::Relocation move;
    move.resource = history.Current()->resource;
    move.copyTarget = next->resource;
    move.strict = strict;
    move.adopt = [history, next] {
        history.Adopt(next);
        return true;
    };
    return move;
}

// A host that runs the history epoch, and the epoch that touches it, one run at a time.
struct Scene {
    rhi::Device device;
    History history;
    std::shared_ptr<org::Buffer> counter = MakeBuffer(rhi::HeapType::Upload, "history.counter");
    std::shared_ptr<org::Buffer> readback = MakeBuffer(rhi::HeapType::Readback, "history.readback");
    org::GraphHost host;
    bool revisions = false;
    Touch touch = Touch::None;
    uint32_t written = 0x100;  // what the last run that counted wrote

    struct Options {
        bool texture = false, revisions = false, reuse = false, submissionThread = false, queuedSeals = false, queuedRelocations = true;
        Touch touch = Touch::None;
    };
    Scene(rhi::Device a_device, const std::shared_ptr<org::Runtime>& runtime, const Options& options)
        : device(a_device), history(History::Create(options.texture)),
          host({.runtime = runtime, .epochOrder = options.touch == Touch::None ? std::vector<uint32_t>{kHistoryEpoch}
                  : std::vector<uint32_t>{kHistoryEpoch, kTouchEpoch},
              .reuseRecordings = options.reuse || options.revisions, .submissionThread = options.submissionThread, .queuedSeals = options.queuedSeals,
              .queuedRelocations = options.queuedRelocations}),
          revisions(options.revisions), touch(options.touch) {
        host.AddExtension("test.history", [this] { return std::make_unique<HistoryExtension>(history, counter, readback, touch); });
        std::vector<uint32_t> epochs{kHistoryEpoch};
        if (touch != Touch::None) epochs.push_back(kTouchEpoch);
        host.SetAsyncEpochs(epochs, revisions ? std::vector<uint32_t>{kHistoryEpoch} : std::vector<uint32_t>{});
    }
    ~Scene() {
        (void)device.WaitIdle();
        host.SetAsyncEpochs({});
        host.DestroyGraph();
    }

    // Waits until the epoch's next ticket is prepared: what changes afterwards finds it stale.
    bool TicketPrepared(uint32_t epoch = kHistoryEpoch) const {
        for (const org::test::Deadline deadline; !host.EpochTicketReady(epoch) && !deadline.Passed();)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return host.EpochTicketReady(epoch);
    }

    // Records the history epoch for a version of the history, for every copy.
    std::shared_ptr<const org::GraphHost::EpochRecording> Record(std::shared_ptr<const org::ResourceVersion> version) {
        auto data = std::make_shared<HistoryRevision>();
        data->key = history.texture ? history.texture->Key() : history.buffer->Key();
        data->version = std::move(version);
        std::atomic<int> state{0};
        std::shared_ptr<const org::GraphHost::EpochRecording> result;
        if (!host.RequestEpochRecording(kHistoryEpoch, data,
                [&](std::shared_ptr<const org::GraphHost::EpochRecording> recording, std::exception_ptr error) {
                    if (error) {
                        try {
                            std::rethrow_exception(error);
                        } catch (const std::exception& why) {
                            std::fprintf(stderr, "recording failed: %s\n", why.what());
                        }
                    }
                    result = std::move(recording);
                    state.store(error ? 2 : 1, std::memory_order_release);
                })) {
            std::fprintf(stderr, "recording refused\n");
            return nullptr;
        }
        const org::test::Deadline deadline;
        while (state.load(std::memory_order_acquire) == 0 && !deadline.Passed()) std::this_thread::yield();
        return state.load(std::memory_order_acquire) == 1 ? result : nullptr;
    }

    struct Result {
        bool ran = false;
        uint32_t read = 0;      // what the history held
        uint32_t expected = 0;  // what the last run wrote
        bool Exact() const { return ran && read == expected; }
    };
    // One run of the history epoch: reads what the last one wrote, and writes the next counter. A refused run writes nothing.
    Result Run(const std::shared_ptr<const org::GraphHost::EpochRecording>& recording = {}) {
        Result result;
        result.expected = written;
        const uint32_t next = written + 1;
        ENSURE(Write(*counter, next));
        try {
            host.SubmitEpoch(kHistoryEpoch, {}, {}, recording);
        } catch (const std::logic_error&) {
            return result;
        }
        result.ran = true;
        host.DrainSubmissions("test");
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
        result.read = Read(*readback);
        written = next;
        return result;
    }
    void RunTouch() {
        if (touch == Touch::None) return;
        host.SubmitEpoch(kTouchEpoch, {});
        host.DrainSubmissions("test");
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
    }
    // The frame boundary, where relocations commit.
    void Seal() { host.SealSubmitted(); }
};

// The first run reads memory nobody wrote; the rest must be exact.
int Warm(Scene& scene, const std::shared_ptr<const org::GraphHost::EpochRecording>& recording = {}) {
    CHECK(scene.Run(recording).ran);
    for (int i = 0; i < 5; ++i) {
        scene.Seal();
        CHECK(scene.Run(recording).Exact());
    }
    return 0;
}

// A strict move while recordings of the old memory are still admitted: a revision's, the live ticket prepared ahead, or the kept
// recordings of a live epoch. Nothing but the old version's state and the slot's number says that they are stale.
int RunLostWrite(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, const Scene::Options& options) {
    SourceScope source;
    Scene scene(device, runtime, options);
    const auto first = scene.history.Current();
    const auto second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    std::shared_ptr<const org::GraphHost::EpochRecording> old, fresh;
    if (options.revisions) {
        old = scene.Record(first);
        fresh = scene.Record(second);
        CHECK(old && fresh);
    }
    if (const int line = Warm(scene, old)) return line;
    (void)scene.host.TakeAsyncStats();
    // The host's thread prepares the next ticket ahead of the move. Prepared after it, the ticket would not be stale.
    if (!options.revisions) CHECK(scene.TicketPrepared());
    source->offers.push_back(MakeMove(scene.history, second, true));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    CHECK(scene.history.Current() == second);
    // The old recording's write, if it is let through, goes to memory the next run does not read.
    bool refused = false;
    if (options.revisions) {
        const auto late = scene.Run(old);
        refused = !late.ran;
    }
    for (int i = 0; i < 8; ++i) {
        const auto run = scene.Run(fresh);
        if (!run.Exact()) std::fprintf(stderr, "lost write: run %d read %#x, the run before wrote %#x\n", i, run.read, run.expected);
        CHECK(run.Exact());
        scene.Seal();
    }
    CHECK(!options.revisions || refused);
    const auto stats = scene.host.TakeAsyncStats();
    // Kept recordings that all name the old memory agree with each other there. A preparation from scratch reads what its owner has.
    ++historyRevision;
    const auto last = scene.Run(fresh);
    if (!last.Exact()) std::fprintf(stderr, "lost write: the new memory holds %#x, the run before wrote %#x\n", last.read, last.expected);
    CHECK(last.Exact());
    CHECK(options.revisions ? stats.stale == 0 : stats.stale >= 1);
    CHECK(StateOf(first->resource) == org::VersionState::Revoked && StateOf(second->resource) == org::VersionState::Current);
    return 0;
}

// A destination recorded for and not published. An upload holds the history at the boundary, so the move waits; the old recording runs
// another frame meanwhile, and the copy made a frame later carries it. With `cancel` the move is given up instead.
int RunPrivateDestination(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool texture, bool cancel) {
    SourceScope source;
    Scene scene(device, runtime, {.texture = texture, .revisions = true});
    const auto first = scene.history.Current();
    const auto second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    // Prepared once, and only before anything could bind it as a current version.
    CHECK(!Backed(second->resource).PrepareBackingVersion());
    const auto old = scene.Record(first), fresh = scene.Record(second);
    CHECK(old && fresh);
    if (const int line = Warm(scene, old)) return line;
    CHECK(!scene.Run(fresh).ran);
    {
        org::relocation::Hold hold(first->resource, org::relocation::HoldReason::Upload);
        source->offers.push_back(MakeMove(scene.history, second, true));
        scene.Seal();
    }
    CHECK(source->results.size() == 1 && source->results[0].skipped);
    CHECK(scene.history.Current() == first && StateOf(first->resource) == org::VersionState::Current);
    CHECK(StateOf(second->resource) == org::VersionState::Prepared);
    CHECK(!scene.Run(fresh).ran);
    CHECK(scene.Run(old).Exact());
    if (cancel) {
        CHECK(Backed(second->resource).CaptureBackingVersion()->Advance(org::VersionState::Abandoned));
        // Offered by mistake after that: refused, and the history stays where it is.
        source->offers.push_back(MakeMove(scene.history, second, true));
        scene.Seal();
        CHECK(source->results.size() == 1 && source->results[0].skipped);
        CHECK(StateOf(second->resource) == org::VersionState::Abandoned && StateOf(first->resource) == org::VersionState::Current);
        for (int i = 0; i < 5; ++i) {
            CHECK(!scene.Run(fresh).ran);
            CHECK(scene.Run(old).Exact());
            scene.Seal();
        }
        return 0;
    }
    // The relocation came back whole, so it is offered again as it is.
    CHECK(source->results[0].copyTarget && source->results[0].adopt);
    source->results[0].skipped = false;
    source->offers.push_back(std::move(source->results[0]));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped && scene.history.Current() == second);
    CHECK(!scene.Run(old).ran);
    for (int i = 0; i < 5; ++i) {
        CHECK(scene.Run(fresh).Exact());
        scene.Seal();
    }
    return 0;
}

// A client of the scene's runtime on its graphics queue, for work recorded outside the graphs.
std::unique_ptr<org::ExternalClient> MakeClient(Scene& scene, const std::shared_ptr<org::Runtime>& runtime) {
    auto& registry = scene.host.Graph()->GetQueueRegistry();
    org::ExternalClient::Desc desc{.runtime = runtime, .name = "test.outside"};
    const auto graphics = static_cast<size_t>(org::ToUnderlying(registry.FindGraphicsSlot()));
    for (size_t index = 0; index < registry.SlotCount(); ++index)
        desc.queues.push_back({registry.GetQueue(static_cast<org::QueueSlotIndex>(static_cast<uint8_t>(index))),
            index == graphics ? rhi::QueueKind::Graphics : rhi::QueueKind::Copy});
    return std::make_unique<org::ExternalClient>(std::move(desc));
}
uint32_t GraphicsSlot(Scene& scene) { return static_cast<uint32_t>(org::ToUnderlying(scene.host.Graph()->GetQueueRegistry().FindGraphicsSlot())); }

// A resource pinned after its move was prepared: the owner gives out its handle, so the prepared move is called off.
int RunLatePin(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto sealed = MakeBuffer(rhi::HeapType::DeviceLocal, "sealed");
    Backed(sealed).SetRelocationClass(org::relocation::Class::ReadOnly);
    const auto generation = Backed(sealed).GetBackingGeneration();
    auto move = org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Mover);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    Backed(sealed).SetRelocationClass(org::relocation::Class::Pinned);
    const auto handle = sealed->GetAPIResource().GetHandle();
    scene.Seal();
    CHECK(source->results.size() == 1 && source->results[0].skipped);
    const auto now = sealed->GetAPIResource().GetHandle();
    CHECK(Backed(sealed).GetBackingGeneration() == generation && now.index == handle.index && now.generation == handle.generation);
    return 0;
}

// Work recorded outside the graphs that writes the history, with a boundary between its recording and its submission. The history may
// not move in between: the copy would miss the write. Dropped unsubmitted, the work lets the history go.
int RunOutsideWork(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool drop) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    const auto first = scene.history.Current();
    const auto second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    constexpr uint32_t kOutside = 0x7700;
    auto staging = MakeBuffer(rhi::HeapType::Upload, "outside.staging");
    CHECK(Write(*staging, kOutside));
    const org::ResourceState copyDest{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy};
    const std::array<org::ExternalClient::Access, 1> accesses{{{first->resource.get(), {}, copyDest}}};
    auto recorded = client->Record(GraphicsSlot(scene), accesses, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(first->resource->GetAPIResource().GetHandle(), 0, staging->GetAPIResource().GetHandle(), 0, kBytes);
    });
    source->offers.push_back(MakeMove(scene.history, second, true));
    scene.Seal();
    if (drop) {
        recorded.reset();
    } else {
        client->SubmitRecorded(recorded);
        scene.written = kOutside;
    }
    // Back with its source, whole.
    const bool waited = source->results.size() == 1 && source->results[0].skipped && source->results[0].copyTarget && scene.history.Current() == first;
    if (waited) {
        source->results[0].skipped = false;
        source->offers.push_back(std::move(source->results[0]));
        // `recorded` is still held here: it is the submission that lets the history go, not the last reference.
        scene.Seal();
        CHECK(source->results.size() == 1 && !source->results[0].skipped && scene.history.Current() == second);
    }
    ++historyRevision;
    const auto run = scene.Run();
    if (!run.Exact()) std::fprintf(stderr, "outside work: read %#x, expected %#x\n", run.read, run.expected);
    CHECK(run.Exact() && waited);
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    return 0;
}

// Work recorded on another thread while a commit has the resource. It is refused at once, with nothing recorded and nothing held.
int RunLateOutsideWork(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    const auto history = scene.history.Current()->resource;
    const org::ResourceState copyDest{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy};
    const std::array<org::ExternalClient::Access, 2> accesses{{{scene.counter.get(), {}, {rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy}},
        {history.get(), {}, copyDest}}};
    CHECK(history->QueueMove() && history->TryBeginRelocation());
    bool refused = false, called = false;
    std::thread([&] {
        try {
            (void)client->Submit(GraphicsSlot(scene), accesses, [&](rhi::CommandList&) { called = true; });
        } catch (const std::exception&) {
            refused = true;
        }
    }).join();
    history->EndRelocation();
    CHECK(refused && !called);
    for (const auto& resource : {history, std::shared_ptr<org::Resource>(scene.counter)}) {
        CHECK(resource->QueueMove() && resource->TryBeginRelocation());
        resource->EndRelocation();
    }
    (void)client->Submit(GraphicsSlot(scene), accesses, [&](rhi::CommandList&) { called = true; });
    CHECK(called && device.WaitIdle() == rhi::Result::Ok);
    return 0;
}

// Bytes staged for the history before a boundary and recorded after it. The history may not be replaced in between: the copy would
// put them in the resource its readers have left.
int RunStagedUpload(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    const auto first = scene.history.Current();
    const auto second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    constexpr uint32_t kStaged = 0x5500;
    std::array<uint32_t, kCount> payload;
    payload.fill(kStaged);
    auto batch = org::runtime::StagedUploadBatch::Create(4096);
    // In two parts, out of order: they are not one copy.
    batch->Stage(org::runtime::UploadTarget::FromShared(first->resource), kBytes / 2, payload.data(), kBytes / 2);
    batch->Stage(org::runtime::UploadTarget::FromShared(first->resource), 0, payload.data(), kBytes / 2);
    source->offers.push_back(MakeMove(scene.history, second, true));
    scene.Seal();
    const bool waited = source->results.size() == 1 && source->results[0].skipped && scene.history.Current() == first;
    const std::array<std::shared_ptr<org::runtime::StagedUploadBatch>, 1> batches{batch};
    const org::ResourceState copyDest{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy};
    const std::array<org::ExternalClient::Access, 1> accesses{{{first->resource.get(), {}, copyDest}}};
    client->Submit(GraphicsSlot(scene), accesses, [&](rhi::CommandList& list) {
        org::runtime::StagedUploadBatch::RecordCopies(list, batches, "test");
    });
    scene.written = kStaged;
    if (waited) {
        // The batch is kept for its memory. Its entries let go once their copies are recorded.
        source->results[0].skipped = false;
        source->offers.push_back(std::move(source->results[0]));
        scene.Seal();
        CHECK(source->results.size() == 1 && !source->results[0].skipped && scene.history.Current() == second);
        ++historyRevision;
    }
    const auto run = scene.Run();
    if (!run.Exact()) std::fprintf(stderr, "staged upload: read %#x, expected %#x\n", run.read, run.expected);
    CHECK(run.Exact() && waited);
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    return 0;
}

void LetGo(org::Runtime& runtime);

using org::relocation::BlockReport;
// The allocation of that name in the report, and its block. Null without one.
struct Found {
    const BlockReport::Resident* resident = nullptr;
    size_t block = SIZE_MAX;
    explicit operator bool() const { return resident != nullptr; }
    bool KeptBy(std::string_view who) const {
        return resident && std::ranges::any_of(resident->keepers, [&](const auto& keeper) { return keeper.who.find(who) != std::string::npos; });
    }
};
Found Find(const BlockReport& report, std::string_view name) {
    for (size_t block = 0; block < report.blocks.size(); ++block)
        for (const auto& resident : report.blocks[block].residents)
            if (resident.name == name) return {&resident, block};
    return {};
}
void Print(const BlockReport& report) {
    for (const auto& line : report.Lines()) std::fprintf(stderr, "  %s\n", line.c_str());
}

// An old version of the history that only sleeping recordings keep: the report names them, and no keeper stays unnamed.
// `gone` is set when nothing kept it: on a busy PC the host may not have prepared the next runs before the move.
int RunReportDormant(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool revisions, bool& gone) {
    SourceScope source;
    Scene scene(device, runtime, {.revisions = revisions, .reuse = true, .touch = Touch::CopyOnGraphics});
    auto first = scene.history.Current();
    std::shared_ptr<const org::GraphHost::EpochRecording> recording;
    if (revisions) {
        recording = scene.Record(first);
        CHECK(recording);
    }
    for (int i = 0; i < 4; ++i) {
        CHECK(scene.Run(recording).ran);
        scene.RunTouch();
        scene.Seal();
    }
    {
        const auto report = scene.host.ReportBlocks();
        const auto current = Find(report, "history.a");
        CHECK(current && current.resident->stays == BlockReport::Stays::Written && current.resident->keepers.empty());
    }
    source->offers.push_back(MakeMove(scene.history, scene.history.Make("history.b"), false));
    first.reset();
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    // The source lets go of the resource the move left.
    source->results.clear();
    // Both live epochs stop. The next runs prepared ahead of the move bound the old memory: one epoch's at least, or both.
    for (int i = 0; i < 3; ++i) {
        if (revisions) scene.RunTouch();
        scene.Seal();
        LetGo(*runtime);
    }
    // What else held it lets go on other threads.
    auto report = scene.host.ReportBlocks();
    const auto isNamed = [&] {
        const auto old = Find(report, "history.a");
        return old && old.resident->stays == BlockReport::Stays::Kept && !old.resident->unknownKeepers && old.resident->leftSeconds > 0
            && old.KeptBy(revisions ? "epoch 0's recordings, which the application holds (not run for" : "'s next run (not run for");
    };
    for (const org::test::Deadline deadline; !isNamed() && Find(report, "history.a") && !deadline.Passed(); report = scene.host.ReportBlocks()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        LetGo(*runtime);
    }
    const bool named = isNamed();
    gone = !Find(report, "history.a");
    if (!named && !gone) Print(report);
    CHECK(named);
    CHECK(report.ifAll.blocks >= report.now.blocks && report.oldestLeftSeconds > 0);
    return 0;
}

// Blocks shaped like a game's: full ones, sparse ones, and in each sparse one something else that keeps it. The report names what does,
// and says what would be released. Then the mover and the pool do as it said, and the blocks go.
int RunReportWorkload(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    using Stays = BlockReport::Stays;
    using Fate = BlockReport::Fate;
    constexpr uint64_t kSize = 4ull << 20;
    const auto make = [&](org::MemoryGroup group) {
        auto buffer = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, kSize);
        buffer->SetMemoryGroup(group);
        buffer->Materialize();
        Backed(buffer).SetRelocationClass(org::relocation::Class::Written);
        Backed(buffer).NoteRelocationOwner();
        return buffer;
    };
    enum Block { Full, Geometry, Window, Pinned, Cache, Handle, kBlocks };
    // Fills blocks of the allocator's own until enough of them hold nothing else. Their sizes and their order are the allocator's to
    // choose, so the report says which buffer lies where.
    std::array<std::vector<std::shared_ptr<org::Buffer>>, kBlocks> buffers;
    {
        std::vector<std::shared_ptr<org::Buffer>> made;
        std::vector<std::vector<std::shared_ptr<org::Buffer>>> full;
        while (full.size() < kBlocks && made.size() < 256) {
            const auto label = "family " + std::to_string(made.size() / 8);
            rhi::ma::AllocationOwnerScope scope(label.c_str());
            for (int i = 0; i < 8; ++i) {
                made.push_back(make(org::MemoryGroup::Default));
                made.back()->SetName("w" + std::to_string(made.size() - 1));
            }
            full.clear();
            for (const auto& block : scene.host.ReportBlocks().blocks) {
                if (block.used != block.size || block.residents.size() < 8) continue;
                auto& ours = full.emplace_back();
                for (const auto& resident : block.residents)
                    for (const auto& buffer : made)
                        if (buffer->GetName() == resident.name) ours.push_back(buffer);
                if (ours.size() != block.residents.size()) full.pop_back();
            }
        }
        CHECK(full.size() == kBlocks);
        constexpr std::array<size_t, kBlocks> kKept{5, 2, 1, 1, 1, 1};
        for (size_t block = 0; block < kBlocks; ++block) {
            buffers[block].assign(full[block].begin(), full[block].begin() + kKept[block]);
            for (size_t i = 0; i < buffers[block].size(); ++i) buffers[block][i]->SetName("w" + std::to_string(block) + "." + std::to_string(i));
        }
    }
    // No move can take these two, whatever their class.
    const auto perFrame = make(org::MemoryGroup::PerFrame);
    perFrame->SetName("per frame");
    Backed(perFrame).SetRelocationClass(org::relocation::Class::ReadOnly);
    const auto immutable = make(org::MemoryGroup::Default);
    immutable->SetName("immutable");
    immutable->SetGraphOwnership(org::Resource::GraphOwnership::ExternalImmutableShaderResource);
    LetGo(*runtime);
    scene.Seal();
    LetGo(*runtime);
    for (const auto block : {Window, Cache, Handle}) Backed(buffers[block][0]).SetRelocationClass(org::relocation::Class::ReadOnly);
    Backed(buffers[Pinned][0]).SetRelocationClass(org::relocation::Class::Pinned);
    auto upload = org::relocation::Hold(buffers[Window][0], org::relocation::HoldReason::Upload);
    const auto handle = org::relocation::Hold(buffers[Handle][0], org::relocation::HoldReason::NativeHandle);
    const org::relocation::KeeperListing pool([&](org::relocation::Keepers& keepers) {
        if (!buffers[Cache].empty()) keepers.Add("the window pool", *buffers[Cache][0], org::relocation::Keep::Idle);
    });

    const auto check = [&](const BlockReport& report) -> int {
        std::array<Found, kBlocks> found;
        for (size_t block = 0; block < kBlocks; ++block) {
            found[block] = Find(report, "w" + std::to_string(block) + ".0");
            CHECK(found[block] && report.FamilyOf(*found[block].resident).name.starts_with("family "));
            for (size_t other = 0; other < block; ++other) CHECK(found[other].block != found[block].block);
        }
        CHECK(found[Window].resident->stays == Stays::Held && found[Window].resident->holds[static_cast<size_t>(org::relocation::HoldReason::Upload)] == 1);
        CHECK(report.blocks[found[Window].block].now == Fate::Released);
        CHECK(found[Pinned].resident->stays == Stays::Pinned && report.blocks[found[Pinned].block].ifWritten == Fate::Blocked);
        CHECK(found[Handle].resident->stays == Stays::NativeHandle && report.blocks[found[Handle].block].ifWritten == Fate::Blocked);
        CHECK(found[Cache].resident->stays == Stays::Idle && found[Cache].KeptBy("the window pool"));
        CHECK(report.ifIdleTrimmed.blocks == report.now.blocks + 1);
        CHECK(found[Geometry].resident->stays == Stays::Written && report.blocks[found[Geometry].block].now == Fate::Blocked);
        CHECK(report.blocks[found[Geometry].block].ifWritten == Fate::Released && report.FamilyOf(*found[Geometry].resident).releasedIfWritten == 1);
        const auto frame = Find(report, "per frame"), fixed = Find(report, "immutable");
        CHECK(frame && frame.resident->stays == Stays::Pinned);
        CHECK(fixed && fixed.resident->stays == Stays::NoWay);
        return 0;
    };
    // The report foretells what the mover would do with its settings, and the blocks here are all buffers. The mover leaves the
    // shared blocks' buffers unless its settings move them, so set that first. Off, it moves nothing.
    auto& mover = org::relocation::Mover::Get();
    mover.Start({.periodMilliseconds = 10, .shared = {.on = false, .startFreeFraction = 0, .moveBuffers = true}});
    const auto report = scene.host.ReportBlocks();
    const int line = check(report);
    if (line) Print(report);
    std::printf("block report: the host held still %.2f ms, frees waited %.2f ms, planned in %.2f ms\n", report.stillMilliseconds, report.readMilliseconds,
        report.planMilliseconds);
    if (line) {
        mover.Stop();
        return line;
    }

    // The upload ends, the pool lets its storage go, and the window moves.
    upload.Reset();
    const auto released = report.ifIdleTrimmed.bytes;
    CHECK(released == report.blocks[Find(report, "w2.0").block].size + report.blocks[Find(report, "w4.0").block].size);
    const auto poolBytes = [](const BlockReport& from) {
        uint64_t bytes = 0;
        const auto pool = from.blocks[Find(from, "w0.0").block].pool;
        for (const auto& block : from.blocks)
            if (block.pool == pool && !block.residents.empty()) bytes += block.size;
        return bytes;
    };
    const auto before = poolBytes(report);
    buffers[Cache].clear();
    const auto generation = Backed(buffers[Window][0]).GetBackingGeneration();
    // Off, it looks and reports the blocks, and moves nothing. SetSharedOn turns it on while it runs.
    const auto looked = [&] {
        const auto figures = mover.Figures();
        return figures.looks >= 4 && figures.freeBytes > figures.spillFreeBytes && figures.blockBytes > figures.freeBytes;
    };
    for (const org::test::Deadline deadline; !looked() && !deadline.Passed();) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        scene.Seal();
        LetGo(*runtime);
    }
    CHECK(looked());
    CHECK(Backed(buffers[Window][0]).GetBackingGeneration() == generation);
    mover.SetSharedOn(true);
    uint64_t after = before;
    for (const org::test::Deadline deadline; after + released > before && !deadline.Passed();) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        scene.Seal();
        LetGo(*runtime);
        rhi::ma::ReleasedBlocks trimmed;
        (void)org::memory::ReleaseEmptyBlocks(rhi::MemorySegmentGroup::Local, trimmed);
        after = poolBytes(scene.host.ReportBlocks());
    }
    mover.Stop();
    if (after + released != before) Print(scene.host.ReportBlocks());
    CHECK(Backed(buffers[Window][0]).GetBackingGeneration() != generation && after + released == before);
    return 0;
}

// Storage the test owns itself, in the spill pool, and moves by making it again: a streaming window.
struct TestWindow final : org::relocation::IReversion, std::enable_shared_from_this<TestWindow> {
    static constexpr uint64_t kSize = 4ull << 20;
    struct Storage {
        std::shared_ptr<org::memory::AllocatedResource> memory;
        std::shared_ptr<org::ExternalBufferResource> resource;
    };
    rhi::Device device;
    std::string name;
    Storage shown;
    std::vector<Storage> left;  // until the GPU is idle
    uint32_t moves = 0;

    static std::shared_ptr<TestWindow> Make(rhi::Device device, std::string name) {
        auto window = std::make_shared<TestWindow>();
        window->device = device;
        window->name = std::move(name);
        window->shown = window->Allocate(false);
        ENSURE(window->shown.memory);
        window->Show(std::move(window->shown));
        return window;
    }
    Storage Allocate(bool compaction) const {
        rhi::ma::AllocationDesc allocation{};
        allocation.flags = rhi::ma::AllocationFlagSpillable;
        if (compaction) allocation.flags |= rhi::ma::AllocationFlagCompaction;
        allocation.owner = "test windows";
        Storage storage;
        if (org::memory::CreateAllocatedResource(rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Persistent, kSize), allocation, storage.memory, true)
            != rhi::Result::Ok)
            return {};
        storage.resource = org::ExternalBufferResource::CreateShared(rhi::ResourcePtr(device, storage.memory->Resource(), nullptr, storage.memory), kSize);
        storage.resource->SetName(name);
        return storage;
    }
    void Show(Storage storage) {
        shown = std::move(storage);
        auto& record = *shown.memory->Record();
        record.SetOwner(shown.resource);
        record.SetReversion(weak_from_this());
        record.SetClass(org::relocation::Class::ReadOnly);
    }
    std::unique_ptr<org::relocation::Relocation> PrepareReversion(org::relocation::IgnoreReason& why) override {
        auto next = Allocate(true);
        if (!next.memory) {
            why = org::relocation::IgnoreReason::NoRoom;
            return nullptr;
        }
        auto move = std::make_unique<org::relocation::Relocation>();
        move->resource = shown.resource;
        move->copyTarget = next.resource;
        move->sizeBytes = kSize;
        move->adopt = [self = shared_from_this(), next] {
            self->shown.memory->Record()->MarkMovedAway();
            self->left.push_back(std::move(self->shown));
            self->Show(next);
            ++self->moves;
            return true;
        };
        return move;
    }
};

// The mover and one sparse block that may go in the allocator's own blocks and in the spill pool, beside one kept by a pin and one by a hold. All go, with the contents whole, no block opens for it, and nothing moves out of the kept ones.
int RunEveryPool(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    enum Block { Sparse, Pinned, Held, Roomy, kBlocks };
    constexpr std::array<size_t, kBlocks> kKept{3, 2, 2, 4};
    struct Item {
        std::shared_ptr<org::Buffer> buffer;
        std::shared_ptr<TestWindow> window;
        std::shared_ptr<org::Resource> Resource() const { return window ? window->shown.resource : std::static_pointer_cast<org::Resource>(buffer); }
        org::relocation::RelocationRecord& Record() const { return window ? *window->shown.memory->Record() : *Backed(buffer).CurrentRelocationRecord(); }
    };
    enum Pool { Shared, Spill, kPools };
    std::array<std::array<std::vector<Item>, kBlocks>, kPools> pools;
    for (size_t pool = 0; pool < pools.size(); ++pool) {
        // Fills blocks until enough hold nothing but these.
        std::vector<Item> made;
        std::vector<std::vector<Item>> full;
        while (full.size() < kBlocks && made.size() < 256) {
            for (int i = 0; i < 8; ++i) {
                static constexpr std::array<const char*, kPools> kNames{"buffer ", "window "};
                const auto name = kNames[pool] + std::to_string(made.size());
                auto& item = made.emplace_back();
                if (pool == Spill) {
                    item.window = TestWindow::Make(device, name);
                } else {
                    item.buffer = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, TestWindow::kSize);
                    item.buffer->Materialize();
                    item.buffer->SetName(name);
                    Backed(item.buffer).NoteRelocationOwner();
                }
                item.Record().SetClass(org::relocation::Class::Written);
            }
            full.clear();
            for (const auto& block : scene.host.ReportBlocks().blocks) {
                if (block.used != block.size || block.spillPool != (pool == Spill) || block.residents.size() < 8) continue;
                auto& ours = full.emplace_back();
                for (const auto& resident : block.residents)
                    for (const auto& item : made)
                        if (item.Resource()->GetName() == resident.name) ours.push_back(item);
                if (ours.size() != block.residents.size()) full.pop_back();
            }
        }
        CHECK(full.size() >= kBlocks);
        for (size_t block = 0; block < kBlocks; ++block) pools[pool][block].assign(full[block].begin(), full[block].begin() + kKept[block]);
    }
    LetGo(*runtime);

    // A value in each, at its start and at its end.
    std::vector<Item> all;
    for (const auto& pool : pools)
        for (const auto& block : pool) all.insert(all.end(), block.begin(), block.end());
    constexpr uint64_t kEnd = TestWindow::kSize - kBytes;
    const auto copy = [&](const std::shared_ptr<org::Resource>& resource, org::Buffer& other, bool write, uint64_t at) {
        const org::ResourceState state = write ? org::ResourceState{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}
                                               : org::ResourceState{rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy};
        const std::array<org::ExternalClient::Access, 1> accesses{{{resource.get(), {}, state}}};
        (void)client->Submit(GraphicsSlot(scene), accesses, [&](rhi::CommandList& list) {
            const auto mine = resource->GetAPIResource().GetHandle(), theirs = other.GetAPIResource().GetHandle();
            if (write) list.CopyBufferRegion(mine, at, theirs, 0, kBytes);
            else list.CopyBufferRegion(theirs, 0, mine, at, kBytes);
        }, {}, {}, {}, false);
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
    };
    const auto staging = MakeBuffer(rhi::HeapType::Upload, "every pool.staging");
    for (uint32_t i = 0; i < all.size(); ++i)
        for (const auto at : {uint64_t{0}, kEnd}) {
            CHECK(Write(*staging, 0x4000 + i + static_cast<uint32_t>(at)));
            copy(all[i].Resource(), *staging, true, at);
        }
    std::vector<org::relocation::Hold> holds;
    const auto generations = [&] {
        std::vector<uint64_t> values;
        for (const auto& pool : pools)
            for (const auto block : {Pinned, Held})
                for (const auto& item : pool[block])
                    values.push_back(item.window ? item.window->moves : Backed(item.buffer).GetBackingGeneration());
        return values;
    };
    for (auto& pool : pools) {
        for (const auto& block : pool)
            for (const auto& item : block) item.Record().SetClass(org::relocation::Class::ReadOnly);
        pool[Pinned][0].Record().SetClass(org::relocation::Class::Pinned);
        holds.emplace_back(pool[Held].back().Resource(), org::relocation::HoldReason::Upload);
    }
    const auto kept = generations();

    const auto census = [&] {
        const auto report = scene.host.ReportBlocks();
        std::array<uint64_t, kPools> blocks{};
        for (size_t pool = 0; pool < pools.size(); ++pool) {
            const auto id = report.blocks[Find(report, pools[pool][Pinned][0].Resource()->GetName()).block].pool;
            for (const auto& block : report.blocks) blocks[pool] += block.pool == id && !block.residents.empty();
        }
        return blocks;
    };
    const auto before = census();
    auto& mover = org::relocation::Mover::Get();
    const org::relocation::MoverPoolSettings settings{.startFreeFraction = 0, .moveBuffers = true};
    mover.Start({.periodMilliseconds = 10, .shared = settings, .spill = settings});
    auto now = before;
    bool opened = false;
    const auto released = [&] {
        for (size_t pool = 0; pool < kPools; ++pool)
            if (now[pool] >= before[pool]) return false;
        return true;
    };
    for (const org::test::Deadline deadline; !released() && !deadline.Passed();) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        scene.Seal();
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
        for (const auto& item : all)
            if (item.window) item.window->left.clear();
        LetGo(*runtime);
        now = census();
        for (size_t pool = 0; pool < kPools; ++pool) opened |= now[pool] > before[pool];
    }
    mover.Stop();
    const bool right = released() && !opened && generations() == kept;
    if (!right) {
        std::fprintf(stderr, "blocks %llu -> %llu, spill pool %llu -> %llu\n", before[Shared], now[Shared], before[Spill], now[Spill]);
        Print(scene.host.ReportBlocks());
    }
    CHECK(right);
    const auto readback = MakeBuffer(rhi::HeapType::Readback, "every pool.readback");
    for (uint32_t i = 0; i < all.size(); ++i)
        for (const auto at : {uint64_t{0}, kEnd}) {
            copy(all[i].Resource(), *readback, false, at);
            CHECK(Read(*readback) == 0x4000 + i + static_cast<uint32_t>(at));
        }
    return 0;
}

// Sealed textures have blocks of their own, which the mover empties into each other as it does the allocator's own: whatever else the
// allocator's blocks hold, and only while the shared blocks are compacted. The contents stay whole.
int RunStaticTextures(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    constexpr uint32_t kSide = 1024;
    std::vector<std::shared_ptr<org::PixelBuffer>> textures;
    const auto blocks = [&] {
        rhi::ma::Statistics statistics{};
        (void)org::memory::MemoryGroupStatistics(org::MemoryGroup::StaticTextures, statistics);
        return statistics;
    };
    for (int i = 0; i < 64; ++i) {
        org::TextureDescription description{};
        description.contentLifetime = rhi::ContentLifetime::Persistent;
        description.imageDimensions = {{kSide, kSide, 0, 0}};
        description.format = rhi::Format::R32_UInt;
        description.channels = 1;
        description.memoryGroup = org::MemoryGroup::StaticTextures;
        textures.push_back(org::PixelBuffer::CreateShared(description));
        textures.back()->SetName("static texture " + std::to_string(i));
        Backed(textures.back()).NoteRelocationOwner();
    }
    const auto full = blocks();
    CHECK(full.blockCount >= 3 && full.allocationCount == textures.size());
    // One of each four stays, so every block is sparse.
    for (size_t i = 0; i < textures.size(); ++i)
        if (i % 4) textures[i].reset();
    std::erase(textures, nullptr);
    LetGo(*runtime);

    const auto copy = [&](org::PixelBuffer& texture, org::Buffer& other, bool write) {
        const org::ResourceState state = write ? org::ResourceState{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}
                                               : org::ResourceState{rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy};
        const std::array<org::ExternalClient::Access, 1> accesses{{{&texture, {}, state}}};
        (void)client->Submit(GraphicsSlot(scene), accesses, [&](rhi::CommandList& list) {
            rhi::BufferTextureCopyFootprint region{};
            region.texture = texture.GetAPIResource().GetHandle();
            region.buffer = other.GetAPIResource().GetHandle();
            region.x = region.y = kSide - kCount;
            region.footprint = {0, static_cast<uint32_t>(kBytes), kCount, 1, 1};
            if (write) list.CopyBufferToTexture(region);
            else list.CopyTextureToBuffer(region);
        }, {}, {}, {}, false);
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
    };
    const auto staging = MakeBuffer(rhi::HeapType::Upload, "static textures.staging");
    for (uint32_t i = 0; i < textures.size(); ++i) {
        CHECK(Write(*staging, 0x5000 + i));
        copy(*textures[i], *staging, true);
        Backed(textures[i]).SetRelocationClass(org::relocation::Class::ReadOnly);
    }
    const auto report = scene.host.ReportBlocks();
    for (const auto& texture : textures) CHECK(!report.blocks[Find(report, texture->GetName()).block].groupPool);

    const auto before = blocks();
    auto& mover = org::relocation::Mover::Get();
    mover.Start({.periodMilliseconds = 10, .shared = {.on = false, .startFreeFraction = 0}});
    const auto turn = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        scene.Seal();
        ENSURE(device.WaitIdle() == rhi::Result::Ok);
        LetGo(*runtime);
        rhi::ma::ReleasedBlocks released{};
        (void)org::memory::ReleaseEmptyBlocks(rhi::MemorySegmentGroup::Local, released);
    };
    for (int i = 0; i < 20; ++i) turn();
    const bool still = std::ranges::all_of(textures, [](const auto& texture) { return Backed(texture).GetBackingGeneration() == 1; });
    mover.SetSharedOn(true);
    auto now = blocks();
    const auto done = [&] { return now.blockBytes * 2 <= before.blockBytes; };
    for (const org::test::Deadline deadline; !done() && !deadline.Passed();) {
        turn();
        now = blocks();
    }
    mover.Stop();
    if (!done() || !still) {
        std::fprintf(stderr, "static textures: %u blocks (%llu bytes) -> %u (%llu), still while off: %d\n", before.blockCount,
            static_cast<unsigned long long>(before.blockBytes), now.blockCount, static_cast<unsigned long long>(now.blockBytes), still);
        Print(scene.host.ReportBlocks());
    }
    CHECK(still && done());
    const auto readback = MakeBuffer(rhi::HeapType::Readback, "static textures.readback");
    for (uint32_t i = 0; i < textures.size(); ++i) {
        copy(*textures[i], *readback, false);
        CHECK(Read(*readback) == 0x5000 + i);
    }
    return 0;
}

// Every copy of the new recording is made before the history is copied, and first runs after it, from each state and queue the old
// memory can be left in. `trace` brackets the runs after the commit, for a backend that can show the barriers.
struct BarrierTrace {
    std::function<void()> begin;
    std::function<int(rhi::Resource from, rhi::Resource to, const char* name)> check;
};
int RunEntryStates(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool texture, Touch touch, const BarrierTrace* trace) {
    static constexpr const char* kNames[] = {"left by the write", "copy on graphics", "shader read on compute", "copy on the copy queue"};
    SourceScope source;
    Scene scene(device, runtime, {.texture = texture, .revisions = true, .touch = touch});
    const auto first = scene.history.Current();
    const auto second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    const auto old = scene.Record(first), fresh = scene.Record(second);
    CHECK(old && fresh);
    if (const int line = Warm(scene, old)) return line;
    for (int i = 0; i < 3; ++i) {
        scene.RunTouch();
        scene.Seal();
        CHECK(scene.Run(old).Exact());
    }
    scene.RunTouch();
    if (trace) trace->begin();
    source->offers.push_back(MakeMove(scene.history, second, true));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    // The touch epoch is live: its ticket was prepared against the old memory, and it follows.
    const auto copies = static_cast<int>(fresh->copies.size());
    for (int i = 0; i < 2 * copies; ++i) {
        const auto run = scene.Run(fresh);
        if (!run.Exact()) std::fprintf(stderr, "entry states (%s): run %d read %#x, expected %#x\n", kNames[static_cast<int>(touch)], i, run.read, run.expected);
        CHECK(run.Exact());
        if (i == 0 && trace) {
            if (const int line = trace->check(first->resource->GetAPIResource(), second->resource->GetAPIResource(), kNames[static_cast<int>(touch)])) return line;
        }
        scene.RunTouch();
        scene.Seal();
    }
    return 0;
}

// A relaxed move in place. The old recordings read the same contents from the old memory: they are due to be made again, and run
// until they are.
int RunReplica(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {.revisions = true});
    const auto version = scene.history.Current();
    const auto old = scene.Record(version);
    CHECK(old);
    if (const int line = Warm(scene, old)) return line;
    Backed(version->resource).SetRelocationClass(org::relocation::Class::ReadOnly);
    const auto before = Backed(version->resource).CaptureBackingVersion();
    const auto serial = org::BackingVersion::StrictSerial();
    auto move = org::relocation::MakeGraphRelocation(version->resource, org::relocation::Source::Owner);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    CHECK(before->State() == org::VersionState::Replica && before->MaySubmit() && StateOf(version->resource) == org::VersionState::Current);
    CHECK(org::BackingVersion::StrictSerial() == serial);
    CHECK(!scene.host.EpochRecordingBackingsCurrent(*old, 0));
    // The history is written, so this is no move a real owner may ask for. It shows which memory the old recording still uses.
    for (int i = 0; i < 6; ++i) {
        CHECK(scene.Run(old).Exact());
        scene.Seal();
    }
    return 0;
}

// A, B and C hold the same contents: each is the last one moved, by a new resource or in place. All their recordings run. Then a
// strict move puts D in the place of C, and none of them may run any more: what A's recording writes would be lost as surely as what
// C's writes.
int RunChain(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool inPlace) {
    SourceScope source;
    Scene scene(device, runtime, {.revisions = true});
    std::vector<std::shared_ptr<const org::GraphHost::EpochRecording>> old;
    std::vector<std::shared_ptr<const org::BackingVersion>> versions;
    const auto note = [&] {
        const auto current = scene.history.Current();
        versions.push_back(Backed(current->resource).CaptureBackingVersion());
        old.push_back(scene.Record(current));
        return old.back() != nullptr;
    };
    CHECK(note());
    if (const int line = Warm(scene, old[0])) return line;
    const auto serial = org::BackingVersion::StrictSerial();
    for (const char* name : {"history.b", "history.c"}) {
        if (inPlace) {
            const auto current = scene.history.Current();
            Backed(current->resource).SetRelocationClass(org::relocation::Class::ReadOnly);
            auto move = org::relocation::MakeGraphRelocation(current->resource, org::relocation::Source::Owner);
            CHECK(move);
            source->offers.push_back(std::move(*move));
        } else {
            source->offers.push_back(MakeMove(scene.history, scene.history.Make(name), false));
        }
        scene.Seal();
        CHECK(source->results.size() == 1 && !source->results[0].skipped);
        CHECK(note());
    }
    CHECK(org::BackingVersion::StrictSerial() == serial);
    // All three, the newest last: these runs write, which a sealed replica's never do, so each is checked only for being let through.
    for (const auto& recording : old) {
        CHECK(scene.Run(recording).ran);
        scene.Seal();
    }
    CHECK(versions[0]->State() == org::VersionState::Replica && versions[1]->State() == org::VersionState::Replica);
    CHECK(versions[2]->State() == org::VersionState::Current);
    const auto last = scene.history.Make("history.d");
    CHECK(Backed(last->resource).PrepareBackingVersion());
    const auto fresh = scene.Record(last);
    CHECK(fresh);
    source->offers.push_back(MakeMove(scene.history, last, true));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    for (size_t i = 0; i < old.size(); ++i) {
        const bool ran = scene.Run(old[i]).ran;
        if (ran) std::fprintf(stderr, "chain: the recording of %c still runs\n", static_cast<char>('A' + i));
        CHECK(!ran && !versions[i]->MaySubmit() && versions[i]->MovedAway());
    }
    for (int i = 0; i < 4; ++i) {
        CHECK(scene.Run(fresh).Exact());
        scene.Seal();
    }
    CHECK(StateOf(last->resource) == org::VersionState::Current);
    return 0;
}

// Fills a buffer or a History texture with one value, or reads it back, on the graphics queue, and waits for it.
struct Contents {
    rhi::Device device;
    org::ExternalClient& client;
    uint32_t slot = 0;
    std::shared_ptr<org::Buffer> staging = MakeBuffer(rhi::HeapType::Upload, "contents.staging");
    std::shared_ptr<org::Buffer> readback = MakeBuffer(rhi::HeapType::Readback, "contents.readback");
    void Copy(org::Resource& resource, org::Buffer& other, bool write) {
        const org::ResourceState state = write ? org::ResourceState{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy}
                                               : org::ResourceState{rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy};
        const std::array<org::ExternalClient::Access, 1> accesses{{{&resource, {}, state}}};
        const auto done = client.Submit(slot, accesses, [&](rhi::CommandList& list) {
            const auto mine = resource.GetAPIResource().GetHandle(), theirs = other.GetAPIResource().GetHandle();
            if (!resource.HasLayout()) {
                if (write) list.CopyBufferRegion(mine, 0, theirs, 0, kBytes);
                else list.CopyBufferRegion(theirs, 0, mine, 0, kBytes);
                return;
            }
            rhi::BufferTextureCopyFootprint copy{.texture = mine, .buffer = theirs};
            copy.footprint = {0, static_cast<uint32_t>(kBytes), kCount, 1, 1};
            if (write) list.CopyBufferToTexture(copy);
            else list.CopyTextureToBuffer(copy);
        }, {}, {}, {}, false);
        ENSURE(rhi::Timeline(done.timeline).HostWait(done.value) == rhi::Result::Ok);
    }
    void Fill(org::Resource& resource, uint32_t value) {
        ENSURE(Write(*staging, value));
        Copy(resource, *staging, true);
    }
    uint32_t Value(org::Resource& resource) {
        Copy(resource, *readback, false);
        return Read(*readback);
    }
};

// Keeps the submission thread busy until it is opened. After a while it opens by itself and says so: whoever waited for the thread
// was then the one it waited for.
struct BusyThread {
    std::atomic<bool> busy{false}, open{false}, forced{false};
    explicit BusyThread(org::GraphHost& host) {
        host.EnqueueOnSubmitThread([this] {
            busy.store(true, std::memory_order_release);
            const org::test::Deadline deadline;
            while (!open.load(std::memory_order_acquire)) {
                if (deadline.Passed()) {
                    forced.store(true, std::memory_order_release);
                    return;
                }
                std::this_thread::yield();
            }
        });
        while (!busy.load(std::memory_order_acquire)) std::this_thread::yield();
    }
};

// What can come between a move's copy, queued on a busy submission thread, and its switch at a later boundary. The boundaries return
// while the thread is stuck, and each resource ends with the contents it was last given.
int RunQueuedMoves(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    using org::relocation::Class;
    SourceScope source;
    std::optional<Scene> scene(std::in_place, device, runtime, Scene::Options{.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(*scene)) return line;
    auto client = MakeClient(*scene, runtime);
    Contents contents{device, *client, GraphicsSlot(*scene)};
    enum Case { Moves, MovesTexture, Uploading, UploadedBeforeCopy, UploadedAfterCopy, UploadedAfterCopyTexture, Resealed, Pinned, Freed, Remade, kCases };
    constexpr std::array<bool, kCases> kTexture{false, true, false, false, false, true, false, false, false, false};
    std::array<std::shared_ptr<org::Resource>, kCases> resources;
    std::array<uint64_t, kCases> generations{};
    std::array<uint32_t, kCases> expected{};
    const auto fill = [&](Case which, uint32_t value) {
        contents.Fill(*resources[which], value);
        expected[which] = value;
    };
    for (int i = 0; i < kCases; ++i) {
        const auto name = "queued." + std::to_string(i);
        resources[i] = kTexture[i] ? std::static_pointer_cast<org::Resource>(History::MakeTexture(name.c_str())) : MakeBuffer(rhi::HeapType::DeviceLocal, name.c_str());
        fill(static_cast<Case>(i), 0x5000u + i);
        Backed(resources[i]).SetRelocationClass(Class::ReadOnly);
        generations[i] = Backed(resources[i]).GetBackingGeneration();
    }
    const auto offer = [&](const std::shared_ptr<org::Resource>& resource) {
        auto move = org::relocation::MakeGraphRelocation(resource, org::relocation::Source::Owner);
        if (move) source->offers.push_back(std::move(*move));
        return static_cast<bool>(move);
    };
    const auto left = [&](int i) { return Backed(resources[i]).GetBackingGeneration() == generations[i]; };

    auto thread = std::make_unique<BusyThread>(scene->host);
    std::optional<org::relocation::Hold> upload(std::in_place, resources[Uploading], org::relocation::HoldReason::Upload);
    for (const auto& resource : resources) CHECK(offer(resource));
    scene->Seal();
    upload.reset();
    for (int i = 0; i < kCases; ++i) CHECK(left(i));
    CHECK(source->results.empty());
    // A second move of the same resources, while the first one's copies wait.
    CHECK(offer(resources[Moves]) && offer(resources[Uploading]));
    scene->Seal();
    CHECK(source->results.empty() && !thread->forced.load());
    fill(UploadedBeforeCopy, 0x6000);
    // Its owner could have written it in a graph, which takes no hold.
    Backed(resources[Resealed]).SetRelocationClass(Class::Written);
    Backed(resources[Resealed]).SetRelocationClass(Class::ReadOnly);
    const auto pinned = Backed(resources[Pinned]).PinBacking();
    Backed(resources[Pinned]).SetRelocationClass(Class::ReadOnly);
    CHECK(Backed(resources[Pinned]).GetRelocationClass() == Class::Pinned);
    const std::weak_ptr<org::Resource> freed = resources[Freed];
    resources[Freed].reset();
    dynamic_cast<org::Buffer&>(*resources[Remade]).Dematerialize();
    dynamic_cast<org::Buffer&>(*resources[Remade]).Materialize();
    fill(Remade, 0x6002);
    thread->open.store(true, std::memory_order_release);
    scene->host.DrainSubmissions("test");
    CHECK(!thread->forced.load());
    fill(UploadedAfterCopy, 0x6003);
    fill(UploadedAfterCopyTexture, 0x6004);
    for (int i : {Moves, MovesTexture}) CHECK(left(i));
    scene->Seal();
    CHECK(source->results.size() == kCases);
    for (int i = 0; i < kCases; ++i) {
        const bool moved = i == Moves || i == MovesTexture;
        if (source->results[i].skipped == moved) std::fprintf(stderr, "queued moves: case %d %s\n", i, moved ? "did not move" : "moved");
        CHECK(source->results[i].skipped != moved);
        if (i != Freed && i != Remade) CHECK(left(i) != moved);
    }
    CHECK(Backed(resources[Pinned]).CaptureBackingVersion() == pinned);
    source->results.clear();
    const auto exact = [&] {
        for (int i = 0; i < kCases; ++i) {
            if (!resources[i]) continue;
            const auto value = contents.Value(*resources[i]);
            if (value != expected[i]) std::fprintf(stderr, "queued moves: case %d read %#x, expected %#x\n", i, value, expected[i]);
            if (value != expected[i]) return false;
        }
        return true;
    };
    // The second batch: one resource was under way already, and the other one's upload had ended. A read outside the graphs would hold it.
    scene->host.DrainSubmissions("test");
    scene->Seal();
    CHECK(source->results.size() == 2 && source->results[0].skipped && !source->results[1].skipped && !left(Uploading));
    CHECK(exact());
    for (const org::test::Deadline deadline; !freed.expired() && !deadline.Passed();) {
        source->results.clear();
        scene->Seal();
        CHECK(scene->Run().Exact());
        LetGo(*runtime);
    }
    CHECK(freed.expired());

    // No room on the thread's queue: the commit leaves the move, and takes it when it is offered again.
    thread = std::make_unique<BusyThread>(scene->host);
    size_t filled = 0;
    while (scene->host.TryEnqueueOnSubmitThread([] {})) ++filled;
    CHECK(filled && offer(resources[Moves]));
    const auto generation = Backed(resources[Moves]).GetBackingGeneration();
    (void)scene->host.CommitRelocations();
    (void)scene->host.CommitRelocations();
    CHECK(!thread->forced.load() && source->results.size() == 1 && source->results[0].skipped);
    thread->open.store(true, std::memory_order_release);
    scene->host.DrainSubmissions("test");
    source->results.clear();
    CHECK(offer(resources[Moves]));
    scene->Seal();
    // The graph is made again between the copy and the switch, and with it the client that copied.
    client.reset();
    scene->host.DestroyGraph();
    CHECK(scene->Run().ran);
    scene->Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped && Backed(resources[Moves]).GetBackingGeneration() != generation);
    client = MakeClient(*scene, runtime);
    Contents after{device, *client, GraphicsSlot(*scene)};
    CHECK(after.Value(*resources[Moves]) == expected[Moves]);

    // The host ends with a copy queued.
    source->results.clear();
    CHECK(offer(resources[Moves]) && offer(resources[MovesTexture]));
    scene->Seal();
    client.reset();
    scene.reset();
    CHECK(source->results.size() == 2 && source->results[0].skipped && source->results[1].skipped);
    source->results.clear();
    LetGo(*runtime);
    return 0;
}

// An upload through the graph's service, by each of its routes, into a buffer that is sealed at once and moved: queued before the
// move's copy or after it, and recorded by a ticket behind the copy. The buffer keeps the upload.
int RunUploadRoutes(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    using org::relocation::Class;
    SourceScope source;
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    Contents contents{device, *client, GraphicsSlot(scene)};
    auto& registry = scene.host.Graph()->GetResourceRegistry();
    auto& uploads = *scene.host.Graph()->GetUploadService();
    enum Route { Data, Batch, DataByHandle, BatchByHandle, kRoutes };
    static constexpr const char* kNames[] = {"UploadData", "UploadDataBatch", "UploadData by handle", "UploadDataBatch by handle"};
    bool right = true;
    for (const bool first : {true, false})
        for (int route = 0; route < kRoutes; ++route) {
            const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, kNames[route]);
            contents.Fill(*buffer, 0x7000);
            registry.RegisterAnonymous(buffer);
            const auto target = route >= DataByHandle
                ? org::runtime::UploadTarget::FromHandle(registry.MakeHandle(org::ResourceIdentifier(std::to_string(buffer->GetGlobalResourceID()))))
                : org::runtime::UploadTarget::FromShared(buffer);
            const uint32_t value = 0x7100u + static_cast<uint32_t>(route);
            const auto upload = [&] {
                const std::array<uint32_t, kCount / 2> half = [&] { std::array<uint32_t, kCount / 2> words{}; words.fill(value); return words; }();
                if (route == Data || route == DataByHandle) {
                    for (const size_t at : {size_t{0}, sizeof(half)}) uploads.UploadData(half.data(), sizeof(half), target, at);
                } else {
                    const std::array<org::runtime::UploadRegion, 2> regions{{{half.data(), sizeof(half), 0}, {half.data(), sizeof(half), sizeof(half)}}};
                    uploads.UploadDataBatch(target, regions);
                }
            };
            if (first) upload();
            Backed(buffer).SetRelocationClass(Class::ReadOnly);
            auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
            CHECK(move);
            source->offers.push_back(std::move(*move));
            scene.Seal();
            if (!first) upload();
            CHECK(scene.Run().Exact());
            scene.Seal();
            CHECK(source->results.size() == 1);
            source->results.clear();
            const auto held = contents.Value(*buffer);
            if (held != value) std::fprintf(stderr, "upload routes: %s, queued %s the move, is lost: %#x, not %#x\n", kNames[route], first ? "before" : "after", held, value);
            right = right && held == value;
        }
    CHECK(right);
    return 0;
}

// A resource takes over the slots of the one it replaces (TakeOverSlots) while a run is queued on a busy submission thread, and then
// while the GPU has not started that run. The slots are written after the run has finished.
int RunBusyTakeover(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(scene)) return line;
    const auto make = [] {
        auto buffer = org::Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, kCount, sizeof(uint32_t), true);
        buffer->Materialize();
        return buffer;
    };
    const auto old = make();
    std::shared_ptr<org::Buffer> next;
    {
        const org::ScopedSlotKeeping keeping(old.get());
        next = make();
    }
    CHECK(next->SharedSlots() && next->SharedSlots()->Count().kept == 2);
    // The GPU waits for `gate` before the run, and the submission thread for `open`.
    rhi::TimelinePtr gate;
    CHECK(device.CreateTimeline(gate, 0, "test.gate") == rhi::Result::Ok);
    auto& registry = scene.host.Graph()->GetQueueRegistry();
    auto graphics = registry.GetQueue(registry.FindGraphicsSlot());
    const rhi::TimelinePoint stall{gate->GetHandle(), 1};
    CHECK(graphics.Submit({}, {.waits = {&stall, 1}}) == rhi::Result::Ok);
    std::atomic<bool> open{false}, submitted{false}, calling{false}, over{false};
    scene.host.EnqueueOnSubmitThread([&] { while (!open.load(std::memory_order_acquire)) std::this_thread::yield(); });
    const uint32_t value = scene.written + 1;
    CHECK(Write(*scene.counter, value));
    scene.host.SubmitEpoch(kHistoryEpoch, {}, {}, {});
    scene.host.EnqueueOnSubmitThread([&] { submitted.store(true, std::memory_order_release); });
    bool beforeThread = false, beforeGpu = false;
    std::thread opener([&] {
        const auto pause = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
        while (!calling.load(std::memory_order_acquire)) std::this_thread::yield();
        pause();
        beforeThread = over.load(std::memory_order_acquire);
        open.store(true, std::memory_order_release);
        while (!submitted.load(std::memory_order_acquire)) std::this_thread::yield();
        pause();
        beforeGpu = over.load(std::memory_order_acquire);
        (void)gate->HostSignal(1);
    });
    org::Resource* const resources[]{next.get()};
    calling.store(true, std::memory_order_release);
    const auto result = org::host::TakeOverSlots(scene.host, resources);
    over.store(true, std::memory_order_release);
    // Read before anything else waits for the GPU.
    const uint32_t read = Read(*scene.readback);
    opener.join();
    CHECK(!beforeThread && !beforeGpu);
    CHECK(result.slots.kept == 2 && result.slots.fresh == 0);
    CHECK(result.blocked && result.submissionMs > 50 && result.gpuMs > 50);
    CHECK(read == scene.written);
    scene.written = value;
    // With nothing queued it returns at once, and the scene goes on.
    CHECK(!org::host::TakeOverSlots(scene.host, resources).blocked);
    scene.Seal();
    CHECK(scene.Run().Exact());
    return 0;
}

// Uploads one value into a whole buffer through the copy-queue uploader's thread.
std::shared_ptr<org::TrackedUploadTicket> Stream(org::runtime::IUploadService& uploads, const std::shared_ptr<org::Buffer>& buffer, uint32_t value) {
    std::array<uint32_t, kCount> words;
    words.fill(value);
    const org::StreamingUploadSegment segment{words.data(), kBytes};
    return uploads.QueueTrackedStreamingUploadSegments({&segment, 1}, kBytes, {buffer, org::WorkerOwnedDestination::Ownership::PooledBackingLease});
}
bool WaitFor(const std::shared_ptr<org::TrackedUploadTicket>& ticket) {
    const org::test::Deadline deadline;
    while (ticket && !deadline.Passed()) {
        (void)ticket->Complete();
        const auto state = ticket->state.load(std::memory_order_acquire);
        if (state == org::TrackedUploadTicketState::Completed) return true;
        if (state == org::TrackedUploadTicketState::Cancelled) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return false;
}

// A move switched while its copy still waits on the graphics queue, which waits for an upload queued later. Uploads on the copy
// queue's thread and reads on the other queues then meet a new memory without its contents. The uploads that come before the moved
// buffer's go ahead, its own lands behind the copy, and the reads see the copy.
int RunOthersDuringCopy(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    using org::relocation::Class;
    SourceScope source;
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    Contents contents{device, *client, GraphicsSlot(scene)};
    auto& registry = scene.host.Graph()->GetQueueRegistry();
    auto& uploads = *scene.host.Graph()->GetUploadService();
    // Once anything streamed, the service knows whether the device gave it a queue.
    CHECK(WaitFor(Stream(uploads, MakeBuffer(rhi::HeapType::DeviceLocal, "during copy, first"), 1)));
    if (!uploads.HasDedicatedStreamingQueue()) {
        std::puts("others during a copy: skipped, the uploader has no queue of its own");
        return 0;
    }
    const auto written = MakeBuffer(rhi::HeapType::DeviceLocal, "during copy, written"), read = MakeBuffer(rhi::HeapType::DeviceLocal, "during copy, read"),
               other = MakeBuffer(rhi::HeapType::DeviceLocal, "during copy, other");
    contents.Fill(*written, 0x9000);
    contents.Fill(*read, 0x9001);
    const auto makeTimeline = [&](const char* name) {
        auto timeline = std::make_shared<rhi::TimelinePtr>();
        ENSURE(device.CreateTimeline(*timeline, 0, name) == rhi::Result::Ok);
        return timeline;
    };
    const auto uploaded = makeTimeline("test.uploaded"), gate = makeTimeline("test.gate");
    auto graphics = registry.GetQueue(registry.FindGraphicsSlot());
    const rhi::TimelinePoint stall{(*uploaded)->GetHandle(), 1};
    CHECK(graphics.Submit({}, {.waits = {&stall, 1}}) == rhi::Result::Ok);
    for (const auto& buffer : {written, read}) {
        Backed(buffer).SetRelocationClass(Class::ReadOnly);
        auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
        CHECK(move);
        source->offers.push_back(std::move(*move));
    }
    scene.Seal();
    scene.host.DrainSubmissions("test");
    scene.Seal();
    CHECK(source->results.size() == 2 && !source->results[0].skipped && !source->results[1].skipped);

    // Reads that no graph and no client knows of: only the queue's own wait puts them behind the copy.
    struct Reader {
        rhi::CommandAllocatorPtr allocator;
        rhi::CommandListPtr list;
        std::shared_ptr<org::Buffer> to;
    };
    std::vector<Reader> readers;
    for (size_t slot = 0; slot < registry.SlotCount(); ++slot) {
        const auto index = static_cast<org::QueueSlotIndex>(static_cast<uint8_t>(slot));
        if (index == registry.FindGraphicsSlot()) continue;
        auto queue = registry.GetQueue(index);
        auto& reader = readers.emplace_back();
        reader.to = MakeBuffer(rhi::HeapType::Readback, "during copy, readback");
        CHECK(device.CreateCommandAllocator(queue, reader.allocator) == rhi::Result::Ok);
        CHECK(device.CreateCommandList(queue.GetKind(), reader.allocator.Get(), reader.list) == rhi::Result::Ok);
        reader.list->CopyBufferRegion(reader.to->GetAPIResource().GetHandle(), 0, read->GetAPIResource().GetHandle(), 0, kBytes);
        reader.list->End();
        const rhi::CommandList lists[]{reader.list.Get()};
        CHECK(queue.Submit({lists, 1}, {}) == rhi::Result::Ok);
    }
    CHECK(!readers.empty());

    // The gate keeps the uploader at its first entry, so it finds the others together.
    const std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t> wait{gate, 1};
    CHECK(uploads.QueueStreamingWait({&wait, 1}));
    const auto first = Stream(uploads, other, 0x9100);
    CHECK(first && uploads.QueueStreamingSignal(uploaded, 1));
    const auto second = Stream(uploads, written, 0x9101);
    CHECK(second && (*gate)->HostSignal(1) == rhi::Result::Ok);
    const bool went = (*uploaded)->HostWait(1, 60000) == rhi::Result::Ok;
    if (!went) {
        std::fprintf(stderr, "others during a copy: the uploader waits for the copy, and the copy for the uploader\n");
        (void)(*uploaded)->HostSignal(1);
    }
    CHECK(WaitFor(first) && WaitFor(second));
    CHECK(device.WaitIdle() == rhi::Result::Ok && went);
    CHECK(contents.Value(*other) == 0x9100);
    const auto held = contents.Value(*written);
    if (held != 0x9101) std::fprintf(stderr, "others during a copy: the upload is lost: %#x\n", held);
    CHECK(held == 0x9101 && contents.Value(*read) == 0x9001);
    for (auto& reader : readers) CHECK(Read(*reader.to) == 0x9001);
    source->results.clear();

    // An upload that comes while a buffer is switched takes neither memory before the switch is over.
    // The uploader lets go of a finished upload's resource when it next has something to do.
    while (written->Held()) CHECK(WaitFor(Stream(uploads, other, 0x9100)));
    CHECK(written->QueueMove() && written->TryBeginRelocation());
    auto next = written->MakeRelocationBacking();
    const auto during = Stream(uploads, written, 0x9102);
    CHECK(during);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool waited = during->state.load(std::memory_order_acquire) != org::TrackedUploadTicketState::Submitted;
    const bool adopted = written->AdoptRelocatedBacking(next, written->GetBackingGeneration());
    written->EndRelocation();
    CHECK(WaitFor(during) && waited && adopted && contents.Value(*written) == 0x9102);
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    return 0;
}

// The memory a move left stays while a ticket from before the switch is still queued, however many boundaries pass: the ticket may
// read it through an index that no list names.
int RunQueuedReader(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(scene)) return line;
    const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, "queued reader");
    Backed(buffer).SetRelocationClass(org::relocation::Class::ReadOnly);
    const std::weak_ptr<const org::BackingVersion> old = Backed(buffer).CaptureBackingVersion();
    auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    scene.Seal();
    scene.host.DrainSubmissions("test");
    BusyThread thread(scene.host);
    ENSURE(Write(*scene.counter, 1));
    scene.host.SubmitEpoch(kHistoryEpoch, {});
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    for (int i = 0; i < 16; ++i) {
        scene.Seal();
        LetGo(*runtime);
        CHECK(!old.expired());
    }
    CHECK(!thread.forced.load());
    thread.open.store(true, std::memory_order_release);
    scene.host.DrainSubmissions("test");
    for (const org::test::Deadline deadline; !old.expired() && !deadline.Passed();) {
        CHECK(device.WaitIdle() == rhi::Result::Ok);
        scene.Seal();
        LetGo(*runtime);
    }
    CHECK(old.expired());
    return 0;
}

// A host whose graphics work only the owner thread may submit: the commit submits the copy itself and switches, though other work
// waits on the submission thread.
int RunOwnerThreadMove(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true, .queuedRelocations = false});
    if (const int line = Warm(scene)) return line;
    auto client = MakeClient(scene, runtime);
    Contents contents{device, *client, GraphicsSlot(scene)};
    const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, "owner thread move");
    contents.Fill(*buffer, 0xA000);
    Backed(buffer).SetRelocationClass(org::relocation::Class::ReadOnly);
    auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
    CHECK(move && move->unwritten);
    source->offers.push_back(std::move(*move));
    const auto generation = Backed(buffer).GetBackingGeneration();
    bool earlierRan = false;
    scene.host.EnqueueOnSubmitThread([&] { earlierRan = true; });
    CHECK(scene.host.CommitRelocations() == 1);
    CHECK(earlierRan && Backed(buffer).GetBackingGeneration() != generation);
    CHECK(contents.Value(*buffer) == 0xA000);
    return 0;
}

// The graphs go while a move's copy is queued, on a host without async epochs: the copy goes through a graph's client.
int RunDestroyedWithMove(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {.submissionThread = true});
    if (const int line = Warm(scene)) return line;
    const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, "destroyed with move");
    Backed(buffer).SetRelocationClass(org::relocation::Class::ReadOnly);
    scene.host.SetAsyncEpochs({});
    BusyThread thread(scene.host);
    auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    (void)scene.host.CommitRelocations();
    std::thread opener([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        thread.open.store(true, std::memory_order_release);
    });
    scene.host.DestroyGraph();
    const bool queued = !thread.open.load() || scene.host.DrainSubmissions("test");
    opener.join();
    CHECK(!queued);
    return 0;
}

// Every boundary moves sealed buffers on a host with a submission thread, while other threads write some of them, through a client and
// through the uploader, and take the handles of others for good. No write is lost, and a handle handed out stays the buffer's.
int RunMovesAgainstThreads(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {.submissionThread = true, .queuedSeals = true});
    if (const int line = Warm(scene)) return line;
    auto& service = org::relocation::GetService();
    struct Stress {
        explicit Stress(uint32_t moves) { org::relocation::GetService().SetStress(moves); }
        ~Stress() { org::relocation::GetService().SetStress(0); }
    } stress{16};
    auto client = MakeClient(scene, runtime);
    Contents contents{device, *client, GraphicsSlot(scene)};
    constexpr size_t kByClient = 12, kWritten = 24, kPinned = 64;
    std::vector<std::shared_ptr<org::Buffer>> written, pinned;
    std::vector<uint32_t> expected;
    for (size_t i = 0; i < kWritten + kPinned; ++i) {
        auto& list = i < kWritten ? written : pinned;
        list.push_back(MakeBuffer(rhi::HeapType::DeviceLocal, "against threads"));
        if (i < kWritten) {
            expected.push_back(0x8000 + static_cast<uint32_t>(i));
            contents.Fill(*written.back(), expected.back());
        }
        Backed(list.back()).SetRelocationClass(org::relocation::Class::ReadOnly);
    }
    const auto moved = service.Journal().Head();
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> writes{0};
    std::thread writer([&] {
        auto own = MakeClient(scene, runtime);
        Contents mine{device, *own, GraphicsSlot(scene)};
        for (uint32_t i = 0; !stop.load(std::memory_order_acquire); ++i) {
            const size_t which = i % kByClient;
            try {
                mine.Fill(*written[which], 0x10000 + i);
                expected[which] = 0x10000 + i;
                writes.fetch_add(1, std::memory_order_relaxed);
            } catch (const org::ExternalClient::ResourceMoving&) {
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });
    std::atomic<uint32_t> streamed{0};
    std::thread streamer([&] {
        auto& uploads = *scene.host.Graph()->GetUploadService();
        for (uint32_t i = 0; !stop.load(std::memory_order_acquire); ++i) {
            const size_t which = kByClient + i % (kWritten - kByClient);
            if (!WaitFor(Stream(uploads, written[which], 0x20000 + i))) return;
            expected[which] = 0x20000 + i;
            streamed.fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::vector<rhi::ResourceHandle> handles(kPinned);
    std::atomic<size_t> handedOut{0};
    std::thread keeper([&] {
        for (size_t i = 0; i < kPinned && !stop.load(std::memory_order_acquire); ++i) {
            handles[i] = Backed(pinned[i]).PinBacking()->allocation.resource.GetHandle();
            handedOut.store(i + 1, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::microseconds(700));
        }
    });
    bool exact = true;
    for (int i = 0; i < 300; ++i) {
        exact = exact && scene.Run().Exact();
        scene.Seal();
    }
    // Until every thread has had its share.
    for (const org::test::Deadline deadline; !deadline.Passed() && (handedOut.load(std::memory_order_acquire) < kPinned || writes.load() < 50
        || streamed.load() < 50 || service.Journal().Head() - moved < 300);) {
        exact = exact && scene.Run().Exact();
        scene.Seal();
    }
    stop.store(true, std::memory_order_release);
    writer.join();
    streamer.join();
    keeper.join();
    for (int i = 0; i < 4; ++i) {
        scene.Seal();
        scene.host.DrainSubmissions("test");
    }
    const auto moves = service.Journal().Head() - moved;
    if (!exact || writes.load() < 50 || streamed.load() < 50 || moves < 300) {
        std::fprintf(stderr, "moves against threads: data %s, %u writes, %u streamed and %llu moves\n", exact ? "exact" : "WRONG",
            unsigned(writes.load()), unsigned(streamed.load()), static_cast<unsigned long long>(moves));
    }
    CHECK(exact && writes.load() >= 50 && streamed.load() >= 50 && moves >= 300);
    for (size_t i = 0; i < kPinned; ++i) {
        const auto now = pinned[i]->GetAPIResource().GetHandle();
        CHECK(now.index == handles[i].index && now.generation == handles[i].generation);
    }
    for (size_t i = 0; i < kWritten; ++i) {
        const auto value = contents.Value(*written[i]);
        if (value != expected[i]) std::fprintf(stderr, "moves against threads: buffer %zu read %#x, expected %#x\n", i, value, expected[i]);
        CHECK(value == expected[i]);
    }
    return 0;
}

// A commit whose queues can be told to fail. Only the commit sees them: the graphs and the copy batch use the host's own.
struct FaultyCommit {
    static inline bool failWait = false, noProgress = false;
    static inline const rhi::QueueVTable* real = nullptr;
    static rhi::Result Submit(rhi::Queue* queue, rhi::Span<rhi::CommandList> lists, const rhi::SubmitDesc& submit) noexcept {
        return failWait ? rhi::Result::Failed : real->submit(queue, lists, submit);
    }
    static rhi::QueueProgress Progress(const rhi::Queue* queue) noexcept { return noProgress ? rhi::QueueProgress{} : real->progress(queue); }
    rhi::QueueVTable table{};
    org::relocation::CommitContext context;

    // failing: the slot whose waits fail. The graphics queue's progress is the one that names the batch.
    explicit FaultyCommit(org::GraphHost& host) {
        auto& graph = *host.Graph();
        const auto& queues = graph.GetQueueRegistry();
        context.client = &graph.GetRelocationClient();
        context.copySlot = static_cast<uint32_t>(org::ToUnderlying(queues.FindGraphicsSlot()));
        for (size_t index = 0; index < queues.SlotCount(); ++index)
            context.queues.push_back(queues.GetQueue(static_cast<org::QueueSlotIndex>(static_cast<uint8_t>(index))));
        auto& last = context.queues.back();
        real = last.vt;
        table = *real;
        table.submit = &Submit;
        last.vt = &table;
        auto& graphics = context.queues[context.copySlot];
        graphicsTable = *graphics.vt;
        graphicsTable.progress = &Progress;
        if (&graphics != &last) graphics.vt = &graphicsTable;
        else table.progress = &Progress;
        context.beforeSubmit = [&host] { return host.DrainSubmissions("test"); };
    }
    ~FaultyCommit() { failWait = noProgress = false; }
    rhi::QueueVTable graphicsTable{};
    size_t operator()() { return org::relocation::GetService().Commit(context); }
};

// Destroys what the GPU is past, wherever it was handed for that.
void LetGo(org::Runtime& runtime) {
    runtime.RetireDetached();
    // Its thread has a low priority: on a busy PC no fixed time is long enough.
    org::runtime::Deleter::Shared()->Drain();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// A host whose queue throws, and then a source that fails once another one gave its moves: the sources hear that nothing moved, and
// nothing stays marked.
int RunFailedQueue(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    struct Failing final : org::relocation::IRelocationSource {
        size_t Poll(std::span<org::relocation::Relocation>) override { throw std::runtime_error("test"); }
    };
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    FaultyCommit commit(scene.host);
    const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, "failed queue");
    Backed(buffer).SetRelocationClass(org::relocation::Class::ReadOnly);
    const auto generation = Backed(buffer).GetBackingGeneration();
    const auto offer = [&] {
        source->results.clear();
        auto move = org::relocation::MakeGraphRelocation(buffer, org::relocation::Source::Owner);
        if (move) source->offers.push_back(std::move(*move));
        return static_cast<bool>(move);
    };
    const auto refused = [&] {
        return source->results.size() == 1 && source->results[0].skipped && Backed(buffer).GetBackingGeneration() == generation && !buffer->Relocating();
    };
    CHECK(offer());
    commit.context.enqueue = [](std::function<void()>) -> bool { throw std::bad_alloc(); };
    CHECK(commit() == 0);
    commit.context.enqueue = {};
    CHECK(commit() == 0 && refused());

    CHECK(offer());
    const auto failing = std::make_shared<Failing>();
    org::relocation::GetService().AddSource(failing);
    bool threw = false;
    try {
        (void)commit();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    org::relocation::GetService().RemoveSource(failing.get());
    CHECK(threw && refused());
    CHECK(offer());
    CHECK(commit() == 1 && Backed(buffer).GetBackingGeneration() != generation);
    return 0;
}

enum class Fault { Wait, Progress };
int RunFailedWait(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, Fault fault) {
    auto& service = org::relocation::GetService();
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    FaultyCommit commit(scene.host);
    const auto fail = [&](bool on) { (fault == Fault::Wait ? FaultyCommit::failWait : FaultyCommit::noProgress) = on; };

    auto sealed = MakeBuffer(rhi::HeapType::DeviceLocal, "sealed");
    Backed(sealed).SetRelocationClass(org::relocation::Class::ReadOnly);
    const auto sealedGeneration = Backed(sealed).GetBackingGeneration();
    const auto sealedVersion = Backed(sealed).CaptureBackingVersion();
    const auto first = scene.history.Current();
    auto relaxed = MakeBuffer(rhi::HeapType::DeviceLocal, "relaxed.a");
    auto relaxedNext = MakeBuffer(rhi::HeapType::DeviceLocal, "relaxed.b");
    const std::weak_ptr<org::Resource> relaxedTarget = relaxedNext;
    uint32_t relaxedAdopted = 0;
    const auto journal = service.Journal().Head();
    {
        auto inPlace = org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Owner);
        CHECK(inPlace);
        source->offers.push_back(std::move(*inPlace));
        const auto second = scene.history.Make("history.b");
        CHECK(Backed(second->resource).PrepareBackingVersion());
        source->offers.push_back(MakeMove(scene.history, second, true));
        org::relocation::Relocation move;
        move.resource = relaxed;
        move.copyTarget = std::move(relaxedNext);
        move.adopt = [&] { ++relaxedAdopted; return true; };
        source->offers.push_back(std::move(move));
        fail(true);
        CHECK(commit() == 0);
        fail(false);
        CHECK(StateOf(second->resource) == org::VersionState::Abandoned);
    }
    // Refused, as if never offered.
    CHECK(source->results.size() == 3);
    for (const auto& result : source->results) CHECK(result.skipped && !result.toGeneration);
    CHECK(relaxedAdopted == 0 && scene.history.Current() == first);
    CHECK(Backed(sealed).GetBackingGeneration() == sealedGeneration && sealedVersion->State() == org::VersionState::Current);
    CHECK(StateOf(first->resource) == org::VersionState::Current);
    CHECK(service.Journal().Head() == journal);
    for (const auto& resource : {std::shared_ptr<org::Resource>(sealed), first->resource, std::shared_ptr<org::Resource>(relaxed)}) CHECK(!resource->Relocating());
    // The batch did run: an upload into a source waits for it, and for nothing once it is done.
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    rhi::TimelinePoint point{};
    for (const auto& resource : {std::shared_ptr<org::Resource>(sealed), first->resource, std::shared_ptr<org::Resource>(relaxed)}) CHECK(!service.MoveInFlight(*resource, point));
    // The destinations go once the GPU is past the batch.
    for (const org::test::Deadline deadline; !relaxedTarget.expired() && !deadline.Passed();) {
        CHECK(scene.Run().ran);
        (void)commit();
        LetGo(*runtime);
    }
    CHECK(relaxedTarget.expired());
    // The sources are where they were, and move when offered again.
    CHECK(scene.Run().Exact());
    auto again = org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Owner);
    CHECK(again);
    source->offers.push_back(std::move(*again));
    CHECK(commit() == 1);
    CHECK(Backed(sealed).GetBackingGeneration() != sealedGeneration && sealedVersion->State() == org::VersionState::Replica);
    return 0;
}

// Refs name a pair's slot, and the pair stays with the memory it was made for. So a moved buffer gets a pair of its own, refs taken
// before the move go on reading the old memory, and the old pair goes with the last holder of the old version.
int RunViewRef(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    FaultyCommit commit(scene.host);
    auto sealed = MakeBuffer(rhi::HeapType::DeviceLocal, "sealed");
    Backed(sealed).SetRelocationClass(org::relocation::Class::ReadOnly);
    auto before = Backed(sealed).CaptureBackingVersion();
    const auto original = before->allocation.resource.GetHandle();
    auto move = org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Owner);
    CHECK(move);
    // Made after the move was prepared, and before it commits.
    const auto ref = before->ViewRef();
    CHECK(ref && device.HasBufferViewRef(original));
    source->offers.push_back(std::move(*move));
    CHECK(commit() == 1);
    auto after = Backed(sealed).CaptureBackingVersion();
    CHECK(after != before && device.HasBufferViewRef(after->allocation.resource.GetHandle()));
    CHECK(after->ViewRef() && after->ViewRef().viewSlot != ref.viewSlot && after->DeviceAddress() != before->DeviceAddress());
    const auto settle = [&] {
        ENSURE(scene.Run().ran);
        (void)commit();
        LetGo(*runtime);
    };
    for (int i = 0; i < 8; ++i) settle();
    CHECK(device.HasBufferViewRef(original) && before->ViewRef() == ref && before->ViewRef(16).byteOffset == ref.byteOffset + 16);
    before.reset();
    // Poisoned memory is kept for a number of commits more.
    for (int i = 0; i < 32 && device.HasBufferViewRef(original); ++i) settle();
    CHECK(!device.HasBufferViewRef(original));
    // It has a pair now, and moves again.
    CHECK(org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Owner));

    // A heap with room for one pair: a move that could not give the buffer a new pair is refused.
    auto heap = org::DescriptorHeapManager::GetInstance().GetCBVSRVUAVHeap();
    struct OnePair {
        std::shared_ptr<org::DescriptorHeap> heap;
        int left = 1;
    } one{heap};
    rhi::BufferViewRefSlotSource source1{};
    source1.user = &one;
    source1.allocatePair = [](void* user) noexcept -> uint32_t {
        auto& pairs = *static_cast<OnePair*>(user);
        return pairs.left-- > 0 ? pairs.heap->AllocateDescriptorPair() : 0;
    };
    source1.releasePair = [](void* user, uint32_t first) noexcept { static_cast<OnePair*>(user)->heap->ReleaseDescriptorPair(first); };
    CHECK(device.SetBufferViewRefSlots(heap->GetHeap().GetHandle(), source1) == rhi::Result::Ok);
    const auto line = [&]() -> int {
        const auto held = after->ViewRef();
        CHECK(held);
        auto another = org::relocation::MakeGraphRelocation(sealed, org::relocation::Source::Owner);
        CHECK(another);
        source->offers.push_back(std::move(*another));
        CHECK(commit() == 0 && source->results.size() == 1 && source->results[0].skipped);
        CHECK(Backed(sealed).CaptureBackingVersion() == after && after->State() == org::VersionState::Current && after->ViewRef() == held);
        return 0;
    }();
    heap->ServeBufferViewRefs(device);
    if (line) return line;
    CHECK(scene.Run().Exact());
    return 0;
}

// A move another API made: its contents are in the new storage already, and the old storage is only lent. A commit that cannot
// install its wait keeps both and tries again, before it asks the sources for more.
int RunForeignFailedWait(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool replaced) {
    auto& service = org::relocation::GetService();
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    FaultyCommit commit(scene.host);
    const auto make = [&](const char* name) {
        rhi::ResourcePtr resource;
        const auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kBytes, rhi::HeapType::DeviceLocal, {}, name);
        ENSURE(device.CreateCommittedResource(desc, resource) == rhi::Result::Ok);
        return resource;
    };
    rhi::TimelinePtr timeline;
    CHECK(device.CreateTimeline(timeline, 0, "foreign") == rhi::Result::Ok);
    CHECK(device.GetQueue(rhi::QueueKind::Graphics).Signal({timeline->GetHandle(), 2}) == rhi::Result::Ok);
    auto imported = org::ExternalBufferResource::CreateShared(make("foreign.a"), kBytes);
    const auto handle = [&] { return imported->GetAPIResource().GetHandle().index; };
    const auto original = handle();
    const auto offer = [&](const char* name, uint64_t value, std::shared_ptr<const void> storage) {
        org::relocation::Relocation move;
        move.resource = imported;
        move.source = org::relocation::Source::External;
        move.next = make(name);
        move.ready = {timeline.Get(), value};
        move.retired = std::move(storage);
        const auto next = move.next->GetHandle().index;
        source->offers.push_back(std::move(move));
        return next;
    };
    auto storage = std::make_shared<int>(1);
    const std::weak_ptr<int> lent = storage;
    auto next = offer("foreign.b", 1, std::move(storage));
    const auto journal = service.Journal().Head();
    FaultyCommit::failWait = true;
    CHECK(commit() == 0);
    CHECK(source->results.size() == 1 && source->results[0].skipped);
    CHECK(handle() == original && service.Journal().Head() == journal && !imported->Relocating());
    std::weak_ptr<int> lentLater;
    for (int i = 0; i < 5; ++i) {
        // Still failing, and a newer move of the same resource arrives: it takes the place of the one that waits.
        if (replaced && i == 2) {
            auto later = std::make_shared<int>(2);
            lentLater = later;
            next = offer("foreign.c", 2, std::move(later));
        }
        CHECK(commit() == 0);
        CHECK(scene.Run().Exact());
        LetGo(*runtime);
        CHECK(!lent.expired() && handle() == original);
    }
    // An upload may hold the import when the wait goes in at last. The move cannot be called off, so it waits for that too.
    FaultyCommit::failWait = false;
    {
        org::relocation::Hold hold(imported, org::relocation::HoldReason::Upload);
        CHECK(commit() == 0);
        CHECK(!lent.expired() && handle() == original);
    }
    CHECK(commit() == 1);
    CHECK(handle() == next && service.Journal().Head() == journal + 1);
    for (const org::test::Deadline deadline; !(lent.expired() && lentLater.expired()) && !deadline.Passed();) {
        CHECK(scene.Run().ran);
        (void)commit();
        LetGo(*runtime);
    }
    CHECK(lent.expired() && lentLater.expired());
    CHECK(commit() == 0);
    return 0;
}

// A backing that another thread moves while a capture is under way.
class MovingBacking final : public org::BackedResource {
public:
    bool IsMaterialized() const override { return true; }
    uint64_t GetBackingGeneration() const override {
        const auto generation = m_generation.load();
        if (std::this_thread::get_id() == m_capturing && m_move) {
            m_move = false;
            m_mover = std::thread([this] {
                std::scoped_lock lock(m_mutex);
                const auto from = m_generation.fetch_add(1);
                const_cast<MovingBacking*>(this)->MoveBackingVersion(from);
                m_moved = true;
            });
            // Time to go wrong: where a capture is right, the move waits for it, and this runs out.
            for (int i = 0; i < 200 && !m_moved; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return generation;
    }
    void EnsureVirtualDescriptorSlotsAllocated() override {}
    org::BackingAllocationSnapshot CaptureBackingAllocation(bool) override {
        std::scoped_lock lock(m_mutex);
        const auto generation = m_generation.load();
        return {1, generation, rhi::Resource(rhi::ResourceHandle(static_cast<uint32_t>(generation), 1), true), std::make_shared<int>(0), kBytes};
    }
    std::recursive_mutex* BackingMutex() noexcept override { return &m_mutex; }
    void MoveDuringNextCapture() {
        m_capturing = std::this_thread::get_id();
        m_move = true;
    }
    void Join() { if (m_mover.joinable()) m_mover.join(); }
    ~MovingBacking() override { Join(); }
private:
    mutable std::recursive_mutex m_mutex;
    mutable std::atomic<uint64_t> m_generation{1};
    mutable std::atomic<bool> m_moved{false};
    mutable std::thread m_mover;
    mutable bool m_move = false;
    std::thread::id m_capturing;
};

// A move that lands inside a capture: the capture names one backing or the other, and no backing has two versions. A second one
// would stay current for whoever holds the first when the backing moves on.
int RunCaptureRace() {
    MovingBacking backing;
    backing.MoveDuringNextCapture();
    const auto during = backing.CaptureBackingVersion();
    backing.Join();
    const auto after = backing.CaptureBackingVersion();
    CHECK(during && after && after->allocation.generation == 2);
    CHECK(during == after || during->allocation.generation != after->allocation.generation);
    CHECK((during == after) == !during->MovedAway() && !after->MovedAway());
    return 0;
}

// The views and slots belong to the version: whoever pins it, and nothing else, keeps its slots from being given to another view.
int RunVersionSlots(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    org::TextureDescription description{};
    description.contentLifetime = rhi::ContentLifetime::Persistent;
    description.imageDimensions = {{4, 4, 0, 0}};
    description.format = rhi::Format::R8G8B8A8_UNorm;
    description.channels = 4;
    description.hasSRV = true;
    description.srvFormat = description.format;
    auto texture = org::PixelBuffer::CreateShared(description);
    texture->SetName("version.views");
    Backed(texture).SetRelocationClass(org::relocation::Class::ReadOnly);
    auto pinned = Backed(texture).CaptureBackingVersion();
    const std::weak_ptr<const org::BackingVersion> gone = pinned;
    const auto slot = texture->GetSRVInfo(0).slot.index;
    const std::weak_ptr<const void> slots = texture->CaptureDescriptorOwnership();
    auto move = org::relocation::MakeGraphRelocation(texture, org::relocation::Source::Owner);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped && texture->GetSRVInfo(0).slot.index != slot);
    source->results.clear();
    // Enough frames for everything the move left to be let go.
    const auto settle = [&] {
        for (int i = 0; i < 8; ++i) {
            ENSURE(scene.Run().ran);
            scene.Seal();
            LetGo(*runtime);
        }
    };
    settle();
    CHECK(!slots.expired());
    pinned.reset();
    settle();
    CHECK(slots.expired() && gone.expired());
    return 0;
}

// Acceleration structure storage never moves: its content is not copyable as bytes, and other GPU data holds addresses into it.
int RunAccelerationStructureStorage() {
    const auto buffer = MakeBuffer(rhi::HeapType::DeviceLocal, "storage.plain");
    auto reason = org::relocation::IgnoreReason::Count;
    CHECK(org::relocation::KindMayMove(*buffer, &reason) && reason == org::relocation::IgnoreReason::Count);
    buffer->SetAccelerationStructureStorage(true);
    CHECK(!org::relocation::KindMayMove(*buffer, &reason) && reason == org::relocation::IgnoreReason::Unsupported);
    // Another backing of the same resource, as a resize makes it.
    CHECK(buffer->UnmaterializedLike()->IsAccelerationStructureStorage());
    return 0;
}

// An import is captured like any other resource: the memory, the views and their owners come from one version, which a move leaves
// behind as a replica and whoever captured it keeps alive.
int RunImportVersion(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    const auto make = [&](const char* name) {
        rhi::ResourcePtr resource;
        const auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kBytes, rhi::HeapType::DeviceLocal, {}, name);
        ENSURE(device.CreateCommittedResource(desc, resource) == rhi::Result::Ok);
        return resource;
    };
    auto imported = org::ExternalBufferResource::CreateShared(make("import.a"), kBytes);
    const auto before = org::PublicationBindingBundle::Capture(*imported);
    CHECK(before && before->backingVersion && before->backingVersion->State() == org::VersionState::Current);
    CHECK(org::PublicationBindingBundle::Capture(*imported)->allocationOwner == before->allocationOwner);
    org::relocation::Relocation move;
    move.resource = imported;
    move.source = org::relocation::Source::External;
    move.next = make("import.b");
    source->offers.push_back(std::move(move));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    CHECK(before->backingVersion->State() == org::VersionState::Replica && before->backingVersion->MaySubmit());
    const auto after = org::PublicationBindingBundle::Capture(*imported);
    CHECK(after && after->backingVersion != before->backingVersion && after->backingVersion->State() == org::VersionState::Current);
    CHECK(after->allocationOwner != before->allocationOwner && after->backingGeneration != before->backingGeneration);

    // A re-version: another import takes its place. Nobody held a version of either, so nothing but the resources themselves can say
    // which one was left behind.
    auto left = org::ExternalBufferResource::CreateShared(make("import.c"), kBytes);
    auto taken = org::ExternalBufferResource::CreateShared(make("import.d"), kBytes);
    org::relocation::Relocation again;
    again.resource = left;
    again.copyTarget = taken;
    again.adopt = [] { return true; };
    source->offers.push_back(std::move(again));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped);
    const auto leftVersion = left->CaptureBackingVersion(), takenVersion = taken->CaptureBackingVersion();
    CHECK(leftVersion->State() == org::VersionState::Replica && leftVersion->MaySubmit());
    CHECK(takenVersion->State() == org::VersionState::Current && takenVersion->Compatibility() == leftVersion->Compatibility());
    // An import's version can't stay private: nobody but its users holds it.
    CHECK(!taken->PrepareBackingVersion());
    return 0;
}

// The storage another API lends with a move stays lent while work may still read it. A recording of the old memory runs on as a replica
// for as long as its owner keeps it, so the version it pins holds the storage, and the last holder of the version gives it back.
int RunLentStorage(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {});
    if (const int line = Warm(scene)) return line;
    const auto make = [&](const char* name) {
        rhi::ResourcePtr resource;
        const auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kBytes, rhi::HeapType::DeviceLocal, {}, name);
        ENSURE(device.CreateCommittedResource(desc, resource) == rhi::Result::Ok);
        return resource;
    };
    const auto settle = [&] {
        for (int i = 0; i < 8; ++i) {
            ENSURE(scene.Run().ran);
            scene.Seal();
            LetGo(*runtime);
        }
    };
    auto imported = org::ExternalBufferResource::CreateShared(make("lent.a"), kBytes);
    std::vector<std::weak_ptr<int>> lent;
    const auto offer = [&](const char* name) {
        auto storage = std::make_shared<int>(0);
        lent.push_back(storage);
        org::relocation::Relocation move;
        move.resource = imported;
        move.source = org::relocation::Source::External;
        move.next = make(name);
        move.retired = std::move(storage);
        source->offers.push_back(std::move(move));
        scene.Seal();
        const bool moved = source->results.size() == 1 && !source->results[0].skipped;
        source->results.clear();
        return moved;
    };
    auto pinned = imported->CaptureBackingVersion();
    CHECK(offer("lent.b"));
    CHECK(offer("lent.c"));
    settle();
    CHECK(pinned->MaySubmit() && !lent[0].expired());
    // Nobody captured the one between, so nothing keeps it longer than the GPU does.
    CHECK(lent[1].expired());
    pinned.reset();
    settle();
    CHECK(lent[0].expired());
    return 0;
}

// Every committed move is in the journal, a re-version with the resource that took the place. An entry only tells: a relaxed one leaves
// every check that passed alone, and only a move in place makes the holders of indices look again.
int RunJournal(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    auto& service = org::relocation::GetService();
    const auto& journal = service.Journal();
    SourceScope source;
    Scene scene(device, runtime, {.revisions = true});
    const auto recording = scene.Record(scene.history.Current());
    CHECK(recording);
    if (const int line = Warm(scene, recording)) return line;
    auto cursor = journal.Head(), inPlace = journal.Head();
    const auto serial = org::BackingVersion::StrictSerial();
    const auto reversion = [&](const std::shared_ptr<org::Buffer>& from, const std::shared_ptr<org::Buffer>& to, bool strict) {
        org::relocation::Relocation move;
        move.resource = from;
        move.copyTarget = to;
        move.strict = strict;
        move.adopt = [] { return true; };
        source->offers.push_back(std::move(move));
        scene.Seal();
        return source->results.size() == 1 && !source->results[0].skipped;
    };
    const auto next = [&] {
        std::vector<org::relocation::JournalEntry> entries;
        ENSURE(journal.Read(cursor, entries));
        return entries;
    };
    const auto a = MakeBuffer(rhi::HeapType::DeviceLocal, "window.a"), b = MakeBuffer(rhi::HeapType::DeviceLocal, "window.b");
    const auto c = MakeBuffer(rhi::HeapType::DeviceLocal, "window.c");
    const auto before = Backed(a).CaptureBackingVersion();
    CHECK(reversion(a, b, false));
    auto entries = next();
    CHECK(entries.size() == 1 && entries[0].resourceID == a->GetGlobalResourceID() && entries[0].replacementID == b->GetGlobalResourceID());
    CHECK(entries[0].fromCompatibility && entries[0].fromCompatibility == entries[0].toCompatibility);
    CHECK(entries[0].oldAddress && entries[0].newAddress && entries[0].oldAddress != entries[0].newAddress);
    CHECK(before->State() == org::VersionState::Replica && org::BackingVersion::StrictSerial() == serial);
    CHECK(!journal.MovedInPlace(inPlace) && inPlace == cursor);
    CHECK(scene.host.EpochRecordingBackingsCurrent(*recording, 0) && scene.Run(recording).Exact());

    CHECK(Backed(c).PrepareBackingVersion());
    CHECK(reversion(b, c, true));
    entries = next();
    CHECK(entries.size() == 1 && entries[0].resourceID == b->GetGlobalResourceID() && entries[0].replacementID == c->GetGlobalResourceID());
    CHECK(entries[0].toCompatibility == entries[0].fromCompatibility + 1 && org::BackingVersion::StrictSerial() != serial);
    CHECK(!journal.MovedInPlace(inPlace) && scene.Run(recording).Exact());

    Backed(c).SetRelocationClass(org::relocation::Class::ReadOnly);
    auto move = org::relocation::MakeGraphRelocation(c, org::relocation::Source::Owner);
    CHECK(move);
    source->offers.push_back(std::move(*move));
    scene.Seal();
    entries = next();
    CHECK(entries.size() == 1 && entries[0].resourceID == c->GetGlobalResourceID() && !entries[0].replacementID);
    CHECK(entries[0].fromGeneration != entries[0].toGeneration && entries[0].fromCompatibility == entries[0].toCompatibility);
    CHECK(journal.MovedInPlace(inPlace) && journal.InPlaceHead() == cursor);

    // A reader further behind than the journal keeps entries is told so, and gets the ones that are left.
    org::relocation::RelocationJournal few(4);
    for (uint64_t i = 1; i <= 6; ++i) few.Append({.resourceID = i, .replacementID = i == 5 ? uint64_t{0} : i});
    uint64_t late = 1, recent = 2;
    std::vector<org::relocation::JournalEntry> left, kept;
    CHECK(!few.Read(late, left) && left.size() == 4 && left.front().resourceID == 3 && late == 6);
    CHECK(few.Read(recent, kept) && kept.size() == 4 && kept.back().resourceID == 6 && few.InPlaceHead() == 5);
    return 0;
}

// Two resources that trade places: the history, and one the epoch doesn't use. A hold on either keeps both where they are, and adopting
// the set refuses what was recorded for the old place. Nothing is copied, so the first run after it reads memory nobody wrote.
int RunMoveSet(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, const Scene::Options& options) {
    auto& service = org::relocation::GetService();
    Scene scene(device, runtime, options);
    const auto other = History::Create(options.texture);
    const auto first = scene.history.Current(), otherFirst = other.Current();
    const auto second = scene.history.Make("history.b"), otherSecond = other.Make("other.b");
    CHECK(Backed(otherFirst->resource).CaptureBackingVersion() && Backed(second->resource).PrepareBackingVersion());
    std::shared_ptr<const org::GraphHost::EpochRecording> old, fresh;
    if (options.revisions) {
        old = scene.Record(first);
        fresh = scene.Record(second);
        CHECK(old && fresh);
    }
    if (const int line = Warm(scene, old)) return line;
    if (!options.revisions) CHECK(scene.TicketPrepared());
    (void)scene.host.TakeAsyncStats();
    auto cursor = service.Journal().Head();
    auto serial = org::BackingVersion::StrictSerial();
    int asked = 0;
    bool agree = false;
    org::relocation::DiscardMoves set{.members = {{first->resource, second->resource}, {otherFirst->resource, otherSecond->resource}},
        .adopt = [&] {
            ++asked;
            if (!agree) return false;
            scene.history.Adopt(second);
            other.Adopt(otherSecond);
            return true;
        }};
    const auto untouched = [&] {
        return service.Journal().Head() == cursor && org::BackingVersion::StrictSerial() == serial && scene.history.Current() == first
            && other.Current() == otherFirst && StateOf(first->resource) == org::VersionState::Current
            && StateOf(otherFirst->resource) == org::VersionState::Current && StateOf(second->resource) == org::VersionState::Prepared;
    };
    // The second member has no prepared destination yet.
    CHECK(service.AdoptSet(set) == org::relocation::IgnoreReason::Unsupported && untouched());
    CHECK(Backed(otherSecond->resource).PrepareBackingVersion());
    serial = org::BackingVersion::StrictSerial();  // preparing moves it too
    for (const auto& held : {first->resource, otherFirst->resource}) {
        const org::relocation::Hold hold(held, org::relocation::HoldReason::Upload);
        CHECK(service.AdoptSet(set) == org::relocation::IgnoreReason::Held && asked == 0 && untouched());
    }
    auto twice = set;
    twice.members.push_back(set.members.front());
    CHECK(service.AdoptSet(twice) == org::relocation::IgnoreReason::Unsupported && asked == 0 && untouched());
    CHECK(service.AdoptSet(set) == org::relocation::IgnoreReason::Stale && asked == 1 && untouched());
    CHECK(StateOf(otherSecond->resource) == org::VersionState::Prepared);
    CHECK(scene.Run(old).Exact());
    scene.Seal();
    CHECK(scene.Run(old).Exact());

    if (!options.revisions) CHECK(scene.TicketPrepared());
    agree = true;
    CHECK(!service.AdoptSet(set));
    for (const auto& gone : {first, otherFirst}) CHECK(StateOf(gone->resource) == org::VersionState::Revoked);
    for (const auto& taken : {second, otherSecond}) CHECK(StateOf(taken->resource) == org::VersionState::Current);
    std::vector<org::relocation::JournalEntry> entries;
    CHECK(service.Journal().Read(cursor, entries) && entries.size() == 2 && entries[0].set && entries[0].set == entries[1].set);
    for (size_t i = 0; i < 2; ++i)
        CHECK(entries[i].resourceID == set.members[i].from->GetGlobalResourceID() && entries[i].replacementID == set.members[i].to->GetGlobalResourceID()
            && entries[i].toCompatibility == entries[i].fromCompatibility + 1);
    if (options.revisions) CHECK(!scene.Run(old).ran);
    CHECK(scene.Run(fresh).ran);
    for (int i = 0; i < 8; ++i) {
        scene.Seal();
        CHECK(scene.Run(fresh).Exact());
    }
    if (!options.revisions) CHECK(scene.host.TakeAsyncStats().stale >= 1);
    // Members that were revoked have no place to leave.
    CHECK(service.AdoptSet(set) == org::relocation::IgnoreReason::Unsupported);
    return 0;
}

// An epoch that stops running holds the memory its recordings bound: the kept ones, and the ticket prepared ahead for a run that does
// not come. Memory that a move or a newer version left behind must go without another run of the epoch.
enum class Left { Replaced, InPlace, Adopted };  // by a move to a new resource, a move in place, or a version of other contents
int RunDormant(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, bool revisions, Left left) {
    SourceScope source;
    // The epoch that falls asleep is the one that only reads the history, or the revision-driven one.
    Scene scene(device, runtime, {.revisions = revisions, .reuse = true, .touch = Touch::CopyOnGraphics});
    auto first = scene.history.Current();
    const std::weak_ptr<const org::BackingVersion> old = Backed(first->resource).CaptureBackingVersion();
    std::shared_ptr<const org::GraphHost::EpochRecording> recording, fresh;
    if (revisions) {
        recording = scene.Record(first);
        CHECK(recording);
    }
    for (int i = 0; i < 6; ++i) {
        CHECK(scene.Run(recording).ran);
        scene.RunTouch();
        scene.Seal();
    }
    if (left == Left::Adopted) {
        scene.history.Adopt(scene.history.Make("history.b"));
    } else if (left == Left::InPlace) {
        Backed(first->resource).SetRelocationClass(org::relocation::Class::ReadOnly);
        auto move = org::relocation::MakeGraphRelocation(first->resource, org::relocation::Source::Owner);
        CHECK(move);
        source->offers.push_back(std::move(*move));
    } else {
        source->offers.push_back(MakeMove(scene.history, scene.history.Make("history.b"), false));
    }
    first.reset();
    scene.Seal();
    CHECK(left == Left::Adopted || (source->results.size() == 1 && !source->results[0].skipped));
    source->results.clear();
    if (revisions) {
        fresh = scene.Record(scene.history.Current());
        CHECK(fresh);
        recording.reset();
    }
    for (const org::test::Deadline deadline; !old.expired() && !deadline.Passed();) {
        if (revisions) scene.RunTouch();
        else CHECK(scene.Run().ran);
        scene.Seal();
        LetGo(*runtime);
    }
    if (!old.expired()) std::fprintf(stderr, "dormant: the left backing has %ld holders\n", old.use_count());
    CHECK(old.expired());
    // It wakes up on the new memory.
    scene.RunTouch();
    if (revisions) CHECK(scene.Run(fresh).ran);
    scene.Seal();
    // Sealed contents may stay readable where they were, so after a move in place a run prepared before it goes on with the old memory.
    // Nothing writes sealed contents in an application. The epoch here does, so its last write may be in the memory the move left.
    if (left == Left::InPlace) {
        CHECK(scene.Run(fresh).ran);
        scene.Seal();
    }
    CHECK(scene.Run(fresh).Exact());
    return 0;
}

// A versioned slot takes a version of other contents between two frames, with no word to the host: a frame revision adopted it, or a
// texture joined the slot. The ticket prepared ahead and every kept recording bound the old one. None of them may run.
int RunNewVersion(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, const Scene::Options& options) {
    Scene scene(device, runtime, options);
    const auto first = scene.history.Current();
    if (const int line = Warm(scene)) return line;
    const uint32_t left = scene.written;
    CHECK(scene.TicketPrepared());
    (void)scene.host.TakeAsyncStats();
    const auto second = scene.history.Make("history.b");
    scene.history.Adopt(second);
    CHECK(scene.Run().ran);  // reads memory nobody wrote
    for (int i = 0; i < 6; ++i) {
        scene.Seal();
        CHECK(scene.Run().Exact());
    }
    CHECK(scene.host.TakeAsyncStats().stale >= 1);
    // What those runs wrote went to the new memory, and the old one holds what it was left with.
    const uint32_t wrote = scene.written;
    scene.history.Adopt(first);
    scene.written = left;
    const auto back = scene.Run();
    if (!back.Exact()) std::fprintf(stderr, "new version: the old memory holds %#x, it was left with %#x\n", back.read, left);
    CHECK(back.Exact());
    scene.history.Adopt(second);
    scene.written = wrote;
    CHECK(scene.Run().Exact());
    // Versions of slots the epoch doesn't use cost it nothing.
    const auto other = History::Create(options.texture);
    scene.Seal();
    CHECK(scene.Run().Exact());
    CHECK(scene.TicketPrepared());
    (void)scene.host.TakeAsyncStats();
    for (int i = 0; i < 4; ++i) {
        other.Adopt(other.Make("other"));
        CHECK(scene.Run().Exact());
        scene.Seal();
    }
    CHECK(scene.host.TakeAsyncStats().stale == 0);
    return 0;
}

// A frame revision adopts a version whose recordings it made. Its own epoch takes them, and the live epoch beside it, whose ticket was
// prepared for the old version, follows without being told.
int RunVersionBesideRevision(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    Scene scene(device, runtime, {.texture = true, .revisions = true, .touch = Touch::CopyOnGraphics});
    auto first = scene.history.Current();
    auto old = scene.Record(first);
    CHECK(old);
    for (int i = 0; i < 4; ++i) {
        CHECK(scene.Run(old).ran);
        scene.RunTouch();
        scene.Seal();
    }
    const auto second = scene.history.Make("history.b");
    const auto fresh = scene.Record(second);
    CHECK(fresh);
    CHECK(scene.TicketPrepared(kTouchEpoch));
    (void)scene.host.TakeAsyncStats();
    const std::weak_ptr<const org::ResourceVersion> gone = first;
    scene.history.Adopt(second);
    old.reset();
    first.reset();
    CHECK(scene.Run(fresh).ran);
    scene.RunTouch();
    CHECK(scene.host.TakeAsyncStats().stale == 1);
    for (int i = 0; i < 12; ++i) {
        scene.Seal();
        CHECK(scene.Run(fresh).Exact());
        scene.RunTouch();
        LetGo(*runtime);
    }
    CHECK(gone.expired());
    return 0;
}

// A pool hands a backing out again after a move left it behind for good, or was called off: it is an ordinary backing again, and
// recordings of what it held before stay refused.
int RunRenewed(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
    SourceScope source;
    Scene scene(device, runtime, {.revisions = true});
    const auto first = scene.history.Current(), second = scene.history.Make("history.b");
    CHECK(Backed(second->resource).PrepareBackingVersion());
    const auto old = scene.Record(first), fresh = scene.Record(second);
    CHECK(old && fresh);
    if (const int line = Warm(scene, old)) return line;
    const auto revoked = Backed(first->resource).CaptureBackingVersion();
    source->offers.push_back(MakeMove(scene.history, second, true));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped && revoked->State() == org::VersionState::Revoked);
    Backed(first->resource).RenewBackingVersion();
    const auto again = Backed(first->resource).CaptureBackingVersion();
    CHECK(again != revoked && again->State() == org::VersionState::Current && again->allocation.generation == revoked->allocation.generation);
    CHECK(revoked->State() == org::VersionState::Revoked && !scene.Run(old).ran && scene.Run(fresh).Exact());
    // Nothing happened to it since, so it stays as it is.
    Backed(first->resource).RenewBackingVersion();
    CHECK(Backed(first->resource).CaptureBackingVersion() == again);

    // It serves as the destination of the next move, which is called off, and of the one after.
    const auto spare = MakeBuffer(rhi::HeapType::DeviceLocal, "pooled");
    CHECK(Backed(spare).PrepareBackingVersion());
    const auto abandoned = Backed(spare).CaptureBackingVersion();
    CHECK(abandoned->Advance(org::VersionState::Abandoned));
    Backed(spare).RenewBackingVersion();
    CHECK(StateOf(spare) == org::VersionState::Current && abandoned->State() == org::VersionState::Abandoned);
    // Only the buffer itself holds the version just captured, so the buffer may still become a private destination.
    CHECK(Backed(spare).PrepareBackingVersion() && StateOf(spare) == org::VersionState::Prepared);
    const auto third = scene.history.buffer->Make(spare);
    const auto last = scene.Record(third);
    CHECK(last);
    source->offers.push_back(MakeMove(scene.history, third, true));
    scene.Seal();
    CHECK(source->results.size() == 1 && !source->results[0].skipped && !scene.Run(fresh).ran);
    for (int i = 0; i < 4; ++i) {
        CHECK(scene.Run(last).Exact());
        scene.Seal();
    }
    return 0;
}

int TestStates() {
    using State = org::VersionState;
    const auto made = [](State state) { return std::make_unique<org::BackingVersion>(org::BackingAllocationSnapshot{}, state); };
    const auto serial = org::BackingVersion::StrictSerial();
    auto replica = made(State::Current);
    CHECK(replica->MaySubmit() && !replica->MovedAway());
    CHECK(!replica->Advance(State::Abandoned) && !replica->Advance(State::Prepared));
    CHECK(replica->Advance(State::Replica) && replica->MaySubmit() && replica->MovedAway());
    CHECK(org::BackingVersion::StrictSerial() == serial);
    // Only a strict move revokes, and then every version of the generation.
    CHECK(!replica->Advance(State::Revoked) && !replica->Advance(State::Current) && !replica->Advance(State::Replica) && replica->MaySubmit());
    auto published = made(State::Prepared);
    CHECK(!published->MaySubmit() && !published->MovedAway() && !published->Advance(State::Replica) && !published->Advance(State::Revoked));
    CHECK(published->Advance(State::Current) && published->MaySubmit() && org::BackingVersion::StrictSerial() == serial);
    auto abandoned = made(State::Prepared);
    CHECK(abandoned->Advance(State::Abandoned) && !abandoned->MaySubmit() && org::BackingVersion::StrictSerial() == serial + 1);
    CHECK(!abandoned->Advance(State::Current));
    return 0;
}
} // namespace

// trace: null for a backend that cannot show its barriers. Runs every scenario, and returns the line of the first one that failed.
int TestRelocation(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime, std::function<void()> traceBegin,
    std::function<int(rhi::Resource, rhi::Resource, const char*)> traceCheck) {
    int failed = 0;
    const auto* only = std::getenv("ORG_TEST_SCENARIO");  // runs the scenarios whose name has this in it
    const auto run = [&](const std::string& name, const std::function<int()>& scenario) {
        if (only && name.find(only) == std::string::npos) return;
        const int line = scenario();
        std::printf("relocation: %-60s %s\n", name.c_str(), line ? "FAILED" : "ok");
        std::fflush(stdout);
        if (line && !failed) failed = line;
    };
    run("version states", TestStates);
    run("a move inside a capture", RunCaptureRace);
    run("a pinned version keeps its slots", [&] { return RunVersionSlots(device, runtime); });
    run("an import's version", [&] { return RunImportVersion(device, runtime); });
    run("acceleration structure storage stays", [&] { return RunAccelerationStructureStorage(); });
    for (const bool texture : {false, true}) {
        const std::string kind = texture ? " (texture)" : " (buffer)";
        run("lost write, revision recording" + kind, [&] { return RunLostWrite(device, runtime, {.texture = texture, .revisions = true}); });
        run("lost write, live ticket" + kind, [&] { return RunLostWrite(device, runtime, {.texture = texture}); });
        run("lost write, kept live recording" + kind, [&] { return RunLostWrite(device, runtime, {.texture = texture, .reuse = true}); });
        run("private destination, postponed" + kind, [&] { return RunPrivateDestination(device, runtime, texture, false); });
        run("private destination, cancelled" + kind, [&] { return RunPrivateDestination(device, runtime, texture, true); });
        const BarrierTrace trace{traceBegin, traceCheck};
        for (const auto touch : {Touch::None, Touch::CopyOnGraphics, Touch::ShaderOnCompute, Touch::CopyOnCopy})
            run("entry states, touch " + std::to_string(static_cast<int>(touch)) + kind,
                [&] { return RunEntryStates(device, runtime, texture, touch, texture && traceCheck ? &trace : nullptr); });
    }
    run("a resource pinned after its move was prepared", [&] { return RunLatePin(device, runtime); });
    run("work outside the graphs, a boundary before its submission", [&] { return RunOutsideWork(device, runtime, false); });
    run("work outside the graphs, dropped", [&] { return RunOutsideWork(device, runtime, true); });
    run("work outside the graphs, recorded during a move", [&] { return RunLateOutsideWork(device, runtime); });
    run("bytes staged before a boundary", [&] { return RunStagedUpload(device, runtime); });
    run("a report names a sleeping live epoch", [&] {
        bool gone = true;
        int line = 0;
        for (int i = 0; i < 20 && gone; ++i) line = RunReportDormant(device, runtime, false, gone);
        return line;
    });
    run("a report names a sleeping revision's recordings", [&] {
        bool gone = false;
        return RunReportDormant(device, runtime, true, gone);
    });
    run("a report of a game's blocks, and what it foretold", [&] { return RunReportWorkload(device, runtime); });
    run("the mover empties blocks of every pool", [&] { return RunEveryPool(device, runtime); });
    run("the mover empties the sealed textures' blocks", [&] { return RunStaticTextures(device, runtime); });
    run("lost write, submission thread", [&] { return RunLostWrite(device, runtime, {.revisions = true, .submissionThread = true}); });
    run("lost write, live ticket, submission thread", [&] { return RunLostWrite(device, runtime, {.submissionThread = true}); });
    run("moves queued on a busy submission thread", [&] { return RunQueuedMoves(device, runtime); });
    run("an upload by each route, sealed and moved", [&] { return RunUploadRoutes(device, runtime); });
    run("uploads and reads during a move's copy", [&] { return RunOthersDuringCopy(device, runtime); });
    run("slots taken over behind a busy submission thread and GPU", [&] { return RunBusyTakeover(device, runtime); });
    run("a queued ticket keeps the memory a move left", [&] { return RunQueuedReader(device, runtime); });
    run("moves submitted by the owner thread", [&] { return RunOwnerThreadMove(device, runtime); });
    run("the graphs go with a move queued", [&] { return RunDestroyedWithMove(device, runtime); });
    run("moves against writes and handles of other threads", [&] { return RunMovesAgainstThreads(device, runtime); });
    run("replica keeps running", [&] { return RunReplica(device, runtime); });
    run("a strict move ends a chain of new resources", [&] { return RunChain(device, runtime, false); });
    run("a strict move ends a chain of moves in place", [&] { return RunChain(device, runtime, true); });
    run("a version keeps the storage another API lent", [&] { return RunLentStorage(device, runtime); });
    for (const bool texture : {false, true}) {
        const std::string kind = texture ? " (texture)" : " (buffer)";
        run("a set of moves, revision recording" + kind, [&] { return RunMoveSet(device, runtime, {.texture = texture, .revisions = true}); });
        run("a set of moves, live ticket" + kind, [&] { return RunMoveSet(device, runtime, {.texture = texture}); });
        run("a set of moves, kept live recording" + kind, [&] { return RunMoveSet(device, runtime, {.texture = texture, .reuse = true}); });
    }
    run("every move is in the journal", [&] { return RunJournal(device, runtime); });
    for (const bool revisions : {false, true})
        for (const auto left : {Left::Replaced, Left::InPlace, Left::Adopted})
            run(std::string("a dormant ") + (revisions ? "revision-driven" : "live") + " epoch lets go"
                    + (left == Left::InPlace ? " (in place)" : left == Left::Adopted ? " (a new version)" : ""),
                [&] { return RunDormant(device, runtime, revisions, left); });
    for (const bool texture : {false, true})
        for (const bool reuse : {false, true})
            run(std::string("a live epoch follows a new version") + (reuse ? ", kept recordings" : "") + (texture ? " (texture)" : " (buffer)"),
                [&] { return RunNewVersion(device, runtime, {.texture = texture, .reuse = reuse}); });
    run("a live epoch follows a new version, submission thread", [&] { return RunNewVersion(device, runtime, {.submissionThread = true}); });
    run("a live epoch follows a new version (texture), beside a revision", [&] { return RunVersionBesideRevision(device, runtime); });
    run("a reused backing is renewed", [&] { return RunRenewed(device, runtime); });
    run("a moved buffer gets a pair of its own", [&] { return RunViewRef(device, runtime); });
    run("failed wait", [&] { return RunFailedWait(device, runtime, Fault::Wait); });
    run("failed wait, no graphics progress", [&] { return RunFailedWait(device, runtime, Fault::Progress); });
    run("a move that can't be queued, and a source that fails", [&] { return RunFailedQueue(device, runtime); });
    run("failed wait, foreign move", [&] { return RunForeignFailedWait(device, runtime, false); });
    run("failed wait, foreign move replaced by a newer one", [&] { return RunForeignFailedWait(device, runtime, true); });
    return failed;
}
