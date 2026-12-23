#include "OpenRenderGraph/ExternalClient.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/RenderGraph/GraphCompiler.h"
#include "Render/RenderGraph/PersistentGraph.h"
#include "Resources/Buffers/Buffer.h"
#include "TestSupport.h"

#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>

// Two external client submissions on different queues, ordered through the runtime's ledgers:
// 1. a copy into a buffer on the graphics queue,
// 2. a copy out of that buffer on the copy queue. It must wait for the first copy, then reads back its data.
int TestExternalClient(rhi::Device device) {
    auto* runtime = org::Runtime::Current();
    CHECK(runtime);
    constexpr uint64_t kBytes = 256;
    auto source = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Upload, kBytes);
    auto target = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, kBytes);
    auto readback = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Readback, kBytes);
    {
        auto allocation = source->CaptureBackingAllocation();
        CHECK(allocation);
        void* mapped = nullptr;
        allocation.resource.Map(&mapped, 0, kBytes);
        CHECK(mapped);
        std::memset(mapped, 0x5a, kBytes);
        allocation.resource.Unmap(0, kBytes);
    }
    org::ExternalClient client({.runtime = runtime->shared_from_this(),
        .queues = {{device.GetQueue(rhi::QueueKind::Graphics), rhi::QueueKind::Graphics},
                   {device.GetQueue(rhi::QueueKind::Compute), rhi::QueueKind::Compute},
                   {device.GetQueue(rhi::QueueKind::Copy), rhi::QueueKind::Copy}},
        .name = "test.external"});
    const org::ResourceState copyDest{rhi::ResourceAccessType::CopyDest, rhi::ResourceLayout::CopyDest, rhi::ResourceSyncState::Copy};
    const org::ResourceState copySource{rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, rhi::ResourceSyncState::Copy};

    const std::array<org::ExternalClient::Access, 1> upload{{{target.get(), {}, copyDest}}};
    const auto uploaded = client.Submit(0, upload, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(target->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
    });
    CHECK(uploaded.value == 1);
    const std::array<org::ExternalClient::Access, 2> download{{{target.get(), {}, copySource}, {readback.get(), {}, copyDest}}};
    const auto downloaded = client.Submit(2, download, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(readback->GetAPIResource().GetHandle(), 0, target->GetAPIResource().GetHandle(), 0, kBytes);
    });
    CHECK(downloaded.value == 1);
    CHECK(rhi::Timeline(downloaded.timeline).HostWait(downloaded.value) == rhi::Result::Ok);
    {
        void* mapped = nullptr;
        readback->GetAPIResource().Map(&mapped, 0, kBytes);
        CHECK(mapped);
        const auto* bytes = static_cast<const uint8_t*>(mapped);
        bool same = true;
        for (uint64_t i = 0; i < kBytes; ++i) same = same && bytes[i] == 0x5a;
        readback->GetAPIResource().Unmap(0, 0);
        CHECK(same);
    }
    // The same upload again: it reuses the earlier publication (or at least its schedule), so nothing compiles.
    const auto missesBefore = runtime->Schedules()->GetStats().misses;
    const auto again = client.Submit(0, upload, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(target->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
    });
    CHECK(again.value == 2);
    CHECK(runtime->Schedules()->GetStats().misses == missesBefore);
    // The same resource listed twice, ahead of another one: the repeated access shares one slot.
    const std::array<org::ExternalClient::Access, 3> repeated{{{target.get(), {}, copyDest}, {target.get(), {}, copyDest},
        {readback.get(), {}, copyDest}}};
    const auto both = client.Submit(0, repeated, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(target->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
        list.CopyBufferRegion(readback->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
    });
    CHECK(both.value == 3);
    // A move: a batch that takes both buffers exclusively on the graphics queue, after the copy queue's read of the first one, and
    // builds no publication. The copy queue then reads the new buffer, which waits for the batch.
    auto moved = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, kBytes);
    (void)client.Submit(2, download, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(readback->GetAPIResource().GetHandle(), 0, target->GetAPIResource().GetHandle(), 0, kBytes);
    });
    const std::array<org::ExternalClient::Access, 2> move{{{target.get(), {}, copySource, true}, {moved.get(), {}, copyDest, true}}};
    const auto missesBeforeMove = runtime->Schedules()->GetStats().misses;
    org::ExternalClient::SetExclusiveCheck(true);
    const auto movedAt = client.SubmitExclusive(0, move, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(moved->GetAPIResource().GetHandle(), 0, target->GetAPIResource().GetHandle(), 0, kBytes);
        const auto full = rhi::FullMemoryBarrier();
        rhi::BarrierBatch barriers{};
        barriers.globals = {&full, 1u};
        list.Barriers(barriers);
    });
    org::ExternalClient::SetExclusiveCheck(false);
    CHECK(movedAt.value == 4);
    CHECK(org::ExternalClient::ExclusiveCheckMisses() == 0);
    CHECK(runtime->Schedules()->GetStats().misses == missesBeforeMove);
    {
        auto allocation = readback->CaptureBackingAllocation();
        void* mapped = nullptr;
        CHECK(rhi::Timeline(movedAt.timeline).HostWait(movedAt.value) == rhi::Result::Ok);
        allocation.resource.Map(&mapped, 0, kBytes);
        CHECK(mapped);
        std::memset(mapped, 0, kBytes);
        allocation.resource.Unmap(0, kBytes);
    }
    const std::array<org::ExternalClient::Access, 2> read{{{moved.get(), {}, copySource}, {readback.get(), {}, copyDest}}};
    const auto readAt = client.Submit(2, read, [&](rhi::CommandList& list) {
        list.CopyBufferRegion(readback->GetAPIResource().GetHandle(), 0, moved->GetAPIResource().GetHandle(), 0, kBytes);
    });
    CHECK(rhi::Timeline(readAt.timeline).HostWait(readAt.value) == rhi::Result::Ok);
    {
        void* mapped = nullptr;
        readback->GetAPIResource().Map(&mapped, 0, kBytes);
        CHECK(mapped);
        CHECK(static_cast<const uint8_t*>(mapped)[0] == 0x5a && static_cast<const uint8_t*>(mapped)[kBytes - 1] == 0x5a);
        readback->GetAPIResource().Unmap(0, 0);
    }
    client.Retire();
    // Buffers that live for one submission each, graph-style and exclusive: the ledgers keep nothing of those that went.
    {
        auto& sequencer = *runtime->Sequencer();
        const auto tracked = [&] {
            std::lock_guard lock(sequencer.mutex);
            return sequencer.states.BackingCount();
        };
        const auto before = tracked();
        size_t peak = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            auto brief = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, kBytes);
            const std::array<org::ExternalClient::Access, 1> write{{{brief.get(), {}, copyDest, true}}};
            const auto copy = [&](rhi::CommandList& list) {
                list.CopyBufferRegion(brief->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
            };
            const auto lease = brief->CaptureBackingAllocation();
            const auto done = i % 2 ? client.SubmitExclusive(0, write, copy, lease.lease) : client.Submit(0, write, copy, {}, lease.lease, {}, false);
            CHECK(rhi::Timeline(done.timeline).HostWait(done.value) == rhi::Result::Ok);
            brief.reset();
            client.Retire();
            runtime->Retire();
            peak = (std::max)(peak, tracked());
        }
        CHECK(peak <= before + 8);
    }
    // A signal no queue can signal is refused before the work is submitted: no value is used up, and the next submission gets the
    // one after the last.
    {
        const auto last = client.Submit(0, upload, {});
        const std::array<rhi::TimelinePoint, 1> invalid{{{rhi::Timeline(last.timeline).GetHandle(), 0}}};
        bool refused = false;
        try {
            (void)client.Submit(0, upload, {}, invalid);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        CHECK(refused);
        const auto next = client.Submit(0, upload, {});
        CHECK(next.value == last.value + 1);
        CHECK(rhi::Timeline(next.timeline).HostWait(next.value) == rhi::Result::Ok);
    }
    // A client that goes takes its timelines with it, those of queued submissions too. A point a caller still holds is then
    // answered as reached, without reading the destroyed timeline.
    {
        struct Router final : org::ExternalSubmitRouter {
            bool MustQueue() const override { return true; }
            bool Queue(std::function<void()> submit) override { submit(); return true; }
            bool OnThread() const override { return false; }
        };
        org::ExternalClient::Signal queued{};
        {
            org::ExternalClient brief({.runtime = runtime->shared_from_this(),
                .queues = {{device.GetQueue(rhi::QueueKind::Graphics), rhi::QueueKind::Graphics}},
                .name = "test.external.queued",
                .router = std::make_shared<Router>()});
            queued = brief.Submit(0, upload, [&](rhi::CommandList& list) {
                list.CopyBufferRegion(target->GetAPIResource().GetHandle(), 0, source->GetAPIResource().GetHandle(), 0, kBytes);
            });
            CHECK(queued.value == 1 && queued.failed && !runtime->TimelineDestroyed(queued.timeline));
        }
        CHECK(!queued.failed->load());
        CHECK(runtime->TimelineDestroyed(queued.timeline));
        CHECK(runtime->Reached({queued.timeline, queued.value}));
    }
    return 0;
}
