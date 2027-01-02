#include "OpenRenderGraph/Runtime.h"
#include "OpenRenderGraph/GraphInstance.h"
#include "TestSupport.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include <Render/RenderGraph/RenderGraph.h>
#include <Render/PassExecutionContext.h>
#include <memory>
#include <cstdio>
#include <atomic>
#include <cstring>
#include <thread>
#include <future>
#include <chrono>
#include "Render/BindingTable.h"
#include "TestTaskService.h"


namespace {
struct RetirementChain {
    std::shared_ptr<RetirementChain> next;
    std::shared_ptr<int> destroyed;
    std::shared_ptr<int> payload;
    ~RetirementChain() {
        ++*destroyed;
        if (next) org::DescriptorHeapManager::GetInstance().RetireExecutionLease(std::move(next));
    }
};
}

int TestBindingOwnership(rhi::Device device);

int TestCompletionWake(rhi::Device device) {
    std::unique_ptr<rhi::CompletionWait> waiter;
    CHECK(device.CreateCompletionWait(waiter) == rhi::Result::Ok && waiter);
    // Wake before arming must not be lost, including when there are no GPU points.
    for (int iteration = 0; iteration < 100; ++iteration) {
        const auto observed = waiter->WakeVersion();
        auto future = std::async(std::launch::async, [&] { return waiter->Wait({}, observed); });
        CHECK(waiter->Notify() == rhi::Result::Ok);
        if (future.wait_for(std::chrono::seconds(60)) != std::future_status::ready) std::abort();
        CHECK(future.get() == rhi::Result::Ok);
    }
    rhi::TimelinePtr first, second;
    CHECK(device.CreateTimeline(first, 0, "Completion wait first") == rhi::Result::Ok);
    CHECK(device.CreateTimeline(second, 0, "Completion wait second") == rhi::Result::Ok);
    const rhi::TimelinePoint points[]{{first->GetHandle(), 1}, {second->GetHandle(), 1}};
    const auto observed = waiter->WakeVersion();
    auto future = std::async(std::launch::async, [&] { return waiter->Wait({points, 2}, observed); });
    auto queue = device.GetQueue(rhi::QueueKind::Graphics);
    CHECK(queue.Signal(points[1]) == rhi::Result::Ok);
    if (future.wait_for(std::chrono::seconds(60)) != std::future_status::ready) std::abort();
    CHECK(future.get() == rhi::Result::Ok);
    CHECK(first->GetCompletedValue() == 0); // Wait-any, not wait-all.
    CHECK(queue.Signal(points[0]) == rhi::Result::Ok);
    CHECK(first->HostWait(1, 60000) == rhi::Result::Ok);
    waiter.reset(); // Wait object precedes timelines in destruction order.
    return 0;
}


int TestFrameRetirement(rhi::Device device, rhi::Backend backend) {
    // A caller's runtime outlives this test, so its descriptor heaps are made again after the Cleanup checks below.
    const bool borrowed = org::Runtime::Current() != nullptr;
    CHECK(TestCompletionWake(device) == 0);
    CHECK(TestBindingOwnership(device) == 0);
    {
        // The caller's runtime, or one of its own for this check.
        const auto runtime = org::Runtime::Current() ? org::Runtime::Current()->shared_from_this()
            : org::Runtime::Create({.device = device, .backend = backend, .tasks = std::make_shared<org::test::TestTaskService>(2)});
        auto instance = org::GraphInstance::Adopt(runtime, std::make_unique<org::RenderGraph>(runtime));
        auto& graph = *instance->Graph();
        graph.StopFrameProduction();
        graph.StopFrameProduction();
        org::UpdateExecutionContext update{};
        // A stopped graph refuses its preparation, so no execution of it can exist.
        bool rejectedUpdate = false;
        try { (void)instance->Prepare(update); } catch (const std::logic_error&) { rejectedUpdate = true; }
        CHECK(rejectedUpdate);

        auto& retirement = org::DescriptorHeapManager::GetInstance();
        retirement.Initialize();
        const auto ownedSlot = retirement.AllocateDescriptorSlot(rhi::DescriptorHeapType::CbvSrvUav, true);
        auto cpuLease = retirement.GetCBVSRVUAVHeap()->CaptureDescriptorLease(ownedSlot.index);
        auto ownedView = std::make_shared<int>(17);
        std::weak_ptr<int> ownedViewWeak = ownedView;
        retirement.RetireDescriptorSlotWithOwner(ownedSlot, std::move(ownedView));
        CHECK(device.WaitIdle() == rhi::Result::Ok);
        retirement.ProcessDeferredReleases(0);
        CHECK(!ownedViewWeak.expired()); // GPU completion alone cannot release a CPU-retained owner.
        cpuLease.reset();
        CHECK(ownedViewWeak.expired());
        // The service's range: consecutive slots of the shader-visible heap, each retired on its own.
        const auto range = retirement.AllocateDescriptorRange(rhi::DescriptorHeapType::CbvSrvUav, true, 3);
        CHECK(range.size() == 3);
        for (uint32_t i = 0; i < range.size(); ++i)
            CHECK(range[i].heap.index == ownedSlot.heap.index && range[i].index == range[0].index + i);
        for (const auto& slot : range) retirement.RetireDescriptorSlot(slot);
        CHECK(device.WaitIdle() == rhi::Result::Ok);
        retirement.DrainDeferredReleasesAfterDeviceIdle();
    }
    auto& retirement = org::DescriptorHeapManager::GetInstance();
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    retirement.DrainDeferredReleasesAfterDeviceIdle();
    rhi::TimelinePtr required, unrelated;
    CHECK(device.CreateTimeline(required, 0, "Required frame retirement") == rhi::Result::Ok);
    CHECK(device.CreateTimeline(unrelated, 0, "Unrelated frame retirement") == rhi::Result::Ok);
    auto owner = std::make_shared<int>(42);
    std::weak_ptr<int> weak = owner;
    retirement.RetireExecutionLease(std::move(owner), {{required.Get(), 7}});
    auto queue = device.GetQueue(rhi::QueueKind::Graphics);
    CHECK(queue.Signal({unrelated.Get().GetHandle(), 99}) == rhi::Result::Ok);
    CHECK(unrelated.Get().HostWait(99, 60000) == rhi::Result::Ok);
    retirement.ProcessDeferredReleases(0);
    CHECK(!weak.expired() && retirement.GetDeferredReleaseStats().blockedReleaseCount == 1);
    CHECK(queue.Signal({required.Get().GetHandle(), 7}) == rhi::Result::Ok);
    CHECK(required.Get().HostWait(7, 60000) == rhi::Result::Ok);
    retirement.ProcessDeferredReleases(0);
    CHECK(weak.expired() && retirement.GetDeferredReleaseStats().releaseCount == 0);

    {
        auto heap = std::make_shared<org::DescriptorHeap>(device,
            rhi::DescriptorHeapType::CbvSrvUav, 1, true, "Final lease callback");
        const auto index = heap->AllocateDescriptor();
        // A lease can disappear while the slot stays allocated, then be
        // reacquired by a successor. The later lease must prevent recycling.
        auto lease = heap->CaptureDescriptorLease(index);
        lease.reset();
        lease = heap->CaptureDescriptorLease(index);
        auto otherConsumer = heap->CaptureDescriptorLease(index);
        auto backing = std::make_shared<int>(123);
        std::weak_ptr<int> backingWeak = backing;
        heap->ReleaseDescriptor(index, std::move(backing));
        lease.reset();
        CHECK(!backingWeak.expired());
        bool full = false;
        try { (void)heap->AllocateDescriptor(); } catch (const std::runtime_error&) { full = true; }
        CHECK(full);
        otherConsumer.reset();
        CHECK(backingWeak.expired()); // Callback ran before any allocation or polling.
        CHECK(heap->AllocateDescriptor() == index);
        heap->ReleaseDescriptor(index);
    }

    {
        auto heap = std::make_shared<org::DescriptorHeap>(device,
            rhi::DescriptorHeapType::CbvSrvUav, 1, true, "Retained bindless slot");
        const auto slot = heap->AllocateDescriptor();
        auto queuedFrame = heap->CaptureDescriptorLease(slot);
        retirement.RetireDescriptorSlots({{heap, slot}});
        retirement.ProcessDeferredReleases(0);
        auto unavailable = [&] {
            try { (void)heap->AllocateDescriptor(); }
            catch (const std::runtime_error&) { return true; }
            return false;
        };
        CHECK(unavailable()); // No frame submission fence exists yet.
        retirement.RetireExecutionLease(std::move(queuedFrame), {{required.Get(), 9}});
        CHECK(queue.Signal({unrelated.Get().GetHandle(), 101}) == rhi::Result::Ok);
        CHECK(unrelated.Get().HostWait(101, 60000) == rhi::Result::Ok);
        retirement.ProcessDeferredReleases(0);
        CHECK(unavailable());
        CHECK(queue.Signal({required.Get().GetHandle(), 9}) == rhi::Result::Ok);
        CHECK(required.Get().HostWait(9, 60000) == rhi::Result::Ok);
        retirement.ProcessDeferredReleases(0);
        CHECK(heap->AllocateDescriptor() == slot);
        heap->ReleaseDescriptor(slot);
    }

    {
        // Each freed slot wakes one waiter, the oldest first, and nobody waits while a slot is free. Slot 0 is reserved.
        auto heap = std::make_shared<org::DescriptorHeap>(device,
            rhi::DescriptorHeapType::CbvSrvUav, 3, true, "Freed slot wakes");
        std::vector<int> woken;
        const auto wait = [&](int id) { return heap->WakeWhenFreed([&woken, id] { woken.push_back(id); }); };
        const auto first = heap->AllocateDescriptor();
        CHECK(!wait(0));
        const auto second = heap->AllocateDescriptor();
        bool full = false;
        try { (void)heap->AllocateDescriptor(); } catch (const org::DescriptorHeapFull&) { full = true; }
        CHECK(full);
        CHECK(wait(1) && wait(2) && wait(3));
        CHECK(woken.empty());
        heap->ReleaseDescriptor(first);
        CHECK(woken == std::vector<int>{ 1 });
        CHECK(!wait(4));
        // A slot that a lease still holds is freed with the lease.
        auto lease = heap->CaptureDescriptorLease(second);
        heap->ReleaseDescriptor(second);
        CHECK(woken.size() == 1);
        lease.reset();
        CHECK((woken == std::vector<int>{ 1, 2 }));
        // The waiter may take the slot at once.
        const auto third = heap->AllocateDescriptor();
        const auto fourth = heap->AllocateDescriptor();
        uint32_t taken = 0;
        CHECK(heap->WakeWhenFreed([&] { taken = heap->AllocateDescriptor(); }));
        heap->ReleaseDescriptor(third);
        CHECK(woken.back() == 3 && !taken);
        CHECK(heap->AllocateDescriptor() == third);
        heap->ReleaseDescriptor(fourth);
        CHECK(taken == fourth);
    }

    {
        // A range takes fresh consecutive slots from the tail, never the free list. Slot 0 of a shader-visible
        // resource heap is reserved, so the first slot handed out is 1.
        auto heap = std::make_shared<org::DescriptorHeap>(device,
            rhi::DescriptorHeapType::CbvSrvUav, 8, true, "Descriptor range");
        const auto loose = heap->AllocateDescriptor();
        CHECK(loose == 1);
        heap->ReleaseDescriptor(loose);
        const auto first = heap->AllocateDescriptorRange(4);
        CHECK(first == 2); // Not the freed slot 1.
        bool tooLarge = false;
        try { (void)heap->AllocateDescriptorRange(3); } catch (const std::runtime_error&) { tooLarge = true; }
        CHECK(tooLarge); // Only slots 6 and 7 are left in the tail; the free slot does not count.
        bool empty = false;
        try { (void)heap->AllocateDescriptorRange(0); } catch (const std::invalid_argument&) { empty = true; }
        CHECK(empty);
        // Each slot of the range is released on its own and returns to the free list.
        for (uint32_t i = 0; i < 4; ++i) heap->ReleaseDescriptor(first + i);
        bool twice = false;
        try { heap->ReleaseDescriptor(first); } catch (const std::logic_error&) { twice = true; }
        CHECK(twice);
        CHECK(heap->AllocateDescriptor() == loose);
        CHECK(heap->AllocateDescriptor() == first);
        CHECK(heap->AllocateDescriptorRange(2) == 6);
    }

    // Owners may release further owners, which in turn retire descriptors or
    // backings. Cleanup must drain all waves while its arenas are still alive.
    auto destroyed = std::make_shared<int>(0);
    auto payload = std::make_shared<int>(9);
    weak = payload;
    std::shared_ptr<RetirementChain> chain;
    for (int i = 0; i < 5; ++i) {
        auto link = std::make_shared<RetirementChain>();
        link->next = std::move(chain); link->destroyed = destroyed; link->payload = payload;
        chain = std::move(link);
    }
    payload.reset();
    retirement.RetireExecutionLease(std::move(chain));
    CHECK(device.WaitIdle() == rhi::Result::Ok);
    retirement.Cleanup();
    CHECK(*destroyed == 5 && weak.expired());
    CHECK(retirement.GetDeferredReleaseStats().releaseCount == 0);
    retirement.Cleanup(); // Shutdown is idempotent.
    CHECK(retirement.GetDeferredReleaseStats().releaseCount == 0);
    if (borrowed) retirement.Initialize();
    return 0;
}
