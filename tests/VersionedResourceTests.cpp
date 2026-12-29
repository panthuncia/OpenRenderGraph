// Versioned resources without a graph: the adoption observer, and the descriptor slots a new version gets.
//
// The slot tests cover the driver workaround (DriverWorkarounds.h): a version of another size takes the descriptor slots of the one it
// replaces, and only on the one driver that needs it.
//
// The observer sees every Publish and Adopt (and Grow*, which adopt), and no PublishLate, whose versions are late-bound by
// design. A host counts adoptions outside its frame boundary with it.

#include "OpenRenderGraph/DriverWorkarounds.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/PublicationBindingBundle.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/Buffers/VersionedBuffer.h"
#include "Resources/KeptSlots.h"
#include "Resources/PixelBuffer.h"
#include "Resources/VersionedTexture.h"
#include "TestSupport.h"

#include <rhi.h>
#include <rhi_interop_dx12.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <set>
#include <vector>
#include "TestTaskService.h"

namespace {
constexpr uint32_t kCount = 64;
constexpr uint64_t kBytes = kCount * sizeof(uint32_t);

std::atomic<uint32_t> g_observedAdoptions{0};
std::atomic<uint64_t> g_observedNumber{0};

void CountAdoption(const org::VersionedResource&, const org::ResourceVersion& version) noexcept {
    g_observedAdoptions.fetch_add(1);
    g_observedNumber.store(version.number);
}

int TestAdoptionObserver() {
    const auto makeBuffer = [] { return org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Upload, kBytes); };
    org::TextureDescription description{};
    description.contentLifetime = rhi::ContentLifetime::Transient;
    description.imageDimensions = {{kCount, 1, 0, 0}};
    description.format = rhi::Format::R32_UInt;
    description.channels = 1;
    org::VersionedResource::SetAdoptionObserver(&CountAdoption);
    // Create publishes its first version.
    auto buffer = org::VersionedBuffer::Create(makeBuffer());
    CHECK(g_observedAdoptions.load() == 1);
    // A pending version is not adopted until its owner adopts it.
    const auto pending = buffer->Make(makeBuffer());
    CHECK(g_observedAdoptions.load() == 1);
    buffer->Adopt(pending);
    CHECK(g_observedAdoptions.load() == 2);
    CHECK(g_observedNumber.load() == pending->number);
    buffer->GrowBytes(kBytes * 2);
    CHECK(g_observedAdoptions.load() == 3);
    auto texture = org::VersionedTexture::Create(org::PixelBuffer::CreateShared(description));
    const auto next = texture->Publish(org::PixelBuffer::CreateShared(description));
    CHECK(g_observedAdoptions.load() == 5);
    CHECK(g_observedNumber.load() == next->number);
    // Late-bound versions are never reported.
    auto late = org::VersionedBuffer::CreateLateBound(makeBuffer());
    // The planner goes by the late backing's handle, so it stays where it is for as long as the version is used.
    auto lateBacking = makeBuffer();
    auto lateVersion = late->PublishLate(lateBacking);
    CHECK(lateVersion != nullptr && lateBacking->Holds(org::relocation::HoldReason::NativeHandle) == 1);
    CHECK(late->PublishLate(makeBuffer()) != nullptr);
    CHECK(lateBacking->Held());
    lateVersion.reset();
    CHECK(!lateBacking->Held());
    CHECK(g_observedAdoptions.load() == 5);
    // Without an observer nothing is reported.
    org::VersionedResource::SetAdoptionObserver(nullptr);
    buffer->Publish(makeBuffer());
    CHECK(g_observedAdoptions.load() == 5);
    return 0;
}

// Only NVIDIA's D3D12 driver gets the workaround, and the switch turns it off there too.
constexpr uint32_t kAmd = 0x1002, kIntel = 0x8086, kMicrosoft = 0x1414;
static_assert(org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::D3D12, org::runtime::kNvidiaVendorId, false));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::D3D12, org::runtime::kNvidiaVendorId, true));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::Vulkan, org::runtime::kNvidiaVendorId, false));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::D3D12, kAmd, false));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::D3D12, kIntel, false));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::D3D12, kMicrosoft, false));
static_assert(!org::runtime::KeepsSlotsAcrossSizeChange(rhi::Backend::Vulkan, kAmd, false));

// Which moves to a new frame placement keep their slots: the ones that a size change causes, and no other.
constexpr bool TestSizeChangeMoves() {
    org::runtime::SizeChangeMoves moves;
    // In play, without a size change: passes come and go, and some placements only continue the one before.
    for (const bool continues : { false, true, false }) {
        if (moves.Follows(continues)) return false;
        moves.PlacementAdopted(continues);
    }
    // The first placement after a size change, whatever made it, also after two changes in a row. Then those that only continue it.
    moves.SizeAdopted();
    moves.SizeAdopted();
    if (!moves.Follows(false) || !moves.Follows(true)) return false;
    moves.PlacementAdopted(false);
    if (moves.Follows(false) || !moves.Follows(true)) return false;
    moves.PlacementAdopted(true);
    if (moves.Follows(false) || !moves.Follows(true)) return false;
    // A placement for another reason ends it: what continues that one is not the size change's.
    moves.PlacementAdopted(false);
    return !moves.Follows(false) && !moves.Follows(true);
}
static_assert(TestSizeChangeMoves());

std::shared_ptr<org::PixelBuffer> MakeTexture(uint32_t size, uint32_t mips = 1, uint32_t slices = 1) {
    org::TextureDescription description{};
    description.contentLifetime = rhi::ContentLifetime::Transient;
    for (uint32_t slice = 0; slice < slices; ++slice)
        for (uint32_t mip = 0; mip < mips; ++mip) description.imageDimensions.push_back({ size >> mip, size >> mip, 0, 0 });
    description.format = rhi::Format::R32_Float;
    description.channels = 1;
    description.hasSRV = description.hasUAV = true;
    description.isArray = slices > 1;
    description.arraySize = slices;
    return org::PixelBuffer::CreateShared(description);
}

std::shared_ptr<org::Buffer> MakeStructuredBuffer() {
    auto buffer = org::Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, kCount, sizeof(uint32_t), true);
    buffer->Materialize();
    return buffer;
}

// The same with the slots of `replaced`, as a host makes it for a size change.
std::shared_ptr<org::PixelBuffer> MakeKept(org::Resource& replaced, uint32_t size, uint32_t mips = 1, uint32_t slices = 1) {
    const org::ScopedSlotKeeping keeping(&replaced);
    return MakeTexture(size, mips, slices);
}

using Views = std::vector<org::BindlessResourceViews::View>;

// The views in the shader-visible heap.
Views ShaderViews(org::Resource& resource) {
    Views views;
    for (const auto& view : org::PublicationBindingBundle::Capture(resource)->views->views)
        if (view.kind == org::BindlessViewKind::ShaderResource || view.kind == org::BindlessViewKind::UnorderedAccess ||
            view.kind == org::BindlessViewKind::ConstantBuffer) views.push_back(view);
    return views;
}

std::set<uint32_t> Slots(const Views& views) {
    std::set<uint32_t> slots;
    for (const auto& view : views) slots.insert(view.descriptor.index);
    return slots;
}

// How many views of `views` have the slot that the same view has in `other`.
size_t SameSlots(const Views& views, const Views& other) {
    size_t same = 0;
    for (const auto& view : views)
        for (const auto& before : other)
            same += view.kind == before.kind && view.variant == before.variant && view.mip == before.mip && view.slice == before.slice &&
                view.descriptor.index == before.descriptor.index;
    return same;
}

bool Overlap(const std::set<uint32_t>& a, const std::set<uint32_t>& b) {
    for (const auto slot : a)
        if (b.contains(slot)) return true;
    return false;
}

// Every other driver: a new size gets slots of its own, written at once. WARP is a D3D12 device of another vendor.
int TestNewSlotsWithoutTheWorkaround(const org::Runtime& runtime) {
    CHECK(!runtime.KeepsSlotsAcrossSizeChange());
    const auto first = MakeTexture(64), second = MakeTexture(32);
    CHECK(!first->SharedSlots() && !second->SharedSlots());
    CHECK(!Overlap(Slots(ShaderViews(*first)), Slots(ShaderViews(*second))));
    // A host passes null when the workaround is off.
    {
        const org::ScopedSlotKeeping none(nullptr);
        CHECK(org::ScopedSlotKeeping::Current() == nullptr);
        const auto third = MakeTexture(16);
        CHECK(!third->SharedSlots() && !Overlap(Slots(ShaderViews(*first)), Slots(ShaderViews(*third))));
        CHECK(org::WriteKeptSlots(*third).kept == 0);
    }
    auto buffer = org::VersionedBuffer::Create(MakeStructuredBuffer());
    const auto madeFor = std::make_shared<const int>(7);
    const auto next = buffer->MakeStructured(kCount * 2, false, madeFor);
    CHECK(!next->buffer->SharedSlots() && !Overlap(Slots(ShaderViews(*buffer->Get())), Slots(ShaderViews(*next->buffer))));
    // What its maker keeps with it becomes readable at the adoption.
    CHECK(!buffer->Current()->owner);
    buffer->Adopt(next);
    CHECK(buffer->Current()->owner == madeFor);
    return 0;
}

int TestKeptSlots() {
    // Every view of the same shape keeps its slot: mips, slices, and the view of the whole array.
    auto first = MakeTexture(64, 3, 2);
    const auto before = ShaderViews(*first);
    auto second = MakeKept(*first, 32, 3, 2);
    CHECK(org::ScopedSlotKeeping::Current() == nullptr);
    const auto after = ShaderViews(*second);
    CHECK(before.size() > 12 && after.size() == before.size() && SameSlots(after, before) == before.size());
    CHECK(second->SharedSlots() && second->SharedSlots()->Count().kept == before.size() && second->SharedSlots()->Count().fresh == 0);
    const auto count = org::WriteKeptSlots(*second);
    CHECK(count.kept == before.size() && count.fresh == 0);
    // The slots are free only once both have let go of them.
    const auto slots = Slots(before);
    first.reset();
    CHECK(!Overlap(slots, Slots(ShaderViews(*MakeTexture(64, 3, 2)))));
    return 0;
}

// Fewer or more views than before: those that both have keep their slots, and the others get new ones.
int TestKeptSlotsOtherShape() {
    const auto first = MakeTexture(64, 2);
    const auto before = ShaderViews(*first);
    const auto more = MakeKept(*first, 128, 3);
    const auto moreViews = ShaderViews(*more);
    CHECK(moreViews.size() > before.size() && SameSlots(moreViews, before) == before.size());
    CHECK(Slots(moreViews).size() == moreViews.size());
    CHECK(org::WriteKeptSlots(*more).fresh == moreViews.size() - before.size());
    const auto fewer = MakeKept(*first, 16, 1);
    const auto fewerViews = ShaderViews(*fewer);
    CHECK(fewerViews.size() < before.size() && SameSlots(fewerViews, before) == fewerViews.size());
    return 0;
}

// Two size changes in a row, the first of them given up before it took over in one round and adopted in the other.
int TestKeptSlotsTwoChanges() {
    for (const bool adopted : { false, true }) {
        auto texture = org::VersionedTexture::Create(MakeTexture(64));
        const auto before = ShaderViews(*texture->CurrentResource());
        auto second = MakeKept(*texture->CurrentResource(), 32);
        if (adopted) {
            org::WriteKeptSlots(*second);
            texture->Publish(second);
        }
        second.reset();
        auto third = MakeKept(*texture->CurrentResource(), 48);
        CHECK(SameSlots(ShaderViews(*third), before) == before.size());
        org::WriteKeptSlots(*third);
        texture->Publish(third);
        CHECK(SameSlots(ShaderViews(*texture->CurrentResource()), before) == before.size());
        // Nobody else was given one of them.
        CHECK(!Overlap(Slots(before), Slots(ShaderViews(*MakeTexture(64)))));
    }
    return 0;
}

// A texture that alternates with its history: each of the two keeps its own slots, and they never mix.
int TestKeptSlotsHistory() {
    auto current = org::VersionedTexture::Create(MakeTexture(64)), history = org::VersionedTexture::Create(MakeTexture(64));
    const auto currentViews = ShaderViews(*current->CurrentResource()), historyViews = ShaderViews(*history->CurrentResource());
    for (const uint32_t size : { 32u, 128u, 64u }) {
        const auto nextCurrent = MakeKept(*current->CurrentResource(), size), nextHistory = MakeKept(*history->CurrentResource(), size);
        org::WriteKeptSlots(*nextCurrent);
        org::WriteKeptSlots(*nextHistory);
        current->Publish(nextCurrent);
        history->Publish(nextHistory);
        CHECK(SameSlots(ShaderViews(*nextCurrent), currentViews) == currentViews.size());
        CHECK(SameSlots(ShaderViews(*nextHistory), historyViews) == historyViews.size());
        CHECK(!Overlap(Slots(ShaderViews(*nextCurrent)), Slots(ShaderViews(*nextHistory))));
    }
    return 0;
}

int TestKeptSlotsBuffer() {
    auto buffer = org::VersionedBuffer::Create(MakeStructuredBuffer());
    const auto before = ShaderViews(*buffer->Get());
    for (const uint32_t elements : { kCount * 2, kCount / 2 }) {
        const auto next = buffer->MakeStructured(elements, true);
        CHECK(!before.empty() && SameSlots(ShaderViews(*next->buffer), before) == before.size());
        CHECK(org::WriteKeptSlots(*next->buffer).kept == before.size());
        buffer->Adopt(next);
    }
    return 0;
}

int TestSlots(const org::Runtime& runtime) {
    if (const int line = TestNewSlotsWithoutTheWorkaround(runtime)) return line;
    if (const int line = TestKeptSlots()) return line;
    if (const int line = TestKeptSlotsOtherShape()) return line;
    if (const int line = TestKeptSlotsTwoChanges()) return line;
    if (const int line = TestKeptSlotsHistory()) return line;
    if (const int line = TestKeptSlotsBuffer()) return line;
    // Nothing was submitted, so there is nothing to wait for.
    runtime.WaitForShaderQueues();
    return 0;
}
} // namespace

int main() {
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
    CHECK(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))));
    CHECK(SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))));
    rhi::DeviceCreateInfo create{};
    create.backend = rhi::Backend::D3D12;
    create.nativeAdapter = warp.Get();
    create.framesInFlight = 2;
    rhi::DevicePtr device;
    CHECK(!rhi::Failed(rhi::CreateD3D12Device(create, device)) && device);
    auto runtime = org::Runtime::Create({.device = device.Get(), .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2)});
    if (const int line = TestAdoptionObserver()) return line;
    if (const int line = TestSlots(*runtime)) return line;
    std::puts("PASS: VersionedResourceTests");
    return 0;
}
