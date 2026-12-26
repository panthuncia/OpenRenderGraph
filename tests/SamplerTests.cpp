// org::Sampler: equal descriptions share a sampler, and each descriptor service gives it one descriptor.
#include "Render/Runtime/IDescriptorService.h"
#include "Resources/Sampler.h"

#include <cstdio>
#include <optional>
#include <utility>

namespace {

using namespace org;
using namespace org::runtime;

int g_failures = 0;
#define CHECK(condition) \
    do { if (!(condition)) { std::fprintf(stderr, "%s:%d FAILED: %s\n", __FILE__, __LINE__, #condition); ++g_failures; } } while (false)

// Counts the samplers it is asked for.
class CountingService final : public org::runtime::IDescriptorService {
public:
    explicit CountingService(UINT first) : m_next(first) {}
    void Initialize() override {}
    void Cleanup() override {}
    void AssignDescriptorSlots(GloballyIndexedResource&, rhi::Resource&, const DescriptorViewRequirements&) override {}
    void ReserveDescriptorSlots(GloballyIndexedResource&, const DescriptorViewRequirements&) override {}
    void UpdateDescriptorContents(GloballyIndexedResource&, rhi::Resource&, const DescriptorViewRequirements&) override {}
    rhi::DescriptorHeap GetSRVDescriptorHeap() const override { return {}; }
    rhi::DescriptorHeap GetSamplerDescriptorHeap() const override { return {}; }
    rhi::DescriptorHeap GetRTVDescriptorHeap() const override { return {}; }
    rhi::DescriptorHeap GetDSVDescriptorHeap() const override { return {}; }
    rhi::DescriptorHeap GetNonShaderVisibleDescriptorHeap() const override { return {}; }
    rhi::DescriptorSlot AllocateDescriptorSlot(rhi::DescriptorHeapType, bool) override { return {}; }
    void RetireDescriptorSlot(rhi::DescriptorSlot) override {}
    void RetireDescriptorSlotWithOwner(rhi::DescriptorSlot, std::shared_ptr<const void>) override {}
    UINT CreateIndexedSampler(const rhi::SamplerDesc&) override { ++created; return m_next++; }

    int created = 0;

private:
    UINT m_next;
};

}

int main() {
    rhi::SamplerDesc desc{};
    desc.maxAnisotropy = 4;
    const auto sampler = org::Sampler::CreateSampler(desc);
    CHECK(sampler && org::Sampler::CreateSampler(desc) == sampler);
    desc.maxAnisotropy = 8;
    CHECK(org::Sampler::CreateSampler(desc) != sampler);
    CHECK(org::Sampler::CreateCpuOnlySampler(desc) != org::Sampler::CreateSampler(desc));
    CHECK(org::Sampler::GetDefaultSampler() == org::Sampler::GetDefaultSampler());
    CHECK(org::Sampler::GetDefaultShadowSampler() != org::Sampler::GetDefaultSampler());

    CountingService first(10), second(20);
    CHECK(sampler->GetDescriptorIndex(first) == 10u);
    CHECK(sampler->GetDescriptorIndex(first) == 10u);
    CHECK(first.created == 1);
    CHECK(sampler->GetDescriptorIndex(second) == 20u); // another service is another descriptor heap
    CHECK(second.created == 1);

    // A device restarted in the process: its service lies where the first one's did, and its heap has no sampler yet.
    std::optional<CountingService> reused(std::in_place, 30u);
    const void* const address = &*reused;
    CHECK(sampler->GetDescriptorIndex(*reused) == 30u);
    reused.emplace(40u);
    CHECK(&*reused == address);
    CHECK(sampler->GetDescriptorIndex(*reused) == 40u);
    CHECK(reused->created == 1);

    if (g_failures == 0) std::printf("sampler tests passed\n");
    return g_failures == 0 ? 0 : 1;
}
