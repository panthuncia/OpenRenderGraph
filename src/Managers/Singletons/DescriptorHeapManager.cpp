#include "Managers/Singletons/DescriptorHeapManager.h"

#include <algorithm>
#include <stdexcept>

#include <spdlog/spdlog.h>
#include <rhi_helpers.h>

#include "Managers/Singletons/DeviceManager.h"
#include "Resources/GloballyIndexedResource.h"
#include "Resources/Resource.h"
#include "Render/Runtime/OpenRenderGraphSettings.h"


// Controls texture SRV mip range behavior:
// 0: each SRV exposes exactly one mip (legacy behavior)
// 1: each SRV starting at mip m exposes [m .. lastMip]
namespace org {

#ifndef ORG_TEXTURE_SRV_INCLUDE_LOWER_MIPS
#define ORG_TEXTURE_SRV_INCLUDE_LOWER_MIPS 1
#endif

void RetireDescriptorSlotsForDeferredRelease(
    std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots) {
    DescriptorHeapManager::GetInstance().RetireDescriptorSlots(std::move(slots));
}

namespace {
	using TextureViews = DescriptorHeapManager::ViewRequirements::TextureViews;

	// How many mips of a texture have an SRV that starts at them.
	uint32_t SrvMips(const TextureViews& tex) {
		return tex.wholeChainSrvOnly ? 1u : tex.mipLevels;
	}

	// How many mips the SRV that starts at `mip` reads.
	uint32_t SrvMipLevels(const TextureViews& tex, uint32_t mip) {
#if ORG_TEXTURE_SRV_INCLUDE_LOWER_MIPS
		return tex.mipLevels - mip;
#else
		return tex.wholeChainSrvOnly ? tex.mipLevels - mip : 1u;
#endif
	}

	// A depth format with a stencil plane: its 2D textures also get a stencil SRV (SRVViewType::Texture2DStencil).
	bool HasStencilPlane(rhi::Format format) {
		switch (format) {
		case rhi::Format::R24G8_Typeless:
		case rhi::Format::D24_UNorm_S8_UInt:
		case rhi::Format::R32G8X24_Typeless:
		case rhi::Format::D32_Float_S8X24_UInt:
			return true;
		default:
			return false;
		}
	}

	bool IsMultisampled(const DescriptorHeapManager::ViewRequirements::TextureViews& tex) {
		return tex.sampleCount > 1;
	}

	// A D3D12 Texture2DMS view has no plane slice, so a multisampled depth texture gets no stencil view.
	bool WantsStencilSrv(const DescriptorHeapManager::ViewRequirements::TextureViews& tex) {
		return tex.createSRV && !tex.isArray && !tex.isCubemap && !tex.is3D && !IsMultisampled(tex) &&
			(HasStencilPlane(tex.baseFormat) || HasStencilPlane(tex.dsvFormat));
	}

	// The default SRV variant of a texture: its per-mip, per-slice views.
	SRVViewType DefaultTextureSrvType(const DescriptorHeapManager::ViewRequirements::TextureViews& tex) {
		if (IsMultisampled(tex)) return tex.isArray ? SRVViewType::Texture2DMSArray : SRVViewType::Texture2DMS;
		if (tex.isArray) return tex.isCubemap ? SRVViewType::TextureCubeArray : SRVViewType::Texture2DArray;
		if (tex.isCubemap) return SRVViewType::TextureCube;
		return SRVViewType::Texture2D;
	}

	// A multisampled texture is a 2D texture or array with one mip, and no unordered access (D3D12 and Vulkan have none
	// without extra features). Anything else is a caller error.
	void RequireValidMultisampledViews(const DescriptorHeapManager::ViewRequirements::TextureViews& tex) {
		if (!IsMultisampled(tex)) return;
		if (tex.is3D || tex.isCubemap)
			throw std::invalid_argument("A multisampled texture must be a 2D texture or 2D array");
		if (tex.mipLevels != 1)
			throw std::invalid_argument("A multisampled texture must have one mip");
		if (tex.createUAV || tex.createNonShaderVisibleUAV)
			throw std::invalid_argument("A multisampled texture has no unordered-access views");
	}

	// A texture's UAV of one mip and slice: every depth slice of a 3D texture, one array slice of an array or cube, else the 2D mip.
	rhi::UavDesc TextureUav(const DescriptorHeapManager::ViewRequirements::TextureViews& tex, rhi::Format format, uint32_t mip, uint32_t slice) {
		rhi::UavDesc uavDesc{};
		uavDesc.formatOverride = format;
		if (tex.is3D) {
			uavDesc.dimension = rhi::UavDim::Texture3D;
			uavDesc.texture3D.mipSlice = mip + tex.uavFirstMip;
			uavDesc.texture3D.firstWSlice = 0;
			uavDesc.texture3D.wSize = (std::max)(tex.depth >> (mip + tex.uavFirstMip), 1u);
		}
		else if (tex.isArray || tex.isCubemap) {
			uavDesc.dimension = rhi::UavDim::Texture2DArray;
			uavDesc.texture2DArray.mipSlice = mip + tex.uavFirstMip;
			uavDesc.texture2DArray.firstArraySlice = slice;
			uavDesc.texture2DArray.arraySize = 1;
			uavDesc.texture2DArray.planeSlice = 0;
		}
		else {
			uavDesc.dimension = rhi::UavDim::Texture2D;
			uavDesc.texture2D.mipSlice = mip + tex.uavFirstMip;
			uavDesc.texture2D.planeSlice = 0;
		}
		return uavDesc;
	}

	struct ShaderVisibleCapacities {
		UINT resources = 0;
		UINT samplers = 0;
	};

	// The shader-visible heap capacities the device was set up with, from ShaderFeatureInfo. A backend may hold fewer
	// than the preferred 1,000,000 / 2048. Defaults are used where the backend does not report them. Logged once per
	// device.
	ShaderVisibleCapacities QueryShaderVisibleCapacities(rhi::Device device) {
		const rhi::DescriptorHeapCapacities defaults{};
		ShaderVisibleCapacities capacities{ defaults.preferredResources, defaults.preferredSamplers };
		ShaderFeatureInfo features{};
		if (device.QueryFeatureInfo(&features.header) == rhi::Result::Ok) {
			if (features.maxShaderVisibleResourceDescriptors != 0) capacities.resources = features.maxShaderVisibleResourceDescriptors;
			if (features.maxShaderVisibleSamplerDescriptors != 0) capacities.samplers = features.maxShaderVisibleSamplerDescriptors;
		}
		static const void* loggedDevice = nullptr;
		if (loggedDevice != device.impl) {
			loggedDevice = device.impl;
			spdlog::info("DescriptorHeapManager: shader-visible heaps of {} CBV/SRV/UAV and {} sampler descriptors{}", capacities.resources,
				capacities.samplers, features.maxShaderVisibleResourceDescriptors == 0 ? " (defaults: the backend reports no capacity)" : "");
		}
		return capacities;
	}
}

void DescriptorHeapManager::Initialize() {
	if (m_cbvSrvUavHeap) {
		return;
	}
	auto device = DeviceManager::GetInstance().GetDevice();
    ++m_deviceGeneration;
    m_resourceCleanup = runtime::ResourceCleanupQueue::Create();
    m_deferredReleases.clear();
    m_deferredResourcePointers.clear();
    m_latestQueueFenceSnapshot.clear();
    const ShaderVisibleCapacities capacities = QueryShaderVisibleCapacities(device);

    m_cbvSrvUavHeap = std::make_shared<DescriptorHeap>(
        device,
        rhi::DescriptorHeapType::CbvSrvUav,
        capacities.resources,
        true,
        "cbvSrvUavHeap");
    // Buffer view ref pairs share this heap's slots with every other descriptor.
    m_cbvSrvUavHeap->ServeBufferViewRefs(device);

    m_samplerHeap = std::make_shared<DescriptorHeap>(
        device,
        rhi::DescriptorHeapType::Sampler,
        capacities.samplers,
        true,
        "samplerHeap");

    m_rtvHeap = std::make_shared<DescriptorHeap>(
        device,
        rhi::DescriptorHeapType::RTV,
        10000,
        false,
        "rtvHeap");

    m_dsvHeap = std::make_shared<DescriptorHeap>(
        device,
        rhi::DescriptorHeapType::DSV,
        10000,
        false,
        "dsvHeap");

    m_nonShaderVisibleHeap = std::make_shared<DescriptorHeap>(
        device,
        rhi::DescriptorHeapType::CbvSrvUav,
        100000,
        false,
        "nonShaderVisibleHeap");

	BackendHeaps primary{};
	primary.device = device;
	primary.cbvSrvUav = m_cbvSrvUavHeap;
	primary.sampler = m_samplerHeap;
	primary.rtv = m_rtvHeap;
	primary.dsv = m_dsvHeap;
	primary.nonShaderVisible = m_nonShaderVisibleHeap;
	m_backendHeaps.emplace(static_cast<uint8_t>(BackendInstanceId::Primary), std::move(primary));
}

void DescriptorHeapManager::RegisterBackend(BackendInstanceId backendInstance, rhi::Device device) {
	if (!device) throw std::invalid_argument("DescriptorHeapManager::RegisterBackend requires a valid device");
	std::scoped_lock lock(m_descriptorMutationMutex);
	const auto key = static_cast<uint8_t>(backendInstance);
	if (auto existing = m_backendHeaps.find(key); existing != m_backendHeaps.end()) {
		if (existing->second.device.impl != device.impl) {
			throw std::runtime_error("Descriptor backend instance was registered with a different device");
		}
		return;
	}
	const std::string suffix = ".backend" + std::to_string(key);
	BackendHeaps heaps{};
	heaps.device = device;
	const ShaderVisibleCapacities capacities = QueryShaderVisibleCapacities(device);
	heaps.cbvSrvUav = std::make_shared<DescriptorHeap>(device, rhi::DescriptorHeapType::CbvSrvUav,
		capacities.resources, true, "cbvSrvUavHeap" + suffix);
	// A device of its own gets its buffer view ref pairs from this heap. A device the primary heap already serves keeps that.
	if (const auto* primary = FindBackendHeaps(BackendInstanceId::Primary); !primary || primary->device.impl != device.impl)
		heaps.cbvSrvUav->ServeBufferViewRefs(device);
	heaps.sampler = std::make_shared<DescriptorHeap>(device, rhi::DescriptorHeapType::Sampler,
		capacities.samplers, true, "samplerHeap" + suffix);
	heaps.rtv = std::make_shared<DescriptorHeap>(device, rhi::DescriptorHeapType::RTV,
		10000, false, "rtvHeap" + suffix);
	heaps.dsv = std::make_shared<DescriptorHeap>(device, rhi::DescriptorHeapType::DSV,
		10000, false, "dsvHeap" + suffix);
	heaps.nonShaderVisible = std::make_shared<DescriptorHeap>(device, rhi::DescriptorHeapType::CbvSrvUav,
		100000, false, "nonShaderVisibleHeap" + suffix);
	for (const auto& [index, description] : m_indexedSamplerDescriptions) {
		device.CreateSampler({ heaps.sampler->GetHeap().GetHandle(), index }, description);
	}
	m_backendHeaps.emplace(key, std::move(heaps));
	spdlog::info("DescriptorHeapManager registered backend-local descriptor arenas for instance {}", key);
}

DescriptorHeapManager::BackendHeaps* DescriptorHeapManager::FindBackendHeaps(BackendInstanceId backendInstance) {
	const auto it = m_backendHeaps.find(static_cast<uint8_t>(backendInstance));
	return it == m_backendHeaps.end() ? nullptr : &it->second;
}

const DescriptorHeapManager::BackendHeaps* DescriptorHeapManager::FindBackendHeaps(BackendInstanceId backendInstance) const {
	const auto it = m_backendHeaps.find(static_cast<uint8_t>(backendInstance));
	return it == m_backendHeaps.end() ? nullptr : &it->second;
}

void DescriptorHeapManager::Cleanup() {
    // Destroying an owner can retire other owners in turn, so there can be more
    // than one final wave of descriptor slots. Cleanup on an idle device must
    // repeat until nothing more is released, by this thread or the cleanup queue's.
    do {
        if (m_resourceCleanup) m_resourceCleanup->Drain();
    } while (DrainDeferredReleasesAfterDeviceIdle() || (m_resourceCleanup && m_resourceCleanup->Pending()));
    m_backendHeaps.clear();
	m_indexedSamplerDescriptions.clear();
    m_cbvSrvUavHeap.reset();
    m_samplerHeap.reset();
    m_rtvHeap.reset();
    m_dsvHeap.reset();
    m_nonShaderVisibleHeap.reset();
    m_resourceCleanup.reset();
}

void DescriptorHeapManager::RetireDescriptorSlots(std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots) {
    if (slots.empty()) {
        return;
    }

    std::scoped_lock lock(m_descriptorMutationMutex);
    DeferredRelease release{};
    CaptureFencesUnlocked(release);
    release.descriptorSlots = std::move(slots);
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::RetireResource(std::shared_ptr<Resource> resource) {
    if (!resource) {
        return;
    }

    std::scoped_lock lock(m_descriptorMutationMutex);
    if (!m_deferredResourcePointers.insert(resource.get()).second) {
        return;
    }
    DeferredRelease release{};
    CaptureFencesUnlocked(release);
    release.resources.push_back(std::move(resource));
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::RetireBufferBacking(std::unique_ptr<GpuBufferBacking> backing) {
    if (!backing) {
        return;
    }

    std::scoped_lock lock(m_descriptorMutationMutex);
    DeferredRelease release{};
    CaptureFencesUnlocked(release);
    release.bufferBackings.push_back(std::move(backing));
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::RetireRelocated(std::shared_ptr<const void> retired) {
    if (!retired) {
        return;
    }

    std::scoped_lock lock(m_descriptorMutationMutex);
    DeferredRelease release{};
    CaptureFencesUnlocked(release);
    release.relocatedBackings.push_back(std::move(retired));
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::SetFrontier(std::function<runtime::SubmissionFrontier()> frontier, runtime::PointReached reached,
    runtime::AssignmentGate gate) {
    std::scoped_lock lock(m_descriptorMutationMutex);
    m_frontier = std::move(frontier);
    m_reached = std::move(reached);
    m_gate = std::move(gate);
}

void DescriptorHeapManager::CaptureFencesUnlocked(DeferredRelease& release) const {
    // A submission still queued on a host's submission thread may use what is released here. Its values are not handed out
    // yet, so the frontier now would miss it. The release waits for a frontier taken once the scopes open now have closed.
    if (const uint64_t mark = m_gate.Mark(); !m_gate.ClosedBefore(mark)) {
        release.open = true;
        release.mark = mark;
        return;
    }
    release.requiredFences = ReleaseFencesUnlocked();
}

std::vector<DescriptorHeapManager::QueueFenceSnapshotPoint> DescriptorHeapManager::ReleaseFencesUnlocked() const {
    std::vector<QueueFenceSnapshotPoint> fences = m_latestQueueFenceSnapshot;
    if (m_frontier)
        for (auto& point : m_frontier())
            fences.push_back({ .timeline = point.timeline, .value = point.value });
    return fences;
}

void DescriptorHeapManager::PublishQueueFenceSnapshot(std::vector<QueueFenceSnapshotPoint> fenceSnapshot) {
    std::scoped_lock lock(m_descriptorMutationMutex);
    fenceSnapshot.erase(
        std::remove_if(
            fenceSnapshot.begin(),
            fenceSnapshot.end(),
            [](const QueueFenceSnapshotPoint& point) {
                return !point.timeline.IsValid() || point.value == 0 || point.value == UINT64_MAX;
            }),
        fenceSnapshot.end());
    // A reached point holds no release back, and the runtime counts a destroyed timeline's as reached. Dropping them keeps the
    // list to the timelines in use.
    if (m_reached) {
        std::erase_if(m_latestQueueFenceSnapshot, [this](const QueueFenceSnapshotPoint& point) {
            return m_reached({ point.timeline, point.value });
        });
    }
    // Callers publish only values that were actually submitted. Keep the last
    // known signal for queues that were idle this frame. Otherwise a queue that
    // is idle for one frame would drop its earlier in-flight work from the set
    // of work that retirement waits for.
    for (auto& published : fenceSnapshot) {
        const auto publishedHandle = published.timeline.GetHandle();
        auto existing = std::find_if(
            m_latestQueueFenceSnapshot.begin(),
            m_latestQueueFenceSnapshot.end(),
            [&](const QueueFenceSnapshotPoint& point) {
                if (!point.timeline.IsValid()) {
                    return false;
                }
                const auto existingHandle = point.timeline.GetHandle();
                return existingHandle.index == publishedHandle.index &&
                    existingHandle.generation == publishedHandle.generation;
            });
        if (existing == m_latestQueueFenceSnapshot.end()) {
            m_latestQueueFenceSnapshot.push_back(std::move(published));
        }
        else if (published.value > existing->value) {
            *existing = std::move(published);
        }
    }
}

void DescriptorHeapManager::RetireExecutionLease(std::shared_ptr<const void> lease) {
    if (!lease) return;
    std::scoped_lock lock(m_descriptorMutationMutex);
    DeferredRelease release{};
    CaptureFencesUnlocked(release);
    release.executionLeases.push_back(std::move(lease));
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::RetireExecutionLease(std::shared_ptr<const void> lease,
    std::vector<QueueFenceSnapshotPoint> completion) {
    if (!lease) return;
    if (completion.empty()) throw std::invalid_argument("Execution retirement requires submitted completion points");
    for (const auto& point : completion)
        if (!point.timeline.IsValid() || !point.value || point.value == UINT64_MAX)
            throw std::invalid_argument("Invalid execution retirement point");
    DeferredRelease release{};
    release.requiredFences = std::move(completion);
    release.executionLeases.push_back(std::move(lease));
    std::scoped_lock lock(m_descriptorMutationMutex);
    m_deferredReleases.push_back(std::move(release));
}

void DescriptorHeapManager::ProcessDeferredReleases(uint32_t frameIndex) {
    (void)frameIndex;
    // Resource destruction can itself retire descriptor slots. It runs here, outside m_descriptorMutationMutex, to avoid
    // recursive singleton entry.
    (void)ProcessDeferredReleasesElsewhere();
}

std::shared_ptr<void> DescriptorHeapManager::ProcessDeferredReleasesElsewhere() {
    std::vector<DeferredRelease> readyReleases;
    {
        std::scoped_lock lock(m_descriptorMutationMutex);

        // Open releases take their frontier once the scopes open when they were made have closed.
        for (auto& release : m_deferredReleases)
            if (release.open && m_gate.ClosedBefore(release.mark)) {
                release.requiredFences = ReleaseFencesUnlocked();
                release.open = false;
            }
        auto releaseIsSafe = [this](DeferredRelease& release) {
            if (release.open) return false;
            for (auto& point : release.requiredFences) {
                if (!point.timeline.IsValid()) {
                    return false;
                }
                if (m_reached) {
                    if (!m_reached({ point.timeline, point.value })) return false;
                    continue;
                }
                const uint64_t completed = point.timeline.GetCompletedValue();
                if (completed == UINT64_MAX || completed < point.value) {
                    return false;
                }
            }
            return true;
        };

        for (size_t i = 0; i < m_deferredReleases.size();) {
            auto& release = m_deferredReleases[i];
            if (!releaseIsSafe(release)) {
                ++i;
                continue;
            }

            for (auto& [heap, index] : release.descriptorSlots) {
                if (heap) {
                    heap->ReleaseDescriptor(index, release.descriptorOwner);
                }
            }
            for (const auto& resource : release.resources) {
                if (resource) {
                    m_deferredResourcePointers.erase(resource.get());
                }
            }

            readyReleases.push_back(std::move(release));
            release = std::move(m_deferredReleases.back());
            m_deferredReleases.pop_back();
        }
    }
    // Destroyed wherever the caller drops them, never under m_descriptorMutationMutex.
    if (readyReleases.empty()) return {};
    return std::make_shared<std::vector<DeferredRelease>>(std::move(readyReleases));
}

DescriptorHeapManager::DeferredReleaseStats DescriptorHeapManager::GetDeferredReleaseStats() {
    DeferredReleaseStats stats{};
    std::scoped_lock lock(m_descriptorMutationMutex);
    stats.releaseCount = m_deferredReleases.size();

    for (auto& release : m_deferredReleases) {
        stats.descriptorSlotCount += release.descriptorSlots.size();
        stats.bufferBackingCount += release.bufferBackings.size();
        stats.resourceCount += release.resources.size();
        stats.relocatedBackingCount += release.relocatedBackings.size();
        stats.oldestSerial = stats.oldestSerial ? std::min(stats.oldestSerial, release.serial) : release.serial;
        for (const auto& resource : release.resources) {
            if (resource) {
                stats.resourceIDs.push_back(resource->GetGlobalResourceID());
            }
        }

        bool blocked = release.open;
        for (auto& point : release.requiredFences) {
            if (!point.timeline.IsValid()) {
                stats.invalidTimelineCount++;
                blocked = true;
                continue;
            }
            // The runtime also answers for the points of timelines that are gone, whose handles must not be read.
            if (m_reached && m_reached({ point.timeline, point.value })) continue;
            const uint64_t completed = point.timeline.GetCompletedValue();
            if (completed == UINT64_MAX) {
                stats.deviceErrorTimelineCount++;
                blocked = true;
            }
            else if (completed < point.value) {
                stats.incompleteTimelineCount++;
                blocked = true;
            }
        }
        stats.blockedReleaseCount += blocked ? 1u : 0u;
    }
    return stats;
}

uint64_t DescriptorHeapManager::DrainDeferredReleasesAfterDeviceIdle() {
    // Timeline values stored by this manager are deliberately non-owning. Once
    // the device is idle they are no longer needed for safety, and they must be
    // discarded before a render-graph rebuild destroys the timelines owned by
    // QueueRegistry.
    std::vector<DeferredRelease> releases;
    uint64_t drained = 0, waves = 0;
    for (;;) {
        {
            std::scoped_lock lock(m_descriptorMutationMutex);
            m_latestQueueFenceSnapshot.clear();
            if (m_deferredReleases.empty()) {
                m_deferredResourcePointers.clear();
                break;
            }
            releases.swap(m_deferredReleases);
            m_deferredResourcePointers.clear();
        }
        drained += releases.size();
        ++waves;

        for (auto& release : releases) {
            for (auto& [heap, index] : release.descriptorSlots) {
                if (heap) {
                    heap->ReleaseDescriptor(index, release.descriptorOwner);
                }
            }
        }

        // Destroying deferred resources can enqueue one final wave of their
        // descriptor slots. Loop until that wave has also been released.
        releases.clear();
    }
    if (drained) spdlog::info("ORG retirement drain: releases={} waves={} remaining=0", drained, waves);
    return drained;
}

void DescriptorHeapManager::AssignDescriptorSlots(
    GloballyIndexedResource& target,
    rhi::Resource& apiResource,
    const ViewRequirements& req)
{
    std::scoped_lock lock(m_descriptorMutationMutex);
	ReserveDescriptorSlotsUnlocked(target, req);
	UpdateDescriptorContentsUnlocked(target, apiResource, req, BackendInstanceId::Primary);
}

void DescriptorHeapManager::ReserveDescriptorSlots(
    GloballyIndexedResource& target,
    const ViewRequirements& req)
{
    std::scoped_lock lock(m_descriptorMutationMutex);
    ReserveDescriptorSlotsUnlocked(target, req);
}

void DescriptorHeapManager::ReserveDescriptorSlotsUnlocked(
    GloballyIndexedResource& target,
    const ViewRequirements& req)
{
    if (target.HasAnyDescriptorSlots()) {
        return;
    }

    if (!m_cbvSrvUavHeap || !m_samplerHeap || !m_rtvHeap || !m_dsvHeap || !m_nonShaderVisibleHeap) {
        spdlog::error("DescriptorHeapManager::ReserveDescriptorSlots called before DescriptorHeapManager::Initialize");
        throw std::runtime_error("DescriptorHeapManager::ReserveDescriptorSlots called before DescriptorHeapManager::Initialize");
    }

    // The shader-visible slot of a view: the one of the resource this one replaces when there is one (Resources/KeptSlots.h), else a
    // new one.
    const auto* replaced = ScopedSlotKeeping::Current();
    auto shared = replaced ? std::make_unique<KeptSlots>() : nullptr;
    const auto shaderVisibleSlot = [&](BindlessViewKind kind, uint32_t variant, uint32_t mip, uint32_t slice) {
        ShaderVisibleIndexInfo info{};
        info.slot.heap = m_cbvSrvUavHeap->GetHeap().GetHandle();
        if (replaced) {
            for (const auto& view : replaced->views) {
                if (view.kind != kind || view.variant != variant || view.mip != mip || view.slice != slice) continue;
                if (view.descriptor.heap.index != info.slot.heap.index || view.descriptor.heap.generation != info.slot.heap.generation) break;
                if (!m_cbvSrvUavHeap->ShareDescriptor(view.descriptor.index)) break;
                info.slot.index = view.descriptor.index;
                shared->NoteKept(info.slot.index);
                return info;
            }
            shared->NoteFresh();
        }
        info.slot.index = m_cbvSrvUavHeap->AllocateDescriptor();
        return info;
    };

    if (const auto* tex = std::get_if<ViewRequirements::TextureViews>(&req.views)) {
        RequireValidMultisampledViews(*tex);
        // A full heap ends a grid partway. Its slots were given to nobody yet, so nobody else would free them.
        const auto giveBack = [](const auto& infos, DescriptorHeap& heap) {
            for (const auto& slice : infos)
                for (const auto& info : slice)
                    if (info.slot.heap.valid()) heap.ReleaseDescriptor(info.slot.index);
        };
        auto makeShaderVisibleGrid = [&](BindlessViewKind kind, uint32_t variant, uint32_t slices, uint32_t mips) {
            std::vector<std::vector<ShaderVisibleIndexInfo>> infos;
            infos.resize(slices);
            for (uint32_t slice = 0; slice < slices; ++slice) {
                infos[slice].resize(mips);
            }
            try {
                for (uint32_t slice = 0; slice < slices; ++slice)
                    for (uint32_t mip = 0; mip < mips; ++mip) infos[slice][mip] = shaderVisibleSlot(kind, variant, mip, slice);
            } catch (...) {
                giveBack(infos, *m_cbvSrvUavHeap);
                throw;
            }
            return infos;
        };

        auto makeNonShaderVisibleGrid = [&](uint32_t slices, uint32_t mips, const std::shared_ptr<DescriptorHeap>& heap) {
            std::vector<std::vector<NonShaderVisibleIndexInfo>> infos;
            infos.resize(slices);
            for (uint32_t slice = 0; slice < slices; ++slice) {
                infos[slice].resize(mips);
            }
            try {
                for (uint32_t slice = 0; slice < slices; ++slice) {
                    for (uint32_t mip = 0; mip < mips; ++mip) {
                        NonShaderVisibleIndexInfo info{};
                        info.slot.index = heap->AllocateDescriptor();
                        info.slot.heap = heap->GetHeap().GetHandle();
                        infos[slice][mip] = info;
                    }
                }
            } catch (...) {
                giveBack(infos, *heap);
                throw;
            }
            return infos;
        };

        const auto setSrvGrid = [&](SRVViewType type, uint32_t slices, uint32_t mips) {
            target.SetSRVView(type, m_cbvSrvUavHeap, makeShaderVisibleGrid(BindlessViewKind::ShaderResource, static_cast<uint32_t>(type), slices, mips));
        };

        const uint32_t srvSlices = (tex->isArray || tex->isCubemap) ? tex->arraySize : 1u;
        const uint32_t uavSlices = (tex->isArray || tex->isCubemap) ? tex->totalArraySlices : 1u;

        const SRVViewType srvViewType = DefaultTextureSrvType(*tex);

        if (tex->createSRV) {
            target.SetDefaultSRVViewType(srvViewType);
            setSrvGrid(srvViewType, srvSlices, SrvMips(*tex));

            if (IsMultisampled(*tex)) {
                if (tex->isArray) {
                    setSrvGrid(SRVViewType::Texture2DMSArrayFull, 1u, 1u);
                }
            }
            else if (tex->isArray && !tex->isCubemap) {
                setSrvGrid(SRVViewType::Texture2DArrayFull, 1u, SrvMips(*tex));
            }
            else if (tex->isCubemap && tex->isArray) {
                setSrvGrid(SRVViewType::TextureCubeArrayFull, 1u, SrvMips(*tex));
            }

            if (tex->createCubemapAsArraySRV && tex->isCubemap) {
                setSrvGrid(SRVViewType::Texture2DArray, 6u, SrvMips(*tex));
            }
            if (WantsStencilSrv(*tex)) {
                setSrvGrid(SRVViewType::Texture2DStencil, 1u, SrvMips(*tex));
            }
        }

        if (tex->createUAV) {
            target.SetUAVGPUDescriptors(m_cbvSrvUavHeap, makeShaderVisibleGrid(BindlessViewKind::UnorderedAccess, UINT32_MAX, uavSlices, tex->mipLevels));
            if (tex->isArray || tex->isCubemap) {
                target.SetUAVView(UAVViewType::Texture2DArrayFull, m_cbvSrvUavHeap,
                    makeShaderVisibleGrid(BindlessViewKind::UnorderedAccess, static_cast<uint32_t>(UAVViewType::Texture2DArrayFull), 1u, tex->mipLevels));
            }
        }

        if (tex->createNonShaderVisibleUAV) {
            target.SetUAVCPUDescriptors(m_nonShaderVisibleHeap, makeNonShaderVisibleGrid(uavSlices, tex->mipLevels, m_nonShaderVisibleHeap));
        }

        if (tex->createRTV) {
            target.SetRTVDescriptors(m_rtvHeap, makeNonShaderVisibleGrid(uavSlices, tex->mipLevels, m_rtvHeap));
        }

        if (tex->createDSV) {
            target.SetDSVDescriptors(m_dsvHeap, makeNonShaderVisibleGrid(uavSlices, tex->mipLevels, m_dsvHeap));
        }

        if (shared) target.SetSharedSlots(std::move(shared));
        return;
    }

    if (const auto* buf = std::get_if<ViewRequirements::BufferViews>(&req.views)) {
        if (buf->createCBV) {
            const auto cbvInfo = shaderVisibleSlot(BindlessViewKind::ConstantBuffer, UINT32_MAX, 0, 0);
            target.SetCBVDescriptor(m_cbvSrvUavHeap, cbvInfo);
        }

        if (buf->createSRV) {
            const auto srvInfo = shaderVisibleSlot(BindlessViewKind::ShaderResource, static_cast<uint32_t>(SRVViewType::Buffer), 0, 0);
            target.SetSRVView(SRVViewType::Buffer, m_cbvSrvUavHeap, { { srvInfo } });
        }

        if (buf->createUAV) {
            const auto uavInfo = shaderVisibleSlot(BindlessViewKind::UnorderedAccess, UINT32_MAX, 0, 0);
            target.SetUAVGPUDescriptors(m_cbvSrvUavHeap, { { uavInfo } }, buf->uavCounterOffset);
        }

        if (buf->createNonShaderVisibleUAV) {
            NonShaderVisibleIndexInfo uavInfo{};
            uavInfo.slot.index = m_nonShaderVisibleHeap->AllocateDescriptor();
            uavInfo.slot.heap = m_nonShaderVisibleHeap->GetHeap().GetHandle();
            target.SetUAVCPUDescriptors(m_nonShaderVisibleHeap, { { uavInfo } });
        }

        if (shared) target.SetSharedSlots(std::move(shared));
        return;
    }

    spdlog::error("DescriptorHeapManager::ReserveDescriptorSlots: invalid ViewRequirements variant");
    throw std::runtime_error("DescriptorHeapManager::ReserveDescriptorSlots: invalid ViewRequirements");
}

void DescriptorHeapManager::UpdateDescriptorContents(
    GloballyIndexedResource& target,
    rhi::Resource& apiResource,
    const ViewRequirements& req,
	BackendInstanceId backendInstance)
{
    std::scoped_lock lock(m_descriptorMutationMutex);
    UpdateDescriptorContentsUnlocked(target, apiResource, req, backendInstance);
}

std::vector<DescriptorHeapManager::QueueFenceSnapshotPoint> DescriptorHeapManager::GetQueueFenceSnapshot() const {
	std::scoped_lock lock(m_descriptorMutationMutex);
	return m_latestQueueFenceSnapshot;
}

void DescriptorHeapManager::UpdateDescriptorContentsUnlocked(
    GloballyIndexedResource& target,
    rhi::Resource& apiResource,
    const ViewRequirements& req,
	BackendInstanceId backendInstance)
{
    const auto* backendHeaps = FindBackendHeaps(backendInstance);
	if (!backendHeaps) throw std::runtime_error("Descriptor backend instance is not registered");
	auto device = backendHeaps->device;
	const auto shaderHeap = backendHeaps->cbvSrvUav->GetHeap().GetHandle();
	const auto rtvHeap = backendHeaps->rtv->GetHeap().GetHandle();
	const auto dsvHeap = backendHeaps->dsv->GetHeap().GetHandle();
	const auto cpuHeap = backendHeaps->nonShaderVisible->GetHeap().GetHandle();

    if (!m_cbvSrvUavHeap || !m_samplerHeap || !m_rtvHeap || !m_dsvHeap || !m_nonShaderVisibleHeap) {
        spdlog::error("DescriptorHeapManager::UpdateDescriptorContents called before DescriptorHeapManager::Initialize");
        throw std::runtime_error("DescriptorHeapManager::UpdateDescriptorContents called before DescriptorHeapManager::Initialize");
    }

    // A slot shared with the resource this one replaces is written later (WriteKeptSlots).
    auto* const shared = target.SharedSlots();
    const auto writeSrv = [&](uint32_t index, const rhi::SrvDesc& desc) {
        const rhi::DescriptorSlot slot{ shaderHeap, index };
        if (!shared || !shared->KeepBack(device, slot, apiResource.GetHandle(), desc)) device.CreateShaderResourceView(slot, apiResource.GetHandle(), desc);
    };
    const auto writeUav = [&](uint32_t index, const rhi::UavDesc& desc) {
        const rhi::DescriptorSlot slot{ shaderHeap, index };
        if (!shared || !shared->KeepBack(device, slot, apiResource.GetHandle(), desc)) device.CreateUnorderedAccessView(slot, apiResource.GetHandle(), desc);
    };
    const auto writeCbv = [&](uint32_t index, const rhi::CbvDesc& desc) {
        const rhi::DescriptorSlot slot{ shaderHeap, index };
        if (!shared || !shared->KeepBack(device, slot, apiResource.GetHandle(), desc)) device.CreateConstantBufferView(slot, apiResource.GetHandle(), desc);
    };

    if (const auto* tex = std::get_if<ViewRequirements::TextureViews>(&req.views)) {
        RequireValidMultisampledViews(*tex);
        const bool multisampled = IsMultisampled(*tex);
        if (tex->createSRV) {
            const SRVViewType srvViewType = DefaultTextureSrvType(*tex);

            const rhi::Format srvFormat = tex->srvFormat == rhi::Format::Unknown ? tex->baseFormat : tex->srvFormat;
            const uint32_t srvSlices = (tex->isArray || tex->isCubemap) ? tex->arraySize : 1u;
            for (uint32_t slice = 0; slice < srvSlices; ++slice) {
                for (uint32_t mip = 0; mip < SrvMips(*tex); ++mip) {
                    const uint32_t mipLevelsForView = SrvMipLevels(*tex, mip);

                    rhi::SrvDesc srvDesc{};
                    srvDesc.formatOverride = srvFormat;

                    if (multisampled) {
                        if (tex->isArray) {
                            srvDesc.dimension = rhi::SrvDim::Texture2DMSArray;
                            srvDesc.tex2DMSArray.firstArraySlice = slice;
                            srvDesc.tex2DMSArray.arraySize = 1;
                        }
                        else {
                            srvDesc.dimension = rhi::SrvDim::Texture2DMS;
                        }
                    }
                    else if (tex->is3D) {
                        srvDesc.dimension = rhi::SrvDim::Texture3D;
                        srvDesc.tex3D.mostDetailedMip = mip;
                        srvDesc.tex3D.mipLevels = mipLevelsForView;
                    }
                    else if (tex->isCubemap) {
                        if (tex->isArray) {
                            srvDesc.dimension = rhi::SrvDim::TextureCubeArray;
                            srvDesc.cubeArray.mostDetailedMip = mip;
                            srvDesc.cubeArray.mipLevels = mipLevelsForView;
                            srvDesc.cubeArray.first2DArrayFace = slice * 6u;
                            srvDesc.cubeArray.numCubes = 1;
                        }
                        else {
                            srvDesc.dimension = rhi::SrvDim::TextureCube;
                            srvDesc.cube.mostDetailedMip = mip;
                            srvDesc.cube.mipLevels = mipLevelsForView;
                        }
                    }
                    else if (tex->isArray) {
                        srvDesc.dimension = rhi::SrvDim::Texture2DArray;
                        srvDesc.tex2DArray.mostDetailedMip = mip;
                        srvDesc.tex2DArray.mipLevels = mipLevelsForView;
                        srvDesc.tex2DArray.firstArraySlice = slice;
                        srvDesc.tex2DArray.arraySize = 1;
                        srvDesc.tex2DArray.planeSlice = 0;
                    }
                    else {
                        srvDesc.dimension = rhi::SrvDim::Texture2D;
                        srvDesc.tex2D.mostDetailedMip = mip;
                        srvDesc.tex2D.mipLevels = mipLevelsForView;
                        srvDesc.tex2D.planeSlice = 0;
                    }

                    const auto& slot = target.GetSRVInfo(srvViewType, mip, slice).slot;
                    writeSrv(slot.index, srvDesc);
                }
            }

            if (multisampled) {
                if (tex->isArray) {
                    rhi::SrvDesc srvDesc{};
                    srvDesc.formatOverride = srvFormat;
                    srvDesc.dimension = rhi::SrvDim::Texture2DMSArray;
                    srvDesc.tex2DMSArray.firstArraySlice = 0u;
                    srvDesc.tex2DMSArray.arraySize = tex->arraySize;
                    const auto& slot = target.GetSRVInfo(SRVViewType::Texture2DMSArrayFull, 0u, 0u).slot;
                    writeSrv(slot.index, srvDesc);
                }
            }
            else if (tex->isArray && !tex->isCubemap) {
                for (uint32_t mip = 0; mip < SrvMips(*tex); ++mip) {
                    const uint32_t mipLevelsForView = SrvMipLevels(*tex, mip);

                    rhi::SrvDesc srvDesc{};
                    srvDesc.formatOverride = srvFormat;
                    srvDesc.dimension = rhi::SrvDim::Texture2DArray;
                    srvDesc.tex2DArray.mostDetailedMip = mip;
                    srvDesc.tex2DArray.mipLevels = mipLevelsForView;
                    srvDesc.tex2DArray.firstArraySlice = 0u;
                    srvDesc.tex2DArray.arraySize = tex->arraySize;
                    srvDesc.tex2DArray.planeSlice = 0u;

                    const auto& slot = target.GetSRVInfo(SRVViewType::Texture2DArrayFull, mip, 0u).slot;
                    writeSrv(slot.index, srvDesc);
                }
            }
            else if (tex->isCubemap && tex->isArray) {
                for (uint32_t mip = 0; mip < SrvMips(*tex); ++mip) {
                    const uint32_t mipLevelsForView = SrvMipLevels(*tex, mip);

                    rhi::SrvDesc srvDesc{};
                    srvDesc.formatOverride = srvFormat;
                    srvDesc.dimension = rhi::SrvDim::TextureCubeArray;
                    srvDesc.cubeArray.mostDetailedMip = mip;
                    srvDesc.cubeArray.mipLevels = mipLevelsForView;
                    srvDesc.cubeArray.first2DArrayFace = 0u;
                    srvDesc.cubeArray.numCubes = tex->arraySize;

                    const auto& slot = target.GetSRVInfo(SRVViewType::TextureCubeArrayFull, mip, 0u).slot;
                    writeSrv(slot.index, srvDesc);
                }
            }

            if (WantsStencilSrv(*tex)) {
                for (uint32_t mip = 0; mip < SrvMips(*tex); ++mip) {
                    rhi::SrvDesc srvDesc{};
                    srvDesc.dimension = rhi::SrvDim::Texture2D;
                    srvDesc.tex2D.mostDetailedMip = mip;
                    srvDesc.tex2D.mipLevels = 1u;
                    srvDesc.tex2D.planeSlice = 1u;
                    const auto& slot = target.GetSRVInfo(SRVViewType::Texture2DStencil, mip, 0u).slot;
                    writeSrv(slot.index, srvDesc);
                }
            }

            if (tex->createCubemapAsArraySRV && tex->isCubemap) {
                for (uint32_t slice = 0; slice < 6u; ++slice) {
                    for (uint32_t mip = 0; mip < SrvMips(*tex); ++mip) {
                        const uint32_t mipLevelsForView = SrvMipLevels(*tex, mip);

                        rhi::SrvDesc srvDesc{};
                        srvDesc.formatOverride = srvFormat;
                        srvDesc.dimension = rhi::SrvDim::Texture2DArray;
                        srvDesc.tex2DArray.mostDetailedMip = mip;
                        srvDesc.tex2DArray.mipLevels = mipLevelsForView;
                        srvDesc.tex2DArray.firstArraySlice = slice;
                        srvDesc.tex2DArray.arraySize = 1;
                        srvDesc.tex2DArray.planeSlice = 0;

                        const auto& slot = target.GetSRVInfo(SRVViewType::Texture2DArray, mip, slice).slot;
                        writeSrv(slot.index, srvDesc);
                    }
                }
            }
        }

        if (tex->createUAV) {
            const rhi::Format uavFormat = tex->uavFormat == rhi::Format::Unknown && !rhi::helpers::IsSRGB(tex->baseFormat)
                ? tex->baseFormat
                : tex->uavFormat;
            const uint32_t uavSlices = (tex->isArray || tex->isCubemap) ? tex->totalArraySlices : 1u;
            for (uint32_t slice = 0; slice < uavSlices; ++slice) {
                for (uint32_t mip = 0; mip < tex->mipLevels; ++mip) {
                    rhi::UavDesc uavDesc = TextureUav(*tex, uavFormat, mip, slice);
                    const auto& slot = target.GetUAVShaderVisibleInfo(mip, slice).slot;
                    writeUav(slot.index, uavDesc);
                }
            }

            if (tex->isArray || tex->isCubemap) {
                for (uint32_t mip = 0; mip < tex->mipLevels; ++mip) {
                    rhi::UavDesc uavDesc{};
                    uavDesc.formatOverride = uavFormat;
                    uavDesc.dimension = rhi::UavDim::Texture2DArray;
                    uavDesc.texture2DArray.mipSlice = mip + tex->uavFirstMip;
                    uavDesc.texture2DArray.firstArraySlice = 0u;
                    uavDesc.texture2DArray.arraySize = tex->totalArraySlices;
                    uavDesc.texture2DArray.planeSlice = 0u;

                    const auto& slot = target.GetUAVShaderVisibleInfo(UAVViewType::Texture2DArrayFull, mip, 0u).slot;
                    writeUav(slot.index, uavDesc);
                }
            }
        }

        if (tex->createNonShaderVisibleUAV) {
            const rhi::Format uavFormat = tex->uavFormat == rhi::Format::Unknown ? tex->baseFormat : tex->uavFormat;
            const uint32_t uavSlices = (tex->isArray || tex->isCubemap) ? tex->totalArraySlices : 1u;
            for (uint32_t slice = 0; slice < uavSlices; ++slice) {
                for (uint32_t mip = 0; mip < tex->mipLevels; ++mip) {
                    rhi::UavDesc uavDesc = TextureUav(*tex, uavFormat, mip, slice);
                    const auto& slot = target.GetUAVNonShaderVisibleInfo(mip, slice).slot;
                    device.CreateUnorderedAccessView({ cpuHeap, slot.index }, apiResource.GetHandle(), uavDesc);
                }
            }
        }

        if (tex->createRTV) {
            const rhi::Format rtvFormat = tex->rtvFormat == rhi::Format::Unknown ? tex->baseFormat : tex->rtvFormat;
            const uint32_t rtvSlices = (tex->isArray || tex->isCubemap) ? tex->totalArraySlices : 1u;
            for (uint32_t slice = 0; slice < rtvSlices; ++slice) {
                for (uint32_t mip = 0; mip < tex->mipLevels; ++mip) {
                    rhi::RtvDesc rtvDesc{};
                    rtvDesc.formatOverride = rtvFormat;
                    const bool arrayed = tex->isArray || tex->isCubemap;
                    rtvDesc.dimension = multisampled ? (arrayed ? rhi::RtvDim::Texture2DMSArray : rhi::RtvDim::Texture2DMS)
                        : (arrayed ? rhi::RtvDim::Texture2DArray : rhi::RtvDim::Texture2D);
                    rtvDesc.range = {
                        static_cast<uint32_t>(mip),
                        1u,
                        (tex->isArray || tex->isCubemap) ? slice : 0u,
                        1u
                    };

                    const auto& slot = target.GetRTVInfo(mip, slice).slot;
					const auto result = device.CreateRenderTargetView({ rtvHeap, slot.index }, apiResource.GetHandle(), rtvDesc);
					if (rhi::Failed(result)) {
						throw std::runtime_error("Failed to create backend-local RTV descriptor at logical slot " + std::to_string(slot.index));
					}
                }
            }
        }

        if (tex->createDSV) {
            const rhi::Format dsvFormat = tex->dsvFormat == rhi::Format::Unknown ? tex->baseFormat : tex->dsvFormat;
            const uint32_t dsvSlices = (tex->isArray || tex->isCubemap) ? tex->totalArraySlices : 1u;
            for (uint32_t slice = 0; slice < dsvSlices; ++slice) {
                for (uint32_t mip = 0; mip < tex->mipLevels; ++mip) {
                    rhi::DsvDesc dsvDesc{};
                    dsvDesc.formatOverride = dsvFormat;
                    const bool arrayed = tex->isArray || tex->isCubemap;
                    dsvDesc.dimension = multisampled ? (arrayed ? rhi::DsvDim::Texture2DMSArray : rhi::DsvDim::Texture2DMS)
                        : (arrayed ? rhi::DsvDim::Texture2DArray : rhi::DsvDim::Texture2D);
                    dsvDesc.range = {
                        static_cast<uint32_t>(mip),
                        1u,
                        (tex->isArray || tex->isCubemap) ? slice : 0u,
                        1u
                    };

                    const auto& slot = target.GetDSVInfo(mip, slice).slot;
                    device.CreateDepthStencilView({ dsvHeap, slot.index }, apiResource.GetHandle(), dsvDesc);
                }
            }
        }

        return;
    }

    if (const auto* buf = std::get_if<ViewRequirements::BufferViews>(&req.views)) {
        if (buf->createCBV) {
            const auto& slot = target.GetCBVInfo().slot;
            writeCbv(slot.index, buf->cbvDesc);
        }

        if (buf->createSRV) {
            const auto& slot = target.GetSRVInfo(SRVViewType::Buffer, 0, 0).slot;
            writeSrv(slot.index, buf->srvDesc);
        }

        if (buf->createUAV) {
            const auto& slot = target.GetUAVShaderVisibleInfo(0, 0).slot;
            writeUav(slot.index, buf->uavDesc);
        }

        if (buf->createNonShaderVisibleUAV) {
            const auto& slot = target.GetUAVNonShaderVisibleInfo(0, 0).slot;
            device.CreateUnorderedAccessView(
                { cpuHeap, slot.index },
                apiResource.GetHandle(),
                buf->uavDesc);
        }

        return;
    }

    spdlog::error("DescriptorHeapManager::UpdateDescriptorContents: invalid ViewRequirements variant");
    throw std::runtime_error("DescriptorHeapManager::UpdateDescriptorContents: invalid ViewRequirements");
}

rhi::DescriptorHeap DescriptorHeapManager::GetSRVDescriptorHeap(BackendInstanceId backendInstance) const {
    const auto* heaps = FindBackendHeaps(backendInstance);
    return heaps && heaps->cbvSrvUav ? heaps->cbvSrvUav->GetHeap() : rhi::DescriptorHeap{};
}

rhi::DescriptorHeap DescriptorHeapManager::GetSamplerDescriptorHeap(BackendInstanceId backendInstance) const {
    const auto* heaps = FindBackendHeaps(backendInstance);
    return heaps && heaps->sampler ? heaps->sampler->GetHeap() : rhi::DescriptorHeap{};
}

rhi::DescriptorHeap DescriptorHeapManager::GetRTVDescriptorHeap(BackendInstanceId backendInstance) const {
	const auto* heaps = FindBackendHeaps(backendInstance);
	return heaps && heaps->rtv ? heaps->rtv->GetHeap() : rhi::DescriptorHeap{};
}

rhi::DescriptorHeap DescriptorHeapManager::GetDSVDescriptorHeap(BackendInstanceId backendInstance) const {
	const auto* heaps = FindBackendHeaps(backendInstance);
	return heaps && heaps->dsv ? heaps->dsv->GetHeap() : rhi::DescriptorHeap{};
}

rhi::DescriptorHeap DescriptorHeapManager::GetNonShaderVisibleDescriptorHeap(BackendInstanceId backendInstance) const {
	const auto* heaps = FindBackendHeaps(backendInstance);
	return heaps && heaps->nonShaderVisible ? heaps->nonShaderVisible->GetHeap() : rhi::DescriptorHeap{};
}

rhi::DescriptorSlot DescriptorHeapManager::ResolveDescriptorSlot(BackendInstanceId backendInstance,
	rhi::DescriptorHeapType type, bool shaderVisible, uint32_t logicalIndex) const {
	const auto* heaps = FindBackendHeaps(backendInstance);
	if (!heaps) return {};
	const std::shared_ptr<DescriptorHeap>* heap = nullptr;
	switch (type) {
	case rhi::DescriptorHeapType::CbvSrvUav:
		heap = shaderVisible ? &heaps->cbvSrvUav : &heaps->nonShaderVisible; break;
	case rhi::DescriptorHeapType::Sampler: heap = &heaps->sampler; break;
	case rhi::DescriptorHeapType::RTV: heap = &heaps->rtv; break;
	case rhi::DescriptorHeapType::DSV: heap = &heaps->dsv; break;
	default: return {};
	}
	return *heap && (*heap)->GetHeap() ? rhi::DescriptorSlot{ (*heap)->GetHeap().GetHandle(), logicalIndex }
		: rhi::DescriptorSlot{};
}

rhi::DescriptorSlot DescriptorHeapManager::TranslateDescriptorSlot(rhi::DescriptorSlot slot,
	BackendInstanceId backendInstance) const {
	if (backendInstance == BackendInstanceId::Primary || !slot.heap.valid()) return slot;
	const auto* primary = FindBackendHeaps(BackendInstanceId::Primary);
	const auto* target = FindBackendHeaps(backendInstance);
	if (!primary || !target) return slot;
	const std::pair<const std::shared_ptr<DescriptorHeap>*, const std::shared_ptr<DescriptorHeap>*> kinds[] = {
		{&primary->cbvSrvUav, &target->cbvSrvUav}, {&primary->sampler, &target->sampler}, {&primary->rtv, &target->rtv},
		{&primary->dsv, &target->dsv}, {&primary->nonShaderVisible, &target->nonShaderVisible}};
	for (const auto& [from, to] : kinds) {
		if (!*from || !*to || !(*from)->GetHeap() || !(*to)->GetHeap()) continue;
		const auto handle = (*from)->GetHeap().GetHandle();
		if (handle.index == slot.heap.index && handle.generation == slot.heap.generation)
			return {(*to)->GetHeap().GetHandle(), slot.index};
	}
	return slot;
}

UINT DescriptorHeapManager::CreateIndexedSampler(const rhi::SamplerDesc& samplerDesc) {
    std::scoped_lock lock(m_descriptorMutationMutex);

    if (!m_samplerHeap) {
        spdlog::error("DescriptorHeapManager::CreateIndexedSampler called before DescriptorHeapManager::Initialize");
        throw std::runtime_error("DescriptorHeapManager::CreateIndexedSampler called before DescriptorHeapManager::Initialize");
    }

    auto device = DeviceManager::GetInstance().GetDevice();
    UINT index = m_samplerHeap->AllocateDescriptor();
    // A slot whose sampler was not created holds no descriptor. A shader that samples through it reads with whatever
    // the heap memory decodes to. That means no filtering, no mips, and on some hardware no sRGB conversion. Never
    // hand out such a slot.
    if (const auto result = device.CreateSampler({ m_samplerHeap->GetHeap().GetHandle(), index }, samplerDesc); rhi::Failed(result)) {
        m_samplerHeap->ReleaseDescriptor(index);
        spdlog::error("DescriptorHeapManager::CreateIndexedSampler: the backend could not create the sampler (result {})", static_cast<int>(result));
        throw std::runtime_error("DescriptorHeapManager::CreateIndexedSampler: the backend could not create the sampler");
    }
	m_indexedSamplerDescriptions.insert_or_assign(index, samplerDesc);
	for (auto& [backend, heaps] : m_backendHeaps) {
		if (backend == static_cast<uint8_t>(BackendInstanceId::Primary) || !heaps.sampler) continue;
		heaps.device.CreateSampler({ heaps.sampler->GetHeap().GetHandle(), index }, samplerDesc);
	}
    return index;
}

std::shared_ptr<DescriptorHeap> DescriptorHeapManager::AllocationHeap(
	rhi::DescriptorHeapType type, bool shaderVisible) const {
	std::shared_ptr<DescriptorHeap> heap;
	switch (type) {
	case rhi::DescriptorHeapType::CbvSrvUav:
		heap = shaderVisible ? m_cbvSrvUavHeap : m_nonShaderVisibleHeap; break;
	case rhi::DescriptorHeapType::RTV:
		if (shaderVisible) throw std::invalid_argument("RTV heaps cannot be shader visible");
		heap = m_rtvHeap; break;
	case rhi::DescriptorHeapType::DSV:
		if (shaderVisible) throw std::invalid_argument("DSV heaps cannot be shader visible");
		heap = m_dsvHeap; break;
	case rhi::DescriptorHeapType::Sampler:
		if (!shaderVisible) throw std::invalid_argument("ORG exposes only its shader-visible sampler heap");
		heap = m_samplerHeap; break;
	default: throw std::invalid_argument("Unknown descriptor heap type");
	}
	if (!heap) throw std::runtime_error("Descriptor service is not initialized");
	return heap;
}

rhi::DescriptorSlot DescriptorHeapManager::AllocateDescriptorSlot(
	rhi::DescriptorHeapType type, bool shaderVisible) {
	std::scoped_lock lock(m_descriptorMutationMutex);
	const std::shared_ptr<DescriptorHeap> heap = AllocationHeap(type, shaderVisible);
	return { heap->GetHeap().GetHandle(), heap->AllocateDescriptor() };
}

std::vector<rhi::DescriptorSlot> DescriptorHeapManager::AllocateDescriptorRange(
	rhi::DescriptorHeapType type, bool shaderVisible, uint32_t count) {
	std::scoped_lock lock(m_descriptorMutationMutex);
	const std::shared_ptr<DescriptorHeap> heap = AllocationHeap(type, shaderVisible);
	const UINT first = heap->AllocateDescriptorRange(count);
	const rhi::DescriptorHeapHandle handle = heap->GetHeap().GetHandle();
	std::vector<rhi::DescriptorSlot> slots;
	slots.reserve(count);
	for (uint32_t i = 0; i < count; ++i)
		slots.emplace_back(handle, first + i);
	return slots;
}

void DescriptorHeapManager::RetireDescriptorSlot(rhi::DescriptorSlot slot) {
	if (!slot.heap.valid()) return;
	std::shared_ptr<DescriptorHeap> heap;
	{
		std::scoped_lock lock(m_descriptorMutationMutex);
		const std::shared_ptr<DescriptorHeap> candidates[]{ m_cbvSrvUavHeap, m_nonShaderVisibleHeap,
			m_rtvHeap, m_dsvHeap, m_samplerHeap };
		for (const auto& candidate : candidates) {
			if (!candidate) continue;
			const auto handle = candidate->GetHeap().GetHandle();
			if (handle.index == slot.heap.index && handle.generation == slot.heap.generation) {
				heap = candidate; break;
			}
		}
	}
	if (!heap) throw std::invalid_argument("Descriptor slot does not belong to ORG");
	RetireDescriptorSlots({ { std::move(heap), slot.index } });
}

void DescriptorHeapManager::RetireDescriptorSlotWithOwner(rhi::DescriptorSlot slot, std::shared_ptr<const void> owner) {
	if (!slot.heap.valid()) throw std::invalid_argument("Invalid descriptor slot for owned retirement");
	std::scoped_lock lock(m_descriptorMutationMutex);
	const std::shared_ptr<DescriptorHeap> candidates[]{ m_cbvSrvUavHeap, m_nonShaderVisibleHeap,
		m_rtvHeap, m_dsvHeap, m_samplerHeap };
	for (const auto& heap : candidates) {
		if (!heap) continue;
		const auto handle = heap->GetHeap().GetHandle();
		if (handle.index != slot.heap.index || handle.generation != slot.heap.generation) continue;
		DeferredRelease release{};
		CaptureFencesUnlocked(release);
		release.descriptorSlots.emplace_back(heap, slot.index);
		release.descriptorOwner = std::move(owner);
		m_deferredReleases.push_back(std::move(release));
		return;
	}
	throw std::invalid_argument("Descriptor slot does not belong to ORG");
}


} // namespace org
