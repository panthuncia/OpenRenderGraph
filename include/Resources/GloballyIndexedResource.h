#pragma once

#include "Resources/Resource.h"
#include "Render/DescriptorHeap.h"
#include "spdlog/spdlog.h"
#include "Resources/HeapIndexInfo.h"
#include "Render/BindlessResourceViews.h"
#include "Resources/KeptSlots.h"
#include "Resources/RelocationRecord.h"

#include <stdexcept>
#include <string>
#include <vector>


// Implemented by DescriptorHeapManager.cpp. Keeping this small bridge here
// avoids coupling every globally indexed resource to the singleton header.
namespace org {

void RetireDescriptorSlotsForDeferredRelease(
	std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots);

class GloballyIndexedResourceBase : public Resource {
public:
	GloballyIndexedResourceBase() : Resource() {};
protected:
};

enum class SRVViewType : int {
	Invalid = -1,
	Buffer,
	Texture2D,
	Texture2DArray,
	Texture2DArrayFull,
	TextureCube,
	TextureCubeArray,
	TextureCubeArrayFull,
	// The stencil plane of a 2D depth-stencil texture, read as uint (D3D12: its second channel; Vulkan: its first).
	Texture2DStencil,
	// A multisampled 2D texture's one view.
	Texture2DMS,
	// One slice of a multisampled 2D array, one view per slice.
	Texture2DMSArray,
	// Every slice of a multisampled 2D array.
	Texture2DMSArrayFull,
	NumSRVViewTypes
};

enum class UAVViewType : int {
	Invalid = -1,
	Buffer,
	Texture2D,
	Texture2DArrayFull,
	NumUAVViewTypes
};

class GloballyIndexedResource : public GloballyIndexedResourceBase
{
public:
	GloballyIndexedResource(std::string name = "") :
		GloballyIndexedResourceBase() {
		if (name != "") {
			SetName(name);
		}
		m_SRVViews.resize(static_cast<unsigned int>(SRVViewType::NumSRVViewTypes));
		m_UAVViews.resize(static_cast<unsigned int>(UAVViewType::NumUAVViewTypes));
	};

	void SetSRVView(
		SRVViewType type,
		std::shared_ptr<DescriptorHeap> heap,
		std::vector<std::vector<ShaderVisibleIndexInfo>> const & infos
	) {
		InvalidateDescriptorCapture();
		if (type == SRVViewType::Buffer) {
			m_primaryViewType = SRVViewType::Buffer;
		}
		m_SRVViews[static_cast<unsigned int>(type)] = {heap, infos};
		m_pSRVHeap = heap;
	}

	void SetUAVGPUDescriptors(std::shared_ptr<DescriptorHeap> pUAVHeap, const std::vector<std::vector<ShaderVisibleIndexInfo>>& uavInfos, size_t counterOffset = 0) {
		InvalidateDescriptorCapture();
		m_pUAVShaderVisibleHeap = pUAVHeap;
		m_UAVShaderVisibleInfos = uavInfos;
		m_counterOffset = counterOffset;
	}

	void SetUAVView(
		UAVViewType type,
		std::shared_ptr<DescriptorHeap> heap,
		std::vector<std::vector<ShaderVisibleIndexInfo>> const& infos
	) {
		InvalidateDescriptorCapture();
		if (heap) NoteWritableView("a UAV");
		m_UAVViews[static_cast<unsigned int>(type)] = { heap, infos };
		m_pUAVShaderVisibleHeap = heap;
	}

	void SetUAVCPUDescriptors(std::shared_ptr<DescriptorHeap> pUAVHeap, const std::vector<std::vector<NonShaderVisibleIndexInfo>>& uavInfos) {
		InvalidateDescriptorCapture();
		if (pUAVHeap) NoteWritableView("a UAV");
		m_pUAVNonShaderVisibleHeap = pUAVHeap;
		m_UAVNonShaderVisibleInfos = uavInfos;
	}

	void SetCBVDescriptor(std::shared_ptr<DescriptorHeap> pCBVHeap, const ShaderVisibleIndexInfo& cbvInfo) {
		InvalidateDescriptorCapture();
		m_pCBVHeap = pCBVHeap;
		m_CBVInfo = cbvInfo;
	}

	void SetRTVDescriptors(std::shared_ptr<DescriptorHeap> pRTVHeap, const std::vector<std::vector<NonShaderVisibleIndexInfo>>& rtvInfos) {
		InvalidateDescriptorCapture();
		if (pRTVHeap) NoteWritableView("an RTV");
		m_pRTVHeap = pRTVHeap;
		m_RTVInfos = rtvInfos;
	}

	void SetDSVDescriptors(std::shared_ptr<DescriptorHeap> pDSVHeap, const std::vector<std::vector<NonShaderVisibleIndexInfo>>& dsvInfos) {
		InvalidateDescriptorCapture();
		if (pDSVHeap) NoteWritableView("a DSV");
		m_pDSVHeap = pDSVHeap;
		m_DSVInfos = dsvInfos;
	}


	const ShaderVisibleIndexInfo& GetSRVInfo(unsigned int mip, unsigned int slice = 0) const { 
		auto& info = GetDefaultSRVInfo();
		return SrvAt(info, mip, slice);
	}

	const ShaderVisibleIndexInfo& GetSRVInfo(SRVViewType type, unsigned int mip, unsigned int slice = 0) const {
		return SrvAt(m_SRVViews[static_cast<unsigned int>(type)].infos, mip, slice);
	}

	unsigned int GetNumSRVMipLevels() const {
		auto& info = GetDefaultSRVInfo();
		return static_cast<unsigned int>(info[0].size());
	}

	unsigned int GetNumSRVSlices() const {
		auto& info = GetDefaultSRVInfo();
		return static_cast<unsigned int>(info.size()); 
	}

	unsigned int GetNumSRVSlices(SRVViewType type) const {
		return static_cast<unsigned int>(m_SRVViews[static_cast<unsigned int>(type)].infos.size());
	}

	unsigned int GetNumSRVMipLevels(SRVViewType type) const {
		return static_cast<unsigned int>(m_SRVViews[static_cast<unsigned int>(type)].infos[0].size());
	}

	const ShaderVisibleIndexInfo& GetUAVShaderVisibleInfo(unsigned int mip, unsigned int slice = 0) const { return m_UAVShaderVisibleInfos[slice][mip]; }
	const ShaderVisibleIndexInfo& GetUAVShaderVisibleInfo(UAVViewType type, unsigned int mip, unsigned int slice = 0) const {
		return m_UAVViews[static_cast<unsigned int>(type)].infos[slice][mip];
	}
	size_t GetUAVCounterOffset() const { return m_counterOffset; }
	unsigned int GetNumUAVMipLevels() const { return static_cast<unsigned int>(m_UAVShaderVisibleInfos[0].size()); }
	unsigned int GetNumUAVSlices() const { return static_cast<unsigned int>(m_UAVShaderVisibleInfos.size()); }
	unsigned int GetNumUAVMipLevels(UAVViewType type) const { return static_cast<unsigned int>(m_UAVViews[static_cast<unsigned int>(type)].infos[0].size()); }
	unsigned int GetNumUAVSlices(UAVViewType type) const { return static_cast<unsigned int>(m_UAVViews[static_cast<unsigned int>(type)].infos.size()); }
	const NonShaderVisibleIndexInfo& GetUAVNonShaderVisibleInfo(unsigned int mip, unsigned int slice = 0) const { return m_UAVNonShaderVisibleInfos[slice][mip]; }
	const ShaderVisibleIndexInfo& GetCBVInfo() const { return m_CBVInfo; }
	const NonShaderVisibleIndexInfo& GetRTVInfo(unsigned int mip, unsigned int slice = 0) const { return m_RTVInfos[slice][mip]; }
	unsigned int GetNumRTVMipLevels() const { return static_cast<unsigned int>(m_RTVInfos[0].size()); }
	unsigned int GetNumRTVSlices() const { return static_cast<unsigned int>(m_RTVInfos.size()); }
	const NonShaderVisibleIndexInfo& GetDSVInfo(unsigned int mip, unsigned int slice = 0) const { return m_DSVInfos[slice][mip]; }
	unsigned int GetNumDSVMipLevels() const { return static_cast<unsigned int>(m_DSVInfos[0].size()); }
	unsigned int GetNumDSVSlices() const { return static_cast<unsigned int>(m_DSVInfos.size()); }

	const bool HasSRV() const { return m_pSRVHeap != nullptr; }
	const bool HasUAVShaderVisible() const { return m_pUAVShaderVisibleHeap != nullptr; }
	const bool HasUAVNonShaderVisible() const { return m_pUAVNonShaderVisibleHeap != nullptr; }
	const bool HasCBV() const { return m_pCBVHeap != nullptr; }
	const bool HasRTV() const { return m_pRTVHeap != nullptr; }
	const bool HasDSV() const { return m_pDSVHeap != nullptr; }

	void SetDefaultSRVViewType(SRVViewType type) {
		if (type >= SRVViewType::NumSRVViewTypes) {
			spdlog::error("Invalid SRV view type specified.");
			return;
		}
		InvalidateDescriptorCapture();
		m_primaryViewType = type;
	}

	bool HasAnyDescriptorSlots() const {
		if (m_CBVInfo.slot.heap.valid()) {
			return true;
		}

		for (const auto& view : m_SRVViews) {
			if (!view.infos.empty()) {
				return true;
			}
		}

		if (!m_UAVShaderVisibleInfos.empty() || !m_UAVNonShaderVisibleInfos.empty()) {
			return true;
		}

		if (!m_RTVInfos.empty() || !m_DSVInfos.empty()) {
			return true;
		}

		return false;
	}

	virtual ~GloballyIndexedResource() {
		RetireDescriptorSlotsForDeferredRelease(DetachDescriptorSlotsForDeferredRelease());
	};
    // Captured by the preparation owner alongside the exact allocation. This
    // copies ownership, not descriptor contents, and never consults GPU fences.
    std::shared_ptr<const void> CaptureDescriptorOwnership() const {
        if (m_descriptorCaptureValid) return m_capturedDescriptorOwnership;
        auto leases = std::make_shared<std::vector<std::shared_ptr<const void>>>();
        auto captureGrid = [&](const std::shared_ptr<DescriptorHeap>& heap, const auto& grid) {
            if (!heap) return;
            for (const auto& slice : grid)
                for (const auto& info : slice)
                    if (info.slot.heap.valid())
                        leases->push_back(heap->CaptureDescriptorLease(info.slot.index));
        };
        for (const auto& view : m_SRVViews) captureGrid(view.heap, view.infos);
        for (const auto& view : m_UAVViews) captureGrid(view.heap, view.infos);
        captureGrid(m_pUAVShaderVisibleHeap, m_UAVShaderVisibleInfos);
        captureGrid(m_pUAVNonShaderVisibleHeap, m_UAVNonShaderVisibleInfos);
        captureGrid(m_pRTVHeap, m_RTVInfos);
        captureGrid(m_pDSVHeap, m_DSVInfos);
        if (m_pCBVHeap && m_CBVInfo.slot.heap.valid())
            leases->push_back(m_pCBVHeap->CaptureDescriptorLease(m_CBVInfo.slot.index));
        m_capturedDescriptorOwnership = leases->empty() ? std::shared_ptr<const void>{} : leases;
        m_descriptorCaptureValid = true;
        return m_capturedDescriptorOwnership;
    }
    std::shared_ptr<const BindlessResourceViews> CaptureBindlessViews() const {
        if (m_bindlessCaptureValid) return m_capturedBindlessViews;
        auto result = std::make_shared<BindlessResourceViews>();
        TryGetRHIResourceDesc(result->description);
        result->hasClear = TryGetPublishedClearValue(result->clear);
        result->defaultSrvVariant = static_cast<uint32_t>(m_primaryViewType);
        auto append = [&](BindlessViewKind kind, uint32_t variant, const auto& grid) {
            for (uint32_t slice = 0; slice < grid.size(); ++slice)
                for (uint32_t mip = 0; mip < grid[slice].size(); ++mip)
                    if (grid[slice][mip].slot.heap.valid())
                        result->views.push_back({kind, variant, mip, slice, grid[slice][mip].slot});
        };
        for (uint32_t variant = 0; variant < m_SRVViews.size(); ++variant)
            append(BindlessViewKind::ShaderResource, variant, m_SRVViews[variant].infos);
        append(BindlessViewKind::UnorderedAccess, UINT32_MAX, m_UAVShaderVisibleInfos);
        for (uint32_t variant = 0; variant < m_UAVViews.size(); ++variant)
            append(BindlessViewKind::UnorderedAccess, variant, m_UAVViews[variant].infos);
        append(BindlessViewKind::NonShaderVisibleUnorderedAccess, UINT32_MAX, m_UAVNonShaderVisibleInfos);
        append(BindlessViewKind::RenderTarget, UINT32_MAX, m_RTVInfos);
        append(BindlessViewKind::DepthStencil, UINT32_MAX, m_DSVInfos);
        if (m_CBVInfo.slot.heap.valid())
            result->views.push_back({BindlessViewKind::ConstantBuffer, UINT32_MAX, 0, 0, m_CBVInfo.slot});
        m_capturedBindlessViews = result->views.empty() ? std::shared_ptr<const BindlessResourceViews>{} : result;
        m_bindlessCaptureValid = true;
        return m_capturedBindlessViews;
    }
    /** @brief The slots this resource shares with the one it replaced (Resources/KeptSlots.h), or null when it shares none. */
    KeptSlots* SharedSlots() const noexcept { return m_sharedSlots.get(); }
    /** @brief Set by whoever reserves the slots, before the views are written. */
    void SetSharedSlots(std::unique_ptr<KeptSlots> slots) noexcept { m_sharedSlots = std::move(slots); }
    // Begin publication of descriptors for a different concrete allocation.
    // Future readers will receive fresh physical indices; prior frames keep
    // the detached slots alive through their captured descriptor leases.
    void RotateDescriptorSlotsForPublication() {
        RetireDescriptorSlotsForDeferredRelease(DetachDescriptorSlotsForDeferredRelease());
    }
protected:
	// The sealed-write check: a writable view made on a Static (sealed) resource (relocation::ReportSealedWrite).
	void NoteWritableView(const char* kind) const {
		if (GetContentLifetime() == rhi::ContentLifetime::Static)
			relocation::ReportSealedWrite(*this, std::string("it was given ") + kind);
	}
	virtual bool TryGetPublishedClearValue(rhi::ClearValue&) const { return false; }
	virtual void OnSetName() override {}

	std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> DetachDescriptorSlotsForDeferredRelease() {
		InvalidateDescriptorCapture();
		m_sharedSlots.reset();
		std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots;

		auto collectShaderVisibleGrid = [&slots](const std::shared_ptr<DescriptorHeap>& heap, auto& infos) {
			if (!heap) {
				return;
			}
			for (auto& sliceInfos : infos) {
				for (auto& info : sliceInfos) {
					if (info.slot.heap.valid()) {
						slots.emplace_back(heap, info.slot.index);
					}
				}
			}
		};

		auto collectNonShaderVisibleGrid = [&slots](const std::shared_ptr<DescriptorHeap>& heap, auto& infos) {
			if (!heap) {
				return;
			}
			for (auto& sliceInfos : infos) {
				for (auto& info : sliceInfos) {
					if (info.slot.heap.valid()) {
						slots.emplace_back(heap, info.slot.index);
					}
				}
			}
		};

		for (auto& view : m_SRVViews) {
			collectShaderVisibleGrid(view.heap, view.infos);
			view.heap.reset();
			view.infos.clear();
		}

		collectShaderVisibleGrid(m_pUAVShaderVisibleHeap, m_UAVShaderVisibleInfos);
		for (auto& view : m_UAVViews) {
			collectShaderVisibleGrid(view.heap, view.infos);
			view.heap.reset();
			view.infos.clear();
		}

		collectNonShaderVisibleGrid(m_pUAVNonShaderVisibleHeap, m_UAVNonShaderVisibleInfos);

		if (m_pCBVHeap && m_CBVInfo.slot.heap.valid()) {
			slots.emplace_back(m_pCBVHeap, m_CBVInfo.slot.index);
		}

		collectNonShaderVisibleGrid(m_pRTVHeap, m_RTVInfos);
		collectNonShaderVisibleGrid(m_pDSVHeap, m_DSVInfos);

		m_pSRVHeap.reset();
		m_UAVShaderVisibleInfos.clear();
		m_UAVViews.clear();
		m_UAVViews.resize(static_cast<unsigned int>(UAVViewType::NumUAVViewTypes));
		m_UAVNonShaderVisibleInfos.clear();
		m_pUAVShaderVisibleHeap.reset();
		m_pUAVNonShaderVisibleHeap.reset();
		m_CBVInfo = {};
		m_pCBVHeap.reset();
		m_RTVInfos.clear();
		m_pRTVHeap.reset();
		m_DSVInfos.clear();
		m_pDSVHeap.reset();
		m_counterOffset = 0;
		m_primaryViewType = SRVViewType::Invalid;

		return slots;
	}

	void ReleaseDescriptorSlots() {
		auto slots = DetachDescriptorSlotsForDeferredRelease();
		for (auto& [heap, index] : slots) {
			if (!heap) {
				continue;
			}
			heap->ReleaseDescriptor(index);
		}
	}
private:
	// A view the resource was not given is a caller's error (TextureDescription::wholeChainSrvOnly gives mip 0's alone).
	static const ShaderVisibleIndexInfo& SrvAt(const std::vector<std::vector<ShaderVisibleIndexInfo>>& infos, unsigned int mip, unsigned int slice) {
		if (slice >= infos.size() || mip >= infos[slice].size())
			throw std::out_of_range("The resource has no SRV of mip " + std::to_string(mip) + ", slice " + std::to_string(slice));
		return infos[slice][mip];
	}
	void InvalidateDescriptorCapture() noexcept {
		m_descriptorCaptureValid = false;
		m_bindlessCaptureValid = false;
		m_capturedDescriptorOwnership.reset();
		m_capturedBindlessViews.reset();
	}
	struct SRVView {
		std::shared_ptr<DescriptorHeap> heap = nullptr;
		std::vector<std::vector<ShaderVisibleIndexInfo>> infos;
	};
	struct UAVView {
		std::shared_ptr<DescriptorHeap> heap = nullptr;
		std::vector<std::vector<ShaderVisibleIndexInfo>> infos;
	};
	std::vector<SRVView> m_SRVViews;
	std::shared_ptr<DescriptorHeap> m_pSRVHeap = nullptr;
	std::vector<std::vector<ShaderVisibleIndexInfo>> m_UAVShaderVisibleInfos;
	std::vector<UAVView> m_UAVViews;
	std::vector<std::vector<NonShaderVisibleIndexInfo>> m_UAVNonShaderVisibleInfos;
	std::shared_ptr<DescriptorHeap> m_pUAVShaderVisibleHeap = nullptr;
	std::shared_ptr<DescriptorHeap> m_pUAVNonShaderVisibleHeap = nullptr;
	ShaderVisibleIndexInfo m_CBVInfo;
	std::shared_ptr<DescriptorHeap> m_pCBVHeap = nullptr;
	std::vector<std::vector<NonShaderVisibleIndexInfo>> m_RTVInfos;
	std::shared_ptr<DescriptorHeap> m_pRTVHeap = nullptr;
	std::vector<std::vector<NonShaderVisibleIndexInfo>> m_DSVInfos;
	std::shared_ptr<DescriptorHeap> m_pDSVHeap = nullptr;
	size_t m_counterOffset = 0;
	std::unique_ptr<KeptSlots> m_sharedSlots;

	SRVViewType m_primaryViewType = SRVViewType::Invalid;
	mutable bool m_descriptorCaptureValid = false;
	mutable bool m_bindlessCaptureValid = false;
	mutable std::shared_ptr<const void> m_capturedDescriptorOwnership;
	mutable std::shared_ptr<const BindlessResourceViews> m_capturedBindlessViews;

	const std::vector<std::vector<ShaderVisibleIndexInfo>>& GetDefaultSRVInfo() const {
		if (m_primaryViewType == SRVViewType::Invalid) {
			spdlog::error("Primary SRV view type is not set. Please set it before accessing a default SRV info.");
			throw std::runtime_error("Primary SRV view type is not set.");
		}
		return m_SRVViews[static_cast<unsigned int>(m_primaryViewType)].infos;
	}

	friend class BufferBase;
};


} // namespace org
