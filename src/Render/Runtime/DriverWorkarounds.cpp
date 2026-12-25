#include "OpenRenderGraph/DriverWorkarounds.h"

#include "OpenRenderGraph/Switches.h"

#include <rhi_feature_info.h>
#include <spdlog/spdlog.h>

namespace org::runtime {

bool KeepsSlotsAcrossSizeChange(rhi::Device device, rhi::Backend backend) noexcept {
	if (backend != rhi::Backend::D3D12 || !device) return false;
	try {
		AdapterFeatureInfo adapter{};
		if (device.QueryFeatureInfo(&adapter.header) != rhi::Result::Ok) return false;
		const auto value = SwitchValue("ORG_NV_STABLE_SLOTS");
		const bool off = value && !value->empty() && value->front() == '0';
		const bool keeps = KeepsSlotsAcrossSizeChange(backend, adapter.vendorId, off);
		if (keeps)
			spdlog::info("[ORG] NVIDIA D3D12 driver workaround on: a size change keeps the descriptor slots and waits for the GPU "
						 "(last needed with driver 621.47; ORG_NV_STABLE_SLOTS=0 turns it off)");
		else if (adapter.vendorId == kNvidiaVendorId)
			spdlog::info("[ORG] NVIDIA D3D12 driver workaround off (ORG_NV_STABLE_SLOTS=0): a size change gives new descriptor slots");
		return keeps;
	} catch (...) {
		return false;
	}
}

} // namespace org::runtime
