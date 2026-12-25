#pragma once

#include <cstdint>
#include <rhi.h>

/**
 * @file
 * @brief Workarounds for driver bugs that need more than one line at the place they act on. Each says what the driver does, which
 * driver was seen doing it, and which switch turns the workaround off, so that a later driver can be tested without it.
 */
namespace org::runtime {

constexpr uint32_t kNvidiaVendorId = 0x10DE;

/**
 * @brief Workaround for a bug in NVIDIA's D3D12 driver: a size change keeps the descriptor slots of what it replaces.
 *
 * Last seen with driver 621.47 on an RTX 5080. Not seen on Vulkan, nor on other vendors.
 *
 * What the driver does:
 * - A shader reads its textures through descriptor indices in root constants (ResourceDescriptorHeap[index]).
 * - While the game runs, the driver makes versions of the shader with the values of those constants built in.
 * - After a size change the lists push the indices of the new textures. The driver still runs a version with the old indices.
 * - The shader then reads a destroyed texture. The GPU faults and the device is lost.
 *
 * What the workaround does:
 * - A texture or buffer that is made again for another size takes the descriptor slots of the one it replaces (Resources/KeptSlots.h).
 *   An index that is built into a shader then names the new resource.
 * - The slots are written when the new resources take over. Before that, the host waits until the GPU has finished everything
 *   submitted (Runtime::WaitForShaderQueues), because frames in flight read the old resources through the same slots.
 *
 * What it costs: one drained GPU per size change.
 *
 * What it does not cover: slots that change without a size change, and other values that the driver may build in.
 *
 * To test a later driver: set ORG_NV_STABLE_SLOTS=0, change the size or the upscaler quality many times on a GPU that is under
 * load, and see whether the device survives. If it does, delete this function and what depends on it.
 *
 * It does not hide a stale index of our own: the memory ledger's handle check compares the resource a slot names, not the
 * slot's number (docs/gpu-memory-ledger.md, "Dead handles").
 */
constexpr bool KeepsSlotsAcrossSizeChange(rhi::Backend backend, uint32_t vendorId, bool switchedOff) noexcept {
	return backend == rhi::Backend::D3D12 && vendorId == kNvidiaVendorId && !switchedOff;
}

/** @brief The same for a device, with its adapter's vendor and the switch ORG_NV_STABLE_SLOTS (on unless it is 0). */
bool KeepsSlotsAcrossSizeChange(rhi::Device device, rhi::Backend backend) noexcept;

} // namespace org::runtime
