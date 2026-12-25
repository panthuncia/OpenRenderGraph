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
 * - A size change is usually followed by a new frame placement, which makes some of the same textures again at new places. That move
 *   keeps the slots in the same way (SizeChangeMoves).
 *
 * What it costs: one drained GPU per size change, and one per move that follows from it.
 *
 * What it does not cover: slots that change for another reason, and other values that the driver may build in.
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

/**
 * @brief Tells which moves to a new frame placement follow from a size change, and so keep their slots and wait for the GPU.
 *
 * It goes by what caused the move, not by time:
 * - The first placement adopted after a size change. The new size left its textures outside the old placement.
 * - The placements after it that only continue it (FramePlacementVersion::ContinuesBase), as long as no other placement comes between.
 *   They close the gaps it left, or place what graphs had reported by the time it was adopted.
 *
 * A placement also changes in play, when a pass starts or stops using a texture. Those moves would each stall a frame, so they take new
 * slots and don't wait. A pass that starts because of the size change, but reports after the first placement was adopted, can't be told
 * from those. One owner thread.
 */
class SizeChangeMoves {
public:
	constexpr void SizeAdopted() noexcept { m_sizeChanged = true; }
	/** @brief Whether the next placement follows from a size change. continues: FramePlacementVersion::ContinuesBase. */
	constexpr bool Follows(bool continues) const noexcept { return m_sizeChanged || (m_followed && continues); }
	constexpr void PlacementAdopted(bool continues) noexcept {
		m_followed = Follows(continues);
		m_sizeChanged = false;
	}

private:
	bool m_sizeChanged = false;  // no placement was adopted since
	bool m_followed = false;     // the last placement followed from a size change
};

/** @brief KeepsSlotsAcrossSizeChange for a device, with its adapter's vendor and the switch ORG_NV_STABLE_SLOTS (on unless it is 0). */
bool KeepsSlotsAcrossSizeChange(rhi::Device device, rhi::Backend backend) noexcept;

} // namespace org::runtime
