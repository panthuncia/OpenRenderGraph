#pragma once

#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

#include <rhi.h>

#include "Render/BindlessResourceViews.h"

/**
 * @file
 * @brief A resource that takes the descriptor slots of the one it replaces, for the driver workaround in
 * OpenRenderGraph/DriverWorkarounds.h. Without that workaround nothing here is used.
 *
 * How a replacement goes:
 * 1. The new resource is made inside a ScopedSlotKeeping for the old one. It shares the old one's slots in the shader-visible heap.
 *    Its views are kept back, because the GPU still reads the old resource through those slots.
 * 2. Lists for the new resource may be recorded now. They push the slot numbers, which don't change.
 * 3. The host waits until the GPU has finished every list that can read the slots (Runtime::WaitForShaderQueues).
 * 4. WriteKeptSlots writes the new resource's views. Then the lists of step 2 may be submitted.
 *
 * A slot is free again when both resources have released it. A new resource that is dropped before step 4 leaves the slots as they were.
 */
namespace org {

class Resource;

/**
 * @brief While it lives, resources made on this thread take the slots of `replaced` where they have the same view: the same kind,
 * variant, mip and slice. Other views get slots of their own. Render targets, depth targets and the CPU-only heap are not shared:
 * the CPU reads those descriptors when a list is recorded, and the new resource's lists are recorded before the change.
 */
class ScopedSlotKeeping {
public:
	explicit ScopedSlotKeeping(Resource* replaced);
	~ScopedSlotKeeping();
	ScopedSlotKeeping(const ScopedSlotKeeping&) = delete;
	ScopedSlotKeeping& operator=(const ScopedSlotKeeping&) = delete;

	/** @brief The views whose slots this thread's new resources take, or null. */
	static const BindlessResourceViews* Current() noexcept;

private:
	std::shared_ptr<const BindlessResourceViews> m_views;
	std::shared_ptr<const void> m_owner;  // keeps the slots from being given to others
	const BindlessResourceViews* m_outer = nullptr;
};

/** @brief How many shader-visible slots a resource shares with the one it replaced, and how many it got of its own. */
struct KeptSlotCount {
	uint32_t kept = 0;
	uint32_t fresh = 0;
};

/** @brief The views a resource has not written yet, because their slots are still read as another resource's. */
class KeptSlots {
public:
	using ViewDesc = std::variant<rhi::SrvDesc, rhi::UavDesc, rhi::CbvDesc>;

	void NoteKept(uint32_t slot) { m_waiting.push_back(slot); ++m_count.kept; }
	void NoteFresh() noexcept { ++m_count.fresh; }
	/** @brief Whether the slot waits for Write. Then the view is kept for it, in place of an earlier one for the same slot. */
	bool KeepBack(rhi::Device device, rhi::DescriptorSlot slot, rhi::ResourceHandle resource, const ViewDesc& desc);
	/** @brief Writes the views kept back. Later views of the resource are written at once. */
	void Write();
	const KeptSlotCount& Count() const noexcept { return m_count; }

private:
	struct View {
		rhi::Device device;
		rhi::DescriptorSlot slot;
		rhi::ResourceHandle resource;
		ViewDesc desc;
	};
	std::vector<uint32_t> m_waiting;
	std::vector<View> m_views;
	KeptSlotCount m_count;
};

/**
 * @brief Writes the views that `resource` kept back into the slots it shares. Call it once no submitted list can read them, and before
 * a list that reads the new resource is submitted. Does nothing for a resource that shares no slot. Returns what it shares.
 */
KeptSlotCount WriteKeptSlots(Resource& resource);

} // namespace org
