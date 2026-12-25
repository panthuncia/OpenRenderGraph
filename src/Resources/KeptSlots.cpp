#include "Resources/KeptSlots.h"

#include "Render/PublicationBindingBundle.h"
#include "Resources/BackedResource.h"
#include "Resources/GloballyIndexedResource.h"

#include <algorithm>
#include <mutex>

namespace org {

namespace {
thread_local const BindlessResourceViews* t_replaced = nullptr;
}

ScopedSlotKeeping::ScopedSlotKeeping(Resource* replaced) : m_outer(t_replaced) {
	if (replaced)
		if (const auto captured = PublicationBindingBundle::Capture(*replaced)) {
			m_views = captured->views;
			m_owner = captured;
		}
	t_replaced = m_views.get();
}

ScopedSlotKeeping::~ScopedSlotKeeping() { t_replaced = m_outer; }

const BindlessResourceViews* ScopedSlotKeeping::Current() noexcept { return t_replaced; }

bool KeptSlots::KeepBack(rhi::Device device, rhi::DescriptorSlot slot, rhi::ResourceHandle resource, const ViewDesc& desc) {
	if (std::ranges::find(m_waiting, slot.index) == m_waiting.end()) return false;
	std::erase_if(m_views, [&](const View& view) { return view.slot.index == slot.index && view.slot.heap.index == slot.heap.index; });
	m_views.push_back({ device, slot, resource, desc });
	return true;
}

void KeptSlots::Write() {
	for (auto& view : m_views) {
		if (const auto* srv = std::get_if<rhi::SrvDesc>(&view.desc))
			(void)view.device.CreateShaderResourceView(view.slot, view.resource, *srv);
		else if (const auto* uav = std::get_if<rhi::UavDesc>(&view.desc))
			(void)view.device.CreateUnorderedAccessView(view.slot, view.resource, *uav);
		else
			(void)view.device.CreateConstantBufferView(view.slot, view.resource, std::get<rhi::CbvDesc>(view.desc));
	}
	m_views.clear();
	m_waiting.clear();
}

KeptSlotCount WriteKeptSlots(Resource& resource) {
	auto* indexed = dynamic_cast<GloballyIndexedResource*>(&resource);
	if (!indexed) return {};
	// A move of the resource's memory gives it other slots, under the same lock.
	std::unique_lock<std::recursive_mutex> lock;
	if (auto* owner = dynamic_cast<BackingVersionOwner*>(&resource))
		if (auto* mutex = owner->BackingMutex()) lock = std::unique_lock(*mutex);
	auto* kept = indexed->SharedSlots();
	if (!kept) return {};
	kept->Write();
	return kept->Count();
}

} // namespace org
