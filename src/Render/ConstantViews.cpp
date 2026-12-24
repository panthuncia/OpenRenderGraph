#include "Render/ConstantViews.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Managers/Singletons/DeviceManager.h"
#include "Render/DescriptorHeap.h"
#include "Resources/Buffers/Buffer.h"

namespace org
{

	ConstantViews::ConstantViews(Buffer& buffer, uint32_t bytes) : m_buffer(buffer), m_bytes(bytes) {}

	ConstantViews::~ConstantViews()
	{
		std::vector<std::pair<std::shared_ptr<DescriptorHeap>, UINT>> slots;
		slots.reserve(m_slots.size());
		for (const auto& [_, slot] : m_slots) slots.emplace_back(m_heap, slot);
		DescriptorHeapManager::GetInstance().RetireDescriptorSlots(std::move(slots));
	}

	uint32_t ConstantViews::At(uint64_t offset)
	{
		if (offset % kAlignment || offset >= m_bytes)
			throw std::invalid_argument("A constant buffer view of '" + m_buffer.GetName() + "' cannot start at byte " + std::to_string(offset) + " of " + std::to_string(m_bytes));
		std::scoped_lock lock(m_mutex);
		if (const auto found = m_slots.find(offset); found != m_slots.end())
			return found->second;
		if (!m_heap)
			m_heap = DescriptorHeapManager::GetInstance().GetCBVSRVUAVHeap();
		if (!m_heap)
			throw std::logic_error("A constant buffer view needs the descriptor service");
		const uint32_t slot = m_heap->AllocateDescriptor();
		const rhi::CbvDesc desc{ .byteOffset = offset, .byteSize = static_cast<uint32_t>((std::min<uint64_t>)(m_bytes - offset, kMaxBytes)) };
		if (DeviceManager::GetInstance().GetDevice().CreateConstantBufferView({ m_heap->GetHeap().GetHandle(), slot }, m_buffer.GetAPIResource().GetHandle(), desc) != rhi::Result::Ok) {
			m_heap->ReleaseDescriptor(slot, nullptr);
			throw std::runtime_error("The device made no constant buffer view of '" + m_buffer.GetName() + "' at byte " + std::to_string(offset));
		}
		m_slots.emplace(offset, slot);
		return slot;
	}

}  // namespace org
