#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace org
{

	class Buffer;
	class DescriptorHeap;

	// The constant buffer views of one host-written buffer (a frame arena chunk, or a dedicated latch block), for shaders that
	// read a latch region as a ConstantBuffer from the descriptor heap.
	//
	// - A view is made the first time a recording asks for its offset. Every later region at that offset uses the same view,
	//   so a view is never rewritten and a buffer has at most one per kAlignment bytes.
	// - A view starts at its offset and reaches kMaxBytes further, or to the buffer's end. The shader's struct says what is read.
	// - The views belong to this object, which the buffer's owner holds. Their descriptor slots are retired with it, once the GPU
	//   reached what was submitted, as the buffer's own view is.
	class ConstantViews
	{
	public:
		static constexpr uint32_t kAlignment = 256;         // a constant buffer view's offset and size (D3D12)
		static constexpr uint32_t kMaxBytes = 64u * 1024u;  // the most a constant buffer view may cover (D3D12)

		// `buffer` outlives this object. `bytes`, a multiple of kAlignment, is its size.
		ConstantViews(Buffer& buffer, uint32_t bytes);
		~ConstantViews();
		ConstantViews(const ConstantViews&) = delete;
		ConstantViews& operator=(const ConstantViews&) = delete;

		// The heap index of the view at `offset`. Throws when the offset is not a multiple of kAlignment or is past the buffer, or when
		// the view cannot be made. Any thread.
		uint32_t At(uint64_t offset);

	private:
		Buffer& m_buffer;
		uint32_t m_bytes;
		std::mutex m_mutex;
		std::shared_ptr<DescriptorHeap> m_heap;          // the slots' heap, set with the first view
		std::unordered_map<uint64_t, uint32_t> m_slots;  // by offset
	};

}  // namespace org
