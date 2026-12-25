#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <span>
#include <string_view>

#include <rhi_notes.h>

namespace org {

// A host's observer of what its passes record (rhi::notes): group counts, areas and constants, pass by pass. A recording kept across
// frames says what it was given only while it is recorded, so a host that wants to know later installs its observer before the graphs run.
// Without an observer a pass pays one load.
class PassNotes {
public:
	// The list the next Begin's pass is recorded into, in the state the pass finds it. An observer may add to it here and in End.
	virtual void List(const rhi::CommandList&) noexcept {}
	// A pass is about to be recorded on this thread. live: at execution, so it may skip runs. kept: the recording may be submitted
	// again for later runs. Returns the sink of its commands, or null to leave this recording out.
	virtual rhi::notes::Sink* Begin(std::string_view pass, bool live, bool kept) noexcept = 0;
	// The pass returned by the last Begin on this thread is recorded.
	virtual void End(rhi::notes::Sink* sink) noexcept = 0;

	// Whether Ran is wanted now.
	virtual bool WantsRuns() noexcept = 0;
	// A live pass runs in the execution being submitted, from a list recorded for it or a kept one.
	virtual void Ran(std::string_view pass) noexcept = 0;

	static constexpr uint32_t kMostObservers = 4;
	// Adds an observer. It must outlive every recording thread. Call it before the graphs run: from then on the observers are only
	// read. Returns false when there are kMostObservers already.
	static bool Add(PassNotes* observer) noexcept {
		auto& list = All();
		const uint32_t count = list.count.load(std::memory_order_relaxed);
		if (!observer || count == kMostObservers) return false;
		list.observers[count] = observer;
		list.count.store(count + 1, std::memory_order_release);
		return true;
	}
	static std::span<PassNotes* const> Observers() noexcept {
		const auto& list = All();
		return { list.observers.data(), list.count.load(std::memory_order_acquire) };
	}

	// One pass's recording: its commands go to every observer that wants them, and to the sink the thread had before (the list's log).
	class Scope {
	public:
		Scope(const rhi::CommandList& commands, std::string_view pass, bool live, bool kept) noexcept {
			const auto observers = Observers();
			if (observers.empty()) return;
			for (auto* observer : observers) {
				observer->List(commands);
				if (auto* sink = observer->Begin(pass, live, kept)) {
					m_owners[m_count] = observer;
					m_tee.sinks[m_count++] = sink;
				}
			}
			if (!m_count) return;
			m_previous = rhi::notes::Thread();
			m_tee.count = m_count;
			m_tee.list = m_previous.sink;
			rhi::notes::Thread() = { &m_tee, m_previous.list };
		}
		~Scope() {
			if (!m_count) return;
			rhi::notes::Thread() = m_previous;
			for (uint32_t i = 0; i < m_count; ++i) m_owners[i]->End(m_tee.sinks[i]);
		}
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		// Tells each sink the same.
		struct Tee final : rhi::notes::Sink {
			std::array<rhi::notes::Sink*, kMostObservers> sinks{};
			uint32_t count = 0;
			rhi::notes::Sink* list = nullptr;  // the log of the scope's list, or null
			rhi::notes::Sink* other = nullptr;  // for the next command only (OtherList)
			bool forOther = false;

			template <class F>
			void Each(F&& tell) noexcept {
				auto* const log = forOther ? other : list;
				forOther = false;
				if (log) tell(*log);
				for (uint32_t i = 0; i < count; ++i) tell(*sinks[i]);
			}
			// Asked just before a command of a list that is not the scope's. The command goes to that list's own log, and to the
			// observers like any other.
			rhi::notes::Sink* OtherList(const rhi::CommandList& a) noexcept override {
				other = list ? list->OtherList(a) : nullptr;
				forOther = true;
				return this;
			}

			void Pass(const rhi::PassBeginInfo& a) noexcept override { Each([&](auto& s) { s.Pass(a); }); }
			void EndPass() noexcept override { Each([](auto& s) { s.EndPass(); }); }
			void Area(const rhi::Viewport& a) noexcept override { Each([&](auto& s) { s.Area(a); }); }
			void Scissor(const rhi::ScissorRect& a) noexcept override { Each([&](auto& s) { s.Scissor(a); }); }
			void Push(const uint32_t* a, uint32_t b) noexcept override { Each([&](auto& s) { s.Push(a, b); }); }
			void Dispatch(uint32_t a, uint32_t b, uint32_t c) noexcept override { Each([&](auto& s) { s.Dispatch(a, b, c); }); }
			void Indirect() noexcept override { Each([](auto& s) { s.Indirect(); }); }
			void Source(std::string_view a, uint32_t b, bool c) noexcept override { Each([&](auto& s) { s.Source(a, b, c); }); }
			void Copy(uint32_t a, uint32_t b) noexcept override { Each([&](auto& s) { s.Copy(a, b); }); }
			void Viewports(rhi::Span<const rhi::Viewport> a) noexcept override { Each([&](auto& s) { s.Viewports(a); }); }
			void Scissors(rhi::Span<const rhi::ScissorRect> a) noexcept override { Each([&](auto& s) { s.Scissors(a); }); }
			void PushConstants(uint32_t a, uint32_t b, uint32_t c, const uint32_t* d, uint32_t e) noexcept override {
				Each([&](auto& s) { s.PushConstants(a, b, c, d, e); });
			}
			void ExecuteIndirect(rhi::CommandSignatureHandle a, rhi::ResourceHandle b, uint64_t c, rhi::ResourceHandle d, uint64_t e, uint32_t f) noexcept override {
				Each([&](auto& s) { s.ExecuteIndirect(a, b, c, d, e, f); });
			}
			void PreprocessIndirect(rhi::CommandSignatureHandle a, rhi::ResourceHandle b, uint64_t c, rhi::ResourceHandle d, uint64_t e, uint32_t f) noexcept override {
				Each([&](auto& s) { s.PreprocessIndirect(a, b, c, d, e, f); });
			}
			void Layout(rhi::PipelineLayoutHandle a) noexcept override { Each([&](auto& s) { s.Layout(a); }); }
			void Pipeline(rhi::PipelineHandle a) noexcept override { Each([&](auto& s) { s.Pipeline(a); }); }
			void Heaps(rhi::DescriptorHeapHandle a, rhi::DescriptorHeapHandle b) noexcept override { Each([&](auto& s) { s.Heaps(a, b); }); }
			void VertexBuffers(uint32_t a, rhi::Span<const rhi::VertexBufferView> b) noexcept override { Each([&](auto& s) { s.VertexBuffers(a, b); }); }
			void IndexBuffer(const rhi::IndexBufferView& a) noexcept override { Each([&](auto& s) { s.IndexBuffer(a); }); }
			void Topology(rhi::PrimitiveTopology a) noexcept override { Each([&](auto& s) { s.Topology(a); }); }
			void StencilRef(uint32_t a) noexcept override { Each([&](auto& s) { s.StencilRef(a); }); }
			void BlendFactor(const float* a) noexcept override { Each([&](auto& s) { s.BlendFactor(a); }); }
			void Draw(uint32_t a, uint32_t b, uint32_t c, uint32_t d) noexcept override { Each([&](auto& s) { s.Draw(a, b, c, d); }); }
			void DrawIndexed(uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e) noexcept override { Each([&](auto& s) { s.DrawIndexed(a, b, c, d, e); }); }
			void DispatchMesh(uint32_t a, uint32_t b, uint32_t c) noexcept override { Each([&](auto& s) { s.DispatchMesh(a, b, c); }); }
			void TraceRays(const rhi::RayTracingDispatchDesc& a) noexcept override { Each([&](auto& s) { s.TraceRays(a); }); }
			void TraceRaysIndirect(const rhi::RayTracingDispatchIndirectDesc& a) noexcept override { Each([&](auto& s) { s.TraceRaysIndirect(a); }); }
			void BuildAccelerationStructures(rhi::Span<const rhi::AccelerationStructureBuildDesc> a) noexcept override {
				Each([&](auto& s) { s.BuildAccelerationStructures(a); });
			}
			void CopyAccelerationStructure(const rhi::AccelerationStructureCopyDesc& a) noexcept override { Each([&](auto& s) { s.CopyAccelerationStructure(a); }); }
			void ClearRenderTarget(rhi::DescriptorSlot a, const rhi::ClearValue& b) noexcept override { Each([&](auto& s) { s.ClearRenderTarget(a, b); }); }
			void ClearDepthStencil(rhi::DescriptorSlot a, bool b, bool c, float d, uint8_t e) noexcept override { Each([&](auto& s) { s.ClearDepthStencil(a, b, c, d, e); }); }
			void ClearUav(const rhi::UavClearInfo& a, const uint32_t* b, bool c) noexcept override { Each([&](auto& s) { s.ClearUav(a, b, c); }); }
			void CopyTexture(const rhi::TextureCopyRegion& a, const rhi::TextureCopyRegion& b) noexcept override { Each([&](auto& s) { s.CopyTexture(a, b); }); }
			void CopyBuffer(rhi::ResourceHandle a, uint64_t b, rhi::ResourceHandle c, uint64_t d, uint64_t e) noexcept override {
				Each([&](auto& s) { s.CopyBuffer(a, b, c, d, e); });
			}
			void CopyTextureBuffer(const rhi::BufferTextureCopyFootprint& a, bool b) noexcept override { Each([&](auto& s) { s.CopyTextureBuffer(a, b); }); }
			void Barriers(const rhi::BarrierBatch& a) noexcept override { Each([&](auto& s) { s.Barriers(a); }); }
			void ExecuteLists(rhi::Span<rhi::CommandList* const> a) noexcept override { Each([&](auto& s) { s.ExecuteLists(a); }); }
			void Other(const char* a, uint32_t b) noexcept override { Each([&](auto& s) { s.Other(a, b); }); }
			void Opaque(const char* a, rhi::Span<const rhi::ResourceHandle> b) noexcept override { Each([&](auto& s) { s.Opaque(a, b); }); }
		};
		std::array<PassNotes*, kMostObservers> m_owners{};
		uint32_t m_count = 0;
		Tee m_tee;
		rhi::notes::ThreadSink m_previous{};
	};

protected:
	~PassNotes() = default;

private:
	struct List {
		std::array<PassNotes*, kMostObservers> observers{};
		std::atomic<uint32_t> count{ 0 };
	};
	static List& All() noexcept {
		static constinit List list{};
		return list;
	}
};

}  // namespace org
