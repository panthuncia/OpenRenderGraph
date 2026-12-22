#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <rhi.h>

#include "Render/RunRef.h"

// What a command list was given, kept with the recording it describes (OwnedRecordingList::log). A recording that is submitted for
// many frames can then say later what it does, without being recorded again.
namespace org::capture {

// The frame a log was made in: the host's frame number, and the sizes its passes render at. The host gives it (SetStampSource).
struct Stamp {
	uint64_t frame = 0;
	uint32_t renderWidth = 0, renderHeight = 0;
	uint32_t displayWidth = 0, displayHeight = 0;
	bool operator==(const Stamp&) const = default;
};

// A command in a log: one header word (Op | payload words << 8), then the payload.
enum class Op : uint8_t {
	// The recording's passes, by their index in it. A skipped pass records only its barriers.
	Pass,  // index
	SkippedPass,  // index
	EndPass,
	// Work.
	Draw,  // vertices, instances, first vertex, first instance
	DrawIndexed,  // indices, instances, first index, vertex offset, first instance
	Dispatch,  // x, y, z
	DispatchMesh,  // x, y, z
	TraceRays,  // width, height, depth, then per table (ray generation, miss, hit, callable): buffer, offset, size, stride
	TraceRaysIndirect,  // dimensions (buffer, offset), arguments (buffer, offset), then the tables as TraceRays
	ExecuteIndirect,  // signature, arguments (buffer, offset), count (buffer, offset), max count
	Source,  // the next ExecuteIndirect's counts: offset, draw, the host-written block's name
	PreprocessIndirect,  // as ExecuteIndirect
	BuildAccelerationStructure,  // mode, type, flags, destination, source, scratch (buffer, offset), geometries, primitives (or instances)
	CopyAccelerationStructure,  // mode, destination, source
	ClearRenderTarget,  // target view, 4 floats
	ClearDepthStencil,  // target view, 1: depth | 2: stencil, depth, stencil
	ClearUav,  // resource, heap, slot, is float, 4 words
	CopyTexture,  // to: texture, mip, slice, x, y, z; from: the same and width, height, depth
	CopySize,  // of the CopyTexture before it: width, height
	CopyBuffer,  // to: buffer, offset; from: buffer, offset; bytes
	CopyTextureBuffer,  // to texture, texture, buffer, mip, slice, x, y, z, plane, footprint (offset, row pitch, width, height, depth)
	ExecuteLists,  // per list: handle, the serial of its log (0: it has none)
	Other,  // count, name
	Opaque,  // resources, per resource its handle, name
	// State.
	Targets,  // x, y, width, height, contents, 1: has depth; per colour target: view, load, store; the depth target: view, loads and stores, read only
	EndTargets,
	Pipeline,  // handle
	Layout,  // handle
	Heaps,  // resource heap, sampler heap
	PushConstants,  // set, binding, first word, words
	Viewports,  // per viewport: x, y, width, height, min depth, max depth
	Scissors,  // per rectangle: x, y, width, height
	VertexBuffers,  // first slot, then per buffer: buffer, offset, bytes, stride
	IndexBuffer,  // buffer, offset, bytes, format
	Topology,
	StencilRef,
	BlendFactor,  // 4 floats
	// Barriers.
	Barriers,  // textures, buffers, globals, then each (see Recorder::Barriers)
	Count,
};

// How a cut log counts what it left out.
enum class Kind : uint8_t { Draws, Dispatches, Copies, Clears, Builds, Barriers, State, Other, Count };
Kind KindOf(Op op) noexcept;
std::string_view KindName(Kind kind) noexcept;

// One list's commands, complete and immutable.
struct CommandLog {
	uint64_t serial = 0;  // over all logs, in the order their recordings ended
	int64_t madeAt = 0;  // steady_clock, nanoseconds
	Stamp stamp;
	RunRef run{};
	bool kept = false;  // of a recording that later frames submit again
	bool fromStart = true;  // false: the list had commands before the log began
	bool cut = false;  // over its size limit: the rest is in dropped only
	std::array<uint32_t, static_cast<size_t>(Kind::Count)> dropped{};
	uint32_t wordCount = 0;
	std::unique_ptr<const uint32_t[]> words;

	std::span<const uint32_t> Words() const noexcept { return { words.get(), wordCount }; }
	size_t Bytes() const noexcept { return sizeof(CommandLog) + size_t{ wordCount } * 4; }
	~CommandLog();
};
using LogRef = std::shared_ptr<const CommandLog>;

// Visits a log's commands: visit(Op, span of the payload words).
template <class F>
void VisitCommands(const CommandLog& log, F&& visit) {
	const auto words = log.Words();
	for (size_t at = 0; at < words.size();) {
		const uint32_t header = words[at++];
		const size_t count = (std::min<size_t>)(header >> 8, words.size() - at);
		visit(static_cast<Op>(header & 0xFF), words.subspan(at, count));
		at += count;
	}
}

// Takes one list's commands. One thread at a time, as the list. It reuses its storage from one list to the next.
class Recorder final : public rhi::notes::Sink {
public:
	// The words a log holds at most. A kept recording's log lives as long as the recording. Another one's is made only while a
	// capture runs.
	static constexpr uint32_t kKeptWords = 1u << 16;
	static constexpr uint32_t kOnceWords = 1u << 20;

	void Start(RunRef run, bool kept, bool fromStart);
	// The log, or null when nothing was recorded.
	LogRef Finish();
	bool Empty() const noexcept { return m_words.empty() && !m_cut; }

	void BeginPass(uint32_t index) noexcept { Put(Op::Pass, { index }); }
	void SkipPass(uint32_t index) noexcept { Put(Op::SkippedPass, { index }); }
	void FinishPass() noexcept { Put(Op::EndPass, {}); }

	void Pass(const rhi::PassBeginInfo& pass) noexcept override;
	void EndPass() noexcept override { Put(Op::EndTargets, {}); }
	void Area(const rhi::Viewport& viewport) noexcept override { Viewports({ &viewport, 1u }); }
	void Scissor(const rhi::ScissorRect& rect) noexcept override { Scissors({ &rect, 1u }); }
	void Push(const uint32_t* words, uint32_t count) noexcept override { PushConstants(0, 0, 0, words, count); }
	void Dispatch(uint32_t x, uint32_t y, uint32_t z) noexcept override { Put(Op::Dispatch, { x, y, z }); }
	void Indirect() noexcept override {}
	void Source(std::string_view block, uint32_t offset, bool draw) noexcept override;
	void Copy(uint32_t width, uint32_t height) noexcept override { Put(Op::CopySize, { width, height }); }
	void Viewports(rhi::Span<const rhi::Viewport> viewports) noexcept override;
	void Scissors(rhi::Span<const rhi::ScissorRect> rects) noexcept override;
	void PushConstants(uint32_t set, uint32_t binding, uint32_t offset, const uint32_t* words, uint32_t count) noexcept override;
	void ExecuteIndirect(rhi::CommandSignatureHandle signature, rhi::ResourceHandle arguments, uint64_t argumentOffset, rhi::ResourceHandle count,
		uint64_t countOffset, uint32_t maxCount) noexcept override;
	void PreprocessIndirect(rhi::CommandSignatureHandle signature, rhi::ResourceHandle arguments, uint64_t argumentOffset, rhi::ResourceHandle count,
		uint64_t countOffset, uint32_t maxCount) noexcept override;
	void Layout(rhi::PipelineLayoutHandle layout) noexcept override { Put(Op::Layout, { layout.index, layout.generation }); }
	void Pipeline(rhi::PipelineHandle pipeline) noexcept override { Put(Op::Pipeline, { pipeline.index, pipeline.generation }); }
	void Heaps(rhi::DescriptorHeapHandle resources, rhi::DescriptorHeapHandle samplers) noexcept override {
		Put(Op::Heaps, { resources.index, resources.generation, samplers.index, samplers.generation });
	}
	void VertexBuffers(uint32_t first, rhi::Span<const rhi::VertexBufferView> views) noexcept override;
	void IndexBuffer(const rhi::IndexBufferView& view) noexcept override;
	void Topology(rhi::PrimitiveTopology topology) noexcept override { Put(Op::Topology, { static_cast<uint32_t>(topology) }); }
	void StencilRef(uint32_t reference) noexcept override { Put(Op::StencilRef, { reference }); }
	void BlendFactor(const float* rgba) noexcept override;
	void Draw(uint32_t vertices, uint32_t instances, uint32_t firstVertex, uint32_t firstInstance) noexcept override {
		Put(Op::Draw, { vertices, instances, firstVertex, firstInstance });
	}
	void DrawIndexed(uint32_t indices, uint32_t instances, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) noexcept override {
		Put(Op::DrawIndexed, { indices, instances, firstIndex, static_cast<uint32_t>(vertexOffset), firstInstance });
	}
	void DispatchMesh(uint32_t x, uint32_t y, uint32_t z) noexcept override { Put(Op::DispatchMesh, { x, y, z }); }
	void TraceRays(const rhi::RayTracingDispatchDesc& desc) noexcept override;
	void TraceRaysIndirect(const rhi::RayTracingDispatchIndirectDesc& desc) noexcept override;
	void BuildAccelerationStructures(rhi::Span<const rhi::AccelerationStructureBuildDesc> builds) noexcept override;
	void CopyAccelerationStructure(const rhi::AccelerationStructureCopyDesc& desc) noexcept override;
	void ClearRenderTarget(rhi::DescriptorSlot slot, const rhi::ClearValue& value) noexcept override;
	void ClearDepthStencil(rhi::DescriptorSlot slot, bool depth, bool stencil, float depthValue, uint8_t stencilValue) noexcept override;
	void ClearUav(const rhi::UavClearInfo& info, const uint32_t* words, bool isFloat) noexcept override;
	void CopyTexture(const rhi::TextureCopyRegion& to, const rhi::TextureCopyRegion& from) noexcept override;
	void CopyBuffer(rhi::ResourceHandle to, uint64_t toOffset, rhi::ResourceHandle from, uint64_t fromOffset, uint64_t bytes) noexcept override;
	void CopyTextureBuffer(const rhi::BufferTextureCopyFootprint& region, bool toTexture) noexcept override;
	void Barriers(const rhi::BarrierBatch& batch) noexcept override;
	void ExecuteLists(rhi::Span<rhi::CommandList* const> lists) noexcept override;
	void Other(const char* what, uint32_t count) noexcept override;
	void Opaque(const char* what, rhi::Span<const rhi::ResourceHandle> touched) noexcept override;
	// A list of its own: a secondary, or the state source of a preprocess. It has a log while a capture runs (rhi::notes::Lists).
	rhi::notes::Sink* OtherList(const rhi::CommandList& list) noexcept override;

private:
	// The payload's place, or null when the log is cut.
	uint32_t* Make(Op op, size_t words) noexcept;
	void Put(Op op, std::initializer_list<uint32_t> words) noexcept {
		if (auto* to = Make(op, words.size())) std::copy(words.begin(), words.end(), to);
	}
	std::vector<uint32_t> m_words;
	uint32_t m_limit = 0;
	bool m_cut = false;
	bool m_kept = false;
	bool m_fromStart = true;
	RunRef m_run{};
	std::array<uint32_t, static_cast<size_t>(Kind::Count)> m_dropped{};
};

// The host's stamp for a log that ends now. It must return without waiting, on any recording thread. Null: no stamps.
void SetStampSource(Stamp (*source)() noexcept) noexcept;
Stamp CurrentStamp() noexcept;

// Whether kept recordings are logged. On by default. A recording made while it is off has no log.
void SetLogging(bool on) noexcept;
bool Logging() noexcept;
// Whether a capture is taking a frame: then every recording is logged.
bool Armed() noexcept;

// The logs alive now, and every log made since the process began.
struct LogStatistics {
	uint64_t logs = 0, bytes = 0;
	uint64_t made = 0, madeWords = 0, cut = 0;
};
LogStatistics Statistics() noexcept;

// Logs one list on the calling thread, for as long as it lives. Without a log to make it pays two loads.
class ListRecording {
public:
	ListRecording(rhi::CommandListHandle list, RunRef run, bool kept) noexcept;
	~ListRecording();
	ListRecording(const ListRecording&) = delete;
	ListRecording& operator=(const ListRecording&) = delete;
	// Null when the list is not logged.
	Recorder* Log() const noexcept { return m_recorder; }
	LogRef Finish();

private:
	Recorder* m_recorder = nullptr;
	std::unique_ptr<Recorder> m_own;  // a list recorded inside another one's recording on the thread
	rhi::notes::ThreadSink m_previous{};
	bool m_shared = false;  // m_recorder is the thread's
};

}  // namespace org::capture
