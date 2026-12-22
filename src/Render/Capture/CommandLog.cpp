#include "Render/Capture/CommandLog.h"

#include "Render/Capture/Journal.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>

namespace org::capture {

namespace {
std::atomic<bool> s_logging{ true };
std::atomic<Stamp (*)() noexcept> s_stamp{ nullptr };
std::atomic<uint64_t> s_serial{ 0 }, s_logs{ 0 }, s_bytes{ 0 }, s_madeWords{ 0 }, s_cut{ 0 };

struct ThreadRecorder {
	Recorder recorder;
	bool busy = false;
};
ThreadRecorder& ThreadsRecorder() {
	thread_local ThreadRecorder recorder;
	return recorder;
}

uint32_t* PutHandle(uint32_t* to, auto handle) noexcept {
	*to++ = handle.index;
	*to++ = handle.generation;
	return to;
}
uint32_t* Put64(uint32_t* to, uint64_t value) noexcept {
	*to++ = static_cast<uint32_t>(value);
	*to++ = static_cast<uint32_t>(value >> 32);
	return to;
}
size_t NameWords(std::string_view name) noexcept { return (name.size() + 3) / 4; }
void PutName(uint32_t* to, std::string_view name) noexcept {
	const size_t words = NameWords(name);
	if (!words) return;
	to[words - 1] = 0;
	std::memcpy(to, name.data(), name.size());
}

// A render target or depth target: the texture its view names now, the view's format, first mip, first slice and slices. The view's
// slot may be written again before anyone reads the log, so the log keeps the view.
constexpr size_t kViewWords = 6;
uint32_t* PutView(uint32_t* to, rhi::DescriptorSlot slot, rhi::ResourceHandle known) noexcept {
	rhi::notes::ViewNote view;
	if (!rhi::notes::Find(slot, view)) {
		view = {};
		view.resourceIndex = known.index;
		view.resourceGeneration = known.generation;
	}
	*to++ = view.resourceIndex;
	*to++ = view.resourceGeneration;
	*to++ = view.format;
	*to++ = view.a;
	*to++ = view.c;
	*to++ = view.d;
	return to;
}
constexpr size_t kTableWords = 8;
uint32_t* PutTable(uint32_t* to, const rhi::RayTracingShaderTableRegion& table) noexcept {
	to = PutHandle(to, table.buffer);
	to = Put64(to, table.offset);
	to = Put64(to, table.size);
	return Put64(to, table.stride);
}
}  // namespace

Kind KindOf(Op op) noexcept {
	switch (op) {
	case Op::Draw:
	case Op::DrawIndexed:
	case Op::DispatchMesh:
	case Op::ExecuteIndirect: return Kind::Draws;
	case Op::Dispatch:
	case Op::TraceRays:
	case Op::TraceRaysIndirect: return Kind::Dispatches;
	case Op::CopyTexture:
	case Op::CopyBuffer:
	case Op::CopyTextureBuffer: return Kind::Copies;
	case Op::ClearRenderTarget:
	case Op::ClearDepthStencil:
	case Op::ClearUav: return Kind::Clears;
	case Op::BuildAccelerationStructure:
	case Op::CopyAccelerationStructure: return Kind::Builds;
	case Op::Barriers: return Kind::Barriers;
	case Op::ExecuteLists:
	case Op::Other:
	case Op::Opaque: return Kind::Other;
	default: return Kind::State;
	}
}
std::string_view KindName(Kind kind) noexcept {
	constexpr std::string_view kNames[]{ "draws", "dispatches", "copies", "clears", "builds", "barriers", "state", "other" };
	return kNames[static_cast<size_t>(kind)];
}

CommandLog::~CommandLog() {
	s_logs.fetch_sub(1, std::memory_order_relaxed);
	s_bytes.fetch_sub(Bytes(), std::memory_order_relaxed);
}

void SetStampSource(Stamp (*source)() noexcept) noexcept { s_stamp.store(source, std::memory_order_release); }
Stamp CurrentStamp() noexcept {
	const auto source = s_stamp.load(std::memory_order_acquire);
	return source ? source() : Stamp{};
}
void SetLogging(bool on) noexcept { s_logging.store(on, std::memory_order_relaxed); }
bool Logging() noexcept { return s_logging.load(std::memory_order_relaxed); }
LogStatistics Statistics() noexcept {
	return { s_logs.load(std::memory_order_relaxed), s_bytes.load(std::memory_order_relaxed), s_serial.load(std::memory_order_relaxed),
		s_madeWords.load(std::memory_order_relaxed), s_cut.load(std::memory_order_relaxed) };
}

void Recorder::Start(RunRef run, bool kept, bool fromStart) {
	m_words.clear();
	m_limit = kept ? kKeptWords : kOnceWords;
	m_cut = false;
	m_kept = kept;
	m_fromStart = fromStart;
	m_run = run;
	m_dropped = {};
}

LogRef Recorder::Finish() {
	if (Empty()) return {};
	auto log = std::make_shared<CommandLog>();
	auto words = std::make_unique_for_overwrite<uint32_t[]>(m_words.size());
	std::copy(m_words.begin(), m_words.end(), words.get());
	log->serial = s_serial.fetch_add(1, std::memory_order_relaxed) + 1;
	log->madeAt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	log->stamp = CurrentStamp();
	log->run = m_run;
	log->kept = m_kept;
	log->fromStart = m_fromStart;
	log->cut = m_cut;
	log->dropped = m_dropped;
	log->wordCount = static_cast<uint32_t>(m_words.size());
	log->words = std::move(words);
	s_logs.fetch_add(1, std::memory_order_relaxed);
	s_bytes.fetch_add(log->Bytes(), std::memory_order_relaxed);
	s_madeWords.fetch_add(log->wordCount, std::memory_order_relaxed);
	if (m_cut) s_cut.fetch_add(1, std::memory_order_relaxed);
	return log;
}

uint32_t* Recorder::Make(Op op, size_t words) noexcept {
	const size_t at = m_words.size();
	// After the first command that did not fit nothing goes in, so a log never has a gap.
	if (m_cut || at + words + 1 > m_limit) {
		m_cut = true;
		++m_dropped[static_cast<size_t>(KindOf(op))];
		return nullptr;
	}
	m_words.resize(at + words + 1);
	m_words[at] = static_cast<uint32_t>(op) | static_cast<uint32_t>(words << 8);
	return m_words.data() + at + 1;
}

void Recorder::Pass(const rhi::PassBeginInfo& pass) noexcept {
	auto* to = Make(Op::Targets, 6 + pass.colors.size * (kViewWords + 2) + (pass.depth ? kViewWords + 2 : 0));
	if (!to) return;
	*to++ = pass.x;
	*to++ = pass.y;
	*to++ = pass.width;
	*to++ = pass.height;
	*to++ = static_cast<uint32_t>(pass.contents);
	*to++ = pass.depth ? 1 : 0;
	for (const auto& color : pass.colors) {
		to = PutView(to, color.rtv, color.resource);
		*to++ = static_cast<uint32_t>(color.loadOp);
		*to++ = static_cast<uint32_t>(color.storeOp);
	}
	if (!pass.depth) return;
	const auto& depth = *pass.depth;
	to = PutView(to, depth.dsv, depth.resource);
	*to++ = static_cast<uint32_t>(depth.depthLoad) | static_cast<uint32_t>(depth.depthStore) << 8 | static_cast<uint32_t>(depth.stencilLoad) << 16 |
		static_cast<uint32_t>(depth.stencilStore) << 24;
	*to++ = depth.readOnly;
}

void Recorder::Source(std::string_view block, uint32_t offset, bool draw) noexcept {
	auto* to = Make(Op::Source, 2 + NameWords(block));
	if (!to) return;
	*to++ = offset;
	*to++ = draw;
	PutName(to, block);
}

void Recorder::Viewports(rhi::Span<const rhi::Viewport> viewports) noexcept {
	auto* to = Make(Op::Viewports, size_t{ viewports.size } * 6);
	if (!to) return;
	for (const auto& view : viewports)
		for (const float value : { view.x, view.y, view.width, view.height, view.minDepth, view.maxDepth }) *to++ = std::bit_cast<uint32_t>(value);
}
void Recorder::Scissors(rhi::Span<const rhi::ScissorRect> rects) noexcept {
	auto* to = Make(Op::Scissors, size_t{ rects.size } * 4);
	if (!to) return;
	for (const auto& rect : rects) {
		*to++ = static_cast<uint32_t>(rect.x);
		*to++ = static_cast<uint32_t>(rect.y);
		*to++ = static_cast<uint32_t>(rect.width);
		*to++ = static_cast<uint32_t>(rect.height);
	}
}
void Recorder::PushConstants(uint32_t set, uint32_t binding, uint32_t offset, const uint32_t* words, uint32_t count) noexcept {
	auto* to = Make(Op::PushConstants, size_t{ count } + 3);
	if (!to) return;
	*to++ = set;
	*to++ = binding;
	*to++ = offset;
	std::memcpy(to, words, size_t{ count } * 4);
}
void Recorder::ExecuteIndirect(rhi::CommandSignatureHandle signature, rhi::ResourceHandle arguments, uint64_t argumentOffset, rhi::ResourceHandle count,
	uint64_t countOffset, uint32_t maxCount) noexcept {
	Put(Op::ExecuteIndirect, { signature.index, signature.generation, arguments.index, arguments.generation, static_cast<uint32_t>(argumentOffset),
		static_cast<uint32_t>(argumentOffset >> 32), count.index, count.generation, static_cast<uint32_t>(countOffset), static_cast<uint32_t>(countOffset >> 32), maxCount });
}
void Recorder::PreprocessIndirect(rhi::CommandSignatureHandle signature, rhi::ResourceHandle arguments, uint64_t argumentOffset, rhi::ResourceHandle count,
	uint64_t countOffset, uint32_t maxCount) noexcept {
	Put(Op::PreprocessIndirect, { signature.index, signature.generation, arguments.index, arguments.generation, static_cast<uint32_t>(argumentOffset),
		static_cast<uint32_t>(argumentOffset >> 32), count.index, count.generation, static_cast<uint32_t>(countOffset), static_cast<uint32_t>(countOffset >> 32), maxCount });
}
void Recorder::VertexBuffers(uint32_t first, rhi::Span<const rhi::VertexBufferView> views) noexcept {
	auto* to = Make(Op::VertexBuffers, 1 + size_t{ views.size } * 6);
	if (!to) return;
	*to++ = first;
	for (const auto& view : views) {
		to = Put64(PutHandle(to, view.buffer), view.offset);
		*to++ = view.sizeBytes;
		*to++ = view.stride;
	}
}
void Recorder::IndexBuffer(const rhi::IndexBufferView& view) noexcept {
	Put(Op::IndexBuffer, { view.buffer.index, view.buffer.generation, static_cast<uint32_t>(view.offset), static_cast<uint32_t>(view.offset >> 32), view.sizeBytes,
		static_cast<uint32_t>(view.format) });
}
void Recorder::BlendFactor(const float* rgba) noexcept {
	if (auto* to = Make(Op::BlendFactor, 4)) std::memcpy(to, rgba, 16);
}
void Recorder::TraceRays(const rhi::RayTracingDispatchDesc& desc) noexcept {
	auto* to = Make(Op::TraceRays, 3 + 4 * kTableWords);
	if (!to) return;
	*to++ = desc.width;
	*to++ = desc.height;
	*to++ = desc.depth;
	for (const auto* table : { &desc.rayGenerationShaderTable, &desc.missShaderTable, &desc.hitGroupTable, &desc.callableShaderTable }) to = PutTable(to, *table);
}
void Recorder::TraceRaysIndirect(const rhi::RayTracingDispatchIndirectDesc& desc) noexcept {
	auto* to = Make(Op::TraceRaysIndirect, 8 + 4 * kTableWords);
	if (!to) return;
	to = Put64(PutHandle(to, desc.dimensionsBuffer.buffer), desc.dimensionsBuffer.offset);
	to = Put64(PutHandle(to, desc.dispatchRaysDescBuffer.buffer), desc.dispatchRaysDescBuffer.offset);
	for (const auto* table : { &desc.rayGenerationShaderTable, &desc.missShaderTable, &desc.hitGroupTable, &desc.callableShaderTable }) to = PutTable(to, *table);
}
void Recorder::BuildAccelerationStructures(rhi::Span<const rhi::AccelerationStructureBuildDesc> builds) noexcept {
	for (const auto& build : builds) {
		uint64_t primitives = 0;
		for (const auto& geometry : build.inputs.geometries)
			switch (geometry.type) {
			case rhi::RayTracingGeometryType::Triangles:
				primitives += (geometry.triangles.indexCount ? geometry.triangles.indexCount : geometry.triangles.vertexCount) / 3;
				break;
			case rhi::RayTracingGeometryType::Instances: primitives += geometry.instances.count; break;
			default: primitives += geometry.aabbs.count; break;
			}
		Put(Op::BuildAccelerationStructure, { static_cast<uint32_t>(build.mode), static_cast<uint32_t>(build.inputs.type), static_cast<uint32_t>(build.inputs.flags),
			build.destination.index, build.destination.generation, build.source.index, build.source.generation, build.scratch.buffer.index, build.scratch.buffer.generation,
			static_cast<uint32_t>(build.scratch.offset), static_cast<uint32_t>(build.scratch.offset >> 32), build.inputs.geometries.size, static_cast<uint32_t>(primitives) });
	}
}
void Recorder::CopyAccelerationStructure(const rhi::AccelerationStructureCopyDesc& desc) noexcept {
	Put(Op::CopyAccelerationStructure, { static_cast<uint32_t>(desc.mode), desc.destination.index, desc.destination.generation, desc.source.index, desc.source.generation });
}
void Recorder::ClearRenderTarget(rhi::DescriptorSlot slot, const rhi::ClearValue& value) noexcept {
	auto* to = Make(Op::ClearRenderTarget, kViewWords + 4);
	if (!to) return;
	std::memcpy(PutView(to, slot, {}), value.rgba, 16);
}
void Recorder::ClearDepthStencil(rhi::DescriptorSlot slot, bool depth, bool stencil, float depthValue, uint8_t stencilValue) noexcept {
	auto* to = Make(Op::ClearDepthStencil, kViewWords + 3);
	if (!to) return;
	to = PutView(to, slot, {});
	*to++ = (depth ? 1u : 0u) | (stencil ? 2u : 0u);
	*to++ = std::bit_cast<uint32_t>(depthValue);
	*to++ = stencilValue;
}
void Recorder::ClearUav(const rhi::UavClearInfo& info, const uint32_t* words, bool isFloat) noexcept {
	const auto resource = info.resource.GetHandle();
	Put(Op::ClearUav, { resource.index, resource.generation, info.shaderVisible.heap.index, info.shaderVisible.index, isFloat, words[0], words[1], words[2], words[3] });
}
void Recorder::CopyTexture(const rhi::TextureCopyRegion& to, const rhi::TextureCopyRegion& from) noexcept {
	Put(Op::CopyTexture, { to.texture.index, to.texture.generation, to.mip, to.arraySlice, to.x, to.y, to.z, from.texture.index, from.texture.generation, from.mip,
		from.arraySlice, from.x, from.y, from.z, from.width, from.height, from.depth });
}
void Recorder::CopyBuffer(rhi::ResourceHandle to, uint64_t toOffset, rhi::ResourceHandle from, uint64_t fromOffset, uint64_t bytes) noexcept {
	auto* at = Make(Op::CopyBuffer, 10);
	if (!at) return;
	at = Put64(PutHandle(at, to), toOffset);
	at = Put64(PutHandle(at, from), fromOffset);
	Put64(at, bytes);
}
void Recorder::CopyTextureBuffer(const rhi::BufferTextureCopyFootprint& region, bool toTexture) noexcept {
	const auto& footprint = region.footprint;
	Put(Op::CopyTextureBuffer, { toTexture, region.texture.index, region.texture.generation, region.buffer.index, region.buffer.generation, region.mip, region.arraySlice,
		region.x, region.y, region.z, region.plane, static_cast<uint32_t>(footprint.offset), static_cast<uint32_t>(uint64_t{ footprint.offset } >> 32),
		static_cast<uint32_t>(footprint.rowPitch), footprint.width, footprint.height, footprint.depth });
}
void Recorder::Barriers(const rhi::BarrierBatch& batch) noexcept {
	auto* to = Make(Op::Barriers, 3 + size_t{ batch.textures.size } * 9 + size_t{ batch.buffers.size } * 11 + size_t{ batch.globals.size } * 4);
	if (!to) return;
	*to++ = batch.textures.size;
	*to++ = batch.buffers.size;
	*to++ = batch.globals.size;
	const auto capped = [](uint32_t value, uint32_t most) { return (std::min)(value, most); };
	const auto flags = [](const auto& barrier) {
		return (barrier.discard ? 1u : 0u) | static_cast<uint32_t>(barrier.externalOwnership) << 1 | static_cast<uint32_t>(barrier.queueOwnership) << 3 |
			static_cast<uint32_t>(barrier.ownershipPeer) << 5;
	};
	const auto scopes = [&](const auto& barrier) {
		*to++ = static_cast<uint32_t>(barrier.beforeSync);
		*to++ = static_cast<uint32_t>(barrier.afterSync);
		*to++ = static_cast<uint32_t>(barrier.beforeAccess);
		*to++ = static_cast<uint32_t>(barrier.afterAccess);
	};
	for (const auto& barrier : batch.textures) {
		const auto& range = barrier.range;
		to = PutHandle(to, barrier.texture);
		*to++ = capped(range.baseMip, 0xFF) | capped(range.mipCount, 0xFF) << 8 | capped(range.baseLayer, 0xFFFF) << 16;
		*to++ = capped(range.layerCount, 0xFFFF) | capped(range.basePlane, 0xFF) << 16 | capped(range.planeCount, 0xFF) << 24;
		scopes(barrier);
		*to++ = static_cast<uint32_t>(barrier.beforeLayout) | static_cast<uint32_t>(barrier.afterLayout) << 8 | flags(barrier) << 16;
	}
	for (const auto& barrier : batch.buffers) {
		to = PutHandle(to, barrier.buffer);
		to = Put64(to, barrier.offset);
		to = Put64(to, barrier.size);
		scopes(barrier);
		*to++ = flags(barrier);
	}
	for (const auto& barrier : batch.globals) scopes(barrier);
}
void Recorder::ExecuteLists(rhi::Span<rhi::CommandList* const> lists) noexcept {
	auto* to = Make(Op::ExecuteLists, size_t{ lists.size } * 3);
	if (!to) return;
	for (const auto* list : lists) {
		const auto handle = list ? list->GetHandle() : rhi::CommandListHandle{};
		to = PutHandle(to, handle);
		*to++ = static_cast<uint32_t>(SerialOf(handle));
	}
}
void Recorder::Other(const char* what, uint32_t count) noexcept {
	const std::string_view name(what ? what : "");
	auto* to = Make(Op::Other, 1 + NameWords(name));
	if (!to) return;
	*to++ = count;
	PutName(to, name);
}
void Recorder::Opaque(const char* what, rhi::Span<const rhi::ResourceHandle> touched) noexcept {
	const std::string_view name(what ? what : "");
	auto* to = Make(Op::Opaque, 1 + size_t{ touched.size } * 2 + NameWords(name));
	if (!to) return;
	*to++ = touched.size;
	for (const auto resource : touched) to = PutHandle(to, resource);
	PutName(to, name);
}
rhi::notes::Sink* Recorder::OtherList(const rhi::CommandList& list) noexcept {
	auto* const lists = rhi::notes::Lists().load(std::memory_order_acquire);
	return lists ? lists->Of(list) : nullptr;
}

ListRecording::ListRecording(rhi::CommandListHandle list, RunRef run, bool kept) noexcept {
	if (!(kept && Logging()) && !Armed()) return;
	auto& thread = ThreadsRecorder();
	if (!thread.busy) {
		thread.busy = m_shared = true;
		m_recorder = &thread.recorder;
	} else {
		m_own = std::make_unique<Recorder>();
		m_recorder = m_own.get();
	}
	m_recorder->Start(run, kept, true);
	m_previous = rhi::notes::Thread();
	rhi::notes::Thread() = { m_recorder, list };
}
ListRecording::~ListRecording() {
	if (!m_recorder) return;
	rhi::notes::Thread() = m_previous;
	if (m_shared) ThreadsRecorder().busy = false;
}
LogRef ListRecording::Finish() { return m_recorder ? m_recorder->Finish() : LogRef{}; }

}  // namespace org::capture
