#include "OpenRenderGraph/Capture.h"

#include "../JsonWriter.h"
#include "../RenderGraph/ScheduleTraceBuild.h"
#include "Names.h"
#include "OpenRenderGraph/GraphHost.h"
#include "Render/Capture/Journal.h"

#include <rhi_helpers.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <set>
#include <thread>
#include <unordered_map>

namespace org::capture {

namespace {

constexpr uint32_t kFormatVersion = 1;

// Handles are written "index:generation", which names one object over the process's life. An invalid one is null.
template <class H>
std::string Id(H handle) {
	return std::format("{}:{}", handle.index, handle.generation);
}
template <class H>
void WriteId(JsonWriter& json, H handle) {
	if (handle.valid()) json.WriteString(Id(handle));
	else json.WriteNull();
}
void Field(JsonWriter& json, std::string_view key, std::string_view value) {
	json.Key(key);
	json.WriteString(value);
}
void Field(JsonWriter& json, std::string_view key, uint64_t value) {
	json.Key(key);
	json.WriteNumber(value);
}
void Flag(JsonWriter& json, std::string_view key, bool value) {
	json.Key(key);
	json.WriteBool(value);
}
void WriteRun(JsonWriter& json, const RunRef& run) {
	json.BeginObject();
	Field(json, "lease", run.lease);
	Field(json, "generation", run.generation);
	json.Key("copy");
	json.WriteIndex(run.copy);
	json.EndObject();
}

// Reads a command's payload in order.
struct Words {
	std::span<const uint32_t> words;
	size_t at = 0;
	uint32_t U() noexcept { return at < words.size() ? words[at++] : 0; }
	int32_t I() noexcept { return static_cast<int32_t>(U()); }
	float F() noexcept { return std::bit_cast<float>(U()); }
	uint64_t U64() noexcept {
		const uint64_t low = U();
		return low | uint64_t{ U() } << 32;
	}
	template <class H>
	H Handle() noexcept {
		H handle{};
		handle.index = U();
		handle.generation = U();
		return handle;
	}
	std::string Name() const {
		if (at >= words.size()) return {};
		const auto* text = reinterpret_cast<const char*>(words.data() + at);
		return std::string(text, strnlen(text, (words.size() - at) * 4));
	}
};

const char* IndirectKindName(uint8_t kind) {
	constexpr const char* kNames[]{ "draw", "draw-indexed", "dispatch", "vertex-buffer", "index-buffer", "constant", "constant-buffer", "shader-resource", "unordered-access",
		"dispatch-rays", "dispatch-mesh", "incrementing-constant", "pipeline-index" };
	return kind < std::size(kNames) ? kNames[kind] : "?";
}
const char* TypeName(rhi::ResourceType type) {
	switch (type) {
	case rhi::ResourceType::Buffer: return "buffer";
	case rhi::ResourceType::Texture1D: return "texture1d";
	case rhi::ResourceType::Texture2D: return "texture2d";
	case rhi::ResourceType::Texture3D: return "texture3d";
	case rhi::ResourceType::AccelerationStructure: return "acceleration-structure";
	default: return "unknown";
	}
}
const char* QueueName(rhi::QueueKind kind) { return kind == rhi::QueueKind::Graphics ? "graphics" : kind == rhi::QueueKind::Compute ? "compute" : "copy"; }
const char* StageName(uint32_t stage) {
	constexpr const char* kNames[]{ "vertex", "pixel", "compute", "mesh", "task", "raygen", "miss", "closest-hit", "any-hit", "intersection", "callable" };
	const auto bit = static_cast<size_t>(std::countr_zero(stage));
	return bit < std::size(kNames) ? kNames[bit] : "?";
}

void WriteBuffer(JsonWriter& json, std::string_view key, rhi::ResourceHandle buffer, uint64_t offset) {
	json.Key(key);
	if (!buffer.valid()) return json.WriteNull();
	json.BeginObject();
	json.Key("buffer");
	WriteId(json, buffer);
	Field(json, "offset", offset);
	json.EndObject();
}
void WriteView(JsonWriter& json, Words& words) {
	const auto resource = words.Handle<rhi::ResourceHandle>();
	json.Key("resource");
	WriteId(json, resource);
	const uint32_t format = words.U();
	if (format) Field(json, "format", FormatName(format));
	Field(json, "mip", words.U());
	Field(json, "slice", words.U());
	Field(json, "slices", words.U());
}
void WriteTables(JsonWriter& json, Words& words) {
	json.Key("tables");
	json.BeginObject();
	for (const char* name : { "raygen", "miss", "hit", "callable" }) {
		const auto buffer = words.Handle<rhi::ResourceHandle>();
		const uint64_t offset = words.U64(), size = words.U64(), stride = words.U64();
		if (!buffer.valid()) continue;
		json.Key(name);
		json.BeginObject();
		json.Key("buffer");
		WriteId(json, buffer);
		Field(json, "offset", offset);
		Field(json, "bytes", size);
		Field(json, "stride", stride);
		json.EndObject();
	}
	json.EndObject();
}
void WriteIndirect(JsonWriter& json, Words& words) {
	const auto signature = words.Handle<rhi::CommandSignatureHandle>();
	const auto arguments = words.Handle<rhi::ResourceHandle>();
	const uint64_t argumentOffset = words.U64();
	const auto count = words.Handle<rhi::ResourceHandle>();
	const uint64_t countOffset = words.U64();
	const uint32_t most = words.U();
	json.Key("signature");
	json.BeginObject();
	json.Key("id");
	WriteId(json, signature);
	rhi::notes::SignatureNote note;
	if (rhi::notes::Find(signature, note)) {
		Field(json, "stride", note.stride);
		json.Key("args");
		json.BeginArray();
		for (uint32_t i = 0; i < note.count && i < std::size(note.kinds); ++i) json.WriteString(IndirectKindName(note.kinds[i]));
		json.EndArray();
	}
	json.EndObject();
	WriteBuffer(json, "arguments", arguments, argumentOffset);
	WriteBuffer(json, "count", count, countOffset);
	Field(json, "max", most);
}
void WriteScopes(JsonWriter& json, Words& words) {
	const uint32_t beforeSync = words.U(), afterSync = words.U(), beforeAccess = words.U(), afterAccess = words.U();
	json.Key("sync");
	json.BeginArray();
	json.WriteString(rhi::helpers::ResourceSyncToString(static_cast<rhi::ResourceSyncState>(beforeSync)));
	json.WriteString(rhi::helpers::ResourceSyncToString(static_cast<rhi::ResourceSyncState>(afterSync)));
	json.EndArray();
	json.Key("access");
	json.BeginArray();
	json.WriteString(rhi::helpers::ResourceAccessMaskToString(static_cast<rhi::ResourceAccessType>(beforeAccess)));
	json.WriteString(rhi::helpers::ResourceAccessMaskToString(static_cast<rhi::ResourceAccessType>(afterAccess)));
	json.EndArray();
}
void WriteBarrierFlags(JsonWriter& json, uint32_t flags) {
	constexpr const char* kOwnership[]{ "", "acquire", "release", "?" };
	if (flags & 1) Flag(json, "discard", true);
	if (const auto external = flags >> 1 & 3) Field(json, "external", kOwnership[external]);
	if (const auto queue = flags >> 3 & 3) {
		Field(json, "queue", kOwnership[queue]);
		Field(json, "peer", QueueName(static_cast<rhi::QueueKind>(flags >> 5 & 3)));
	}
}
void WriteBarriers(JsonWriter& json, Words& words) {
	const uint32_t textures = words.U(), buffers = words.U(), globals = words.U();
	json.Key("barriers");
	json.BeginArray();
	for (uint32_t i = 0; i < textures; ++i) {
		json.BeginObject();
		json.Key("texture");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		const uint32_t first = words.U(), second = words.U();
		// 0xFF mips and 0xFFFF slices stand for all of them.
		json.Key("mips");
		json.BeginArray();
		json.WriteNumber(first & 0xFF);
		json.WriteNumber(first >> 8 & 0xFF);
		json.EndArray();
		json.Key("slices");
		json.BeginArray();
		json.WriteNumber(first >> 16);
		json.WriteNumber(second & 0xFFFF);
		json.EndArray();
		WriteScopes(json, words);
		const uint32_t rest = words.U();
		json.Key("layout");
		json.BeginArray();
		json.WriteString(rhi::helpers::ResourceLayoutToString(static_cast<rhi::ResourceLayout>(rest & 0xFF)));
		json.WriteString(rhi::helpers::ResourceLayoutToString(static_cast<rhi::ResourceLayout>(rest >> 8 & 0xFF)));
		json.EndArray();
		WriteBarrierFlags(json, rest >> 16);
		json.EndObject();
	}
	for (uint32_t i = 0; i < buffers; ++i) {
		json.BeginObject();
		json.Key("buffer");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		const uint64_t offset = words.U64(), size = words.U64();
		if (offset) Field(json, "offset", offset);
		if (size != ~0ull) Field(json, "bytes", size);
		WriteScopes(json, words);
		WriteBarrierFlags(json, words.U());
		json.EndObject();
	}
	for (uint32_t i = 0; i < globals; ++i) {
		json.BeginObject();
		Flag(json, "global", true);
		WriteScopes(json, words);
		json.EndObject();
	}
	json.EndArray();
}

// One command as an object. False for a mark of the log itself (a pass's begin and end).
bool WriteCommand(JsonWriter& json, Op op, std::span<const uint32_t> payload) {
	Words words{ payload };
	const auto begin = [&](const char* name) {
		json.BeginObject();
		Field(json, "op", name);
	};
	const auto numbers = [&](std::initializer_list<const char*> names) {
		for (const char* name : names) Field(json, name, words.U());
	};
	const auto floats = [&](const char* key, uint32_t count) {
		json.Key(key);
		json.BeginArray();
		for (uint32_t i = 0; i < count; ++i) json.WriteFloat(words.F());
		json.EndArray();
	};
	switch (op) {
	case Op::Pass:
	case Op::SkippedPass:
	case Op::EndPass:
	case Op::Count: return false;
	case Op::Draw:
		begin("draw");
		numbers({ "vertices", "instances", "firstVertex", "firstInstance" });
		break;
	case Op::DrawIndexed:
		begin("draw-indexed");
		numbers({ "indices", "instances", "firstIndex" });
		json.Key("vertexOffset");
		json.WriteSigned(words.I());
		numbers({ "firstInstance" });
		break;
	case Op::Dispatch:
		begin("dispatch");
		numbers({ "x", "y", "z" });
		break;
	case Op::DispatchMesh:
		begin("dispatch-mesh");
		numbers({ "x", "y", "z" });
		break;
	case Op::TraceRays:
		begin("trace-rays");
		numbers({ "width", "height", "depth" });
		WriteTables(json, words);
		break;
	case Op::TraceRaysIndirect: {
		begin("trace-rays-indirect");
		const auto dimensions = words.Handle<rhi::ResourceHandle>();
		WriteBuffer(json, "dimensions", dimensions, words.U64());
		const auto arguments = words.Handle<rhi::ResourceHandle>();
		WriteBuffer(json, "arguments", arguments, words.U64());
		WriteTables(json, words);
		break;
	}
	case Op::ExecuteIndirect:
		begin("execute-indirect");
		WriteIndirect(json, words);
		break;
	case Op::PreprocessIndirect:
		begin("preprocess-indirect");
		WriteIndirect(json, words);
		break;
	case Op::Source:
		begin("counts-from");
		numbers({ "offset" });
		Flag(json, "draw", words.U() != 0);
		Field(json, "block", words.Name());
		break;
	case Op::BuildAccelerationStructure: {
		begin("build-acceleration-structure");
		numbers({ "mode", "type", "flags" });
		json.Key("to");
		WriteId(json, words.Handle<rhi::AccelerationStructureHandle>());
		json.Key("from");
		WriteId(json, words.Handle<rhi::AccelerationStructureHandle>());
		const auto scratch = words.Handle<rhi::ResourceHandle>();
		WriteBuffer(json, "scratch", scratch, words.U64());
		numbers({ "geometries", "primitives" });
		break;
	}
	case Op::CopyAccelerationStructure:
		begin("copy-acceleration-structure");
		numbers({ "mode" });
		json.Key("to");
		WriteId(json, words.Handle<rhi::AccelerationStructureHandle>());
		json.Key("from");
		WriteId(json, words.Handle<rhi::AccelerationStructureHandle>());
		break;
	case Op::ClearRenderTarget:
		begin("clear-render-target");
		WriteView(json, words);
		floats("color", 4);
		break;
	case Op::ClearDepthStencil: {
		begin("clear-depth-stencil");
		WriteView(json, words);
		const uint32_t planes = words.U();
		const float depth = words.F();
		const uint32_t stencil = words.U();
		if (planes & 1) {
			json.Key("depth");
			json.WriteFloat(depth);
		}
		if (planes & 2) Field(json, "stencil", stencil);
		break;
	}
	case Op::ClearUav: {
		begin("clear-uav");
		json.Key("resource");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		numbers({ "heap", "slot" });
		const bool isFloat = words.U() != 0;
		json.Key("value");
		json.BeginArray();
		for (int i = 0; i < 4; ++i)
			if (isFloat) json.WriteFloat(words.F());
			else json.WriteNumber(words.U());
		json.EndArray();
		break;
	}
	case Op::CopyTexture: {
		begin("copy-texture");
		const auto region = [&](const char* key, bool size) {
			json.Key(key);
			json.BeginObject();
			json.Key("texture");
			WriteId(json, words.Handle<rhi::ResourceHandle>());
			numbers({ "mip", "slice", "x", "y", "z" });
			if (size) numbers({ "width", "height", "depth" });
			json.EndObject();
		};
		region("to", false);
		region("from", true);
		break;
	}
	case Op::CopySize:
		begin("copy-size");
		numbers({ "width", "height" });
		break;
	case Op::CopyBuffer: {
		begin("copy-buffer");
		const auto to = words.Handle<rhi::ResourceHandle>();
		WriteBuffer(json, "to", to, words.U64());
		const auto from = words.Handle<rhi::ResourceHandle>();
		WriteBuffer(json, "from", from, words.U64());
		Field(json, "bytes", words.U64());
		break;
	}
	case Op::CopyTextureBuffer: {
		const bool toTexture = words.U() != 0;
		begin(toTexture ? "copy-buffer-to-texture" : "copy-texture-to-buffer");
		json.Key("texture");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		json.Key("buffer");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		numbers({ "mip", "slice", "x", "y", "z", "plane" });
		Field(json, "offset", words.U64());
		numbers({ "rowPitch", "width", "height", "depth" });
		break;
	}
	case Op::ExecuteLists:
		begin("execute-lists");
		json.Key("lists");
		json.BeginArray();
		for (size_t i = 0; i < payload.size() / 3; ++i) {
			json.BeginObject();
			json.Key("list");
			WriteId(json, words.Handle<rhi::CommandListHandle>());
			const uint32_t serial = words.U();
			json.Key("recording");
			if (serial) json.WriteNumber(serial);
			else json.WriteNull();
			json.EndObject();
		}
		json.EndArray();
		break;
	case Op::Other: {
		begin("other");
		numbers({ "count" });
		Field(json, "what", words.Name());
		break;
	}
	case Op::Opaque: {
		begin("opaque");
		const uint32_t count = words.U();
		json.Key("resources");
		json.BeginArray();
		for (uint32_t i = 0; i < count; ++i) WriteId(json, words.Handle<rhi::ResourceHandle>());
		json.EndArray();
		Field(json, "what", words.Name());
		break;
	}
	case Op::Targets: {
		begin("targets");
		numbers({ "x", "y", "width", "height" });
		if (words.U()) Flag(json, "secondaries", true);
		const bool depth = words.U() != 0;
		const size_t colors = (payload.size() - 6 - (depth ? 8 : 0)) / 8;
		constexpr const char* kLoad[]{ "load", "clear", "dont-care" };
		constexpr const char* kStore[]{ "store", "dont-care" };
		json.Key("colors");
		json.BeginArray();
		for (size_t i = 0; i < colors; ++i) {
			json.BeginObject();
			WriteView(json, words);
			Field(json, "load", kLoad[(std::min)(words.U(), 2u)]);
			Field(json, "store", kStore[(std::min)(words.U(), 1u)]);
			json.EndObject();
		}
		json.EndArray();
		if (depth) {
			json.Key("depth");
			json.BeginObject();
			WriteView(json, words);
			const uint32_t ops = words.U();
			Field(json, "load", kLoad[(std::min)(ops & 0xFF, 2u)]);
			Field(json, "store", kStore[(std::min)(ops >> 8 & 0xFF, 1u)]);
			Field(json, "stencilLoad", kLoad[(std::min)(ops >> 16 & 0xFF, 2u)]);
			Field(json, "stencilStore", kStore[(std::min)(ops >> 24, 1u)]);
			Flag(json, "readOnly", words.U() != 0);
			json.EndObject();
		}
		break;
	}
	case Op::EndTargets: begin("end-targets"); break;
	case Op::Pipeline:
		begin("pipeline");
		json.Key("id");
		WriteId(json, words.Handle<rhi::PipelineHandle>());
		break;
	case Op::Layout:
		begin("layout");
		json.Key("id");
		WriteId(json, words.Handle<rhi::PipelineLayoutHandle>());
		break;
	case Op::Heaps:
		begin("heaps");
		json.Key("resources");
		WriteId(json, words.Handle<rhi::DescriptorHeapHandle>());
		json.Key("samplers");
		WriteId(json, words.Handle<rhi::DescriptorHeapHandle>());
		break;
	case Op::PushConstants:
		begin("push");
		numbers({ "set", "binding", "offset" });
		json.Key("words");
		json.BeginArray();
		while (words.at < payload.size()) json.WriteNumber(words.U());
		json.EndArray();
		break;
	case Op::Viewports:
		begin("viewports");
		json.Key("areas");
		json.BeginArray();
		for (size_t i = 0; i < payload.size() / 6; ++i) {
			json.BeginArray();
			for (int field = 0; field < 6; ++field) json.WriteFloat(words.F());
			json.EndArray();
		}
		json.EndArray();
		break;
	case Op::Scissors:
		begin("scissors");
		json.Key("areas");
		json.BeginArray();
		for (size_t i = 0; i < payload.size() / 4; ++i) {
			json.BeginArray();
			for (int field = 0; field < 4; ++field) json.WriteSigned(words.I());
			json.EndArray();
		}
		json.EndArray();
		break;
	case Op::VertexBuffers:
		begin("vertex-buffers");
		numbers({ "first" });
		json.Key("buffers");
		json.BeginArray();
		while (words.at < payload.size()) {
			json.BeginObject();
			json.Key("buffer");
			WriteId(json, words.Handle<rhi::ResourceHandle>());
			Field(json, "offset", words.U64());
			numbers({ "bytes", "stride" });
			json.EndObject();
		}
		json.EndArray();
		break;
	case Op::IndexBuffer:
		begin("index-buffer");
		json.Key("buffer");
		WriteId(json, words.Handle<rhi::ResourceHandle>());
		Field(json, "offset", words.U64());
		numbers({ "bytes" });
		Field(json, "format", FormatName(words.U()));
		break;
	case Op::Topology:
		begin("topology");
		numbers({ "topology" });
		break;
	case Op::StencilRef:
		begin("stencil-ref");
		numbers({ "reference" });
		break;
	case Op::BlendFactor:
		begin("blend-factor");
		floats("factor", 4);
		break;
	case Op::Barriers:
		begin("barriers");
		WriteBarriers(json, words);
		break;
	}
	json.EndObject();
	return true;
}

struct Recording {
	LogRef log;
	const char* what = nullptr;
	std::shared_ptr<const std::vector<std::string>> passes;
};

void WriteRecording(JsonWriter& json, const Recording& recording, FrameRecord& record) {
	const auto& log = *recording.log;
	json.BeginObject();
	Field(json, "id", log.serial);
	Field(json, "what", recording.what ? recording.what : "api");
	Flag(json, "kept", log.kept);
	Flag(json, "fromStart", log.fromStart);
	json.Key("madeAt");
	json.WriteSigned(log.madeAt);
	Field(json, "madeFrame", log.stamp.frame);
	json.Key("render");
	json.BeginArray();
	json.WriteNumber(log.stamp.renderWidth);
	json.WriteNumber(log.stamp.renderHeight);
	json.EndArray();
	json.Key("display");
	json.BeginArray();
	json.WriteNumber(log.stamp.displayWidth);
	json.WriteNumber(log.stamp.displayHeight);
	json.EndArray();
	json.Key("run");
	WriteRun(json, log.run);
	if (log.cut) {
		json.Key("cut");
		json.BeginObject();
		for (size_t kind = 0; kind < log.dropped.size(); ++kind)
			if (log.dropped[kind]) Field(json, KindName(static_cast<Kind>(kind)), log.dropped[kind]);
		json.EndObject();
		++record.cut;
	}
	// The commands outside every pass (entry barriers, heaps) are an entry without a name.
	json.Key("entries");
	json.BeginArray();
	bool open = false;
	const auto close = [&] {
		if (!open) return;
		json.EndArray();
		json.EndObject();
		open = false;
	};
	const auto entry = [&](const uint32_t* pass, bool skipped) {
		close();
		json.BeginObject();
		json.Key("pass");
		if (!pass) json.WriteNull();
		else if (recording.passes && *pass < recording.passes->size()) json.WriteString((*recording.passes)[*pass]);
		else json.WriteString("#" + std::to_string(*pass));
		if (pass) Field(json, "index", *pass);
		if (skipped) Flag(json, "skipped", true);
		json.Key("commands");
		json.BeginArray();
		open = true;
	};
	VisitCommands(log, [&](Op op, std::span<const uint32_t> payload) {
		if (op == Op::Pass || op == Op::SkippedPass) {
			entry(payload.data(), op == Op::SkippedPass);
			if (op == Op::Pass) {
				++record.passes;
				if (recording.passes && payload[0] < recording.passes->size()) record.ran.insert((*recording.passes)[payload[0]]);
			}
		} else if (op == Op::EndPass) {
			close();
		} else {
			if (!open) entry(nullptr, false);
			if (op == Op::Opaque) ++record.opaque;
			WriteCommand(json, op, payload);
			++record.commands;
		}
	});
	close();
	json.EndArray();
	json.EndObject();
	json.NextLine();
}

void WritePoints(JsonWriter& json, std::string_view key, std::span<const rhi::TimelinePoint> points) {
	json.Key(key);
	json.BeginArray();
	for (const auto& point : points) {
		json.BeginObject();
		json.Key("timeline");
		WriteId(json, point.t);
		rhi::notes::TimelineNote note;
		if (rhi::notes::Find(point.t, note) && note.name[0]) Field(json, "name", note.name);
		Field(json, "value", point.value);
		json.EndObject();
	}
	json.EndArray();
}

struct Placement {
	uint64_t objectId = 0;
	std::string key;
	uint64_t aliasPool = 0, aliasOffset = 0, aliasBytes = 0;
	std::set<uint32_t> epochs;
};

// Everything the capture holds between Begin and Take. The host's thread owns it, except while a worker builds the record.
struct Session {
	Request request;
	uint32_t number = 0;
	std::shared_ptr<const FrameRecord> record;
	std::string failure;
	// What the events held of the graphs. Released on the host's thread.
	std::vector<std::shared_ptr<const void>> leases;
	std::atomic<State> state{ State::Taking };
	std::atomic<bool> closed{ false };
	std::atomic<bool> cancelled{ false };
	bool opened = false;
};
// The host's thread.
std::shared_ptr<Session> s_current;
std::string s_failure;

class Builder {
public:
	explicit Builder(Session& session) : m_session(session), m_record(std::make_shared<FrameRecord>()) {}
	// The events hold graph objects, which the host releases, however the build ends.
	~Builder() {
		for (auto& event : m_events)
			if (event.ticketNote) m_session.leases.push_back(std::shared_ptr<const TicketNote>(std::move(event.ticketNote)));
	}
	Builder(const Builder&) = delete;
	Builder& operator=(const Builder&) = delete;

	void Build() {
		Collect();
		if (m_session.cancelled.load(std::memory_order_acquire)) return;
		Submissions();
		Recordings();
		Schedules();
		Resources();
		Pipelines();
		Descriptors();
		Values();
		Frame();
		m_session.record = std::move(m_record);
	}

private:
	void Add(std::string name, std::string bytes) { m_record->files.push_back({ std::move(name), std::move(bytes) }); }

	// The frame's events in order, and before them the lists recorded for it.
	void Collect() {
		bool closed = false;
		while (!closed) {
			// The close is queued already. A push that is still being written may hide it for a moment.
			journal::Drain([&](Event&& event) {
				if (event.session != m_session.number) return;
				closed = closed || event.kind == Event::Kind::Close;
				m_events.push_back(std::move(event));
			});
			if (!closed) std::this_thread::yield();
		}
		std::ranges::sort(m_events, {}, &Event::sequence);
	}

	void Submissions() {
		JsonWriter json;
		std::unordered_map<uint64_t, const Event*> lists;  // by list handle: its last note
		bool open = false;
		const auto key = [](rhi::CommandListHandle list) { return uint64_t{ list.index } << 32 | list.generation; };
		for (auto& event : m_events) {
			if (event.kind == Event::Kind::List) {
				lists[key(event.list.list)] = &event;
				if (event.list.log) m_logs.try_emplace(event.list.log->serial, Recording{ event.list.log, event.list.what, event.list.passes });
				continue;
			}
			if (event.kind == Event::Kind::Open) {
				open = true;
				m_openedAt = event.at;
				continue;
			}
			if (event.kind == Event::Kind::Close) {
				m_closedAt = event.at;
				m_viewSerial = event.viewSerial;
				break;
			}
			if (event.kind == Event::Kind::Values) {
				// A run's values are written before its ticket is queued for submission, so they may come before the frame opens on
				// the submitting thread.
				m_values.push_back(&event);
				continue;
			}
			if (!open) continue;
			json.BeginObject();
			constexpr const char* kKinds[]{ "", "", "ticket", "", "submit", "signal", "wait", "present", "", "opaque", "backend" };
			Field(json, "kind", kKinds[static_cast<size_t>(event.kind)]);
			Field(json, "sequence", event.sequence);
			Field(json, "thread", event.thread);
			Field(json, "us", static_cast<uint64_t>((event.at - m_openedAt) / 1000));
			if (event.kind != Event::Kind::Ticket && event.ticket) Field(json, "ticket", event.ticket);
			if (!event.what.empty()) Field(json, "what", event.what);
			if (event.queue.valid()) {
				Field(json, "queue", QueueName(event.queueKind));
				Field(json, "queueId", Id(event.queue));
			}
			if (event.kind == Event::Kind::Backend) {
				Field(json, "queue", QueueName(event.queueKind));
				// A submission past the API: nothing is known of it.
				if (event.what.empty()) ++m_record->unlogged, ++m_unannounced;
			}
			if (event.kind == Event::Kind::Ticket) {
				const auto& note = *event.ticketNote;
				Field(json, "epoch", note.epoch);
				Field(json, "name", EpochName(note.epoch));
				json.Key("run");
				WriteRun(json, note.run);
				Field(json, "hostFrame", note.hostFrame);
				Field(json, "schedule", std::format("schedule/{}.json", note.epoch));
				m_tickets.push_back(&event);
			} else if (event.kind == Event::Kind::Opaque) {
				json.Key("resources");
				json.BeginArray();
				for (const auto resource : event.touched) WriteId(json, resource);
				json.EndArray();
				++m_record->opaque;
			}
			if (event.kind == Event::Kind::Submit) {
				++m_record->submissions;
				json.Key("lists");
				json.BeginArray();
				for (const auto list : event.lists) {
					++m_record->lists;
					const auto found = lists.find(key(list));
					const Event* note = found == lists.end() ? nullptr : found->second;
					json.BeginObject();
					Field(json, "list", Id(list));
					json.Key("recording");
					if (note && note->list.log) {
						json.WriteNumber(note->list.log->serial);
						m_used.insert(note->list.log->serial);
					} else {
						json.WriteNull();
						++m_record->unlogged;
					}
					if (note) {
						Field(json, "what", note->list.what ? note->list.what : "api");
						if (note->ticket) Field(json, "ticket", note->ticket);
						if (note->list.batch != UINT32_MAX) Field(json, "batch", note->list.batch);
						// The passes of a recording that has no log are still known.
						if (!note->list.log && note->list.passes) {
							json.Key("passes");
							json.BeginArray();
							for (const auto& name : *note->list.passes) json.WriteString(name);
							json.EndArray();
						}
					}
					json.EndObject();
				}
				json.EndArray();
			}
			if (!event.waits.empty()) WritePoints(json, "waits", event.waits);
			if (!event.signals.empty()) WritePoints(json, "signals", event.signals);
			json.EndObject();
			json.NextLine();
		}
		Add("submissions.jsonl", std::move(json.out));
	}

	void Recordings() {
		JsonWriter json;
		// A list a recording executes has a recording of its own.
		std::vector<uint64_t> open(m_used.begin(), m_used.end());
		while (!open.empty()) {
			const auto found = m_logs.find(open.back());
			open.pop_back();
			if (found == m_logs.end()) continue;
			VisitCommands(*found->second.log, [&](Op op, std::span<const uint32_t> payload) {
				if (op != Op::ExecuteLists) return;
				for (size_t i = 2; i < payload.size(); i += 3)
					if (payload[i] && m_used.insert(payload[i]).second) open.push_back(payload[i]);
			});
		}
		for (const auto serial : m_used) {
			const auto found = m_logs.find(serial);
			if (found == m_logs.end()) continue;
			WriteRecording(json, found->second, *m_record);
			++m_record->recordings;
		}
		Add("recordings.jsonl", std::move(json.out));
	}

	void Schedules() {
		std::map<uint32_t, std::vector<const Event*>> byEpoch;
		for (const auto* ticket : m_tickets) byEpoch[ticket->ticketNote->epoch].push_back(ticket);
		for (const auto& [epoch, tickets] : byEpoch) {
			JsonWriter json;
			json.BeginObject();
			Field(json, "epoch", epoch);
			Field(json, "name", EpochName(epoch));
			// The schedules its executions ran: mostly one.
			std::vector<const persistent::ExecutableGeneration*> written;
			json.Key("schedules");
			json.BeginArray();
			for (const auto* ticket : tickets)
				for (const auto& segment : ticket->ticketNote->segments) {
					const auto* executable = segment.publication ? segment.publication->executable.get() : nullptr;
					if (!executable || !executable->graph || std::ranges::find(written, executable) != written.end()) continue;
					written.push_back(executable);
					ScheduleTraceNames names;
					names.queues = ticket->ticketNote->queues;
					names.pass = [logical = segment.publication->logical.get()](uint32_t pass) {
						return logical && pass < logical->passSlots.size() ? logical->passSlots[pass].debugName : std::string{};
					};
					std::unordered_map<uint32_t, uint32_t> bySlot;
					for (uint32_t i = 0; i < executable->resourceSlots.size(); ++i) bySlot.emplace(executable->resourceSlots[i].index, i);
					names.resource = [&](uint32_t slot) {
						const auto found = bySlot.find(slot);
						rhi::notes::ResourceNote note;
						return found != bySlot.end() && found->second < segment.backings.size() && rhi::notes::Find(segment.backings[found->second].resource, note)
							? std::string(note.name) : std::string{};
					};
					PersistentScheduleSnapshot snapshot;
					snapshot.executables.push_back(BuildScheduleTrace(*executable, names, EpochName(epoch), epoch));
					json.WriteRaw(ScheduleTraceToJson(snapshot));
				}
			json.EndArray();
			json.Key("executions");
			json.BeginArray();
			for (const auto* ticket : tickets)
				for (const auto& segment : ticket->ticketNote->segments) {
					const auto* executable = segment.publication ? segment.publication->executable.get() : nullptr;
					json.BeginObject();
					Field(json, "ticket", ticket->sequence);
					Field(json, "schedule", static_cast<uint64_t>(std::ranges::find(written, executable) - written.begin()));
					// By the schedule's resource index.
					json.Key("resources");
					json.BeginArray();
					for (size_t i = 0; i < segment.backings.size(); ++i) {
						const auto& backing = segment.backings[i];
						json.BeginObject();
						json.Key("resource");
						WriteId(json, backing.resource);
						Field(json, "objectId", backing.graphResourceID);
						if (backing.aliasPoolID) {
							Field(json, "aliasPool", backing.aliasPoolID);
							Field(json, "aliasOffset", backing.aliasOffset);
							Field(json, "aliasBytes", backing.aliasSize);
							if (backing.aliasContinues) Flag(json, "aliasContinues", true);
						}
						if (std::ranges::find(segment.rebound, static_cast<uint32_t>(i)) != segment.rebound.end()) Flag(json, "rebound", true);
						json.EndObject();
						if (!backing.resource.valid()) continue;
						auto& placement = m_placements[uint64_t{ backing.resource.index } << 32 | backing.resource.generation];
						placement.objectId = backing.graphResourceID;
						placement.key = backing.graphResourceKey;
						placement.aliasPool = backing.aliasPoolID;
						placement.aliasOffset = backing.aliasOffset;
						placement.aliasBytes = backing.aliasSize;
						placement.epochs.insert(epoch);
					}
					json.EndArray();
					json.EndObject();
				}
			json.EndArray();
			json.EndObject();
			Add(std::format("schedule/{}.json", epoch), std::move(json.out));
		}
	}

	void Resources() {
		JsonWriter json;
		rhi::notes::All().resources.Visit([&](uint32_t index, const rhi::notes::ResourceNote& note) {
			rhi::ResourceHandle handle{};
			handle.index = index;
			handle.generation = note.generation;
			const auto placed = m_placements.find(uint64_t{ index } << 32 | note.generation);
			if (note.gone && placed == m_placements.end()) return;
			const auto type = static_cast<rhi::ResourceType>(note.type);
			json.BeginObject();
			Field(json, "id", Id(handle));
			Field(json, "name", note.name);
			Field(json, "type", TypeName(type));
			if (type == rhi::ResourceType::Buffer) {
				Field(json, "bytes", note.Bytes());
			} else {
				Field(json, "format", FormatName(note.format));
				Field(json, "width", note.width);
				Field(json, "height", note.height);
				Field(json, "depthOrLayers", note.depthOrLayers);
				Field(json, "mips", note.mips);
				if (note.samples > 1) Field(json, "samples", note.samples);
			}
			constexpr const char* kHeapTypes[]{ "device", "upload", "readback", "host", "device-upload" };
			Field(json, "memory", note.heapType < std::size(kHeapTypes) ? kHeapTypes[note.heapType] : "?");
			if (note.heapGeneration) {
				rhi::HeapHandle heap{};
				heap.index = note.heapIndex;
				heap.generation = note.heapGeneration;
				Field(json, "heap", Id(heap));
				Field(json, "heapOffset", note.Offset());
			}
			if (note.imported) Flag(json, "imported", true);
			if (note.gone) Flag(json, "gone", true);
			if (placed != m_placements.end()) {
				const auto& placement = placed->second;
				Field(json, "objectId", placement.objectId);
				if (!placement.key.empty()) Field(json, "key", placement.key);
				if (placement.aliasPool) {
					Field(json, "aliasPool", placement.aliasPool);
					Field(json, "aliasOffset", placement.aliasOffset);
					Field(json, "aliasBytes", placement.aliasBytes);
				}
				json.Key("epochs");
				json.BeginArray();
				for (const auto epoch : placement.epochs) json.WriteNumber(epoch);
				json.EndArray();
			}
			json.EndObject();
			json.NextLine();
		});
		rhi::notes::All().accelerationStructures.Visit([&](uint32_t index, const rhi::notes::AccelerationStructureNote& note) {
			json.BeginObject();
			Field(json, "id", std::format("{}:{}", index, note.generation));
			Field(json, "type", "acceleration-structure");
			Field(json, "level", note.type);
			Field(json, "storage", std::format("{}:{}", note.storageIndex, note.storageGeneration));
			Field(json, "offset", note.offsetLow | uint64_t{ note.offsetHigh } << 32);
			Field(json, "bytes", note.bytesLow | uint64_t{ note.bytesHigh } << 32);
			json.EndObject();
			json.NextLine();
		});
		Add("resources.jsonl", std::move(json.out));
	}

	void Pipelines() {
		JsonWriter json;
		rhi::notes::All().pipelines.Visit([&](uint32_t index, const rhi::notes::PipelineNote& note) {
			using rhi::PsoSubobj;
			const auto given = [&](PsoSubobj state) { return (note.states >> static_cast<uint32_t>(state) & 1) != 0; };
			json.BeginObject();
			Field(json, "id", std::format("{}:{}", index, note.generation));
			Field(json, "name", note.name);
			Field(json, "layout", std::format("{}:{}", note.layoutIndex, note.layoutGeneration));
			if (note.flags) Field(json, "flags", note.flags);
			json.Key("stages");
			json.BeginArray();
			for (uint32_t i = 0; i < note.stageCount; ++i) {
				json.BeginObject();
				Field(json, "stage", StageName(note.stages[i].stage));
				Field(json, "hash", std::format("{:016X}", note.stages[i].Hash()));
				Field(json, "bytes", note.stages[i].bytes);
				json.EndObject();
			}
			json.EndArray();
			if (given(PsoSubobj::Rasterizer)) {
				const auto& raster = note.raster;
				json.Key("raster");
				json.BeginObject();
				Field(json, "fill", static_cast<uint32_t>(raster.fill));
				Field(json, "cull", static_cast<uint32_t>(raster.cull));
				Flag(json, "frontCCW", raster.frontCCW);
				json.Key("depthBias");
				json.WriteFloat(raster.depthBias);
				json.Key("slopeBias");
				json.WriteFloat(raster.slopeScaledDepthBias);
				Flag(json, "depthClip", raster.depthClip);
				if (raster.viewportCount != 1) Field(json, "viewports", raster.viewportCount);
				json.EndObject();
			}
			if (given(PsoSubobj::DepthStencil)) {
				const auto& depth = note.depth;
				json.Key("depth");
				json.BeginObject();
				Flag(json, "test", depth.depthEnable);
				Flag(json, "write", depth.depthWrite);
				Field(json, "compare", static_cast<uint32_t>(depth.depthFunc));
				if (depth.stencilEnable) {
					json.Key("stencil");
					json.BeginObject();
					Field(json, "readMask", depth.stencilReadMask);
					Field(json, "writeMask", depth.stencilWriteMask);
					for (const auto& [name, face] : { std::pair{ "front", &depth.front }, std::pair{ "back", &depth.back } }) {
						json.Key(name);
						json.BeginArray();
						for (const auto value : { static_cast<uint32_t>(face->func), static_cast<uint32_t>(face->failOp), static_cast<uint32_t>(face->depthFailOp),
								 static_cast<uint32_t>(face->passOp) })
							json.WriteNumber(value);
						json.EndArray();
					}
					json.EndObject();
				}
				json.EndObject();
			}
			if (given(PsoSubobj::Blend)) {
				json.Key("blend");
				json.BeginArray();
				for (uint32_t i = 0; i < (std::min)(note.blend.numAttachments, 8u); ++i) {
					const auto& target = note.blend.attachments[i];
					json.BeginObject();
					Field(json, "mask", static_cast<uint32_t>(target.writeMask));
					if (target.enable) {
						json.Key("color");
						json.BeginArray();
						json.WriteNumber(static_cast<uint32_t>(target.srcColor));
						json.WriteNumber(static_cast<uint32_t>(target.dstColor));
						json.WriteNumber(static_cast<uint32_t>(target.colorOp));
						json.EndArray();
						json.Key("alpha");
						json.BeginArray();
						json.WriteNumber(static_cast<uint32_t>(target.srcAlpha));
						json.WriteNumber(static_cast<uint32_t>(target.dstAlpha));
						json.WriteNumber(static_cast<uint32_t>(target.alphaOp));
						json.EndArray();
					}
					json.EndObject();
				}
				json.EndArray();
			}
			if (given(PsoSubobj::RTVFormats)) {
				json.Key("targets");
				json.BeginArray();
				for (uint32_t i = 0; i < (std::min)(note.targets.count, 8u); ++i) json.WriteString(FormatName(static_cast<uint32_t>(note.targets.formats[i])));
				json.EndArray();
			}
			if (note.depthFormat) Field(json, "depthFormat", FormatName(note.depthFormat));
			if (note.samples > 1) Field(json, "samples", note.samples);
			if (given(PsoSubobj::PrimitiveTopology)) Field(json, "topology", note.topology);
			json.EndObject();
			json.NextLine();
		});
		Add("pipelines.jsonl", std::move(json.out));
	}

	void Descriptors() {
		std::string csv = "heap,slot,type,dimension,format,resource,plane,a,b,c,d,state\n";
		auto& all = rhi::notes::All();
		for (uint32_t heap = 0; heap < all.views.size(); ++heap)
			all.views[heap].Visit([&](uint32_t slot, const rhi::notes::ViewNote& view) {
				if (view.type == rhi::notes::ViewType::None) return;
				// The table is read after the frame. A view written since says nothing about it.
				const char* state = static_cast<int32_t>(view.serial - m_viewSerial) > 0 ? "rewritten" : "";
				const auto resource = view.Resource();
				rhi::notes::ResourceNote note;
				if (!*state && resource.valid() && (!rhi::notes::Find(resource, note) || note.gone)) state = "gone";
				std::format_to(std::back_inserter(csv), "{}:{},{},{},{},{},{},{},{},{},{},{},{}\n", heap, view.heapGeneration, slot, rhi::notes::ViewTypeName(view.type),
					view.dimension, view.format ? FormatName(view.format) : "", resource.valid() ? Id(resource) : std::string{}, view.plane, view.a, view.b, view.c, view.d, state);
			});
		Add("descriptors.csv", std::move(csv));
	}

	void Values() {
		std::string bytes;
		JsonWriter json;
		// A run is written again for its next submission, so a ticket's values are the last ones before it.
		std::map<uint64_t, const Event*> byTicket;
		for (const auto* event : m_values)
			for (const auto* ticket : m_tickets)
				if (ticket->sequence > event->sequence && ticket->ticketNote->run == event->values->run && ticket->ticketNote->epoch == event->values->epoch) {
					byTicket[ticket->sequence] = event;
					break;
				}
		for (const auto* ticket : m_tickets)
			if (!byTicket.contains(ticket->sequence)) m_valuesMissing.push_back(ticket->ticketNote->epoch);
		for (const auto& [ticket, event] : byTicket) {
			const auto& note = *event->values;
			if (!note.complete) m_valuesMissing.push_back(note.epoch);
			for (const auto& block : note.blocks) {
				json.BeginObject();
				Field(json, "ticket", ticket);
				Field(json, "epoch", note.epoch);
				Field(json, "block", block.name);
				Field(json, "stride", block.stride);
				Field(json, "at", bytes.size());
				Field(json, "bytes", block.bytes);
				json.EndObject();
				json.NextLine();
				bytes.append(reinterpret_cast<const char*>(note.data.data()) + block.offset, block.bytes);
			}
		}
		Add("values.jsonl", std::move(json.out));
		Add("values.bin", std::move(bytes));
	}

	void Frame() {
		JsonWriter json;
		json.BeginObject();
		Field(json, "formatVersion", kFormatVersion);
		Field(json, "backend", m_session.request.backend);
		for (const auto& [key, value] : m_session.request.keys) {
			json.Key(key);
			json.WriteRaw(value);
		}
		json.Key("openedAt");
		json.WriteSigned(m_openedAt);
		json.Key("closedAt");
		json.WriteSigned(m_closedAt);
		json.Key("contents");
		json.WriteBool(false);
		json.Key("counts");
		json.BeginObject();
		Field(json, "tickets", m_tickets.size());
		Field(json, "submissions", m_record->submissions);
		Field(json, "lists", m_record->lists);
		Field(json, "recordings", m_record->recordings);
		Field(json, "passes", m_record->passes);
		Field(json, "commands", m_record->commands);
		Field(json, "opaque", m_record->opaque);
		json.EndObject();
		// What the record does not have.
		json.Key("dropped");
		json.BeginObject();
		Field(json, "unloggedLists", m_record->unlogged - m_unannounced);
		Field(json, "unknownSubmissions", m_unannounced);
		Field(json, "cutRecordings", m_record->cut);
		json.Key("epochsWithoutValues");
		json.BeginArray();
		for (const auto epoch : m_valuesMissing) json.WriteNumber(epoch);
		json.EndArray();
		json.EndObject();
		const auto statistics = Statistics();
		json.Key("logs");
		json.BeginObject();
		Flag(json, "logging", Logging());
		Field(json, "alive", statistics.logs);
		Field(json, "bytes", statistics.bytes);
		Field(json, "made", statistics.made);
		Field(json, "madeWords", statistics.madeWords);
		Field(json, "cut", statistics.cut);
		json.EndObject();
		json.EndObject();
		m_record->files.insert(m_record->files.begin(), { "frame.json", std::move(json.out) });
	}

	std::string EpochName(uint32_t epoch) const { return m_session.request.epochName ? m_session.request.epochName(epoch) : "epoch " + std::to_string(epoch); }

	Session& m_session;
	std::shared_ptr<FrameRecord> m_record;
	std::vector<Event> m_events;
	std::map<uint64_t, Recording> m_logs;  // by serial
	std::set<uint64_t> m_used;
	std::vector<const Event*> m_tickets, m_values;
	std::unordered_map<uint64_t, Placement> m_placements;  // by resource handle
	std::vector<uint32_t> m_valuesMissing;
	int64_t m_openedAt = 0, m_closedAt = 0;
	uint32_t m_viewSerial = 0;
	uint32_t m_unannounced = 0;
};

void Build(const std::shared_ptr<Session>& session) {
	auto result = State::Ready;
	try {
		Builder(*session).Build();
	} catch (const std::exception& e) {
		session->failure = e.what();
		result = State::Failed;
	}
	session->state.store(result, std::memory_order_release);
}
}  // namespace

bool Begin(GraphHost& host, Request request, std::string& refused) {
	if (s_current) return refused = "another capture is taking a frame", false;
	if (!request.worker) return refused = "the request names no worker", false;
	auto session = std::make_shared<Session>();
	session->request = std::move(request);
	session->number = journal::Arm();
	// Behind everything this frame submitted.
	if (!host.TryEnqueueOnSubmitThread([number = session->number] { journal::PushOpen(number); })) {
		journal::Disarm();
		return refused = "the submission thread's queue is full", false;
	}
	s_failure.clear();
	s_current = std::move(session);
	return true;
}

State Poll(GraphHost& host) {
	if (!s_current) return s_failure.empty() ? State::Idle : State::Failed;
	auto& session = *s_current;
	const auto state = session.state.load(std::memory_order_acquire);
	const bool cancelled = session.cancelled.load(std::memory_order_relaxed);
	if (state == State::Taking) {
		if (!session.opened) {
			session.opened = true;
			if (!host.TryEnqueueOnSubmitThread([current = s_current] {
					journal::PushClose(current->number);
					journal::Disarm();
					current->closed.store(true, std::memory_order_release);
				})) {
				// Tried again at the next frame's end. The record then has more than one frame, so it is dropped.
				session.opened = false;
				session.failure = "the submission thread's queue was full at the frame's end";
				session.cancelled.store(true, std::memory_order_relaxed);
				return State::Taking;
			}
		}
		if (!session.closed.load(std::memory_order_acquire)) return State::Taking;
		if (cancelled) {
			// The events hold graph objects, which go here.
			journal::Drain([](Event&&) {});
			s_failure = session.failure;
			s_current.reset();
			return s_failure.empty() ? State::Idle : State::Failed;
		}
		session.state.store(State::Building, std::memory_order_relaxed);
		if (session.request.worker([current = s_current] { Build(current); })) return State::Building;
		journal::Drain([](Event&&) {});
		s_failure = "the worker refused the job";
		s_current.reset();
		return State::Failed;
	}
	if (state == State::Building) return state;
	session.leases.clear();
	if (cancelled) {
		s_current.reset();
		return State::Idle;
	}
	if (state == State::Failed) {
		s_failure = session.failure;
		s_current.reset();
	}
	return state;
}

std::shared_ptr<const FrameRecord> Take(GraphHost&) {
	if (!s_current || s_current->state.load(std::memory_order_acquire) != State::Ready) return {};
	auto record = std::move(s_current->record);
	s_current.reset();
	return record;
}

std::string Failure() { return s_failure; }

void Cancel(GraphHost&) {
	if (s_current) s_current->cancelled.store(true, std::memory_order_release);
}

void ReleaseDropped(GraphHost& host) {
	if (s_current && s_current->cancelled.load(std::memory_order_relaxed)) (void)Poll(host);
}

void Write(const FrameRecord& record, const std::filesystem::path& directory, WriteResult& result) {
	for (const auto& file : record.files) {
		const auto path = directory / std::filesystem::path(file.name);
		std::error_code error;
		std::filesystem::create_directories(path.parent_path(), error);
		std::ofstream out(path, std::ios::binary | std::ios::trunc);
		if (out) out.write(file.bytes.data(), static_cast<std::streamsize>(file.bytes.size()));
		out.close();
		if (out) result.bytes += file.bytes.size();
		else result.failed.push_back(file.name);
	}
}

}  // namespace org::capture
