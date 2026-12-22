#include "Render/Capture/Contents.h"

#include "../JsonWriter.h"
#include "../RenderGraph/RenderGraphPersistentState.h"
#include "Names.h"
#include "OpenRenderGraph/GraphHost.h"
#include "Render/RenderGraph/RhiExecution.h"
#include "Render/Runtime/IDescriptorService.h"
#include "Resources/Buffers/Buffer.h"

#include <rhi_helpers.h>
#include <rhi_notes.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <limits>

namespace org::capture {

namespace {

// A placed copy's start keeps this on every backend.
constexpr uint64_t kPlacement = 512;

// Takes the copies' commands, so neither the list's log nor a capture's view of open lists gets them.
struct Unlogged final : rhi::notes::Sink {
	void Pass(const rhi::PassBeginInfo&) noexcept override {}
	void Area(const rhi::Viewport&) noexcept override {}
	void Scissor(const rhi::ScissorRect&) noexcept override {}
	void Push(const uint32_t*, uint32_t) noexcept override {}
	void Dispatch(uint32_t, uint32_t, uint32_t) noexcept override {}
	void Indirect() noexcept override {}
	void Source(std::string_view, uint32_t, bool) noexcept override {}
	void Copy(uint32_t, uint32_t) noexcept override {}
};

uint64_t Align(uint64_t bytes) { return (bytes + kPlacement - 1) / kPlacement * kPlacement; }

struct ReadAs {
	rhi::Format format = rhi::Format::Unknown;  // Unknown: no shader can read it
	bool integer = false;
};
// How a shader reads a texture's first plane.
ReadAs ReadAsOf(rhi::Format format) {
	using enum rhi::Format;
	switch (format) {
	case Unknown: return {};
	case R32_Typeless: case D32_Float: return {R32_Float};
	case R24G8_Typeless: case D24_UNorm_S8_UInt: return {R24_UNorm_X8_Typeless};
	case R32G8X24_Typeless: case D32_Float_S8X24_UInt: return {R32_Float_X8X24_Typeless};
	case R16_Typeless: case D16_UNorm: return {R16_UNorm};
	case R32G32B32A32_UInt: case R32G32B32A32_SInt: case R32G32B32_UInt: case R32G32B32_SInt: case R16G16B16A16_UInt: case R16G16B16A16_SInt:
	case R32G32_UInt: case R32G32_SInt: case R10G10B10A2_UInt: case R8G8B8A8_UInt: case R8G8B8A8_SInt: case R16G16_UInt: case R16G16_SInt:
	case R32_UInt: case R32_SInt: case R8G8_UInt: case R8G8_SInt: case R16_UInt: case R16_SInt: case R8_UInt: case R8_SInt:
		return {format, true};
	case R32G32B32A32_Typeless: return {R32G32B32A32_Float};
	case R16G16B16A16_Typeless: return {R16G16B16A16_Float};
	case R8G8B8A8_Typeless: return {R8G8B8A8_UNorm};
	case B8G8R8A8_Typeless: return {B8G8R8A8_UNorm};
	case B8G8R8X8_Typeless: return {B8G8R8X8_UNorm};
	case R10G10B10A2_Typeless: return {R10G10B10A2_UNorm};
	case R32G32_Typeless: return {R32G32_Float};
	case R16G16_Typeless: return {R16G16_Float};
	case R8G8_Typeless: return {R8G8_UNorm};
	case R8_Typeless: return {R8_UNorm};
	case R32G32B32_Typeless: return {R32G32B32_Float};
	default: return {format};
	}
}

const ResourceBindingSnapshot* BindingOf(const compiler::RenderFrameSnapshot& frame, std::span<const persistent::FrameRebinding> rebindings, uint32_t resource) {
	const auto slot = frame.publication->executable->resourceSlots.at(resource);
	for (const auto& rebinding : rebindings)
		if (rebinding.slot.index == slot.index) return rebinding.recording.get();
	const auto* binding = frame.publication->bindings.TryAt(slot.index);
	return binding ? binding->recording.get() : nullptr;
}

bool Covers(const compiler::CompileRange& range, uint32_t mip, uint32_t slice) {
	return mip >= range.mip && mip - range.mip < range.mips && slice >= range.slice && slice - range.slice < range.slices;
}

void TransitionTexture(rhi::CommandList& commands, const ContentsList::Copy& copy, rhi::ResourceSyncState sync, rhi::ResourceAccessType access,
	rhi::ResourceLayout layout, bool back) {
	rhi::TextureBarrier barrier{};
	barrier.texture = copy.handle;
	barrier.range = {copy.mip, 1, copy.slice, 1};
	barrier.beforeSync = copy.sync;
	barrier.beforeAccess = copy.access;
	barrier.beforeLayout = copy.layout;
	barrier.afterSync = sync;
	barrier.afterAccess = access;
	barrier.afterLayout = copy.fixedLayout ? copy.layout : layout;
	if (back) {
		std::swap(barrier.beforeSync, barrier.afterSync);
		std::swap(barrier.beforeAccess, barrier.afterAccess);
		std::swap(barrier.beforeLayout, barrier.afterLayout);
	}
	rhi::BarrierBatch batch{};
	batch.textures = {&barrier, 1u};
	commands.Barriers(batch);
}

void TransitionBuffer(rhi::CommandList& commands, rhi::ResourceHandle buffer, rhi::ResourceSyncState beforeSync, rhi::ResourceAccessType before,
	rhi::ResourceSyncState afterSync, rhi::ResourceAccessType after) {
	rhi::BufferBarrier barrier{};
	barrier.buffer = buffer;
	barrier.beforeSync = beforeSync;
	barrier.beforeAccess = before;
	barrier.afterSync = afterSync;
	barrier.afterAccess = after;
	rhi::BarrierBatch batch{};
	batch.buffers = {&barrier, 1u};
	commands.Barriers(batch);
}

}  // namespace

void ContentsList::Skip(uint32_t pass) const { passes[pass].state.store(kSkipped, std::memory_order_release); }

void ContentsList::Record(rhi::CommandList& commands, uint32_t passIndex) const {
	auto& pass = passes[passIndex];
	pass.state.store(kRan, std::memory_order_release);
	if (pass.copies.empty()) return;
	static constinit Unlogged unlogged;
	const rhi::notes::Scope scope(&unlogged);
	const auto hostHandle = host->GetAPIResource().GetHandle();
	for (const auto& copy : pass.copies) {
		switch (copy.what) {
		case What::Reduced: {
			TransitionTexture(commands, copy, rhi::ResourceSyncState::ComputeShading, rhi::ResourceAccessType::ShaderResource, rhi::ResourceLayout::ShaderResource, false);
			const auto& program = copy.integer ? reduceInteger : reduce;
			const uint32_t constants[]{copy.view.Index(), static_cast<uint32_t>(scratch->GetUAVShaderVisibleInfo(0).slot.index), copy.gridWidth, copy.gridHeight};
			const auto scratchHandle = scratch->GetAPIResource().GetHandle();
			commands.BindLayout(program.layout);
			commands.BindPipeline(program.pipeline);
			commands.PushConstants(rhi::ShaderStage::Compute, 0, 0, 0, static_cast<uint32_t>(std::size(constants)), constants);
			commands.Dispatch(copy.GroupsX(), copy.GroupsY(), 1);
			TransitionBuffer(commands, scratchHandle, rhi::ResourceSyncState::ComputeShading, rhi::ResourceAccessType::UnorderedAccess,
				rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource);
			commands.CopyBufferRegion(hostHandle, copy.offset, scratchHandle, 0, copy.bytes);
			TransitionBuffer(commands, scratchHandle, rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource,
				rhi::ResourceSyncState::ComputeShading, rhi::ResourceAccessType::UnorderedAccess);
			TransitionTexture(commands, copy, rhi::ResourceSyncState::ComputeShading, rhi::ResourceAccessType::ShaderResource, rhi::ResourceLayout::ShaderResource, true);
			break;
		}
		case What::Full: {
			TransitionTexture(commands, copy, rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, false);
			rhi::BufferTextureCopyFootprint region{};
			region.texture = copy.handle;
			region.buffer = hostHandle;
			region.mip = copy.mip;
			region.arraySlice = copy.slice;
			region.footprint = copy.footprint;
			commands.CopyTextureToBuffer(region);
			TransitionTexture(commands, copy, rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource, rhi::ResourceLayout::CopySource, true);
			break;
		}
		case What::Buffer:
			TransitionBuffer(commands, copy.handle, copy.sync, copy.access, rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource);
			commands.CopyBufferRegion(hostHandle, copy.offset, copy.handle, 0, copy.bytes);
			TransitionBuffer(commands, copy.handle, rhi::ResourceSyncState::Copy, rhi::ResourceAccessType::CopySource, copy.sync, copy.access);
			break;
		}
	}
}

std::shared_ptr<const ContentsList> ContentsRun::Plan(const compiler::RenderFrameSnapshot& frame, std::span<const persistent::FrameRebinding> rebindings,
	uint32_t batch, rhi::QueueKind queue, rhi::Device device, runtime::IDescriptorService& descriptors) {
	const auto& graph = *frame.publication->executable->graph;
	const auto& structure = *graph.structure;
	const auto& backings = *frame.initialStates;
	auto list = std::make_shared<ContentsList>();
	list->batch = batch;
	list->reduce = m_request->reduce;
	list->reduceInteger = m_request->reduceInteger;
	bool any = false;
	for (const auto passIndex : graph.batches.at(batch).passes) {
		const auto& pass = structure.passes.at(passIndex);
		auto& out = list->passes.emplace_back();
		out.name = std::string(frame.passes.at(pass.preparedPassIndex).DebugName());
		std::vector<uint32_t> written;
		const auto note = [&](uint32_t resource) {
			if (std::ranges::find(written, resource) == written.end()) written.push_back(resource);
		};
		for (const auto& use : pass.entryStates)
			if (use.state.write) note(use.resource);
		for (const auto& use : pass.exitStates)
			if (use.state.write) note(use.resource);
		for (const auto& access : pass.accesses)
			if (access.write) note(access.resourceIndex);
		for (const auto resource : written) {
			const auto& backing = backings.at(resource);
			const auto* binding = BindingOf(frame, rebindings, resource);
			ContentsList::Copy copy;
			copy.resource = resource;
			copy.handle = backing.resource;
			copy.name = backing.graphResourceKey;
			if (rhi::notes::ResourceNote known; backing.resource.valid() && rhi::notes::Find(backing.resource, known) && known.name[0]) copy.name = known.name;
			const auto leave = [&](std::string why) { out.left.push_back({copy.name, std::move(why)}); };
			if (!backing.resource.valid() || !binding) {
				leave("not a resource of its own (a dependency, or bound at execution)");
				continue;
			}
			copy.aliasPool = backing.aliasPoolID;
			copy.aliasOffset = backing.aliasOffset;
			copy.aliasBytes = backing.aliasSize;
			// The lowest written mip, and its first slice. How far the writes go from there is noted.
			const compiler::CompileStateUse* first = nullptr;
			uint32_t endMip = 0, endSlice = 0;
			for (const auto* uses : {&pass.entryStates, &pass.exitStates})
				for (const auto& use : *uses) {
					if (use.resource != resource || !use.state.write) continue;
					if (!first || use.range.mip < first->range.mip || (use.range.mip == first->range.mip && use.range.slice < first->range.slice)) first = &use;
					endMip = (std::max)(endMip, use.range.mip + use.range.mips);
					endSlice = (std::max)(endSlice, use.range.slice + use.range.slices);
				}
			if (!first) {
				leave("the pass declares no state for its write");
				continue;
			}
			copy.mip = first->range.mip;
			copy.slice = first->range.slice;
			copy.mips = endMip - copy.mip;
			copy.slices = endSlice - copy.slice;
			// What the pass leaves it in.
			const auto* state = &first->state;
			for (const auto& use : pass.exitStates)
				if (use.resource == resource && Covers(use.range, copy.mip, copy.slice)) state = &use.state;
			copy.sync = static_cast<rhi::ResourceSyncState>(state->sync);
			copy.access = static_cast<rhi::ResourceAccessType>(state->access);
			copy.layout = static_cast<rhi::ResourceLayout>(state->layout);
			copy.fixedLayout = backing.shape.commonLayoutOnly;
			const auto& description = binding->description;
			if (!backing.shape.hasLayout) {
				if (backing.heapType != rhi::HeapType::DeviceLocal) {
					leave("host memory");
					continue;
				}
				if (state->access & (rhi::RaytracingAccelerationStructureRead | rhi::RaytracingAccelerationStructureWrite)) {
					leave("an acceleration structure");
					continue;
				}
				if (description.type != rhi::ResourceType::Buffer) {
					leave("a resource that does not say its size");
					continue;
				}
				copy.what = ContentsList::What::Buffer;
				copy.sourceBytes = description.buffer.sizeBytes;
				copy.bytes = (std::min)(copy.sourceBytes, m_request->bufferBytes) & ~uint64_t{3};
				if (!copy.bytes) {
					leave("empty");
					continue;
				}
				copy.offset = Align(list->hostBytes);
				list->hostBytes = copy.offset + copy.bytes;
				out.copies.push_back(std::move(copy));
				any = true;
				continue;
			}
			// A copy queue has no compute and keeps its own layouts.
			if (queue == rhi::QueueKind::Copy) {
				leave("written on a copy queue");
				continue;
			}
			copy.format = description.texture.format;
			copy.width = (std::max)(description.texture.width >> copy.mip, 1u);
			copy.height = (std::max)(description.texture.height >> copy.mip, 1u);
			if (description.texture.sampleCount > 1) {
				leave("multisampled");
				continue;
			}
			if (description.type != rhi::ResourceType::Texture2D) {
				leave(description.type == rhi::ResourceType::Texture3D ? "a volume" : "not a 2D texture");
				continue;
			}
			const bool named = std::ranges::any_of(m_request->full, [&](const std::string& part) {
				return !part.empty() && (copy.name.find(part) != std::string::npos || backing.graphResourceKey.find(part) != std::string::npos);
			});
			if (named || (m_request->fullAliased && backing.aliasSize && !backing.aliasContinues)) {
				auto full = copy;
				full.what = ContentsList::What::Full;
				rhi::FootprintRangeDesc range{};
				range.texture = copy.handle;
				range.firstMip = copy.mip;
				range.firstArraySlice = copy.slice;
				const auto info = device.GetCopyableFootprints(range, &full.footprint, 1);
				if (!info.count) leave("in full: the device gave no layout for the copy");
				else if (m_fullBytes + info.totalBytes > m_request->fullBytes) leave("in full: over the request's bytes");
				else {
					m_fullBytes += info.totalBytes;
					full.offset = Align(list->hostBytes);
					full.footprint.offset += full.offset;
					full.bytes = info.totalBytes;
					list->hostBytes = full.offset + full.bytes;
					out.copies.push_back(std::move(full));
					any = true;
				}
			}
			const auto read = ReadAsOf(description.texture.format);
			const auto& program = read.integer ? m_request->reduceInteger : m_request->reduce;
			if (read.format == rhi::Format::Unknown || (description.resourceFlags & rhi::ResourceFlags::RF_DenyShaderResource) != 0) {
				leave("no shader can read it");
				continue;
			}
			if (!program.pipeline.valid()) {
				leave("no shader for its format");
				continue;
			}
			copy.what = ContentsList::What::Reduced;
			copy.integer = read.integer;
			copy.gridWidth = (std::min)(copy.width, ContentsRequest::kGridWidth);
			copy.gridHeight = (std::min)(copy.height, ContentsRequest::kGridHeight);
			copy.bytes = (uint64_t{copy.GroupsWords()} + uint64_t{copy.gridWidth} * copy.gridHeight * ContentsList::Copy::kCellWords) * 4;
			if (m_reducedBytes + copy.bytes > m_request->reducedBytes) {
				leave("over the request's bytes");
				continue;
			}
			rhi::SrvDesc view{};
			view.dimension = rhi::SrvDim::Texture2DArray;
			view.formatOverride = read.format;
			view.tex2DArray = {.mostDetailedMip = copy.mip, .mipLevels = 1, .firstArraySlice = copy.slice, .arraySize = 1};
			copy.view = descriptors.CreateOwnedShaderResourceView(m_request->deviceOwner, binding->resource, binding->allocationOwner, view);
			if (!copy.view) {
				leave("the device made no view of it");
				continue;
			}
			m_reducedBytes += copy.bytes;
			copy.offset = Align(list->hostBytes);
			list->hostBytes = copy.offset + copy.bytes;
			list->scratchBytes = (std::max)(list->scratchBytes, copy.bytes);
			out.copies.push_back(std::move(copy));
			any = true;
		}
	}
	if (list->scratchBytes) {
		list->scratch = Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, static_cast<uint32_t>(list->scratchBytes / 4), 4, true);
		list->scratch->SetName("org.capture.contents.scratch");
		list->scratch->Materialize();
	}
	if (any) {
		list->host = Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::Readback, Align(list->hostBytes));
		list->host->SetName("org.capture.contents.host");
	}
	lists.push_back(list);
	return list;
}

void ContentsRun::CompareCommands(const PersistentRecording& first, const PersistentRecording& copies) {
	for (size_t batch = 0; batch < first.packets.size() && batch < copies.packets.size(); ++batch) {
		const auto* a = dynamic_cast<const compiler::PreparedRhiExecutionBatch*>(first.packets[batch].get());
		const auto* b = dynamic_cast<const compiler::PreparedRhiExecutionBatch*>(copies.packets[batch].get());
		const auto *left = a ? a->RecordedLists() : nullptr, *right = b ? b->RecordedLists() : nullptr;
		if (!left || !right || left->size() != right->size()) {
			uncompared.push_back(static_cast<uint32_t>(batch));
			continue;
		}
		for (size_t i = 0; i < left->size(); ++i) {
			const auto &x = (*left)[i].log, &y = (*right)[i].log;
			if (!x || !y || x->cut || y->cut) {
				uncompared.push_back(static_cast<uint32_t>(batch));
				continue;
			}
			++comparedLists;
			std::vector<std::pair<Op, size_t>> commands[2];
			VisitCommands(*x, [&](Op op, std::span<const uint32_t> words) { commands[0].emplace_back(op, words.size()); });
			VisitCommands(*y, [&](Op op, std::span<const uint32_t> words) { commands[1].emplace_back(op, words.size()); });
			if (commands[0] != commands[1]) {
				++otherCommands;
				continue;
			}
			comparedWords += x->wordCount;
			for (uint32_t word = 0; word < x->wordCount; ++word) otherWords += x->words[word] != y->words[word];
		}
	}
}

namespace {

std::shared_ptr<ContentsSession> s_contents;
std::string s_contentsFailure;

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

const char* WhatName(ContentsList::What what) {
	switch (what) {
	case ContentsList::What::Reduced: return "reduced";
	case ContentsList::What::Full: return "full";
	default: return "buffer";
	}
}

// The smallest and largest values and the counts of a reduced picture, from its groups' records.
void WriteRange(JsonWriter& json, const ContentsList::Copy& copy, const uint32_t* words) {
	uint64_t nan = 0, infinite = 0, texels = 0;
	std::array<float, 4> least, most;
	std::array<uint32_t, 4> leastInteger, mostInteger;
	least.fill(std::numeric_limits<float>::infinity());
	most.fill(-std::numeric_limits<float>::infinity());
	leastInteger.fill(UINT32_MAX);
	mostInteger.fill(0);
	for (uint32_t group = 0; group < copy.GroupsX() * copy.GroupsY(); ++group, words += ContentsList::Copy::kGroupWords) {
		for (size_t i = 0; i < 4; ++i) {
			least[i] = (std::min)(least[i], std::bit_cast<float>(words[i]));
			most[i] = (std::max)(most[i], std::bit_cast<float>(words[4 + i]));
			leastInteger[i] = (std::min)(leastInteger[i], words[i]);
			mostInteger[i] = (std::max)(mostInteger[i], words[4 + i]);
		}
		nan += words[8];
		infinite += words[9];
		texels += words[10];
	}
	const auto values = [&](std::string_view key, const std::array<float, 4>& floats, const std::array<uint32_t, 4>& integers) {
		json.Key(key);
		json.BeginArray();
		for (size_t i = 0; i < 4; ++i) {
			if (copy.integer) json.WriteNumber(integers[i]);
			else if (std::isfinite(floats[i])) json.WriteRaw(std::format("{}", floats[i]));
			else json.WriteNull();  // no finite texel
		}
		json.EndArray();
	};
	values("min", least, leastInteger);
	values("max", most, mostInteger);
	Field(json, "nan", nan);
	Field(json, "inf", infinite);
	Field(json, "texels", texels);
}

// contents.jsonl and contents.bin. A worker's: the epochs that ran have finished on the GPU, and nothing changes them any more.
std::shared_ptr<const ContentsRecord> BuildContents(const ContentsSession& session) {
	using EpochState = ContentsSession::Epoch::State;
	auto record = std::make_shared<ContentsRecord>();
	JsonWriter json;
	std::string bytes;
	const auto name = [&](uint32_t epoch) { return session.request->epochName ? session.request->epochName(epoch) : "epoch " + std::to_string(epoch); };
	for (const auto& epoch : session.epochs) {
		json.BeginObject();
		Field(json, "kind", "epoch");
		Field(json, "epoch", epoch->epoch);
		Field(json, "name", name(epoch->epoch));
		const auto epochState = epoch->state.load(std::memory_order_acquire);
		if (epochState != EpochState::Submitted) {
			// failure is the host thread's until the state says Failed.
			const auto why = epochState == EpochState::Failed ? epoch->failure : std::string("no run of it had its copies in time");
			Field(json, "failed", why);
			json.EndObject();
			json.NextLine();
			record->failed.push_back(name(epoch->epoch) + ": " + why);
			continue;
		}
		const auto& run = *epoch->run;
		uint64_t device = 0, host = 0;
		for (const auto& list : run.lists) {
			device += list->scratchBytes;
			host += list->host ? list->host->GetSize() : 0;
		}
		record->deviceBytes += device;
		record->hostBytes += host;
		record->recordMilliseconds += run.milliseconds;
		json.Key("run");
		json.BeginObject();
		Field(json, "lease", epoch->ref.lease);
		Field(json, "generation", epoch->ref.generation);
		Field(json, "copy", epoch->ref.copy);
		json.EndObject();
		Field(json, "framesWaited", epoch->ranSeal - epoch->askedSeal);
		Field(json, "batches", run.lists.size());
		// Compared with the recording it stands in for, backing by backing and command by command: a different one is never submitted.
		Field(json, "sameBackings", run.resources);
		Field(json, "sameAliased", run.aliased);
		json.Key("commands");
		json.BeginObject();
		Field(json, "lists", run.comparedLists);
		json.Key("notCompared");
		json.BeginArray();
		for (const auto batch : run.uncompared) json.WriteNumber(uint64_t{batch});
		json.EndArray();
		Field(json, "words", run.comparedWords);
		Field(json, "otherWords", run.otherWords);
		json.EndObject();
		Field(json, "deviceBytes", device);
		Field(json, "hostBytes", host);
		json.Key("recordMilliseconds");
		json.WriteRaw(std::format("{:.3f}", run.milliseconds));
		json.EndObject();
		json.NextLine();
		for (const auto& list : run.lists) {
			void* mapped = nullptr;
			if (list->host) list->host->GetAPIResource().Map(&mapped);
			for (uint32_t index = 0; index < list->passes.size(); ++index) {
				const auto& pass = list->passes[index];
				const bool ran = pass.state.load(std::memory_order_acquire) == ContentsList::kRan;
				++record->passes;
				json.BeginObject();
				Field(json, "kind", "pass");
				Field(json, "epoch", epoch->epoch);
				Field(json, "batch", list->batch);
				Field(json, "pass", index);
				Field(json, "name", pass.name);
				Flag(json, "ran", ran);
				if (!pass.left.empty()) {
					json.Key("left");
					json.BeginArray();
					for (const auto& left : pass.left) {
						json.BeginArray();
						json.WriteString(left.name);
						json.WriteString(left.why);
						json.EndArray();
						++record->left;
					}
					json.EndArray();
				}
				json.EndObject();
				json.NextLine();
				if (!ran) {
					++record->skipped;
					continue;
				}
				if (!mapped) continue;
				for (const auto& copy : pass.copies) {
					const auto* data = static_cast<const char*>(mapped) + copy.offset;
					uint64_t size = copy.bytes;
					json.BeginObject();
					Field(json, "kind", "copy");
					Field(json, "epoch", epoch->epoch);
					Field(json, "batch", list->batch);
					Field(json, "pass", index);
					Field(json, "what", WhatName(copy.what));
					Field(json, "resource", std::format("{}:{}", copy.handle.index, copy.handle.generation));
					Field(json, "name", copy.name);
					if (copy.aliasBytes) {
						Field(json, "aliasPool", copy.aliasPool);
						Field(json, "aliasOffset", copy.aliasOffset);
						Field(json, "aliasBytes", copy.aliasBytes);
					}
					if (copy.what == ContentsList::What::Buffer) {
						Field(json, "sourceBytes", copy.sourceBytes);
					} else {
						Field(json, "format", FormatName(static_cast<uint32_t>(copy.format)));
						Field(json, "width", copy.width);
						Field(json, "height", copy.height);
						Field(json, "mip", copy.mip);
						Field(json, "slice", copy.slice);
						if (copy.mips > 1) Field(json, "writtenMips", copy.mips);
						if (copy.slices > 1) Field(json, "writtenSlices", copy.slices);
					}
					if (copy.what == ContentsList::What::Full) {
						Field(json, "rowPitch", copy.footprint.rowPitch);
						Field(json, "rows", copy.footprint.height);
					} else if (copy.what == ContentsList::What::Reduced) {
						Field(json, "gridWidth", copy.gridWidth);
						Field(json, "gridHeight", copy.gridHeight);
						if (copy.integer) Flag(json, "integer", true);
						WriteRange(json, copy, reinterpret_cast<const uint32_t*>(data));
						data += uint64_t{copy.GroupsWords()} * 4;
						size -= uint64_t{copy.GroupsWords()} * 4;
					}
					Field(json, "offset", bytes.size());
					Field(json, "bytes", size);
					json.EndObject();
					json.NextLine();
					bytes.append(data, size);
					++record->copies;
				}
			}
			if (mapped) list->host->GetAPIResource().Unmap(0, 0);
		}
	}
	record->files.push_back({"contents.jsonl", std::move(json.out)});
	record->files.push_back({"contents.bin", std::move(bytes)});
	return record;
}

void CloseContents() {
	if (!s_contents) return;
	s_contents->closed.store(true, std::memory_order_release);
	s_contents.reset();
}

State StartBuilding() {
	auto& session = *s_contents;
	session.closed.store(true, std::memory_order_release);
	session.building.store(State::Building, std::memory_order_relaxed);
	if (session.request->worker([current = s_contents] {
			auto result = State::Ready;
			try {
				current->record = BuildContents(*current);
			} catch (const std::exception& e) {
				current->failure = e.what();
				result = State::Failed;
			}
			current->building.store(result, std::memory_order_release);
		})) return State::Building;
	s_contentsFailure = "the worker refused the job";
	CloseContents();
	return State::Failed;
}

}  // namespace

bool BeginContents(GraphHost& host, ContentsRequest request, std::string& refused) {
	if (s_contents) return refused = "another request takes copies", false;
	if (!request.worker || request.epochs.empty()) return refused = "the request names no worker or no epoch", false;
	auto session = std::make_shared<ContentsSession>();
	for (const auto epoch : request.epochs) session->epochs.emplace_back(std::make_unique<ContentsSession::Epoch>())->epoch = epoch;
	session->request = std::make_shared<const ContentsRequest>(std::move(request));
	if (!host.PostContents(session)) return refused = "the host records nothing ahead (no async epochs)", false;
	s_contentsFailure.clear();
	s_contents = std::move(session);
	return true;
}

State PollContents(GraphHost&) {
	if (!s_contents) return s_contentsFailure.empty() ? State::Idle : State::Failed;
	auto& session = *s_contents;
	const auto building = session.building.load(std::memory_order_acquire);
	if (building == State::Failed) {
		s_contentsFailure = session.failure;
		CloseContents();
	}
	if (building != State::Taking) return building;
	for (const auto& epoch : session.epochs) {
		using EpochState = ContentsSession::Epoch::State;
		const auto state = epoch->state.load(std::memory_order_acquire);
		if (state == EpochState::Waiting || (state == EpochState::Submitted && !GpuPoint{epoch->points, {}}.Reached())) return State::Taking;
	}
	return StartBuilding();
}

void SettleContents(GraphHost&) {
	if (!s_contents || s_contents->building.load(std::memory_order_acquire) != State::Taking) return;
	for (const auto& epoch : s_contents->epochs) {
		using EpochState = ContentsSession::Epoch::State;
		const auto state = epoch->state.load(std::memory_order_acquire);
		if (state == EpochState::Failed || (state == EpochState::Submitted && GpuPoint{epoch->points, {}}.Reached())) continue;
		// The claim, taken here, keeps later runs from taking copies. One already taken means the GPU still writes them.
		if (state == EpochState::Submitted || epoch->claimed->exchange(true, std::memory_order_acq_rel)) {
			s_contentsFailure = "a run with copies was still on the GPU";
			CloseContents();
			return;
		}
	}
	(void)StartBuilding();
}

std::shared_ptr<const ContentsRecord> TakeContents(GraphHost&) {
	if (!s_contents || s_contents->building.load(std::memory_order_acquire) != State::Ready) return {};
	auto record = s_contents->record;
	CloseContents();
	return record;
}

void CancelContents(GraphHost&) {
	CloseContents();
	s_contentsFailure.clear();
}

std::string ContentsFailure() { return s_contentsFailure; }

}  // namespace org::capture
