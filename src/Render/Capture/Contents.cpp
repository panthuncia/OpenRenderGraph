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
// And its rows this.
constexpr uint32_t kRowPitch = 256;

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

// Whether the texture can be a depth buffer.
bool MayBeDepth(rhi::Format format) {
	using enum rhi::Format;
	switch (format) {
	case R32_Typeless: case D32_Float: case R24G8_Typeless: case D24_UNorm_S8_UInt: case R32G8X24_Typeless: case D32_Float_S8X24_UInt: case R16_Typeless: case D16_UNorm:
		return true;
	default: return false;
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
	RecordCopies(commands, pass.copies);
}

void ContentsList::RecordInputs(rhi::CommandList& commands, uint32_t pass) const { RecordCopies(commands, passes[pass].inputs); }

void ContentsList::RecordCopies(rhi::CommandList& commands, const std::vector<Copy>& copies) const {
	if (copies.empty()) return;
	static constinit Unlogged unlogged;
	const rhi::notes::Scope scope(&unlogged);
	const auto hostHandle = host->GetAPIResource().GetHandle();
	for (const auto& copy : copies) {
		switch (copy.what) {
		case What::Reduced: {
			TransitionTexture(commands, copy, rhi::ResourceSyncState::ComputeShading, rhi::ResourceAccessType::ShaderResource, rhi::ResourceLayout::ShaderResource, false);
			const auto& program = copy.volume ? reduceVolume : copy.integer ? reduceInteger : reduce;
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
			region.x = copy.x;
			region.y = copy.y;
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

namespace {

// The reduce shader's output on the largest grid.
constexpr uint64_t kScratchBytes = (uint64_t{(ContentsRequest::kGridWidth + 7) / 8} * ((ContentsRequest::kGridHeight + 7) / 8) * ContentsList::Copy::kGroupWords
	+ uint64_t{ContentsRequest::kGridWidth} * ContentsRequest::kGridHeight * ContentsList::Copy::kCellWords) * 4;

// The order the bytes are spent in. A full copy with n > 1 comes at kFull + n, and a pass's picture i at kPicture + i.
// What a pass that is not expected to run writes comes at kIdle or later, except what was asked for first.
constexpr uint32_t kArguments = 0, kFirst = 1, kReduced = 2, kPart = 3, kEnds = 4, kBuffer = 5, kFull = 6, kPicture = kFull + 256, kIdle = 1u << 24;

uint32_t FullOrder(uint8_t full) { return full == 1 ? kFirst : kFull + full; }

// Every pass has its first picture before any has its second. One that writes a texture per layer and face has hundreds of them,
// enough for the whole budget. So do the hundreds of passes that draw one menu each into one texture: copy.order comes in as the
// rounds a texture's own writes put it back.
constexpr uint32_t kWritesARound = 16;

void OrderPictures(std::vector<ContentsList::Copy>& copies) {
	uint32_t pictures = 0;
	for (auto& copy : copies)
		if (copy.what == ContentsList::What::Reduced) {
			const auto round = copy.order + pictures++;
			copy.order = !round ? kReduced : copy.last || copy.kept ? kEnds : kPicture + round;
		}
}

// What the request asks for of a batch's passes: every copy with its size, and nothing made yet.
std::vector<ContentsList::Pass> Survey(const ContentsRequest& request, const ContentsBudget& budget, uint32_t epoch, const compiler::RenderFrameSnapshot& frame,
	std::span<const persistent::FrameRebinding> rebindings, uint32_t batch, bool copyQueue, rhi::Device device) {
	const auto& graph = *frame.publication->executable->graph;
	const auto& structure = *graph.structure;
	const auto& backings = *frame.initialStates;
	// The batch and the pass that write a resource last, and the ones an indirect command reads.
	std::vector<uint32_t> lastWriter(backings.size(), UINT32_MAX);
	// Per written resource, how many passes wrote it up to each of this batch's.
	std::vector<uint32_t> writes(backings.size(), 0);
	std::map<std::pair<uint32_t, uint32_t>, uint32_t> writesBefore;
	std::vector<uint8_t> arguments(backings.size(), 0);
	// The pass that uses it first, when that is a read of something this epoch is the first to use.
	std::vector<uint32_t> firstReader(backings.size(), UINT32_MAX);
	std::vector<uint8_t> used(backings.size(), 0);
	for (const auto& each : graph.batches)
		for (const auto passIndex : each.passes) {
			const auto& pass = structure.passes.at(passIndex);
			const bool idle = request.idle && request.idle(frame.passes.at(pass.preparedPassIndex).DebugName());
			for (const auto& use : pass.entryStates) {
				if (idle || used.at(use.resource)) continue;
				if (use.state.write) used.at(use.resource) = 1;
				else firstReader.at(use.resource) = passIndex;
			}
			for (const auto& use : pass.entryStates)
				if (!idle) used.at(use.resource) = 1;
			for (const auto* uses : {&pass.entryStates, &pass.exitStates})
				for (const auto& use : *uses) {
					if (use.state.write && lastWriter.at(use.resource) != passIndex) {
						lastWriter.at(use.resource) = passIndex;
						const auto before = writes.at(use.resource)++;
						if (&each == &graph.batches.at(batch)) writesBefore.emplace(std::pair(passIndex, use.resource), before);
					}
					if (use.state.access & rhi::ResourceAccessType::IndirectArgument) arguments.at(use.resource) = 1;
				}
		}
	std::vector<ContentsList::Pass> passes;
	for (const auto passIndex : graph.batches.at(batch).passes) {
		const auto& pass = structure.passes.at(passIndex);
		auto& out = passes.emplace_back();
		out.name = std::string(frame.passes.at(pass.preparedPassIndex).DebugName());
		const auto survey = [&](uint32_t resource, bool input, bool kept = false) {
			const auto& backing = backings.at(resource);
			const auto* binding = BindingOf(frame, rebindings, resource);
			ContentsList::Copy copy;
			copy.resource = resource;
			copy.handle = backing.resource;
			copy.name = backing.graphResourceKey;
			rhi::notes::ResourceNote known;
			const bool noted = backing.resource.valid() && rhi::notes::Find(backing.resource, known);
			if (noted && known.name[0]) copy.name = known.name;
			const auto leave = [&](std::string why) { out.left.push_back({copy.name, (input ? "as an input: " : "") + std::move(why)}); };
			if (!backing.resource.valid() || !binding) {
				if (!input) leave("not a resource of its own (a dependency, or bound at execution)");
				return;
			}
			copy.kept = kept;
			copy.aliasPool = backing.aliasPoolID;
			copy.aliasOffset = backing.aliasOffset;
			copy.aliasBytes = backing.aliasSize;
			// The lowest mip of the uses, and its first slice. How far they go from there is noted.
			const compiler::CompileStateUse* first = nullptr;
			uint32_t endMip = 0, endSlice = 0;
			const auto look = [&](const std::vector<compiler::CompileStateUse>& uses) {
				for (const auto& use : uses) {
					if (use.resource != resource || (!input && !use.state.write)) continue;
					if (!first || use.range.mip < first->range.mip || (use.range.mip == first->range.mip && use.range.slice < first->range.slice)) first = &use;
					endMip = (std::max)(endMip, use.range.mip + use.range.mips);
					endSlice = (std::max)(endSlice, use.range.slice + use.range.slices);
				}
			};
			look(pass.entryStates);
			if (!input) look(pass.exitStates);
			if (!first) {
				if (!input) leave("the pass declares no state for its write");
				return;
			}
			copy.mip = first->range.mip;
			copy.slice = first->range.slice;
			copy.mips = endMip - copy.mip;
			copy.slices = endSlice - copy.slice;
			// What the subresource is in where the copy is made.
			const auto stateOf = [&](ContentsList::Copy& of) {
				const auto* state = &first->state;
				for (const auto& use : pass.entryStates)
					if (use.resource == resource && (input || use.state.write) && Covers(use.range, of.mip, of.slice)) state = &use.state;
				if (!input)
					for (const auto& use : pass.exitStates)
						if (use.resource == resource && Covers(use.range, of.mip, of.slice)) state = &use.state;
				of.sync = static_cast<rhi::ResourceSyncState>(state->sync);
				of.access = static_cast<rhi::ResourceAccessType>(state->access);
				of.layout = static_cast<rhi::ResourceLayout>(state->layout);
			};
			stateOf(copy);
			copy.fixedLayout = backing.shape.commonLayoutOnly;
			auto description = binding->description;
			// A texture's description may be of a 2D texture for an imported volume, and is empty for a depth texture. The device knows what it made.
			const auto madeAs = noted ? static_cast<rhi::ResourceType>(known.type) : rhi::ResourceType::Unknown;
			if (madeAs == rhi::ResourceType::Texture2D || madeAs == rhi::ResourceType::Texture3D) {
				description.type = madeAs;
				description.texture.format = static_cast<rhi::Format>(known.format);
				description.texture.width = known.width;
				description.texture.height = known.height;
				description.texture.depthOrLayers = known.depthOrLayers;
				description.texture.sampleCount = known.samples;
			}
			WriteInfo info{.epoch = epoch, .pass = out.name, .name = copy.name, .key = backing.graphResourceKey, .input = input, .kept = kept,
				.last = lastWriter.at(resource) == passIndex, .aliased = backing.aliasSize && !backing.aliasContinues};
			const auto choose = [&] { return request.policy ? request.policy(info) : CopyChoice{}; };
			if (!backing.shape.hasLayout) {
				if (input && !request.policy) return;
				if (backing.heapType != rhi::HeapType::DeviceLocal) return input ? void() : leave("host memory");
				if (first->state.access & (rhi::RaytracingAccelerationStructureRead | rhi::RaytracingAccelerationStructureWrite)) return leave("an acceleration structure");
				if (description.type != rhi::ResourceType::Buffer) return leave("a resource that does not say its size");
				copy.what = ContentsList::What::Buffer;
				copy.sourceBytes = info.bytes = description.buffer.sizeBytes;
				const auto choice = choose();
				if (input) {
					// Of a read buffer only a whole copy that was asked for.
					copy.bytes = copy.sourceBytes & ~uint64_t{3};
					copy.order = FullOrder(choice.full);
					if (choice.full && copy.bytes) out.inputs.push_back(std::move(copy));
					return;
				}
				if (!choice.taken) return leave("not asked for");
				copy.bytes = (std::min)(copy.sourceBytes, request.bufferBytes) & ~uint64_t{3};
				if (!copy.bytes) return leave("empty");
				copy.order = choice.full == 1 ? kFirst : arguments.at(resource) ? kArguments : kBuffer;
				if (choice.full) {
					copy.restBytes = (copy.sourceBytes & ~uint64_t{3}) - copy.bytes;
					copy.restOrder = choice.full != 1 && arguments.at(resource) ? kArguments : FullOrder(choice.full);
				}
				out.copies.push_back(std::move(copy));
				return;
			}
			if (description.type != rhi::ResourceType::Texture2D && description.type != rhi::ResourceType::Texture3D) return leave("not a 2D texture or a volume");
			copy.format = description.texture.format;
			copy.width = (std::max)(description.texture.width >> copy.mip, 1u);
			copy.height = (std::max)(description.texture.height >> copy.mip, 1u);
			const bool volume = copy.volume = description.type == rhi::ResourceType::Texture3D;
			if (volume) copy.depth = (std::max)(uint32_t{description.texture.depthOrLayers} >> copy.mip, 1u);
			info.texture = true;
			info.format = copy.format;
			info.width = copy.width;
			info.height = copy.height;
			info.depth = copy.depth;
			const auto choice = choose();
			// A copy queue has no compute and keeps its own layouts.
			if (copyQueue) return input ? void() : leave("written on a copy queue");
			if (description.texture.sampleCount > 1) return leave("multisampled");
			auto& copies = input ? out.inputs : out.copies;
			if (choice.full && !volume) {
				auto full = copy;
				full.what = ContentsList::What::Full;
				full.order = FullOrder(choice.full);
				rhi::FootprintRangeDesc range{};
				range.texture = copy.handle;
				range.firstMip = copy.mip;
				range.firstArraySlice = copy.slice;
				const auto layout = device.GetCopyableFootprints(range, &full.footprint, 1);
				// D3D12 copies a depth plane whole or not at all.
				const auto &part = choice.part;
				if (layout.count) {
					full.bytes = layout.totalBytes;
					if (part.width && part.height && !MayBeDepth(copy.format) && !rhi::helpers::IsBlockCompressed(copy.format) && part.x < copy.width && part.y < copy.height) {
						if (full.order != kFirst) full.order = kPart;
						full.x = part.x;
						full.y = part.y;
						full.footprint.width = (std::min)(part.width, copy.width - part.x);
						full.footprint.height = (std::min)(part.height, copy.height - part.y);
						full.footprint.rowPitch = (rhi::helpers::BytesPerBlock(copy.format) * full.footprint.width + kRowPitch - 1) / kRowPitch * kRowPitch;
						full.bytes = uint64_t{full.footprint.rowPitch} * full.footprint.height;
					}
					copies.push_back(std::move(full));
				} else
					leave("in full: the device gave no layout for the copy");
			}
			if (input && !kept) return;
			if (!choice.taken) return input ? void() : leave("not asked for");
			const auto read = ReadAsOf(description.texture.format);
			const auto& program = volume ? request.reduceVolume : read.integer ? request.reduceInteger : request.reduce;
			if (read.format == rhi::Format::Unknown || (description.resourceFlags & rhi::ResourceFlags::RF_DenyShaderResource) != 0) return leave("no shader can read it");
			if (!program.pipeline.valid() || (volume && read.integer)) return leave("no shader for its format");
			copy.what = ContentsList::What::Reduced;
			const auto before = writesBefore.find({passIndex, resource});
			copy.last = info.last;
			copy.order = info.last || before == writesBefore.end() ? 0 : before->second / kWritesARound;
			copy.integer = read.integer;
			copy.gridWidth = (std::min)(copy.width, ContentsRequest::kGridWidth);
			copy.gridHeight = (std::min)(copy.height, ContentsRequest::kGridHeight);
			copy.bytes = (uint64_t{copy.GroupsWords()} + uint64_t{copy.gridWidth} * copy.gridHeight * ContentsList::Copy::kCellWords) * 4;
			// A picture per written slice of the mip.
			const auto slices = volume ? 1u : (std::clamp)(copy.slices, 1u, (std::max)(request.slices, 1u));
			for (uint32_t slice = 0; slice < slices; ++slice) {
				auto each = copy;
				each.slice += slice;
				each.slices = 1;
				stateOf(each);
				copies.push_back(std::move(each));
			}
			if (!volume && slices < copy.slices) leave(std::format("{} more slices", copy.slices - slices));
		};
		if (!copyQueue) {
			const bool all = request.inputs && request.inputs(out.name);
			std::vector<uint32_t> read;
			for (const auto& use : pass.entryStates) {
				const auto& backing = backings.at(use.resource);
				const bool kept = firstReader.at(use.resource) == passIndex && !backing.aliasSize && budget.FirstUsedIn(backing.resource, epoch);
				if ((!all && !kept) || std::ranges::find(read, use.resource) != read.end()) continue;
				read.push_back(use.resource);
				survey(use.resource, true, kept);
			}
		}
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
		for (const auto resource : written) survey(resource, false);
		OrderPictures(out.inputs);
		OrderPictures(out.copies);
		if (request.idle && request.idle(out.name))
			for (auto* copies : {&out.inputs, &out.copies})
				for (auto& copy : *copies) {
					if (copy.order != kFirst) copy.order += kIdle;
					if (copy.restOrder != kFirst) copy.restOrder += kIdle;
				}
	}
	return passes;
}

// Calls back with each copy, its key in the budget and the vector it is in. Passes of one name in a batch are told apart by their place.
template <class F>
void EachKey(uint32_t epoch, uint32_t batch, std::vector<ContentsList::Pass>& passes, F&& f) {
	for (size_t index = 0; index < passes.size(); ++index) {
		size_t twin = 0;
		for (size_t i = 0; i < index; ++i) twin += passes[i].name == passes[index].name;
		for (const bool input : {true, false})
			for (auto& copy : input ? passes[index].inputs : passes[index].copies)
				f(passes[index], copy, std::format("{} {} {} {} {} {} {} {} {} {}", epoch, batch, passes[index].name, twin, input, static_cast<int>(copy.what),
					copy.name, copy.mip, copy.slice, copy.bytes));
	}
}

}  // namespace

void ContentsBudget::Decide(std::vector<Wish> wishes) {
	std::ranges::stable_sort(wishes, {}, &Wish::order);
	for (auto& wish : wishes) (void)Take(wish.key, wish.bytes);
}

void ContentsBudget::NoteUses(const ContentsRequest& request, uint32_t epoch, const compiler::RenderFrameSnapshot& frame) {
	const auto& graph = *frame.publication->executable->graph;
	for (const auto& batch : graph.batches)
		for (const auto passIndex : batch.passes) {
			const auto& pass = graph.structure->passes.at(passIndex);
			if (request.idle && request.idle(frame.passes.at(pass.preparedPassIndex).DebugName())) continue;
			for (const auto& use : pass.entryStates)
				if (const auto& handle = frame.initialStates->at(use.resource).resource; handle.valid()) m_firstUse.try_emplace({handle.index, handle.generation}, epoch);
		}
}

bool ContentsBudget::FirstUsedIn(const rhi::ResourceHandle& handle, uint32_t epoch) const {
	const auto found = m_firstUse.find({handle.index, handle.generation});
	return found != m_firstUse.end() && found->second == epoch;
}

bool ContentsBudget::Take(const std::string& key, uint64_t bytes) {
	const auto [decided, made] = m_decided.try_emplace(key, false);
	if (made && Align(bytes) <= m_left) {
		m_left -= Align(bytes);
		decided->second = true;
	}
	return decided->second;
}

std::shared_ptr<Buffer> ContentsBudget::HostFor(uint32_t epoch, uint32_t batch, uint64_t bytes) {
	auto& host = m_host[{epoch, batch}];
	if (!host || host->GetSize() < bytes) {
		host = Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::Readback, bytes);
		host->SetName("org.capture.contents.host");
	}
	return host;
}

std::shared_ptr<Buffer> ContentsBudget::ScratchOn(uint32_t queueSlot) {
	auto& scratch = m_scratch[queueSlot];
	if (!scratch) {
		scratch = Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, static_cast<uint32_t>(kScratchBytes / 4), 4, true);
		scratch->SetName("org.capture.contents.scratch");
		scratch->Materialize();
	}
	return scratch;
}

std::vector<ContentsBudget::Wish> ContentsRun::Wishes(const ContentsRequest& request, const ContentsBudget& budget, uint32_t epoch, const compiler::RenderFrameSnapshot& frame,
	std::span<const persistent::FrameRebinding> rebindings, const std::function<bool(uint32_t)>& copyQueue, rhi::Device device) {
	std::vector<ContentsBudget::Wish> wishes;
	const auto& batches = frame.publication->executable->graph->batches;
	for (uint32_t batch = 0; batch < batches.size(); ++batch) {
		auto passes = Survey(request, budget, epoch, frame, rebindings, batch, copyQueue(batches[batch].queue), device);
		EachKey(epoch, batch, passes, [&](ContentsList::Pass&, ContentsList::Copy& copy, std::string key) {
			if (copy.restBytes) wishes.push_back({copy.restOrder, key + " rest", copy.restBytes});
			wishes.push_back({copy.order, std::move(key), copy.bytes});
		});
	}
	return wishes;
}

std::shared_ptr<const ContentsList> ContentsRun::Plan(const compiler::RenderFrameSnapshot& frame, std::span<const persistent::FrameRebinding> rebindings,
	uint32_t batch, rhi::QueueKind queue, rhi::Device device, runtime::IDescriptorService& descriptors) {
	auto list = std::make_shared<ContentsList>();
	list->batch = batch;
	list->reduce = m_request->reduce;
	list->reduceInteger = m_request->reduceInteger;
	list->reduceVolume = m_request->reduceVolume;
	list->passes = Survey(*m_request, *m_budget, m_epoch, frame, rebindings, batch, queue == rhi::QueueKind::Copy, device);
	const auto slot = frame.publication->executable->graph->batches.at(batch).queue;
	EachKey(m_epoch, batch, list->passes, [&](ContentsList::Pass& pass, ContentsList::Copy& copy, std::string key) {
		const auto over = [&](const char* what, uint64_t bytes) {
			pass.left.push_back({copy.name, std::format("{}over the budget ({:.1f} MB)", what, static_cast<double>(bytes) / 1048576.0), true});
		};
		if (!m_budget->Take(key, copy.bytes)) {
			over(copy.what == ContentsList::What::Full ? "in full: " : "", copy.bytes);
			copy.bytes = 0;
			return;
		}
		if (copy.restBytes) {
			if (m_budget->Take(key + " rest", copy.restBytes)) copy.bytes += copy.restBytes;
			else over("the rest: ", copy.restBytes);
		}
		if (copy.what == ContentsList::What::Reduced) {
			const auto* binding = BindingOf(frame, rebindings, copy.resource);
			rhi::SrvDesc view{};
			view.formatOverride = ReadAsOf(copy.format).format;
			if (copy.volume) {
				view.dimension = rhi::SrvDim::Texture3D;
				view.tex3D = {.mostDetailedMip = copy.mip, .mipLevels = 1};
			} else {
				view.dimension = rhi::SrvDim::Texture2DArray;
				view.tex2DArray = {.mostDetailedMip = copy.mip, .mipLevels = 1, .firstArraySlice = copy.slice, .arraySize = 1};
			}
			copy.view = descriptors.CreateOwnedShaderResourceView(m_request->deviceOwner, binding->resource, binding->allocationOwner, view);
			if (!copy.view) {
				pass.left.push_back({copy.name, "the device made no view of it"});
				copy.bytes = 0;
				return;
			}
			if (!list->scratch) list->scratch = m_budget->ScratchOn(slot);
		}
		copy.offset = Align(list->hostBytes);
		copy.footprint.offset += copy.offset;
		list->hostBytes = copy.offset + copy.bytes;
	});
	for (auto& pass : list->passes)
		for (auto* copies : {&pass.inputs, &pass.copies}) std::erase_if(*copies, [](const auto& copy) { return !copy.bytes; });
	if (list->hostBytes) list->host = m_budget->HostFor(m_epoch, batch, Align(list->hostBytes));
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
uint32_t s_contentsRuns = 0;  // the frame's, for ContentsGate::order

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
void WriteRange(JsonWriter& json, const ContentsList::Copy& copy, const uint32_t* words, ContentsRecord::Copy& indexed) {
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
	indexed.nan = nan;
	indexed.infinite = infinite;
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
	std::vector<const Buffer*> scratches;
	// In the order the frame ran them.
	std::vector<const ContentsSession::Epoch*> epochs;
	for (const auto& epoch : session.epochs) epochs.push_back(epoch.get());
	std::ranges::stable_sort(epochs, {}, [](const auto* epoch) { return epoch->gate->order; });
	for (const auto* epoch : epochs) {
		const auto epochState = epoch->state.load(std::memory_order_acquire);
		// An epoch the host has and the frame did not run is no failure when nobody named it.
		if (epochState != EpochState::Submitted && epoch->absent && session.request->epochs.empty()) continue;
		json.BeginObject();
		Field(json, "kind", "epoch");
		Field(json, "epoch", epoch->epoch);
		Field(json, "name", name(epoch->epoch));
		if (epochState != EpochState::Submitted) {
			// failure is the host thread's until the state says Failed.
			const auto why = epochState == EpochState::Failed ? epoch->failure
				: epoch->missed ? std::string("its run in the frame had no recording with copies") : std::string("it had no run in the frame");
			Field(json, "failed", why);
			json.EndObject();
			json.NextLine();
			record->failed.push_back(name(epoch->epoch) + ": " + why);
			continue;
		}
		const auto& run = *epoch->run;
		uint64_t device = 0, host = 0;
		for (const auto& list : run.lists) {
			host += list->hostBytes;
			if (!list->scratch || std::ranges::find(scratches, list->scratch.get()) != scratches.end()) continue;
			scratches.push_back(list->scratch.get());
			device += list->scratch->GetSize();
		}
		++record->epochs;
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
		// Lists whose passes record other commands now than when the epoch's own recording was made.
		Field(json, "otherLists", run.otherCommands);
		Field(json, "batches", run.lists.size());
		// Compared with the recording it stands in for, backing by backing: one with others is never submitted.
		Field(json, "sameBackings", run.resources);
		Field(json, "sameAliased", run.aliased);
		json.Key("commands");
		json.BeginObject();
		Field(json, "lists", run.comparedLists);
		json.Key("changedPasses");
		json.BeginArray();
		for (const auto& pass : run.changedPasses) json.WriteString(pass);
		json.EndArray();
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
						if (left.budget) record->overBudget.push_back(std::format("{}/{}: {}, {}", name(epoch->epoch), pass.name, left.name, left.why));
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
				const auto write = [&](const ContentsList::Copy& copy, bool input) {
					const auto* data = static_cast<const char*>(mapped) + copy.offset;
					uint64_t size = copy.bytes;
					ContentsRecord::Copy indexed{.epoch = epoch->epoch, .batch = list->batch, .position = index, .pass = pass.name, .name = copy.name,
						.what = static_cast<ContentsRecord::What>(copy.what), .input = input, .kept = copy.kept, .integer = copy.integer, .format = copy.format,
						.width = copy.width, .height = copy.height, .depth = copy.depth, .mip = copy.mip, .slice = copy.slice, .gridWidth = copy.gridWidth,
						.gridHeight = copy.gridHeight, .x = copy.x, .y = copy.y, .columns = copy.footprint.width, .rows = copy.footprint.height,
						.rowPitch = copy.footprint.rowPitch};
					json.BeginObject();
					Field(json, "kind", "copy");
					Field(json, "epoch", epoch->epoch);
					Field(json, "batch", list->batch);
					Field(json, "pass", index);
					Field(json, "what", WhatName(copy.what));
					if (input) Flag(json, "input", true);
					if (copy.kept) Flag(json, "kept", true);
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
						if (copy.depth > 1) Field(json, "depth", copy.depth);
						Field(json, "mip", copy.mip);
						Field(json, "slice", copy.slice);
						if (copy.mips > 1) Field(json, "writtenMips", copy.mips);
						if (copy.slices > 1) Field(json, "writtenSlices", copy.slices);
					}
					if (copy.what == ContentsList::What::Full) {
						Field(json, "rowPitch", copy.footprint.rowPitch);
						Field(json, "rows", copy.footprint.height);
						if (copy.footprint.width < copy.width || copy.footprint.height < copy.height) {
							Field(json, "x", copy.x);
							Field(json, "y", copy.y);
							Field(json, "columns", copy.footprint.width);
						}
					} else if (copy.what == ContentsList::What::Reduced) {
						Field(json, "gridWidth", copy.gridWidth);
						Field(json, "gridHeight", copy.gridHeight);
						if (copy.integer) Flag(json, "integer", true);
						WriteRange(json, copy, reinterpret_cast<const uint32_t*>(data), indexed);
						data += uint64_t{copy.GroupsWords()} * 4;
						size -= uint64_t{copy.GroupsWords()} * 4;
					}
					Field(json, "offset", bytes.size());
					Field(json, "bytes", size);
					json.EndObject();
					json.NextLine();
					indexed.offset = bytes.size();
					indexed.bytes = size;
					record->index.push_back(std::move(indexed));
					bytes.append(data, size);
					++record->copies;
				};
				for (const auto& copy : pass.inputs) write(copy, true);
				for (const auto& copy : pass.copies) write(copy, false);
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

void NoteContentsRun(uint32_t epoch, uint64_t ticket) noexcept {
	if (!s_contents) return;
	if (auto* entry = s_contents->Find(epoch)) {
		if (!entry->gate->runs) entry->gate->order = s_contentsRuns++;
		entry->gate->Run(ticket);
	}
}

bool BeginContents(GraphHost& host, ContentsRequest request, std::string& refused) {
	if (s_contents) return refused = "another request takes copies", false;
	if (!request.worker) return refused = "the request names no worker", false;
	auto session = std::make_shared<ContentsSession>();
	for (const auto epoch : request.epochs) session->epochs.emplace_back(std::make_unique<ContentsSession::Epoch>())->epoch = epoch;
	session->budget = std::make_shared<ContentsBudget>(request.hostBytes);
	session->request = std::make_shared<const ContentsRequest>(std::move(request));
	if (!host.PostContents(session)) return refused = "the host records nothing ahead (no async epochs)", false;
	s_contentsFailure.clear();
	s_contents = std::move(session);
	return true;
}

State PollContents(GraphHost&) {
	using EpochState = ContentsSession::Epoch::State;
	using Phase = ContentsSession::Phase;
	if (!s_contents) return s_contentsFailure.empty() ? State::Idle : State::Failed;
	auto& session = *s_contents;
	const auto building = session.building.load(std::memory_order_acquire);
	if (building == State::Failed) {
		s_contentsFailure = session.failure;
		CloseContents();
	}
	if (building != State::Taking) return building;
	// What the frame that just ended did.
	s_contentsRuns = 0;
	if (session.phase == Phase::Preparing) {
		bool any = false, all = true, unseen = false, failed = true;
		for (const auto& epoch : session.epochs) {
			auto& gate = *epoch->gate;
			const bool fails = epoch->state.load(std::memory_order_acquire) == EpochState::Failed;
			failed = failed && fails;
			if (gate.runs) {
				any = true;
				all = all && (gate.Covered() || fails);
				epoch->order.store(gate.order, std::memory_order_relaxed);
				unseen = unseen || !epoch->seen.exchange(true, std::memory_order_release);
			}
			gate.runs = 0;
		}
		if (any && !unseen) session.settled.store(true, std::memory_order_release);
		if (failed) return StartBuilding();
		return any && all ? State::Prepared : State::Taking;
	}
	if (session.phase == Phase::Armed) {
		for (const auto& epoch : session.epochs) {
			auto& gate = *epoch->gate;
			gate.armed = false;
			epoch->absent = !gate.runs;
			epoch->missed = gate.runs && !gate.claimed.load(std::memory_order_relaxed);
		}
		session.phase = Phase::Taken;
	}
	for (const auto& epoch : session.epochs) {
		if (epoch->absent || epoch->missed) continue;
		const auto state = epoch->state.load(std::memory_order_acquire);
		if (state == EpochState::Waiting || (state == EpochState::Submitted && !GpuPoint{epoch->points, {}}.Reached())) return State::Taking;
	}
	return StartBuilding();
}

bool ArmContents(GraphHost&) {
	if (!s_contents || s_contents->phase != ContentsSession::Phase::Preparing || s_contents->building.load(std::memory_order_acquire) != State::Taking) return false;
	s_contents->phase = ContentsSession::Phase::Armed;
	for (const auto& epoch : s_contents->epochs) {
		epoch->gate->armed = true;
		epoch->gate->runs = 0;
	}
	return true;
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
