#include "RenderPasses/RunReadbackPass.h"

#include <algorithm>
#include <utility>

#include "Render/LatchBlock.h"
#include "Render/PassBuilders.h"
#include "Render/RunReadback.h"
#include "Resources/Buffers/Buffer.h"

namespace org {

namespace {
struct RunReadbackBindings {
	std::vector<ResourceBindingToken> sources;  // in the desc's order
};

struct RunReadbackPrepared {
	std::shared_ptr<const RunReadbackPassDesc> desc;
	RunReadbackCopies copies;
	bool operator==(const RunReadbackPrepared&) const = default;
};

class RegionReadbackPass final : public TypedRenderGraphPass<RegionReadbackPass, RunReadbackPrepared, RunReadbackBindings> {
public:
	explicit RegionReadbackPass(std::shared_ptr<const RunReadbackPassDesc> desc) : m_desc(std::move(desc)) {}

	RunReadbackBindings Declare(PassBuilder& builder) {
		if (m_desc->queue) builder.PreferQueue(*m_desc->queue);
		RunReadbackBindings bindings{};
		for (const auto& source : m_desc->sources) bindings.sources.push_back(source(builder));
		if (m_desc->declared) m_desc->declared();
		return bindings;
	}

	// Empty: the recording depends only on its bindings, the run and the prepared copies.
	void Revision(std::vector<uint64_t>&) const {}

	RunReadbackPrepared Prepare(const RunReadbackBindings& bindings, const PassPrepareContext& preparation) const {
		RunReadbackPrepared prepared{m_desc, m_desc->copies ? m_desc->copies(preparation) : m_desc->fixed};
		std::erase_if(prepared.copies.copies, [&](const RunReadbackCopy& copy) {
			return copy.source != RunReadbackCopy::kLatch && copy.source >= bindings.sources.size();
		});
		return prepared;
	}

	static void Record(const RunReadbackBindings& bindings, const RunReadbackPrepared& prepared, PassRecordContext& recording) {
		const auto& desc = *prepared.desc;
		const auto& copies = prepared.copies;
		const auto& readback = copies.readback ? copies.readback : desc.readback;
		const auto run = recording.Run();
		const uint32_t region = readback ? readback->RegionOf(run) : RunReadback::kNoRegion;
		if (region == RunReadback::kNoRegion) return;
		const bool readsLatch = std::ranges::any_of(copies.copies, [](const RunReadbackCopy& copy) { return copy.source == RunReadbackCopy::kLatch; });
		if (readsLatch && !copies.latch) return;
		if (desc.beforeCopies && !desc.beforeCopies(region, recording)) return;
		LatchBlock::Region latch{};
		if (readsLatch) latch = copies.latch->At(run);
		auto& commands = recording.Commands();
		for (const auto& copy : copies.copies) {
			if (copy.source == RunReadbackCopy::kLatch) {
				if (!latch.buffer) continue;
				readback->RecordCopy(commands, region, copy.offset, latch.buffer->GetAPIResource().GetHandle(), latch.offset + copy.sourceOffset,
					copy.bytes);
			} else {
				readback->RecordCopy(commands, region, copy.offset, recording.Resolve(bindings.sources[copy.source]).GetHandle(), copy.sourceOffset,
					copy.bytes);
			}
		}
	}

private:
	std::shared_ptr<const RunReadbackPassDesc> m_desc;
};

struct ListReadbackBindings {
	ResourceBindingToken source;
};

struct ListReadbackPrepared {
	std::shared_ptr<const RunReadback> list;  // holds the set
	const RunReadback::ListSet* set = nullptr;
	bool operator==(const ListReadbackPrepared&) const = default;
};

class ListReadbackPass final : public TypedRenderGraphPass<ListReadbackPass, ListReadbackPrepared, ListReadbackBindings> {
public:
	ListReadbackPass(std::shared_ptr<RunReadback> list, RunReadbackSource source, std::function<uint32_t(const PassPrepareContext&)> items)
		: m_list(std::move(list)), m_source(std::move(source)), m_items(std::move(items)) {}

	ListReadbackBindings Declare(PassBuilder& builder) { return {m_source(builder)}; }

	// Empty: the recording depends only on its binding, the run and the set.
	void Revision(std::vector<uint64_t>&) const {}

	ListReadbackPrepared Prepare(const ListReadbackBindings&, const PassPrepareContext& preparation) const {
		return {m_list, m_list ? m_list->SetFor(m_items(preparation)) : nullptr};
	}

	static void Record(const ListReadbackBindings& bindings, const ListReadbackPrepared& prepared, PassRecordContext& recording) {
		if (!prepared.list || !prepared.set) return;
		prepared.list->RecordList(recording.Commands(), recording.Run(), recording.Resolve(bindings.source).GetHandle(), *prepared.set);
	}

private:
	std::shared_ptr<RunReadback> m_list;
	RunReadbackSource m_source;
	std::function<uint32_t(const PassPrepareContext&)> m_items;
};
} // namespace

std::shared_ptr<RenderPass> MakeRunReadbackPass(RunReadbackPassDesc desc) {
	return std::make_shared<RegionReadbackPass>(std::make_shared<const RunReadbackPassDesc>(std::move(desc)));
}

std::shared_ptr<RenderPass> MakeRunReadbackListPass(std::shared_ptr<RunReadback> list, RunReadbackSource source,
	std::function<uint32_t(const PassPrepareContext&)> items) {
	return std::make_shared<ListReadbackPass>(std::move(list), std::move(source), std::move(items));
}

} // namespace org
