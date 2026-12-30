#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "Render/PassBuilders.h"
#include "Render/QueueKind.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"

namespace org {

class LatchBlock;
class RunReadback;

// One copy into the run's region of a region readback (RunReadback::CreateRegions).
struct RunReadbackCopy {
	static constexpr uint32_t kLatch = UINT32_MAX;
	uint32_t source = 0;        // an index into the pass's sources, or kLatch for the run's region of the latch
	uint64_t sourceOffset = 0;  // for kLatch, from the start of the run's latch region
	uint64_t offset = 0;        // in the readback's region
	uint64_t bytes = 0;
	bool operator==(const RunReadbackCopy&) const = default;
};

// What one run copies. The copies must depend only on the run, so a kept recording can replay them.
struct RunReadbackCopies {
	// The region readback of this run, in place of the pass's own. For sources whose size changes without a graph build.
	std::shared_ptr<RunReadback> readback;
	std::shared_ptr<const LatchBlock> latch;  // what kLatch copies read. Without it, a run with a kLatch copy copies nothing.
	std::vector<RunReadbackCopy> copies;
	bool operator==(const RunReadbackCopies&) const = default;
};

// A copy source a pass declares. Returns its token, as PassBuilder::CopySource does.
using RunReadbackSource = std::function<ResourceBindingToken(PassBuilder&)>;

// A RunReadbackSource for anything PassBuilder::CopySource takes.
template<class T>
RunReadbackSource ReadbackSourceOf(T resource) {
	return [resource = std::move(resource)](PassBuilder& builder) { return builder.CopySource(resource); };
}

struct RunReadbackPassDesc {
	std::shared_ptr<RunReadback> readback;  // a region readback. May be null when copies gives one for each run.
	std::vector<RunReadbackSource> sources;
	std::optional<QueueKind> queue;
	// Called when the pass is prepared, once per run. Empty: every run copies fixed.
	std::function<RunReadbackCopies(const PassPrepareContext&)> copies;
	RunReadbackCopies fixed;
	// Called when the pass is recorded, before the copies, with the run's region. A host may read the region here when it knows
	// the region's last copy is done, or record more commands. Returning false leaves the copies out.
	std::function<bool(uint32_t region, PassRecordContext&)> beforeCopies;
	// Called at each declaration, so a host can publish the readback together with the graph that uses it.
	std::function<void()> declared;
};

// A pass that copies sources into the run's region of a region readback. A run without a region (RunReadback::kNoRegion)
// copies nothing. The pass opts into kept-recording reuse: its commands depend only on the run and the prepared copies.
std::shared_ptr<RenderPass> MakeRunReadbackPass(RunReadbackPassDesc desc);

// A pass that copies a GPU-appended list into a list readback (RunReadback::CreateList), through the buffer set that holds
// items(preparation) items. Without such a set the run copies nothing. The pass opts into kept-recording reuse.
std::shared_ptr<RenderPass> MakeRunReadbackListPass(std::shared_ptr<RunReadback> list, RunReadbackSource source,
	std::function<uint32_t(const PassPrepareContext&)> items);

} // namespace org
