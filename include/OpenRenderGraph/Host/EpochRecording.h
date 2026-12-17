#pragma once

// An epoch recorded ahead for one revision.
// GraphHost keeps its names for these as aliases.

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace org {

struct IHostExecutionData;
struct PersistentRecording;

// An epoch recorded for one revision: its published copies, one per copy of the epoch (Desc::framesInFlight of them). Copy i is
// recorded for the run RunRef::Copy(its copy lease, i), so what it reads per run (LatchBlock regions) stays in place for every
// submission of it. A list cannot be pending twice, so each submission takes a copy whose last run is done. Immutable.
// While the caller holds it, the epoch's tickets admit it as a candidate (RenderGraph::Impl::PrepareRevisionTicket), so it can be
// submitted at any frame; released, it is never admitted again.
struct EpochRecording {
	uint32_t epoch = 0;
	std::vector<std::shared_ptr<const PersistentRecording>> copies;  // by copy index
	std::shared_ptr<const IHostExecutionData> revision;  // what it was recorded for
	uint64_t buildGeneration = 0;  // its epoch's build it was recorded on (BuildGeneration(epoch)): no later build's tickets take it
};

// What RequestEpochRecording completes with: the recording, or the error that stopped it.
using EpochRecordingCallback = std::function<void(std::shared_ptr<const EpochRecording>, std::exception_ptr)>;

// The error a request's done gets when it was dropped unrecorded: its epoch's graph was built again, or the host's thread stopped
// (SetAsyncEpochs, DestroyGraph). Nothing was recorded for it; the caller asks again for the graph as built now, once.
struct EpochRecordingDropped : std::runtime_error {
	explicit EpochRecordingDropped(uint64_t generation)
		: std::runtime_error("an epoch recording request was dropped by a graph build"), buildGeneration(generation) {}
	uint64_t buildGeneration = 0;  // its epoch's build current when it was dropped (BuildGeneration(epoch))
};

}  // namespace org
