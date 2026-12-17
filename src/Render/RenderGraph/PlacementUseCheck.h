#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "Render/RenderGraph/PersistentGraph.h"

namespace org {
class Resource;
}

// Finds work submitted with the old place of a resource that moved (FramePlacementSettings::checkUses, a development switch).
//
// Placed resources share memory, so after a move another resource writes the bytes a resource had. Work that still names them reads or
// writes the wrong contents, and nothing else reports it: the old memory is alive, so the access is valid to the device. Submissions
// commit in order, so the rule is simple: no submission binds an older backing of a resource than one committed before it, if either
// backing is placed in shared memory.
namespace org::placement_check {

void SetOn(bool on) noexcept;
bool On() noexcept;

// A planner placed the resource: its name, for the report. Any thread.
void NoteName(const Resource& resource);

// A submission of the epoch was committed, with these bindings. Under the sequencer, in the order of the commits.
void NoteCommitted(uint32_t epoch, const std::shared_ptr<const persistent::SelectedPublication>& publication,
	const persistent::SharedFrameRebindings& rebindings);

// How many times a submission bound an old backing, since startup. Any thread.
uint64_t StaleUses() noexcept;

}  // namespace org::placement_check
