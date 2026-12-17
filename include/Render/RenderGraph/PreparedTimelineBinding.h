#pragma once

#include <cstdint>
#include <rhi.h>

namespace org::compiler {

// Numeric IDs are admission identities, never casts of backend handles.
struct PreparedTimelineBinding {
    uint64_t identity;
    rhi::TimelineHandle handle;
};

} // namespace org::compiler
