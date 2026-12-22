#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Render/RenderGraph/GraphCompiler.h"

namespace org::persistent {

/** @brief A resource placed in shared memory, and the passes of the schedule that use it. */
struct AliasedRange {
	uint32_t resource = 0;  // its index in the schedule's resources
	const void* heap = nullptr;
	uint64_t offset = 0, size = 0;
	std::vector<uint32_t> passes;  // each once
};

/**
 * @brief Looks for two resources that share bytes while the schedule does not keep their uses apart.
 *
 * A pair is fine when every pass of one runs before every pass of the other. "Before" follows the scheduling edges and the order of
 * the batches on each queue, over any number of steps. A pass that uses both is not before itself, so such a pair is refused.
 *
 * Returns the resource indices of the first refused pair (the lowest first resource, then the lowest second one), or nothing when
 * every pair is fine.
 */
std::optional<std::pair<uint32_t, uint32_t>> FindUnorderedAliases(const compiler::Schedule& graph, std::span<const AliasedRange> ranges);

}  // namespace org::persistent
