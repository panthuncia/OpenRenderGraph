#pragma once

// ORG's side of memory write validation (BasicRHI's rhi_memcheck.h): what each recorded list declares it writes, and the pads
// sub-allocators and alias planners leave. Every function is usable whether or not the layer is built
// (OPENRENDERGRAPH_ENABLE_MEMCHECK): without it they return nothing and change nothing.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <rhi_memcheck.h>

namespace org::compiler { struct RenderFrameSnapshot; }

namespace org::memcheck {

/** @brief The write kind of an access mask (rhi::ResourceAccessType bits). */
rhi::memcheck::WriteKind WriteKindOf(uint64_t access) noexcept;

/**
 * @brief The annotation of batch `batch` of a sealed persistent frame: one PassAnnotation per pass of the batch, in recording
 * order, with the uses the compiler holds for it mapped to the frame's backings. Null when memcheck is off or not built.
 */
std::shared_ptr<const rhi::memcheck::ListAnnotation> AnnotateBatch(const compiler::RenderFrameSnapshot& frame, uint32_t batch);

/** @brief An annotation for a list with no pass: its kind, where it came from and what it declares it accesses. */
std::shared_ptr<const rhi::memcheck::ListAnnotation> AnnotateAccesses(rhi::memcheck::ListKind kind, std::string label,
    std::vector<rhi::memcheck::DeclaredUse> accesses);

/** @brief Attaches `annotation` to `list` when the layer is active. */
inline void Annotate(const rhi::CommandList& list, std::shared_ptr<const rhi::memcheck::ListAnnotation> annotation) noexcept {
    if (const auto* hooks = rhi::memcheck::Active(); hooks && hooks->annotate && annotation) hooks->annotate(list, std::move(annotation));
}

/** @brief Where an alias planner puts an item with pads: the bytes it reserves, and the resource's offset inside them. */
struct Placement {
    uint64_t size = 0;
    uint64_t offset = 0;
};

/**
 * @brief The space an alias planner reserves for `size` bytes at `alignment`, with the active layer's alias pad on each side
 * rounded up to the alignment. Without memcheck it is {size, 0}, so planners that use it lay out exactly as before.
 */
inline Placement PaddedPlacement(uint64_t size, uint64_t alignment) noexcept {
    const auto* hooks = rhi::memcheck::Active();
    const uint64_t pad = hooks ? hooks->aliasPad : 0;
    if (!pad) return {size, 0};
    const uint64_t align = alignment ? alignment : 1;
    const uint64_t rounded = (pad + align - 1) / align * align;
    return {size + 2 * rounded, rounded};
}

} // namespace org::memcheck
