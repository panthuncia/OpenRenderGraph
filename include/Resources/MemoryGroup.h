#pragma once

#include <cstdint>

namespace org {

// Which blocks a buffer's backing is allocated from.
// - Default: the allocator's shared blocks, with textures and long-lived buffers. The mover may move it.
// - PerFrame: a block pool of its own, for buffers that are made and dropped every few frames (per-frame pools). It never shares
//   a block with a Default allocation, so its churn leaves no holes among long-lived memory. Nothing is moved out of it or into it.
// - Mapped: a block pool of its own per host-visible heap type, for buffers the CPU maps (frame arenas, staged uploads, upload
//   pages, readbacks). A buffer on a host-visible heap with no group chosen is Mapped (BufferBase::GetMemoryGroup). It never
//   moves: a mapping holds the address.
// - MappedLarge: a memory allocation of its own per buffer, for large mapped buffers that come in bursts and go soon after. In the
//   Mapped blocks a small buffer made beside one would keep its whole block. It never moves.
// - Geometry: a block pool of its own with small blocks, for many small device-local buffers that stay a while and then go together
//   (meshes). Their churn leaves no holes among textures, and the mover can empty whole blocks by moving the buffers that are left
//   (MoverSettings::geometry). A buffer whose address someone keeps must be pinned (relocation::Class::Pinned).
enum class MemoryGroup : uint8_t {
    Default,
    PerFrame,
    Mapped,
    MappedLarge,
    Geometry,
};

// The group's name for logs and memory reports.
inline const char* MemoryGroupName(MemoryGroup group) noexcept {
    switch (group) {
    case MemoryGroup::Default: return "Default";
    case MemoryGroup::PerFrame: return "PerFrame";
    case MemoryGroup::Mapped: return "Mapped";
    case MemoryGroup::MappedLarge: return "MappedLarge";
    case MemoryGroup::Geometry: return "Geometry";
    }
    return "Unknown";
}

// Whether a buffer of the group may be moved at all. The relocation class decides about the single buffer.
inline bool MemoryGroupMayMove(MemoryGroup group) noexcept { return group == MemoryGroup::Default || group == MemoryGroup::Geometry; }

} // namespace org
