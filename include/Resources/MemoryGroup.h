#pragma once

#include <cstdint>

namespace org {

// Which blocks a buffer's or a texture's backing is allocated from.
// - Default: the allocator's shared blocks, with textures and long-lived buffers. The mover may move it.
// - PerFrame: a block pool of its own, for buffers that are made and dropped every few frames (per-frame pools). It never shares
//   a block with a Default allocation, so its churn leaves no holes among long-lived memory. Nothing is moved out of it or into it.
// - Mapped: a block pool of its own per host-visible heap type, for buffers the CPU maps (frame arenas, staged uploads, upload
//   pages, readbacks). A buffer on a host-visible heap with no group chosen is Mapped (BufferBase::GetMemoryGroup). It never
//   moves: a mapping holds the address.
// - MappedLarge: a memory allocation of its own per buffer, for large mapped buffers that come in bursts and go soon after. In the
//   Mapped blocks a small buffer made beside one would keep its whole block. It never moves.
// - StaticTextures: a block pool of its own, for textures that are written once and sealed, and come and go with what the application
//   loads. Among Default allocations each would keep its block from emptying for as long as something there stays. The mover compacts
//   these blocks with the Default ones' settings. Textures only (TextureDescription::memoryGroup).
// - EngineTextures: a block pool of its own (32 MB blocks, video memory, sampled textures only), for an application's textures that
//   are written whole by a copy before any read and come and go all the time (streamed textures). A placed texture there frees no
//   driver memory, and among Default allocations each one without a relocation record would keep its block from being drained. The
//   mover never plans these blocks.
// - PinnedBuffers: a block pool of its own (16 MB blocks, one range page each, video memory, buffers only), for pinned buffers that come and go with what
//   the application loads: range pool pages and the range pool's own objects. Each page hands out its address, so it can't move;
//   among Default allocations it would keep its block from being drained. A block holds one page, so a dropped page frees its
//   memory. The mover never plans these blocks. Placed memory is not zeroed: the range pool writes a range before handing it out.
// Many small objects that are written once, such as meshes, go in a RangePool (Resources/RangePool.h) and not in buffers of their own.
enum class MemoryGroup : uint8_t {
    Default,
    PerFrame,
    Mapped,
    MappedLarge,
    StaticTextures,
    EngineTextures,
    PinnedBuffers,
};

// The group's name for logs and memory reports.
inline const char* MemoryGroupName(MemoryGroup group) noexcept {
    switch (group) {
    case MemoryGroup::Default: return "Default";
    case MemoryGroup::PerFrame: return "PerFrame";
    case MemoryGroup::Mapped: return "Mapped";
    case MemoryGroup::MappedLarge: return "MappedLarge";
    case MemoryGroup::StaticTextures: return "StaticTextures";
    case MemoryGroup::EngineTextures: return "EngineTextures";
    case MemoryGroup::PinnedBuffers: return "PinnedBuffers";
    }
    return "Unknown";
}

// Whether a resource of the group may be moved at all. The relocation class decides about the single resource.
inline bool MemoryGroupMayMove(MemoryGroup group) noexcept { return group == MemoryGroup::Default || group == MemoryGroup::StaticTextures; }

} // namespace org
