#pragma once

#include <cstdint>

namespace org {

// Which blocks a buffer's backing is allocated from.
// - Default: the allocator's shared blocks, with textures and long-lived buffers. The defragmenter may move it.
// - PerFrame: a block pool of its own, for buffers that are made and dropped every few frames (per-frame pools). It never shares
//   a block with a Default allocation, so its churn leaves no holes among long-lived memory. It is never a defragmentation source
//   or target.
// - Mapped: a block pool of its own per host-visible heap type, for buffers the CPU maps (frame arenas, staged uploads, upload
//   pages, readbacks). A buffer on a host-visible heap with no group chosen is Mapped (BufferBase::GetMemoryGroup). It never
//   moves: a mapping holds the address.
enum class MemoryGroup : uint8_t {
    Default,
    PerFrame,
    Mapped,
};

// The group's name for logs and memory reports.
inline const char* MemoryGroupName(MemoryGroup group) noexcept {
    switch (group) {
    case MemoryGroup::Default: return "Default";
    case MemoryGroup::PerFrame: return "PerFrame";
    case MemoryGroup::Mapped: return "Mapped";
    }
    return "Unknown";
}

} // namespace org
