#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include <rhi.h>

namespace org {

// The device refused memory for a buffer or a texture, in video memory and in system memory. Nothing was made, so the caller may try
// again once memory has come free (memory::WithMemory).
struct OutOfMemory : std::runtime_error {
    explicit OutOfMemory(const std::string& what, uint64_t bytes = 0) : std::runtime_error(what), bytes(bytes) {}
    uint64_t bytes = 0;  // what was asked for; 0 where it isn't known
};

// Throws for a creation that failed: OutOfMemory when that is why, else a plain runtime_error.
[[noreturn]] inline void ThrowNotMade(rhi::Result result, const std::string& what, uint64_t bytes) {
    const auto text = what + ": " + rhi::ResultName(result);
    if (result == rhi::Result::OutOfMemory) throw OutOfMemory(text, bytes);
    throw std::runtime_error(text);
}

} // namespace org
