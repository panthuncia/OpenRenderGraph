#pragma once

#include <stdexcept>

namespace org {

// The device refused memory for a buffer or a texture, in video memory and in system memory. Nothing was made, so the caller may try
// again once memory has come free.
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace org
