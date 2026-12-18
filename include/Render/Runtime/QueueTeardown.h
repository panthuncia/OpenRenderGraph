#pragma once

#include <cstdint>

namespace org::runtime {

// What a queue does with its storage and its events when it is destroyed.
enum class QueueTeardown : uint8_t {
    Free,  // frees its ring and destroys the events still in it
    Leak,  // frees nothing: for queues that live as long as the process and hold objects that must not be released at its end
};

} // namespace org::runtime
