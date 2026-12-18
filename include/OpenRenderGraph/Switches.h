#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace org::runtime {

// Where ORG reads its own debug switches (the ORG_* names: ORG_RELOCATION_STRESS, ORG_FRAME_PLACEMENT, ORG_BLOCK_REPORT...).
// By default it reads the process environment. A host whose switches also come from elsewhere (a settings file, a test
// configuration) gives its lookup here, before it makes the runtime, so ORG sees the same values the host does. Set it before
// the first relocation commit.
//
// Most switches are read once, at first use. Setting a source reads again the relocation service's switches if the
// service already exists; any other switch read before keeps its value.

// A switch's value by name; nullopt when unset.
using SwitchLookup = std::function<std::optional<std::string>(std::string_view name)>;

// Any thread. Null goes back to the process environment.
void SetSwitchSource(SwitchLookup lookup);

// The switch's value from the source; nullopt when unset. Any thread.
std::optional<std::string> SwitchValue(std::string_view name);

// Set, not empty, and not starting with '0'.
bool SwitchOn(std::string_view name);

// The number the value starts with; nullopt when unset or not a number.
std::optional<uint64_t> SwitchNumber(std::string_view name);

} // namespace org::runtime
