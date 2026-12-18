#include "OpenRenderGraph/Switches.h"

#include <cstdlib>
#include <memory>
#include <mutex>

namespace org::relocation::detail {
// Relocation.cpp: reads the relocation service's switches again when the service exists.
void RereadSwitches();
}

namespace org::runtime {

namespace {

struct Source {
    std::mutex mutex;
    std::shared_ptr<const SwitchLookup> lookup;
};

Source& GetSource() {
    // Never destroyed: switches may be read during static destruction.
    static auto* source = new Source();
    return *source;
}

std::optional<std::string> FromEnvironment(std::string_view name) {
    const std::string key(name);
    const char* value = std::getenv(key.c_str());
    if (!value) return std::nullopt;
    return std::string(value);
}

} // namespace

void SetSwitchSource(SwitchLookup lookup) {
    auto shared = lookup ? std::make_shared<const SwitchLookup>(std::move(lookup)) : nullptr;
    {
        auto& source = GetSource();
        std::lock_guard guard(source.mutex);
        source.lookup = std::move(shared);
    }
    relocation::detail::RereadSwitches();
}

std::optional<std::string> SwitchValue(std::string_view name) {
    std::shared_ptr<const SwitchLookup> lookup;
    {
        auto& source = GetSource();
        std::lock_guard guard(source.mutex);
        lookup = source.lookup;
    }
    return lookup ? (*lookup)(name) : FromEnvironment(name);
}

bool SwitchOn(std::string_view name) {
    const auto value = SwitchValue(name);
    return value && !value->empty() && value->front() != '0';
}

std::optional<uint64_t> SwitchNumber(std::string_view name) {
    const auto value = SwitchValue(name);
    if (!value || value->empty()) return std::nullopt;
    char* end = nullptr;
    const uint64_t number = std::strtoull(value->c_str(), &end, 10);
    if (end == value->c_str()) return std::nullopt;
    return number;
}

} // namespace org::runtime
