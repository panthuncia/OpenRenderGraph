#include "Resources/GoneBackings.h"

#include <utility>

namespace org {

GoneBackings& GoneBackings::Process() noexcept {
    // Never destroyed: resources can be freed during static destruction.
    static auto* gone = new GoneBackings();
    return *gone;
}

std::shared_ptr<rhi::ResourcePtr> ShareResource(rhi::ResourcePtr resource) {
    return std::shared_ptr<rhi::ResourcePtr>(new rhi::ResourcePtr(std::move(resource)), [](rhi::ResourcePtr* shared) {
        if (*shared) GoneBackings::Process().Note(shared->Get());
        delete shared;
    });
}

} // namespace org
