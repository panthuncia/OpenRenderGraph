#include "Render/Runtime/ResourceCleanupQueue.h"

namespace org::runtime {
std::shared_ptr<ResourceCleanupQueue> ResourceCleanupQueue::Create() {
    return std::shared_ptr<ResourceCleanupQueue>(new ResourceCleanupQueue(Deleter::Shared()));
}
void ResourceCleanupQueue::Drain() { m_deleter->Drain(); }
uint64_t ResourceCleanupQueue::Pending() const noexcept { return m_deleter->Pending(); }
} // namespace org::runtime
