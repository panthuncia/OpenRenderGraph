#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include "Render/Runtime/Deleter.h"

namespace org::runtime {

// CPU destruction only. Submitted owners must first be retained until their
// actual GPU completion. No fence snapshot is taken by this queue.
// The owners are destroyed on the process's deleter thread (Deleter::Shared), the one the runtime's detached frees use.
class ResourceCleanupQueue {
public:
    static std::shared_ptr<ResourceCleanupQueue> Create();
    ResourceCleanupQueue(const ResourceCleanupQueue&) = delete;
    ResourceCleanupQueue& operator=(const ResourceCleanupQueue&) = delete;

    template<class T, class... Args>
    std::shared_ptr<T> Make(Args&&... args) {
        struct Node final : Deleter::Node {
            explicit Node(Args&&... values) : value(std::forward<Args>(values)...) {
                destroy = [](Deleter::Node* node) noexcept { delete static_cast<Node*>(node); };
                what = "retired owner";
            }
            T value;
        };
        auto* node = new Node(std::forward<Args>(args)...);
        // shared_ptr calls the deleter if allocating its control block fails.
        return std::shared_ptr<T>(&node->value, [deleter = m_deleter, node](T*) noexcept { deleter->Post(node); });
    }

    // Explicit quiescent/test boundary only; never an ordinary frame operation.
    // Includes destruction cascades posted by nodes already being destroyed. It waits for everything the deleter holds.
    void Drain();
    // What the deleter has not destroyed yet, this queue's owners and the runtime's detached frees.
    uint64_t Pending() const noexcept;

private:
    explicit ResourceCleanupQueue(std::shared_ptr<Deleter> deleter) : m_deleter(std::move(deleter)) {}
    std::shared_ptr<Deleter> m_deleter;
};

} // namespace org::runtime
