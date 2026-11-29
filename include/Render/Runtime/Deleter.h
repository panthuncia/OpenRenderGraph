#pragma once

#include <cstdint>
#include <memory>

namespace org::runtime {

// One thread that destroys what it is handed: the runtime's detached frees (Runtime::DestroyDetached) and every
// ResourceCleanupQueue's retired owners. A driver free can block in the kernel until the GPU is done with the memory
// (WDDM frees GPU virtual addresses that way). On this thread such a wait holds up nothing the GPU waits for.
// The thread owns the queue, not the handles. It ends once the last handle is dropped and nothing is left to destroy, so
// dropping a handle never joins it, even on the thread itself.
class Deleter {
public:
    // One entry. destroy frees the node and what it holds. what names it in the log of a slow free.
    struct Node {
        Node* next = nullptr;
        void (*destroy)(Node*) noexcept = nullptr;
        const char* what = "objects";
    };

    // The process's deleter: the one a handle still holds, or a new one.
    static std::shared_ptr<Deleter> Shared();
    // Whether the calling thread is a deleter's thread.
    static bool OnThread() noexcept;

    ~Deleter();
    Deleter(const Deleter&) = delete;
    Deleter& operator=(const Deleter&) = delete;

    // Destroys the node on the thread. Lock-free, any thread.
    void Post(Node* node) noexcept;
    // Drops objects on the thread, after what was posted before them. Null is ignored. Any thread.
    // A free still running after a second is logged here, by the next post.
    void Post(std::shared_ptr<void> objects, const char* what);
    // Waits until everything posted so far is destroyed, with what destroying it posts in turn. Never on the thread itself.
    void Drain();
    // Entries posted and not destroyed yet.
    uint64_t Pending() const noexcept;

private:
    struct State;
    explicit Deleter(std::shared_ptr<State> state);
    std::shared_ptr<State> m_state;
};

} // namespace org::runtime
