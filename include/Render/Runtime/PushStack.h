#pragma once

#include <atomic>
#include <cstddef>
#include <utility>

namespace org::runtime {

// Values pushed by any thread, for one consumer. Every later Drain sees a push that has returned, whatever the other threads are
// doing. So what is published after a push can rely on it. An EventQueue does not give that: its consumer stops at a cell another
// thread has claimed and not filled, and the finished pushes behind it wait for the next drain.
// Each push allocates.
template <class T>
class PushStack {
public:
    PushStack() = default;
    ~PushStack() {
        for (auto* node = m_head.load(std::memory_order_acquire); node;) delete std::exchange(node, node->next);
    }
    PushStack(const PushStack&) = delete;
    PushStack& operator=(const PushStack&) = delete;

    // Any thread.
    void Push(T value) {
        auto* node = new Node{std::move(value), m_head.load(std::memory_order_relaxed)};
        while (!m_head.compare_exchange_weak(node->next, node, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
    // The consumer. Visits every value pushed before the call, in push order, and returns how many.
    template <class Visit>
    std::size_t Drain(Visit&& visit) {
        Node* oldest = nullptr;
        for (auto* node = m_head.exchange(nullptr, std::memory_order_acquire); node;) {
            auto* next = std::exchange(node->next, oldest);
            oldest = std::exchange(node, next);
        }
        std::size_t count = 0;
        for (; oldest; ++count) {
            visit(std::move(oldest->value));
            delete std::exchange(oldest, oldest->next);
        }
        return count;
    }
    // Any thread.
    bool Empty() const noexcept { return !m_head.load(std::memory_order_acquire); }

private:
    struct Node {
        T value;
        Node* next;
    };
    std::atomic<Node*> m_head{nullptr};
};

} // namespace org::runtime
