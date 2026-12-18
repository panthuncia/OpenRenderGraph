#pragma once

#include <atomic>
#include <cstddef>
#include <utility>

#include "Render/Runtime/QueueTeardown.h"

namespace org::runtime {

// Items pushed by any thread without allocating. Each item links itself through its own pointer member Next, so the item
// itself goes from the pushing thread to the taking one, and ownership goes with it.
// Every later take sees a push that has returned, whatever the other threads are doing. So what is published after a push
// can rely on it. An EventQueue does not give that: its consumer stops at a cell another thread has claimed and not filled,
// and the finished pushes behind it wait for the next drain.
// A take removes everything in one exchange. Any thread may take, and each push is taken by exactly one take.
// When the stack is destroyed, Free deletes the items still in it (they must come from new). Leak leaves them alone.
template <class T, T* T::*Next, QueueTeardown Teardown = QueueTeardown::Free>
class IntrusiveStack {
public:
    IntrusiveStack() = default;
    ~IntrusiveStack() {
        if constexpr (Teardown == QueueTeardown::Free) {
            for (T* item = m_head.load(std::memory_order_acquire); item;) delete std::exchange(item, item->*Next);
        }
    }
    IntrusiveStack(const IntrusiveStack&) = delete;
    IntrusiveStack& operator=(const IntrusiveStack&) = delete;

    // Any thread. The push releases, so the taking thread sees everything written to the item before it.
    void Push(T* item) noexcept { PushChain(item, item); }
    // Any thread. Pushes a chain linked through Next from newest down to oldest, in one step. Overwrites oldest's link.
    void PushChain(T* newest, T* oldest) noexcept {
        oldest->*Next = m_head.load(std::memory_order_relaxed);
        while (!m_head.compare_exchange_weak(oldest->*Next, newest, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
    // Takes every item pushed before the call. Returns them newest first, linked through Next.
    T* TakeAll(std::memory_order order = std::memory_order_acquire) noexcept { return m_head.exchange(nullptr, order); }
    // Takes every item pushed before the call. Returns them oldest first, linked through Next.
    T* TakeInOrder() noexcept {
        T* oldest = nullptr;
        for (T* item = TakeAll(); item;) {
            T* next = std::exchange(item->*Next, oldest);
            oldest = std::exchange(item, next);
        }
        return oldest;
    }
    // Takes every item pushed before the call and visits each, oldest first. The visit owns the item: it may free it or push
    // it again. Returns how many it visited.
    template <class Visit>
    std::size_t Drain(Visit&& visit) {
        std::size_t count = 0;
        for (T* item = TakeInOrder(); item; ++count) visit(std::exchange(item, item->*Next));
        return count;
    }
    // Any thread. A hint: a push may come right after it.
    bool Empty() const noexcept { return !m_head.load(std::memory_order_acquire); }

private:
    std::atomic<T*> m_head{nullptr};  // newest first
};

// Values pushed by any thread, for one consumer, with the visibility of an IntrusiveStack. Each push allocates a node.
// When the stack is destroyed, Free destroys the values still in it. Leak frees nothing: for stacks that live as long as the
// process and hold objects that must not be released at its end.
template <class T, QueueTeardown Teardown = QueueTeardown::Free>
class PushStack {
public:
    PushStack() = default;
    PushStack(const PushStack&) = delete;
    PushStack& operator=(const PushStack&) = delete;

    // Any thread.
    void Push(T value) { m_nodes.Push(new Node{std::move(value), nullptr}); }
    // The consumer. Visits every value pushed before the call, in push order, and returns how many. What the visit pushes
    // waits for the next call.
    template <class Visit>
    std::size_t Drain(Visit&& visit) {
        return m_nodes.Drain([&](Node* node) {
            visit(std::move(node->value));
            delete node;
        });
    }
    // Any thread. A hint: a push may come right after it.
    bool Empty() const noexcept { return m_nodes.Empty(); }

private:
    struct Node {
        T value;
        Node* next;
    };
    IntrusiveStack<Node, &Node::next, Teardown> m_nodes;
};

} // namespace org::runtime
