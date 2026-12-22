#include "Render/Runtime/Deleter.h"

#include "OpenRenderGraph/ThreadIdentity.h"

#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace org::runtime {
namespace {
thread_local bool t_onDeleter = false;

// A free slower than this is logged: it waited for something, the GPU or the kernel's paging.
constexpr double kSlowFreeMs = 100.0;
// A free still running after this is logged by the next post.
constexpr double kStuckFreeMs = 1000.0;

int64_t Now() noexcept { return std::chrono::steady_clock::now().time_since_epoch().count(); }
double MsSince(int64_t ticks) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::duration(Now() - ticks)).count();
}
} // namespace

struct Deleter::State {
    std::atomic<Node*> head{nullptr};
    std::atomic<uint64_t> pending{0}, wake{0};
    std::atomic<bool> closing{false};
    // Drain calls waiting: their posts wake the thread, since no frame may come to.
    std::atomic<uint32_t> draining{0};
    // The thread runs below normal, but for as long as a Drain waits for it: on a PC whose cores are all busy it would get next to no
    // time, and the waiting thread with it.
    std::mutex priorityMutex;
    uint32_t thread = 0;

    void Draining(int change) noexcept {
        std::scoped_lock lock(priorityMutex);
        const auto before = draining.fetch_add(static_cast<uint32_t>(change), std::memory_order_acq_rel);
        const auto now = before + static_cast<uint32_t>(change);
        if (thread && !before != !now) SetPriorityOfThread(thread, now ? ThreadPriority::Normal : ThreadPriority::BelowNormal);
    }
    // When the free in progress started (steady clock ticks), or 0; and the start last reported as stuck.
    std::atomic<int64_t> busySince{0};
    std::atomic<int64_t> stuckLogged{0};

    void Notify() noexcept {
        wake.fetch_add(1, std::memory_order_release);
        wake.notify_one();
    }

    void Run() noexcept {
        t_onDeleter = true;
        // It only waits on driver frees; nothing on the frame's path waits for it.
        NameCurrentThread(L"ORG deleter");
        {
            std::scoped_lock lock(priorityMutex);
            thread = CurrentThreadNumber();
            if (!draining.load(std::memory_order_relaxed)) SetCurrentThreadPriority(ThreadPriority::BelowNormal);
        }
        for (;;) {
            const auto observed = wake.load(std::memory_order_acquire);
            // The list comes newest first: reversed, entries go in the order they were posted.
            Node* nodes = nullptr;
            for (auto* node = head.exchange(nullptr, std::memory_order_acquire); node;) {
                auto* next = node->next;
                node->next = nodes;
                nodes = node;
                node = next;
            }
            while (nodes) {
                auto* node = nodes;
                nodes = node->next;
                const char* what = node->what;
                const auto begin = Now();
                busySince.store(begin, std::memory_order_release);
                {
                    BT_ZONE_SCOPE("ORG.Runtime.DestroyDetached");
                    node->destroy(node);
                }
                busySince.store(0, std::memory_order_release);
                const double ms = MsSince(begin);
                const auto left = pending.fetch_sub(1, std::memory_order_acq_rel) - 1;
                pending.notify_all();
                if (ms >= kSlowFreeMs)
                    spdlog::warn("ORG runtime: freeing {} took {:.0f} ms on the deleter thread ({} entries queued behind it); a "
                        "retired object's slow free is logged above with its name", what, ms, left);
            }
            if (closing.load(std::memory_order_acquire) && !pending.load(std::memory_order_acquire)) return;
            if (!head.load(std::memory_order_acquire)) wake.wait(observed, std::memory_order_acquire);
        }
    }
};

std::shared_ptr<Deleter> Deleter::Shared() {
    static std::mutex mutex;
    static std::weak_ptr<Deleter> current;
    std::scoped_lock lock(mutex);
    if (auto live = current.lock()) return live;
    auto state = std::make_shared<State>();
    // The thread owns the state: dropping the last handle only wakes it.
    std::thread([state] { state->Run(); }).detach();
    std::shared_ptr<Deleter> made(new Deleter(std::move(state)));
    current = made;
    return made;
}

bool Deleter::OnThread() noexcept { return t_onDeleter; }

Deleter::Deleter(std::shared_ptr<State> state) : m_state(std::move(state)) {}

Deleter::~Deleter() {
    m_state->closing.store(true, std::memory_order_release);
    m_state->Notify();
}

void Deleter::Post(Node* node) noexcept {
    m_state->pending.fetch_add(1, std::memory_order_relaxed);
    auto* head = m_state->head.load(std::memory_order_relaxed);
    do { node->next = head; }
    while (!m_state->head.compare_exchange_weak(head, node, std::memory_order_release, std::memory_order_relaxed));
    if (m_state->draining.load(std::memory_order_acquire)) m_state->Notify();
}

void Deleter::Wake() noexcept {
    if (m_state->head.load(std::memory_order_acquire)) m_state->Notify();
}

void Deleter::Post(std::shared_ptr<void> objects, const char* what) {
    if (!objects) return;
    struct Batch final : Node {
        std::shared_ptr<void> objects;
    };
    auto* batch = new Batch();
    batch->objects = std::move(objects);
    batch->what = what ? what : "objects";
    batch->destroy = [](Node* node) noexcept { delete static_cast<Batch*>(node); };
    Post(batch);
    // A free that does not return shows here, once per stuck free: the thread that would have frozen goes on.
    const auto since = m_state->busySince.load(std::memory_order_acquire);
    if (!since) return;
    const double ms = MsSince(since);
    if (ms >= kStuckFreeMs && m_state->stuckLogged.exchange(since) != since)
        spdlog::warn("ORG runtime: the deleter thread has been in one free for {:.0f} ms ({} entries queued); the driver's free waits "
            "for the GPU, which may wait for later work", ms, Pending());
}

void Deleter::Drain() {
    if (t_onDeleter) throw std::logic_error("Deleter::Drain on the deleter's own thread would wait for itself");
    // Counted before the wake: a post that missed the count is in the list the wake hands over.
    m_state->Draining(1);
    m_state->Notify();
    for (auto count = Pending(); count; count = Pending()) m_state->pending.wait(count, std::memory_order_acquire);
    m_state->Draining(-1);
}

uint64_t Deleter::Pending() const noexcept { return m_state->pending.load(std::memory_order_acquire); }

} // namespace org::runtime
