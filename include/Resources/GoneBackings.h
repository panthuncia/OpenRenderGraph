#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include <rhi.h>

namespace org {

// The backings whose last holder went, for the tables that keep something per backing (persistent::ResourceSequencer::RetireGone).
// Whoever destroys a native resource notes its handle first, so a note never waits for a table's lock and no table keeps the
// resource alive. A handle is never given out twice, so a note names one backing however late it is taken.
//
// Nothing that can still reach a table names a noted backing: an admission, a retained frame and a recording each hold the
// backings they name.
class GoneBackings {
public:
    GoneBackings() = default;
    ~GoneBackings() { Drop(); }
    GoneBackings(const GoneBackings&) = delete;
    GoneBackings& operator=(const GoneBackings&) = delete;

    // The one ORG's resource owners note in. The runtime's sequencer takes from it.
    static GoneBackings& Process() noexcept;

    // The device whose resources are noted (rhi::Device::impl). Handles of two devices can be equal, and the tables name backings by
    // the primary device's. Null: none are noted. Drops the notes so far. Not while another thread takes.
    void Listen(const void* device) noexcept {
        m_device.store(device, std::memory_order_release);
        Drop();
    }
    // Any thread, before the resource is destroyed.
    void Note(const rhi::Resource& resource) noexcept {
        const void* device = m_device.load(std::memory_order_acquire);
        if (device && resource.impl == device) Note(resource.GetHandle());
    }
    void Note(rhi::ResourceHandle handle) noexcept {
        if (!handle.valid()) return;
        auto* note = new (std::nothrow) Link{handle, m_head.load(std::memory_order_relaxed)};
        if (!note) return;  // its entries stay
        // Counted first: a taker never takes more than it counts.
        m_waiting.fetch_add(1, std::memory_order_relaxed);
        while (!m_head.compare_exchange_weak(note->next, note, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    // One thread at a time (under the tables' lock). Takes up to `budget` notes, and more while many wait, so any rate is kept up
    // with; calls fn with each handle.
    template<class Fn>
    size_t Take(size_t budget, Fn&& fn) {
        const size_t waiting = m_waiting.load(std::memory_order_relaxed);
        if (!waiting) return 0;
        budget = (std::max)(budget, waiting / 64);
        size_t taken = 0;
        while (taken < budget) {
            if (!m_taken) m_taken = m_head.exchange(nullptr, std::memory_order_acquire);
            if (!m_taken) break;
            const std::unique_ptr<Link> note(m_taken);
            m_taken = note->next;
            ++taken;
            m_waiting.fetch_sub(1, std::memory_order_relaxed);
            fn(note->handle);
        }
        return taken;
    }
    size_t Waiting() const noexcept { return m_waiting.load(std::memory_order_relaxed); }

private:
    struct Link {
        rhi::ResourceHandle handle;
        Link* next;
    };
    void Drop() noexcept {
        Take(SIZE_MAX, [](rhi::ResourceHandle) {});
    }
    std::atomic<Link*> m_head{nullptr};
    Link* m_taken = nullptr;  // the rest of the last chain taken
    std::atomic<size_t> m_waiting{0};
    std::atomic<const void*> m_device{nullptr};
};

// Shared ownership of a native resource that is noted when its last holder goes.
std::shared_ptr<rhi::ResourcePtr> ShareResource(rhi::ResourcePtr resource);

} // namespace org
