#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "Render/RunRef.h"

namespace org {

// Every live RunSlots, so a host that gathers a run's values in a staging run (GraphHost::EpochStagingRun) can move them
// onto the run it submits, as LatchBlock::CopyStableRun does for latch regions. Thread-safe.
class RunSlotsRegistry {
public:
	struct Entry {
		virtual void MoveRun(const RunRef& from, const RunRef& to) const = 0;
		virtual void DropRun(const RunRef& run) const = 0;
	};

	// Makes `to`'s values exactly what was stored at `from` since its last move: a RunSlots that stored a value at `from` moves it,
	// and one that held a value at `to` from an earlier move but stored nothing at `from` drops it. So a consumer of `to` finds
	// nothing where the commit stored nothing this time. Only the RunSlots noted at either lease index are asked, not every one.
	static void MoveAll(const RunRef& from, const RunRef& to) {
		auto& registry = Get();
		std::scoped_lock lock(registry.m_mutex);
		if (from.lease == to.lease) return;
		const auto size = static_cast<std::size_t>((std::max)(from.lease, to.lease)) + 1;
		if (registry.m_stored.size() < size) registry.m_stored.resize(size);
		auto moved = std::exchange(registry.m_stored[from.lease], {});
		auto& target = registry.m_stored[to.lease];
		for (const auto* entry : target)
			if (std::find(moved.begin(), moved.end(), entry) == moved.end()) entry->DropRun(to);
		for (const auto* entry : moved) entry->MoveRun(from, to);
		target = std::move(moved);
	}

	// Drops every value stored at `run`'s lease index, as a staging run's start does before its frame's values are gathered.
	static void DropAll(const RunRef& run) {
		auto& registry = Get();
		std::scoped_lock lock(registry.m_mutex);
		if (run.lease >= registry.m_stored.size()) return;
		for (const auto* entry : std::exchange(registry.m_stored[run.lease], {})) entry->DropRun(run);
	}

	// A RunSlots stored a value at lease index `lease`.
	static void NoteStored(const Entry* entry, uint32_t lease) {
		auto& registry = Get();
		std::scoped_lock lock(registry.m_mutex);
		if (registry.m_stored.size() <= lease) registry.m_stored.resize(static_cast<std::size_t>(lease) + 1);
		auto& stored = registry.m_stored[lease];
		if (std::find(stored.begin(), stored.end(), entry) == stored.end()) stored.push_back(entry);
	}

	static void Add(const Entry* entry) {
		auto& registry = Get();
		std::scoped_lock lock(registry.m_mutex);
		registry.m_entries.push_back(entry);
	}

	static void Remove(const Entry* entry) {
		auto& registry = Get();
		std::scoped_lock lock(registry.m_mutex);
		std::erase(registry.m_entries, entry);
		for (auto& stored : registry.m_stored) std::erase(stored, entry);
	}

private:
	static RunSlotsRegistry& Get() {
		// Never destroyed, since RunSlots in static objects remove themselves during static destruction.
		static auto* registry = new RunSlotsRegistry;
		return *registry;
	}

	std::mutex m_mutex;
	std::vector<const Entry*> m_entries;
	std::vector<std::vector<const Entry*>> m_stored;  // by lease index: the entries that may hold a value there
};

// One value per run, stored by a client's commit and taken by the pass that records that run. Thread-safe.
// A value is found only by its own run. A leased run's index gets a new generation each run, so a later run of the index
// finds nothing. A stable run (a published copy's, RunRef::Stable) is the same reference at every submission: its value stays
// until it is taken, stored over, moved over (RunSlotsRegistry::MoveAll) or dropped (DropRun, RunSlotsRegistry::DropAll).
// A consumer of such a run that must not see an earlier submission's value reads it through a staging run's move, or checks
// that the run opened its gate.
template<class T>
class RunSlots final : public RunSlotsRegistry::Entry {
public:
	RunSlots() { RunSlotsRegistry::Add(this); }
	~RunSlots() { RunSlotsRegistry::Remove(this); }
	RunSlots(const RunSlots&) = delete;
	RunSlots& operator=(const RunSlots&) = delete;

	// Moves run `from`'s value onto run `to`. Without one, `to` is left with none.
	void MoveRun(const RunRef& from, const RunRef& to) const override {
		Slot replaced;  // let go after the lock
		std::scoped_lock lock(m_mutex);
		Slot moved;
		if (from.lease < m_entries.size() && m_entries[from.lease].run == from) {
			moved = Exchange(m_entries[from.lease], {from, nullptr});
			moved.run = to;
		}
		if (m_entries.size() <= to.lease) m_entries.resize(static_cast<std::size_t>(to.lease) + 1);
		replaced = Exchange(m_entries[to.lease], std::move(moved));
	}

	// Drops whatever value is stored at the run's lease index.
	void DropRun(const RunRef& run) const override {
		Slot dropped;  // let go after the lock
		std::scoped_lock lock(m_mutex);
		if (run.lease < m_entries.size()) dropped = Exchange(m_entries[run.lease], Slot{});
	}

	void Store(const RunRef& run, std::shared_ptr<const T> value) const {
		Slot replaced;  // let go after the lock
		{
			std::scoped_lock lock(m_mutex);
			if (m_entries.size() <= run.lease) m_entries.resize(static_cast<std::size_t>(run.lease) + 1);
			replaced = Exchange(m_entries[run.lease], {run, std::move(value)});
		}
		RunSlotsRegistry::NoteStored(this, run.lease);
	}

	// The run's value, left in place for a pass that reads it more than once.
	std::shared_ptr<const T> Find(const RunRef& run) const {
		std::scoped_lock lock(m_mutex);
		if (run.lease >= m_entries.size() || !(m_entries[run.lease].run == run)) return nullptr;
		return m_entries[run.lease].value;
	}

	// Calls `test` with the run's value, or null when it has none, under the lock and without taking a reference. For a pass's
	// skip check, which runs for every pass of a recording and only looks at the value.
	template<class F>
	bool Test(const RunRef& run, F&& test) const {
		// A store for this run happens before the run is recorded, so a count of zero means the run has no value. Most passes of a
		// fixed-instance stage hold nothing, and this skips their lock.
		if (m_held.load(std::memory_order_acquire) == 0) return test(static_cast<const T*>(nullptr));
		std::scoped_lock lock(m_mutex);
		const T* value = run.lease < m_entries.size() && m_entries[run.lease].run == run ? m_entries[run.lease].value.get() : nullptr;
		return test(value);
	}

	// Whether the run has a value.
	bool Holds(const RunRef& run) const {
		return Test(run, [](const T* value) { return value != nullptr; });
	}

	// The run's value, taken out.
	std::shared_ptr<const T> Take(const RunRef& run) const {
		std::scoped_lock lock(m_mutex);
		if (run.lease >= m_entries.size() || !(m_entries[run.lease].run == run)) return nullptr;
		return Exchange(m_entries[run.lease], {run, nullptr}).value;
	}

	void Clear() const {
		std::vector<Slot> cleared;  // let go after the lock
		std::scoped_lock lock(m_mutex);
		cleared.swap(m_entries);
		m_held.store(0, std::memory_order_release);
	}

private:
	struct Slot {
		RunRef run{};
		std::shared_ptr<const T> value;
	};
	// Replaces a slot under the lock and keeps m_held in step.
	Slot Exchange(Slot& slot, Slot next) const {
		const int delta = (next.value ? 1 : 0) - (slot.value ? 1 : 0);
		if (delta > 0) m_held.fetch_add(1, std::memory_order_release);
		else if (delta < 0) m_held.fetch_sub(1, std::memory_order_release);
		return std::exchange(slot, std::move(next));
	}

	mutable std::mutex m_mutex;
	mutable std::vector<Slot> m_entries;  // by lease index
	mutable std::atomic<uint32_t> m_held{0};  // slots with a value, stale generations included
};

} // namespace org
