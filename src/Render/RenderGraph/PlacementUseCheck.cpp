#include "PlacementUseCheck.h"

#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

#include <spdlog/spdlog.h>

#include "Render/PublicationBindingBundle.h"
#include "Resources/Resource.h"

namespace org::placement_check {
namespace {
using Clock = std::chrono::steady_clock;

// An epoch that goes on with an old backing of a resource.
struct Lag {
	uint64_t submissions = 0;
	Clock::time_point since;
};
struct Latest {
	uint64_t generation = 0;
	uint32_t epoch = UINT32_MAX;  // whose submission bound it first
	bool placed = false;
	std::map<uint32_t, Lag> behind;  // by epoch
};
struct State {
	std::mutex mutex;
	std::unordered_map<uint64_t, Latest> latest;  // by resource id
	std::unordered_map<uint64_t, std::string> names;
};
State& S() {
	static auto* state = new State();  // never destroyed: submissions may outlive static destruction
	return *state;
}
std::atomic<bool> s_on{false};
std::atomic<uint64_t> s_staleUses{0};

std::string NameOf(const State& state, uint64_t id) {
	const auto found = state.names.find(id);
	return found != state.names.end() ? "'" + found->second + "'" : "resource id " + std::to_string(id);
}

void Check(State& state, uint32_t epoch, const ResourceBindingSnapshot* bound) {
	if (!bound || !bound->resourceID) return;
	const bool placed = static_cast<bool>(bound->aliasHeap);
	auto found = state.latest.find(bound->resourceID);
	if (found == state.latest.end()) {
		if (placed) state.latest.emplace(bound->resourceID, Latest{bound->backingGeneration, epoch, true, {}});
		return;
	}
	auto& latest = found->second;
	if (bound->backingGeneration > latest.generation) {
		// The backing it left was placed, or this one is: whoever lags behind reads shared memory, or memory nobody writes any more.
		latest.generation = bound->backingGeneration;
		latest.epoch = epoch;
		latest.placed = placed;
	}
	if (bound->backingGeneration == latest.generation) {
		if (const auto lag = latest.behind.find(epoch); lag != latest.behind.end()) {
			spdlog::warn("Frame placement check: epoch {} caught up with {} after {} submissions, {:.1f} ms, with its old place", epoch,
				NameOf(state, bound->resourceID), lag->second.submissions,
				std::chrono::duration<double, std::milli>(Clock::now() - lag->second.since).count());
			latest.behind.erase(lag);
		}
		return;
	}
	s_staleUses.fetch_add(1, std::memory_order_relaxed);
	auto& lag = latest.behind[epoch];
	if (lag.submissions++) return;
	lag.since = Clock::now();
	spdlog::warn("Frame placement check: epoch {} was submitted with the old place of {} (generation {}, offset {}), which epoch {} bound "
		"anew (generation {})", epoch, NameOf(state, bound->resourceID), bound->backingGeneration, bound->aliasOffset, latest.epoch, latest.generation);
}
}  // namespace

void SetOn(bool on) noexcept { s_on.store(on, std::memory_order_release); }
bool On() noexcept { return s_on.load(std::memory_order_acquire); }
uint64_t StaleUses() noexcept { return s_staleUses.load(std::memory_order_relaxed); }

void NoteName(const Resource& resource) {
	if (!On()) return;
	auto& state = S();
	std::scoped_lock lock(state.mutex);
	state.names[resource.GetGlobalResourceID()] = resource.GetName();
}

void NoteCommitted(uint32_t epoch, const std::shared_ptr<const persistent::SelectedPublication>& publication,
	const persistent::SharedFrameRebindings& rebindings) {
	if (!On()) return;
	auto& state = S();
	std::scoped_lock lock(state.mutex);
	if (publication) {
		const auto& table = publication->bindings;
		for (uint32_t index = 0; index < table.Size(); ++index)
			if (const auto* binding = table.TryAt(index); binding && binding->bound) Check(state, epoch, binding->recording.get());
	}
	for (const auto& rebinding : persistent::RebindingsOf(rebindings)) Check(state, epoch, rebinding.recording.get());
}

}  // namespace org::placement_check
