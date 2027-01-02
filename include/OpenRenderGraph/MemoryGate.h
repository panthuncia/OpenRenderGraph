#pragma once

// The wait for device memory: a creation the device refused is made again once enough memory has come free. The creation functions
// themselves (DeviceManager, CreateCommittedResource) try once more at a refusal and never wait, since their callers may hold locks.

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "Resources/OutOfMemory.h"

namespace org::memory {

// What a caller does without the memory.
enum class Need : uint8_t {
	CanDoWithout,  // it uses something else, as a texture's reader does
	Must,          // it cannot go on
};

// How long a refused creation is tried again, and when the next try is due. No clock and no device of its own, so a caller that must not
// wait can keep one and ask it each frame.
class MemoryPatience {
public:
	using Clock = std::chrono::steady_clock;

	// Memory has an event (rhi::NoteFreedMemory), but other programs share the card and give theirs back without one.
	static constexpr std::chrono::milliseconds kRetry{500};
	// Without any release for this long, nothing is on its way.
	static constexpr std::chrono::seconds kNothingFreed{20};
	// The end for a scene that frees memory all the time and still does not fit.
	static constexpr std::chrono::seconds kMostForMust{60};

	// hopeless: a wait for something as dispensable ended without memory lately, so this one gives up at its first refusal.
	explicit MemoryPatience(Need need, bool hopeless = false) noexcept : m_need(need), m_hopeless(hopeless && need == Need::CanDoWithout) {}

	// A try was refused. freedBefore: rhi::FreedMemoryBytes() from before the try. False: give up.
	bool Refused(uint64_t freedBefore, uint64_t bytes, Clock::time_point now) noexcept;
	// Whether the next try is due.
	bool Due(uint64_t freed, Clock::time_point now) const noexcept { return freed >= m_waitsFor || now >= m_retryAt; }
	// The value of rhi::FreedMemoryBytes() that makes it due.
	uint64_t WaitsFor() const noexcept { return m_waitsFor; }
	std::chrono::milliseconds Waited(Clock::time_point now) const noexcept {
		return m_tries ? std::chrono::duration_cast<std::chrono::milliseconds>(now - m_start) : std::chrono::milliseconds{0};
	}

private:
	Need m_need;
	bool m_hopeless;
	uint32_t m_tries = 0;
	uint64_t m_freed = 0;  // at the last refusal
	uint64_t m_waitsFor = 0;
	Clock::time_point m_start{}, m_lastFreed{}, m_retryAt{};
};

// What the host tells the gate. Any of them may be null, and all are called on any thread.
struct GateHost {
	// Whether this thread may sleep. Not one that has to go on for memory to come free. Null: none may.
	bool (*mayWait)(Need need) noexcept = nullptr;
	// Called on a thread that may not, before its last try: frees what only this thread can.
	void (*relieve)() noexcept = nullptr;
	// Somebody waits for so many more bytes, or (negative) no longer does. For what can give memory up.
	void (*wanted)(int64_t bytes) noexcept = nullptr;
	// Names the running load. After a wait for something dispensable ended without memory, the others of the same load don't wait.
	uint64_t (*load)() noexcept = nullptr;
	// What is free, for the log and for the error.
	std::string (*describe)() = nullptr;
};

// Once, before anything waits.
void SetGateHost(const GateHost& host) noexcept;

// Tells the host that memory is wanted, for as long as it lives.
class Shortage {
public:
	explicit Shortage(uint64_t bytes) noexcept;
	~Shortage();
	Shortage(const Shortage&) = delete;
	Shortage& operator=(const Shortage&) = delete;

private:
	int64_t m_bytes;
};

// What is free, in the host's words.
std::string DescribeFree();

// One wait. For WithMemory.
class MemoryWait {
public:
	MemoryWait(std::string_view what, Need need) noexcept : m_what(what), m_need(need) {}
	MemoryWait(const MemoryWait&) = delete;
	MemoryWait& operator=(const MemoryWait&) = delete;

	// Before each try.
	void Trying() noexcept;
	// After a refused one: returns when the next is due. Throws OutOfMemory when it is over.
	void Refused(const OutOfMemory& refusal);
	void Made() noexcept;

private:
	[[noreturn]] void GiveUp(const OutOfMemory& refusal);

	std::string_view m_what;
	Need m_need;
	uint64_t m_freedBefore = 0;
	bool m_relieved = false;
	std::optional<MemoryPatience> m_patience;  // while it waits
	std::optional<Shortage> m_shortage;
	std::unique_lock<std::mutex> m_turn;
};

// Runs make, which makes a buffer or a texture and leaves nothing behind when it throws. When the device is out of memory, waits until
// enough came free and runs it again. The caller holds nothing that the threads that free memory need: the ones that retire frames, the
// deleter, and what the host's wanted hook sets going.
// Throws OutOfMemory when none came free, and after one more try on a thread that may not wait.
template <class Make>
auto WithMemory(std::string_view what, Need need, Make&& make) {
	MemoryWait wait(what, need);
	for (;;) {
		std::optional<OutOfMemory> refusal;
		wait.Trying();
		try {
			auto made = make();
			wait.Made();
			return made;
		} catch (const OutOfMemory& e) {
			refusal.emplace(e);
		}
		wait.Refused(*refusal);
	}
}

} // namespace org::memory
