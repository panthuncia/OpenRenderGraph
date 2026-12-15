#pragma once

#include <atomic>
#include <cstdint>
#include <string_view>

#include <rhi_notes.h>

namespace org {

// A host's observer of what its passes record (rhi::notes): group counts, areas and constants, pass by pass. A recording kept across
// frames says what it was given only while it is recorded, so a host that wants to know later installs its observer before the graphs run.
// Without an observer a pass pays one load.
class PassNotes {
public:
	// A pass is about to be recorded on this thread. live: at execution, so it may skip runs. kept: the recording may be submitted
	// again for later runs. Returns the sink of its commands, or null to leave this recording out.
	virtual rhi::notes::Sink* Begin(std::string_view pass, bool live, bool kept) noexcept = 0;
	// The pass returned by the last Begin on this thread is recorded.
	virtual void End(rhi::notes::Sink* sink) noexcept = 0;

	// Whether Ran is wanted now.
	virtual bool WantsRuns() noexcept = 0;
	// A live pass runs in the execution being submitted, from a list recorded for it or a kept one.
	virtual void Ran(std::string_view pass) noexcept = 0;

	// The process's observer. It must outlive every recording thread. Null without one.
	static std::atomic<PassNotes*>& Observer() noexcept {
		static std::atomic<PassNotes*> observer{nullptr};
		return observer;
	}

	// One pass's recording.
	class Scope {
	public:
		Scope(std::string_view pass, bool live, bool kept) noexcept
			: m_observer(Observer().load(std::memory_order_acquire)), m_sink(m_observer ? m_observer->Begin(pass, live, kept) : nullptr), m_commands(m_sink) {}
		~Scope() {
			if (m_sink) m_observer->End(m_sink);
		}
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		PassNotes* m_observer;
		rhi::notes::Sink* m_sink;
		rhi::notes::Scope m_commands;
	};

protected:
	~PassNotes() = default;
};

}  // namespace org
