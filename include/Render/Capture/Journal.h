#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <rhi.h>

#include "Render/Capture/CommandLog.h"
#include "Render/PreparedPass.h"
#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/RunRef.h"

namespace org {
class GraphHost;
}

// What happened while a capture takes a frame, in order. The threads that submit work push events and take no lock. One reader drains
// them when the frame is over (FrameCapture.h).
namespace org::capture {

// A list handed to a submission, with the log of its recording.
struct ListNote {
	rhi::CommandListHandle list{};
	LogRef log;  // null: the recording was made without one
	const char* what = nullptr;  // "passes", "handoff" (a ticket's entry barriers) or "api" (any other list)
	uint32_t batch = UINT32_MAX;  // in its ticket's graph
	std::shared_ptr<const std::vector<std::string>> passes;  // the names of the recording's passes, by index
};

// One execution of an epoch's graph, as it was admitted.
struct TicketNote {
	uint32_t epoch = 0;
	RunRef run{};
	uint64_t hostFrame = 0;
	std::vector<std::string> queues;  // by queue slot
	struct Segment {
		std::shared_ptr<const persistent::SelectedPublication> publication;
		persistent::AdmissionBackingSet backings;
		std::vector<uint32_t> rebound;  // the resources whose backing the frame gave (persistent::FrameAdmission::rebound)
	};
	std::vector<Segment> segments;
};

// The latch values of one run, copied when its last write was in.
struct ValuesNote {
	uint32_t epoch = 0;
	RunRef run{};
	struct Block {
		std::string name;
		uint32_t stride = 0;
		size_t offset = 0, bytes = 0;  // in data
	};
	std::vector<Block> blocks;
	std::vector<std::byte> data;
	bool complete = true;  // false: the blocks could not be visited without waiting
};

struct Event {
	enum class Kind : uint8_t { Open, Close, Ticket, List, Submit, Signal, Wait, Present, Values, Opaque, Backend };
	Kind kind = Kind::Submit;
	uint32_t session = 0;
	uint64_t sequence = 0;  // over all threads
	uint32_t thread = 0;
	int64_t at = 0;  // steady_clock, nanoseconds
	uint64_t ticket = 0;  // the sequence of the ticket being submitted on the thread, 0 outside one
	std::string what;  // a submission: what its thread said it is (Naming). Opaque and Backend: the work's name
	std::vector<rhi::ResourceHandle> touched;  // Opaque
	rhi::QueueHandle queue{};
	rhi::QueueKind queueKind = rhi::QueueKind::Graphics;
	std::vector<rhi::CommandListHandle> lists;  // a submission's, in order
	std::vector<rhi::TimelinePoint> waits, signals;
	ListNote list;
	std::unique_ptr<TicketNote> ticketNote;
	std::unique_ptr<ValuesNote> values;
	uint32_t viewSerial = 0;  // Close: the last view written then (rhi::notes::ViewSerial)
};

// Armed() says whether events are wanted. The pushes may be called at any time and do nothing without a capture.
void NoteList(ListNote note);
// The names of a recording's passes, for a ListNote.
std::shared_ptr<const std::vector<std::string>> PassNames(std::span<const PreparedPass> passes);
void NoteValues(uint32_t epoch, const RunRef& run);

// Work the capture cannot see, such as a vendor library's own submission. touched: what it reads or writes.
void NoteOpaque(std::string_view name, std::span<const rhi::ResourceHandle> touched);

// A frame boundary, on the host's render thread: a dropped capture lets go of what it holds of the graphs.
void ReleaseDropped(GraphHost& host);

// The serial of the last log a list's recording made through this capture, 0 without one.
uint64_t SerialOf(rhi::CommandListHandle list) noexcept;

// The calling thread submits this ticket for as long as it lives.
class SubmittingTicket {
public:
	// Does nothing without a capture. The note is made only then.
	template <class F>
	explicit SubmittingTicket(F&& note) {
		if (Armed()) Begin(note());
	}
	~SubmittingTicket();
	SubmittingTicket(const SubmittingTicket&) = delete;
	SubmittingTicket& operator=(const SubmittingTicket&) = delete;

private:
	void Begin(std::unique_ptr<TicketNote> note);
	bool m_set = false;
	uint64_t m_previous = 0;
};

// Names the submissions the calling thread makes for as long as it lives. The name must outlive it.
class Naming {
public:
	explicit Naming(const char* name) noexcept;
	~Naming();
	Naming(const Naming&) = delete;
	Naming& operator=(const Naming&) = delete;

private:
	const char* m_previous;
};

// The capture's side. One session at a time.
namespace journal {
// Starts taking events and logging every list. Returns the session's number.
uint32_t Arm();
void Disarm() noexcept;
void PushOpen(uint32_t session);
void PushClose(uint32_t session);
// The one reader. Visits every event so far, of any session.
void Drain(const std::function<void(Event&&)>& visit);
}  // namespace journal

}  // namespace org::capture
