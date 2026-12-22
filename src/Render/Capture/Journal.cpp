#include "Render/Capture/Journal.h"

#include "Render/Capture/RunRing.h"

#include "Render/LatchBlock.h"
#include "Render/Runtime/EventQueue.h"

#include <array>
#include <atomic>
#include <chrono>
#include <utility>

namespace org::capture {

namespace {
using Queue = runtime::EventQueue<std::unique_ptr<Event>, 8192, runtime::QueueTeardown::Leak>;

std::atomic<bool> s_armed{ false };
std::atomic<uint32_t> s_session{ 0 };
std::atomic<uint64_t> s_sequence{ 0 };
std::atomic<uint32_t> s_threads{ 0 };

// Never destroyed: a submitting thread may push past static destruction.
Queue& Events() {
	static auto* const events = new Queue();
	return *events;
}

struct ThreadContext {
	uint32_t number = s_threads.fetch_add(1, std::memory_order_relaxed) + 1;
	uint64_t ticket = 0;
	const char* what = nullptr;
};
ThreadContext& Context() {
	thread_local ThreadContext context;
	return context;
}

std::unique_ptr<Event> Make(Event::Kind kind) {
	const auto& context = Context();
	auto event = std::make_unique<Event>();
	event->kind = kind;
	event->session = s_session.load(std::memory_order_relaxed);
	event->sequence = s_sequence.fetch_add(1, std::memory_order_acq_rel) + 1;
	event->thread = context.number;
	event->at = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	event->ticket = context.ticket;
	if (context.what) event->what = context.what;
	return event;
}
void Push(std::unique_ptr<Event> event) { Events().Push(std::move(event)); }

// The recorders of lists that no recording on the thread logs (rhi::notes::ListSinks), by the list's handle index. A list is recorded by
// one thread at a time, so its slot has one user at a time.
class ListLogs final : public rhi::notes::ListSinks {
public:
	void Begun(const rhi::CommandList& list) noexcept override {
		if (auto* slot = SlotOf(list.GetHandle())) Open(*slot, list.GetHandle(), true);
	}
	rhi::notes::Sink* Of(const rhi::CommandList& list) noexcept override {
		auto* slot = SlotOf(list.GetHandle());
		if (!slot) return nullptr;
		// Begun before the capture: its log starts here.
		if (slot->session != s_session.load(std::memory_order_relaxed) || slot->list != list.GetHandle() || !slot->open) Open(*slot, list.GetHandle(), false);
		return slot->recorder.get();
	}
	void Ended(const rhi::CommandList& list) noexcept override {
		auto* slot = SlotOf(list.GetHandle());
		if (!slot || !slot->open || slot->list != list.GetHandle()) return;
		slot->open = false;
		if (slot->session != s_session.load(std::memory_order_relaxed)) return;
		auto log = slot->recorder->Finish();
		slot->recorder.reset();
		slot->serial = log ? log->serial : 0;
		if (!log) return;
		auto event = Make(Event::Kind::List);
		event->list.list = list.GetHandle();
		event->list.log = std::move(log);
		event->list.what = "api";
		Push(std::move(event));
	}
	uint64_t SerialOf(rhi::CommandListHandle list) noexcept {
		auto* slot = SlotOf(list);
		return slot && slot->list == list && slot->session == s_session.load(std::memory_order_relaxed) ? slot->serial : 0;
	}

private:
	struct Slot {
		rhi::CommandListHandle list{};
		std::unique_ptr<Recorder> recorder;
		uint32_t session = 0;
		bool open = false;
		uint64_t serial = 0;
	};
	static constexpr uint32_t kChunk = 256, kChunks = 256;
	void Open(Slot& slot, rhi::CommandListHandle list, bool fromStart) {
		if (!slot.recorder) slot.recorder = std::make_unique<Recorder>();
		slot.recorder->Start({}, false, fromStart);
		slot.list = list;
		slot.session = s_session.load(std::memory_order_relaxed);
		slot.open = true;
		slot.serial = 0;
	}
	Slot* SlotOf(rhi::CommandListHandle list) noexcept {
		if (!list.valid() || list.index >= kChunk * kChunks) return nullptr;
		auto& entry = m_chunks[list.index / kChunk];
		auto* chunk = entry.load(std::memory_order_acquire);
		if (!chunk) {
			auto* made = new std::array<Slot, kChunk>();
			if (entry.compare_exchange_strong(chunk, made, std::memory_order_acq_rel, std::memory_order_acquire)) chunk = made;
			else delete made;
		}
		return &(*chunk)[list.index % kChunk];
	}
	std::array<std::atomic<std::array<Slot, kChunk>*>, kChunks> m_chunks{};
};
ListLogs& Lists() {
	static auto* const lists = new ListLogs();
	return *lists;
}

class Submissions final : public rhi::notes::SubmitSink {
public:
	void Submit(const rhi::Queue& queue, rhi::Span<rhi::CommandList> lists, const rhi::SubmitDesc& desc) noexcept override {
		auto event = Of(Event::Kind::Submit, queue);
		event->lists.reserve(lists.size);
		for (const auto& list : lists) event->lists.push_back(list.GetHandle());
		event->waits.assign(desc.waits.begin(), desc.waits.end());
		event->signals.assign(desc.signals.begin(), desc.signals.end());
		Push(std::move(event));
	}
	void Signal(const rhi::Queue& queue, const rhi::TimelinePoint& point) noexcept override {
		auto event = Of(Event::Kind::Signal, queue);
		event->signals.push_back(point);
		Push(std::move(event));
	}
	void Wait(const rhi::Queue& queue, const rhi::TimelinePoint& point) noexcept override {
		auto event = Of(Event::Kind::Wait, queue);
		event->waits.push_back(point);
		Push(std::move(event));
	}
	void Present(const rhi::Swapchain&, const rhi::PresentSyncDesc* sync) noexcept override {
		auto event = sync ? Of(Event::Kind::Present, sync->queue) : Make(Event::Kind::Present);
		if (sync && sync->wait.t.valid()) event->waits.push_back(sync->wait);
		Push(std::move(event));
	}
	void Backend(rhi::QueueKind queue, const char* what) noexcept override {
		auto event = Make(Event::Kind::Backend);
		event->queueKind = queue;
		event->what = what ? what : "";
		Push(std::move(event));
	}

private:
	static std::unique_ptr<Event> Of(Event::Kind kind, const rhi::Queue& queue) {
		auto event = Make(kind);
		event->queue = queue.GetQueueHandle();
		event->queueKind = queue.GetKind();
		return event;
	}
};
Submissions& Submitted() {
	static auto* const submissions = new Submissions();
	return *submissions;
}
}  // namespace

namespace {
LastValues<SubmittedRun, 8192>& Runs() {
	static auto* const runs = new LastValues<SubmittedRun, 8192>();
	return *runs;
}
}  // namespace

void NoteRun(const SubmittedRun& run) noexcept { Runs().Push(run); }

std::vector<SubmittedRun> SubmittedRuns(uint64_t& lost) { return Runs().Read(lost); }

bool Armed() noexcept { return s_armed.load(std::memory_order_acquire); }

uint64_t SerialOf(rhi::CommandListHandle list) noexcept { return Armed() ? Lists().SerialOf(list) : 0; }

void NoteList(ListNote note) {
	if (!Armed()) return;
	auto event = Make(Event::Kind::List);
	event->list = std::move(note);
	Push(std::move(event));
}

std::shared_ptr<const std::vector<std::string>> PassNames(std::span<const PreparedPass> passes) {
	auto names = std::make_shared<std::vector<std::string>>();
	names->reserve(passes.size());
	for (const auto& pass : passes) names->emplace_back(pass.DebugName());
	return names;
}

void NoteValues(uint32_t epoch, const RunRef& run) {
	if (!Armed()) return;
	auto values = std::make_unique<ValuesNote>();
	values->epoch = epoch;
	values->run = run;
	values->complete = LatchBlock::TryVisitRun(run, [&](const LatchBlock& block, std::span<const std::byte> bytes) {
		values->blocks.push_back({ block.Name(), block.Stride(), values->data.size(), bytes.size() });
		values->data.insert(values->data.end(), bytes.begin(), bytes.end());
	});
	auto event = Make(Event::Kind::Values);
	event->values = std::move(values);
	Push(std::move(event));
}

void NoteOpaque(std::string_view name, std::span<const rhi::ResourceHandle> touched) {
	if (!Armed()) return;
	auto event = Make(Event::Kind::Opaque);
	event->what = name;
	event->touched.assign(touched.begin(), touched.end());
	Push(std::move(event));
}

void SubmittingTicket::Begin(std::unique_ptr<TicketNote> note) {
	auto& context = Context();
	m_previous = context.ticket;
	m_set = true;
	auto event = Make(Event::Kind::Ticket);
	event->ticketNote = std::move(note);
	event->ticket = context.ticket = event->sequence;
	Push(std::move(event));
}
SubmittingTicket::~SubmittingTicket() {
	if (m_set) Context().ticket = m_previous;
}

Naming::Naming(const char* name) noexcept : m_previous(std::exchange(Context().what, name)) {}
Naming::~Naming() { Context().what = m_previous; }

namespace journal {
uint32_t Arm() {
	const auto session = s_session.fetch_add(1, std::memory_order_acq_rel) + 1;
	s_armed.store(true, std::memory_order_release);
	rhi::notes::Lists().store(&Lists(), std::memory_order_release);
	rhi::notes::Submissions().store(&Submitted(), std::memory_order_release);
	return session;
}
void Disarm() noexcept {
	rhi::notes::Submissions().store(nullptr, std::memory_order_release);
	rhi::notes::Lists().store(nullptr, std::memory_order_release);
	s_armed.store(false, std::memory_order_release);
}
void PushOpen(uint32_t session) {
	auto event = Make(Event::Kind::Open);
	event->session = session;
	Push(std::move(event));
}
void PushClose(uint32_t session) {
	auto event = Make(Event::Kind::Close);
	event->session = session;
	event->viewSerial = rhi::notes::ViewSerial();
	Push(std::move(event));
}
void Drain(const std::function<void(Event&&)>& visit) {
	Events().Drain([&](std::unique_ptr<Event>&& event) {
		if (event) visit(std::move(*event));
	});
}
}  // namespace journal

}  // namespace org::capture
