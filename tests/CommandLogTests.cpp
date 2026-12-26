// The command logs of recordings (Render/Capture/CommandLog.h), the observers beside them (Render/PassNotes.h) and the order of a
// capture's events (Render/Capture/Journal.h). No device: the commands are told to the sinks as the API would.

#include "Render/Capture/CommandLog.h"
#include "Render/Capture/Journal.h"
#include "Render/Capture/RunRing.h"
#include "Render/PassNotes.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace org::capture;

int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL: line %d: %s\n", __LINE__, #x); ++failures; } } while (false)

struct Seen {
	Op op;
	std::vector<uint32_t> words;
	bool operator==(const Seen&) const = default;
};
std::vector<Seen> CommandsOf(const LogRef& log) {
	std::vector<Seen> seen;
	if (log) VisitCommands(*log, [&](Op op, std::span<const uint32_t> words) { seen.push_back({ op, { words.begin(), words.end() } }); });
	return seen;
}

// What was told comes back, in order. A pass that skipped its run keeps its mark.
void RoundTrip() {
	Recorder recorder;
	recorder.Start(org::RunRef::Unleased(3), true, true);
	recorder.BeginPass(0);
	const rhi::Viewport view{ .x = 0, .y = 0, .width = 640, .height = 360, .minDepth = 0, .maxDepth = 1 };
	recorder.Area(view);
	recorder.DrawIndexed(36, 2, 6, -4, 1);
	recorder.FinishPass();
	recorder.SkipPass(1);
	recorder.FinishPass();
	recorder.Dispatch(8, 4, 1);
	const auto log = recorder.Finish();
	const auto seen = CommandsOf(log);
	CHECK(log && log->kept && log->fromStart && !log->cut && log->run.lease == 3);
	CHECK(seen.size() == 7);
	if (seen.size() != 7) return;
	CHECK((seen[0] == Seen{ Op::Pass, { 0 } }));
	CHECK(seen[1].op == Op::Viewports && seen[1].words.size() == 6);
	CHECK((seen[2] == Seen{ Op::DrawIndexed, { 36, 2, 6, static_cast<uint32_t>(-4), 1 } }));
	CHECK((seen[4] == Seen{ Op::SkippedPass, { 1 } }));
	CHECK((seen[6] == Seen{ Op::Dispatch, { 8, 4, 1 } }));

	// The storage is reused, the last list's commands are not.
	recorder.Start(org::RunRef::Unleased(4), true, true);
	recorder.Dispatch(1, 1, 1);
	CHECK(CommandsOf(recorder.Finish()).size() == 1);
	recorder.Start(org::RunRef::Unleased(5), true, true);
	CHECK(!recorder.Finish());
	CHECK(CommandsOf(log).size() == 7);
}

// Past its limit a log keeps its start and counts the rest by kind. Nothing after the first command left out is kept, since a
// later one would seem to follow what is there.
void Cut() {
	Recorder recorder;
	recorder.Start(org::RunRef::Unleased(3), true, true);
	const uint32_t fits = Recorder::kKeptWords / 4;  // a dispatch takes four words
	for (uint32_t i = 0; i < fits + 10; ++i) recorder.Dispatch(i, 1, 1);
	recorder.FinishPass();
	recorder.Draw(3, 1, 0, 0);
	const auto log = recorder.Finish();
	CHECK(log && log->cut);
	if (!log) return;
	CHECK(CommandsOf(log).size() == fits);
	CHECK(log->dropped[static_cast<size_t>(Kind::Dispatches)] == 10);
	CHECK(log->dropped[static_cast<size_t>(Kind::Draws)] == 1);
}

struct Counting final : rhi::notes::Sink {
	uint32_t dispatches = 0;
	void Pass(const rhi::PassBeginInfo&) noexcept override {}
	void Area(const rhi::Viewport&) noexcept override {}
	void Scissor(const rhi::ScissorRect&) noexcept override {}
	void Push(const uint32_t*, uint32_t) noexcept override {}
	void Dispatch(uint32_t, uint32_t, uint32_t) noexcept override { ++dispatches; }
	void Indirect() noexcept override {}
	void Source(std::string_view, uint32_t, bool) noexcept override {}
	void Copy(uint32_t, uint32_t) noexcept override {}
};
struct Observer final : org::PassNotes {
	explicit Observer(std::string wanted) : wanted(std::move(wanted)) {}
	rhi::notes::Sink* Begin(std::string_view pass, bool, bool) noexcept override { return pass == wanted ? &sink : nullptr; }
	void End(rhi::notes::Sink* ended) noexcept override { ends += ended == &sink; }
	bool WantsRuns() noexcept override { return false; }
	void Ran(std::string_view) noexcept override {}
	std::string wanted;
	Counting sink;
	uint32_t ends = 0;
};

// Each observer gets the passes it wants, and the list's log gets every command.
void SeveralObservers() {
	static Observer first("a"), second("b");
	CHECK(org::PassNotes::Add(&first) && org::PassNotes::Add(&second));
	const rhi::CommandListHandle list{ 7, 1 };
	ListRecording recording(list, org::RunRef::Unleased(3), true);
	CHECK(recording.Log() != nullptr);
	for (const char* pass : { "a", "b", "c" }) {
		org::PassNotes::Scope scope(rhi::CommandList{}, pass, false, true);
		rhi::notes::Thread().sink->Dispatch(1, 2, 3);
	}
	CHECK(first.sink.dispatches == 1 && first.ends == 1);
	CHECK(second.sink.dispatches == 1 && second.ends == 1);
	CHECK(CommandsOf(recording.Finish()).size() == 3);
}

// With logging off, a kept recording has no log until a capture runs.
void OffUntilArmed() {
	const rhi::CommandListHandle list{ 8, 1 };
	SetLogging(false);
	{
		ListRecording recording(list, org::RunRef::Unleased(3), true);
		CHECK(!recording.Log() && !recording.Finish());
	}
	const auto session = journal::Arm();
	{
		ListRecording recording(list, org::RunRef::Unleased(3), false);
		CHECK(recording.Log() != nullptr);
		rhi::notes::Thread().sink->Dispatch(1, 1, 1);
		const auto log = recording.Finish();
		CHECK(log && !log->kept);
	}
	journal::PushClose(session);
	journal::Disarm();
	SetLogging(true);
	{
		ListRecording recording(list, org::RunRef::Unleased(3), false);
		CHECK(!recording.Log());  // a recording for one run, without a capture
	}
	journal::Drain([](Event&&) {});
}

// Events of several threads. Each thread's come in its order, and what is noted without a capture is not there.
void JournalOrder() {
	NoteOpaque("before", {});
	const auto session = journal::Arm();
	journal::PushOpen(session);
	std::vector<std::thread> threads;
	for (int t = 0; t < 4; ++t)
		threads.emplace_back([t] {
			for (int i = 0; i < 500; ++i) NoteOpaque(std::to_string(t) + ":" + std::to_string(i), {});
		});
	for (auto& thread : threads) thread.join();
	journal::PushClose(session);
	journal::Disarm();
	NoteOpaque("after", {});
	std::vector<Event> events;
	journal::Drain([&](Event&& event) { events.push_back(std::move(event)); });
	CHECK(events.size() == 2002);
	std::ranges::sort(events, {}, &Event::sequence);
	CHECK(!events.empty() && events.front().kind == Event::Kind::Open && events.back().kind == Event::Kind::Close);
	int next[4]{};
	for (const auto& event : events) {
		CHECK(event.session == session);
		if (event.kind != Event::Kind::Opaque) continue;
		const int t = event.what[0] - '0';
		CHECK(t >= 0 && t < 4 && std::stoi(event.what.substr(2)) == next[t]++);
	}
}

// A backend's own submission is told by its name, and one past Queue::Submit without a name. One inside Queue::Submit is not told
// again.
void BackendSubmissions() {
	const auto session = journal::Arm();
	rhi::notes::NativeSubmit(rhi::QueueKind::Graphics, "own");
	{
		const rhi::notes::SubmitScope submitting;
		rhi::notes::NativeSubmit(rhi::QueueKind::Compute);
	}
	rhi::notes::NativeSubmit(rhi::QueueKind::Copy);
	journal::PushClose(session);
	journal::Disarm();
	std::vector<Event> events;
	journal::Drain([&](Event&& event) {
		if (event.kind == Event::Kind::Backend) events.push_back(std::move(event));
	});
	CHECK(events.size() == 2);
	if (events.size() != 2) return;
	CHECK(events[0].what == "own" && events[1].what.empty() && events[1].queueKind == rhi::QueueKind::Copy);
}

// The ring keeps the newest values, whole and in each thread's order, while threads push and one reads.
void Ring() {
	struct Value {
		uint64_t thread, number, sum;
	};
	static LastValues<Value, 64> ring;
	uint64_t lost = 1;
	CHECK(ring.Read(lost).empty() && lost == 0);
	for (uint64_t i = 0; i < 100; ++i) ring.Push({ 9, i, 9 + i });
	auto values = ring.Read(lost);
	CHECK(lost == 36 && values.size() == 64 && values.front().number == 36 && values.back().number == 99);

	std::atomic<bool> stop{ false };
	std::vector<std::thread> threads;
	for (uint64_t t = 0; t < 4; ++t)
		threads.emplace_back([&, t] {
			for (uint64_t i = 0; !stop.load(std::memory_order_relaxed); ++i) ring.Push({ t, i, t + i });
		});
	bool whole = true;
	for (int read = 0; read < 2000; ++read)
		for (const auto& value : ring.Read(lost)) whole &= value.sum == value.thread + value.number;
	stop = true;
	for (auto& thread : threads) thread.join();
	CHECK(whole);
	uint64_t next[10]{};
	for (const auto& value : ring.Read(lost)) {
		CHECK(value.number >= next[value.thread]);
		next[value.thread] = value.number + 1;
	}
}
}  // namespace

int main() {
	RoundTrip();
	Cut();
	SeveralObservers();
	OffUntilArmed();
	JournalOrder();
	BackendSubmissions();
	Ring();
	if (!failures) std::puts("CommandLogTests passed");
	return failures ? 1 : 0;
}
