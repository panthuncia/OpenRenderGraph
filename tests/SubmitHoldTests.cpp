// When the submission thread may keep tickets back (SubmitHold). No device.

#include "../src/Host/SubmitHold.h"
#include "TestSupport.h"

#include <array>
#include <cstdio>

namespace {
using org::SubmitHold;

int TestOneQueue() {
	SubmitHold hold;
	uint64_t completed = 0;
	const auto reached = [&](size_t) { return completed; };
	CHECK(!hold.HasWorkAhead(1, reached));  // nothing was submitted
	hold.NoteSubmitted(0, 4);
	CHECK(!hold.HasWorkAhead(1, reached));  // one submission: it may be nearly done
	hold.NoteSubmitted(0, 9);
	CHECK(hold.HasWorkAhead(1, reached) && hold.Until(0) == 4);
	completed = 3;
	CHECK(hold.HasWorkAhead(1, reached));
	completed = 4;
	CHECK(!hold.HasWorkAhead(1, reached));  // only the last one is left
	// A group that gave out no value on the queue changes nothing.
	completed = 3;
	hold.NoteSubmitted(0, 9);
	CHECK(hold.HasWorkAhead(1, reached) && hold.Until(0) == 4);
	completed = UINT64_MAX;  // a lost device
	CHECK(!hold.HasWorkAhead(1, reached));
	return 0;
}

int TestSeveralQueues() {
	SubmitHold hold;
	std::array<uint64_t, SubmitHold::kMostQueues> completed{};
	const auto reached = [&](size_t queue) { return completed[queue]; };
	hold.NoteSubmitted(0, 1);
	hold.NoteSubmitted(0, 2);
	CHECK(hold.HasWorkAhead(0b01, reached));
	// The second queue is idle: a ticket with work for it must not wait behind the first queue's.
	CHECK(!hold.HasWorkAhead(0b11, reached));
	hold.NoteSubmitted(1, 1);
	hold.NoteSubmitted(1, 2);
	CHECK(hold.HasWorkAhead(0b11, reached));
	completed[1] = 1;
	CHECK(!hold.HasWorkAhead(0b11, reached) && hold.HasWorkAhead(0b01, reached));
	CHECK(!hold.HasWorkAhead(0b01 | SubmitHold::kOtherQueue, reached));
	CHECK(!hold.HasWorkAhead(0, reached));
	return 0;
}
}  // namespace

int main() {
	if (const int line = TestOneQueue()) return line;
	if (const int line = TestSeveralQueues()) return line;
	std::puts("submit hold: ok");
	return 0;
}
