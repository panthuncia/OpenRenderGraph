#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "Render/Capture/CommandLog.h"

namespace org {
class GraphHost;
}

// Takes one whole frame's submissions, as the GPU gets them: every list with its commands, the schedules it came from, the values and
// descriptors it reads, and the objects it names. Kept recordings are not made again for it. Their logs are made when they are
// recorded (CommandLog.h).
//
// The host drives it from its render thread, and nothing there waits:
//   Begin at the end of a frame, after its last submission is queued. The next frame is the one taken.
//   Poll at the end of each later frame. The first one ends the taken frame, and a worker then builds the record.
//   Take when Poll says Ready.
namespace org::capture {

struct Request {
	// Runs a job on a worker thread, not on the caller. False when it will not run. The capture has one job at a time.
	std::function<bool(std::function<void()>)> worker;
	// An epoch's name, for the reader. It is called on the worker. May be null.
	std::function<std::string(uint32_t)> epochName;
	// "vulkan" or "d3d12".
	std::string backend;
	// More of the host's keys for frame.json: a name and its JSON value.
	std::vector<std::pair<std::string, std::string>> keys;
};

enum class State : uint8_t {
	Idle,
	Taking,  // the frame is not over
	Building,  // on the worker
	Ready,
	Failed,  // Failure says why. The next Begin starts over
};

// The taken frame, written out. Any thread may read it.
struct FrameRecord {
	struct File {
		std::string name;  // relative, with '/'
		std::string bytes;
	};
	std::vector<File> files;
	// For a host's log and its tests.
	uint32_t submissions = 0, lists = 0, recordings = 0, passes = 0, commands = 0, opaque = 0;
	uint32_t unlogged = 0;  // submitted lists, and whole submissions, whose commands are not known
	uint32_t cut = 0;  // recordings whose log is over its limit
};

struct WriteResult {
	uint64_t bytes = 0;
	std::vector<std::string> failed;  // the files that could not be written, with the reason
};

// Starts taking the next frame. Returns false with the reason when it cannot: another capture runs, or the request is incomplete.
bool Begin(GraphHost& host, Request request, std::string& refused);
State Poll(GraphHost& host);
// The record, once, when Poll said Ready.
std::shared_ptr<const FrameRecord> Take(GraphHost& host);
// Why Poll said Failed.
std::string Failure();
// Drops the capture, in any state. What it holds of the graphs is released by the later calls of Poll, so the host polls until Idle.
void Cancel(GraphHost& host);
// Any thread.
void Write(const FrameRecord& record, const std::filesystem::path& directory, WriteResult& result);

}  // namespace org::capture
