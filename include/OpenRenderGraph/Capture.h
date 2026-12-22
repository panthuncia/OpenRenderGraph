#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <rhi.h>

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
// The reduce shader of one kind of format, which the host compiles. It reads one mip and slice as a Texture2DArray and writes, from the
// first word of a structured buffer of uints: per group of 8 by 8 cells its smallest and largest values (4 words each), its NaN and
// infinite texels and its texels (3 words) and a zero, then per cell the average of its finite texels as four half floats. For an integer
// format the values are uints and a cell holds its first texel's low 16 bits.
// Push constants: the texture's index, the buffer's, the grid's width and height in cells.
struct ReduceProgram {
	rhi::PipelineLayoutHandle layout{};
	rhi::PipelineHandle pipeline{};
	std::shared_ptr<const void> owner;
};

// Takes copies of what epochs' passes write, in one run of each epoch: every written texture as a reduced picture, chosen ones in full,
// and written buffers. Each copy is made between the pass's commands and the barriers after it, so an aliased transient is read while its
// memory is still its own. The run's graph, batches and memory are the ones it has without the copies.
//
// Only for revision-driven async epochs. The host drives it from its render thread, and nothing there waits: BeginContents, then
// PollContents at the end of each frame until it is Ready or Failed.
struct ContentsRequest {
	static constexpr uint32_t kGridWidth = 480, kGridHeight = 270;

	std::function<bool(std::function<void()>)> worker;  // as Request's
	std::function<std::string(uint32_t)> epochName;
	std::shared_ptr<const void> deviceOwner;  // kept by the views the copies read
	std::vector<uint32_t> epochs;
	ReduceProgram reduce, reduceInteger;  // without one its textures are left out
	// Textures copied in full, by a part of their name, and whether every aliased transient is.
	std::vector<std::string> full;
	bool fullAliased = false;
	// The most bytes per epoch. What is over is left out and said so.
	uint64_t fullBytes = 256ull << 20, reducedBytes = 512ull << 20;
	uint64_t bufferBytes = 1ull << 20;  // of one buffer: its first part
	// For a debugger that captures the run: called on the submitting thread just before (true) and after (false) a run with copies is
	// submitted. That run then shares no queue submission with other runs.
	std::function<void(bool)> around;
};

struct ContentsRecord {
	std::vector<FrameRecord::File> files;  // contents.jsonl, contents.bin
	uint32_t passes = 0, skipped = 0, copies = 0, left = 0;
	uint64_t deviceBytes = 0, hostBytes = 0;
	double recordMilliseconds = 0.0;  // the host thread's
	std::vector<std::string> failed;  // epochs without copies, with the reason
};

// One request at a time. False with the reason when it cannot start.
bool BeginContents(GraphHost& host, ContentsRequest request, std::string& refused);
// Taking until every epoch ran with its copies and the GPU is done with them, or could not.
State PollContents(GraphHost& host);
// Goes on with the epochs that have their copies. The others are in ContentsRecord::failed.
void SettleContents(GraphHost& host);
std::shared_ptr<const ContentsRecord> TakeContents(GraphHost& host);
// Why PollContents said Failed.
std::string ContentsFailure();
void CancelContents(GraphHost& host);

// Any thread.
void Write(const FrameRecord& record, const std::filesystem::path& directory, WriteResult& result);

}  // namespace org::capture
