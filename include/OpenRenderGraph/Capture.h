#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Render/Capture/CommandLog.h"
#include "Render/RunRef.h"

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
	Prepared,  // contents only: every epoch of the last frame has its recordings with copies (ArmContents)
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
	std::set<std::string, std::less<>> ran;  // the names of the passes that ran, without those that skipped the frame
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

// Something a pass wrote, or read, for ContentsRequest::policy.
struct WriteInfo {
	uint32_t epoch = 0;
	std::string_view pass, name, key;  // the resource's name, and the graph's key for it
	bool texture = false;
	bool input = false;  // the pass reads it, and the copy would be made before the pass. Of a buffer only a full copy is
	bool kept = false;  // an input nothing in the frame wrote before: what an earlier frame left
	bool last = false;  // no later pass of the epoch writes it
	bool aliased = false;  // a transient that shares its memory
	rhi::Format format = rhi::Format::Unknown;
	uint32_t width = 0, height = 0, depth = 1;  // of the written mip
	uint64_t bytes = 0;  // a buffer's
};
struct CopyChoice {
	bool taken = true;  // the reduced picture, or a buffer's first part. Of the inputs only a kept one's
	uint8_t full = 0;  // also in full: 1 before the reduced pictures, larger numbers after them, in their order. 0: not
	// Of the full copy only this part, in texels of the mip. Without a width: all of it. A depth texture is always copied whole.
	struct Part {
		uint32_t x = 0, y = 0, width = 0, height = 0;
	} part;
};

// Takes copies of what the passes of one frame write: every written texture as a reduced picture, chosen ones in full, and written
// buffers. Each copy is made between the pass's commands and the barriers after it, so an aliased transient is read while its memory is
// still its own. The frame's graphs, batches and memory are the ones they have without the copies.
//
// Only for revision-driven async epochs. The host drives it from its render thread, and nothing there waits:
//   BeginContents, then PollContents at the end of each frame. The host's thread makes a recording with copies of every epoch that runs.
//   ArmContents at the end of a frame, once PollContents said Prepared, or earlier for what there is. The next frame is the taken one.
//   PollContents until Ready or Failed.
struct ContentsRequest {
	static constexpr uint32_t kGridWidth = 480, kGridHeight = 270;

	std::function<bool(std::function<void()>)> worker;  // as Request's
	std::function<std::string(uint32_t)> epochName;
	std::shared_ptr<const void> deviceOwner;  // kept by the views the copies read
	std::vector<uint32_t> epochs;  // empty: every one that runs in the frame
	ReduceProgram reduce, reduceInteger, reduceVolume;  // without one its textures are left out
	// What to take of each write, asked on the host's thread. Null: the reduced pictures and the buffers' first parts.
	std::function<CopyChoice(const WriteInfo&)> policy;
	// The passes whose textures the policy is asked for before they run. The kept inputs are asked for everywhere.
	std::function<bool(std::string_view)> inputs;
	// Whether a pass is not expected to run in the frame. The room for copies is given out before the frame, so what such a pass writes
	// comes after everything else but the full copies with 1, and an earlier frame's texture is taken at the first read of a pass that is expected.
	std::function<bool(std::string_view)> idle;
	// The most host memory for the frame's copies. What it is spent on, in this order: indirect arguments and counts, full copies with 1,
	// each pass's first reduced picture, parts of textures, the pictures of what an epoch leaves in a texture or finds there, buffers' first
	// parts, the other full copies, the rest of the buffers and the other pictures. What does not fit is left out and said so.
	uint64_t hostBytes = 1ull << 30;
	uint64_t bufferBytes = 1ull << 20;  // of one buffer: its first part
	uint32_t slices = 6;  // of one array: the written slices with a picture of their own
	// For a debugger that captures the run: called on the submitting thread just before (true) and after (false) a run with copies is
	// submitted. That run then shares no queue submission with other runs.
	std::function<void(bool)> around;
};

struct ContentsRecord {
	enum class What : uint8_t { Reduced, Full, Buffer };
	// contents.jsonl's copies, for a host that reads them itself: in the order the frame made them. The bytes are contents.bin's.
	struct Copy {
		uint32_t epoch = 0, batch = 0, position = 0;  // the pass's place in the batch
		std::string pass, name;
		What what = What::Reduced;
		bool input = false, kept = false, integer = false;
		rhi::Format format = rhi::Format::Unknown;
		uint32_t width = 0, height = 0, depth = 1, mip = 0, slice = 0;
		uint32_t gridWidth = 0, gridHeight = 0;  // a reduced picture's: four half floats a cell
		// A full copy's: its corner and size, less than the mip's when only a part was asked for.
		uint32_t x = 0, y = 0, columns = 0, rows = 0;
		uint64_t rowPitch = 0;
		uint64_t nan = 0, infinite = 0;  // a reduced picture's texels
		uint64_t offset = 0, bytes = 0;
	};
	std::vector<Copy> index;
	std::vector<FrameRecord::File> files;  // contents.jsonl, contents.bin
	uint32_t passes = 0, skipped = 0, copies = 0, left = 0;
	uint32_t epochs = 0;  // with copies
	uint64_t deviceBytes = 0, hostBytes = 0;
	double recordMilliseconds = 0.0;  // the host thread's
	std::vector<std::string> failed;  // epochs that ran without copies, with the reason
	std::vector<std::string> overBudget;  // the copies the request's bytes had no room for
};

// One request at a time. False with the reason when it cannot start.
bool BeginContents(GraphHost& host, ContentsRequest request, std::string& refused);
// Taking, Prepared, or the later states once the GPU is done with the armed frame.
State PollContents(GraphHost& host);
// The next frame is the taken one, whatever is prepared: an epoch that runs in it without copies is in ContentsRecord::failed. False
// when a frame is armed already or nothing is asked.
bool ArmContents(GraphHost& host);
std::shared_ptr<const ContentsRecord> TakeContents(GraphHost& host);
// Why PollContents said Failed.
std::string ContentsFailure();
void CancelContents(GraphHost& host);

// One submission of an epoch's graph, always noted, so a capture can say what ran before it was asked for.
struct SubmittedRun {
	static constexpr uint32_t kLogs = 16;

	uint64_t hostFrame = 0;
	int64_t at = 0;  // steady_clock, nanoseconds
	uint32_t epoch = 0;
	RunRef run{};
	uint32_t segments = 0, batches = 0;
	// Per batch, the first ones: the recording's log, whose serial recordings.jsonl calls id. 0: it was made without a log, or is made
	// at its submission.
	std::array<uint64_t, kLogs> logs{};
};
// The last thousands of them, oldest first. lost: how many older ones there were. Any thread.
std::vector<SubmittedRun> SubmittedRuns(uint64_t& lost);

// Any thread.
void Write(const FrameRecord& record, const std::filesystem::path& directory, WriteResult& result);

}  // namespace org::capture
