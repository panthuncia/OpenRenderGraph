#pragma once

// Copies of what the passes of one frame write (OpenRenderGraph/Capture.h, ContentsRequest).
//
// The host's thread records each epoch once more for the revision its runs submit: the same graph, versions and memory, with copies
// between each pass's commands and the barriers after it. In the armed frame this second recording is submitted in the place of the
// first. The first one stays as it is. So nothing is built for it, and nothing is recorded again after it.

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <rhi.h>

#include "OpenRenderGraph/Capture.h"
#include "Render/OwnedDescriptorBinding.h"
#include "Render/RunRef.h"

namespace org {
class Buffer;
struct EpochRecording;
struct PersistentRecording;
}
namespace org::compiler {
struct RenderFrameSnapshot;
}
namespace org::persistent {
struct FrameRebinding;
}
namespace org::runtime {
class IDescriptorService;
}

namespace org::capture {

// What the request's host memory goes to, and the buffers of the copies. The host's thread.
class ContentsBudget {
public:
	explicit ContentsBudget(uint64_t bytes) : m_left(bytes) {}
	struct Wish {
		uint32_t order = 0;  // the smaller first
		std::string key;
		uint64_t bytes = 0;
	};
	// Decides on the wishes of everything known to run, so that the order counts across the epochs.
	void Decide(std::vector<Wish> wishes);
	// The epochs known to run, in the frame's order: which one uses each resource first.
	void NoteUses(const ContentsRequest& request, uint32_t epoch, const compiler::RenderFrameSnapshot& frame);
	bool FirstUsedIn(const rhi::ResourceHandle& handle, uint32_t epoch) const;
	// The decision on a wish. One nobody made before gets what is left.
	bool Take(const std::string& key, uint64_t bytes);
	// A batch's host buffer. An epoch's recordings with copies share theirs, since only one of them runs.
	std::shared_ptr<Buffer> HostFor(uint32_t epoch, uint32_t batch, uint64_t bytes);
	// The reduce shader's output on a queue. Each dispatch's words are copied from it at once.
	std::shared_ptr<Buffer> ScratchOn(uint32_t queueSlot);

private:
	uint64_t m_left;
	std::map<std::string, bool> m_decided;
	std::map<std::pair<uint32_t, uint32_t>, uint32_t> m_firstUse;  // by resource
	std::map<std::pair<uint32_t, uint32_t>, std::shared_ptr<Buffer>> m_host;
	std::map<uint32_t, std::shared_ptr<Buffer>> m_scratch;
};

// An epoch's part in the armed frame. The render thread's, but for the atomics.
struct ContentsGate {
	std::atomic<bool> claimed{false};
	// The host thread's: 1 + the number of the ticket prepared last, when every recording its run may submit has one with copies.
	// Else 0. And whether that is so for every published copy.
	std::atomic<uint64_t> ahead{0};
	std::atomic<bool> every{false};
	uint64_t last = 0;  // the same of the last run's
	bool armed = false;
	uint32_t runs = 0;  // since the last PollContents
	uint32_t order = 0;  // of its first run among the epochs' since then

	void Run(uint64_t ticket) noexcept {
		last = ticket + 1;
		++runs;
	}
	// Whether the next run will have one, if nothing is recorded anew. Its ticket may not be prepared yet.
	bool Covered() const noexcept { return every.load(std::memory_order_acquire) || ahead.load(std::memory_order_acquire) > last; }
};

// One list's copies. Made with the list, on the host's thread, and recorded once.
class ContentsList {
public:
	enum class What : uint8_t { Reduced, Full, Buffer };
	struct Copy {
		What what = What::Reduced;
		uint32_t resource = 0;  // the schedule's index
		rhi::ResourceHandle handle{};
		std::string name;
		rhi::Format format = rhi::Format::Unknown;
		bool volume = false;  // a mip of one may be a single texel deep
		uint32_t width = 0, height = 0, depth = 1;  // of the mip
		uint32_t mip = 0, slice = 0;
		uint32_t mips = 1, slices = 1;  // the pass writes from the copied one on
		uint64_t aliasPool = 0, aliasOffset = 0, aliasBytes = 0;
		// Its state after the pass's commands, which is also the state it goes back to.
		rhi::ResourceSyncState sync = rhi::ResourceSyncState::None;
		rhi::ResourceAccessType access = rhi::ResourceAccessType::None;
		rhi::ResourceLayout layout = rhi::ResourceLayout::Undefined;
		bool fixedLayout = false;  // every state keeps the one layout
		bool integer = false;
		OwnedDescriptorBinding view;
		uint32_t gridWidth = 0, gridHeight = 0;
		uint32_t x = 0, y = 0;  // a full copy's corner, when it takes a part. footprint has its size
		rhi::CopyableFootprint footprint{};
		uint64_t sourceBytes = 0;  // a buffer's whole size
		uint64_t offset = 0, bytes = 0;  // in the list's readback buffer
		bool kept = false;  // an input with an earlier frame's contents
		bool last = false;  // the epoch's last write of the texture
		uint64_t restBytes = 0;  // of a buffer: what a copy of all of it needs besides
		uint32_t order = 0, restOrder = 0;

		uint32_t GroupsX() const noexcept { return (gridWidth + 7) / 8; }
		uint32_t GroupsY() const noexcept { return (gridHeight + 7) / 8; }
		// The reduce shader's words: a record per group, then the grid's cells.
		static constexpr uint32_t kGroupWords = 12, kCellWords = 2;
		uint32_t GroupsWords() const noexcept { return GroupsX() * GroupsY() * kGroupWords; }
	};
	struct Left {
		std::string name, why;
		bool budget = false;  // the request's bytes had no room
	};
	struct Pass {
		std::string name;
		std::vector<Copy> inputs;  // taken before the pass
		std::vector<Copy> copies;
		std::vector<Left> left;
		std::atomic<uint8_t> state{0};  // kRan, kSkipped

		Pass() = default;
		Pass(Pass&& other) noexcept : name(std::move(other.name)), inputs(std::move(other.inputs)), copies(std::move(other.copies)), left(std::move(other.left)) {}
	};
	static constexpr uint8_t kRan = 1, kSkipped = 2;

	// Records the copies of the list's pass, whose commands were just recorded. The list's log does not get them.
	void Record(rhi::CommandList& commands, uint32_t pass) const;
	// The copies of what it reads: after the barriers before the pass, and before its commands.
	void RecordInputs(rhi::CommandList& commands, uint32_t pass) const;
	// The pass skips the run: it takes no copies.
	void Skip(uint32_t pass) const;

	uint32_t batch = 0;
	mutable std::vector<Pass> passes;
	std::shared_ptr<Buffer> scratch;
	std::shared_ptr<Buffer> host;
	uint64_t hostBytes = 0;
	ReduceProgram reduce, reduceInteger, reduceVolume;

private:
	void RecordCopies(rhi::CommandList& commands, const std::vector<Copy>& copies) const;
};

// One recording with copies.
class ContentsRun {
public:
	ContentsRun(std::shared_ptr<const ContentsRequest> request, uint32_t epoch, std::shared_ptr<ContentsBudget> budget, std::shared_ptr<ContentsGate> gate,
		std::weak_ptr<const PersistentRecording> of)
		: m_request(std::move(request)), m_epoch(epoch), m_budget(std::move(budget)), m_gate(std::move(gate)), m_of(std::move(of)) {}

	// What copying everything the request asks for of a graph would take. copyQueue: whether a queue slot is one.
	static std::vector<ContentsBudget::Wish> Wishes(const ContentsRequest& request, const ContentsBudget& budget, uint32_t epoch, const compiler::RenderFrameSnapshot& frame,
		std::span<const persistent::FrameRebinding> rebindings, const std::function<bool(uint32_t)>& copyQueue, rhi::Device device);

	// The copies of a batch's list, or null when its passes write nothing. Throws when they cannot be made. queue: the list's.
	std::shared_ptr<const ContentsList> Plan(const compiler::RenderFrameSnapshot& frame, std::span<const persistent::FrameRebinding> rebindings,
		uint32_t batch, rhi::QueueKind queue, rhi::Device device, runtime::IDescriptorService& descriptors);

	// Whether it was made for this recording.
	bool For(const std::shared_ptr<const PersistentRecording>& recording) const noexcept { return recording && m_of.lock() == recording; }
	// The epoch's first run in the armed frame takes its copies. False for any other. Render thread.
	bool Claim() const noexcept {
		return m_gate->armed && !m_gate->claimed.exchange(true, std::memory_order_acq_rel);
	}

	const std::function<void(bool)>& Around() const noexcept { return m_request->around; }

	// Compares the commands of the lists recorded ahead with those of the recording it stands in for (their logs).
	void CompareCommands(const PersistentRecording& first, const PersistentRecording& copies);

	std::vector<std::shared_ptr<const ContentsList>> lists;
	uint32_t resources = 0, aliased = 0;  // the backings compared with the first recording's
	// Passes whose preparation depends on something that changed since the first recording was made.
	std::vector<std::string> changedPasses;
	// CompareCommands: lists compared, those with other commands, and the words that differ in the rest (indices of descriptors made anew).
	uint32_t comparedLists = 0, otherCommands = 0, comparedWords = 0, otherWords = 0;
	// Batches without two whole logs to compare: a late batch's list, or a log cut at its limit.
	std::vector<uint32_t> uncompared;
	double milliseconds = 0.0;  // the host thread's time to record it

private:
	const std::shared_ptr<const ContentsRequest> m_request;
	const uint32_t m_epoch;
	const std::shared_ptr<ContentsBudget> m_budget;
	const std::shared_ptr<ContentsGate> m_gate;
	const std::weak_ptr<const PersistentRecording> m_of;
};

// One request, shared by the host's render thread (Begin, Poll), its own thread (the recordings) and a worker (the files).
struct ContentsSession {
	struct Epoch {
		enum class State : uint8_t { Waiting, Submitted, Failed };
		uint32_t epoch = 0;
		std::shared_ptr<ContentsGate> gate = std::make_shared<ContentsGate>();
		// The render thread's: it ran in a frame, and what the armed frame did with it.
		std::atomic<bool> seen{false};
		std::atomic<uint32_t> order{0};  // its place in the last frame it ran in
		bool missed = false, absent = false;
		std::atomic<State> state{State::Waiting};
		// The host thread's, written before state.
		std::shared_ptr<const ContentsRun> run;
		RunRef ref{};
		// The host's frame boundaries (GraphHost::Seals) when the request came and when the run was submitted.
		uint64_t askedSeal = 0, ranSeal = 0;
		std::vector<std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t>> points;
		std::string failure;

		void Fail(std::string why) {
			if (state.load(std::memory_order_relaxed) != State::Waiting) return;
			failure = std::move(why);
			state.store(State::Failed, std::memory_order_release);
		}
	};
	std::shared_ptr<const ContentsRequest> request;
	std::vector<std::unique_ptr<Epoch>> epochs;
	// A whole frame ran no epoch that was not seen before: the host's thread can decide on the copies.
	std::atomic<bool> settled{false};
	// The host thread's. Null until then.
	std::shared_ptr<ContentsBudget> budget;
	// The render thread's.
	enum class Phase : uint8_t { Preparing, Armed, Taken } phase = Phase::Preparing;
	// The render thread is done with it: the host's thread lets go of its recordings.
	std::atomic<bool> closed{false};
	// The worker's files.
	std::atomic<State> building{State::Taking};
	std::shared_ptr<const ContentsRecord> record;
	std::string failure;

	Epoch* Find(uint32_t epoch) noexcept {
		for (auto& each : epochs)
			if (each->epoch == epoch) return each.get();
		return nullptr;
	}
};

// A run of an epoch is about to bind its recording. Render thread.
void NoteContentsRun(uint32_t epoch, uint64_t ticket) noexcept;

}  // namespace org::capture
