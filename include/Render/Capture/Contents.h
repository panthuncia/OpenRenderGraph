#pragma once

// Copies of what an epoch's passes write, taken in one run of it (OpenRenderGraph/Capture.h, ContentsRequest).
//
// The host's thread records the epoch once more for the revision its runs submit: the same graph, versions and memory, with copies
// between each pass's commands and the barriers after it. This second recording is submitted in the place of the first for one run. The
// first one stays as it is. So nothing is built for it, and nothing is recorded again after it.

#include <atomic>
#include <cstdint>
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
		uint32_t width = 0, height = 0;  // of the mip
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
		rhi::CopyableFootprint footprint{};
		uint64_t sourceBytes = 0;  // a buffer's whole size
		uint64_t offset = 0, bytes = 0;  // in the list's readback buffer

		uint32_t GroupsX() const noexcept { return (gridWidth + 7) / 8; }
		uint32_t GroupsY() const noexcept { return (gridHeight + 7) / 8; }
		// The reduce shader's words: a record per group, then the grid's cells.
		static constexpr uint32_t kGroupWords = 12, kCellWords = 2;
		uint32_t GroupsWords() const noexcept { return GroupsX() * GroupsY() * kGroupWords; }
	};
	struct Left {
		std::string name, why;
	};
	struct Pass {
		std::string name;
		std::vector<Copy> copies;
		std::vector<Left> left;
		std::atomic<uint8_t> state{0};  // kRan, kSkipped

		Pass() = default;
		Pass(Pass&& other) noexcept : name(std::move(other.name)), copies(std::move(other.copies)), left(std::move(other.left)) {}
	};
	static constexpr uint8_t kRan = 1, kSkipped = 2;

	// Records the copies of the list's pass, whose commands were just recorded. The list's log does not get them.
	void Record(rhi::CommandList& commands, uint32_t pass) const;
	// The pass skips the run: it takes no copies.
	void Skip(uint32_t pass) const;

	uint32_t batch = 0;
	mutable std::vector<Pass> passes;
	std::shared_ptr<Buffer> scratch;  // the reduce shader writes it; each dispatch's words are copied to host at once
	std::shared_ptr<Buffer> host;
	uint64_t scratchBytes = 0, hostBytes = 0;
	ReduceProgram reduce, reduceInteger;
};

// One recording with copies.
class ContentsRun {
public:
	// claimed: the epoch's, shared by every recording with copies made for the request.
	ContentsRun(std::shared_ptr<const ContentsRequest> request, std::shared_ptr<std::atomic<bool>> claimed, std::weak_ptr<const PersistentRecording> of)
		: m_request(std::move(request)), m_claimed(std::move(claimed)), m_of(std::move(of)) {}

	// The copies of a batch's list, or null when its passes write nothing. Throws when they cannot be made. queue: the list's.
	std::shared_ptr<const ContentsList> Plan(const compiler::RenderFrameSnapshot& frame, std::span<const persistent::FrameRebinding> rebindings,
		uint32_t batch, rhi::QueueKind queue, rhi::Device device, runtime::IDescriptorService& descriptors);

	// Whether it was made for this recording.
	bool For(const std::shared_ptr<const PersistentRecording>& recording) const noexcept { return recording && m_of.lock() == recording; }
	// The first run of the epoch to ask takes its copies. False for any other.
	bool Claim() const noexcept { return !m_claimed->exchange(true, std::memory_order_acq_rel); }

	const std::function<void(bool)>& Around() const noexcept { return m_request->around; }

	// Compares the commands of the lists recorded ahead with those of the recording it stands in for (their logs).
	void CompareCommands(const PersistentRecording& first, const PersistentRecording& copies);

	std::vector<std::shared_ptr<const ContentsList>> lists;
	uint32_t resources = 0, aliased = 0;  // the backings compared with the first recording's
	// CompareCommands: lists compared, those with other commands, and the words that differ in the rest (indices of descriptors made anew).
	uint32_t comparedLists = 0, otherCommands = 0, comparedWords = 0, otherWords = 0;
	// Batches without two whole logs to compare: a late batch's list, or a log cut at its limit.
	std::vector<uint32_t> uncompared;
	double milliseconds = 0.0;  // the host thread's time to record it

private:
	const std::shared_ptr<const ContentsRequest> m_request;
	const std::shared_ptr<std::atomic<bool>> m_claimed;
	const std::weak_ptr<const PersistentRecording> m_of;
	uint64_t m_fullBytes = 0, m_reducedBytes = 0;
};

// One request, shared by the host's render thread (Begin, Poll), its own thread (the recordings) and a worker (the files).
struct ContentsSession {
	struct Epoch {
		enum class State : uint8_t { Waiting, Submitted, Failed };
		uint32_t epoch = 0;
		std::shared_ptr<std::atomic<bool>> claimed = std::make_shared<std::atomic<bool>>(false);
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

}  // namespace org::capture
