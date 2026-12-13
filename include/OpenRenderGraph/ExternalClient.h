#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <rhi.h>

#include "Render/ResourceRequirements.h"

namespace org::persistent { class GraphProgram; class SynchronousAdmission; }
namespace org::compiler { class CompileWorkspace; struct ExecutionTimelinePoint; }
namespace org::relocation { class KeeperListing; }

namespace org {

class Runtime;
class Resource;
class CommandListPool;
struct BackingVersion;

// Submits GPU work that is recorded outside any graph, such as uploads, readbacks and streaming copies.
// See docs/job-graphs.md, "External clients".
//
// Each submission lists the resources it uses. The client then:
// - finds who used each resource last, and adds the barriers and queue waits needed to continue from there,
// - records the new state of each resource, so the next graph or client starts from it.
//
// Work runs in the order it is submitted, across all graphs and clients on the runtime. So if a client reads
// something a graph writes, submit it after that graph's execution.
//
// Any thread may call it. Submissions are serialized.
class ExternalClient {
public:
	// Thrown by Record and Submit, with nothing recorded, when a commit is moving one of the resources at that moment. Only on a thread
	// other than the one that runs the commits. Try again later: the move is short.
	struct ResourceMoving : std::runtime_error {
		using std::runtime_error::runtime_error;
	};
	struct Queue {
		rhi::Queue queue;
		rhi::QueueKind kind = rhi::QueueKind::Graphics;
	};
	struct Desc {
		std::shared_ptr<Runtime> runtime;
		// One entry per queue slot. Use the same slot numbers as the graphs on this runtime (QueueRegistry order:
		// graphics, compute, copy, then queues made with CreateQueue). Handoffs between a graph and the client
		// match queues by slot number.
		std::vector<Queue> queues;
		std::string name = "ExternalClient";
		// How many submissions can be in flight. When it is reached, Submit waits for the oldest one to finish.
		size_t capacity = 64;
		// Start each submission with a full memory barrier. Set this when the queue is shared with another API whose
		// earlier work the ledgers don't know about.
		bool entryFullBarrier = false;
	};
	struct Access {
		Resource* resource = nullptr;
		RangeSpec range{};
		ResourceState state{};
		// The access ledger counts it as a write whatever the state says: the submission waits for every earlier reader and
		// writer on every queue, and every later access on any queue waits for it. A relocation copy reads its source this way,
		// so no other queue overlaps it.
		bool exclusive = false;
	};
	// The timeline value a submission signals when it finishes. Wait on it or poll it.
	struct Signal {
		rhi::Timeline timeline;
		uint64_t value = 0;
	};

	explicit ExternalClient(Desc desc);
	ExternalClient(const ExternalClient&) = delete;
	ExternalClient& operator=(const ExternalClient&) = delete;
	// Waits for all submissions to finish.
	~ExternalClient();

	// Submits work on queue slot `slot`.
	// `accesses` lists every resource the work uses, with its range and state. Each resource must already have a backing.
	// `record` records the work. It runs on the calling thread before the barriers are computed, so it must not depend on
	// the state a resource is in beforehand. The barriers are recorded into a separate list that runs first.
	// Throws if the submission fails. Nothing is recorded in the ledgers in that case.
	// `signals` are extra timeline points the submission signals when it finishes.
	// `keepAlive` is held until the submission finishes (for example the staging memory its commands read).
	// `waits` are extra timeline points on this queue's device that the submission waits for before it runs.
	// `cachePublication`: keep what was built from these accesses for a later submission with the same ones. The cache holds
	// the backings it names. A one-off submission whose backings should go once its GPU work is done
	// passes false.
	Signal Submit(uint32_t slot, std::span<const Access> accesses, const std::function<void(rhi::CommandList&)>& record,
		std::span<const rhi::TimelinePoint> signals = {}, std::shared_ptr<const void> keepAlive = {},
		std::span<const rhi::TimelinePoint> waits = {}, bool cachePublication = true);

	// Submits work that takes every resource it lists whole and exclusively (Access::exclusive), and leaves them all in Common. The
	// barriers and waits come straight from the runtime's ledgers, cell by cell, and no publication is built: its cost is per
	// resource. For the relocation batch, whose resources are new ones every time.
	// Each access's state is the one `record` finds the resource in. `record` ends with a full memory barrier, and takes every texture
	// from there to Common. Before `record` runs, buffers get one full memory barrier between them, and each texture its own.
	// List each resource once, with the whole range. Throws, with nothing submitted or recorded, for an aliased, externally immutable
	// or multi-device resource.
	// The resources and their current backings are held until the submission finishes. keepAlive and waits: as for Submit.
	Signal SubmitExclusive(uint32_t slot, std::span<const Access> accesses, const std::function<void(rhi::CommandList&)>& record,
		std::shared_ptr<const void> keepAlive = {}, std::span<const rhi::TimelinePoint> waits = {});

	// The same in two steps, for a caller that chooses the resources on one thread and submits on another. Take reads all that the
	// submission needs of the resources' current backings, so the submission doesn't touch the resources. It takes no lock of a client.
	struct Exclusive;
	static std::shared_ptr<Exclusive> Take(std::span<const Access> accesses);
	// The backing taken for access `index`. Null for a resource that makes no versions.
	static const std::shared_ptr<const BackingVersion>& TakenVersion(const Exclusive& taken, size_t index);
	// Leaves access `index` out of the submission. `record` must not use it.
	static void LeaveOut(Exclusive& taken, size_t index) noexcept;
	// Holds nothing but keepAlive: the caller keeps the backings until the GPU is done with them.
	Signal SubmitExclusive(uint32_t slot, const Exclusive& taken, const std::function<void(rhi::CommandList&)>& record,
		std::shared_ptr<const void> keepAlive = {}, std::span<const rhi::TimelinePoint> waits = {});

	// Work recorded by Record and not yet submitted. Dropping it unsubmitted drops its commands.
	struct Recorded;
	// Submit in two steps, for a caller that records on one thread and submits on another. Record runs `record` now, as Submit
	// does, and takes what the submission needs. SubmitRecorded admits and submits it later, in its place among the runtime's
	// submissions then. The accesses' backings are the ones current at Record. The resources stay where they are from Record until
	// SubmitRecorded, or until the work is dropped. Takes the same arguments as Submit.
	std::shared_ptr<Recorded> Record(uint32_t slot, std::span<const Access> accesses, const std::function<void(rhi::CommandList&)>& record,
		std::span<const rhi::TimelinePoint> signals = {}, std::shared_ptr<const void> keepAlive = {},
		std::span<const rhi::TimelinePoint> waits = {}, bool cachePublication = true);
	// Throws if the submission fails, as Submit does.
	Signal SubmitRecorded(std::shared_ptr<Recorded> recorded);

	// The exclusive-access check (relocation's overlap check, ORG_RELOCATION_OVERLAP_CHECK). While it is on, a submission with
	// exclusive accesses checks, holding the sequencer, that its waits cover every earlier access the access ledger holds of each
	// such backing on another queue. A miss is logged as an error and counted. Any thread.
	static void SetExclusiveCheck(bool on) noexcept;
	// Misses the check found since the process started. Any thread.
	static uint64_t ExclusiveCheckMisses() noexcept;

	// Frees what finished submissions held. Submit also does this.
	void Retire();
	// Stops the background work of its command-list pools. Call it before the task service shuts down.
	void ShutdownTaskWorkers();

private:
	struct SlotState;
	struct PublicationCache;
	void RetireLocked();
	SlotState& Slot(uint32_t slot);
	// Submits a list of a texture's releases on `queue` with a signal of its own, which is added to `waits`.
	void SubmitReleaseLocked(uint32_t queue, std::span<const rhi::TextureBarrier> textures, std::vector<compiler::ExecutionTimelinePoint>& waits);
	// The points a submission on `slot` gives its queue to wait for: those on another device relayed, those on its own timeline left out.
	std::vector<rhi::TimelinePoint> WaitPointsLocked(SlotState& slot, const std::vector<compiler::ExecutionTimelinePoint>& waits);
	// The exclusive-access check (SetExclusiveCheck). Caller holds the sequencer.
	void CheckExclusiveLocked(uint32_t slot, const std::vector<std::pair<rhi::ResourceHandle, std::string>>& exclusive,
		const std::vector<compiler::ExecutionTimelinePoint>& waits);

	Desc m_desc;
	std::mutex m_mutex;
	std::unique_ptr<persistent::GraphProgram> m_empty;
	std::unique_ptr<persistent::SynchronousAdmission> m_admission;
	std::unique_ptr<compiler::CompileWorkspace> m_workspace;
	std::vector<std::unique_ptr<SlotState>> m_slots;
	std::unique_ptr<PublicationCache> m_publications;
	struct InFlight {
		uint32_t slot = 0;
		uint64_t value = 0;
	};
	std::deque<InFlight> m_inFlight;
	std::unique_ptr<relocation::KeeperListing> m_kept;  // for block reports: the publications above
};

} // namespace org
