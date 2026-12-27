#pragma once

// Graphs built detached from their host, how the host takes them, and how an epoch fails.
// GraphHost keeps its names for these as aliases.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace org {

class GraphHost;
class RenderGraph;
struct FramePlacementPin;
namespace detail {
class HostUploadExtension;
struct LookedUpNames;
}

/**
 * @brief A graph built for one epoch and not attached yet (BuildEpochGraph). Dropping it destroys the graph on the dropping
 * thread. It never ran, so that touches nothing the running graphs use. Drop or attach it before the host is destroyed.
 */
class EpochGraph {
public:
	~EpochGraph();
	EpochGraph(const EpochGraph&) = delete;
	EpochGraph& operator=(const EpochGraph&) = delete;
	uint32_t Epoch() const noexcept { return m_epoch; }
	/** @brief False when the build failed. Error says why, and there is nothing to attach. */
	bool Built() const noexcept { return static_cast<bool>(m_graph); }
	const std::string& Error() const noexcept { return m_error; }
	/** @brief How much memory the device refused the build, at least 1. 0 when it failed for another reason, or not at all. */
	uint64_t RefusedBytes() const noexcept { return m_refusedBytes; }
	/** @brief The build's CPU time, on the thread that built it. */
	double BuildMilliseconds() const noexcept { return m_buildMs; }
	/** @brief The graph, for diagnostics before it is attached (its schedule trace, say). Null when the build failed. */
	RenderGraph* Graph() noexcept { return m_graph.get(); }
private:
	friend class GraphHost;
	EpochGraph() = default;
	uint32_t m_epoch = UINT32_MAX;
	size_t m_index = 0;
	std::unique_ptr<RenderGraph> m_graph;
	detail::HostUploadExtension* m_uploads = nullptr;  // owned by m_graph
	// The host's state the build saw. AttachEpochGraph compares it with the state at the attach.
	uint64_t m_hostConfiguration = 0, m_epochConfiguration = 0, m_requests = 0, m_serial = 0;
	std::shared_ptr<FramePlacementPin> m_placement;  // the frame placement it was built for (FramePlacementSettings::staged)
	std::shared_ptr<const char> m_held;              // the host's count of builds not attached yet
	std::shared_ptr<const detail::LookedUpNames> m_failedLookups;  // a failed build's lookups (GraphHost::RequestRebuildFor)
	std::string m_reason, m_error;
	uint64_t m_refusedBytes = 0;
	double m_buildMs = 0.0;
};

// Why a build was refused at its attach or staging. Counted per reason (AttachStats).
enum class AttachRefusal : uint8_t {
	None,
	NoGraph,             // no graph was given
	UnknownEpoch,        // the epoch is not one of the host's
	Duplicate,           // a set names the epoch twice
	NotStaged,           // no graph is staged for the epoch
	BuildFailed,         // the build failed
	HostConfiguration,   // the host's configuration changed since the build started
	EpochConfiguration,  // the epoch's extensions or external state changed since the build started
	NewerAttached,       // the epoch runs a graph whose build started later
	NewerStaged,         // a graph whose build started later is staged
	BeingSubmitted,      // the call is inside a submission
	SharedSetupFailed,   // the graph's shared setup failed
	PlacementMixed,      // the set's graphs were built for different frame placements
	PlacementStale,      // the frame placement the graph was built for is not the newest adopted one, and the epoch's places changed since
	PlacementIncomplete, // the set brings a frame placement that moves something in an epoch outside the set
	Count
};

// What AttachEpochGraph or AttachStagedEpochGraphs did, and why not.
struct AttachResult {
	bool attached = false;
	std::string reason;  // why it was rejected
	AttachRefusal refusal = AttachRefusal::None;
	uint32_t epoch = UINT32_MAX;  // the epoch refused (a set names its first refused epoch)
};

/** @brief What StageEpochGraph did. */
struct StageResult {
	bool staged = false;      // the host's thread records it for the staged generation from now on
	bool attached = false;    // no staging was needed: it was attached (the epoch had no graph)
	uint64_t generation = 0;  // the build generation it runs at once attached
	std::string reason;       // why it was rejected (neither staged nor attached)
	AttachRefusal refusal = AttachRefusal::None;
};

/** @brief What GraphHost::RecordStagedCopies did. */
struct StagedRecordings {
	uint32_t copies = 0;    // the epoch's kept copies
	uint32_t recorded = 0;  // recorded and kept
	std::string why;        // why the rest were not
	double milliseconds = 0.0;
};

/** @brief An epoch's attached and staged build generations, read together (BuildsOf). 0 means none. */
struct EpochBuilds {
	uint64_t attached = 0;  // the build its graph runs (0 with no graph)
	uint64_t staged = 0;    // the build staged for it (0 with none)
	/** @brief Whether build a_build is one of them. */
	bool Has(uint64_t a_build) const noexcept { return a_build != 0 && (a_build == attached || a_build == staged); }
	bool operator==(const EpochBuilds&) const = default;
};

/** @brief Totals since the host was made: builds attached or staged, staged sets attached, and refusals by reason. */
struct EpochAttachStats {
	uint64_t attached = 0;    // AttachEpochGraph and AttachStagedEpochGraphs, per epoch
	uint64_t staged = 0;      // StageEpochGraph
	uint64_t setsAttached = 0;  // AttachStagedEpochGraphs calls that attached
	std::array<uint64_t, static_cast<size_t>(AttachRefusal::Count)> refusals{};
};

/**
 * @brief One epoch's graph failed to build or to prepare.
 *
 * A failed build keeps the graph the epoch had (keptGraph), which runs as before; with none, the epoch runs nothing. A failed
 * preparation (a pass's Prepare, a bindless view it resolves, its recording) leaves the epoch running nothing. Either way the
 * epoch is not built again until a rebuild is requested (RequestRebuild), and a build that succeeds clears its failure.
 */
struct EpochFailure {
	uint32_t epoch = UINT32_MAX;  // persistent::AllEpochs without epochs
	uint64_t buildGeneration = 0;  // the epoch's build that failed to prepare, or the build kept when a build failed
	bool keptGraph = false;  // a build failed and the epoch still runs its previous graph
	std::string error;
};

/**
 * @brief What ExecuteFrame and SubmitEpoch throw for an epoch that runs nothing (EpochFailed). Nothing was submitted, and the
 * host is fine: the caller skips the epoch, and its owner learns why through PollEpochFailures.
 */
struct EpochFailedError : std::runtime_error {
	EpochFailedError(uint32_t a_epoch, const std::string& a_error)
		: std::runtime_error("epoch " + std::to_string(a_epoch) + "'s graph failed: " + a_error), epoch(a_epoch) {}
	uint32_t epoch = UINT32_MAX;
protected:
	struct Message {};
	EpochFailedError(Message, uint32_t a_epoch, const std::string& a_what) : std::runtime_error(a_what), epoch(a_epoch) {}
};

/**
 * @brief What SubmitEpoch throws for a revision-driven epoch whose published copies are all busy: each holds a run the host has
 * not sealed yet (SealSubmitted) and that is not done, so no copy can be submitted again without waiting for a run that may
 * still be in the host's stream. It needs more runs between two seals than there are copies (Desc::framesInFlight). Nothing was
 * submitted, the epoch has not failed (nothing is reported to PollEpochFailures), and its runs go on after the next seal or once
 * a copy's run completes. The caller skips this run. An EpochFailedError, so a caller that skips a failed epoch skips this too.
 */
struct EpochCopiesBusyError : EpochFailedError {
	EpochCopiesBusyError(uint32_t a_epoch, uint32_t a_copies)
		: EpochFailedError(Message{}, a_epoch, "epoch " + std::to_string(a_epoch) + " ran more than its " + std::to_string(a_copies)
			+ " published copies between two frame boundaries; this run is skipped until the next SealSubmitted"),
		  copies(a_copies) {}
	uint32_t copies = 0;
};

}  // namespace org
