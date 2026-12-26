#pragma once

#include "Render/RenderGraph/LateRecording.h"
#include "Render/Runtime/ITaskService.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace org {

// Records inline late batches off the committing thread: a queue of ready jobs (LateRecordingJob) that up to a few runner tasks
// on the task service take, in order, at frame-critical priority. A posted job joins the queue once it is ready, so a runner never
// waits on a job's inputs (the frame-critical work that makes them may need the very lanes the runners hold). Queueing wakes a
// runner only while fewer than the concurrency run, so a frame's jobs cost about one task each runner. A thread may run queued
// jobs itself (Help), and Join waits until every posted job is done, so no job outlives the committing thread's ownership of the
// host.
class LateRecorder {
public:
	explicit LateRecorder(std::shared_ptr<runtime::ITaskService> a_tasks);
	// Joins, then waits for the threads still queueing a job they made ready, and for the runners.
	~LateRecorder();
	LateRecorder(const LateRecorder&) = delete;
	LateRecorder& operator=(const LateRecorder&) = delete;

	// How many runners may record at once (at least 1).
	void SetConcurrency(uint32_t a_runners) noexcept;
	// Arms a job whose gates are added: it is queued once ready. A job no runner could be started for stays queued, and the
	// thread that needs it records it (JoinLateRecording).
	void Post(std::shared_ptr<LateRecordingJob> a_job);
	// Runs queued jobs on this thread until none is queued. Returns how many it ran.
	uint32_t Help() noexcept;
	// Help, then waits for every job posted so far.
	void Join() noexcept;

private:
	void Queue(std::shared_ptr<LateRecordingJob> a_job) noexcept;
	void RunRunner() noexcept;
	std::shared_ptr<LateRecordingJob> Pop() noexcept;

	std::shared_ptr<runtime::ITaskService> m_tasks;
	std::shared_ptr<runtime::ITaskScope> m_scope;
	std::mutex m_mutex;
	std::deque<std::shared_ptr<LateRecordingJob>> m_queue;  // ready, not yet taken by a runner or a helper
	std::vector<std::shared_ptr<LateRecordingJob>> m_posted;  // every posted job not yet seen done, for Join
	// Posted jobs whose arming callback is not gone yet. The callback uses this recorder after the job reads as ready, so Join
	// does not cover it. Shared: the last one is counted down after the destructor may have returned.
	std::shared_ptr<std::atomic<uint32_t>> m_queueing = std::make_shared<std::atomic<uint32_t>>(0u);
	uint32_t m_runners = 0;
	uint32_t m_concurrency = 1;
	std::atomic<bool> m_anyQueued{false};
};

} // namespace org
