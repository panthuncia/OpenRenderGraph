#include "LateRecorder.h"
#include "Render/RenderGraph/RecordFrameStats.h"
#include "Render/Runtime/LateRecordingThread.h"

#include <BasicTelemetry/Telemetry.h>
#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <mutex>
#include <set>
#include <string>

namespace org {

void JoinLateRecording(LateRecordingJob& a_job) noexcept {
	if (a_job.Done()) return;
	BT_ZONE_SCOPE("ORG.LateRecord.JoinWait");
	const auto start = std::chrono::steady_clock::now();
	// The waiter needs the result now. A job no worker has claimed yet is recorded here rather than waited for: the waiter may
	// be the only thread left that can (every worker busy, or the committing thread blocked on this one).
	if (a_job.TryClaim()) {
		basic_telemetry::AddCounter("ORG.LateRecord.ByWaiter");
		// Off the committing thread, as a worker's recording.
		runtime::LateRecordingWorkerScope worker;
		diagnostics::RecordFrameStats::ThreadScope kind(diagnostics::RecordThread::ByWaiter);
		a_job.RunClaimed();
	}
	a_job.Wait();
	basic_telemetry::AddCounter("ORG.LateRecord.JoinWaits");
	basic_telemetry::AddCounter("ORG.LateRecord.JoinWaitUs",
		std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
}

namespace {
std::atomic<LateRecordingFallbackHandler> g_fallbackHandler{nullptr};
}

void SetLateRecordingStrict(LateRecordingFallbackHandler a_handler) noexcept { g_fallbackHandler.store(a_handler, std::memory_order_release); }

void NoteLateRecordingFallback(std::string_view a_what) noexcept {
	basic_telemetry::AddCounter("ORG.LateRecord.Fallbacks");
	if (auto* handler = g_fallbackHandler.load(std::memory_order_acquire)) {
		spdlog::critical("ORG: {}; strict late recording stops here", a_what);
		spdlog::default_logger()->flush();
		handler(a_what);
		return;
	}
	try {
		static std::mutex mutex;
		static std::set<std::string, std::less<>> logged;
		std::scoped_lock lock(mutex);
		if (logged.size() < 64 && logged.emplace(a_what).second) spdlog::error("ORG: {}", a_what);
	} catch (...) {
	}
}

namespace runtime {

void NoteOnLateRecordingWorker(const char* a_what) noexcept {
	basic_telemetry::AddCounter("ORG.LateRecord.WrongThread");
	try {
		static std::mutex mutex;
		static std::set<const char*> logged;
		std::scoped_lock lock(mutex);
		if (logged.insert(a_what).second)
			spdlog::error("ORG: {} on a late recording worker; it belongs to the thread that committed the run", a_what);
	} catch (...) {
	}
}

} // namespace runtime
} // namespace org

namespace org {

LateRecorder::LateRecorder(std::shared_ptr<runtime::ITaskService> a_tasks) : m_tasks(std::move(a_tasks)) {
	if (m_tasks) m_scope = m_tasks->CreateScope("ORG late recording");
}

LateRecorder::~LateRecorder() {
	Join();
	if (m_scope) m_scope->Wait();
}

void LateRecorder::SetConcurrency(uint32_t a_runners) noexcept {
	std::scoped_lock lock(m_mutex);
	m_concurrency = a_runners ? a_runners : 1;
}

bool LateRecorder::Post(std::shared_ptr<LateRecordingJob> a_job) {
	BT_ZONE_SCOPE("ORG.LateRecord.Post");
	bool start = false;
	{
		std::scoped_lock lock(m_mutex);
		std::erase_if(m_posted, [](const auto& job) { return job->Done(); });
		m_posted.push_back(a_job);
		m_queue.push_back(std::move(a_job));
		m_anyQueued.store(true, std::memory_order_release);
		if (m_runners < m_concurrency) {
			++m_runners;
			start = true;
		}
	}
	if (!start) return true;
	const bool submitted = m_tasks && m_scope
		&& m_tasks->Submit(m_scope, runtime::TaskPriority::FrameCritical, "ORG late recording", [this] { RunRunner(); });
	if (submitted) return true;
	std::scoped_lock lock(m_mutex);
	--m_runners;
	// Without a runner the job stays queued: the caller's Help, a Join or the submission's wait records it.
	return m_runners > 0;
}

std::shared_ptr<LateRecordingJob> LateRecorder::Pop() noexcept {
	std::scoped_lock lock(m_mutex);
	if (m_queue.empty()) {
		m_anyQueued.store(false, std::memory_order_relaxed);
		return nullptr;
	}
	auto job = std::move(m_queue.front());
	m_queue.pop_front();
	if (m_queue.empty()) m_anyQueued.store(false, std::memory_order_relaxed);
	return job;
}

void LateRecorder::RunRunner() noexcept {
	runtime::LateRecordingWorkerScope worker;
	diagnostics::RecordFrameStats::ThreadScope kind(diagnostics::RecordThread::Worker);
	for (;;) {
		std::shared_ptr<LateRecordingJob> job;
		{
			std::scoped_lock lock(m_mutex);
			if (m_queue.empty()) {
				// The runner ends under the lock, so a Post that sees it gone starts another.
				--m_runners;
				m_anyQueued.store(false, std::memory_order_relaxed);
				return;
			}
			job = std::move(m_queue.front());
			m_queue.pop_front();
		}
		if (job->TryClaim()) job->RunClaimed();
	}
}

uint32_t LateRecorder::Help() noexcept {
	if (!m_anyQueued.load(std::memory_order_acquire)) return 0;
	BT_ZONE_SCOPE("ORG.LateRecord.Help");
	diagnostics::RecordFrameStats::ThreadScope kind(diagnostics::RecordThread::Helped);
	uint32_t ran = 0;
	while (auto job = Pop()) {
		if (!job->TryClaim()) continue;
		job->RunClaimed();
		++ran;
	}
	if (ran) basic_telemetry::AddCounter("ORG.LateRecord.ByRenderHelp", ran);
	return ran;
}

void LateRecorder::Join() noexcept {
	Help();
	std::vector<std::shared_ptr<LateRecordingJob>> posted;
	{
		std::scoped_lock lock(m_mutex);
		std::erase_if(m_posted, [](const auto& job) { return job->Done(); });
		if (m_posted.empty()) return;
		posted = m_posted;
	}
	BT_ZONE_SCOPE("ORG.LateRecord.FrameJoinWait");
	const auto start = std::chrono::steady_clock::now();
	// A job a runner popped but has not claimed yet is claimed here or by the runner, whichever comes first.
	diagnostics::RecordFrameStats::ThreadScope kind(diagnostics::RecordThread::Helped);
	for (const auto& job : posted) {
		if (job->TryClaim()) job->RunClaimed();
		else job->Wait();
	}
	basic_telemetry::AddCounter("ORG.LateRecord.FrameJoinWaitUs",
		std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
	std::scoped_lock lock(m_mutex);
	std::erase_if(m_posted, [](const auto& job) { return job->Done(); });
}

} // namespace org
