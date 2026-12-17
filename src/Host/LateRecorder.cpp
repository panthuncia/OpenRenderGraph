#include "Render/RenderGraph/LateRecording.h"
#include "Render/Runtime/LateRecordingThread.h"

#include <BasicTelemetry/Telemetry.h>
#include <BasicTelemetry/Tracy.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <mutex>
#include <set>
#include <thread>

namespace org {

void JoinLateRecording(LateRecordingJob& a_job) noexcept {
	if (a_job.Done()) return;
	BT_ZONE_SCOPE("ORG.LateRecord.JoinWait");
	const auto start = std::chrono::steady_clock::now();
	// A queued job normally has a worker on its way. One that nobody claims soon is recorded here: the waiter may be the only
	// thread left that can (every worker busy, or the committing thread blocked on this one).
	constexpr auto kClaimWait = std::chrono::milliseconds(1);
	while (a_job.Queued()) {
		if (std::chrono::steady_clock::now() - start >= kClaimWait) {
			if (a_job.TryClaim()) {
				basic_telemetry::AddCounter("ORG.LateRecord.ByWaiter");
				a_job.RunClaimed();
			}
			break;
		}
		std::this_thread::yield();
	}
	a_job.Wait();
	basic_telemetry::AddCounter("ORG.LateRecord.JoinWaits");
	basic_telemetry::AddCounter("ORG.LateRecord.JoinWaitUs",
		std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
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
