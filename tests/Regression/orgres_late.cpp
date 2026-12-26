// Review test (area orgres), CPU only. Finding orgres-F6: a LateRecorder can be destroyed while the thread that opened a job's last gate is
// still inside its Queue. LateRecordingJob::OpenGate marks the job ready before it calls the recorder, so Join, which only waits for
// ready and done, records the job itself and returns.
// The task service here holds that thread inside Submit, which Queue calls, so the order is always the same. It answers true, after which
// Queue does not touch the recorder: the test shows the early return without using freed memory.
// Expected value: an object's destructor returns only once no other thread runs its member functions (LateRecorder.h: "Join waits until
// every posted job is done, so no job outlives the committing thread's ownership of the host").
// Returns 0: passed, 1: the bug, 2: a control failed.

#include "Host/LateRecorder.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using namespace org::runtime;

struct Scope final : ITaskScope {
	void Cancel() noexcept override {}
	void Wait() override {}
	void CancelAndWait() override {}
	bool Idle() const noexcept override { return true; }
};

// Runs a task inside Submit, or holds the submitting thread there until released and drops the task.
struct Service final : ITaskService {
	bool hold = false;
	std::atomic<bool> inside{ false }, release{ false }, left{ false };

	void ParallelFor(std::string_view, size_t count, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	void ParallelForLimited(std::string_view name, size_t count, size_t, std::function<void(size_t)> func) override {
		ParallelFor(name, count, std::move(func));
	}
	std::shared_ptr<ITaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(); }
	bool Submit(const std::shared_ptr<ITaskScope>&, TaskPriority, std::string_view, std::function<void()>&& func) override {
		if (!hold) {
			func();
			return true;
		}
		inside.store(true);
		while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		left.store(true);
		return true;
	}
	bool ScheduleAfter(const std::shared_ptr<ITaskScope>&, std::chrono::steady_clock::duration, TaskPriority, std::string_view,
		std::function<void()>&&) override {
		return false;
	}
};

struct Job final : org::LateRecordingJob {
	std::atomic<uint32_t> recorded{ 0 };
	void Record() noexcept override { recorded.fetch_add(1); }
};

bool WaitFor(const std::atomic<bool>& flag, std::chrono::milliseconds most) {
	const auto end = std::chrono::steady_clock::now() + most;
	while (!flag.load() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	return flag.load();
}
} // namespace

int main() {
	{
		const auto service = std::make_shared<Service>();
		const auto job = std::make_shared<Job>();
		job->AddGate();
		{
			org::LateRecorder recorder(service);
			recorder.Post(job);
			std::thread opener([&] { job->OpenGate(); });
			opener.join();
		}
		if (job->recorded.load() != 1 || !job->Done()) {
			std::printf("CONTROL FAILED: a job whose gate opened before the recorder's end was recorded %u times\n", job->recorded.load());
			return 2;
		}
	}
	std::puts("CONTROL ok");

	const auto service = std::make_shared<Service>();
	service->hold = true;
	const auto job = std::make_shared<Job>();
	job->AddGate();
	auto recorder = std::make_unique<org::LateRecorder>(service);
	recorder->Post(job);
	std::thread opener([&] { job->OpenGate(); });
	if (!WaitFor(service->inside, std::chrono::seconds(10))) {
		std::puts("SETUP FAILED: the opened job was not submitted");
		std::fflush(nullptr);
		std::_Exit(2);
	}
	std::atomic<bool> destroyed{ false };
	std::thread owner([&] {
		recorder.reset();
		destroyed.store(true);
	});
	const bool early = WaitFor(destroyed, std::chrono::seconds(1)) && !service->left.load();
	service->release.store(true);
	owner.join();
	opener.join();
	if (early) {
		std::puts("BUG orgres-F6: expected ~LateRecorder to wait for the thread inside LateRecorder::Queue, got a return while it was still there");
		return 1;
	}
	std::puts("PASS orgres-F6");
	return 0;
}
