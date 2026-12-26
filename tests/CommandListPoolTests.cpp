// How many lists a command list pool keeps, as its demand rises and falls (CommandListPool, CommandListDemand). The device is a
// stand-in that only counts what is made and freed.

#include "Render/CommandListPool.h"
#include "Render/Runtime/TaskServiceAccess.h"
#include "TestSupport.h"

#include <deque>
#include <vector>

namespace {
using namespace org;

struct Counts {
	size_t lists = 0;       // alive
	size_t allocators = 0;  // alive
	size_t created = 0;     // lists made
	size_t trims = 0;
	bool sharedLists = true;
};
Counts g_counts;

// Runs each task at once, on the thread that submits it.
class InlineTaskService final : public runtime::ITaskService {
	struct Scope final : runtime::ITaskScope {
		void Cancel() noexcept override {}
		void Wait() override {}
		void CancelAndWait() override {}
		bool Idle() const noexcept override { return true; }
	};

public:
	void ParallelFor(std::string_view, size_t itemCount, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < itemCount; ++i) func(i);
	}
	void ParallelForLimited(std::string_view name, size_t itemCount, size_t, std::function<void(size_t)> func) override {
		ParallelFor(name, itemCount, std::move(func));
	}
	std::shared_ptr<runtime::ITaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(); }
	bool Submit(const std::shared_ptr<runtime::ITaskScope>&, runtime::TaskPriority, std::string_view, std::function<void()>&& func) override {
		func();
		return true;
	}
	bool ScheduleAfter(const std::shared_ptr<runtime::ITaskScope>&, std::chrono::steady_clock::duration, runtime::TaskPriority,
		std::string_view, std::function<void()>&&) override {
		return false;
	}
};

rhi::Device MakeDevice() {
	static const rhi::CommandListVTable listTable = [] {
		rhi::CommandListVTable table{};
		table.end = [](rhi::CommandList*) noexcept {};
		table.recycle = [](rhi::CommandList*, const rhi::CommandAllocator&) noexcept {};
		table.setName = [](rhi::CommandList*, const char*) noexcept {};
		table.abi_version = rhi::RHI_CL_ABI_MIN;
		return table;
	}();
	static rhi::CommandAllocatorVTable allocatorTable;
	allocatorTable.reset = [](rhi::CommandAllocator*) noexcept {};
	allocatorTable.trim = [](rhi::CommandAllocator*) noexcept { ++g_counts.trims; };
	allocatorTable.sharedLists = g_counts.sharedLists;
	allocatorTable.abi_version = 2;
	static const rhi::DeviceVTable deviceTable = [] {
		rhi::DeviceVTable table{};
		table.createCommandAllocator = [](rhi::Device* device, rhi::QueueKind, rhi::CommandAllocatorPtr& out) noexcept {
			rhi::CommandAllocator allocator;
			allocator.impl = &g_counts;
			allocator.vt = &allocatorTable;
			++g_counts.allocators;
			out = rhi::MakeCommandAllocatorPtr(device, allocator);
			return rhi::Result::Ok;
		};
		table.createCommandList = [](rhi::Device* device, rhi::QueueKind, rhi::CommandAllocator, rhi::CommandListPtr& out) noexcept {
			rhi::CommandList list{rhi::CommandListHandle{1, 1}};
			list.impl = &g_counts;
			list.vt = &listTable;
			++g_counts.lists;
			++g_counts.created;
			out = rhi::MakeCommandListPtr(device, list);
			return rhi::Result::Ok;
		};
		table.destroyCommandAllocator = [](rhi::DeviceDeletionContext*, rhi::CommandAllocator*) noexcept { --g_counts.allocators; };
		table.destroyCommandList = [](rhi::DeviceDeletionContext*, rhi::CommandList*) noexcept { --g_counts.lists; };
		return table;
	}();
	return rhi::Device(&g_counts, &deviceTable);
}

// Generations of lists, each one recorded and submitted while the one before it is still on the GPU.
struct Frames {
	static constexpr uint64_t kInFlight = 2;  // the present one included

	explicit Frames(CommandListPool& a_pool) : pool(a_pool) {}
	void Run(size_t lists) {
		++frame;
		const uint64_t completed = frame > kInFlight ? frame - kInFlight : 0;
		auto pairs = pool.AcquireBatch(lists, completed);
		for (auto& pair : pairs) {
			pool.Begin(pair);
			pair.EndRecording();
		}
		for (auto& pair : pairs) pool.Recycle(std::move(pair), frame);
	}
	CommandListPool& pool;
	uint64_t frame = 0;
};

int TestPeakIsLetGo(bool sharedLists) {
	g_counts = {};
	g_counts.sharedLists = sharedLists;
	auto device = MakeDevice();
	{
		CommandListPool pool(device, rhi::QueueKind::Graphics);
		Frames frames(pool);
		for (int i = 0; i < 4; ++i) frames.Run(100);
		const auto peak = g_counts;
		CHECK(peak.lists >= 200);
		// Too little work has finished to tell a busy moment from the usual demand.
		frames.Run(10);
		CHECK(g_counts.lists == peak.lists);
		// Two rounds end, each once 16 times the owned lists came back.
		for (size_t i = 0; i < 2 * 16 * peak.lists / 10 + 16; ++i) frames.Run(10);
		CHECK(g_counts.lists <= 40);
		CHECK(pool.GetDiagnostics().totalOwnedCount == g_counts.lists);
		if (sharedLists) CHECK(g_counts.trims > peak.trims);
		else CHECK(g_counts.allocators < peak.allocators / 2);
		// The same demand goes on: nothing is freed only to be made again.
		const size_t created = g_counts.created;
		for (int i = 0; i < 2000; ++i) frames.Run(10);
		CHECK(g_counts.created == created);
	}
	CHECK(g_counts.lists == 0 && g_counts.allocators == 0);
	return 0;
}

int TestReturningPeakCostsLittle() {
	g_counts = {};
	auto device = MakeDevice();
	CommandListPool pool(device, rhi::QueueKind::Graphics);
	Frames frames(pool);
	size_t used = 0;
	for (int i = 0; i < 20000; ++i) {
		const size_t lists = i % 1000 == 0 ? 100 : 10;
		frames.Run(lists);
		used += lists;
	}
	CHECK(g_counts.created * CommandListDemand::kUsesPerRound <= used + 200 * CommandListDemand::kUsesPerRound);
	return 0;
}

int TestHeldListsStayOwned() {
	g_counts = {};
	auto device = MakeDevice();
	CommandListPool pool(device, rhi::QueueKind::Graphics);
	auto kept = pool.AcquireBatch(50, 0, CommandListLifetime::Kept);
	Frames frames(pool);
	for (int i = 0; i < 2000; ++i) frames.Run(10);
	const auto diagnostics = pool.GetDiagnostics();
	CHECK(diagnostics.checkedOutCount == 50);
	CHECK(diagnostics.totalOwnedCount >= 70 && diagnostics.totalOwnedCount <= 90);
	for (auto& pair : kept) pool.RecycleForNextRequest(std::move(pair));
	for (int i = 0; i < 2000; ++i) frames.Run(10);
	CHECK(pool.GetDiagnostics().totalOwnedCount <= 40);
	return 0;
}
}  // namespace

int main() {
	runtime::SetDefaultTaskService(std::make_shared<InlineTaskService>());
	if (const int line = TestPeakIsLetGo(true)) return line;
	if (const int line = TestPeakIsLetGo(false)) return line;
	if (const int line = TestReturningPeakCostsLittle()) return line;
	if (const int line = TestHeldListsStayOwned()) return line;
	std::puts("command list pool: ok");
	return 0;
}
