// Two uploads into the same bytes of a buffer, queued on the copy-queue uploader one after the other. Copies in one command list have no
// order without a barrier, and a batch records none between its copies, so the two must be in different batches for the later one to win.
// Uploads into other bytes of the same buffer keep sharing a batch. WARP. The submitter is held by a wait while the uploads are queued, so
// they are there together when it collects its next batch. A ticket's timeline value tells its batch.
// Returns 0: passed, 1: the bug, 2: a control or the setup failed, 77: no WARP adapter.

#include <Render/Runtime/CopyQueueUploadService.h>
#include <Render/Runtime/RuntimeDevice.h>
#include <Resources/ExternalBufferResource.h>

#include <rhi.h>
#include <rhi_helpers.h>

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define SETUP(condition) do { if (!(condition)) { std::printf("SETUP FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); return 2; } } while (false)

constexpr size_t kPart = 4096;

int Run(rhi::Device device) {
	org::runtime::InitializeRuntimeDevice(device);
	auto graphics = device.GetQueue(rhi::QueueKind::Graphics);
	const auto copy = device.GetQueue(rhi::QueueKind::Copy);
	SETUP(graphics && copy);
	auto desc = rhi::helpers::ResourceDesc::Buffer(rhi::ContentLifetime::Transient, kPart * 8, rhi::HeapType::DeviceLocal, {}, "ReviewOverlapTarget");
	desc.queueSharing = rhi::QueueSharing::Concurrent;
	rhi::ResourcePtr resource;
	SETUP(!rhi::Failed(device.CreateCommittedResource(desc, resource)) && resource);
	org::ExternalBufferResource::ViewRequirements views{};
	const auto destination = org::ExternalBufferResource::CreateShared(std::move(resource), kPart * 8, views);
	SETUP(destination);
	const auto held = std::make_shared<rhi::TimelinePtr>();
	SETUP(!rhi::Failed(device.CreateTimeline(*held, 0, "ReviewHold")) && *held);

	org::runtime::CopyQueueUploadService service;
	service.Initialize(device, copy);
	SETUP(service.Initialized());
	const org::WorkerOwnedDestination target{ destination, org::WorkerOwnedDestination::Ownership::PooledBackingLease };
	const std::vector<uint8_t> bytes(kPart, uint8_t{ 0x5A });
	const auto upload = [&](size_t offset, size_t size) {
		const org::StreamingUploadSegment segment{ bytes.data(), size };
		return service.QueueBufferUpload({ &segment, 1 }, size, target, offset);
	};
	const auto uploadRanges = [&](size_t first, size_t second) {
		const org::StreamingUploadRange ranges[] = { { bytes.data(), 256, first }, { bytes.data(), 256, second } };
		return service.QueueBufferUploadRanges(ranges, target);
	};

	const std::pair<std::shared_ptr<rhi::TimelinePtr>, uint64_t> wait{ held, 1 };
	SETUP(service.QueueWait({ &wait, 1 }));
	// Taken from the intake: the submitter is in the wait, or about to be.
	for (const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5); service.GetStats().queuedCopies != 0;) {
		SETUP(std::chrono::steady_clock::now() < deadline);
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	const auto first = upload(0, kPart);
	const auto beside = upload(kPart, kPart);           // touches the first, overlaps nothing
	const auto again = upload(kPart / 2, 256);          // inside the first
	const auto apart = uploadRanges(kPart * 4, kPart * 6);
	const auto between = uploadRanges(kPart * 5, kPart * 7);  // between the ranges before it
	const auto rangeAgain = uploadRanges(kPart * 3, kPart * 6 + 128);  // its second range overlaps
	SETUP(first && beside && again && apart && between && rangeAgain);
	SETUP(!rhi::Failed(graphics.Signal({ (*held)->GetHandle(), 1 })));
	SETUP(service.WaitIdle(8000));

	const auto batch = [](const auto& ticket) { return ticket->timelineValue; };
	if (!batch(first) || batch(first) != batch(beside) || batch(apart) != batch(between)) {
		std::printf("CONTROL FAILED: disjoint uploads queued together are in batches %llu, %llu and %llu, %llu\n",
			static_cast<unsigned long long>(batch(first)), static_cast<unsigned long long>(batch(beside)),
			static_cast<unsigned long long>(batch(apart)), static_cast<unsigned long long>(batch(between)));
		return 2;
	}
	std::puts("CONTROL ok");
	int result = 0;
	const auto expectLater = [&](const char* what, uint64_t before, uint64_t after) {
		if (after > before) return;
		std::printf("BUG: expected %s in a batch after %llu, got batch %llu\n", what, static_cast<unsigned long long>(before),
			static_cast<unsigned long long>(after));
		result = 1;
	};
	expectLater("an upload into bytes the batch writes already", batch(first), batch(again));
	expectLater("ranges into bytes the batch writes already", batch(apart), batch(rangeAgain));
	service.Cleanup();
	if (!result) std::puts("PASS");
	return result;
}

} // namespace

int main() {
	Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter1> warp;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
		std::puts("SKIPPED: no WARP adapter");
		return 77;
	}
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	rhi::DevicePtr device;
	SETUP(!rhi::Failed(rhi::CreateD3D12Device(create, device)) && device);
	int result = 2;
	try {
		result = Run(device.Get());
	} catch (const std::exception& error) {
		std::printf("SETUP FAILED: %s\n", error.what());
	}
	// The verdict is known; static destruction in this order isn't what is tested.
	(void)device->WaitIdle();
	std::fflush(nullptr);
	std::_Exit(result);
}
