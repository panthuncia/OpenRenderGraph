#include <Render/Runtime/RuntimeDevice.h>

#include "Managers/Singletons/DeviceManager.h"
#include "Managers/Singletons/DescriptorHeapManager.h"
#include "Managers/Singletons/DeletionManager.h"
#include "Managers/Singletons/ECSManager.h"
#include "Managers/Singletons/UploadManager.h"
#include "Render/Runtime/Deleter.h"
#include "Resources/RangePool.h"

namespace org::runtime {

void InitializeRuntimeDevice(rhi::Device device)
{
	ECSManager::GetInstance().InstallTrackingHooks();
	DeviceManager::GetInstance().Initialize(device);
	// Descriptor arenas are runtime-wide. Candidate graphs overlap while an old
	// generation is still in flight, so initializing them per graph would
	// invalidate descriptors owned by the retiring generation.
	DescriptorHeapManager::GetInstance().Initialize();
}

namespace {

// Frees everything retired on an idle device. The three queues feed each other: a descriptor release drops an owner the deleter
// thread destroys, that owner drops a buffer whose descriptors and memory are retired in turn. It ends after a round that freed
// nothing, so no free is left on the deleter's thread when the device goes.
void DrainRetired(Deleter& deleter)
{
	auto& descriptors = DescriptorHeapManager::GetInstance();
	auto& deletions = DeletionManager::GetInstance();
	do {
		deleter.Drain();
		deletions.DrainAll();
	} while (descriptors.DrainDeferredReleasesAfterDeviceIdle() || deleter.Pending() || !deletions.Empty());
}

} // namespace

void ShutdownRuntimeDevice() noexcept
{
	// Callers have joined CPU work and completed GPU work before shutdown.
	// The order below matters:
	// - Deferred allocations must be destroyed while their allocator is alive.
	// - Releasing descriptor owners can enqueue another wave of backing releases.
	// - The upload manager's pages and copy queue go first.
	//   Left to static destruction, they would outlive the device and wait on its destroyed timelines.
	if (auto* ranges = RangePool::Active()) ranges->Close();
	UploadManager::GetInstance().Cleanup();
	const auto deleter = Deleter::Shared();
	DrainRetired(*deleter);
	DescriptorHeapManager::GetInstance().Cleanup();
	DrainRetired(*deleter);
	DeletionManager::GetInstance().Cleanup();
	DeviceManager::GetInstance().Cleanup();
	TrackedEntityToken::ResetHooks();
	// Drain what the releases above posted.
	ECSManager::GetInstance().Drain();
}

} // namespace org::runtime
