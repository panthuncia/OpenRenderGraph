#include "OpenRenderGraph/Host/HostAccess.h"

#include "OpenRenderGraph/Host/EpochBuilds.h"
#include "OpenRenderGraph/Host/GpuPoint.h"
#include "OpenRenderGraph/Host/GraphHostClass.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/Runtime/ResourceCleanupQueue.h"
#include "Resources/KeptSlots.h"
#include "Resources/Resource.h"

#include <chrono>
#include <string>

#include <spdlog/spdlog.h>

namespace org::host {

RunRef CurrentRun(const GraphHost& host) noexcept { return host.CurrentRun(); }
uint32_t FramesInFlight(const GraphHost& host) noexcept { return host.FramesInFlight(); }
rhi::Device Device(const GraphHost& host) noexcept { return host.Device(); }
Runtime& GetRuntime(const GraphHost& host) noexcept { return host.GetRuntime(); }
RenderGraph* Graph(GraphHost& host) noexcept { return host.Graph(); }
RenderGraph* Graph(GraphHost& host, uint32_t epoch) noexcept { return host.Graph(epoch); }
runtime::IUploadService* Uploads(GraphHost& host) noexcept { return host.Uploads(); }
std::shared_ptr<runtime::IUploadService> RetainUploads(GraphHost& host) noexcept { return host.RetainUploads(); }
runtime::IDescriptorService* Descriptors(GraphHost& host) noexcept { return host.Descriptors(); }
std::shared_ptr<runtime::ResourceCleanupQueue> ResourceCleanup(const GraphHost& host) { return host.ResourceCleanup(); }
GpuPoint SubmittedPoint(const GraphHost& host) { return host.SubmittedPoint(); }
GpuPoint SealedPoint(const GraphHost& host) { return host.SealedPoint(); }
uint64_t Seals(const GraphHost& host) noexcept { return host.Seals(); }
EpochBuilds BuildsOf(const GraphHost& host, uint32_t epoch) noexcept { return host.BuildsOf(epoch); }

SlotTakeover TakeOverSlots(GraphHost& host, std::span<Resource* const> resources) {
	using Clock = std::chrono::steady_clock;
	const auto ms = [](Clock::duration time) { return std::chrono::duration<double, std::milli>(time).count(); };
	SlotTakeover result;
	const auto start = Clock::now();
	result.blocked = host.DrainSubmissions("a change that keeps descriptor slots");
	const auto submitted = Clock::now();
	host.GetRuntime().WaitForShaderQueues();
	const auto idle = Clock::now();
	std::string moved;
	for (auto* resource : resources) {
		if (!resource) continue;
		const auto count = WriteKeptSlots(*resource);
		result.slots.kept += count.kept;
		result.slots.fresh += count.fresh;
		if (count.fresh || !count.kept) {
			if (!moved.empty()) moved += ", ";
			moved += resource->GetName() + " (" + std::to_string(count.fresh) + " of " + std::to_string(count.kept + count.fresh) + ")";
		}
	}
	result.submissionMs = ms(submitted - start);
	result.gpuMs = ms(idle - submitted);
	result.writeMs = ms(Clock::now() - idle);
	spdlog::info("[ORG] NVIDIA D3D12 driver workaround, {} resources keep {} descriptor slots, {} slots are new [{}]; waited {:.2f} ms for the "
				 "submission thread and {:.2f} ms for the GPU, wrote the slots in {:.2f} ms",
				 resources.size(), result.slots.kept, result.slots.fresh, moved.empty() ? "none" : moved, result.submissionMs, result.gpuMs,
				 result.writeMs);
	return result;
}

}  // namespace org::host
