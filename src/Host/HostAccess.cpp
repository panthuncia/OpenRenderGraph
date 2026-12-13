#include "OpenRenderGraph/Host/HostAccess.h"

#include "OpenRenderGraph/Host/EpochBuilds.h"
#include "OpenRenderGraph/Host/GpuPoint.h"
#include "OpenRenderGraph/Host/GraphHostClass.h"
#include "Render/Runtime/ResourceCleanupQueue.h"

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
EpochBuilds BuildsOf(const GraphHost& host, uint32_t epoch) noexcept { return host.BuildsOf(epoch); }

}  // namespace org::host
