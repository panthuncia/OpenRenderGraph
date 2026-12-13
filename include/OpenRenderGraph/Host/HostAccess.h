#pragma once

// The host calls that passes, services and resource owners make most, over a host they only hold. Each does what the GraphHost call of
// its name does, on the threads that call allows (Host/GraphHostClass.h). A file that makes no other call needs no declaration of
// GraphHost.

#include <cstdint>
#include <memory>

#include <rhi.h>

#include "Render/RunRef.h"

namespace org::runtime {
class IDescriptorService;
class IUploadService;
class ResourceCleanupQueue;
}

namespace org {

class GraphHost;
class RenderGraph;
class Runtime;
struct EpochBuilds;
struct GpuPoint;

namespace host {

RunRef CurrentRun(const GraphHost& host) noexcept;
uint32_t FramesInFlight(const GraphHost& host) noexcept;
rhi::Device Device(const GraphHost& host) noexcept;
Runtime& GetRuntime(const GraphHost& host) noexcept;
RenderGraph* Graph(GraphHost& host) noexcept;
RenderGraph* Graph(GraphHost& host, uint32_t epoch) noexcept;
runtime::IUploadService* Uploads(GraphHost& host) noexcept;
std::shared_ptr<runtime::IUploadService> RetainUploads(GraphHost& host) noexcept;
runtime::IDescriptorService* Descriptors(GraphHost& host) noexcept;
std::shared_ptr<runtime::ResourceCleanupQueue> ResourceCleanup(const GraphHost& host);
// Host/GpuPoint.h defines the points.
GpuPoint SubmittedPoint(const GraphHost& host);
GpuPoint SealedPoint(const GraphHost& host);
// Host/EpochBuilds.h defines the builds.
EpochBuilds BuildsOf(const GraphHost& host, uint32_t epoch) noexcept;

}  // namespace host

}  // namespace org
