#pragma once

// The host calls that passes, services and resource owners make most, over a host they only hold. Each does what the GraphHost call of
// its name does, on the threads that call allows (Host/GraphHostClass.h). A file that makes no other call needs no declaration of
// GraphHost.

#include <cstdint>
#include <memory>
#include <span>

#include <rhi.h>

#include "Render/RunRef.h"
#include "Resources/KeptSlots.h"

namespace org::runtime {
class IDescriptorService;
class IUploadService;
class ResourceCleanupQueue;
}

namespace org {

class GraphHost;
class RenderGraph;
class Resource;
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
uint64_t Seals(const GraphHost& host) noexcept;
// Host/EpochBuilds.h defines the builds.
EpochBuilds BuildsOf(const GraphHost& host, uint32_t epoch) noexcept;

/** @brief What TakeOverSlots waited for, in milliseconds, and the slots it wrote. */
struct SlotTakeover {
	bool blocked = false;     // the submission thread still had work
	double submissionMs = 0;  // until the submission thread was empty
	double gpuMs = 0;         // until the GPU had finished
	double writeMs = 0;       // writing the views
	KeptSlotCount slots;
};
/**
 * @brief Writes the views that `resources` kept back into the slots they share with the resources they replace
 * (Resources/KeptSlots.h). Before that it empties the submission thread, whose lists have not reached a queue yet, and waits until
 * the GPU has finished every submitted list. Afterwards the GPU is idle, so the new resources need no barrier against the old ones.
 * Logs the counts, and names each resource with a slot that is new. Owner thread, before anything that reads the new resources is submitted.
 */
SlotTakeover TakeOverSlots(GraphHost& host, std::span<Resource* const> resources);

}  // namespace host

}  // namespace org
