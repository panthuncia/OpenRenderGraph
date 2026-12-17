#pragma once

// Everything of GraphHost: its calls, what they take and return, and the graph itself. A file that needs less includes the header of
// its use (OpenRenderGraph/Host/), which an edit elsewhere in the host does not reach.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <rhi.h>
#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "OpenRenderGraph/Host/EpochBuilds.h"
#include "OpenRenderGraph/Host/EpochRecording.h"
#include "OpenRenderGraph/Host/GpuPoint.h"
#include "OpenRenderGraph/Host/GraphHostClass.h"
#include "OpenRenderGraph/Host/HostAccess.h"
#include "OpenRenderGraph/Host/HostFramePlacement.h"
#include "OpenRenderGraph/Host/HostOptions.h"
#include "OpenRenderGraph/Host/HostStatistics.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/FrameArena.h"
#include "Render/RenderGraph/ExternalEpochExecution.h"
#include "Render/RenderGraph/FrameAliasArena.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/RunRef.h"

// What RenderGraph's users also use.
#include "Interfaces/IPassBuilder.h"
#include "Render/CommandListPool.h"
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/RenderGraph/FramePlacement.h"
#include "Render/Runtime/IRenderGraphSettingsService.h"
#include "Render/Runtime/ITaskService.h"
#include "Render/Runtime/TaskServiceAccess.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include "Resources/ResourceStateTracker.h"
#include "Resources/TrackedAllocation.h"
