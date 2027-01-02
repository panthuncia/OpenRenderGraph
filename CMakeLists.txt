cmake_minimum_required(VERSION 3.16)

project(OpenRenderGraph VERSION 1.0.0 LANGUAGES C CXX)

include(GNUInstallDirs)

option(OPENRENDERGRAPH_ENABLE_SUBMODULE_FALLBACK "Allow fallback to in-tree BasicRHI when package is unavailable" ON)
option(OPENRENDERGRAPH_FORWARD_BASICRHI_DEP_OPTIONS "Forward BasicRHI PIX/Streamline options when adding BasicRHI subdirectory" ON)
option(OPENRENDERGRAPH_ENABLE_SCHEDULE_UI "Build the persistent schedule inspector (DebugUI/ScheduleInspector.h), Dear ImGui only" OFF)
option(OPENRENDERGRAPH_ENABLE_MEMORY_UI "Build the memory introspection widget (DebugUI/MemoryIntrospectionWidget.h), Dear ImGui and ImPlot only" OFF)
option(OPENRENDERGRAPH_BUILD_TESTS "Build OpenRenderGraph tests" OFF)
# Memory write validation (rhi_memcheck.h): ORG's annotations of its command lists, pass isolation and pads. Turns on BasicRHI's
# layer too. Off builds none of it.
option(OPENRENDERGRAPH_ENABLE_MEMCHECK "Build ORG's side of BasicRHI's memory write validation layer" OFF)
# The GPU memory ledger (OpenRenderGraph/GpuMemoryLedger.h) and BasicRHI's memory tap that feeds it. Off builds none of either:
# owners' calls (GpuLedger.h) are empty.
option(OPENRENDERGRAPH_ENABLE_GPU_LEDGER "Build the GPU memory ledger" OFF)
# Reports a thread that waits for a later stage of the frame, or while it holds the sequencer (Render/Runtime/WaitOrder.h).
option(OPENRENDERGRAPH_ENABLE_WAIT_ORDER_CHECK "Build the check of the frame's waits" ${OPENRENDERGRAPH_BUILD_TESTS})
if(OPENRENDERGRAPH_ENABLE_GPU_LEDGER)
    set(BASICRHI_ENABLE_MEMORY_TAP ON CACHE BOOL "" FORCE)
endif()
if(OPENRENDERGRAPH_ENABLE_MEMCHECK)
    set(BASICRHI_ENABLE_MEMCHECK ON CACHE BOOL "" FORCE)
endif()
option(ORG_ENABLE_NVPERF "Build Telemetry/NvPerfCapture against NVIDIA's Nsight Perf SDK (otherwise it reports itself unavailable)" OFF)
set(ORG_NVPERF_ROOT "" CACHE PATH "Nsight Perf SDK root: include/ and bin/x64/nvperf_grfx_host.lib (ORG_ENABLE_NVPERF)")

set(OPENRENDERGRAPH_BASICRHI_ENABLE_STREAMLINE "" CACHE STRING "Override BASICRHI_ENABLE_STREAMLINE for submodule fallback (ON/OFF). Empty keeps BasicRHI default.")
set(OPENRENDERGRAPH_BASICRHI_ENABLE_PIX "" CACHE STRING "Override BASICRHI_ENABLE_PIX for submodule fallback (ON/OFF). Empty keeps BasicRHI default.")
set(OPENRENDERGRAPH_BASICRHI_STREAMLINE_HEADERS_DIR "" CACHE PATH "Override BASICRHI_STREAMLINE_HEADERS_DIR for submodule fallback.")
set(OPENRENDERGRAPH_BASICRHI_PIX_HEADERS_DIR "" CACHE PATH "Override BASICRHI_PIX_HEADERS_DIR for submodule fallback.")

# Where the fallback finds BasicRHI and BasicTelemetry when the host has neither the targets nor the packages: these folders, or the
# ones beside this repository.
set(ORG_BASICRHI_DIR "" CACHE PATH "BasicRHI source tree (empty: ../BasicRHI)")
set(ORG_BASIC_TELEMETRY_DIR "" CACHE PATH "BasicTelemetry source tree (empty: ../BasicTelemetry)")
set(_org_basicrhi_dir "${ORG_BASICRHI_DIR}")
if(NOT _org_basicrhi_dir)
    set(_org_basicrhi_dir "${CMAKE_CURRENT_LIST_DIR}/../BasicRHI")
endif()
set(_org_basic_telemetry_dir "${ORG_BASIC_TELEMETRY_DIR}")
if(NOT _org_basic_telemetry_dir)
    set(_org_basic_telemetry_dir "${CMAKE_CURRENT_LIST_DIR}/../BasicTelemetry")
endif()

find_package(BasicRHI CONFIG QUIET)
if(TARGET BasicRHI AND NOT TARGET BasicRHI::BasicRHI)
    add_library(BasicRHI::BasicRHI ALIAS BasicRHI)
endif()

if(NOT TARGET BasicRHI::BasicRHI AND OPENRENDERGRAPH_ENABLE_SUBMODULE_FALLBACK)
    if(EXISTS "${_org_basicrhi_dir}/CMakeLists.txt")
        if(OPENRENDERGRAPH_FORWARD_BASICRHI_DEP_OPTIONS)
            if(NOT OPENRENDERGRAPH_BASICRHI_ENABLE_STREAMLINE STREQUAL "")
                set(BASICRHI_ENABLE_STREAMLINE "${OPENRENDERGRAPH_BASICRHI_ENABLE_STREAMLINE}" CACHE BOOL "" FORCE)
            endif()
            if(NOT OPENRENDERGRAPH_BASICRHI_ENABLE_PIX STREQUAL "")
                set(BASICRHI_ENABLE_PIX "${OPENRENDERGRAPH_BASICRHI_ENABLE_PIX}" CACHE BOOL "" FORCE)
            endif()
            if(NOT OPENRENDERGRAPH_BASICRHI_STREAMLINE_HEADERS_DIR STREQUAL "")
                set(BASICRHI_STREAMLINE_HEADERS_DIR "${OPENRENDERGRAPH_BASICRHI_STREAMLINE_HEADERS_DIR}" CACHE PATH "" FORCE)
            endif()
            if(NOT OPENRENDERGRAPH_BASICRHI_PIX_HEADERS_DIR STREQUAL "")
                set(BASICRHI_PIX_HEADERS_DIR "${OPENRENDERGRAPH_BASICRHI_PIX_HEADERS_DIR}" CACHE PATH "" FORCE)
            endif()
        endif()
        add_subdirectory("${_org_basicrhi_dir}" "${CMAKE_BINARY_DIR}/_deps/BasicRHI")
    endif()
endif()

if(TARGET BasicRHI AND NOT TARGET BasicRHI::BasicRHI)
    add_library(BasicRHI::BasicRHI ALIAS BasicRHI)
endif()

if(NOT TARGET BasicRHI::BasicRHI)
    message(FATAL_ERROR "OpenRenderGraph needs BasicRHI::BasicRHI. Add BasicRHI to the build before OpenRenderGraph, set ORG_BASICRHI_DIR to its "
        "source tree (https://github.com/panthuncia/BasicRHI), or install its package. Looked in \"${_org_basicrhi_dir}\".")
endif()

find_package(BasicTelemetry CONFIG QUIET)
if(NOT TARGET BasicTelemetry::Core AND OPENRENDERGRAPH_ENABLE_SUBMODULE_FALLBACK)
    if(EXISTS "${_org_basic_telemetry_dir}/CMakeLists.txt")
        set(BASICTELEMETRY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(BASICTELEMETRY_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        add_subdirectory(
            "${_org_basic_telemetry_dir}"
            "${CMAKE_BINARY_DIR}/_deps/BasicTelemetry")
    endif()
endif()
if(NOT TARGET BasicTelemetry::Core OR NOT TARGET BasicTelemetry::Tracy)
    message(FATAL_ERROR "OpenRenderGraph needs BasicTelemetry::Core and BasicTelemetry::Tracy. Add BasicTelemetry to the build before "
        "OpenRenderGraph, set ORG_BASIC_TELEMETRY_DIR to its source tree (https://github.com/panthuncia/BasicTelemetry), or install its "
        "package. Looked in \"${_org_basic_telemetry_dir}\".")
endif()

find_package(spdlog CONFIG REQUIRED)
# vcpkg's fmt and spdlog, built with cl, pass cl's options (/Zc:...) on to whoever links them. clang++ with the GNU driver reads those as
# file names, and behaves as they ask anyway. A host's own fmt or spdlog, built from source, is left alone.
if(NOT MSVC AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    foreach(_package_target fmt::fmt fmt::fmt-header-only spdlog::spdlog spdlog::spdlog_header_only)
        set(_package_imported FALSE)
        if(TARGET ${_package_target})
            get_target_property(_package_imported ${_package_target} IMPORTED)
        endif()
        if(_package_imported)
            get_target_property(_package_options ${_package_target} INTERFACE_COMPILE_OPTIONS)
            if(_package_options)
                list(FILTER _package_options EXCLUDE REGEX "^/")
                set_property(TARGET ${_package_target} PROPERTY INTERFACE_COMPILE_OPTIONS "${_package_options}")
            endif()
        endif()
    endforeach()
endif()
# Must match the spdlog flavor the host links (spdlog::spdlog for SPDLOG_COMPILED_LIB hosts); defaults to
# whatever BasicRHI was configured with.
if(DEFINED BASICRHI_SPDLOG_TARGET)
    set(_org_default_spdlog_target "${BASICRHI_SPDLOG_TARGET}")
else()
    set(_org_default_spdlog_target "spdlog::spdlog_header_only")
endif()
set(OPENRENDERGRAPH_SPDLOG_TARGET "${_org_default_spdlog_target}" CACHE STRING "spdlog target linked by OpenRenderGraph")
find_package(flecs CONFIG REQUIRED)
# A static flecs package exports only flecs::flecs_static (OpenRenderGraphConfig.cmake.in does the same for the installed package).
if(NOT TARGET flecs::flecs AND TARGET flecs::flecs_static)
    add_library(flecs::flecs INTERFACE IMPORTED)
    set_property(TARGET flecs::flecs PROPERTY INTERFACE_LINK_LIBRARIES flecs::flecs_static)
endif()
# DirectXMath ships with the Windows SDK; elsewhere it comes from its package (vcpkg: directxmath).
if(NOT WIN32)
    find_package(directxmath CONFIG REQUIRED)
endif()
find_package(Boost REQUIRED COMPONENTS container_hash)
if((OPENRENDERGRAPH_ENABLE_SCHEDULE_UI OR OPENRENDERGRAPH_ENABLE_MEMORY_UI) AND NOT TARGET imgui::imgui)
    find_package(imgui CONFIG REQUIRED)
endif()
if(OPENRENDERGRAPH_ENABLE_MEMORY_UI AND NOT TARGET implot::implot)
    find_package(implot CONFIG REQUIRED)
endif()

add_library(OpenRenderGraph STATIC
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Contributor/ContributorRegistry.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Contributor/BorrowedRecorder.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Contributor/ContributorHost.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Contributor/ContributorLoader.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Contributor/DeviceTable.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/EpochRecordings.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/GraphHost.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/LateRecorder.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/HostAccess.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/FramePlacement.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/JobGraph.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/GraphInstance.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/DeviceMemory.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/MemoryGate.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/ThreadIdentity.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Host/Switches.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Telemetry/NvPerfCapture.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/EpochRecordings.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/GraphHost.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/DeviceMemory.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/MemoryGate.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/Runtime.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/ThreadIdentity.h"
	"${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/Switches.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/DescriptorHeap.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/OwnedDescriptorBinding.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/BindingTable.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/ResourceCleanupQueue.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/Deleter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/WaitOrder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/OwnedDescriptorBinding.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/BindingTable.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/Runtime/ResourceCleanupQueue.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/Runtime/Deleter.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/Runtime/WaitOrder.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/PublicationBindingBundle.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/PreparedTablePublisher.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RecordingContext.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/LatchBlock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Capture/CommandLog.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Capture/Contents.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Capture/FrameCapture.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Capture/Journal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RunGate.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/ConstantViews.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/FrameArena.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RunReadback.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/StagedUploadBatch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Buffers/LateBackings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/VersionedResource.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/KeptSlots.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/PreparedTablePublisher.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/DeclaredTableLayout.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/ResourceUseDeclaration.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/CompileTelemetry.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/PublicationBindingBundle.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/PreparedInvocationArena.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/CommandListPool.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/QueueRegistry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/ImmediateExecution/ImmediateCommandList.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/MemoryMetadataAdapter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/MemoryIntrospectionAPI.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/MemoryIntrospectionBackend.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DefaultStatisticsService.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DefaultUploadService.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/CopyQueueUploadService.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DefaultUploadPolicyService.cpp"
    
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DefaultDescriptorService.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DefaultRenderGraphSettingsService.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/RuntimeDevice.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/Runtime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/DriverWorkarounds.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/GpuMemoryLedger.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/Runtime/GpuLedgerSelfTest.cpp"
    
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/PassBuilders.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/FeatureDomainRegistry.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/RenderPasses/Base/RenderPass.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/RenderPasses/LatchedCopiesPass.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/RenderPasses/RunReadbackPass.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Render/PassExecutionContext.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraph.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/GraphCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/PersistentGraph.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphDiagnostics.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphStructural.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ModuleBindings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/ModuleBindings.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/KeptStateStore.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphPersistent.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphPersistentExecute.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphPersistentStructural.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphPersistentTickets.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/RenderGraphPersistentTrace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/PersistentLowering.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/AliasOrder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/AliasPacking.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/FrameAliasArena.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/FramePlacement.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/PlacementUseCheck.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/PlacementUseCheck.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ScheduleTrace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ScheduleTraceBuild.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/ScheduleTrace.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ReadOrderCheck.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/ReadOrderCheck.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/GraphReplay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/GraphReplay.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/RenderGraph/PersistentGraph.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ExecutionState.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/InteropAllocator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/FrameRecording.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ExternalEpochExecution.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ExternalClient.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/ExecutionHandle.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Render/RenderGraph/Aliasing/RenderGraphAliasingAlgorithms.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Managers/Singletons/DeviceManager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Managers/Singletons/DescriptorHeapManager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Managers/Singletons/UploadManager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Managers/UploadInstance.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Managers/Singletons/StatisticsManager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/ExternalBackingResource.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/ExternalBufferResource.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/ExternalTextureResource.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/PixelBuffer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Buffers/Buffer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Buffers/DynamicBufferBase.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Buffers/SlabBuffer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Buffers/SlabDeviceMemory.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/Buffers/SlabBuffer.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/ResourceStateTracker.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Sampler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/GPUBacking/GpuBufferBacking.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/GPUBacking/GPUTextureBacking.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/RelocationRecord.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/RelocationRecord.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Relocation.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/Relocation.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/BlockReport.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/BlockReport.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/Mover.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/RangePool.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/RangeCompactor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/RangePool.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/DrainPlan.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/include/Resources/DrainPlan.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/Mover.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/RelocationHold.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/AllocationRelease.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Resources/GoneBackings.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/Resources/GoneBackings.h"
)

add_library(OpenRenderGraph::OpenRenderGraph ALIAS OpenRenderGraph)

target_sources(OpenRenderGraph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/Render/Validation/Memcheck.h")
if(OPENRENDERGRAPH_ENABLE_MEMCHECK)
    target_sources(OpenRenderGraph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/Validation/Memcheck.cpp")
    target_compile_definitions(OpenRenderGraph PUBLIC ORG_ENABLE_MEMCHECK=1)
else()
    target_compile_definitions(OpenRenderGraph PUBLIC ORG_ENABLE_MEMCHECK=0)
endif()
target_compile_definitions(OpenRenderGraph PUBLIC ORG_ENABLE_WAIT_ORDER_CHECK=$<BOOL:${OPENRENDERGRAPH_ENABLE_WAIT_ORDER_CHECK}>)
target_compile_definitions(OpenRenderGraph PUBLIC ORG_ENABLE_GPU_LEDGER=$<BOOL:${OPENRENDERGRAPH_ENABLE_GPU_LEDGER}>)

target_precompile_headers(OpenRenderGraph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/pch.h")

set_target_properties(OpenRenderGraph PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(OpenRenderGraph
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/include"

)

target_link_libraries(OpenRenderGraph
    PUBLIC
        BasicRHI::BasicRHI
        BasicTelemetry::Core
        BasicTelemetry::Tracy
        flecs::flecs
        Boost::container_hash
        ${OPENRENDERGRAPH_SPDLOG_TARGET}
)
if(NOT WIN32)
    target_link_libraries(OpenRenderGraph PUBLIC Microsoft::DirectXMath)
endif()

# Nsight Perf for Telemetry/NvPerfCapture: an NVPerf::Host target a parent project defines, or the SDK at ORG_NVPERF_ROOT.
# The host library is linked normally; a host that must load without it (a plugin) delay-loads nvperf_grfx_host.dll and
# calls nvperf::LoadLibraryFrom first.
set(_org_nvperf OFF)
if(ORG_ENABLE_NVPERF)
    if(TARGET NVPerf::Host)
        target_link_libraries(OpenRenderGraph PRIVATE NVPerf::Host)
        set(_org_nvperf ON)
    elseif(ORG_NVPERF_ROOT AND EXISTS "${ORG_NVPERF_ROOT}/include/nvperf_host.h" AND EXISTS "${ORG_NVPERF_ROOT}/bin/x64/nvperf_grfx_host.lib")
        target_include_directories(OpenRenderGraph PRIVATE "${ORG_NVPERF_ROOT}/include")
        target_link_libraries(OpenRenderGraph PRIVATE "${ORG_NVPERF_ROOT}/bin/x64/nvperf_grfx_host.lib")
        set(_org_nvperf ON)
    else()
        message(WARNING "OpenRenderGraph: ORG_ENABLE_NVPERF is on but no Nsight Perf SDK was found (NVPerf::Host or ORG_NVPERF_ROOT='${ORG_NVPERF_ROOT}')")
    endif()
endif()
target_compile_definitions(OpenRenderGraph PRIVATE ORG_ENABLE_NVPERF=$<BOOL:${_org_nvperf}>)

# The memory introspection widget alone: Dear ImGui and ImPlot (the host's contexts), no Slang. The host feeds it a
# ui::MemorySnapshot built from the graph's memory snapshot provider (Render/MemoryIntrospectionAPI.h).
if(OPENRENDERGRAPH_ENABLE_MEMORY_UI)
    add_library(OpenRenderGraphMemoryUI STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/DebugUI/MemoryIntrospectionWidget.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/DebugUI/MemoryIntrospectionWidget.h")
    add_library(OpenRenderGraph::MemoryUI ALIAS OpenRenderGraphMemoryUI)
    target_compile_features(OpenRenderGraphMemoryUI PUBLIC cxx_std_23)
    target_include_directories(OpenRenderGraphMemoryUI PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    if(MSVC)
        target_compile_options(OpenRenderGraphMemoryUI PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphMemoryUI PUBLIC OpenRenderGraph::OpenRenderGraph imgui::imgui implot::implot)
endif()

# The persistent schedule inspector: plain Dear ImGui (the host's imgui::imgui and its context), no ImPlot or Slang.
if(OPENRENDERGRAPH_ENABLE_SCHEDULE_UI)
    add_library(OpenRenderGraphScheduleUI STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/DebugUI/ScheduleInspector.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/DebugUI/ScheduleInspector.h")
    add_library(OpenRenderGraph::ScheduleUI ALIAS OpenRenderGraphScheduleUI)
    target_compile_features(OpenRenderGraphScheduleUI PUBLIC cxx_std_23)
    target_include_directories(OpenRenderGraphScheduleUI PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    if(MSVC)
        target_compile_options(OpenRenderGraphScheduleUI PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphScheduleUI PUBLIC OpenRenderGraph::OpenRenderGraph imgui::imgui)
endif()

target_compile_definitions(OpenRenderGraph
    PUBLIC
        BUILD_TYPE_DEBUG=0
        BUILD_TYPE_RELEASE=1
        BUILD_TYPE_RELEASE_DEBUG=2
        $<$<CONFIG:Debug>:BUILD_TYPE=BUILD_TYPE_DEBUG>
        $<$<CONFIG:Release>:BUILD_TYPE=BUILD_TYPE_RELEASE>
        $<$<CONFIG:RelWithDebInfo>:BUILD_TYPE=BUILD_TYPE_RELEASE_DEBUG>
)
target_compile_definitions(OpenRenderGraph PRIVATE NOMINMAX)

if (MSVC)
    target_compile_options(OpenRenderGraph PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
    # RenderGraph.cpp exceeds the default COFF section limit; hosts that embed ORG
    # standalone do not necessarily set /bigobj globally.
    target_compile_options(OpenRenderGraph PRIVATE /bigobj)
endif()

if(OPENRENDERGRAPH_BUILD_TESTS)
    enable_testing()
    # The PIX runtime beside the tests that need it, copied by one target: the tests share a directory, and several copying the
    # file after their links, at once, fail.
    function(_org_copy_pix_runtime target)
        set(_dll "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer/WinPixEventRuntime.dll")
        if(NOT EXISTS "${_dll}")
            return()
        endif()
        if(NOT TARGET OpenRenderGraphPixRuntime)
            set(_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
            if(NOT _dir)
                set(_dir "${CMAKE_CURRENT_BINARY_DIR}")
            endif()
            get_property(_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
            if(_multi)
                string(APPEND _dir "/$<CONFIG>")
            endif()
            add_custom_target(OpenRenderGraphPixRuntime
                COMMAND ${CMAKE_COMMAND} -E make_directory "${_dir}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "${_dir}"
                VERBATIM)
        endif()
        add_dependencies(${target} OpenRenderGraphPixRuntime)
    endfunction()
    # A test that pulls the D3D12 backend in: the Streamline API and the PIX runtime it calls, as the recording tests get them.
    function(_org_provide_backend_runtime target)
        if(WIN32 AND TARGET BasicRHI::StreamlineStubs)
            target_link_libraries(${target} PRIVATE BasicRHI::StreamlineStubs)
        endif()
        if(WIN32 AND TARGET Pix::headers)
            find_library(OPENRENDERGRAPH_PIX_RUNTIME NAMES WinPixEventRuntime
                HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer" REQUIRED)
            target_link_libraries(${target} PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
            _org_copy_pix_runtime(${target})
        endif()
    endfunction()
    add_executable(OpenRenderGraphResourceUseTests tests/ResourceUseTests.cpp)
    target_compile_features(OpenRenderGraphResourceUseTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphResourceUseTests PRIVATE NOMINMAX)
    target_link_libraries(OpenRenderGraphResourceUseTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphResourceUseTests)
    add_test(NAME OpenRenderGraphResourceUseTests COMMAND OpenRenderGraphResourceUseTests)
    # The wait for device memory: when it tries again and when it gives up (no device).
    add_executable(OpenRenderGraphMemoryGateTests tests/MemoryGateTests.cpp)
    target_compile_features(OpenRenderGraphMemoryGateTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphMemoryGateTests PRIVATE NOMINMAX)
    target_link_libraries(OpenRenderGraphMemoryGateTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphMemoryGateTests)
    add_test(NAME OpenRenderGraphMemoryGateTests COMMAND OpenRenderGraphMemoryGateTests)
    add_executable(OpenRenderGraphTrackingWorldTests tests/TrackingWorldTests.cpp)
    target_compile_features(OpenRenderGraphTrackingWorldTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphTrackingWorldTests PRIVATE NOMINMAX)
    target_include_directories(OpenRenderGraphTrackingWorldTests PRIVATE src/include)
    target_link_libraries(OpenRenderGraphTrackingWorldTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphTrackingWorldTests)
    add_test(NAME OpenRenderGraphTrackingWorldTests COMMAND OpenRenderGraphTrackingWorldTests)
    add_executable(OpenRenderGraphPersistentTests tests/PersistentGraphTests.cpp tests/GraphReplayRunner.h tests/ScheduleChecks.h)
    target_compile_features(OpenRenderGraphPersistentTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphPersistentTests PRIVATE
        ORG_REPLAY_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    target_link_libraries(OpenRenderGraphPersistentTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphPersistentTests)
    add_test(NAME OpenRenderGraphPersistentTests COMMAND OpenRenderGraphPersistentTests)
    set_tests_properties(OpenRenderGraphPersistentTests PROPERTIES
        ENVIRONMENT "ORG_GRAPH_REPLAY_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/persistent_test_snapshot.orggraph")
    # Rebinding safety: which slots share a backing, at the persistent layer (no device).
    add_executable(OpenRenderGraphRebindingTests tests/RebindingTests.cpp tests/ScheduleChecks.h)
    target_compile_features(OpenRenderGraphRebindingTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphRebindingTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphRebindingTests)
    add_test(NAME OpenRenderGraphRebindingTests COMMAND OpenRenderGraphRebindingTests)
    # Declaration layouts compared by content (no device).
    add_executable(OpenRenderGraphTokenTests tests/TokenTests.cpp)
    target_compile_features(OpenRenderGraphTokenTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphTokenTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphTokenTests)
    add_test(NAME OpenRenderGraphTokenTests COMMAND OpenRenderGraphTokenTests)
    # Per-run values and their staging move (no device).
    add_executable(OpenRenderGraphRunSlotsTests tests/RunSlotsTests.cpp)
    target_compile_features(OpenRenderGraphRunSlotsTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphRunSlotsTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphRunSlotsTests)
    add_test(NAME OpenRenderGraphRunSlotsTests COMMAND OpenRenderGraphRunSlotsTests)
    # When the submission thread may keep tickets back (no device).
    add_executable(OpenRenderGraphSubmitHoldTests tests/SubmitHoldTests.cpp)
    target_compile_features(OpenRenderGraphSubmitHoldTests PRIVATE cxx_std_23)
    add_test(NAME OpenRenderGraphSubmitHoldTests COMMAND OpenRenderGraphSubmitHoldTests)
    # How many lists a command list pool keeps (no device).
    add_executable(OpenRenderGraphCommandListPoolTests tests/CommandListPoolTests.cpp)
    target_compile_features(OpenRenderGraphCommandListPoolTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphCommandListPoolTests PRIVATE NOMINMAX)
    target_include_directories(OpenRenderGraphCommandListPoolTests PRIVATE src/include)
    target_link_libraries(OpenRenderGraphCommandListPoolTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphCommandListPoolTests)
    add_test(NAME OpenRenderGraphCommandListPoolTests COMMAND OpenRenderGraphCommandListPoolTests)
    # Epoch recording outcome rules and the recording cache (no device).
    add_executable(OpenRenderGraphEpochRecordingsTests tests/EpochRecordingsTests.cpp)
    target_compile_features(OpenRenderGraphEpochRecordingsTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphEpochRecordingsTests PRIVATE NOMINMAX)
    target_link_libraries(OpenRenderGraphEpochRecordingsTests PRIVATE OpenRenderGraph)
    # Its fixtures pull the D3D12 backend: provide the Streamline API and the PIX runtime as the recording tests do.
    if(WIN32 AND TARGET BasicRHI::StreamlineStubs)
        target_link_libraries(OpenRenderGraphEpochRecordingsTests PRIVATE BasicRHI::StreamlineStubs)
    endif()
    if(WIN32 AND TARGET Pix::headers)
        find_library(OPENRENDERGRAPH_PIX_RUNTIME NAMES WinPixEventRuntime
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer" REQUIRED)
        target_link_libraries(OpenRenderGraphEpochRecordingsTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
        _org_copy_pix_runtime(OpenRenderGraphEpochRecordingsTests)
    endif()
    add_test(NAME OpenRenderGraphEpochRecordingsTests COMMAND OpenRenderGraphEpochRecordingsTests)
    # What a block report says would be released (no device).
    add_executable(OpenRenderGraphBlockReportTests tests/BlockReportTests.cpp)
    target_compile_features(OpenRenderGraphBlockReportTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphBlockReportTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphBlockReportTests)
    add_test(NAME OpenRenderGraphBlockReportTests COMMAND OpenRenderGraphBlockReportTests)
    # A slab buffer's slabs against a model, on memory made up here (no device).
    add_executable(OpenRenderGraphSlabBufferTests tests/SlabBufferTests.cpp)
    target_compile_features(OpenRenderGraphSlabBufferTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphSlabBufferTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphSlabBufferTests)
    add_test(NAME OpenRenderGraphSlabBufferTests COMMAND OpenRenderGraphSlabBufferTests)
    # How a range pool's pages are filled and used again (no device).
    add_executable(OpenRenderGraphRangeAppendTests tests/RangeAppendTests.cpp)
    target_compile_features(OpenRenderGraphRangeAppendTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphRangeAppendTests PRIVATE NOMINMAX)
    add_test(NAME OpenRenderGraphRangeAppendTests COMMAND OpenRenderGraphRangeAppendTests)
    # Which blocks the mover empties (no device).
    add_executable(OpenRenderGraphDrainPlanTests tests/DrainPlanTests.cpp)
    target_compile_features(OpenRenderGraphDrainPlanTests PRIVATE cxx_std_23)
    target_include_directories(OpenRenderGraphDrainPlanTests PRIVATE src/include)
    target_link_libraries(OpenRenderGraphDrainPlanTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphDrainPlanTests)
    add_test(NAME OpenRenderGraphDrainPlanTests COMMAND OpenRenderGraphDrainPlanTests)
    # Shared samplers and their descriptor per service (no device).
    add_executable(OpenRenderGraphSamplerTests tests/SamplerTests.cpp)
    target_compile_features(OpenRenderGraphSamplerTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphSamplerTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphSamplerTests)
    add_test(NAME OpenRenderGraphSamplerTests COMMAND OpenRenderGraphSamplerTests)
    # The headers an application includes on their own compile on their own, each in a file of its own.
    file(GLOB _org_narrow_headers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/OpenRenderGraph/Host/*.h")
    list(APPEND _org_narrow_headers
        OpenRenderGraph/EpochRecordings.h
        OpenRenderGraph/GraphHost.h
        OpenRenderGraph/Runtime.h
        Render/FrameArena.h
        Render/LatchBlock.h
        Render/PassNotes.h
        Render/RenderGraph/RenderGraph.h
        Render/RenderGraph/RenderGraphExtension.h
        Render/RenderGraph/RenderGraphTypes.h
        RenderPasses/Base/TypedRenderGraphPass.h
        Resources/Buffers/Buffer.h
        Resources/Buffers/SlabBuffer.h
        Resources/ExternalTextureResource.h)
    set(_org_narrow_sources)
    foreach(_header IN LISTS _org_narrow_headers)
        string(MAKE_C_IDENTIFIER "${_header}" _name)
        set(_source "${CMAKE_CURRENT_BINARY_DIR}/narrow-headers/${_name}.cpp")
        file(CONFIGURE OUTPUT "${_source}" CONTENT "#include \"${_header}\"\n" @ONLY)
        list(APPEND _org_narrow_sources "${_source}")
    endforeach()
    add_library(OpenRenderGraphNarrowHeaders OBJECT ${_org_narrow_sources})
    target_compile_features(OpenRenderGraphNarrowHeaders PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphNarrowHeaders PRIVATE OpenRenderGraph)
    # The headers most files include do not reach the graph's or the host's class (no device).
    add_executable(OpenRenderGraphHeaderReachTests tests/HeaderReachTests.cpp)
    target_compile_features(OpenRenderGraphHeaderReachTests PRIVATE cxx_std_23)
    add_test(NAME OpenRenderGraphHeaderReachTests COMMAND OpenRenderGraphHeaderReachTests "${CMAKE_CURRENT_SOURCE_DIR}/include")
    # Recording tags keyed per extension (no device).
    add_executable(OpenRenderGraphRecordingTagTests tests/RecordingTagTests.cpp)
    target_compile_features(OpenRenderGraphRecordingTagTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphRecordingTagTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphRecordingTagTests)
    add_test(NAME OpenRenderGraphRecordingTagTests COMMAND OpenRenderGraphRecordingTagTests)
    # Latched copy joining, latch region bookkeeping and null view descriptions (no device).
    add_executable(OpenRenderGraphLatchedCopiesTests tests/LatchedCopiesTests.cpp)
    target_compile_features(OpenRenderGraphLatchedCopiesTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphLatchedCopiesTests PRIVATE NOMINMAX)
    target_link_libraries(OpenRenderGraphLatchedCopiesTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphLatchedCopiesTests)
    add_test(NAME OpenRenderGraphLatchedCopiesTests COMMAND OpenRenderGraphLatchedCopiesTests)
    # The read-order check across epoch graphs (no device).
    add_executable(OpenRenderGraphReadOrderCheckTests tests/ReadOrderCheckTests.cpp src/Render/RenderGraph/ReadOrderCheck.cpp)
    target_compile_features(OpenRenderGraphReadOrderCheckTests PRIVATE cxx_std_23)
    target_include_directories(OpenRenderGraphReadOrderCheckTests PRIVATE include)
    add_test(NAME OpenRenderGraphReadOrderCheckTests COMMAND OpenRenderGraphReadOrderCheckTests)
    # The alias order check against a plain transitive closure (no device).
    add_executable(OpenRenderGraphAliasOrderTests tests/AliasOrderTests.cpp)
    target_compile_features(OpenRenderGraphAliasOrderTests PRIVATE cxx_std_23)
    target_include_directories(OpenRenderGraphAliasOrderTests PRIVATE src/Render/RenderGraph)
    target_link_libraries(OpenRenderGraphAliasOrderTests PRIVATE OpenRenderGraph)
    add_test(NAME OpenRenderGraphAliasOrderTests COMMAND OpenRenderGraphAliasOrderTests)
    add_executable(OpenRenderGraphAliasPackingTests tests/AliasPackingTests.cpp src/Render/RenderGraph/AliasPacking.cpp)
    target_compile_features(OpenRenderGraphAliasPackingTests PRIVATE cxx_std_23)
    add_test(NAME OpenRenderGraphAliasPackingTests COMMAND OpenRenderGraphAliasPackingTests)
    # When the memory of an idle alias pool goes (no device).
    add_executable(OpenRenderGraphAliasArenaTests tests/AliasArenaTests.cpp)
    target_compile_features(OpenRenderGraphAliasArenaTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphAliasArenaTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphAliasArenaTests)
    add_test(NAME OpenRenderGraphAliasArenaTests COMMAND OpenRenderGraphAliasArenaTests)
    # The compiler's read groups and wait groups (no device).
    add_executable(OpenRenderGraphEventQueueTests tests/EventQueueTests.cpp)
    target_compile_features(OpenRenderGraphEventQueueTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphEventQueueTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphEventQueueTests)
    add_test(NAME OpenRenderGraphEventQueueTests COMMAND OpenRenderGraphEventQueueTests)
    add_executable(OpenRenderGraphCommandLogTests tests/CommandLogTests.cpp)
    target_compile_features(OpenRenderGraphCommandLogTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphCommandLogTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphCommandLogTests)
    add_test(NAME OpenRenderGraphCommandLogTests COMMAND OpenRenderGraphCommandLogTests)
    add_executable(OpenRenderGraphPushStackTests tests/PushStackTests.cpp)
    target_compile_features(OpenRenderGraphPushStackTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphPushStackTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphPushStackTests)
    add_test(NAME OpenRenderGraphPushStackTests COMMAND OpenRenderGraphPushStackTests)
    add_executable(OpenRenderGraphPostedUploadTests tests/PostedUploadTests.cpp)
    target_compile_features(OpenRenderGraphPostedUploadTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphPostedUploadTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphPostedUploadTests)
    add_test(NAME OpenRenderGraphPostedUploadTests COMMAND OpenRenderGraphPostedUploadTests)
    add_executable(OpenRenderGraphWaitGroupTests tests/WaitGroupTests.cpp tests/ScheduleChecks.h)
    target_compile_features(OpenRenderGraphWaitGroupTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphWaitGroupTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphWaitGroupTests)
    add_test(NAME OpenRenderGraphWaitGroupTests COMMAND OpenRenderGraphWaitGroupTests)
    add_executable(OpenRenderGraphGoldenScheduleTests tests/GoldenScheduleTests.cpp)
    target_compile_features(OpenRenderGraphGoldenScheduleTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphGoldenScheduleTests PRIVATE
        ORG_REPLAY_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    target_link_libraries(OpenRenderGraphGoldenScheduleTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphGoldenScheduleTests)
    add_test(NAME OpenRenderGraphGoldenScheduleTests COMMAND OpenRenderGraphGoldenScheduleTests)
    add_executable(OpenRenderGraphHeadlessBenchmark tests/HeadlessGraphBenchmark.cpp tests/GraphReplayRunner.h)
    target_compile_features(OpenRenderGraphHeadlessBenchmark PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphHeadlessBenchmark PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphHeadlessBenchmark)
    # A short run: the full benchmark (5 runs of 10000 frames) takes about five minutes in a Debug build.
    add_test(NAME OpenRenderGraphHeadlessBenchmark COMMAND OpenRenderGraphHeadlessBenchmark --runs 1 --frames 1000)
    add_test(NAME OpenRenderGraphHeadlessBenchmark.Sequence COMMAND OpenRenderGraphHeadlessBenchmark
        --sequence "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/binding_rotation_tail.orgsequence")
    # 640000 backings that each live three uploads, beside a steady graph.
    add_test(NAME OpenRenderGraphHeadlessBenchmark.ShortLived COMMAND OpenRenderGraphHeadlessBenchmark --short-lived 64)
    set_tests_properties(OpenRenderGraphHeadlessBenchmark OpenRenderGraphHeadlessBenchmark.Sequence
        OpenRenderGraphHeadlessBenchmark.ShortLived PROPERTIES TIMEOUT 120)
    add_executable(OpenRenderGraphRecordingTests tests/RecordingTests.cpp)
    target_compile_features(OpenRenderGraphRecordingTests PRIVATE cxx_std_23)
    target_compile_definitions(OpenRenderGraphRecordingTests PRIVATE NOMINMAX)
    if(MSVC)
        target_compile_options(OpenRenderGraphRecordingTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphRecordingTests PRIVATE OpenRenderGraph)
    # Typed recording fixtures instantiate graph declarations and pull the D3D12 backend.
    if(WIN32 AND TARGET Streamline::headers)
        target_sources(OpenRenderGraphRecordingTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        target_link_libraries(OpenRenderGraphRecordingTests PRIVATE Streamline::headers)
    endif()
    if(WIN32 AND TARGET Pix::headers)
        find_library(OPENRENDERGRAPH_PIX_RUNTIME NAMES WinPixEventRuntime
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer" REQUIRED)
        target_link_libraries(OpenRenderGraphRecordingTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
        _org_copy_pix_runtime(OpenRenderGraphRecordingTests)
    endif()
    add_test(NAME OpenRenderGraphRecordingTests COMMAND OpenRenderGraphRecordingTests)
    # Offscreen suites that create D3D12 (WARP) devices exist only when the D3D12 backend is built.
    set(_org_d3d12_tests OFF)
    if(NOT DEFINED BASICRHI_ENABLE_D3D12 OR BASICRHI_ENABLE_D3D12) # packaged BasicRHI: assume D3D12
        set(_org_d3d12_tests ON)
    endif()
    add_custom_target(OpenRenderGraphAsyncFrameTests DEPENDS
        OpenRenderGraphAsyncCompileTests
        $<$<BOOL:${_org_d3d12_tests}>:OpenRenderGraphExternalResourceTests>)
    add_executable(OpenRenderGraphAsyncCompileTests tests/AsyncCompileTests.cpp)
    target_compile_features(OpenRenderGraphAsyncCompileTests PRIVATE cxx_std_23)
    target_include_directories(OpenRenderGraphAsyncCompileTests PRIVATE include)
    target_link_libraries(OpenRenderGraphAsyncCompileTests PRIVATE
        OpenRenderGraph BasicTelemetry::Core BasicTelemetry::Tracy
        BasicRHI::BasicRHI ${OPENRENDERGRAPH_SPDLOG_TARGET})
    target_compile_definitions(OpenRenderGraphAsyncCompileTests PRIVATE NOMINMAX)
    _org_provide_backend_runtime(OpenRenderGraphAsyncCompileTests)
    add_test(NAME OpenRenderGraphAsyncCompileTests COMMAND OpenRenderGraphAsyncCompileTests)
    if(OPENRENDERGRAPH_ENABLE_GPU_LEDGER)
    # The GPU memory ledger's checks and report, fed synthetic tap calls: no device.
    add_executable(OpenRenderGraphGpuMemoryLedgerTests tests/GpuMemoryLedgerTests.cpp)
    target_compile_definitions(OpenRenderGraphGpuMemoryLedgerTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_include_directories(OpenRenderGraphGpuMemoryLedgerTests PRIVATE src/include)
    if(MSVC)
        target_compile_options(OpenRenderGraphGpuMemoryLedgerTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphGpuMemoryLedgerTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI)
    if(BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphGpuMemoryLedgerTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphGpuMemoryLedgerTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphGpuMemoryLedgerTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphGpuMemoryLedgerTests COMMAND OpenRenderGraphGpuMemoryLedgerTests)
    # The same mistakes made on a device, through the tap.
    if(BASICRHI_ENABLE_VULKAN)
        add_test(NAME OpenRenderGraphGpuMemoryLedgerTests.Vulkan COMMAND OpenRenderGraphGpuMemoryLedgerTests --device vulkan)
    endif()
    if(BASICRHI_ENABLE_D3D12)
        add_test(NAME OpenRenderGraphGpuMemoryLedgerTests.D3D12 COMMAND OpenRenderGraphGpuMemoryLedgerTests --device d3d12)
        add_test(NAME OpenRenderGraphGpuMemoryLedgerTests.Slots COMMAND OpenRenderGraphGpuMemoryLedgerTests --slots)
    endif()
    endif()
    if(_org_d3d12_tests)
    add_executable(OpenRenderGraphExternalResourceTests tests/ExternalResourceTests.cpp tests/RuntimeTests.cpp tests/ExternalClientTests.cpp tests/FrameRetirementTests.cpp tests/BindingOwnershipTests.cpp tests/ProgramVersionTests.cpp tests/RebindingGpuTests.cpp tests/RelocationTests.cpp tests/RunGateTests.cpp tests/LatchBlockTests.cpp)
    target_include_directories(OpenRenderGraphExternalResourceTests PRIVATE src/include)
    target_compile_definitions(OpenRenderGraphExternalResourceTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(WIN32 AND BASICRHI_ENABLE_STREAMLINE)
        # BasicRHI is a static library and its D3D12 object references the
        # Streamline C API. Standalone tests do not load the host interposer,
        # so provide the same no-op symbols as the BasicRHI smoke test.
        target_sources(OpenRenderGraphExternalResourceTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphExternalResourceTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(MSVC)
        target_compile_options(OpenRenderGraphExternalResourceTests PRIVATE /utf-8 /bigobj)
    endif()
    target_link_libraries(OpenRenderGraphExternalResourceTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI d3d12 dxgi d3dcompiler)
    if(WIN32 AND TARGET Pix::headers)
        find_library(OPENRENDERGRAPH_PIX_RUNTIME NAMES WinPixEventRuntime
            HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer" REQUIRED)
        target_link_libraries(OpenRenderGraphExternalResourceTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphExternalResourceTests COMMAND OpenRenderGraphExternalResourceTests)
    add_executable(OpenRenderGraphCopyQueueUploadTests tests/CopyQueueUploadServiceTests.cpp)
    target_include_directories(OpenRenderGraphCopyQueueUploadTests PRIVATE src/include)
    if(WIN32 AND BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphCopyQueueUploadTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphCopyQueueUploadTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(MSVC)
        target_compile_options(OpenRenderGraphCopyQueueUploadTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphCopyQueueUploadTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI d3d12 dxgi d3dcompiler)
    if(WIN32 AND TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphCopyQueueUploadTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphCopyQueueUploadTests COMMAND OpenRenderGraphCopyQueueUploadTests)
    add_executable(OpenRenderGraphVersionedResourceTests tests/VersionedResourceTests.cpp)
    target_include_directories(OpenRenderGraphVersionedResourceTests PRIVATE src/include)
    target_compile_definitions(OpenRenderGraphVersionedResourceTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(WIN32 AND BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphVersionedResourceTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphVersionedResourceTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(MSVC)
        target_compile_options(OpenRenderGraphVersionedResourceTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphVersionedResourceTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI d3d12 dxgi)
    if(WIN32 AND TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphVersionedResourceTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphVersionedResourceTests COMMAND OpenRenderGraphVersionedResourceTests)
    # Module bindings: a module's names mapped to a host's resources, anchors and epochs (WARP).
    add_executable(OpenRenderGraphModuleBindingsTests tests/ModuleBindingsTests.cpp)
    target_compile_features(OpenRenderGraphModuleBindingsTests PRIVATE cxx_std_23)
    target_include_directories(OpenRenderGraphModuleBindingsTests PRIVATE src/include)
    target_compile_definitions(OpenRenderGraphModuleBindingsTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(WIN32 AND BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphModuleBindingsTests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphModuleBindingsTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(MSVC)
        target_compile_options(OpenRenderGraphModuleBindingsTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphModuleBindingsTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI d3d12 dxgi)
    if(WIN32 AND TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphModuleBindingsTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphModuleBindingsTests COMMAND OpenRenderGraphModuleBindingsTests)
    add_custom_target(OpenRenderGraphOffscreenTests DEPENDS OpenRenderGraphExternalResourceTests)
    if(WIN32)
        # Keep the offscreen suite runnable from its build directory without a
        # deployed renderer or MO2 runtime directory on PATH.
        _org_copy_pix_runtime(OpenRenderGraphExternalResourceTests)
        foreach(runtime_dll
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer/dxcompiler.dll"
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer/dxil.dll"
            "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer/hlsl.dll")
            if(EXISTS "${runtime_dll}")
                add_custom_command(TARGET OpenRenderGraphExternalResourceTests POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${runtime_dll}"
                        "$<TARGET_FILE_DIR:OpenRenderGraphExternalResourceTests>")
            endif()
        endforeach()
    endif()
    # The range pool on a device: sizes, uploads, when ranges and pages go, moves, and their end at every moment.
    add_executable(OpenRenderGraphRangePoolTests tests/RangePoolTests.cpp)
    target_compile_definitions(OpenRenderGraphRangePoolTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_include_directories(OpenRenderGraphRangePoolTests PRIVATE src/include)
    if(MSVC)
        target_compile_options(OpenRenderGraphRangePoolTests PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphRangePoolTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI)
    if(BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphRangePoolTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphRangePoolTests PRIVATE Streamline::headers)
        endif()
    endif()
    if(TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphRangePoolTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    add_test(NAME OpenRenderGraphRangePoolTests COMMAND OpenRenderGraphRangePoolTests)
    add_test(NAME OpenRenderGraphRangePoolTestsD3D12 COMMAND OpenRenderGraphRangePoolTests --backend d3d12)
    set_tests_properties(OpenRenderGraphRangePoolTests OpenRenderGraphRangePoolTestsD3D12 PROPERTIES SKIP_RETURN_CODE 77)
    # What moving buffers costs a frame, on a real device with a window. Run by hand.
    add_executable(OpenRenderGraphMoverBenchmark tests/MoverBenchmark.cpp)
    target_compile_definitions(OpenRenderGraphMoverBenchmark PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_include_directories(OpenRenderGraphMoverBenchmark PRIVATE src/include)
    if(MSVC)
        target_compile_options(OpenRenderGraphMoverBenchmark PRIVATE /utf-8)
    endif()
    target_link_libraries(OpenRenderGraphMoverBenchmark PRIVATE OpenRenderGraph BasicRHI::BasicRHI)
    if(BASICRHI_ENABLE_STREAMLINE)
        target_sources(OpenRenderGraphMoverBenchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
        if(TARGET Streamline::headers)
            target_link_libraries(OpenRenderGraphMoverBenchmark PRIVATE Streamline::headers)
        endif()
    endif()
    if(TARGET Pix::headers)
        target_link_libraries(OpenRenderGraphMoverBenchmark PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
    endif()
    endif() # _org_d3d12_tests
    add_executable(OpenRenderGraphContributorHeaderC tests/ContributorHeaderCompile.c)
    set_target_properties(OpenRenderGraphContributorHeaderC PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
    target_include_directories(OpenRenderGraphContributorHeaderC PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "$<TARGET_PROPERTY:BasicRHI::BasicRHI,INTERFACE_INCLUDE_DIRECTORIES>")
    add_test(NAME OpenRenderGraphContributorHeaderC COMMAND OpenRenderGraphContributorHeaderC)
    if(WIN32)
        # A contributor module (samples/ContributorSample.cpp), against the C header alone: a host's in-game check loads it.
        add_library(ORGContributorSample SHARED samples/ContributorSample.cpp)
        target_compile_features(ORGContributorSample PRIVATE cxx_std_20)
        target_include_directories(ORGContributorSample PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "$<TARGET_PROPERTY:BasicRHI::BasicRHI,INTERFACE_INCLUDE_DIRECTORIES>")
    endif()
    # Contributor modules in DLLs of their own (docs/contributor-dll.md), in C against the C headers, and a host that loads and
    # unloads them (WARP). The sample's shader needs a DXC that makes DXIL.
    if(WIN32 AND BASICRHI_ENABLE_D3D12)
        find_program(OPENRENDERGRAPH_DXC_EXECUTABLE dxc HINTS "$ENV{VULKAN_SDK}/Bin" DOC "DXC that compiles the contributor module sample's shader to DXIL")
    endif()
    if(WIN32 AND BASICRHI_ENABLE_D3D12 AND OPENRENDERGRAPH_DXC_EXECUTABLE)
        set(_org_sample_shader "${CMAKE_CURRENT_BINARY_DIR}/samples/ContributorModuleSampleShader.h")
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/samples")
        add_custom_command(OUTPUT "${_org_sample_shader}"
            COMMAND "${OPENRENDERGRAPH_DXC_EXECUTABLE}" -nologo -T cs_6_6 -E main -Vn g_shader -Fh "${_org_sample_shader}"
                "${CMAKE_CURRENT_SOURCE_DIR}/samples/ContributorModuleSample.hlsl"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/samples/ContributorModuleSample.hlsl"
            COMMENT "Compiling the contributor module sample's shader" VERBATIM)
        function(_org_contributor_module target)
            add_library(${target} SHARED ${ARGN})
            set_target_properties(${target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON
                RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:OpenRenderGraphContributorModuleTests>")
            target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
                "$<TARGET_PROPERTY:BasicRHI::BasicRHI,INTERFACE_INCLUDE_DIRECTORIES>")
            add_dependencies(OpenRenderGraphContributorModuleTests ${target})
        endfunction()
        add_executable(OpenRenderGraphContributorModuleTests tests/ContributorModuleTests.cpp)
        _org_contributor_module(ORGContributorModuleSample samples/ContributorModuleSample.c "${_org_sample_shader}")
        target_include_directories(ORGContributorModuleSample PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/samples")
        foreach(_refused NoEntry:NO_ENTRY OtherVersion:OTHER_VERSION RefusesHost:REFUSES_HOST SmallStruct:SMALL_STRUCT
                NoStart:NO_START StartFails:START_FAILS NotRegistered:NOT_REGISTERED)
            string(REPLACE ":" ";" _refused "${_refused}")
            list(GET _refused 0 _refused_name)
            list(GET _refused 1 _refused_define)
            _org_contributor_module(ORGContributor${_refused_name} tests/ContributorRefusedModule.c)
            target_compile_definitions(ORGContributor${_refused_name} PRIVATE REFUSED_${_refused_define})
        endforeach()
        add_dependencies(OpenRenderGraphContributorModuleTests ORGContributorSample)
        target_compile_features(OpenRenderGraphContributorModuleTests PRIVATE cxx_std_23)
        target_compile_definitions(OpenRenderGraphContributorModuleTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_include_directories(OpenRenderGraphContributorModuleTests PRIVATE src/include)
        if(MSVC)
            target_compile_options(OpenRenderGraphContributorModuleTests PRIVATE /utf-8)
        endif()
        target_link_libraries(OpenRenderGraphContributorModuleTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI d3d12 dxgi)
        if(BASICRHI_ENABLE_STREAMLINE)
            target_sources(OpenRenderGraphContributorModuleTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
            if(TARGET Streamline::headers)
                target_link_libraries(OpenRenderGraphContributorModuleTests PRIVATE Streamline::headers)
            endif()
        endif()
        if(TARGET Pix::headers)
            target_link_libraries(OpenRenderGraphContributorModuleTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
            _org_copy_pix_runtime(OpenRenderGraphContributorModuleTests)
        endif()
        add_test(NAME OpenRenderGraphContributorModuleTests COMMAND OpenRenderGraphContributorModuleTests)
        set_tests_properties(OpenRenderGraphContributorModuleTests PROPERTIES TIMEOUT 60)
    endif()
    add_executable(OpenRenderGraphContributorRegistryTests tests/ContributorRegistryTests.cpp)
    target_compile_features(OpenRenderGraphContributorRegistryTests PRIVATE cxx_std_23)
    target_link_libraries(OpenRenderGraphContributorRegistryTests PRIVATE OpenRenderGraph)
    _org_provide_backend_runtime(OpenRenderGraphContributorRegistryTests)
    add_test(NAME OpenRenderGraphContributorRegistryTests COMMAND OpenRenderGraphContributorRegistryTests)

	add_executable(OpenRenderGraphDeviceRegistryTests tests/DeviceRegistryTests.cpp)
	target_link_libraries(OpenRenderGraphDeviceRegistryTests PRIVATE OpenRenderGraph::OpenRenderGraph)
	_org_provide_backend_runtime(OpenRenderGraphDeviceRegistryTests)
	add_test(NAME OpenRenderGraphDeviceRegistryTests COMMAND OpenRenderGraphDeviceRegistryTests)
    # Persistent execution on an adopted host VkDevice (DXVK embedding model).
    if(BASICRHI_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../BasicRHI/cmake/BasicRHIShaderFlags.cmake")
        include("${CMAKE_CURRENT_LIST_DIR}/../BasicRHI/cmake/BasicRHIShaderFlags.cmake")
        if(BASICRHI_DXC_EXECUTABLE)
            set(_org_persistent_write_spv "${CMAKE_CURRENT_BINARY_DIR}/test_shaders/PersistentHostWrite.spv")
            basicrhi_compile_spirv(OUTPUT "${_org_persistent_write_spv}"
                SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/PersistentHostWrite.hlsl"
                ENTRY main PROFILE cs_6_6)
            add_executable(OpenRenderGraphPersistentVulkanHostTests tests/PersistentVulkanHostTests.cpp tests/FrameRetirementTests.cpp tests/BindingOwnershipTests.cpp
                tests/ContributorHostTests.cpp tests/RebindingGpuTests.cpp tests/RelocationTests.cpp tests/FramePlacementTests.cpp "${_org_persistent_write_spv}")
            target_compile_features(OpenRenderGraphPersistentVulkanHostTests PRIVATE cxx_std_23)
            target_include_directories(OpenRenderGraphPersistentVulkanHostTests PRIVATE src/include)
            target_compile_definitions(OpenRenderGraphPersistentVulkanHostTests PRIVATE NOMINMAX
                ORG_TEST_PERSISTENT_WRITE_SPV="${_org_persistent_write_spv}")
            if(MSVC)
                target_compile_options(OpenRenderGraphPersistentVulkanHostTests PRIVATE /utf-8)
            endif()
            target_link_libraries(OpenRenderGraphPersistentVulkanHostTests PRIVATE OpenRenderGraph BasicRHI::BasicRHI)
            if(WIN32 AND TARGET Streamline::headers)
                # BasicRHI references the Streamline C API; this test does not load the interposer.
                target_sources(OpenRenderGraphPersistentVulkanHostTests PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
                target_link_libraries(OpenRenderGraphPersistentVulkanHostTests PRIVATE Streamline::headers)
            elseif(WIN32 AND BASICRHI_STREAMLINE_HEADERS_DIR AND EXISTS "${BASICRHI_STREAMLINE_HEADERS_DIR}/sl.h")
                # Headers by path (an embedding host's submodule): the same stubs.
                target_sources(OpenRenderGraphPersistentVulkanHostTests PRIVATE
                    "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRHI/tests/StreamlineStubs.cpp")
                target_include_directories(OpenRenderGraphPersistentVulkanHostTests PRIVATE "${BASICRHI_STREAMLINE_HEADERS_DIR}")
            endif()
            if(WIN32 AND TARGET Pix::headers)
                find_library(OPENRENDERGRAPH_PIX_RUNTIME NAMES WinPixEventRuntime
                    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../BasicRenderer" REQUIRED)
                target_link_libraries(OpenRenderGraphPersistentVulkanHostTests PRIVATE "${OPENRENDERGRAPH_PIX_RUNTIME}")
                _org_copy_pix_runtime(OpenRenderGraphPersistentVulkanHostTests)
            endif()
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests COMMAND OpenRenderGraphPersistentVulkanHostTests)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Async COMMAND OpenRenderGraphPersistentVulkanHostTests async)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Reuse COMMAND OpenRenderGraphPersistentVulkanHostTests reuse)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Revision COMMAND OpenRenderGraphPersistentVulkanHostTests revision)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Segment COMMAND OpenRenderGraphPersistentVulkanHostTests segment)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.External COMMAND OpenRenderGraphPersistentVulkanHostTests external)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.AsyncOpen COMMAND OpenRenderGraphPersistentVulkanHostTests async open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Inline COMMAND OpenRenderGraphPersistentVulkanHostTests inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.AsyncInline COMMAND OpenRenderGraphPersistentVulkanHostTests async inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.AsyncOpenInline COMMAND OpenRenderGraphPersistentVulkanHostTests async open inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.ReuseInline COMMAND OpenRenderGraphPersistentVulkanHostTests reuse inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.RevisionInline COMMAND OpenRenderGraphPersistentVulkanHostTests revision inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.RevisionOpenInline COMMAND OpenRenderGraphPersistentVulkanHostTests revision open inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.LateGate COMMAND OpenRenderGraphPersistentVulkanHostTests revision late-gate)
            set_tests_properties(OpenRenderGraphPersistentVulkanHostTests.LateGate PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.LateGateGroup COMMAND OpenRenderGraphPersistentVulkanHostTests hold late-gate)
            set_tests_properties(OpenRenderGraphPersistentVulkanHostTests.LateGateGroup PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Split COMMAND OpenRenderGraphPersistentVulkanHostTests split)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SplitOpen COMMAND OpenRenderGraphPersistentVulkanHostTests split open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Stream COMMAND OpenRenderGraphPersistentVulkanHostTests stream)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StreamOpen COMMAND OpenRenderGraphPersistentVulkanHostTests stream open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StreamHome COMMAND OpenRenderGraphPersistentVulkanHostTests stream open home)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Built COMMAND OpenRenderGraphPersistentVulkanHostTests built)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.BuiltOpen COMMAND OpenRenderGraphPersistentVulkanHostTests built open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Arena COMMAND OpenRenderGraphPersistentVulkanHostTests arena)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Hold COMMAND OpenRenderGraphPersistentVulkanHostTests hold)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Several COMMAND OpenRenderGraphPersistentVulkanHostTests several)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SeveralSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests several sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Placement COMMAND OpenRenderGraphPersistentVulkanHostTests placement)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StagedPlacement COMMAND OpenRenderGraphPersistentVulkanHostTests staged-placement)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StagedPlacementKept COMMAND OpenRenderGraphPersistentVulkanHostTests staged-placement kept)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StagedPlacementSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests staged-placement kept sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SyncReuse COMMAND OpenRenderGraphPersistentVulkanHostTests sync-reuse)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SyncReuseInline COMMAND OpenRenderGraphPersistentVulkanHostTests sync-reuse inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SyncSubmitInline COMMAND OpenRenderGraphPersistentVulkanHostTests sync-submit inline)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.PlacementSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests placement sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SharedRebuildSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests shared-rebuild sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.BuiltSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests built sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SegmentSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests segment sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.RetiredSyncSubmit COMMAND OpenRenderGraphPersistentVulkanHostTests retired sync-submit)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.SharedRebuild COMMAND OpenRenderGraphPersistentVulkanHostTests shared-rebuild)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Staged COMMAND OpenRenderGraphPersistentVulkanHostTests staged)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.StagedVersions COMMAND OpenRenderGraphPersistentVulkanHostTests staged versions)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Declined COMMAND OpenRenderGraphPersistentVulkanHostTests declined)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.DeclinedVersioned COMMAND OpenRenderGraphPersistentVulkanHostTests declined versioned)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.LowScore COMMAND OpenRenderGraphPersistentVulkanHostTests low-score)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Leases COMMAND OpenRenderGraphPersistentVulkanHostTests leases)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.LeasesOpen COMMAND OpenRenderGraphPersistentVulkanHostTests leases open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.LeasesWide COMMAND OpenRenderGraphPersistentVulkanHostTests leases-wide)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.ReuseOpen COMMAND OpenRenderGraphPersistentVulkanHostTests reuse open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.RevisionOpen COMMAND OpenRenderGraphPersistentVulkanHostTests revision open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.ExternalOpen COMMAND OpenRenderGraphPersistentVulkanHostTests external open)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Contributor COMMAND OpenRenderGraphPersistentVulkanHostTests contributor)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Rebinding COMMAND OpenRenderGraphPersistentVulkanHostTests rebinding)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Relocation COMMAND OpenRenderGraphPersistentVulkanHostTests relocation)
            add_test(NAME OpenRenderGraphPersistentVulkanHostTests.Pipelines COMMAND OpenRenderGraphPersistentVulkanHostTests pipelines)
            set_tests_properties(OpenRenderGraphPersistentVulkanHostTests OpenRenderGraphPersistentVulkanHostTests.Async
                OpenRenderGraphPersistentVulkanHostTests.Reuse OpenRenderGraphPersistentVulkanHostTests.Revision
                OpenRenderGraphPersistentVulkanHostTests.AsyncOpen OpenRenderGraphPersistentVulkanHostTests.ReuseOpen
                OpenRenderGraphPersistentVulkanHostTests.RevisionOpen OpenRenderGraphPersistentVulkanHostTests.ExternalOpen
                OpenRenderGraphPersistentVulkanHostTests.Contributor OpenRenderGraphPersistentVulkanHostTests.Rebinding
                OpenRenderGraphPersistentVulkanHostTests.Pipelines OpenRenderGraphPersistentVulkanHostTests.Inline
                OpenRenderGraphPersistentVulkanHostTests.AsyncInline OpenRenderGraphPersistentVulkanHostTests.AsyncOpenInline
                OpenRenderGraphPersistentVulkanHostTests.ReuseInline OpenRenderGraphPersistentVulkanHostTests.RevisionInline
                OpenRenderGraphPersistentVulkanHostTests.RevisionOpenInline PROPERTIES TIMEOUT 60)
            set_tests_properties(OpenRenderGraphPersistentVulkanHostTests.SyncSubmit OpenRenderGraphPersistentVulkanHostTests.SyncSubmitInline
                OpenRenderGraphPersistentVulkanHostTests.PlacementSyncSubmit OpenRenderGraphPersistentVulkanHostTests.SharedRebuildSyncSubmit
                OpenRenderGraphPersistentVulkanHostTests.BuiltSyncSubmit OpenRenderGraphPersistentVulkanHostTests.SegmentSyncSubmit
                OpenRenderGraphPersistentVulkanHostTests.RetiredSyncSubmit OpenRenderGraphPersistentVulkanHostTests.StagedPlacementSyncSubmit
                OpenRenderGraphPersistentVulkanHostTests.Relocation
                PROPERTIES TIMEOUT 120)

        endif()
    endif()
    if(WIN32 AND BASICRENDERER_TEST_RUNTIME_DIR)
        set_tests_properties(
            OpenRenderGraphAsyncCompileTests
            OpenRenderGraphContributorHeaderC
            OpenRenderGraphContributorRegistryTests
            OpenRenderGraphDeviceRegistryTests
            PROPERTIES
                WORKING_DIRECTORY "${BASICRENDERER_TEST_RUNTIME_DIR}"
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${BASICRENDERER_TEST_RUNTIME_DIR}")
    endif()
    if(_org_d3d12_tests)
        set_tests_properties(OpenRenderGraphExternalResourceTests PROPERTIES
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:OpenRenderGraphExternalResourceTests>"
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:OpenRenderGraphExternalResourceTests>")
        if(WIN32 AND BASICRENDERER_TEST_RUNTIME_DIR)
            set_tests_properties(OpenRenderGraphExternalResourceTests PROPERTIES
                WORKING_DIRECTORY "${BASICRENDERER_TEST_RUNTIME_DIR}"
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${BASICRENDERER_TEST_RUNTIME_DIR}")
        endif()
    endif()
endif()

install(TARGETS OpenRenderGraph
    EXPORT OpenRenderGraphTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

install(EXPORT OpenRenderGraphTargets
    FILE OpenRenderGraphTargets.cmake
    NAMESPACE OpenRenderGraph::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/OpenRenderGraph"
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/OpenRenderGraphConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/OpenRenderGraphConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/OpenRenderGraphConfig.cmake"
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/OpenRenderGraph"
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/OpenRenderGraphConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/OpenRenderGraphConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/OpenRenderGraph"
)
