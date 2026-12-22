# Contributor DLLs

A module outside the host can add resources and passes to the host's render graph through a C ABI, without linking
OpenRenderGraph. This page says how to write such a module, how a host loads and unloads it, what works, and what is
missing.

| Header | For | What |
|---|---|---|
| `OpenRenderGraph/ContributorAPI.h` | module | The ABI, version 2: a C table, and the structures it takes. Uses `ORGTypes.h` and BasicRHI's `rhi_c.h`, nothing else. |
| `OpenRenderGraph/ContributorModule.h` | module | The one export of a DLL that a host loads from a file. |
| `OpenRenderGraph/ContributorHost.h` | host (C++) | The graph side of the ABI: the table, and the extension that adds the contributors' passes. |
| `OpenRenderGraph/ContributorLoader.h` | host (C++) | `LoadedContributor`: loads, checks, starts, stops and unloads a module file. |

For a module that is built from source with its host, write an extension instead (`IRenderGraphExtension`,
[module-bindings.md](module-bindings.md)). It has everything the graph has.

## Two ways in

- **The host loads the module.** The DLL exports `ORG_GetContributorModule`, and the host uses `LoadedContributor`.
  `samples/ContributorModuleSample.c` is one, in C.
- **Something else loads it** (an SKSE plugin, for example). The DLL finds the host module's exported
  `ORG_GetRenderGraphAPI` with `GetProcAddress` and registers by itself. `samples/ContributorSample.cpp` is one. Such a
  module normally stays loaded for the life of the process.

Both use the same table and the same rules.

## Writing a module

`samples/ContributorModuleSample.c` shows all of this in one file.

1. **Describe the module.** `ORG_GetContributorModule(apiVersion, out)` refuses another `apiVersion`
   (`ORG_RG_E_UNSUPPORTED_VERSION`) and a small `out->structSize` (`ORG_RG_E_INVALID_ARGUMENT`), then fills in the
   structure.
2. **Start.** Copy the table: the pointer is valid only during the call. Get the pipeline service
   (`QueryService(ORG_PIPELINE_SERVICE_ID, ...)`), make pipelines from bytecode against its layouts, and call
   `RegisterContributor`. A start that fails must leave nothing registered.
3. **Declare**, in the `build` callback, at every structural build: `DeclareResource` for the module's own resources and
   `DeclarePass` for its passes. A pass lists its accesses, each under a binding number of the pass's choice. A resource id
   is one of the module's own or one of the host's exports (`GetExport`).
4. **Prepare**, once a frame per pass: read the bindings (bindless index, resource), and return an owned packet
   (`ORGPreparedPass`). `QueueBufferUpload` works here only.
5. **Record**, on any thread, maybe after the next frame was prepared: read only the packet and the record context, and
   record through the borrowed recorder. The recorder is valid only during the call. Barriers between passes come from the
   declared accesses.
6. **Stop**: free what the module holds, and end its threads.

Rules that decide whether the module can be unloaded:

- Callbacks come on any thread, several at once. `prepare` and `record` of one pass can overlap for different frames.
- Free a packet only in its `destroy`.
- Destroy pipelines in `stop`, and also in the contributor's `shutdown` callback. When the host shuts down first,
  `shutdown` is the last moment at which its device table exists. The host destroys pipelines the module leaves behind.
- Do not call the table from a thread of the module after `stop`.
- Do not let C++ exceptions leave a callback. Catch them and return an error.
- Give memory back with the allocator it came from. The host never frees the module's memory, or the other way round, so
  the two may use different C runtimes.

## Hosting

One `ContributorHost` exists per process, because the C table has no context.

```cpp
org::contributor::ContributorHost contributors({.id = "my.host", .device = device, .backend = backend,
    .anchors = {{"my.after-world", "After the world", "WorldComposite"}},
    .exports = {{"my.scene-color", "Scene colour", description, [&] { return sceneColor; }}},
    .graphicsLayout = graphicsLayout, .computeLayout = computeLayout, .extents = ..., .frame = ...});
graph.AddExtension("org.contributors", [&] { return contributors.CreateExtension(); });

// Every frame, on the owner thread:
contributors.Poll(graph);
graph.ExecuteFrame();
```

`frame` returns each pass's `ORGFrameInfo`. Give `frameIndex` from a count of the host's own: the preparation context's
`executionIndex` starts again with every graph that is built, so a module would see it go back after a rebuild.

For modules that find the host themselves, the hosting binary also exports the table:

```cpp
#define ORG_RENDER_GRAPH_HOST_EXPORTS
#include <OpenRenderGraph/ContributorHost.h>
ORGStatus ORG_RG_CALL ORG_GetRenderGraphAPI(uint32_t version, ORGRenderGraphAPI* out) {
    return org::contributor::ContributorHost::GetAPI(version, out);
}
```

### Loading

```cpp
org::contributor::LoadedContributor::Error error;
auto module = org::contributor::LoadedContributor::Load(path, &error);
if (!module) log(error.message);
```

`Load` refuses, with a reason and nothing left loaded: a file that does not load or has no `ORG_GetContributorModule`,
another ABI version, an incomplete description, and a `start` that fails or registers nothing. A module refuses a second
start itself, as the sample does. The module's passes join the graph at the build that the next `Poll` requests. Which files to load is the host's
choice.

Loading a DLL runs its code with the host's rights. The version checks catch mistakes, not malice.

### Unloading

A module can go once no graph, packet or callback uses its code. That is when its registration is
`ORG_RG_REGISTRATION_RETIRED`, and it takes a build and some frames:

```cpp
module->BeginUnload();            // unregisters it; the next Poll requests a build without its passes
// Every frame, on the owner thread, after Poll and ExecuteFrame:
if (module->TryUnload()) module.reset();  // retired: stop() ran, and the file is unloaded
```

- Keep running frames until `TryUnload` is true. No wait for the GPU is needed. The old graph and its packets go when their
  frames complete.
- At shutdown, destroy the `GraphHost`, then the `ContributorHost`, then unload the modules.
- A `LoadedContributor` that is destroyed too early leaves the file loaded and logs a warning. It never unloads code that
  may still be called.

### What ORG guarantees

- The module's code is not called again once the state is `RETIRED`. That includes `destroy` of the last packet and the
  `generationRetired` callback itself, on whichever thread they run.
- A generation retires after all its packets are destroyed.
- A contributor that unregisters while a build runs, from another thread or from its own build callback, stays
  `UNREGISTERING` until that build's passes are gone.
- Registration handles do not repeat in a process. A module left over from an earlier host cannot touch the next host's
  registrations.

`tests/ContributorModuleTests.cpp` checks these with real DLLs on WARP, and `tests/ContributorRegistryTests.cpp` checks the
states.

## What works today

- Render, compute and copy passes; automatic or forced queues; order against host anchors and other passes; host epochs.
- The module's own buffers and 2D textures, transient (aliased) or persistent, of a fixed size or relative to the render or
  output extent. Persistent ones keep their contents across builds while their description stays the same.
- Host resources as exports, readable or writable by flag.
- Compute, raster and mesh pipelines and command signatures from bytecode, against the host's bindless layouts.
- Draw, indexed draw, dispatch, mesh dispatch, indirect execution, and buffer and texture copies.
- Buffer uploads during preparation.
- Reuse of recordings, for passes that give an `invocationRevision`.

## Gaps

Ranked by what a first Community Shaders module would need. Its needs are in that repository's
`docs/development/cs-plugins-api.md`: an overlay after the world or after the UI, debug lines, post-processing passes, and
ImGui draw data with its textures. The first two entries, named slots and the recorder, are cheap and useful to any module.

| # | Gap | Today | Proposal |
|---|---|---|---|
| 1 | **Named slots** | An access gives a `descriptorIndex`, and the module pushes its own constants. HLSL that uses `ResourceDescriptorIndex(name)` (the module ABI of ORGModuleServices) does not work from C, so every module invents a binding scheme. | `slotName` in `ORGResourceAccessDesc`, passed to the graph's named uses, and a recorder entry `bind_module_pipeline(handle)` that calls `RecordingContext::BindComputePipeline` or `BindGraphicsPipeline`, which fill the slots as they do natively. The borrowed recorder's context must then carry the `RecordingContext`. |
| 2 | **Recorder: barriers, clears, render passes** | No UAV or buffer barrier inside a pass. `*_CLEAR` accesses clear once, before the callback. The host opens one render pass over all targets for the whole callback, so a module cannot choose load operations, change targets, or dispatch before it draws. No viewport, scissor, topology or debug events. | `basicrhi_c_borrowed_recorder_v2`, appended to v1: `uav_barrier`, `buffer_barrier(binding, before, after)`, `clear_uav_uint`/`clear_uav_float(binding, values)`, `set_primitive_topology`, `set_viewports`, `set_scissors`, `begin_pass(bindings, load operations, clear values)`, `end_pass`, `begin_event`, `end_event`. A pass flag opts out of the automatic render pass. |
| 3 | **One module's failure stays its own** | A `prepare` that fails, or an exception from it, fails the frame of the whole graph or epoch. One contributor with a wrong declaration (an access its resource does not allow, a duplicate id) fails the build of all contributors, optional ones too. | Compile each optional contributor apart, and leave out only the one that fails, as a missing dependency already does. When a prepare fails, record nothing for the pass, disable its contributor, and request a build without it. Report both through `GetDiagnostic`. |
| 4 | **Textures from the CPU** | `QueueBufferUpload` takes buffers only, during preparation only. A font atlas or an icon needs a buffer and a copy pass. | A texture upload for the module's own textures, first in preparation, then from any thread with an order before first use. Native async epochs need the second one too. |
| 5 | **Shaders for the host's backend** | Pipelines take bytecode. A module for hosts of both backends ships DXIL and SPIR-V, built with BasicRHI's flags and the host's root layout. | `org.modules.pipelines`, a C table over ORGModuleServices' `IModulePipelineService`: register a shader root; declare compute and graphics pipelines and command signatures from HLSL; request pipelines built on demand (`RequestPipeline`, bound once ready); build work graph programs. It returns handles that `bind_module_pipeline` takes. The host supplies it, because ORG does not depend on ORGModuleServices. |
| 6 | **Views and shapes** | One default view per access. `viewFormat`, `viewDimension` and `counterBinding` are checked, then ignored. Buffer views cover the whole buffer. The registry accepts 1D and 3D textures, but the host then leaves out the passes that use them. | Make the declared view, or refuse it. Add 3D textures, cube and typed views, and buffer ranges. |
| 7 | **Host services** | `QueryService` knows only `org.pipelines`. | A way for a host to register service tables by id and version with `ContributorHost`. ORGModuleServices or the host then offers settings, commands (already JSON text), readback (a callback with bytes and footprints), device information, shader interfaces and upscaler hints without a change to ORG. |
| 8 | **Host frame data** | `ORGHostSnapshot` is an untyped block named by `typeId`. | No change to the ABI. The host publishes a C header with its versioned structures, such as the camera. |
| 9 | **Work once per frame** | Nothing runs on the owner thread before preparation. | `ORGContributorDesc::frameUpdate(userData, frame)`, with uploads allowed there. |
| 10 | **Declarations that change alone** | A change of any access or size needs `RequestRebuild`, which compiles every contributor and rebuilds every graph of the host. | `ORGPassDesc::declarationChanged(userData)`, polled each frame and mapped to `IDynamicDeclaredResources`. Before that: rebuild only the epochs the contributor's passes are in. |
| 11 | **Manifests and bindings** | `after`, `before`, `epoch` and resource ids are the host's names, so a module is written for one host. | A manifest in `ORGContributorDesc` (imports with a required flag, anchors, epochs), a `ModuleBindings` per contributor in `ContributorHost::Desc`, and a query `IsImportBound(registration, logical)`. The export table becomes the target side of the bindings. |
| 12 | **Diagnostics and state** | `GetDiagnostic` covers builds and callbacks that throw, but a pass left out by the host is only in the log. `GetRuntimeInfo` leaves `framesInFlight` and both completion values at 0. ORG never calls `deviceLost`: the host must (`ContributorHost::Registry().NotifyDeviceLost`). | Fill them in, and record the left-out passes. |
| 13 | **Debug panels** | None. | A panel service has a small table, but ImGui in a DLL needs the host's context, its allocator and the same ImGui version. A plain layout for draw data avoids that. |
| 14 | **Named queues** | `ORGQueueAssignment` chooses a kind. | `RegisterQueue(registration, kind, name, manualOnly)` and `ORGPassDesc::queueName`. `RenderGraph::CreateQueue` must run before the graph's first execution, so a later registration waits for a new graph. |
| 15 | **Resources the module made** | A module cannot hand one in. | Follow 4 and 10 first. They cover growable buffers and streamed textures. |
| 16 | **Packet memory** | One heap allocation per packet, by the module. | `allocate`/`free` in the prepare context, from the graph's invocation arena. |
| 17 | **Ray tracing** | No dispatch or indirect trace, acceleration structure build or access, or ray tracing pipeline. | Wait for a module that needs it. A DXR-shaped table does not fit Vulkan, which needs a design of its own. |

New fields go at the end of a structure. The host today refuses a structure smaller than its own version of it, so before
the first addition it must learn to accept an older, smaller one and to use defaults for the rest. Otherwise every addition
is a new `ORG_RENDER_GRAPH_API_VERSION`.

Other limits:

- There is one `ContributorHost` per process, and its extension serves one graph at a time.
- Exports are resolved at each structural build. A host whose target changes from frame to frame exports a resource that
  follows it.
- Named slots will have the native cap. The module ABI gives a pipeline 64 slots
  (`NumResourceDescriptorIndicesRootConstants`, ORGModuleServices' `ModuleRootAbi.h`) after unused names are removed per entry
  point. The number of accesses a pass declares is not capped. A larger cap is a change of the module ABI, not of this one.
- A pass with an `invocationRevision` must not return `submitted`, `completed` or `abandoned`. The host refuses the packet.
