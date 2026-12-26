# GPU memory ledger

`org::GpuMemoryLedger` (`include/OpenRenderGraph/GpuMemoryLedger.h`) keeps one table of who holds which GPU memory. For every heap
it records which resource occupies which bytes, and which submission last used each occupant on which queue. It checks uses
against that table. When the device is lost or the GPU stalls, it writes a report of what the stuck work touched. It makes no
allocation decision, and nothing waits on it.

It is a debugging tool, and only builds that ask for it have it.

## Builds

| Option | What it builds |
|---|---|
| `OPENRENDERGRAPH_ENABLE_GPU_LEDGER` (default OFF) | the ledger, and BasicRHI's tap. Defines `ORG_ENABLE_GPU_LEDGER` |
| `BASICRHI_ENABLE_MEMORY_TAP` (default OFF; the option above turns it on) | the tap: `rhi_memory_tap.h`, the backends' tap functions and their data in resources and lists |

Without them nothing is left: no call, no branch and no member. Owners and hosts use the ledger through
`OpenRenderGraph/GpuLedger.h`, whose functions are empty then; `NoteOwner` takes a function that makes the name, so the name is
not made either. The backends call functions of `rhi_vulkan_memory_tap.inl` and `rhi_dx12_memory_tap.inl`, which are empty too.

A build with the ledger that does not turn it on (`ORG_GPU_LEDGER` unset) pays one test of a member or a global at each of those calls.

## Where the data comes from

BasicRHI reports memory through `rhi::MemoryTap` (`rhi_memory_tap.h`). The tap is a set of plain callbacks, and BasicRHI holds no
policy about them.

| Callback | When |
|---|---|
| `SpaceCreated` / `SpaceFreed` | a heap is made or released (D3D12 heaps, Vulkan device memory) |
| `AllocatorRange` | the allocator hands out or takes back a range of a heap block, whatever the allocation's margin |
| `Placed` | a placed or committed resource is made, with its space, offset, size, kind and content lifetime |
| `Freed` / `Renamed` | a resource goes, or gets its debug name |
| `Submitted` | a queue submission: a reference to each list's recording |
| `Report` | a device loss or a GPU stall: the lists that did not finish, and a readback function |

Ids are `rhi::MemoryObjectId` (resource handles) and `rhi::MemorySpaceId` (heap handles). Both keep the handle's generation, so
an id is never reused.

A **recording** (`rhi::MemoryRecording`) is what one command list touched since its reset. The list writes it on its recording
thread, with no lock. It holds the objects the list references, the ranges it reads as indirect arguments and constants, its debug
labels and, at the stream level, every barrier and target in record order. A submission copies nothing: it hands over counted
references, and a kept list submitted again hands over the same recording. A list that is reset while someone still holds its
recording takes another one from a pool.

The levels (`rhi::MemoryTapLevel`) set how much is recorded. **Bakes** records objects and reads. **Stream** adds every barrier,
render target and depth target, with flags: discard, texture, target, initializes, writes, and no-access-before.

## Threads and data

Each tap call adds one event to a lock-free list and returns. The ledger's thread takes the events every 4 ms, in the order of the
calls, and updates the table. So the submitting threads do no work per resource, take no lock and format no text. Each placement and
free carries the queues' completed values from when it was made, so the later look decides the same.

The table finds an occupant by its handle's index, in an array. An occupant lists the others that share its bytes, so a check looks
at those only. A resource with memory of its own shares with nobody; its uses are followed because a free while it is in flight, or
a use after the free, is a mistake there too.

`GpuRangeTable` (`include/OpenRenderGraph/GpuRangeTable.h`) is the part that is cheap enough for every build, should one need it: the
ranges handed out in each heap with their owners, and the newest point submitted to each queue. An allocation or a free costs one
write, and a submission one number. It can say when memory freed now will be out of use (every queue past its newest point). It
cannot say when a range was last used, which only the observing part knows. The ledger holds the only table today.

## Switches

| Switch | Values |
|---|---|
| `ORG_GPU_LEDGER` | 0 (default) off. 1: the table, the last uses and the loss/stall report. 2: adds the use stream and the checks (cs-test's default for runs that are not timing runs) |
| `ORG_GPU_LEDGER_HANDLES` | with level 2: recordings also note every descriptor their passes declared, for the `DeadHandle` check. Off by default |
| `ORG_GPU_LEDGER_FATAL` | the first finding writes a report and ends the process |
| `ORG_GPU_LEDGER_STRICT_CREATE` | a resource made over bytes whose previous occupant may still be in use on the GPU writes a report and ends the process |
| `ORG_GPU_LEDGER_HISTORY` | submissions kept per queue for the report (default 64) |
| `ORG_GPU_LEDGER_SELFTEST` | at start, makes one of each mistake on a small heap of its own and logs how many kinds were found |

With `FATAL` or `STRICT_CREATE` each call does its checks itself, on its own thread, so the process ends in the faulty create or
free, or before the faulty lists reach the GPU. That costs those threads what the ledger's thread does otherwise. By default a
finding is only logged, a few milliseconds after the mistake.

The host installs the ledger with `gpu_ledger::Install(folder)` before it makes a device. Community Shaders does so in
`RenderGraph::InstallOrgSwitches` (build option `CS_GPU_LEDGER`). Its guest mode adopts DXVK's device, so there the ledger does not
know the resources DXVK made earlier.

## Checks (level 2)

A use counts as "in flight" when its submission point on its queue is past that queue's completed value. Each queue is compared
on its own.

| Check | Finds |
|---|---|
| `CreatedInFlight` | a resource placed over bytes whose previous occupant is in flight, and first used where no one queue orders the two |
| `SameCall` | two occupants of the same bytes in one barrier call of one list, which cannot both be valid |
| `FirstUseUninitialized` | a texture's first use keeps contents (no discard and does not initialize) over bytes another occupant used, or a D3D12 discard with sync NONE while another occupant of the bytes is used in the same submission and queue |
| `StaleContents` | a History, Persistent or Static resource used without a discard after another occupant used its bytes |
| `Interleave` | a barrier that keeps contents after another occupant used the bytes since this one's last use |
| `FreedInFlight` | a resource, range or heap given back while its last use is in flight, or a heap released under a live occupant |
| `StaleBake` | a submitted list that touches a resource already freed, or whose heap is gone, also a kept list recorded before the free |
| `DeadHandle` | with `ORG_GPU_LEDGER_HANDLES`: a submitted list reads a descriptor whose resource is freed, or that named another resource than the pass declared |

Placing a resource touches no memory, so `CreatedInFlight` waits for its first use. On the only queue the previous occupant was
still in flight on, the queue orders the two: that is counted (`createsOrdered`) and is no finding. Any other first use is one
(`createsCrossQueue`). `ORG_GPU_LEDGER_STRICT_CREATE` reports at the placement instead, to stop in the create.

A freed occupant's last use stays visible to these checks until a later use covers its bytes. The newest 8192 freed resources
are kept. Each check logs its first 200 findings as `[GPULEDGER] <check> #n: ...`, and the census counts all of them. The ledger's
thread logs a stats line with the count per check (in the order of the table above) within a second of a new finding;
cs-test reads the last one into the run's result (`gpu_ledger`) and summary line.

A heap released under a live occupant is not a finding by itself: a D3D12 placed resource keeps its heap alive, and Vulkan only
forbids using an object whose memory is gone. The occupant is marked, and a later use of it is a `StaleBake` finding.

### Dead handles

A shader finds its textures by descriptor indices in its constants, so neither the API nor the backend can say which ones a list
reads. A stale index reads freed memory: D3D12 may remove the device much later, and Vulkan may say nothing at all.

With `ORG_GPU_LEDGER_HANDLES`, a pass's recording context gives the backend the slots of all the views the pass declared, with the
resource each one should name (`rhi::NoteDescriptors`). The backend looks up which resource each slot's view was made for and puts
both into the recording. D3D12 looks it up at the list's first submission, and again at every later one. Vulkan looks it up at the
recording. The ledger checks them at every submission of the list. A finding reads:

```
[GPULEDGER] handle of a dead resource #1: pass 'sky.apply' in list 'Main' (recording 812, submitted before) submission #4031 q0
reads binding 3 through slot 19745, which named 'Depth' 0x8000000700000123 ... FREED ..., released before this submission;
the live resource of that name: 'Depth' 0x8000000800000123 ...
```

- The binding is the view's place among the pass's declared views, from 0. The views declared through a resolver group follow.
- "submitted before" is a kept list whose texture went away; "first submission" is a list that was stale when it was recorded, or
  whose texture went between its recording and its submission.
- The resource's id has the handle's generation in its upper half, so two versions of one texture differ there.
- "the pass declared ..." follows when the slot was made for another resource than the pass's.

The resource is compared, never only the slot's number. That matters for the driver workaround in
`OpenRenderGraph/DriverWorkarounds.h`, where a texture's next version takes over its slots: an old list would then read a live
texture through a slot number that is still right, and it is a finding all the same. A list that is recorded before the slots are
written is no finding, because D3D12 looks the slots up at the submission.

The check does not see handles that a pass gets from elsewhere and pushes as plain numbers, descriptors that a shader reads from a
buffer, or passes that are not typed passes. On Vulkan it does not see a descriptor that is overwritten after the recording while its
resource lives on. It says what the CPU asked for, not what the GPU read.

The choice is made once, when the ledger is installed. A recorded pass and, on D3D12, each push of root constants then test one
flag; a kept list that is only submitted again tests nothing, and no draw does. Builds without the ledger have none of it.

## Reports

`GpuLedger-<n>.json` is written next to the log, at most 8 per process. One is written:

- on a device loss, inside `rhi::DeviceLossReportScope`, which DRED's and Aftermath's waits also see;
- on a GPU stall, when the host's watchdog calls `rhi::dx12::DumpTimelineHistories`;
- on a fatal finding.

The report holds:

- why it was written;
- every space, with its kinds, occupants and owner names;
- the recent events (placements and frees, with progress);
- each queue's history of submissions;
- the findings;
- the census;
- the newest point submitted to each queue;
- for each stuck list, the resources it touches with every occupant's range, generation and state, then the other occupants of those
  ranges over the history, with their findings;
- with `ORG_GPU_LEDGER_HANDLES` on D3D12, the root constants that the stuck pass set (`passes`): each word, beside the pass's declared
  views with their slots and the up to 8 newest other slots each view had. Constants set inside a bundle or a secondary list are
  missing. A word that equals a slot may still be an offset or a count;
- GPU readbacks of the stuck pass's indirect arguments, constant buffers and push-index blocks. The readbacks are made on the copy
  queue and wait at most two seconds. A backend that cannot read back says so in the report.

Owners name their ranges with `gpu_ledger::NoteOwner`: "FramePlacement block ...", "FrameAliasArena block ...",
"AliasPool ...". The report shows those names next to the resources.

## Cost

With the ledger on, recording a command adds one entry to the list's recording, and a submission one event. `GetCensus()` reports
the time spent in the submissions' tap calls (`tapNanoseconds`) and on the ledger's thread (`checkerNanoseconds`), and the stats log
line has both. Community Shaders lists the table's size in its holder census as `ORG.GpuLedger.Occupants` and
`ORG.GpuLedger.Freed`.

## Tests

`OpenRenderGraphGpuMemoryLedgerTests` (`tests/GpuMemoryLedgerTests.cpp`) drives the tap calls directly. It has a positive and a
negative case for each check, and tests of recordings, threads, the settings that end the process, the range table and the report.
With `--device vulkan` or `--device d3d12` it runs the self-test on a real device: every kind of mistake, through the backend's tap.
`BasicRHIMemoryTapSmoke` checks on both backends that a device reports spaces, placements, recordings, uses and frees.
