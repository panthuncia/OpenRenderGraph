# GPU memory ledger

`org::GpuMemoryLedger` (`include/OpenRenderGraph/GpuMemoryLedger.h`) keeps one table of GPU memory, and that table is read-only.
For every heap it records which resource occupies which bytes. It also records which submission last used each occupant, on
which queue, and how far each queue has completed. It checks uses against that table. When the device is lost or the GPU stalls,
it writes a report of what the stuck work touched. It makes no allocation decision, and nothing waits on it.

## Where the data comes from

BasicRHI reports memory through `rhi::MemoryTap` (`rhi_memory_tap.h`). The tap is a set of plain callbacks, and BasicRHI holds no
policy about them.

| Callback | When |
|---|---|
| `SpaceCreated` / `SpaceFreed` | a heap is made or released (D3D12 heaps, Vulkan device memory) |
| `AllocatorRange` | the allocator hands out or takes back a range of a heap block, whatever the allocation's margin |
| `Placed` | a placed or committed resource is made, with its space, offset, size, kind and content lifetime |
| `Freed` / `Renamed` | a resource goes, or gets its debug name |
| `Submitted` | a queue submission: each list's bake set (every resource the list's recorded commands reference) and, at the stream level, its uses |
| `Report` | a device loss or a GPU stall: the lists that did not finish, and a readback function |

Ids are `rhi::MemoryObjectId` (resource handles) and `rhi::MemorySpaceId` (heap handles). Both keep the handle's generation, so
an id is never reused.

The levels (`rhi::MemoryTapLevel`) set how much a backend records:

- **Bakes** records the bake sets, plus the indirect-argument and constant-buffer uses that a report reads back.
- **Stream** also records every barrier, render and depth target, and descriptor slot use, with flags: discard, texture, target,
  initializes, writes, and no-access-before.

## Switches

| Switch | Values |
|---|---|
| `ORG_GPU_LEDGER` | 0 off. 1 (default in every build): the table, the bake stamps and the loss/stall report. 2: adds the use stream and the checks, run on a checker thread (cs-test's default for runs that are not timing runs) |
| `ORG_GPU_LEDGER_FATAL` | the first finding writes a report and ends the process |
| `ORG_GPU_LEDGER_STRICT_CREATE` | a resource made over bytes whose previous occupant may still be in use on the GPU writes a report and ends the process |
| `ORG_GPU_LEDGER_HISTORY` | submissions kept per queue for the report (default 64) |

The host installs the ledger with `GpuMemoryLedger::Install()` before it makes a device, and names the report folder with
`SetReportDirectory`. Community Shaders does both in `RenderGraph::InstallGpuLedger`. Its guest mode adopts DXVK's device, so
there the ledger does not know the resources DXVK made earlier.

## Checks (level 2)

A use counts as "in flight" when its submission point on its queue is past that queue's completed value. Each queue is compared
on its own.

| Check | Finds |
|---|---|
| `CreatedInFlight` | a resource placed over bytes whose previous occupant's last use is in flight |
| `SameCall` | two occupants of the same bytes in one barrier call of one list, which cannot both be valid |
| `FirstUseUninitialized` | a texture's first use keeps contents (no discard and does not initialize) over bytes another occupant used, or a D3D12 discard with sync NONE while another occupant of the bytes is used in the same submission and queue |
| `StaleContents` | a History, Persistent or Static resource used without a discard after another occupant used its bytes |
| `Interleave` | a barrier that keeps contents after another occupant used the bytes since this one's last use |
| `FreedInFlight` | a resource, range or heap given back while its last use is in flight, or a heap released under a live occupant |
| `StaleBake` | a submitted list whose bake set references a freed resource |

A `CreatedInFlight` resource is followed to its first use, which logs a line naming both resources (names are set after
creation, so the finding itself may not have them) and says whether one queue orders the two: the new resource is first used on
the only queue the previous occupant was still in flight on. The census counts both kinds (`createsOrdered`,
`createsCrossQueue`).

A freed occupant's last use stays visible to these checks until a later use covers its bytes. The newest 8192 freed resources
are kept. Each check logs its first 200 findings as `[GPULEDGER] <check> #n: ...`, and the census counts all of them. The checker
thread logs a stats line with the count per check (in the order of the table above) within a second of a new finding;
cs-test reads the last one into the run's result (`gpu_ledger`) and summary line.

A heap released under a live occupant is not a finding by itself: a D3D12 placed resource keeps its heap alive, and Vulkan only
forbids using an object whose memory is gone. The occupant is marked, and a later bake of it is a `StaleBake` finding.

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
- for each stuck list, its bake set with every occupant's range, generation and state, then the other occupants of those
  ranges over the history, with their findings;
- GPU readbacks of the stuck pass's indirect arguments, constant buffers and push-index blocks. The readbacks are made on the copy
  queue and wait at most two seconds. A backend that cannot read back says so in the report.

Owners name their ranges with `NoteOwner` or `NoteAllocationOwner`: "FramePlacement block ...", "FrameAliasArena block ...",
"AliasPool ...". The report shows those names next to the resources.

## Cost

At level 1 the cost is the table's updates when resources and heaps are made or freed, and one bake-set copy per submitted
list. At level 2 the backend also records each use, and the checker thread processes them. `GetCensus()` reports the time spent
in the tap calls (`tapNanoseconds`) and on the checker thread (`checkerNanoseconds`). Community Shaders lists the table's size
in its holder census as `ORG.GpuLedger.Occupants` and `ORG.GpuLedger.Freed`.

## Tests

`OpenRenderGraphGpuMemoryLedgerTests` (`tests/GpuMemoryLedgerTests.cpp`) drives the tap callbacks directly. It has a positive
and a negative case for each check, and a report test. `BasicRHIMemoryTapSmoke.Vulkan` checks that a real Vulkan device reports
spaces, placements, bake sets, uses and frees.
