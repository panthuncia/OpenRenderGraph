# Switches

ORG reads these through the source its host gives (`org::runtime::SetSwitchSource`), or from the environment.
The two `ORG_LATCH_*` checks always come from the environment. The GPU memory ledger's are in [gpu-memory-ledger.md](gpu-memory-ledger.md), and BasicRHI's are in its `SWITCHES.md`.

| Switch | Values |
| --- | --- |
| `ORG_ALIAS_CLASS_HEAPS` | 1: every alias block (frame placement, frame alias arena, graph alias pool) is a heap of its own holding one memory class, also on D3D12 resource heap tier 2, where a block is otherwise a range of a heap the allocator shares with buffers |
| `ORG_BLOCK_REPORT` | Seconds between logs of what each block of ORG's video memory holds, what keeps it there, and which blocks more movable memory would free (0: none). The frame that logs takes milliseconds longer |
| `ORG_FRAME_PLACEMENT` | false: each graph packs its own transients, instead of ORG placing them across the whole frame |
| `ORG_FRAME_PLACEMENT_EXCLUDE` | `<mask>`: leave out of the frame placement memory class bits 2 buffers, 4 render-target/depth textures, 8 other textures, 16 versioned resources, 32 resources several epochs use; the log names each resource left out |
| `ORG_FRAME_PLACEMENT_EXCLUDE_MODE` | 0: resources the exclusion switches leave out go to their graph's alias pools; 1: each takes an alias pool of its own, so exactly one resource moves |
| `ORG_FRAME_PLACEMENT_EXCLUDE_NAMES` | `<a,b>`: leave out of the frame placement the resources whose names contain one of these; the log names each resource left out |
| `ORG_FRAME_PLACEMENT_LOG` | true: log every frame-placement resource and slot |
| `ORG_FRAME_PLACEMENT_PAD` | `<KiB>`, rounded up to 64: every frame placement block is this much larger and its resources start this far in, so the layout changes while the set of resources stays the same |
| `ORG_GRAPH_REPLAY_OUTPUT` | `<file>`: at exit, ORG writes the newest graph's compile structure there, for its replay tests |
| `ORG_INLINE_KEEP` | 1 (default): an inline late batch keeps up to six recorded lists, keyed by its passes' skip answers and record keys, and submits a matching one again. 0: every inline late batch records again each run (the full recording cost, for measurement) |
| `ORG_INLINE_RECORD_TIMING` | Time each inline late batch recording and each of its passes' Record, and log the totals per batch every 600 recordings |
| `ORG_LATCH_OWNER_CHECK` | 1: log the first latch writes from a thread without the lease's write window; 2: log every distinct one with its stack; 3: also end the process. Default 1 in builds without NDEBUG, else 0 |
| `ORG_LATCH_WRITE_CHECK` | 1: log a host write into a stable run's latch or gate region while its last submission may still read it; 2: also end the process |
| `ORG_NV_STABLE_SLOTS` | NVIDIA on D3D12 only. 1 (default): a resize, and the frame placement move that follows from it, waits for the GPU and gives the new textures the descriptor slots of the old ones, a workaround for a driver bug (it reads old descriptor indices, and the device is lost). 0: new slots and no wait, as everywhere else, to test whether a later driver still needs it |
| `ORG_RELOCATION_OVERLAP_CHECK` | Log every relocation batch admitted out of GPU order, taken without waiting for an earlier access on another queue, or raced by an uploader copy |
| `ORG_RELOCATION_POISON` | Fill the memory each relocation leaves with 0x7FC00000 when it is freed, and keep it 8 commits, so a late reader reads the pattern |
| `ORG_RELOCATION_STRESS` | `<n>`: ORG moves n ReadOnly graph backings at each relocation commit, to test the follow path |
| `ORG_RELOCATION_STRESS_FRAMES` | `<n>`: the stress switch stops after n frames, so a run shows whether what its moves left behind is freed; 0: it never stops |
| `ORG_RELOCATION_STRESS_SEED` | Where the stress switch's turn through its candidates starts; logged at each run, so a run can be repeated |
| `ORG_STAGED_REVISION_DIAG` | true: a staged recording stale by a pass's revision logs the rows that changed, and a graph staged by run logs whether it takes its copies in run order |
| `ORG_UPDATE_PROFILE` | `<n>`: ORG logs where a persistent graph's update spends its time every n updates (0: never) |
