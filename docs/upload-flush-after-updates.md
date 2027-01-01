# A flush of staged writes after the passes' updates (proposal)

Status: a proposal of 2027-01-01. Nothing of it is built.

## Problem

A buffer with the `Coalesced` upload policy only notes what was written. `FlushUploadPolicies` hands the writes to the upload service, and a
host calls it once a frame, before its graph updates. What a pass writes in `Update` is therefore uploaded a frame late, and the first frame
of a new graph reads the pass's new buffer before anything was written to it. ProceduralWind's tables did this: the simulation read random
memory for a frame after every rebuild. Nothing reports the mistake. Today each such buffer has to be tagged `Immediate`.

## Change

`RenderGraph::Update` flushes once more, between the last pass's `Update` (and `beforeCompileFrame`) and `PreparePersistentFrame`, which
records the epoch's uploads. It flushes only the buffers that this thread wrote during these updates:

- `IUploadPolicyService` gets `BeginUpdateScope` and `FlushUpdateScope`. While a thread has a scope open, `MarkClientDirty` also adds the
  client to the scope's list. The flush walks that list and takes the clients out of the general one.
- The buffers need no change: they mark themselves dirty at every staged write.

## Cost

With nothing staged: one lock and an empty list per host epoch, so four times a frame in BasicRenderer. That should be below a microsecond
each, but is not measured. The bytes are the ones that go out a frame later today. Two writes of one buffer, before and after the first
flush, become two uploads where the next frame's flush would have merged them.

## Ordering hazards

- **Writers on other threads.** Publication workers stage rows all the time, and the host flushes before it commits the snapshots that name
  them. A second flush of *all* buffers would upload rows in place that the frame's published state does not expect yet. This is why the
  flush is limited to the scope's buffers. A buffer that both a pass and a worker write still sends the worker's rows too; such a buffer
  must not be written from `Update`.
- **Several graphs per frame.** Every host epoch takes the uploads that are pending when it is prepared. A write in a later epoch's update
  lands before that epoch and after the earlier ones, which is the order of the code. A write in an earlier epoch for a later one is early
  enough as well. A buffer that an earlier epoch reads and a later one writes keeps its one-frame delay, as it should.
- **The build thread.** It runs `Setup` and staged recordings, not `Update`. Staged recordings take no uploads, so nothing changes. The scope
  belongs to a thread, so what a build stages waits for the frame's first flush, before the attach.
- **Growing buffers.** A write without room is replayed when the larger backing is published, which happens before the first flush. The
  second flush does not help a pass that reads the small buffer in between. Such a pass has to work with what fits.
- **Locks.** The flush calls clients under the service's call lock. A pass update must not hold a lock that a client's flush takes.

## What it makes unnecessary

- The `Immediate` tags of ProceduralWind's tables, the debug skeleton lines, SARP's grass clock and the mipmapping constants.
- The two frames the path tracer waits for its program words (`PathTracePass::WordsLanded`).
- The one-frame delay of the culling reach that the wind pass writes into the skeleton table, **only** if that table stops being written
  by workers as well, or its late rows turn out to be harmless.

## Alternatives

- **Only a check.** In debug builds a coalesced write inside an update scope logs the buffer's name once. It finds the mistake, changes no
  order, and is a few lines. Useful even if the flush is not built.
- **A flush of everything.** Simpler, but it has the first hazard for every published table.

Recommendation: build the check first. Build the scoped flush when a fourth or fifth buffer needs the tag, or when a pass has so many small
writes that uploading each at once costs too much. No such pass exists today.
