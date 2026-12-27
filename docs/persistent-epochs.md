# Embedding ORG: hosts, epochs and in-stream execution

A host that embeds ORG inside another engine (CS inside Skyrim's D3D11 renderer, through DXVK) often cannot submit the
graph once per frame. It submits at several fixed points of its own frame, and each point's work must land between the
host's own GPU work before and after it: the shadow maps, a depth prepass, light culling, the main colour pass. Each
submission point is an **epoch**.

`org::GraphHost` is ORG's embedding layer. It owns:

-   a graph per epoch,
-   the async machinery that prepares their executions ahead,
-   the in-stream lowering that hands them to the host's own command stream,
-   the interop options for what the host shares with the graphs.

## Epochs as graphs

-   **Tagging.** A pass declares its epoch with `ExternalPassDesc::Epoch(id)`. Untagged passes (`persistent::AllEpochs`,
    the default) belong to every epoch. A host with no tags runs one graph.
-   **Order.** `GraphHost::Desc::epochOrder` names the order of the epochs within one frame.
-   **One graph per epoch.** `GraphHost` builds a `RenderGraph` per epoch of the order, from the same extension
    factories. Each graph keeps its epoch's passes and the untagged ones (`RenderGraph::SetPassEpochFilter`). Its structure
    holds only those passes' resources, so admitting an epoch costs what the epoch touches, not the whole frame.
-   **Running an epoch.** `GraphHost::ExecuteFrame(hostData, beforePrepare, epoch)` runs one epoch synchronously.
    `SubmitEpoch(epoch, beforeSubmit)` submits it while async epochs are on (below).
-   **Rebuilding one epoch.** `RequestRebuild(epoch)` rebuilds that epoch's graph alone: the host thread detaches it, the
    owner thread builds the new graph, and the old one is released once its own submitted work completes. There is no
    device wait, and the other epochs keep their graphs and builds (`BuildGeneration(epoch)`). `RequestRebuild()`
    rebuilds all of them. Every request takes a reason; the build's log line names the reasons it answers, with counts
    (`GraphHost: epoch N's graph built again ... why: ...`), and a build point that builds several graphs logs a total.
    This path is synchronous: the build runs on the owner thread at the build point, and with async epochs the host's thread
    holds still while it runs.
-   **Building off the owner thread.** Two primitives let an application build an epoch's graph where it likes and attach
    it when it likes. The policy is the application's: which thread builds, when, what supersedes what, and what a failure
    does.
    -   `BuildEpochGraph(epoch, reason)`, any thread, returns a detached `EpochGraph`. It does what the host's own build
        does (the extensions made for the epoch, the shared timelines, the epoch filter, external epochs, the alias arena,
        the settings, `CompileStructural`, `Setup`). It also does what the first preparation would do inline
        (`RenderGraph::Impl::PrepareFirstPersistentBuild`): it lowers every pass, waits for their pipelines, and builds and
        installs the first schedule. It touches no instance, ticket or host-thread state, so the old graph keeps preparing
        and submitting meanwhile. A failure is returned in the handle (`Built()`, `Error()`).
    -   The alias placement waits for the graph's first preparation, after the attach (`PlaceDeferredPersistentAliases`: a
        plan against the installed schedule, one validated build, an install). Placing re-materializes the transients, and
        those resource objects are the ones the epoch's running graph (and any other build of it in flight) binds: placed
        during the build, they moved under that graph, whose next preparation then failed with "Binding replacement requires
        a structural alias edit".
    -   The build blocks while its pipelines compile, and they compile on the runtime's task service. So build on a thread
        of the application's own, or on a pool with workers to spare: a build on the last free worker of a small pool waits
        for pipeline jobs that have nowhere to run.
    -   Three steps touch objects every graph shares, so the build leaves them for the attach (`RenderGraph::
        DeferSharedSetup`, `FinishSharedSetup`): sizing the statistics query heap, setting up the host's upload pass, and
        pointing the upload service at the new graph's registry.
    -   `AttachEpochGraph(graph)`, owner thread, swaps it in. It runs the deferred steps, retires the old graph by the work
        submitted so far, clears the epoch's failure, moves `BuildGeneration(epoch)`, and tells the host's thread, which
        drops its unsubmitted tickets of the old graph. The host's thread holds still only for this swap, never for a build.
        A rebuild requested before the build started is answered by the attach; one requested since stays requested
        (`RebuildRequested(epoch)`).
    -   The attach is rejected, with a reason, when the build failed, when the host's configuration changed since the build
        started, or when the epoch runs a graph whose build started later. Configuration means: an extension of the epoch
        added or removed, the epoch made external or not, the frame-wait timeline, the queue boundary, `DestroyGraph`. The
        caller drops the graph and builds again. Recording timestamps are a build input instead: a graph keeps the mode it was
        built with, and a change only requests a rebuild.
    -   Builds of different epochs may run in parallel, and so may two builds of one epoch. Each makes a graph of its own;
        only one that started after the builds of the attached and the staged graph can be attached.
    -   A dropped `EpochGraph` never takes anything from the attached graphs, also after its transients were placed at its build
        (`PlaceEpochGraphs`). A frame placement records every graph that binds a placed resource (the one that placed it and
        each newer build that found it in place and claimed it); a graph's end gives the placement back only when no other
        binds it. Before, a dropped build that had claimed a resource of the running graph gave its backing back at its end, and
        the running graph's next preparation failed (`Binding replacement requires a structural alias edit`). Test:
        `staged-placement` 2a.
    -   A dropped `EpochGraph` is destroyed on the dropping thread. It never ran, so its teardown waits for nothing. Drop or
        attach every one, and finish every build, before the host is destroyed.
    -   An application that drives its builds this way calls `SetExplicitBuilds(true)` and does not call `BuildIfRequested`
        for those epochs, or that build point rebuilds whatever is still requested, synchronously.
-   **Staged graphs: recorded before they run.** An attach replaces the epoch's graph, so a revision-driven epoch has no recording
    of the new graph until the host's thread makes one, and a host that runs only on kept recordings has nothing to submit for a frame or
    more. `StageEpochGraph(graph)` takes a built graph instead of attaching it.
    -   The checks are the attach's. The graph's shared setup runs (the statistics heap, the upload pass), but the upload service keeps
        resolving against the graphs that run. The host's thread holds still only for the hand-over; nothing is detached, so the attached
        graph keeps its tickets.
    -   The staged graph gets the next build generation at once (`StageResult::generation`, `StagedGeneration(epoch)`). A recording
        request that names it (`RequestEpochRecording(..., copy, generation)`) is recorded on the staged graph. Its recording carries that
        generation, so it is not current until the attach.
    -   `AttachStagedEpochGraphs(epochs)` swaps the staged graphs in at a point the caller picks (a frame boundary). The recordings made on it
        become the epoch's candidates, and requests still queued for it go on as requests for the attached graph. A caller that waits
        until every copy it needs is recorded switches graph and recordings in one step: the epoch is never without a recording.
    -   The staged graph's first recording places its transients. That may move a transient the attached graph binds. So staging
        freezes the attached graph (`RenderGraph::FreezeAliasedBindings`): it keeps the backings it bound for the transients it placed, and
        its kept recordings still submit. It records nothing new: a request for the attached generation while a graph is staged completes
        with `EpochRecordingDropped`. A frozen graph is only ever replaced, so `DropStagedEpochGraphs` asks for a rebuild.
    -   A transient another graph placed in an alias pool (the graph being replaced, a staged graph replaced in its turn, private pools
        included) counts as an ORG transient in the next plan, not as materialized by someone else: the new graph places it again in
        its own plan and binds that placement in the same structural edit. Before, such a transient kept the other graph's placement, and
        a build that bootstrapped while that graph placed it found its binding moved at its first preparation ("Binding replacement
        requires a structural alias edit").
    -   A transient the graphs of several epochs use (one object registered in each, like Community Shaders' declared
        transients) is not placed by any of them while no frame placement plans it. Each graph packs only its own uses, so two
        graphs put it at different offsets as soon as their other transients differ, and the later placement moved it under the
        other graph ("Binding replacement requires a structural alias edit", seen when one epoch was rebuilt alone). A plan that
        finds such a resource placed by another epoch's graph marks it (`IsMultiEpochTransient`) and gives it memory of its own.
    -   A graph whose placed transient got another backing since (another graph placed it, or made it standalone) plans again in
        a structural edit at its next preparation, instead of meeting the new backing as a plain binding change. A frozen graph
        keeps its bindings, and one with a structural build in flight keeps them until that build installs.
    -   The fatal names the resource, what the failing graph placed, and the resource's last placements across graphs
        (`AliasPlacementHistory`). Test: `PersistentVulkanHostTests several`.
    -   A second staging replaces the first (its graph is retired by the work submitted so far). `AttachEpochGraph` on the epoch drops a
        staged graph too, and so does `StopAsync`, which then asks for a rebuild. An epoch with a staged graph is never reported stale
        (`StaleAliasPlacementEpochs`): the staged graph's placement is what grew the pool.
    -   Requests made before the build started are answered at the staging, not at the attach, so an application's build loop does not
        build the epoch again while its staged graph waits.
    -   For an epoch with no graph yet, staging attaches at once (`StageResult::attached`). Without async epochs the graph is staged
        too, but nothing is frozen and the requests are answered at the attach, so dropping it leaves them open.
    -   Generations stay unique: every attach and every staging takes one above the highest given out (`Instance::lastGeneration`), so a
        recording of a dropped staged graph never matches a later build.
    -   `BuildsOf(epoch)` reads the epoch's attached and staged generations as one pair, on any thread. The owner publishes the pair at
        every change (build, attach, staging, staged set, retirement, `DestroyGraph`) behind a sequence count. A reader never sees half
        of a change, and the owner never waits for a reader. `StagedGeneration` and `EpochRecordingCurrent` read it, so they are
        any-thread calls too. A recording cache on a builder thread keeps both builds' recordings with
        `epoch_recordings::Cache::Add(host, epoch, ...)`. Test: `PersistentVulkanHostTests built`, step 6.
    -   Test: `PersistentVulkanHostTests segment` stages a build, records for it while the attached graph's recording still submits, checks
        that the attached graph records nothing meanwhile, attaches it and submits its recording, and replaces one staged graph with a later
        one.
-   **Staged sets: several epochs switch in as one step.** `AttachStagedEpochGraphs(epochs)` attaches the staged graphs of several
    epochs at one frame boundary, so a change that rebuilds several epochs never runs half of them on the old graphs.
    -   Every epoch is checked first: each is the host's and named once, has a staged graph, its build saw the host's and the epoch's
        configuration as they are now, no later build is attached, and no ticket of it is held. The call must not run inside a
        submission on the same thread.
    -   One failed check refuses the whole set. The result names the first refused epoch (`AttachResult::epoch`) and the reason
        (`AttachResult::refusal`, `AttachRefusalName`). A refusal drops no staged graph: the caller decides.
    -   Otherwise the host's thread is held once (`ReplaceAsyncInstances` over every epoch) and each staged graph is swapped in with its
        recordings, exactly as the single form does.
    -   `AttachStatsTotal()` counts attaches, stagings, sets attached and refusals by reason, over the host's life, on any thread.
-   **The closure query.** `EpochsDeclaring(slots)` (any thread) returns the epochs whose attached or staged graph declares any of the
    versioned resources (`IVersionedResource::Key`, so a clone matches). Each graph keeps the set of versioned resources its passes
    declare (`RenderGraph::PersistentDeclaredVersions`): its first build sets it, and each preparation refreshes it when a versioned
    slot was added or a slot retired. The host publishes each instance's attached and staged sets under a mutex whenever a graph is
    installed, staged or retired. A graph built on the owner thread (`BuildIfRequested`) declares nothing until its first preparation.
-   Test: `PersistentVulkanHostTests built` (step 5) attaches two staged epochs together; refuses a set when one epoch's extensions
    changed, naming that epoch and keeping both staged; refuses a set with nothing staged or an epoch named twice; and finds a versioned buffer that
    only one epoch's new pass declares, first in its staged graph and then in its attached one, and in no other epoch.
-   **Rebuilding only what changed.** Each graph builds every extension made into it, so a rebuild costs every one of their
    gathers. An extension that only some epochs use names them (`AddExtension(id, factory, epochs)`): the other graphs
    never make it, and adding it again rebuilds only its epochs. An extension made into a graph of one epoch gathers only
    that epoch's passes (`rg.PassEpochFilter()`). A name whose meaning changed (a resource registered under a new name)
    rebuilds only the graphs that looked it up (`RequestRebuildFor(id)`, `RenderGraph::LookedUp`), staged ones included. A build
    in progress is asked at its staging or attach, and its epoch is built once more when it looked the name up.
-   **Graph access.** `Graph(epoch)` gives an epoch's graph, `Graph()` the first one; `GraphCount`, `GraphAt`, `EpochAt`
    enumerate them. The runtime's services (uploads, descriptors, tasks) are shared by all of them.

### Extension factories

A factory (`AddExtension`) runs on the thread that builds: the owner thread for `RequestRebuild` builds, and whatever
thread calls `BuildEpochGraph` otherwise. The extension it makes is then used on that thread too: `PrepareForBuild`,
`GatherStructuralPasses`, `Initialize`, and its passes' declarations and `Setup`. With builds off the owner thread they
run while the owner thread and the host's thread keep running. So a factory and its extension must either:

-   read only inputs snapshotted ahead (an immutable snapshot published atomically, like Community Shaders' frame anchors),
    or values captured by copy when the factory was added, or
-   read only state that is safe to read concurrently with its writers.

They must not write state the running graphs or the owner thread read. A resource a build registers that another graph
uses must already be materialized; a new transient belongs to the graph that registers it. `AddExtension` and
`RemoveExtension` themselves stay on the owner thread; a build takes a consistent copy of the registered factories.

### Failure isolation

A failure while one epoch's graph is built or prepared stays with that epoch.

-   **What counts.** An exception from the epoch's build (extension factories, `PrepareForBuild`, compile, `Setup`) or from
    its preparation (a pass's `Prepare`, a bindless view it resolves, its recording). This covers the host thread's ticket
    preparation and `ExecuteFrame`'s `Update` and `Execute`.
-   **What happens.** The epoch is marked failed. A failed build keeps the epoch's previous graph when it had a working one
    (`EpochFailure::keptGraph`), and the recordings made on it stay submittable; otherwise the epoch runs nothing.
    `SubmitEpoch` and `ExecuteFrame` then throw `EpochFailedError` for it, having submitted nothing. The host thread keeps
    running and the other epochs keep their graphs and tickets. Recording requests for the epoch complete with the failure.
-   **How the owner hears.** `PollEpochFailures()` hands each failure to the callback set with
    `SetEpochFailedCallback`, on the owner thread. Call it where nothing of the epoch is in progress, for example before a
    frame decides what its epochs run. A failure of a build the epoch has since replaced is dropped.
-   **Recovery.** A failed epoch is not built again every frame. The owner fixes the cause (for example drops the pass that
    failed) and calls `RequestRebuild(epoch)`. A build that succeeds clears the failure.
-   **Host-wide errors.** A failed GPU completion wait or a lost device still ends the host thread. `SubmitEpoch` then
    throws for every epoch, as before.

### What ties the graphs together

-   **Shared queue timelines.** Every graph signals the same timeline per queue (`RenderGraph::SetSharedQueueTimelines`).
    Two epochs on one queue are then ordered by the queue itself, with no wait between them. The ledger drops waits on the
    timeline of the queue a batch runs on.
-   **One sequencer.** Every graph on a runtime admits against the runtime's `ResourceSequencer`. Its state, access and
    alias ledgers say, for every resource, which execution touched it last, on which queue, and in which state it left
    it. An epoch's entry into a resource is admitted from that, whatever ran before it, including when an earlier epoch
    was skipped that frame.
-   **A shared alias arena.** With `Desc::sharedAliasArena` (default on), every graph places its transients into the
    same pools (below).

### Contract for hosts

-   A resource read in an epoch must have been written in that epoch or an earlier one, as in any frame. An aliased
    transient keeps no contents across executions: each execution enters it from Undefined. Two exceptions, both under the
    host's frame placement (`FramePlacementSettings`):
    -   A resource several epochs use keeps its contents from its first epoch in the frame to the later ones. A later epoch
        enters it from the state the earlier one left.
    -   A resource marked `Resource::SetContentAcrossRuns` keeps its contents between the runs of a repeated epoch.

    Either one still enters from Undefined when another transient used its bytes since its last use, for example when the
    earlier epoch did not run. This holds for each mip and slice: when an execution takes a texture from Undefined, the ones it
    does not use are undefined for the later epochs too.
-   A new frame placement takes effect in every graph at once, when the application says so. The host proposes one
    (`ProposedFramePlacement`) and changes nothing. The application has the graphs it changes built for it (`BuildForPlacement`),
    makes new versions of the versioned resources it moves (`ChangedVersions`, `MaterializeAtPlacement`), stages the graphs, records
    on them if it keeps recordings, and attaches them together, which adopts it. Until then the running graphs keep the layout they
    were built for. `AttachStagedEpochGraphs` refuses a set that would mix two layouts (`PlacementMixed`, `PlacementIncomplete`,
    `PlacementStale`). Old and new resources may share bytes, and the alias ledger orders them. Test:
    `PersistentVulkanHostTests staged`, and `staged versions`.
-   Only versioned resources are placed for several epochs. A plain transient that several graphs use gets memory of its own, since a
    graph that placed it would move it under the others. Nothing a graph placed for itself is shared either, so each graph's own
    transients move with its build.
-   When an epoch starts to use a versioned resource that the layout places for other epochs only, the resource leaves its place
    at once for memory of its own: its bytes may belong to another resource around that use. The move does not keep its contents, and
    the next layout knows the use. Test: `PersistentVulkanHostTests declined` and `declined versioned`.
-   A new frame placement leaves every resource where it was if it can: one that comes, goes or changes size moves no other. Its
    blocks keep their memory, and what does not fit goes in a new block. A version of a versioned resource counts as its slot, so
    adopting one of the same size changes no placement. `PlacementHash` tells whether anything has to move.
-   Gaps this leaves are closed by a proposal like any other, which empties one block (`FramePlacementVersion::Compact`). It comes
    once the layouts have been quiet for a while and the gaps are large (`compactMilliseconds`, `Fragmented`), or at once while the
    application reports that memory is short (`SetFramePlacementMemoryShort`). Test: `PersistentVulkanHostTests placement`.
-   A move in place is a relocation like any other: the old backing version becomes a replica, the journal names the resource,
    and kept recordings that bound the old place are no longer current. Give a resource another backing only through `LeaveBacking`
    and `TakeBacking` (`BackingVersionOwner`). `FramePlacementSettings::checkUses` logs and counts each submission that still uses an
    old place.
-   Resources that trade places without keeping their contents switch together with `relocation::Service::AdoptSet`: every member or
    none, and nothing recorded for an old place runs afterwards.
-   A pass instance belongs to one epoch. Work that runs in two epochs is registered twice, with its epoch fixed per
    instance.

## Open executions

An execution is **open** by default: it leaves every resource as its last use left it, and the next execution takes it
from there through the ledgers.

-   **Admission at submission.** An execution's body is recorded ahead, from a plan of its publication. At submission,
    under the sequencer (`RenderGraph::Impl::HoldPersistentSequencer`), it is admitted against the ledgers as they stand then.
    That gives the entry barriers each batch needs, any releases on another queue, and the waits on earlier executions.
    It is then submitted and committed with nothing admitted in between.
-   **The body is ledger-independent.** An open plan keeps the entry barriers out of the body (`PreparedBatchBarriers`
    `textures`/`buffers`/`acquired`). What is left (`beforePass`, `afterPass`, an aliased backing's entry from
    Undefined) depends on the compiled graph alone, so a body can be recorded ahead and submitted again. Both halves of a
    handoff between two queues of the graph are in it: the acquire that repeats the release is `BeforePass::acquires`. So is, on
    Vulkan, the wait of a transient buffer's first use for its own last execution. A placed buffer that continues from an
    earlier execution (`aliasContinues`) waits for the memory's other occupant in its entry barriers instead, on every backend.
-   **Shared body plans.** Since a body's barriers depend only on the compiled graph, the backings and the execution kind,
    `SynchronousAdmission::PreparePlan` plans them once per backing set and every later plan shares that plan
    (`CachedBody`). The ledgers' grids are read for it once per graph build, not once per ticket.
-   **Handoff lists.** Each batch with entry barriers gets a short list ahead of it: a primary submitted with it, or a
    secondary its segment runs first in the host's stream. A texture an earlier execution left on another queue is
    released there first, by a list submitted on that queue, and the consumers wait for it.
-   **Predicted admission.** The ledger's view of an executable's entry resources repeats from frame to frame. Each
    executable keeps the last entry-only plan it was admitted with and the ledger's fingerprint of each entry resource
    (`StatePrediction`). While the fingerprints hold, the admission takes that plan as it is (`FrameAdmission::
    sharedBarriers`). The access ledger's cells keep every producer that wrote or read them, so they stop changing once a
    frame repeats: the waits' capture (`AccessPrediction`) then holds without a check, and a stream's commit only moves its
    producers' signals. The handoff lists a ticket recorded from a predicted plan are kept per run lease index and
    submitted again by the index's next ticket that takes the same plan.
-   **Cost.** In steady state, admission plus commit is a few microseconds per epoch on the submitting thread.

## Order and barriers

Passes that conflict on a resource always keep their authored order. `OpenRenderGraphSettings::passOrder` says what happens to
the others:

-   **`PassOrder::Authored`** (default). They run as the host adds them.
-   **`PassOrder::ByLevel`.** They run level by level. A pass's level is the longest chain of passes it has to wait for. The
    passes of a level wait together, once, and then overlap on the GPU. It helps any graph with several chains of passes, also
    one of compute passes only. A graph that is one chain stays as it was.
    -   Passes of one queue and one way of recording follow each other in a level, so it makes no more submissions.
    -   The order is made first, and transient memory is placed for it after. A pass that starts early makes its outputs live
        longer, so a pass whose transients do not fit waits for a later level. The limit is a twentieth more than the authored
        order needs. If the order still needs more, the graph keeps its authored order. The alias plan's log line gives both
        (`orderPeakMB`).
    -   Run the shuffle check below before you turn it on. A use that no pass declares may move.

Both are a function of the graph's structure alone, so recorded command lists stay valid.

-   **Read groups.** Reads of a resource in one layout on one queue share a state step. Its barrier names the stages of all
    of them (`SymbolicStateStep::lastPass`).
-   **Wait groups.** A run of passes in one batch with no dependency between them waits once. All their barriers go before
    the first of them (`Schedule::barrierPositionByPass`).
-   **Writes in a row.** Two passes that write a subresource in the same state get a barrier in between, also where they write
    different parts of it: copies, clears, depth writes, acceleration structure builds and unordered access. Render targets
    get one on Vulkan only (`CompileQueue::orderRenderTargets`), since D3D12 orders them by itself.
-   **`KeepOrder()`.** A pass can do something its declarations do not show. The marked passes of one queue keep their
    authored order. Passes with external waits, swap chain uses or no declared write are marked by themselves.
-   **Shuffle check.** `OpenRenderGraphSettings::passShuffleSeed` shuffles the passes that nothing orders. An image that
    changes with the seed shows a missing declaration.

## Async epochs: tickets

`GraphHost::SetAsyncEpochs(epochs)` moves everything except submission onto a host thread of ORG's own. The render
thread calls `SubmitEpoch(epoch, beforeSubmit)` at each point instead of `ExecuteFrame`.

-   **Tickets.** For each epoch, the host thread prepares a ticket (`RenderGraph::Impl::PreparePersistentTicket`) about one frame
    ahead:
    -   it opens a run lease for it (below), which waits for nothing;
    -   it runs update and invocations;
    -   it records the epoch's command lists from a plan, and publishes the ticket in that epoch's queue.
-   **Tickets ahead.** By default an epoch has one ticket in hand: the next is prepared once the last one was submitted.
    `GraphHost::SetEpochTicketsAhead(epoch, most)` lets a live epoch that runs several times a frame keep up to `most`,
    as many as it ran in the last frame (counted between seals). Its back-to-back runs then find their tickets ready.
    -   The extra tickets are prepared while the epoch's earlier tickets are submitted. So the epoch's passes' `Prepare`
        and `Revision` must read nothing its commits write (CS's frame anchors follow that rule).
    -   The host thread first prepares a ticket for every epoch with none in hand, then one ticket ahead per loop pass,
        the epochs taking turns. Messages are read between them.
    -   Only the first ticket queued has its upload lists begun on the host thread. The render thread begins the others'
        when it submits them, so a queue of tickets does not keep a command pool open per list.
    -   A stale ticket's replacement goes to a slot of its own, which its submission takes. The tickets queued behind it
        that are stale too are dropped then and prepared again (`AsyncStats::staleAhead`).
-   **Submission.** `SubmitEpoch` on the render thread:
    1.  takes the next ticket from the epoch's queue (waiting only if none is ready);
    2.  runs `beforeSubmit`, the feature's commit;
    3.  checks the passes' revision hashes against the ticket (`RenderGraphPass::RevisionHash`, a typed pass's `Revision`).
        A stale ticket is prepared again for the same run lease, whose latch regions `beforeSubmit` just wrote.
        The preparation reads each revision before the pass prepares, and a ticket that bound a backing replaced meanwhile
        counts as stale too, so an owner may replace an import and change the revision at any time;
    4.  admits the ticket (`AdmitPersistentTicket`), records the pending uploads into the lease's upload list, and submits
        the uploads and the ticket with the handoff lists (`SubmitPersistentTicket`), then commits.
-   **Coalesced submissions.** A ticket's consecutive batches on one queue go to the queue in one submission:
    -   the lists in batch order. A ticket that is not external has one handoff list per submission, ahead of its first
        batch; barriers for a queue-family transfer, and those that discard or start from Undefined, stay ahead of their own
        batch;
    -   the waits of all of them, without the waits on values the group itself signals (queue order covers those);
    -   the passes' external signals, and the queue timeline's highest value, which covers the lower ones.

    Barriers between the batches are unchanged: they are recorded in the lists, and the lists run in the same order. A batch
    with queue-scoped uploads ahead of it is submitted on its own. Same-queue batches have no waits on each other
    (`relativeWaits` are only between queues), so nothing that synchronized before is lost.
    -   Each batch's passes are committed as submitted once the queue accepted the group
        (`PreparedRhiExecutionBatch::Gather`, `CommitGathered`).
    -   `Desc::mergeTicketSubmissions` also groups the tickets queued at the submission thread.
        `Desc::holdTicketSubmissions` lets the thread wait for more of them while the GPU still has work queued. The group
        ends when a queue runs out of work, when a present or a seal is queued, or when a thread waits for a ticket.
        A ticket that joins a held submission starts with a full barrier when it waited for the held work. On D3D12 it also does when it
        takes a transient buffer without its contents that a held ticket of any epoch used.
-   **Uploads.** The uploads go to the graphics queue, ahead of the ticket. They ride in the ticket's first queue submission
    when the ticket is not external, has one segment and every batch is on the graphics queue. A batch on another queue waits
    for them only when it uses what they write.
    -   **Queue-scoped uploads** (`Desc::queueScopedUploads`, default on). A staged upload whose destination the ticket first
        uses on another queue is recorded into that queue's list instead, just ahead of that queue's first batch. That list
        waits for what a write of the destination needs against earlier executions (`FrameAdmission::boundaryAccessWaits`).
    -   When a destination is not known, nothing is planned, and every batch off the graphics queue waits for the uploads.
-   **Completion.** The host thread receives the submission through a single-producer mailbox. It retires each run's lease
    once the run's points are reached: it reads the run's statistics and frees what the lease held.
-   **Retirement per graph.** Each loop pass reads every shared queue timeline's completed value once for all the graphs
    (`RenderGraph::Impl::CompletedTimelineValues`). A graph returns at once while its timelines' submitted values are unchanged and
    every queue's completed value is below the lowest value anything it holds waits for (`RetireWatch`).
-   **Constraints on a ticket.** Its recording may not depend on anything the render thread produces at the epoch.
    Per-frame values come from latches.

### Run leases

A **run** is one submission of an epoch: a `SubmitEpoch`, an `ExecuteFrame`, or a client's external run. Each run holds a
**run lease** (`RunRef`: a lease index, a generation, and a copy index for a published copy). The lease owns what the run
uses beyond its recording:

-   its upload lists (a primary, an external epoch's secondary, and one per compute or copy queue), requested from the
    host-wide pools when the ticket is prepared;
-   its frame arena regions (`LatchBlock`, below);
-   its statistics range (the statistics service's ranges are indexed by lease index, and grow with them:
    `IStatisticsService::EnsureFrameCapacity`) and its upload pages (`IUploadService::ProcessDeferredReleases(index)`);
-   the uploads' staging, the submission's handoff lists and the caller's `resourceOwner`.

A lease retires once its run's points are reached. A retirement pass on the thread that sees completions (the host thread
with async epochs, the render thread without) reads the run's statistics, calls the completed-frame and retired callbacks,
recycles the lists (`CommandListPool::RecycleForNextRequest`), frees the arena regions and returns the index to a last in
first out free list. So lease indices stay dense, and a table indexed by them follows the runs in flight.

-   **Backpressure.** The only blocking wait for the GPU is frame pacing: `ExecuteFrame` waits for its run of
    `framesInFlight` frames back (a frame is each epoch of the order once). A ticket's lease waits for nothing: when no index
    is free, the table grows (up to `Runtime::kMaxSlots` runs in flight, where it waits for the oldest sealed run).
-   **Why.** A host that holds submissions in a stream until the frame's end has not handed the current frame's runs to the
    device. CS, for example, puts its epochs into DXVK's command list, and DXVK submits it at Present. A wait for a run of
    the same frame would never end, because the render thread that would flush it waits for the host thread. Frame
    boundaries are `SealSubmitted` calls: the host declares there that everything submitted so far is on the device. Only a
    run behind a seal (or done) is ever waited for.
-   **`CurrentRun()`.** The run the host may write per-run data for: the ticket's inside `beforeSubmit`, the execution's
    inside `ExecuteFrame`'s `beforePrepare`, otherwise the active external run. `RecordingContext::Run` names the same run,
    so a writer and a recorder agree on everything keyed by it.
-   **External runs.** `BeginExternalRun(timeline, value)` opens a lease for a client that records work reading its latch
    regions outside the host's executions (DCLF's CPU pipeline records into DXVK's own list). The lease retires once the
    client's `timeline` reaches `value`, which it signals after its last work. Its upload pages are taken at the call, and
    every deferred deletion and descriptor release from then on waits for the point too. `EndExternalRun` ends it as
    `CurrentRun`; opening another replaces it, and both stay leased until their points.
-   **Statistics.** `GraphHost::TakeRunMemoryStats`: leases in flight and their peak, lease indices made, external runs,
    published copies' leases, statistics ranges, and the frame arena's chunks and live bytes.
-   **Test.** `PersistentVulkanHostTests leases` (and `leases open`): an external epoch run six times a frame with two
    frames in flight, its executions held until the frame's end, runs without a deadlock, each run with a lease of its own,
    and four frames' worth of runs between two seals all go through. `leases-wide` does the same with 260 runs a frame. The
    test also checks the frame arena's regions.

### The frame arena

Per-run constants (latches) live in one `FrameArena` per runtime (`Runtime::Arena`): host-visible, persistently mapped,
in chunks of 256 KiB (more for a larger region). A chunk never moves and has one shader resource view, so a region's
`{view, offset}` stays valid.

-   **`LatchBlock`** is a view into the arena with no memory of its own. A leased run's region is allocated the first time
    anything asks for it (`At`, `Offset`, `Write`): the writer and the recorder name the same run, so whichever comes
    first allocates it. It is freed when the run's lease retires. A region is zeroed when it is allocated: a run that reads
    a block without writing it reads zeros.
-   **Stable runs.** A published copy's run (`RunRef::Copy`) and an index outside a lease (`RunRef::Unleased`, a graph
    executed on its own) get a pinned region per index, kept for the block's life, in pinned chunks of their own. A
    pinned region a dying block frees is reused only once the GPU reached the runtime's frontier at the free.
-   **Unwritten bytes.** Each block has a policy for what a stable run reads where nothing was written for it
    (`LatchBlock::Unwritten`). `Zero`, the default: before each submission of a published copy, ahead of its
    `beforeSubmit`, the host clears the copy's regions in Zero blocks and its run gates' open bits
    (`LatchBlock::ResetStableRun`, `RunGate::ClearOpenAll`). `Keep`: the region holds the last values written, so a writer
    may skip bytes that only change with its own key (`LatchRegionsHeld`), rewriting them when `LatchBlock::Clears` moves.
    The host tracks how far each stable region was written (`Write`, `Bytes`), so the clears and copies touch only those
    bytes. `At` only locates a region; nothing writes through its pointer.
-   **Owners.** `LatchBlock::Write` may name an owner, such as the staging buffer the values point at. A leased run keeps it
    until its lease retires (`FrameArena::HoldForRun`). A stable run keeps it until the region is next cleared, copied over
    or written at the same offset, all of which happen only once the run's last submission is done. A dying block's owners
    go once the GPU reached the frontier (`FrameArena::ReleaseAfterGpu`).
-   **One writer per lease.** A lease index has at most one writer at a time: the thread that holds the lease's write window.
    The host opens the window where a run is written. That is `CommitTicket` from the copy's reset to the end of
    `beforeSubmit`, `PrepareTicket` while it clears a kept copy, `ExecuteFrame` up to the end of `beforePrepare`, `UseRun`
    until `EndHeldRun`, and an external run. A client that fills a staging run over a frame opens its own window
    (`LatchBlock::OpenWrites`, `CloseWrites`). Every write to the lease happens inside the window, on its thread: block writes,
    run gate opens and closes, and the stable-run walks. A window moves to another thread only at a hand-off that already orders
    the threads: a ticket passed through the host's mailbox, the start of a task, or a park when render ownership changes
    (`LatchBlock::TransferWrites`). After the window closes, any thread may read the run's values on the CPU (`RunGate::IsOpen`,
    `Clears`). Any thread may locate a region (`At`) at any time. `ORG_LATCH_OWNER_CHECK` reports a write from a thread that
    does not hold the window.
-   **Dedicated blocks** (`LatchBlock::CreateDedicated`): a buffer of the block's own with one region, for a client's own
    staging buffer that it keeps from reuse itself.
-   **Size.** The arena holds what the runs in flight wrote. `SealSubmitted` trims chunks that stayed empty for a while,
    keeping one spare.

## Synchronous epochs on the submission thread

With `Desc::submissionThread` and `Desc::executeOnSubmissionThread`, `ExecuteFrame` hands each execution to the host's
submission thread instead of submitting it itself (O-M7-1). The calling thread keeps everything up to the end of the epoch's
`Update`. The thread does the rest. `ExecutionsOnSubmissionThread()` says whether it is on.

-   **What stays on the calling thread.** Frame pacing, the run's lease (a kept copy with `SetKeptEpochs`), `beforePrepare`,
    the passes' updates and the preparation, the frame placement freeze, the retirement of the graph's completed executions
    (it changes graph state the owner thread reads: transient resources by name, retired pins), and the extensions'
    `AfterExecute` (`RenderGraph::TakePersistentExecution`, `RunPersistentAfterExecute`). `GetLastSubmittedFrameData` and
    `GetLastExecutedPreparationSlot` are set there too.
-   **What the thread does.** The uploads, the admission, the recording of stale batches and of passes recorded at execution,
    the queue submission and the commit (`RenderGraph::ExecuteTakenPersistentFrame`). Then the run's points, the descriptor
    retirement of the caller's `resourceOwner`, and the kept run's statistics (`TakeKeptStats`). Entries finish in push
    order, so same-queue order follows the calling thread's order.
-   **One execution of an epoch at a time.** `ExecuteFrame(epoch)` waits until the epoch's previous execution has passed the
    thread before its `beforePrepare`. So a pass's `Update` may write what its own `Record` at execution reads, and the graph's
    preparation never runs while the thread still executes that graph. Normally the previous execution passed long ago (a frame
    later), and the wait costs nothing. When the thread lags, it is the backpressure. State that one epoch's `Record` reads and
    the calling thread writes for another epoch, or outside the graphs, is the caller's to keep safe.
-   **Queued leases.** A run's lease is queued until the thread passes its execution: it has no points yet, and
    `RetireReachedLeases` skips it. Frame pacing and a kept copy that need its points wait for the thread first, which never
    waits for the calling thread, so the wait ends. A graph's first run after a staging by run (`RecordStagedCopies` with
    runs) counts a queued copy as not free, so it does not start its copies at copy 0 while one of them is still queued.
-   **Deferred deletions.** An `AssignmentScope` opens before `beforePrepare` and closes once the thread has published the
    execution's queue values. Deletions and descriptor releases made meanwhile (by the caller's commit, the passes' updates,
    the preparation) wait for a frontier that covers the execution.
-   **Graphs replaced while an execution is queued.** The replaced graph's frame production is cancelled behind its queued
    execution, on the thread (`RenderGraph::CancelFrameProduction`, which waits for nothing). The graph is retired by the point
    taken after that (`SubmittedPoint`, with its pending part). It is released once that point is passed and reached and its tasks
    have drained. `DestroyGraph` drains the thread first. `SetKeptEpochs` waits for an epoch that stops keeping.
-   **Failures.** An execution that throws on the thread fails its epoch. The thread logs it and goes on with the other
    epochs. The epoch's next `ExecuteFrame` throws `EpochFailedError` (and reports it, `PollEpochFailures`), a frame later than
    without the thread. A rebuild recovers, as for any failed epoch.
-   **What the caller must do.**
    -   Drain the thread (`DrainSubmissions`) before anything that must reach the GPU after the epochs submitted so far: a
        device or queue wait, a present, another queue user's submission. `SubmittedPoint` and, with `Desc::queuedSeals`,
        `SealedPoint` have a pending part until the thread passes them.
    -   Keep the execution's host data alive until the thread passes it. `UpdateExecutionContext::ownedHostData` is kept by
        the execution; a bare `hostData` pointer must outlive it.
    -   The extensions' `AfterExecute` runs after the hand-over. Its external client submissions are queued behind the
        execution (below). A direct `rhi::Queue::Submit` there is not: drain the thread first.
    -   `GetLastPresentDependency`, `LastPersistentExecuteTimings` and `LastKeptRun` are written by the thread. Read the
        thread's reports instead (`TakeSubmittedExecutions`). `LastFrameTimings` then covers the calling thread only.
    -   State that an epoch's passes read when they record at execution, and that the caller changes outside that epoch's
        `ExecuteFrame`, waits for the epoch first: `WaitForEpochExecution(epoch, why)` waits until the epoch's last execution
        has gone through the thread. BR's CLod ray tracing system advances its frame count this way.
-   **Admission retirement.** An execution holds the runtime's sequencer from its admission to its commit. The owner thread's
    retirement (`RetirePersistentExecutions`) skips the admission's part while the sequencer is held, and with the thread busy
    it would fall behind until the admission runs out of frames ("Synchronous frame capacity exhausted"). So each execution also
    retires its graph's completed admissions when it takes the sequencer (`SubmitPersistentSegment`).
-   **Dropped external executions.** The graphs' timelines wait for the signals of every external execution, and `StopAsync` waits
    for the timelines. So the host settles what its caller gave up. It keeps a weak reference to each execution it issues, and
    the execution's shared `Progress`, which holds each segment's waits and signals.
    -   An execution its caller dropped unsettled is settled when the next one is made, and at `StopAsync`. So is one nobody took,
        at `StopAsync`. Its unsettled segments are signalled unexecuted, with a warning: an empty graphics-queue submission per
        segment, as `SignalExternalExecutionUnexecuted` makes.
    -   An execution still held is never settled by the host: its caller may execute it on another thread at any time. The caller
        executes it or signals it unexecuted before it stops the async epochs.
    -   `Execute` and the host claim each segment by compare-and-swap on `Progress::settled`, so each is settled once. Executing a
        segment already settled throws.
    -   Test: `PersistentVulkanHostTests external`.
-   **Statistics.** `SubmitThreadStats` counts the executions, the failed ones, the calling thread's waits for queued
    executions by reason (`epochWaits`, `epochWaitsByReason`), and the external client submissions queued behind the thread
    (`externalQueued`). The statistics manager's query state is shared by the thread
    that records and submits and the one that retires runs, so it is under a lock (`StatisticsManager::m_queryMutex`).
    Pass registration (`RegisterPass`, on build threads) takes it too, and a recording looks its passes' indices up in a
    table taken once (`IStatisticsService::PassIndices`) instead of reading `GetPassNames` while passes register. The host's
    owners of failed or uncertain submissions are under a lock of their own (`m_uncertainOwnersMutex`): the thread adds to
    them.
-   Test: `PersistentVulkanHostTests sync-submit` (and `sync-submit inline`): every `sync-reuse` check with the executions on
    the thread and queued seals; an execution still queued when `ExecuteFrame` returns, and the epoch's next `ExecuteFrame`
    waiting for it; frames back to back; a graph staged by run attached while the old graph's last run is still queued on copy
    0 (the new graph's first run takes copy 1); and a pass that fails to record on the thread. `placement sync-submit` and
    `shared-rebuild sync-submit` run those scenarios on the thread, the second also attaching each set while a frame of both
    epochs is queued.

### External client submissions behind the submission thread

With `Desc::executeOnSubmissionThread`, every graph's external client (`RenderGraph::GetExternalClient`) gets the host's router
(`ExternalSubmitRouter`, `ExternalClient::Desc::router`). An `ExternalClient::Submit` made off the thread while the thread still
has entries queued (or while the calling thread holds entries back, `HoldSubmissions`, which are then pushed first) is split:

-   `Record` runs at once, on the calling thread: the caller's commands, the publication built from the accesses, the backings
    current then. The caller's by-reference captures are only valid during the call, so this part cannot wait.
-   `SubmitRecorded` (admission, barriers, queue submission, commit) is queued on the thread behind what is queued, as a
    closure. So the submission follows every execution queued before it, as it would without the thread. Its admission starts
    from the states those executions leave.

A submission made on the thread itself (a pass that submits through the client while it records there), or with nothing
queued, is made at once, as without a router: everything the thread was given is on the queues by then.

-   **The returned signal.** A queued submission has no value on its slot's timeline yet. `Submit` returns a value reserved at
    once on a timeline of the client's for queued submissions (one per slot), which the queued submission also signals.
    Values are reserved and pushed under one lock, and the thread submits in push order, so each such timeline rises in
    submission order. Waiting on the signal before the thread gets there just waits longer. A value on the slot's own
    timeline would not work: a submission made on the thread meanwhile would take the next value and reach the queue first.
-   **Failures.** A queued submission that fails on the thread cannot throw to its caller, who has returned. It is logged, and
    its reserved value and the caller's `signals` are signalled on the queue without the work, so no wait on them hangs. Before
    that, the returned `Signal`'s `failed` flag is set (`Signal::Failed()`). A caller that keeps the signal checks it once the value
    is reached, and drops or retries the work instead of reading its results.

    `FailedQueuedSubmissions()` counts them. `Record`'s own errors (a resource without a backing) still throw from `Submit`.
-   **Order with the body.** The body is recorded before the work it follows is admitted. That was always the contract
    (`Record`: "it must not depend on the state a resource is in beforehand"). Queueing only widens the gap.
-   **Lifetime.** A client waits for its queued submissions in its destructor (not on the thread, where it would wait for its
    own queue). A graph replaced while its client has queued submissions is retired by a point taken after them, so its client
    is destroyed only after they passed.
-   **The host's end.** The router closes when the thread stops. Later submissions are made on their calling threads.
-   **What is not covered.** Direct queue submissions (`rhi::Queue::Submit` on a queue the host submits to) and device waits
    are not routed: drain the thread first (`DrainSubmissions`), or put them in a closure (`EnqueueOnSubmitThread`).
-   Test: `PersistentVulkanHostTests sync-submit` step 5: a copy of the epoch's output made with nothing queued is not queued; one
    made while the epoch's execution is held in the queue is queued, has not run while the thread is held, and copies what
    that execution wrote once the thread goes on (with the router bypassed it copies the frame before); two in a row take
    rising values on the slot's queued timeline; one made in a closure on the thread is made there.

### Kept recordings' timestamps from shared pools

A kept recording's own timestamp queries (`IStatisticsService::CreateOwnedTimestamps`) are a slice of a shared timestamp pool
and readback buffer (`StatisticsManager::TimestampBlock`, 32768 queries each, by queue kind), not a pool of their own. Making
a pool and buffer cost about 0.15-0.5 ms, once per recorded batch; a block is made once. A slice is given back when its
recording goes (once its submissions are complete), and is used again only once 8 frames began since (`kRecycleFrames`). A
recording's queries are `first` .. `first + 2 * capacity - 1` of `poolHandle`; they resolve into `readbackBuffer` at
`first * stride`. Test: `sync-submit` step 6 (slices do not overlap, a released slice waits its frames and is used again from
the same pool, and recording timestamps read back).

## Live and published recordings

With `Desc::reuseRecordings` (`RenderGraph::Impl::SetPersistentRecordingReuse`), tickets record replayable recordings: a segment
with nothing late-bound (no rebound slot, no incoming effect), every pass reporting its revision (`void
Revision(std::vector<uint64_t>&) const`: what its recording depends on beyond its bindings), and every pass replayable
(`PreparedPass::IsReplayable`: no submission, completion or abandonment callback, no external signal, no dependency lifecycle
effect). Pipelines and other objects a recording binds are retained by the recording itself (`RecordingRetention`, on
`OwnedRecordingList`).

-   **Live epochs.** Without replayable recordings, a live ticket's recording is used once and nothing keeps it. A ticket
    that `beforeSubmit` made stale is prepared again, for the same run lease. A live epoch takes no revision recording.
-   **Kept live recordings** (with `Desc::reuseRecordings`). A live epoch's runs take kept copies instead of new leases.
    -   A kept copy is a lease whose LatchBlock regions are pinned to its index, like a published copy's. The epoch makes
        copies as its runs need them, up to `Desc::liveCopiesMost`. A run that finds none free takes a lease of its own and
        records (`AsyncStats::liveSpilled`).
    -   Each copy keeps the last replayable recording made for it. The next ticket of the copy binds that recording when it
        is still current: the same build of the graph, the same version in every versioned slot it bound, and every pass's
        revision unchanged. Nothing is prepared or recorded for it. The submission checks the revisions again after the
        commit, and a stale one is prepared again for the same copy, as for any live ticket.
    -   Before a copy is reused, its regions are cleared in every arena block, whatever its policy
        (`LatchBlock::ZeroStableRun`), with its run gates' open bits. A block that the run's commit does not write then reads
        zeros, as a new lease's would.
    -   Passes recorded at execution are still recorded at each submission (`PreparedPass::RecordAgain`).
    -   Statistics: `AsyncStats::liveReused`, `liveKept`, `liveUnkeepable` and `liveSpilled`.
-   **Kept recordings of synchronous epochs** (`GraphHost::SetKeptEpochs`, without async epochs; `Desc::reuseRecordings` is
    not needed). `ExecuteFrame` keeps recordings for the listed epochs on the calling thread.
    -   Each kept epoch has `framesInFlight + 1` kept copies: leases whose LatchBlock regions stay at their index. Its runs take
        them in turn, so a copy's last run is complete when it is taken again (frame pacing waited for the epoch's run
        `framesInFlight` back). Each run clears the copy's regions first (`LatchBlock::ZeroStableRun`), then runs
        `beforePrepare` and the passes' `Update` as before.
    -   The preparation then binds the frame: placements, versions, rebindings, the publication's bindings. It checks the copy's
        kept recording against them. The first condition that fails names the record, in this order: the graph's placement
        serial (`frame placement`: a frame placement version taken in place, a prepared re-placement installed, an alias plan
        installed at a preparation), the publication (`new executable`, `binding: <resource>`, or a slot the epoch does not
        bind), each versioned slot's version by its own number (`version: <resource>`; a version of a resource the epoch does
        not bind leaves it current), the bindings object, the descriptor heaps, the backings it bound (`backing moved`), each
        pass's revision (`revision: <pass>`) and skip answer (`skip: <pass>`), and the timelines its waits are on
        (`foreign timelines`). A copy with none records for `first run` or `not kept: <why its last recording was not kept>`.
    -   A current recording is admitted and submitted with this frame's waits and handoff: nothing is prepared or recorded.
        Passes recorded at execution are recorded inline at each submission (`SetInlineAtExecution`; `PreparedPass::RecordAgain`).
    -   Otherwise the epoch prepares and records as before. The recording is kept for the copy when every pass reports a
        revision, no per-frame version (a swapchain image) is bound, the admission has no incoming effect, its late passes and
        packets are replayable. Otherwise the copy keeps nothing, and why is kept as its next run's reason.
    -   A rebuilt graph starts with no kept recordings, unless they were recorded ahead (staged recordings, below). `SetKeptEpochs`
        without an epoch drops its graph's.
    -   Statistics: `FrameTimings::kept` (the run's outcome), `GraphHost::TakeKeptStats` (runs, reused, kept, not keepable,
        and the reasons' counts), `RenderGraph::LastKeptRun`.
    -   **The revision audit** (`GraphHost::SetKeptRecordingAudit(everyN)`, `RenderGraph::SetKeptRecordingAudit`; off by
        default). Every N-th reuse of a copy also prepares the epoch's passes. It compares each pass's frame data with the
        frame data the kept recording was prepared with (`PreparedPass::AuditFrameData`), then abandons what it prepared; the
        run still submits the kept recording. A pass whose frame data differs while its revision is the same misses an input
        in its `Revision()`: it is counted by name (`KeptRun::auditMismatches`, `KeptStats::mismatches`) and warned about once.
        Frame data compares by `operator==`, by bytes for a type with a unique byte representation, and always equal for an
        empty type. Other frame data is counted as not comparable. A recording keeps its passes' frame data only while the
        audit is on. The audit sees only frame data: what `Record` reads elsewhere (a manager's state, a pipeline's payload)
        stays the revision's job.
    -   A pass declared with `RenderPassBuilder::RecordAtExecution()` (as `ExternalPassDesc::RecordAtExecution`) is recorded
        inline at each submission of a kept recording, with the frame data it was prepared with. Values it needs per run come
        from elsewhere, for example state its `Update` writes. It must be replayable (no lifecycle effect, callback or external
        signal), or the recording is not kept. The builder's flag counts for an extension's pass (`ExternalPassDesc`) as well as
        for a pass the graph builds. Before BR's M6 step 9b the graph read only the description's flag for an extension's pass:
        such a pass was recorded ahead, in a batch with other passes, and a kept recording submitted its commands again
        without recording it.
    -   **Staged recordings** (`GraphHost::RecordStagedCopies(graph, frame)`). A graph `BuildEpochGraph` made can record its
        kept copies on the thread that built it, before it is staged or attached. Each copy is recorded for its own lease, as its
        first run would be, and the attach adopts the recordings with the graph. So the first runs after an attach submit kept
        recordings instead of recording on the host's thread.
        -   `frame` stands in for the frame the first runs prepare: its host data, owned host data and resolver capture context
            (an application gives its frame inputs for the build). The passes' `RenderGraphPass::TakeFrameValues` run with it, then
            their `Prepare` and `Record`. Their `Update` does not run, nothing is uploaded, and nothing is admitted against the
            ledgers or submitted: the body is recorded from a plan (`SynchronousAdmission::PreparePlan`), as a ticket's.
        -   `TakeFrameValues` is the part of a pass's per-run work that its `Revision` and `Prepare` read: values it takes from the
            host data, with no side effect beyond its own members. The graph calls it before `Update` at every run. A pass that
            takes those values in `Update` instead has its staged recording found stale at the first run (`staged: revision:
            <pass>`).
        -   A copy's first run checks its staged recording as any kept recording. It also prepares the passes once and compares
            each pass's frame data with the staged ones (as the revision audit does). The staging's host data may differ from the
            run's in what no revision names. On a difference the run records from that preparation instead (`staged: frame data
            of <pass>`), so a staged recording never runs with other frame data than its first run's own. Any failed check is
            named with a `staged: ` prefix; `KeptRun::staged` and `KeptStats::stagedReused`/`stagedRecorded` count them.
        -   Nothing is recorded ahead (`StagedRecordings::why`) for an epoch that keeps nothing, whose copies do not exist yet (it
            has not run), whose graph has a pass without a revision (checked before anything is prepared: such a pass's
            `Prepare` may do what only the host's thread may), whose alias placement is left to the attach
            (`PlaceDeferredAliasesAtBuild` refuses), or whose recording cannot be kept. A pass whose `TakeFrameValues`,
            `Prepare` or `Record` throws on the stand-in frame refuses the staging the same way (`its recording failed: ...`);
            the build is unaffected, and the copies' first runs record.
        -   What only an `Update` sizes or takes is missing from a staged recording. A pass whose first `Update` in a new graph
            grows a buffer (a new backing: `staged: binding: <resource>`) or takes a value its revision names
            (`staged: revision: <pass>`) has its copies recorded again at their first runs. Such a pass can size from the build's
            frame at its declaration, or take the value in `TakeFrameValues`, when the value does not decide its declarations
            (`DeclaredResourcesChanged`). A pass that redeclares when no `Update` ran (a "changed" flag that starts set and only
            `Update` clears) redeclares for each staged copy.
        -   Test: `PersistentVulkanHostTests sync-reuse` (and `sync-reuse inline`): a graph built on another thread records its 4
            copies there; after the attach 8 runs reuse, 4 of them staged recordings, and the copy pass records nothing (inline:
            once per submission). A staging with another input of the write pass's frame data records each copy again, named
            `staged: frame data of test.write`; a revision changed after the staging, `staged: revision: test.copy-to-host`.
        -   Staging is all or nothing per epoch, also with batch reuse (below): an epoch with one pass without a revision records
            nothing ahead. Staging the batches whose passes all report revisions is not done yet.
    -   **Batch reuse** (`GraphHost::SetKeptBatchReuse`, `RenderGraph::SetKeptBatchReuse`; off by default). A kept recording is
        checked per batch. A batch body depends only on its own passes and the compiled graph: its entry barriers are recorded
        at submission, and its barriers between passes come from the compiled graph's barrier plan.
        -   First the conditions every batch shares are checked for the whole recording, as without batch reuse: frame placement,
            publication, versions, bindings, descriptor heaps, backings and foreign timelines. A failure records every batch.
        -   Then each batch: it is current when its packet was kept (every pass of it reported a revision, a late pass is
            replayable, the packet is replayable) and its passes' revisions and skip answers are unchanged. When every batch is
            current the recording is submitted as it is. When some are, the run is partial (`KeptRunOutcome::Partial`): only the
            stale batches' passes are prepared, the sealed frame leaves the others out (`SealPersistentFrame`'s `absent`), their
            jobs take the kept packets (`FrameRecordingJob::reuse`), and the merged recording is kept with each batch's
            revisions. So an epoch with passes that report no revision still submits its other batches again.
        -   Per batch reasons: `KeptRun::batchesReused`, `batchesRecorded`, `batchReasons` ("not kept: uncheckable: <pass>",
            "revision: <pass>"), summed in `KeptStats` with `partial`. Once per executable the graph logs each batch's passes,
            the ones without a revision marked, and why a batch is not kept (`Kept recording batches (epoch N)`).
        -   The revision audit compares the passes of the batches a partial run submits again (prepared for it only).
        -   A publication of one slot still records every batch: per-slot batch invalidation (only the batches that bind the
            slot) is not done.
        -   Test: `sync-reuse inline` (the late copy is a batch of its own): a revision of the copy makes 4 partial runs, the
            write's batch submitted again and its pass not prepared; a copy pass without a revision records its batch at every
            run while the write's is reused, and the audit compares the write. `sync-reuse` (one batch): a stale pass records
            the batch whole.
-   **Published recordings** are a revision-driven epoch's (below): recorded once, submitted many times.
-   **What a replayable recording leaves out.** Profiler GPU zones and GPU statistics queries the statistics service owns.
    With `GraphHost::SetRecordingTimestamps` a replayable list owns its timestamp queries instead
    (`IStatisticsService::CreateOwnedTimestamps`), read when its run retires. A recording keeps the mode it was made with.
    Switching the mode builds the graphs again, or with `RecordingTimestampSwitch::RecordAgain` leaves them: the caller then
    asks for its recordings again (`EpochRecordingTimestampsCurrent`) and submits the old ones until the new are ready.
-   **Statistics.** `AsyncStats::recorded`.

## Revision-driven epochs

`SetAsyncEpochs(epochs, revisionEpochs)` makes the listed epochs revision-driven. Their recordings are made ahead, for a
revision the host's scene supplies (CS's DCLF scene revision), and nothing about them is recorded at submission.

-   **Published copies.** A list cannot be pending twice, so a recording is published as `framesInFlight` copies
    (`EpochRecording::copies`). Copy i is recorded for its copy's lease (`RunRef::Copy(lease, i)`), whose LatchBlock regions
    are pinned: every submission of the copy reads the same place. The epoch's copies' leases are made at its first use and
    kept for the host's life.
-   **Taking a copy.** A revision-driven ticket takes an idle copy, else the least recently submitted copy whose last run is
    done or behind a seal, which it waits for on the host thread. When every copy holds an unsealed run that is not done,
    the epoch's next ticket waits for the next seal or a completion. Meanwhile `SubmitEpoch` throws `EpochCopiesBusyError`
    (an `EpochFailedError`): nothing was submitted, the epoch has not failed, and the caller skips that run. One warning
    is logged per epoch.
-   **`RequestEpochRecording(epoch, hostData, done)`.** Lock-free, from any thread, safe across a build. The host thread
    records each copy for `hostData` once that copy's last run is done (never waiting for it), and calls `done` once with
    the recording, the error that stopped it, or `EpochRecordingDropped` when a build stopped the host thread first. A
    request for a live epoch completes with an error.
-   **Candidates are recordings.** A revision-driven ticket prepares nothing from live state. The revision recordings its
    caller still holds are its candidates (their copy for the ticket's run), and `SubmitEpoch(epoch, beforeSubmit, owner,
    recording)` binds one, or the one `beforeSubmit` chose (`UseEpochRecording`).
-   **Immutable inputs.** A recording for a revision resolves the graph's resolvers through it (`ResolverCaptureContext` of
    `IHostExecutionData`), and its frozen bindings hold the backings and descriptors it was recorded with. A buffer that
    grows does so by versions (`VersionedBuffer`, below), never in place.
-   **Statistics.** `AsyncStats::revisionCopiesRecorded`, `revisionRecordings`, `revisionSubmissions`, `copyWaits` and
    `copiesBusy`.

### Segments: copies by frame slot, host-data skips

A host that declares its frame (Community Shaders' declared frame) records an epoch once per description of it and keeps the
recording per frame slot. These options serve it; each is independent of the others.

-   **Copies by frame slot.** `SetEpochCopy(epoch, copy)` names the published copy the epoch's next run takes. The ticket
    prepared ahead takes the copy after the one submitted last. When the caller names another, that ticket is given back and
    one for the named copy is prepared (`AsyncStats::copyRepins`). `EpochCopyRun(epoch, copy)` is that copy's run, so the
    host can address the copy's LatchBlock regions and run gates by its own slot. The copies' leases are made by
    `SetAsyncEpochs`, so the call is safe on any thread.
-   **Staging runs.** `EpochStagingRun(epoch, copy)` is a lease index of its own per published copy, made with the copies and
    never opened for a run, so no recording reads it. A host that gathers a copy's values at several points before it takes
    the copy writes them there (`UseRun(run)` makes it `CurrentRun()` until `EndHeldRun`). Inside the copy's `beforeSubmit`,
    `LatchBlock::CopyStableRun(staging, copy)` makes the copy's regions an exact copy of the staging ones (a block with nothing
    staged reads zero), whatever the blocks' policy. It runs after the host's own clear of the copy's Zero blocks, so that
    clear only shortens it. `RunGate::CopyOpenAll` and `RunSlotsRegistry::MoveAll` move the gates' open bits and the run
    slots the same way: a slot that stored nothing at the staging run is dropped at the copy. No ticket is held while the
    values are gathered. A staging run's regions are plain host memory
    (`LatchBlock::MarkHostOnlyRun`): the arena's GPU-visible memory is write-combined, and reading it back for the copy cost about
    0.8 ms a stage.
-   **One copy at a time.** `RequestEpochRecording(epoch, hostData, done, copy)` records that copy alone. The other copies of
    the recording stay null, and it is a candidate only for runs of that copy. A host that asks for the copy its next run
    takes waits for no GPU work: the copy's last run is a whole cycle of slots old.
-   **Private alias pools.** `SetPrivateAliasEpochs(epochs)` keeps the listed epochs' transients out of the shared alias
    arena. In the shared arena another epoch's transients took their memory between two of their executions, so every
    admission found alias activations and planned against the ledgers instead of taking its predicted plan.
-   **Current versions.** A revision's recording binds the versions it was recorded with. `EpochRecordingVersionsCurrent(recording,
    copy)` says whether every versioned slot that copy bound still has that version as its current one, so a host whose revision
    names no versions records again only when a slot its epoch uses moved.
-   **Passes the host data turns off.** `RenderGraphPass::SetSkipWhen(predicate)` is asked at each preparation with the
    preparation's host data. True marks the prepared pass skipped ahead (`PreparedPass::SkippedAhead`): its recorder records
    only the barriers around it, whether it is recorded ahead or at execution. The answer must depend on the host data alone.
-   **Repeated alias activations are predicted.** A graph whose transients share memory activates the same aliased backings at
    each execution (the last transient of one execution occupies what the first of the next one takes). Such an admission used
    to plan against the ledger every time. A prediction now keeps the activations it was made with
    (`StatePrediction::activations`), and stands for an admission that activates the same backings. Community Shaders' deferred
    segment: admission 103 us a run before, 8 us after.
-   **Test.** `PersistentVulkanHostTests segment`: a revision-driven epoch, runs pinned to their slots, a re-pin after a
    skipped slot, a revision that turns the write off, and a one-copy recording.

### Versioned resources

A versioned resource (`org::VersionedBuffer`, `org::VersionedTexture`, both built on `org::VersionedResource`) changes its
backing by versions. A version is immutable. A new allocation is a new version, and the old version stays alive until the
last thing holding it lets go: a revision, a recording's bindings, a frame in flight. This is the one runtime model for "a
declared resource gets another backing". Passes declare the versioned resource itself, since it is a resolver.

-   **Making versions.** `Make(next, owner)` makes a pending version on any thread. `Adopt` makes it current on the owner
    thread, and `Publish` does both. `owner` is kept alive with the version, such as the lease of a pooled backing.
    `VersionedBuffer::GrowStructured` and `GrowBytes` make, materialize and adopt a buffer at another size.
-   **Tickets follow by themselves.** A live ticket and a live epoch's kept recordings know the versions their slots bound.
    Once a slot they use has another current version, the ticket is prepared again at its submission, and the host lets go of
    the kept recordings. Versions of other resources cost them nothing. A pass that reads the current version of a resource it
    does not declare must name it in its revision (`RevisionHash`), like any other state it reads.
-   **Image versions.** `VersionedTexture::CreateImage`, `PublishImage` and `MakeImage` take any texture resource, such as an
    imported or exported image (`ExternalTextureResource`), under the same rules. Such a version's `texture` is null.
-   **Shape class.** Every version must have the first one's shape class. For a texture that is its format and mip count. A
    buffer has none, since its size is not part of its graph slot. `Make` rejects a version of another shape class. A
    resource of another shape is a new resource: its passes are declared again, which rebuilds.
-   **Array-size versions.** A texture version may have another slice count, like another extent. The slice count is part of
    a graph's slot, so a graph lowered for one count binds only versions of that count (`BindVersion` throws otherwise).
    While a version of a new count is pending, it is the resource's reshaped version (`VersionedResource::Reshaped`). A graph
    built then (`GraphHost::BuildEpochGraph`) is lowered for it and binds it until it is current; running graphs keep binding
    the current version. The owner asks those builds after making the version, and adopts it at the boundary where they
    attach, once `GraphHost::EpochsAwaitingSlices` is empty. A version of the current count again clears the pending one.
    Test: `RebindingGpuTests` (`RunArraySizeScenario`).
-   **Revisions.** A preparation for host data binds the version the data names (`IResourceVersions::Find` for a buffer,
    `FindTexture` for a texture), or else the current one.

A versioned resource has two binding times.

-   **Prepare-time binding, the normal mode.** The graph gives the resource one slot, keyed by its `SlotID`, whatever version a
    declaration names. No publication binds that slot, so a new version is never a binding edit, a group membership change or
    a relowering. Each preparation, a plain frame or a ticket, selects the version and binds it twice:
    -   as a frame rebinding (`persistent::FrameRebinding`), so admission, barriers and the state ledgers follow the version's
        backing, and the upload planner sees it among the admission's backings;
    -   as an overlay of the publication's bindings (`FrozenExecutionBindings::Overlay`), which preparation and recording read.
        The overlay copies nothing of the base. Its binding owns the version, so whoever holds the bindings holds the version.

    Admission interns the backing sets that rebindings make (`SynchronousAdmission`'s rebound sets): a frame that rebinds the
    same backings gets the same set, so plans, predictions and access streams are shared as for the publication's own set. The
    graph also keeps the latest overlay, so preparations that bind the same versions get the same bindings object and a kept
    recording made with them still matches. A recording keeps its frame rebindings, and a revision ticket admits it with them
    again. A recording that binds a per-frame resource (`IVersionedResource::PerFrame`, the swapchain) is never kept.
-   **Late binding** (`VersionedBuffer::CreateLateBound`, `PublishLate`). For data a host publishes after the recordings that
    read it. Shaders read it through a bindless index, so no recording binds it. Declarations always resolve to a fixed
    stand-in, which the graph binds like any resource. The upload planner takes each batch that declares the stand-in as a
    user of the live version's backing. Readiness is either the staged uploads (`LateReady::Uploads`) or the frame wait
    (`LateReady::FrameWait`; with scoped frame waits only the batches that declare it wait).

The swapchain (`RenderGraph::SetSwapchainResource`, still a `DynamicResource`) uses prepare-time binding: an adapter makes it a
per-frame versioned resource whose version is the image the wrapper points at.

What stays separate:

-   **Re-import and rebuild**, for a change of shape or format: a new resource and a structural build.
-   **Transient aliasing**: alias pools place transient resources; their placements are planned by structural builds.
-   **Other resolvers** with several members keep resolver groups, whose membership changes are binding edits.
-   **Rebind slots** (`IDynamicDeclaredResources::RebindsConcreteResources`) and **job graph parameters**
    (`GraphDesc::Parameter`). Pointing one at another resource may make two slots share a backing, or stop sharing one,
    which changes the schedule. A frame rebinding may not do that, so these stay binding edits.
    The new schedule can contradict the order the transients were placed for (say, by-level order ran a later-authored pass
    first, and now it reads what an earlier-authored one writes). The frame then places them again, in the same preparation
    (`ORG.Persistent.BindingEditRealiases`). While a structural build is pending, the frame waits for it and installs it
    with the new bindings.
-   **A version's backing is the versioned slot's alone.** A frame rebinding may not use a backing another slot of the
    graph binds, so a version must not also be declared directly or through another resolver.
-   **A backing change while a structural build is pending** (fixed 2026-12-08, BF-43). A resize gives a buffer a new backing
    of its own, and the backing poll rebinds a slot when the slot's `RotationKey` differs from `entry.bound`. A pending build's
    alias plan also binds its resources into the build's own edit (`pending->edit`) on the owner thread. That bind goes into
    `bindingLog`, so the install replays it. For a backing of the resource's own, it does not update `entry.bound`: the
    live publication still binds the old backing, and the poll must still see the slot as changed and rebind it live.
    Before the fix the bind set `entry.bound`. The poll then skipped the slot, and the live graph kept the released backing
    until the build installed. In CLod, that was one frame of undersized raster-bucket argument buffers.
-   **A placement change reaching a binding edit** (hardened 2026-12-08, BF-46). The backing poll and a pending build's
    binding-log replay make binding-only edits, and `GraphEditTransaction::ReplaceBinding` throws ("Binding replacement
    requires a structural alias edit") when the new binding moves the slot's alias placement or gives it one. The poll can
    meet a slot whose resource another epoch's graph moved or gave back without this graph following it through
    `adoptedBackings`, or while a structural build is pending, which blocks the forced re-placement. `BindEntryOnly` asks
    `AdmitsPlacementOf` first. If the change is not admitted, the slot keeps its binding and `entry.bound`, and
    `placementMovedUnderBinding` makes the next preparation without a pending build re-place in a structural edit, as for a
    moved adopted backing. The replay skips a logged version whose placement the result's plan replaced, because the plan's
    binding is the newer one.

What is left of the older mechanisms:

-   `DynamicResource` stays. It is the swapchain's wrapper, and rebind slots and job graph parameters use it. It is deprecated
    for anything else.
-   `BufferBase::SetBacking` (protected) still replaces a buffer's backing in place. BasicRenderer's growable buffer classes
    (`DynamicBuffer` and the structured buffers built on `BufferBase`) still grow this way. It is deprecated for graph
    resources.
-   `Buffer::ResizeBytes` and `ResizeStructured` change an unmaterialized buffer's size, such as a transient's or a pooled
    backing's before it materializes. On a materialized buffer they replace the backing in place, which is deprecated for
    graph resources.
-   `DynamicGloballyIndexedResource` is gone.

## In-stream execution

`GraphHost::SetExternalEpochs(epochs)` (`RenderGraph::Impl::SetExternalPersistentEpochs`) marks async epochs whose graphics
work the host executes itself, in its own command stream. CS runs them inside DXVK's command list through DXVK's
external-commands callbacks, so ORG's work does not end DXVK's list.

-   **The stream.** A batch is in the host's stream when its queue is the host's graphics queue or another slot on the same
    native queue (`RenderGraph::Impl::InHostStream`: a device that aliases an unset queue kind to the graphics queue). Its batches
    are recorded as secondaries (a pool per stream slot). Batches on other queues are recorded as primaries and submitted by
    ORG on their queues, at the ticket's submission.
-   **Segments.** `TakeExternalExecution` returns an `ExternalEpochExecution`: an ordered list of segments. Each holds the
    lists recorded ahead of it, its batches (secondaries, or late batches recorded at execution), and the waits and
    signals of the host submission that holds it. A segment's signals include the graph's values for its batches on the
    graphics timeline, so retirement, run leases and later tickets work as for a submitted epoch.
-   **Where a segment starts.** A new segment starts where a stream batch waits for a batch off the stream.
-   **When it splits.** A segment is marked `split` when that off-stream batch waits, directly or through others, for a
    stream batch. The host must start a new submission for it, or the submission would wait for itself. DXVK attaches an
    external command's waits to the whole submission it lands in, so a split is a DXVK flush.
-   **Waits dropped in the stream.** Waits on a stream slot's timeline are dropped: queue order covers them.
-   **`exitSplit`.** Set when a batch off the stream waits for the stream. The host's wait for the epoch's off-stream work
    then starts a submission of its own.
-   **Uploads.** With queue-scoped uploads the off-stream users' uploads go to their own queue. Otherwise the stream's
    uploads get a segment of their own, with a value the off-stream users wait for.
-   **Execution.** `ExternalEpochExecution::Execute(segment, primary)`, on the host's thread, once per segment and in
    order. It binds the graph's heaps before each execution of secondaries, executes them, and records each late batch.
    Everything the primary had bound is undefined afterwards.
-   **Not executed.** A host that cannot execute a segment calls `SignalExternalExecutionUnexecuted(execution, first)`. That
    is a submission of no lists with the waits and signals of each segment from `first` on, and its late passes are
    abandoned.
-   **Passes recorded at execution.** A pass declared with `ExternalPassDesc::RecordAtExecution()` is in a batch of such
    passes alone, which must be in the stream. The ticket keeps their invocations and barrier plan, and the host's
    execution records them there: for work only known then, such as a CPU cull's draws.
    -   An extension can tell whether its graph's epoch is in the stream while it gathers its passes
        (`RenderGraph::PassEpochInHostStream`).
    -   **Skipped runs.** Just before such a pass is recorded, its recorder asks it whether it has nothing to do this run
        (`PreparedPass::SkipsAtExecution`, a typed pass's static `SkipsAtExecution`). It decides from what the run's
        commit wrote. A pass that skips records only the barriers around it, with no debug label, timestamps or
        `Record`. CS's image-space anchor registers some 70 gated passes, of which a run opens a few: the rest cost a
        barrier each instead of a recording on the host thread.
-   **Retirement.** No ORG queue sees the host's stream. So the runtime's deletion and descriptor-release frontier also
    covers every value given out on the host's shared timelines (`Runtime::RegisterAssignedTimeline`). An object released
    while an in-stream list that names it is still waiting in the host's stream outlives that list.
    -   The statistics' shared query pool and its readback buffers are replaced when a build registers a new pass. Each
        list holds the set it recorded with (`QueryRecordingContext::sharedQueries`), and a replaced set is deleted only
        when the last such list is released. This also covers lists recorded ahead, which the frontier cannot cover.
    -   A list whose set was replaced while it recorded writes and resolves no more queries. Its resolve would otherwise
        wait on the GPU for queries the new pool never wrote.
    -   Test: `TestAssignedTimelineRetirement` and `TestStatisticsPoolRetirement` (`tests/RuntimeTests.cpp`).
    -   A host's own work outside the graphs can use ORG objects too: draws in its stream that read a graph's buffers.
        `Runtime::NoteExternalPoint` names a value the stream signals after that work, and the frontier covers the latest one
        per timeline. `GraphHost::BeginExternalRun` notes its value there as well as with the descriptor releases. The
        stream must signal it, or deletions wait forever.
    -   A submission takes the queues' values, submits, then publishes them. A frontier taken in between misses them. So a
        deletion batch is not sealed while an `org::Runtime::AssignmentScope` is open (`SubmitTicket`, `ExecuteFrame`).
    -   No driver free on the host's thread. On Windows, freeing a GPU virtual address waits for the GPU. The GPU may wait for
        a signal of work the host's thread prepares, so a free there can wait forever (Community Shaders deadlocked this way
        on the RX 6600). `PrepareTicket` calls `Runtime::RetireDetached`, and a submission's retired objects go to
        `Runtime::DestroyDetached`. Both hand the objects to the runtime's deleter thread. A free there slower than 100 ms is
        logged, and one still running after a second is logged at the next hand-off.
    -   A retired object whose free takes over 100 ms is logged on its own (`DeletionManager::Retired::DestroyTimed`): its
        name and size, the `MarkForDelete`, seal and `Retire` callers (`std::source_location`), the frontier it was sealed with
        against each timeline's completed value, and every timeline now. A sealed point not reached is a frontier gap; all
        reached means the free waited for other GPU work or for the kernel.
-   **Test.** `PersistentVulkanHostTests`:
    -   `external`: a late pass in the stream.
    -   `stream` / `stream open`: a write on a compute queue and a copy on a copy queue aliased to the graphics one, with
        stream uploads (two segments, one split) and queue-scoped uploads (one segment, no split).
    -   `stream open home`: external home states, below.

## Inline execution

`GraphHost::SetInlineAtExecution(true)` (`RenderGraph::Impl::SetInlineAtExecution`) is for a host that owns its queues and has no
stream to run external epochs in. A pass declared with `RecordAtExecution()` in an epoch that is not external is then
recorded inline: at its place in the graph's order, in a primary list of the graph's, with the graph's barriers.

-   **When.** The late batch's packet records it in its own `Submit` (`PreparedRhiExecutionBatch::RecordInline`), on the
    submitting thread, just before the queue submission. For a ticket that is after the run's commit (`SubmitEpoch`'s
    `beforeSubmit`), so the pass reads what the commit wrote, as it would in the host's stream. A synchronous execution
    records it at its own submission.
-   **Into what.** A primary list from the batch's queue's shared pool (`OwnedRecordingList::inlineAtExecution`), begun,
    recorded and closed there, then submitted as any batch's: the batch's waits, its handoff list ahead of it, its
    external signals and its own signal. No secondary list, no extra submission, no full barriers. Any queue.
-   **Barriers.** The admission's, recorded around the passes as for any batch (`RecordOwnedRecordingCommands`). A pass that
    skips the run (`SkipsAtExecution`) records only its barriers.
-   **Reuse.** A recording with a late pass that is not replayable is never kept. A kept one (a revision's copies) records its
    late batch again at each submission (`PreparedPass::RecordAgain`), into the same list, which `Begin` resets: a copy is
    submitted only once its last run completed, so the list is never pending twice.
-   **Not here.** Tracy GPU zones (the submitting thread records while workers record other lists for the queue). Statistics
    are published at the frame slot's completion, as for an external epoch's late batch.
-   **Workers.** `GraphHost::SetLateRecording` moves the recording off the committing thread. The commit resolves each late
    batch (`ResolveAhead`: skip answers, untouched resources, the kept list it takes or the list it records into). A batch
    whose passes all set `kRecordOnWorker` (`PreparedPass::RecordsOnWorker`) is then recorded by a `LateRecordingJob` on the
    host's late recorder (runner tasks on the runtime's task service). The others are recorded on the committing thread, a
    fallback that `SetLateRecordingStrict` makes fatal, as it does a ticket's batch that reaches `Gather` unrecorded. A synchronous
    execution's batches are always recorded there, on the thread that submits, and are no fallback.
    A pass whose recording needs inputs the commit started but may not have finished, such as culls on a pool, says when
    they are in (a typed pass's `WhenRecordable`). Each such pass adds a gate to its job, and the recorder queues the job
    only once every gate is open, so a runner never waits inside a recording, and never holds a pool lane that the work it
    waits for needs. `Gather` waits for the job (`JoinLateRecording`): for its gates first, then for the worker; a ready job
    no worker has claimed yet is claimed and recorded by the waiter, so a submission never waits on a job no thread will run. The committing thread records no job while it blocks. A job owns
    what it reads beyond its run (its ticket and the graph's services), so it may finish after the committing thread started
    its next frame. The committing thread waits for all of them only before another thread drives the host
    (`JoinLateRecording`). Abandoning a ticket's admission waits for its job first. `WorkerJoin` waits for each job at once,
    to find code that reads the committing thread's state.
-   **External epochs** keep their behaviour: their late batches are their host's to record.
-   **Extensions** ask `RenderGraph::PassEpochRecordsAtExecution()` (in the stream, or inline) before they set
    `RecordAtExecution`. Without either the graph refuses the pass.
-   **Test.** `PersistentVulkanHostTests <mode> inline`: the copy pass of `sync`, `async`, `reuse` and `revision` recorded
    inline, once per submission.

## Interop options

Nothing in ORG requires the following options. They are for hosts whose own GPU work shares resources or queues with
the graphs.

-   **Queue boundary** (`Desc::queueBoundary`, `RenderGraph::SetExternalQueueBoundary`). A full barrier at the entry and/or
    exit of each execution on the queues it shares with the host. It orders the host's own work around the graph's on that
    queue, which the graph's ledgers do not see.
-   **External home states** (`Desc::externalHomeStates`, `RenderGraph::Impl::SetPersistentExternalHomeStates`). Every texture the
    host owns (`Resource::HostOwned`: `ExternalTextureResource`) leaves every execution in its home state on the graphics
    queue: its declared incoming state, or the state its first use expects. The host then finds its own resources where
    it left them.
    -   A last use on another queue releases the texture to the graphics queue. The plan's `homeAcquires` acquire it there,
        after its producers: in a list submitted after them, or a trailing segment of an in-stream execution. That segment
        is split only when no segment since the last split already waits for the same points.
    -   An execution takes a host-owned texture from the graphics queue at entry.
    -   On Vulkan, a pass that touches an exclusive resource stays on the graphics queue anyway. So the queue transfer
        applies to textures the host shares concurrently, and to D3D12.
    -   Everything else flows through the ledgers.

## Shared alias arena

A host's graphs place their transients into one `PersistentAliasArena` (`RenderGraph::Impl::SetPersistentAliasArena`;
`GraphHost::AliasArena`).

-   **Packing.** Each graph packs its own transients from offset 0 of a pool (`PlanPersistentAliasPlacement`, unchanged).
    Transients of different epochs therefore overlap the same memory.
-   **Size.** A pool is as large as the largest requirement of any graph placed in it, with headroom. It shrinks when every
    graph needs less than half of it.
-   **Safety.** The runtime's alias ledger, which every graph shares through the sequencer. A placement's first use waits
    for the last use of any overlapping placement by another graph's earlier execution, and enters from Undefined.
-   **Growth.** A graph that needs more grows the pool into a new generation, with headroom (the settings' pool growth
    headroom, 1.5 times by default), so growth stays rare. The other graphs' placements keep the earlier generation alive
    and share nothing with the new one. `RenderGraph::Impl::PersistentAliasPlacementsCurrent` reports that, and `GraphHost`
    rebuilds those graphs at the next build point, which places them in the current generation and frees the old one.
-   **Reported instead of rebuilt.** With `Desc::reportStaleAliasPlacements`, the build point leaves those graphs alone.
    `StaleAliasPlacementEpochs()` lists their epochs, and the application rebuilds them through `BuildEpochGraph`. A detached
    build places its transients at its first preparation after the attach, where it may grow a pool.
-   **Test.** `PersistentVulkanHostTests arena`: two epochs whose scratch buffers share one pool at offset 0 (the second's
    write on the compute queue). Each epoch's copy reads what it wrote, synchronous and async.
-   **A plain transient that several epochs' graphs bind is never placed.** Each graph packs its own pools from offset 0 and sees
    only its own uses, so another epoch's transient would lose its bytes. No layout moves one either: the graphs that bind it do
    not change together. It gets memory of its own (`IsMultiEpochTransient`). Make it a versioned resource
    (`VersionedBuffer`, `VersionedTexture`) to have the frame placement place it. A graph learns that another epoch uses its
    transient when that epoch's graph first plans. So a graph built alone may read wrong contents in its first frame. Graphs
    that go through `PlaceEpochGraphs` together learn it before they place.
    Test: `PersistentVulkanHostTests shared-rebuild` (`on`/`off`: with the frame placement on or off only).
-   **Placed at the build.** Without async epochs, a graph places its transients at its attach, on the owner thread, and a new
    heap there costs milliseconds. `PlaceEpochGraphs` does it on the thread that built the graphs instead, from the layout each
    was built for (`BuildForPlacement`, or the host's). Call it after the builds and before they are staged. It changes nothing
    the running graphs bind. A graph that would move one of their resources, or grow a pool they are placed in, leaves its
    placement to the attach. It also makes the external client's queue slots ready that the epoch's graphs used so far.
    Test: `PersistentVulkanHostTests staged-placement`.

## Latches

`org::LatchBlock` is a view into the frame arena with one region per run (above). A recording refers only to its run's region
(`RecordingContext::Run()`), and the render thread writes the values into the region before it submits (`CurrentRun()`). A
pass whose recording would otherwise bake a per-frame value (a count, a matrix, a dispatch size) reads it from its latch.

## Staged uploads

`org::runtime::StagedUploadBatch` lets a producer (a worker thread, or the render thread) write upload data straight into
mapped upload pages: `Stage(target, dstOffset, size[, data])`. `IUploadService::SubmitStagedUploads` hands a batch over on
the owner thread.

-   **Async epochs.** The host takes the waiting batches at the commit (`TakeStagedUploads`) and records them into the
    ticket's upload list (`RenderGraph::Impl::RecordTakenUploads`), one copy per entry. A copy that overlaps an earlier one in the
    same list waits for it through a barrier.
-   **Lifetime.** A batch is held until the run whose submission recorded it has retired.

## Command lists and allocators

`CommandListPool` hands out command lists. Many lists share one command allocator, called a shard. On Vulkan each
allocator is a `VkCommandPool`, and each pool costs driver memory once one of its buffers is recorded: about 2 MB of VRAM
on the AMD driver. One allocator per list made thousands of pools. Shared allocators keep the count near the number of
lists that record at the same time.

Vulkan requires external synchronization of a pool for every reset, begin, recorded command, end and free of any buffer
in it. The pool follows these rules:

-   **One claim per shard.** A thread records into a list only while the list's pair holds its shard's claim.
-   **Begin claims.** `CommandListPool::Begin` resets the list and takes the claim. `Request` begins the list it returns.
    `AcquireBatch` returns lists that are not begun. The recorder begins each one on its own thread
    (`RecordPreparedRhiExecutionBatch`), unless the acquirer began it already to record the Tracy frame mark.
-   **The claim travels.** A list begun on one thread may be recorded on another, when the hand-over orders the two. The
    host's thread begins a run lease's upload lists in `PrepareTicket`, and the render thread records them in `SubmitTicket`.
-   **Closing releases.** `CommandListPair::EndRecording` (`FrameCommandAllocation::Close`) gives up the claim once the
    list is closed. Recycling, discarding or destroying a pair releases it too.
-   **Claims never wait.** Begin takes the list's own shard when it is free. Otherwise it trades the list for an idle one
    of a free shard, or makes a list in a free or new shard.
-   **Frees happen under the claim.** A list dropped without its claim goes to its shard's orphans. The shard's next
    claimant frees it.
-   **No whole-allocator reset.** Each list is reset on its own when it is begun. Published recordings and lists still on the
    GPU stay valid while other lists of their shard are reset. The background worker frees idle lists over the targets,
    then trims the shards nobody holds (`CommandAllocator::Trim`).
-   **Submission needs no claim.** Neither does executing a closed secondary from another list (an external epoch's
    secondaries in the host's command buffer, on DXVK's thread).

The pool keeps idle lists for one generation's high water plus two. Lists still in flight raise the capacity when an
acquisition runs short. D3D12 allocators cannot share lists (`CommandAllocator::SupportsSharedLists`): there each list
keeps a shard of its own, and Begin resets the whole allocator.

## Tests

-   `tests/PersistentGraphTests.cpp`:
    -   epoch splits and their admission through one `SynchronousAdmission`;
    -   one pending admission at a time;
    -   graphs sharing a sequencer;
    -   external home states: a host-owned texture used on the compute queue is taken from and given back to the graphics
        queue each execution.
-   `tests/PersistentVulkanHostTests.cpp` modes:
    -   `async`, `reuse`, `revision` and `external`, each also `open`;
    -   `inline` after any of `sync`, `async`, `reuse` and `revision` (or alone): the late copy pass recorded inline;
    -   `split` (two epochs, two graphs, one rebuilt alone);
    -   `built` and `built open`: application-driven builds. A build on a worker thread while both epochs submit, attached
        between frames; a failed build that leaves the old graph; a build rejected after its epoch's extensions changed, and
        an older build rejected after a newer one; and stale alias placements reported, not rebuilt, then built again;
    -   `stream` and `stream open home`;
    -   `arena`;
    -   `staged-placement` (staged sets built for a proposed placement: adopted, dropped, partly rebuilt, placed at their build)
        and `shared-rebuild` (sets of two epochs for new objects of new sizes, a transient shared by both, with the frame
        placement off and on);
    -   `sync-submit`, `sync-submit inline`, `placement sync-submit` and `shared-rebuild sync-submit`: synchronous executions on the
        submission thread (above);
    -   `leases` and `leases open` (an epoch that runs many times a frame, each run with a lease of its own, and the frame
        arena's regions), and `leases-wide` (260 runs a frame, so lease indices pass 255, with replayable recordings).
