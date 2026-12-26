#include "Render/RenderGraph/GraphCompiler.h"
#include "TestSupport.h"
#include "Render/BindingTable.h"
#include "Render/RenderGraph/ExecutionState.h"
#include <BasicTelemetry/Telemetry.h>
#include <algorithm>
#include <barrier>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

using namespace org::compiler;
using namespace org::runtime;

struct PayloadLifecycleProbe final : IFramePayloadLifecycle {
    mutable std::atomic_uint32_t abandonCount{0};
    mutable std::atomic_uint8_t reason{UINT8_MAX};
    void Abandon(uint8_t value) const noexcept override {
        reason.store(value);
        abandonCount.fetch_add(1);
    }
};

GraphCompileInput Input(uint64_t generation = 1, uint64_t resource = 1) {
    GraphCompileInput input;
    input.structure.generation = generation;
    input.structure.registryGeneration = generation;
    input.structure.resourceIDs = {resource};
    input.structure.passes = {{0, 0, {{0, false}}}, {1, 0, {{0, true}}}, {2, 0, {{0, false}}}};
    for (uint32_t i = 0; i < input.structure.passes.size(); ++i) {
        input.structure.passes[i].preparedPassIndex = i;
        input.structure.passes[i].forceBatchIsolation = true;
    }
    input.expectedEdges = std::make_shared<const DependencyEdges>(DependencyEdges{{0, 1}, {1, 2}});
    return input;
}

// Independent quadratic oracle: a hazard between two accesses is required
// unless an intervening writer already carries that hazard transitively.
DependencyEdges Oracle(const GraphCompileStructure& s) {
    DependencyEdges edges;
    for (uint32_t resource = 0; resource < s.resourceIDs.size(); ++resource) {
        std::vector<std::pair<uint32_t, bool>> uses;
        for (uint32_t pass = 0; pass < s.passes.size(); ++pass)
            for (auto a : s.passes[pass].accesses) if (a.resourceIndex == resource) uses.emplace_back(pass, a.write);
        for (size_t i = 0; i < uses.size(); ++i) {
            if (i && s.passes[uses[i-1].first].backend != s.passes[uses[i].first].backend)
                edges.emplace_back(uses[i-1].first, uses[i].first);
            for (size_t j = i + 1; j < uses.size(); ++j) {
                if (uses[i].second || uses[j].second) edges.emplace_back(uses[i].first, uses[j].first);
                if (uses[j].second) break;
            }
        }
    }
    for (auto e : s.explicitEdges) if (e.first != e.second) edges.push_back(e);
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    return edges;
}

void DiagnosticPassAttribution() {
    auto input = Input();
    input.structure.resourceIDs = {20, 10};
    input.structure.resourceShapes = {{1, 1, false}, {2, 1, true}};
    input.structure.diagnosticResourceNames = {"frameBuffer", "unusedTexture"};
    input.structure.diagnosticPassNames = {"reader", "writer", "consumer"};
    for (auto& pass : input.structure.passes)
        pass.entryStates.push_back({0, {0, 1, 0, 1}, {0, 0, 0, pass.accesses.front().write}});
    NormalizeCompileInput(input);
    ENSURE(input.structure.diagnosticResourceNames == std::vector<std::string>{"unusedTexture", "frameBuffer"});
    std::atomic_bool cancelled{false};
    CompileWorkspace workspace;
    basic_telemetry::Session session({ .mode = basic_telemetry::CaptureMode::Trace,
        .traceRootScopes = {"ORG.FreshCompile.DependencyCompile"} });
    const auto graph = workspace.Compile(std::make_shared<const GraphCompileInput>(input), cancelled);
    ENSURE(graph && graph->states.complete);
    const auto snapshot = session.Snapshot();
    for (const auto stage : {"ORG.FreshCompile.Dependencies.Pass", "ORG.FreshCompile.Schedule.Pass",
        "ORG.FreshCompile.States.Pass", "ORG.FreshCompile.Boundary.Pass",
        "ORG.FreshCompile.IncomingBoundary.Pass"}) {
        const auto definition = std::ranges::find_if(snapshot.scopeDefinitions,
            [&](const auto& d) { return d.name == stage; });
        ENSURE(definition != snapshot.scopeDefinitions.end());
        for (const auto& label : input.structure.diagnosticPassNames)
            ENSURE(std::ranges::count_if(snapshot.events, [&](const auto& e) {
                return e.scopeId == definition->id && e.text == label;
            }) == 1);
    }
    input.structure.diagnosticPassNames.clear();
    input.structure.diagnosticResourceNames.clear();
    const auto reference = workspace.Compile(std::make_shared<const GraphCompileInput>(input), cancelled);
    ENSURE(reference && reference->edges == graph->edges && reference->batches == graph->batches);
    ENSURE(reference->states.steps == graph->states.steps);
}

int main() {
    DiagnosticPassAttribution();
    // Cross-frame hazards are derived from concrete backing/subresource access
    // and actual submitted signals, never from compile-request order.
    {
        BackingAccessAdmissionLedger ledger;
        rhi::ResourceHandle handle{};
        handle.index = 41; handle.generation = 7;
        PreparedBackingState backing{
            .graphResourceID = 99,
            .resource = handle,
            .shape = {2, 1, false},
        };
        auto makeGraph = [&](bool write, uint32_t queue, uint32_t mip) {
            auto structure = std::make_shared<GraphCompileStructure>();
            structure->resourceIDs = {99};
            structure->resourceShapes = {{2, 1, false}};
            structure->queues = {{0, true}, {0, true}};
            CompilePass pass;
            pass.preparedPassIndex = 0;
            pass.compatibleQueueSlots = {queue};
            pass.preferredQueueSlot = queue;
            pass.accesses = {{0, write}};
            pass.entryStates.push_back({0, {mip, 1, 0, 1}, {1, 1, 1, write}});
            structure->passes.push_back(std::move(pass));
            GraphCompileInput input;
            input.structure = std::move(*structure);
            CompileWorkspace workspace;
            std::atomic_bool cancelled{false};
            auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
            ENSURE(graph && graph->stateValidationError.empty());
            return *graph;
        };
        const std::array queues{ExecutionTimelinePoint{11, 0}, ExecutionTimelinePoint{22, 0}};
        auto writeMip0 = makeGraph(true, 0, 0);
        GraphExecutionTimeline first;
        first.batches = {{{11, 5}, {}}};
        ledger.Commit(writeMip0, std::span{&backing, size_t{1}}, first);

        auto readMip0 = makeGraph(false, 1, 0);
        std::vector<std::vector<ExecutionTimelinePoint>> waits(1);
        ledger.AppendIncomingWaits(readMip0, std::span{&backing, size_t{1}}, queues, waits);
        ENSURE(waits[0] == std::vector<ExecutionTimelinePoint>{{11, 5}});
        GraphExecutionTimeline second;
        second.batches = {{{22, 7}, {}}};
        ledger.Commit(readMip0, std::span{&backing, size_t{1}}, second);

        auto writeMip0Again = makeGraph(true, 0, 0);
        waits.assign(1, {});
        ledger.AppendIncomingWaits(writeMip0Again, std::span{&backing, size_t{1}}, queues, waits);
        ENSURE(waits[0] == std::vector<ExecutionTimelinePoint>{{22, 7}});

        // A disjoint mip has no dependency on mip zero.
        auto readMip1 = makeGraph(false, 1, 1);
        waits.assign(1, {});
        ledger.AppendIncomingWaits(readMip1, std::span{&backing, size_t{1}}, queues, waits);
        ENSURE(waits[0].empty());

        // Streams: a stream's cells name its batches' producers, and a capture's waits follow their latest signals. A writer and a
        // reader on two queues, frame after frame: the predicted waits are a full resolution's. From the second frame on, neither
        // commit changes the cell (the same writer keeps the reader since), so the writer's capture holds from the third. The
        // reader's depends on the cell's writer alone (its readers give a read no wait), which is the same from the first frame on.
        BackingAccessAdmissionLedger streams;
        handle.index = 42;
        PreparedBackingState streamed{.graphResourceID = 99, .resource = handle, .shape = {2, 1, false}};
        const auto one = std::span{&streamed, size_t{1}};
        const auto writes = streams.OpenStream(1), reads = streams.OpenStream(1);
        AccessPrediction writerCapture, readerCapture;
        uint32_t predicted = 0;
        auto admit = [&](const Schedule& graph, AccessPrediction& capture) {
            std::vector<std::vector<ExecutionTimelinePoint>> full(1), fromCapture(1);
            streams.AppendIncomingWaits(graph, one, queues, full);
            if (streams.PredictedWaits(capture, graph, one, queues, fromCapture, 7)) ++predicted;
            else streams.AppendIncomingWaits(graph, one, queues, fromCapture, 7, &capture);
            ENSURE(fromCapture == full);
            return full[0];
        };
        for (uint64_t frame = 1; frame <= 5; ++frame) {
            const auto writerWaits = admit(writeMip0, writerCapture);
            ENSURE(frame == 1 ? writerWaits.empty() : writerWaits == std::vector<ExecutionTimelinePoint>{{22, 10 * (frame - 1) + 5}});
            GraphExecutionTimeline written;
            written.batches = {{{11, 10 * frame}, {}}};
            streams.Commit(writeMip0, one, written, UINT32_MAX, 7, writes);
            ENSURE(admit(readMip0, readerCapture) == std::vector<ExecutionTimelinePoint>{{11, 10 * frame}});
            GraphExecutionTimeline read;
            read.batches = {{{22, 10 * frame + 5}, {}}};
            streams.Commit(readMip0, one, read, UINT32_MAX, 7, reads);
        }
        ENSURE(predicted == 7);  // the writer in frames 3 to 5, the reader in frames 2 to 5
        // A commit of fixed points in between: the writer's capture no longer holds, and the full resolution sees the new reader.
        GraphExecutionTimeline other;
        other.batches = {{{22, 100}, {}}};
        streams.Commit(readMip0, one, other);
        predicted = 0;
        ENSURE(admit(writeMip0, writerCapture) == std::vector<ExecutionTimelinePoint>{{22, 100}});
        ENSURE(predicted == 0);
        // A closed stream's producers keep their last signals, also once they are fixed into points and reused.
        GraphExecutionTimeline written;
        written.batches = {{{11, 200}, {}}};
        streams.Commit(writeMip0, one, written, UINT32_MAX, 7, writes);
        streams.CloseStream(writes);
        for (int i = 0; i < 1100; ++i) streams.CloseStream(streams.OpenStream(1));
        ENSURE(admit(readMip0, readerCapture) == std::vector<ExecutionTimelinePoint>{{11, 200}});
        streams.CloseStream(reads);

        // Fixed points. A cell keeps every writer and reader, producers once and fixed points as the latest per timeline. Three
        // streams churn one cell every frame: W1 writes on queue 1, R reads on queue 0, W2 writes on queue 0 (a cell written by two
        // producers in one frame, with a read between). From the second frame on the cell holds all three, so nothing changes:
        // no commit walks the cells, the ledger's change count stands, and each admission's capture holds. A stage that reads on
        // queue 1 on odd frames only converges the same way. The waits always equal a full resolution's, and equal an oracle that
        // keeps only the latest writer and the reads since (the old rule): the extra references never order anything more.
        BackingAccessAdmissionLedger churn;
        handle.index = 43;
        PreparedBackingState churned{.graphResourceID = 99, .resource = handle, .shape = {2, 1, false}};
        const auto churnedOne = std::span{&churned, size_t{1}};
        auto writeMip0Compute = makeGraph(true, 1, 0);
        auto readMip0Graphics = makeGraph(false, 0, 0);
        // The old rule, for one cell: the latest writer, and the latest read per timeline since.
        struct Oracle {
            ExecutionTimelinePoint writer{};
            std::vector<ExecutionTimelinePoint> readers;
            void Commit(bool write, ExecutionTimelinePoint signal) {
                if (write) {
                    writer = signal;
                    readers.clear();
                    return;
                }
                const auto found = std::ranges::find(readers, signal.timeline, &ExecutionTimelinePoint::timeline);
                if (found == readers.end()) readers.push_back(signal);
                else found->value = (std::max)(found->value, signal.value);
            }
            std::vector<ExecutionTimelinePoint> Waits(bool write, uint64_t consumer) const {
                std::vector<ExecutionTimelinePoint> waits;
                const auto add = [&](ExecutionTimelinePoint point) {
                    if (!point.timeline || point.timeline == consumer) return;
                    const auto found = std::ranges::find(waits, point.timeline, &ExecutionTimelinePoint::timeline);
                    if (found == waits.end()) waits.push_back(point);
                    else found->value = (std::max)(found->value, point.value);
                };
                add(writer);
                if (write) for (const auto reader : readers) add(reader);
                return waits;
            }
        } oracle;
        const auto sorted = [](std::vector<ExecutionTimelinePoint> points) {
            std::ranges::sort(points, {}, &ExecutionTimelinePoint::timeline);
            return points;
        };
        struct Stage {
            const Schedule* graph;
            bool write;
            uint32_t queue;
            uint64_t stream = 0;
            AccessPrediction capture{};
        };
        std::vector<Stage> stages{{&writeMip0Compute, true, 1}, {&readMip0Graphics, false, 0}, {&writeMip0, true, 0},
            {&readMip0, false, 1}};
        for (auto& stage : stages) stage.stream = churn.OpenStream(1);
        uint64_t churnValue = 0;
        uint32_t held = 0;
        // One frame: each stage admitted (from its capture when it holds, checked against a full resolution and the oracle) and
        // committed. `sometimes`: the last stage runs. Returns the frame's commit walks.
        const auto churnFrame = [&](bool sometimes, bool checkOracle = true) {
            basic_telemetry::Session session({ .mode = basic_telemetry::CaptureMode::Trace,
                .traceRootScopes = {"ORG.Execution.CommitCrossFrameHazards"} });
            for (size_t i = 0; i < stages.size(); ++i) {
                auto& stage = stages[i];
                if (i == 3 && !sometimes) continue;
                std::vector<std::vector<ExecutionTimelinePoint>> full(1), fromCapture(1);
                churn.AppendIncomingWaits(*stage.graph, churnedOne, queues, full);
                if (churn.PredictedWaits(stage.capture, *stage.graph, churnedOne, queues, fromCapture, 11)) ++held;
                else churn.AppendIncomingWaits(*stage.graph, churnedOne, queues, fromCapture, 11, &stage.capture);
                ENSURE(sorted(fromCapture[0]) == sorted(full[0]));
                if (checkOracle) ENSURE(sorted(full[0]) == sorted(oracle.Waits(stage.write, queues[stage.queue].timeline)));
                GraphExecutionTimeline done;
                done.batches = {{{queues[stage.queue].timeline, ++churnValue}, {}}};
                churn.Commit(*stage.graph, churnedOne, done, UINT32_MAX, 11, stage.stream);
                oracle.Commit(stage.write, done.batches[0].signal);
            }
            const auto snapshot = session.Snapshot();
            const auto metric = std::ranges::find_if(snapshot.metrics,
                [](const auto& m) { return m.name == "ORG.Execution.CrossFrameCommitWalks"; });
            return metric == snapshot.metrics.end() ? 0 : static_cast<int>(metric->current);
        };
        ENSURE(churnFrame(true) == 4);   // each stream's first commit walks
        ENSURE(churnFrame(false) == 0);  // the cell holds every producer: from here on only signals move
        const auto steady = churn.Changes();
        held = 0;
        for (int frame = 3; frame <= 10; ++frame) ENSURE(churnFrame(frame % 2 != 0) == 0);
        ENSURE(churn.Changes() == steady);
        ENSURE(held == 4 * 3 + 4 * 4);  // every admission of frames 3 to 10 from its capture
        // A fixed point (a commit outside a stream) changes the cell: every capture misses once, and no stream walks again. The
        // cell keeps it as the latest write of its timeline, below W2's from then on, so the waits stay the oracle's.
        GraphExecutionTimeline outside;
        outside.batches = {{{11, ++churnValue}, {}}};
        churn.Commit(writeMip0, churnedOne, outside);
        oracle.Commit(true, outside.batches[0].signal);
        ENSURE(churn.Changes() == steady + 1);
        held = 0;
        ENSURE(churnFrame(true) == 0);
        ENSURE(held == 0);
        ENSURE(churnFrame(false) == 0);
        ENSURE(held == 3);
        // A stream closed and opened again (a rebuild): the new stream walks once, and the captures miss once. Its walk folds the
        // closed producer's reference into a point, so a cell does not grow with every rebuild.
        churn.CloseStream(stages[2].stream);
        stages[2].stream = churn.OpenStream(1);
        held = 0;
        ENSURE(churnFrame(true) == 1);
        ENSURE(held == 3);  // the stages admitted before the new stream's first commit
        held = 0;
        ENSURE(churnFrame(false) == 0);
        ENSURE(held == 0);  // the cell changed after their admissions
        ENSURE(churnFrame(true) == 0);
        ENSURE(held == 4);
        // Enough closed producers are fixed into points. R's stream closes first, so the cell names a closed producer when the fix
        // runs: its readers change, and the captures that depend on readers (the writes') miss. R's new stream walks once.
        churn.CloseStream(stages[1].stream);
        for (int i = 0; i < 1100; ++i) churn.CloseStream(churn.OpenStream(1));
        stages[1].stream = churn.OpenStream(1);
        held = 0;
        ENSURE(churnFrame(true) == 1);
        ENSURE(held == 2);  // the reads': they depend on the writers alone
        held = 0;
        ENSURE(churnFrame(false) == 0);
        ENSURE(held == 2);  // W1 was admitted before R's new stream walked
        held = 0;
        ENSURE(churnFrame(true) == 0);
        ENSURE(held == 4);
        // A stream on other backings walks once, and walks again when it comes back (its last walk was elsewhere). Its producer's
        // signal moved there, so the first admission back waits for that later point of the same timeline: more than needed, never
        // less, and the oracle check is left out for that frame. (A host's stream keeps one backing set: SynchronousAdmission opens
        // a new stream for new backings.)
        handle.index = 44;
        PreparedBackingState otherBacking{.graphResourceID = 99, .resource = handle, .shape = {2, 1, false}};
        GraphExecutionTimeline elsewhere;
        elsewhere.batches = {{{11, ++churnValue}, {}}};
        {
            basic_telemetry::Session session({ .mode = basic_telemetry::CaptureMode::Trace,
                .traceRootScopes = {"ORG.Execution.CommitCrossFrameHazards"} });
            churn.Commit(writeMip0, std::span{&otherBacking, size_t{1}}, elsewhere, UINT32_MAX, 12, stages[2].stream);
            const auto snapshot = session.Snapshot();
            ENSURE(std::ranges::any_of(snapshot.metrics,
                [](const auto& m) { return m.name == "ORG.Execution.CrossFrameCommitWalks" && m.current == 1; }));
        }
        ENSURE(churnFrame(true, false) == 1);
        ENSURE(churnFrame(false) == 0);
        // A grid retired and made again: every stream walks once (a grid went), and its cells are made anew. The first admission
        // after it finds no grid, where the oracle still names the completed accesses.
        std::map<uint64_t, uint64_t> completed{{11, churnValue}, {22, churnValue}};
        ENSURE(churn.RetireCompleted(churned.resource, completed));
        ENSURE(churnFrame(true, false) == 4);
        ENSURE(churnFrame(false) == 0);
        // Boundary waits (a write ahead of the execution on any queue) name every writer and reader at their latest signals: the
        // latest per timeline.
        BackingAccessAdmissionLedger::ResourceWaits boundary(1);
        const std::array<uint8_t, 1> selected{1};
        churn.AppendBoundaryAccessWaits(writeMip0, churnedOne, selected, boundary, 11);
        ENSURE((boundary[0] == std::vector<std::pair<uint32_t, ExecutionTimelinePoint>>{{0, {22, churnValue - 2}}, {0, {11, churnValue}}}));
        for (auto& stage : stages) churn.CloseStream(stage.stream);
    }

    // Physical aliases are ordered by the realized heap interval even when
    // their logical resource handles differ. Disjoint ranges remain parallel.
    {
        AliasAccessAdmissionLedger ledger;
        auto makeGraph = [](uint64_t resourceID, uint32_t queue) {
            auto structure = std::make_shared<GraphCompileStructure>();
            structure->resourceIDs = {resourceID};
            structure->resourceShapes = {{1, 1, false}};
            structure->queues = {{0, true}, {0, true}};
            CompilePass pass;
            pass.preparedPassIndex = 0;
            pass.compatibleQueueSlots = {queue};
            pass.preferredQueueSlot = queue;
            pass.accesses = {{0, false}};
            pass.entryStates.push_back({0, {0, 1, 0, 1}, {1, 0, 1, false}});
            structure->passes.push_back(std::move(pass));
            GraphCompileInput input;
            input.structure = std::move(*structure);
            CompileWorkspace workspace;
            std::atomic_bool cancelled{false};
            auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(std::move(input)), workspace, cancelled);
            ENSURE(graph && graph->stateValidationError.empty());
            return *graph;
        };
        const auto* heap = reinterpret_cast<const org::AliasHeapGeneration*>(uintptr_t{1});
        rhi::ResourceHandle firstHandle{}, secondHandle{}, disjointHandle{};
        firstHandle.index = 61; firstHandle.generation = 1;
        secondHandle.index = 62; secondHandle.generation = 1;
        disjointHandle.index = 63; disjointHandle.generation = 1;
        PreparedBackingState first{.graphResourceID = 101, .resource = firstHandle,
            .shape = {1, 1, false}, .aliasHeapIdentity = heap,
            .aliasOffset = 0, .aliasSize = 256};
        PreparedBackingState second{.graphResourceID = 102, .resource = secondHandle,
            .shape = {1, 1, false}, .aliasHeapIdentity = heap,
            .aliasOffset = 128, .aliasSize = 256};
        PreparedBackingState disjoint{.graphResourceID = 103, .resource = disjointHandle,
            .shape = {1, 1, false}, .aliasHeapIdentity = heap,
            .aliasOffset = 512, .aliasSize = 128};
        const std::array queues{ExecutionTimelinePoint{11, 0}, ExecutionTimelinePoint{22, 0}};
        auto firstGraph = makeGraph(101, 0);
        GraphExecutionTimeline submitted;
        submitted.batches = {{{11, 9}, {}}};
        ledger.Commit(firstGraph, std::span{&first, size_t{1}}, submitted);

        auto secondGraph = makeGraph(102, 1);
        std::vector<std::vector<ExecutionTimelinePoint>> waits(1);
        ENSURE(ledger.Resolve(secondGraph, std::span{&second, size_t{1}}, queues, waits).size() == 1);
        ENSURE(waits[0] == std::vector<ExecutionTimelinePoint>{{11, 9}});
        GraphExecutionTimeline secondSubmitted;
        secondSubmitted.batches = {{{22, 12}, {}}};
        ledger.Commit(secondGraph, std::span{&second, size_t{1}}, secondSubmitted);

        std::vector firstAgain{first};
        waits.assign(1, {});
        auto activations = ledger.Resolve(firstGraph, firstAgain, queues, waits);
        ENSURE(waits[0] == std::vector<ExecutionTimelinePoint>{{22, 12}});
        ENSURE(activations.size() == 1);
        ENSURE(activations[0].index == first.resource.index && activations[0].generation == first.resource.generation);
        // Activation is returned to state admission; this ledger does not
        // rewrite the immutable selected backing snapshot.
        ENSURE(!firstAgain[0].regions);

        auto disjointGraph = makeGraph(103, 1);
        waits.assign(1, {});
        std::vector disjointCopy{disjoint};
        ENSURE(ledger.Resolve(disjointGraph, disjointCopy, queues, waits).empty());
        ENSURE(waits[0].empty());
    }

    // Independent linear-ready selection and recursive longest-path oracle.
    // Exercise both the live size_t view and owned uint32_t view of shared code.
    {
        std::mt19937 random(0x43718);
        for (int trial = 0; trial < 100; ++trial) {
            constexpr uint32_t count = 20;
            std::vector<std::vector<uint32_t>> successors(count);
            std::vector<uint32_t> degrees(count), authoredOrder(count);
            for (uint32_t i = 0; i < count; ++i) {
                authoredOrder[i] = random() % 7; // Intentional order-key ties.
                for (uint32_t j = i + 1; j < count; ++j)
                    if (random() % 4 == 0) { successors[i].push_back(j); ++degrees[j]; }
            }
            auto remaining = degrees;
            std::vector<bool> visited(count);
            std::vector<uint32_t> expected;
            for (uint32_t step = 0; step < count; ++step) {
                uint32_t best = UINT32_MAX;
                for (uint32_t i = 0; i < count; ++i)
                    if (!visited[i] && !remaining[i] && (best == UINT32_MAX
                        || authoredOrder[i] < authoredOrder[best]
                        || (authoredOrder[i] == authoredOrder[best] && i < best))) best = i;
                ENSURE(best != UINT32_MAX);
                visited[best] = true; expected.push_back(best);
                for (auto next : successors[best]) --remaining[next];
            }
            std::vector<uint32_t> longest(count, UINT32_MAX);
            std::function<uint32_t(uint32_t)> oracleLength = [&](uint32_t i) {
                if (longest[i] != UINT32_MAX) return longest[i];
                uint32_t best = 0;
                for (auto next : successors[i]) best = (std::max)(best, 1 + oracleLength(next));
                return longest[i] = best;
            };
            for (uint32_t i = 0; i < count; ++i) oracleLength(i);
            auto check = [&]<class Index>() {
                std::vector<uint32_t> scratch, criticality(count, 999);
                std::vector<Index> ready, order;
                auto run = [&](bool cancel) {
                    return org::compiler::BuildTopologicalOrder<Index>(count,
                        [&](Index i) { return authoredOrder[i]; },
                        [&](Index i) -> const auto& { return successors[i]; },
                        [&](Index i) { return degrees[i]; }, [=] { return cancel; }, scratch, ready, order);
                };
                ENSURE(run(true) == org::compiler::TopologyResult::Cancelled);
                ENSURE(run(false) == org::compiler::TopologyResult::Complete);
                ENSURE(std::equal(order.begin(), order.end(), expected.begin(), expected.end()));
                org::compiler::ComputeCriticality(order,
                    [&](Index i) -> const auto& { return successors[i]; },
                    [&](Index i) { return criticality[i]; },
                    [&](Index i, uint32_t value) { criticality[i] = value; });
                ENSURE(criticality == longest);
            };
            check.operator()<uint32_t>();
            check.operator()<size_t>();
        }

        // Queue choice is an exact shared kernel, not a copied worker policy.
        // Existing compatible work wins over preference, then preference wins
        // over the remaining compatible queues.
        const std::vector<uint32_t> ready{2, 0, 1};
        const std::vector<std::vector<uint32_t>> queues{{0, 1}, {1}, {2, 0}};
        const std::vector<uint32_t> preferred{1, 1, 2};
        auto select = [&](auto hasWork, auto fits) {
            return org::compiler::SelectFirstFitCandidate<uint32_t>(ready,
                [&](uint32_t node) -> std::span<const uint32_t> { return queues[node]; },
                [&](uint32_t node) { return preferred[node]; }, hasWork, fits);
        };
        auto selected = select([](uint32_t queue) { return queue == 0; },
            [](uint32_t node, uint32_t queue) { return node != 2 || queue != 0; });
        ENSURE(selected && *selected == (std::pair<size_t, uint32_t>{0, 2}));
        selected = select([](uint32_t) { return false; },
            [](uint32_t node, uint32_t queue) { return node == 2 && queue == 2; });
        ENSURE(selected && *selected == (std::pair<size_t, uint32_t>{0, 2}));
        selected = select([](uint32_t) { return false; },
            [](uint32_t, uint32_t) { return false; });
        ENSURE(!selected);
    }
    std::atomic_bool cancelled{false};
    CompileWorkspace workspace;
    auto graph = CompileGraph(std::make_shared<const GraphCompileInput>(Input()), workspace, cancelled);
    ENSURE(graph->edges == *Input().expectedEdges);
    ENSURE((graph->topologicalOrder == std::vector<uint32_t>{0,1,2}));
    ENSURE((graph->criticality == std::vector<uint32_t>{2,1,0}));
    ENSURE(graph->stage == ScheduleStage::SymbolicSchedule);
    ENSURE(ValidateSymbolicSchedule(Input(), *graph).empty());
    {
        auto packedInput = Input();
        packedInput.structure.resourceIDs = {1, 2};
        packedInput.structure.passes = {{0, 0, {{0, false}}}, {1, 0, {{1, false}}}};
        for (uint32_t i = 0; i < packedInput.structure.passes.size(); ++i)
            packedInput.structure.passes[i].preparedPassIndex = i;
        packedInput.expectedEdges.reset();
        auto owned = std::make_shared<const GraphCompileInput>(packedInput);
        auto packed = workspace.Compile(owned, cancelled);
        ENSURE(packed->batches.size() == 1);
        ENSURE(packed->batches[0].passes == (std::vector<uint32_t>{0, 1}));
        ENSURE(ValidateSymbolicSchedule(packedInput, *packed).empty());
        auto bundle = std::make_shared<const ScheduleBundle>(ScheduleBundle{1, packed, owned});
        auto layout = BuildExecutionLayout(bundle, *owned);
        ENSURE(layout->placements == (std::vector<ExecutionPassPlacement>{{0,0,0},{1,0,0}}));
    }
    {
        auto prepared = std::make_shared<const GraphCompileInput>(Input());
        auto compatibleGraph = CompileGraph(prepared, workspace, cancelled);
        ScheduleBundle compatible{1, compatibleGraph, prepared};
        ENSURE(IsExecutionCompatible(compatible, *prepared));
        auto compatibleOwner = std::make_shared<const ScheduleBundle>(compatible);
        auto layout = BuildExecutionLayout(compatibleOwner, *prepared);
        ENSURE(layout->bundle == compatibleOwner);
        ENSURE(layout->placements == (std::vector<ExecutionPassPlacement>{
            {0,0,0}, {1,1,0}, {2,2,0}}));
        auto wrongGeneration = Input(2);
        ENSURE(!IsExecutionCompatible(compatible, wrongGeneration));
        auto duplicateMap = Input();
        duplicateMap.structure.passes[2].preparedPassIndex = 1;
        auto duplicateGraph = CompileGraph(
            std::make_shared<const GraphCompileInput>(duplicateMap), workspace, cancelled);
        ENSURE(!IsExecutionCompatible(ScheduleBundle{2, duplicateGraph,
            std::make_shared<const GraphCompileInput>(duplicateMap)}, duplicateMap));
        bool rejectedLayout = false;
        try { BuildExecutionLayout(compatibleOwner, wrongGeneration); }
        catch (const std::invalid_argument&) { rejectedLayout = true; }
        ENSURE(rejectedLayout);
    }
    // Admission reserves distinct values for each execution, but publishes only
    // batches the backend actually submitted. No compile request consumes them.
    {
        auto input = Input();
        input.structure.queues = {{0, true}, {0, true}};
        input.structure.passes[1].compatibleQueueSlots = {1};
        input.structure.passes[1].preferredQueueSlot = 1;
        auto owned = std::make_shared<const GraphCompileInput>(input);
        auto compiled = workspace.Compile(owned, cancelled);
        auto bundle = std::make_shared<const ScheduleBundle>(ScheduleBundle{1, compiled, owned});
        ExecutionTimelineAdmission admission({{10, 100}, {20, 200}});
        std::vector<std::vector<ExecutionTimelinePoint>> waits(3);
        waits[0] = {{30, 2}, {30, 7}, {30, 1}, {10, 100}};
        auto first = admission.Prepare(bundle, waits);
        ENSURE(first->batches[0].signal == (ExecutionTimelinePoint{10, 101}));
        ENSURE(first->batches[1].signal == (ExecutionTimelinePoint{20, 201}));
        ENSURE(first->batches[2].signal == (ExecutionTimelinePoint{10, 102}));
        ENSURE(first->batches[0].waits == (std::vector<ExecutionTimelinePoint>{{10,100},{30,7}}));
        ENSURE(first->batches[1].waits == (std::vector<ExecutionTimelinePoint>{{10,101}}));
        auto rejects = [](auto fn) { try { fn(); } catch (const std::exception&) { return true; } return false; };
        ENSURE(rejects([&] { admission.Prepare(bundle, waits); }));
        ENSURE(rejects([&] { admission.CommitBatch(first->submission, 1); }));
        ENSURE(admission.Submitted()[0].value == 100);
        for (uint32_t i = 0; i < 3; ++i) admission.CommitBatch(first->submission, i);
        ENSURE(admission.Submitted()[0].value == 102);
        ENSURE(rejects([&] { admission.CommitBatch(first->submission, 2); }));
        waits[0] = {{10, 103}};
        ENSURE(rejects([&] { admission.Prepare(bundle, waits); }));
        waits[0] = {{10, 102}};
        auto second = admission.Prepare(bundle, waits);
        ENSURE(second->submission == first->submission + 1);
        ENSURE(second->batches[0].signal.value == 103);
        ENSURE(first->batches[0].signal.value == 101);
        admission.CommitBatch(second->submission, 0);
        admission.Fail(second->submission);
        ENSURE(admission.Failed());
        ENSURE(admission.Submitted()[0].value == 103);
        ENSURE(admission.Submitted()[1].value == 201);
        ENSURE(rejects([&] { admission.CommitBatch(second->submission, 1); }));
        ENSURE(rejects([&] { admission.Prepare(bundle, waits); }));
        ENSURE(rejects([] { ExecutionTimelineAdmission bad({{10,0},{10,0}}); }));
        ExecutionTimelineAdmission overflow({{10,UINT64_MAX},{20,0}});
        ENSURE(rejects([&] { overflow.Prepare(bundle, std::vector<std::vector<ExecutionTimelinePoint>>(3)); }));
        ENSURE(overflow.Submitted()[0].value == UINT64_MAX);
        ExecutionTimelineAdmission bounded({{10,0},{20,0}}, 1);
        auto cleanup = org::runtime::ResourceCleanupQueue::Create();
        auto sourceOwner = cleanup->Make<int>(42);
        std::weak_ptr<int> sourceWeak = sourceOwner;
        auto reusable = org::ExecutionResourceLease::Create(cleanup, {sourceOwner});
        sourceOwner.reset();
        auto packet = bounded.Prepare(bundle, std::vector<std::vector<ExecutionTimelinePoint>>(3), {reusable.Owner()});
        std::weak_ptr<const GraphExecutionTimeline> lifetime = packet;
        for (uint32_t i = 0; i < 3; ++i) bounded.CommitBatch(packet->submission, i);
        packet.reset();
        ENSURE(!lifetime.expired());
        ENSURE(bounded.InFlight() == 1);
        ENSURE(rejects([&] { bounded.Prepare(bundle, std::vector<std::vector<ExecutionTimelinePoint>>(3)); }));
        std::vector<ExecutionTimelinePoint> completed{{10,1},{20,1}};
        ENSURE(bounded.RetireCompleted(completed) == 0);
        ENSURE(!lifetime.expired());
        cleanup->Drain();
        ENSURE(!sourceWeak.expired());
        completed[0].value = 2;
        ENSURE(bounded.RetireCompleted(completed) == 1);
        bounded.TakeRetiredGarbage().clear();
        ENSURE(lifetime.expired());
        ENSURE(bounded.InFlight() == 0);
        cleanup->Drain();
        ENSURE(!sourceWeak.expired()); // GPU completion cannot revoke a replayable CPU packet.
        reusable = {};
        cleanup->Drain();
        ENSURE(sourceWeak.expired());
        completed[0].value = 1;
        ENSURE(rejects([&] { bounded.RetireCompleted(completed); }));
        completed[0].value = 3;
        ENSURE(rejects([&] { bounded.RetireCompleted(completed); }));
        auto incompatible = std::make_shared<ScheduleBundle>(*bundle);
        incompatible->input = std::make_shared<const GraphCompileInput>(Input(2));
        ExecutionTimelineAdmission clean({{10,0},{20,0}});
        ENSURE(rejects([&] { clean.Prepare(incompatible, waits); }));
        struct Packet : IPreparedExecutionBatch {
            uint32_t queueSlot = 0;
            uint32_t QueueSlot() const noexcept override { return queueSlot; }
            bool succeeds = true;
            mutable size_t calls = 0, completed = 0, abandoned = 0;
            SubmissionReceipt Submit(const ExecutionBatchTimeline&) const noexcept override {
                ++calls; return {succeeds ? SubmissionState::Signaled : SubmissionState::SubmittedWithoutSignal};
            }
            void Complete(uint64_t) const noexcept override { ++completed; }
            void Abandon() const noexcept override { ++abandoned; }
        };
        std::vector<std::shared_ptr<const IPreparedExecutionBatch>> packets;
        for (int i = 0; i < 3; ++i) {
            auto packet = std::make_shared<Packet>(); packet->queueSlot = i == 1 ? 1 : 0;
            packets.push_back(packet);
        }
        ExecutionTimelineAdmission submission({{10,0},{20,0}});
        auto submitted = submission.SubmitPrepared(bundle,
            std::vector<std::vector<ExecutionTimelinePoint>>(3), packets);
        ENSURE(submission.Submitted()[0].value == 2);
        ENSURE(submission.Submitted()[1].value == 1);
        std::weak_ptr<const IPreparedExecutionBatch> packetLease = packets[0];
        packets.clear(); submitted.reset();
        ENSURE(!packetLease.expired());
        ENSURE(submission.RetireCompleted(std::vector<ExecutionTimelinePoint>{{10,2},{20,1}}) == 1);
        submission.TakeRetiredGarbage().clear();
        ENSURE(packetLease.expired());
        auto firstPacket = std::make_shared<Packet>();
        auto failedPacket = std::make_shared<Packet>(); failedPacket->succeeds = false;
        failedPacket->queueSlot = 1;
        auto lastPacket = std::make_shared<Packet>();
        auto failureInput = std::make_shared<GraphCompileInput>(*bundle->input);
        auto failureGraph = workspace.Compile(failureInput, cancelled);
        auto failureBundle = std::make_shared<ScheduleBundle>(ScheduleBundle{
            bundle->sequence, std::move(failureGraph), failureInput});
        ENSURE(rejects([&] { submission.SubmitPrepared(failureBundle,
            std::vector<std::vector<ExecutionTimelinePoint>>(3), {firstPacket, failedPacket, lastPacket}); }));
        ENSURE(submission.Failed());
        ENSURE(submission.Failure()->batch == 1);
        ENSURE(submission.Failure()->receipt.state == SubmissionState::SubmittedWithoutSignal);
        ENSURE(firstPacket->calls == 1 && failedPacket->calls == 1 && lastPacket->calls == 0);
        ENSURE(submission.Submitted()[0].value == 3 && submission.Submitted()[1].value == 1);
        failureInput.reset(); failureBundle.reset();
    }
    cancelled = true;
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(Input()), cancelled));
    cancelled = false;
    auto cyclic = Input(); cyclic.structure.explicitEdges = {{2, 0}};
    bool threw = false;
    try { workspace.Compile(std::make_shared<const GraphCompileInput>(cyclic), cancelled); }
    catch (const std::runtime_error&) { threw = true; }
    ENSURE(threw);

    // Capture normalization changes enumeration, not semantic resource identity.
    auto enumerated = Input();
    enumerated.structure.resourceIDs = {20, 10};
    enumerated.structure.passes = {{0, 0, {{0, false}, {1, false}, {0, true}}}};
    enumerated.structure.explicitEdges = {{0, 0}};
    NormalizeCompileInput(enumerated);
    ENSURE((enumerated.structure.resourceIDs == std::vector<uint64_t>{10, 20}));
    ENSURE((enumerated.structure.passes[0].accesses == std::vector<CompileAccess>{{0, false}, {1, true}}));
    ENSURE(enumerated.structure.explicitEdges.empty());
    auto semanticSlots = enumerated;
    semanticSlots.structure.resourceIDs = {42, 42}; // Deliberate hash collision.
    semanticSlots.structure.resourceKeys = {"frame:b", "frame:a"};
    semanticSlots.structure.passes[0].accesses = {{0, false}, {1, true}};
    NormalizeCompileInput(semanticSlots);
    ENSURE((semanticSlots.structure.resourceKeys == std::vector<std::string>{"frame:a", "frame:b"}));
    ENSURE((semanticSlots.structure.passes[0].accesses == std::vector<CompileAccess>{{0, true}, {1, false}}));
    auto zeroBased = Input(1, 0);
    NormalizeCompileInput(zeroBased);
    ENSURE(zeroBased.structure.resourceIDs[0] == 0);
    auto zeroGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(zeroBased), cancelled);
    ENSURE(ValidateSymbolicSchedule(zeroBased, *zeroGraph).empty());
    auto invalidIDs = enumerated; invalidIDs.structure.resourceIDs = {10, 10};
    threw = false;
    try { NormalizeCompileInput(invalidIDs); } catch (const std::invalid_argument&) { threw = true; }
    ENSURE(threw);

    // Resource-less cross-queue dependency and read/read ownership must survive
    // queue wait coalescing. Mutation tests exercise an independent validator.
    auto multiQueue = Input();
    multiQueue.structure.queues = {{0, true}, {0, true}, {1, false}};
    multiQueue.structure.passes[0].compatibleQueueSlots = {0};
    multiQueue.structure.passes[1].compatibleQueueSlots = {1};
    multiQueue.structure.passes[2].compatibleQueueSlots = {0};
    multiQueue.structure.placementEdges = {{0, 2}};
    multiQueue.expectedSchedulingEdges = std::make_shared<const DependencyEdges>(DependencyEdges{{0,1},{1,2},{0,2}});
    auto scheduled = workspace.Compile(std::make_shared<const GraphCompileInput>(multiQueue), cancelled);
    ENSURE(scheduled->relativeWaits.size() == 2);
    ENSURE(ValidateSymbolicSchedule(multiQueue, *scheduled).empty());
    auto corrupted = *scheduled; corrupted.relativeWaits.clear();
    ENSURE(!ValidateSymbolicSchedule(multiQueue, corrupted).empty());
    corrupted = *scheduled; corrupted.batches[1].queue = 2;
    ENSURE(!ValidateSymbolicSchedule(multiQueue, corrupted).empty());
    corrupted = *scheduled; corrupted.batches[1].passes = corrupted.batches[0].passes;
    ENSURE(!ValidateSymbolicSchedule(multiQueue, corrupted).empty());
    corrupted = *scheduled; corrupted.relativeWaits.push_back({0, 1});
    ENSURE(!ValidateSymbolicSchedule(multiQueue, corrupted).empty());
    multiQueue.structure.passes[1].compatibleQueueSlots = {2};
    threw = false;
    try { workspace.Compile(std::make_shared<const GraphCompileInput>(multiQueue), cancelled); }
    catch (const std::runtime_error&) { threw = true; }
    ENSURE(threw);

    auto aliasCycle = Input(); aliasCycle.structure.placementEdges = {{2, 0}};
    threw = false;
    try { workspace.Compile(std::make_shared<const GraphCompileInput>(aliasCycle), cancelled); }
    catch (const std::runtime_error&) { threw = true; }
    ENSURE(threw);

    std::mt19937 rng(0x517a);
    for (int iteration = 0; iteration < 100; ++iteration) {
        auto input = Input(); input.structure.resourceIDs.resize(20); input.structure.passes.clear();
        std::iota(input.structure.resourceIDs.begin(), input.structure.resourceIDs.end(), 1);
        input.structure.queues = {{0, true}, {1, true}, {0, true}};
        for (uint32_t p = 0; p < 30; ++p) {
            CompilePass pass{p, rng() % 2, {}};
            for (uint32_t r = 0; r < 20; ++r) if (rng() % 3 == 0) pass.accesses.push_back({r, rng() % 4 == 0});
            pass.compatibleQueueSlots = {rng() % 3};
            input.structure.passes.push_back(std::move(pass));
        }
        input.structure.explicitEdges = {{0, 29}, {0, 29}, {2, 2}};
        auto output = workspace.Compile(std::make_shared<const GraphCompileInput>(input), cancelled);
        ENSURE(output->edges == Oracle(input.structure));
        ENSURE(ValidateSymbolicSchedule(input, *output).empty());
    }

    // Owned state planning resolves neither first-use state nor absolute queue
    // values. Partial ranges and callback postconditions survive compilation.
    auto stateInput = Input();
    stateInput.structure.resourceShapes = {{4, 2, true}};
    const CompileResourceState readState{1, 2, 4, false}, writeState{8, 16, 32, true};
    stateInput.structure.passes[0].entryStates = {{0, {0, 4, 0, 2}, readState}};
    stateInput.structure.passes[1].entryStates = {{0, {1, 2, 1, 1}, writeState}};
    stateInput.structure.passes[1].exitStates = {{0, {1, 1, 1, 1}, readState}};
    stateInput.structure.passes[2].entryStates = {{0, {0, 4, 0, 2}, readState}};
    auto stateGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(stateInput), cancelled);
    ENSURE(stateGraph->states.complete && stateGraph->stateValidationError.empty());
    ENSURE(stateGraph->states.steps.front().previousBatch == UINT32_MAX);
    ENSURE(ValidateSymbolicStates(stateInput, *stateGraph).empty());
    auto packedStateInput = stateInput;
    for (auto& pass : packedStateInput.structure.passes) pass.forceBatchIsolation = false;
    auto packedStateGraph = workspace.Compile(
        std::make_shared<const GraphCompileInput>(packedStateInput), cancelled);
    ENSURE(packedStateGraph->batches.size() == 1);
    ENSURE(packedStateGraph->states.complete && packedStateGraph->stateValidationError.empty());
    ENSURE(ValidateSymbolicStates(packedStateInput, *packedStateGraph).empty());
    // One pass per batch: the passes that would share a batch get one each, in the same order.
    auto isolatedStateInput = packedStateInput;
    isolatedStateInput.structure.onePassPerBatch = true;
    auto isolatedStateGraph = workspace.Compile(
        std::make_shared<const GraphCompileInput>(isolatedStateInput), cancelled);
    ENSURE(isolatedStateGraph->batches.size() == packedStateInput.structure.passes.size());
    for (uint32_t batch = 0; batch < isolatedStateGraph->batches.size(); ++batch) {
        ENSURE(isolatedStateGraph->batches[batch].passes.size() == 1);
        ENSURE(isolatedStateGraph->batches[batch].passes.front() == packedStateGraph->batches.front().passes[batch]);
    }
    ENSURE(isolatedStateGraph->states.complete && isolatedStateGraph->stateValidationError.empty());
    ENSURE(ValidateSymbolicStates(isolatedStateInput, *isolatedStateGraph).empty());
    auto crossQueueStateInput = stateInput;
    crossQueueStateInput.structure.queues = {{0, true}, {0, true}};
    crossQueueStateInput.structure.passes[0].compatibleQueueSlots = {0};
    crossQueueStateInput.structure.passes[1].compatibleQueueSlots = {1};
    crossQueueStateInput.structure.passes[2].compatibleQueueSlots = {1};
    auto crossQueueStateGraph = workspace.Compile(
        std::make_shared<const GraphCompileInput>(crossQueueStateInput), cancelled);
    auto crossQueueStep = std::find_if(crossQueueStateGraph->states.steps.begin(),
        crossQueueStateGraph->states.steps.end(), [](const auto& step) {
            return step.previousBatch != UINT32_MAX && step.previousBatch != step.batch;
        });
    ENSURE(crossQueueStep != crossQueueStateGraph->states.steps.end());
    ENSURE(crossQueueStep->previousPass != UINT32_MAX);
    rhi::ResourceHandle crossQueueHandle{};
    crossQueueHandle.index = 51; crossQueueHandle.generation = 9;
    PreparedBackingState crossQueueBacking{
        .graphResourceID = 1,
        .resource = crossQueueHandle,
        .shape = {4, 2, true},
        .regions = std::make_shared<const std::vector<PreparedStateRegion>>(
            std::initializer_list<PreparedStateRegion>{{{0, 4, 0, 2}, {}}}),
    };
    BackingStateAdmissionLedger stateLedger;
    auto crossQueueBarriers = stateLedger.Prepare(*crossQueueStateGraph,
        std::span{&crossQueueBacking, size_t{1}});
    const auto producerPosition = std::find(
        crossQueueStateGraph->batches[crossQueueStep->previousBatch].passes.begin(),
        crossQueueStateGraph->batches[crossQueueStep->previousBatch].passes.end(),
        crossQueueStep->previousPass)
        - crossQueueStateGraph->batches[crossQueueStep->previousBatch].passes.begin();
    const auto consumerPosition = std::find(
        crossQueueStateGraph->batches[crossQueueStep->batch].passes.begin(),
        crossQueueStateGraph->batches[crossQueueStep->batch].passes.end(),
        crossQueueStep->pass)
        - crossQueueStateGraph->batches[crossQueueStep->batch].passes.begin();
    ENSURE(!crossQueueBarriers.batches[crossQueueStep->previousBatch]
        .afterPass[producerPosition].textures.empty());
    ENSURE(!crossQueueBarriers.batches[crossQueueStep->batch]
        .beforePass[consumerPosition].textures.empty());
    ENSURE(crossQueueBarriers.batches[crossQueueStep->previousBatch]
        .afterPass[producerPosition].textures.front().afterLayout == rhi::ResourceLayout::Common);
    ENSURE(crossQueueBarriers.batches[crossQueueStep->batch]
        .beforePass[consumerPosition].textures.front().beforeLayout == rhi::ResourceLayout::Common);
    ENSURE(crossQueueBarriers.batches[crossQueueStep->previousBatch]
        .afterPass[producerPosition].textures.front().afterSync == rhi::ResourceSyncState::All);
    ENSURE(crossQueueBarriers.batches[crossQueueStep->batch]
        .beforePass[consumerPosition].textures.front().beforeSync == rhi::ResourceSyncState::All);
    // Queue-family ownership travels with the pair: the producer (slot 0,
    // graphics) releases to the consumer's family (slot 1, compute) and the
    // consumer acquires from graphics, ahead of its pass's barrier, with the release's
    // own layouts; the pass's barrier then takes it on from Common.
    const auto& crossQueueRelease = crossQueueBarriers.batches[crossQueueStep->previousBatch]
        .afterPass[producerPosition].textures.front();
    ENSURE(crossQueueRelease.queueOwnership == rhi::QueueOwnership::Release);
    ENSURE(crossQueueRelease.ownershipPeer == rhi::QueueKind::Compute);
    // The body has it: the entry barriers are for what an earlier execution left, and a ticket's entry plan has no other.
    ENSURE(crossQueueBarriers.batches[crossQueueStep->batch].beforePass[consumerPosition].acquires.size() == 1);
    const auto& crossQueueAcquire = crossQueueBarriers.batches[crossQueueStep->batch].beforePass[consumerPosition].acquires.front();
    ENSURE(crossQueueAcquire.queueOwnership == rhi::QueueOwnership::Acquire);
    ENSURE(crossQueueAcquire.ownershipPeer == rhi::QueueKind::Graphics);
    ENSURE(crossQueueAcquire.beforeLayout == crossQueueRelease.beforeLayout
        && crossQueueAcquire.afterLayout == crossQueueRelease.afterLayout);
    ENSURE(crossQueueBarriers.batches[crossQueueStep->batch]
        .beforePass[consumerPosition].textures.front().queueOwnership == rhi::QueueOwnership::None);
    {
        // An execution that leaves a resource untouched commits nothing for it (CommitBatches' unmoved): the ledger keeps the state
        // the execution found it in, and the next execution's entry barriers start from there.
        rhi::ResourceHandle handle{};
        handle.index = 52; handle.generation = 3;
        PreparedBackingState backing{
            .graphResourceID = 1,
            .resource = handle,
            .shape = {4, 2, true},
            .regions = std::make_shared<const std::vector<PreparedStateRegion>>(
                std::initializer_list<PreparedStateRegion>{{{0, 4, 0, 2}, writeState}}),
        };
        const std::span<const PreparedBackingState> backings{&backing, size_t{1}};
        BackingStateAdmissionLedger moved, kept;
        for (auto* ledger : {&moved, &kept}) {
            const auto plan = ledger->Prepare(*stateGraph, backings);
            // The first execution enters from the seeded state.
            bool fromSeed = false;
            for (const auto& batch : plan.batches)
                for (const auto& texture : batch.textures) fromSeed = fromSeed || static_cast<uint64_t>(texture.beforeLayout) == writeState.layout;
            ENSURE(fromSeed);
            const std::vector<uint32_t> unmoved = ledger == &kept ? std::vector<uint32_t>{0} : std::vector<uint32_t>{};
            ledger->CommitBatches(plan.batches, backings, 0, unmoved);
        }
        const auto entryFrom = [&](const BackingStateAdmissionLedger& ledger, uint64_t layout) {
            const auto plan = ledger.Prepare(*stateGraph, backings);
            size_t count = 0;
            for (const auto& batch : plan.batches)
                for (const auto& texture : batch.textures) count += static_cast<uint64_t>(texture.beforeLayout) == layout ? 1 : 0;
            return count;
        };
        // Committed: the next execution enters from the states the last one left (shader read), not the seed.
        ENSURE(entryFrom(moved, writeState.layout) == 0);
        // Left unmoved: it still enters from the seeded state.
        ENSURE(entryFrom(kept, writeState.layout) > 0);
        // The last batch reads the whole texture again, so it supersedes the earlier batches' commits: a full commit leaves them
        // out (the `moved` ledger above). A commit of the first two batches alone keeps them, and leaves the two cells the second
        // batch wrote (mips 1 and 2 of slice 1) in the write state.
        const auto plan = BackingStateAdmissionLedger{}.Prepare(*stateGraph, backings);
        ENSURE(plan.batches.size() == 3);
        for (uint32_t batch = 0; batch < 2; ++batch)
            ENSURE(std::ranges::all_of(plan.batches[batch].committedSupersededAt, [](uint32_t at) { return at == 2; }));
        ENSURE(std::ranges::all_of(plan.batches[2].committedSupersededAt, [](uint32_t at) { return at == UINT32_MAX; }));
        BackingStateAdmissionLedger partial;
        const auto first = partial.Prepare(*stateGraph, backings);
        partial.CommitBatches(std::span(first.batches).first(2), backings, 0);
        ENSURE(entryFrom(partial, writeState.layout) == 2);
        // A commit that repeats the last commit of the same batches, with nothing in the ledger changed since, writes nothing and
        // is skipped. Any change in between (here a partial commit from another plan) makes it visit the cells again.
        const auto visits = [&](BackingStateAdmissionLedger& ledger, const PreparedExecutionBarrierPlan& plan, uint32_t count) {
            basic_telemetry::Session session({ .mode = basic_telemetry::CaptureMode::Trace,
                .traceRootScopes = {"ORG.Execution.CommitStates"} });
            ledger.CommitBatches(std::span(plan.batches).first(count), backings, 0);
            const auto snapshot = session.Snapshot();
            const auto metric = std::ranges::find_if(snapshot.metrics,
                [](const auto& m) { return m.name == "ORG.Execution.StateCommitVisits"; });
            return metric == snapshot.metrics.end() ? 0 : static_cast<int>(metric->current);
        };
        const auto full = partial.Prepare(*stateGraph, backings, {}, true);
        ENSURE(visits(partial, full, 3) == 1);
        ENSURE(entryFrom(partial, writeState.layout) == 0);
        ENSURE(visits(partial, full, 3) == 0);
        ENSURE(visits(partial, first, 2) == 1);
        ENSURE(entryFrom(partial, writeState.layout) == 2);
        ENSURE(visits(partial, full, 3) == 1);
        ENSURE(entryFrom(partial, writeState.layout) == 0);
        // The same batches with fewer committing (a partial receipt) are another commit.
        ENSURE(visits(partial, full, 2) == 1);
        ENSURE(visits(partial, full, 2) == 0);
        ENSURE(visits(partial, full, 3) == 1);
    }
    {
        // A pass's own exit state is what the execution leaves, when no later pass uses the range: the next execution enters
        // that range from it, with a full plan and with an entry-only one.
        const CompileResourceState ownState{64, 128, 256, true};
        auto exitInput = stateInput;
        exitInput.structure.passes[2].entryStates = {{0, {0, 4, 0, 2}, writeState}};
        exitInput.structure.passes[2].exitStates = {{0, {1, 2, 0, 2}, ownState}};
        for (auto& access : exitInput.structure.passes[2].accesses) access.write = true;
        const auto exitGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(exitInput), cancelled);
        ENSURE(exitGraph->states.complete && ValidateSymbolicStates(exitInput, *exitGraph).empty());
        rhi::ResourceHandle handle{};
        handle.index = 53; handle.generation = 3;
        const PreparedBackingState backing{
            .graphResourceID = 1,
            .resource = handle,
            .shape = {4, 2, true},
            .regions = std::make_shared<const std::vector<PreparedStateRegion>>(
                std::initializer_list<PreparedStateRegion>{{{0, 4, 0, 2}, readState}}),
        };
        const std::span<const PreparedBackingState> backings{&backing, size_t{1}};
        for (const bool entryOnly : {false, true}) {
            BackingStateAdmissionLedger ledger;
            const auto first = ledger.Prepare(*exitGraph, backings, {}, entryOnly);
            ledger.CommitBatches(first.batches, backings, 0);
            const auto next = ledger.Prepare(*exitGraph, backings);
            size_t own = 0, written = 0;
            for (const auto& texture : next.batches.front().textures) {
                const auto cells = texture.range.mipCount * texture.range.layerCount;
                own += static_cast<uint64_t>(texture.beforeLayout) == ownState.layout ? cells : 0;
                written += static_cast<uint64_t>(texture.beforeLayout) == writeState.layout ? cells : 0;
            }
            ENSURE(own == 4 && written == 4);
        }
    }
    {
        // FindUntouched: a resource every pass of which skips is untouched. A pass of a batch recorded ahead counts as running,
        // unless the resource is one every use of which was skipped ahead (`ahead`).
        auto structure = std::make_shared<GraphCompileStructure>();
        structure->passes.resize(3);
        structure->passes[0].accesses = {{0, true}};
        structure->passes[1].accesses = {{0, false}, {1, true}};
        structure->passes[2].accesses = {{2, true}};
        Schedule schedule;
        schedule.structure = structure;
        SymbolicBatch first(0, 0), second(2, 0);
        first.passes.push_back(1);
        schedule.batches = {first, second};
        std::vector<PreparedBackingState> backings(4);
        for (uint32_t i = 0; i < backings.size(); ++i) {
            backings[i].graphResourceID = i + 1;
            backings[i].resource.index = 70 + i;
            backings[i].resource.generation = 1;
        }
        backings[1].deviceHandles = {backings[1].resource, rhi::ResourceHandle{90, 2}};
        using Skips = std::vector<std::vector<uint8_t>>;
        // Both passes of the first batch skip: resources 0 and 1 are untouched; 2 has a running pass, 3 none at all.
        auto untouched = FindUntouched(schedule, backings, Skips{{1, 1}, {0}});
        ENSURE((untouched.indices == std::vector<uint32_t>{0, 1}) && untouched.signature != 0);
        ENSURE(untouched.Holds(backings[0].resource) && untouched.Holds(rhi::ResourceHandle{90, 2}) && !untouched.Holds(backings[2].resource));
        // One running pass touches it.
        ENSURE((FindUntouched(schedule, backings, Skips{{1, 0}, {0}}).indices.empty()));
        // The second batch recorded ahead, its pass skipped ahead: it keeps resource 2's barriers unless 2 is in `ahead`.
        const std::vector<uint8_t> late{1, 0};
        ENSURE((FindUntouched(schedule, backings, Skips{{1, 1}, {1}}, late).indices == std::vector<uint32_t>{0, 1}));
        const auto ahead = FindUntouched(schedule, backings, Skips{{0, 0}, {1}});
        ENSURE((ahead.indices == std::vector<uint32_t>{2}));
        ENSURE((FindUntouched(schedule, backings, Skips{{1, 1}, {1}}, late, &ahead).indices == std::vector<uint32_t>{0, 1, 2}));
        // An exempt backing (nothing planned for it) is never untouched.
        backings[1].exempt = true;
        ENSURE((FindUntouched(schedule, backings, Skips{{1, 1}, {0}}).indices == std::vector<uint32_t>{0}));
    }
    auto dependencyOnly = stateInput;
    dependencyOnly.structure.resourceIDs.push_back(2);
    dependencyOnly.structure.resourceShapes.push_back({0, 0, false});
    dependencyOnly.structure.passes[0].accesses.push_back({1, false});
    auto dependencyOnlyGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(dependencyOnly), cancelled);
    ENSURE(dependencyOnlyGraph->states.complete && dependencyOnlyGraph->stateValidationError.empty());
    dependencyOnly.structure.passes[0].entryStates.push_back({1, {}, readState});
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(dependencyOnly), cancelled)->states.complete);
    auto shapeRemap = stateInput;
    shapeRemap.structure.resourceIDs = {20, 10};
    shapeRemap.structure.resourceShapes.push_back({0, 0, false});
    NormalizeCompileInput(shapeRemap);
    ENSURE(shapeRemap.structure.resourceShapes[1].mips == 4 && shapeRemap.structure.passes[0].entryStates[0].resource == 1);
    ENSURE(workspace.Compile(std::make_shared<const GraphCompileInput>(shapeRemap), cancelled)->states.complete);
    auto missingHazard = stateInput;
    missingHazard.structure.passes[0].accesses.clear();
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(missingHazard), cancelled)->states.complete);
    auto readOnlyStates = stateInput;
    readOnlyStates.structure.queues = {{0, true}, {0, true}};
    readOnlyStates.expectedEdges = std::make_shared<const DependencyEdges>();
    for (auto& pass : readOnlyStates.structure.passes) {
        pass.accesses.clear(); pass.exitStates.clear();
        pass.entryStates = {{0, {0, 4, 0, 2}, readState}};
    }
    readOnlyStates.structure.passes[1].compatibleQueueSlots = {1};
    auto readOnlyGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(readOnlyStates), cancelled);
    ENSURE(readOnlyGraph->edges.empty() && readOnlyGraph->relativeWaits.size() == 2);
    ENSURE(readOnlyGraph->states.complete && readOnlyGraph->stateValidationError.empty());
    ENSURE(ValidateSymbolicSchedule(readOnlyStates, *readOnlyGraph).empty());
    auto brokenState = *stateGraph;
    brokenState.states.steps.erase(brokenState.states.steps.begin());
    ENSURE(!ValidateSymbolicStates(stateInput, brokenState).empty());
    brokenState = *stateGraph; brokenState.states.steps.back().before.sync ^= 1;
    ENSURE(!ValidateSymbolicStates(stateInput, brokenState).empty());
    brokenState = *stateGraph; brokenState.states.finalStates.pop_back();
    ENSURE(!ValidateSymbolicStates(stateInput, brokenState).empty());
    brokenState = *stateGraph; brokenState.states.finalStates.push_back(brokenState.states.finalStates.front());
    ENSURE(!ValidateSymbolicStates(stateInput, brokenState).empty());
    auto conflictInput = stateInput;
    conflictInput.structure.passes[0].entryStates.push_back({0, {1, 1, 0, 1}, writeState});
    auto conflictGraph = workspace.Compile(std::make_shared<const GraphCompileInput>(conflictInput), cancelled);
    ENSURE(!conflictGraph->states.complete && !conflictGraph->states.fallbackReason.empty());
    ENSURE(conflictGraph->states.steps.empty() && conflictGraph->states.finalStates.empty());
    auto layoutOnly = stateInput;
    auto duplicateEntry = layoutOnly.structure.passes[0].entryStates[0];
    duplicateEntry.state.layout ^= 32;
    layoutOnly.structure.passes[0].entryStates.push_back(duplicateEntry);
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(layoutOnly), cancelled)->states.complete);
    layoutOnly.structure.resourceShapes[0].hasLayout = false;
    auto bufferLayoutPlan = workspace.Compile(std::make_shared<const GraphCompileInput>(layoutOnly), cancelled);
    ENSURE(bufferLayoutPlan->states.complete && bufferLayoutPlan->stateValidationError.empty());
    ENSURE(bufferLayoutPlan->states.steps.front().after.layout == 0);
    conflictInput = stateInput;
    conflictInput.structure.passes[1].exitStates[0].range = {0, 4, 0, 2};
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(conflictInput), cancelled)->states.complete);
    conflictInput = stateInput; conflictInput.structure.passes[0].entryStates[0].range.mips = UINT32_MAX;
    ENSURE(!workspace.Compile(std::make_shared<const GraphCompileInput>(conflictInput), cancelled)->states.complete);
    for (unsigned iteration = 0; iteration < 100; ++iteration) {
        auto randomStates = stateInput;
        randomStates.structure.passes.clear();
        randomStates.expectedEdges.reset();
        for (uint32_t p = 0; p < 20; ++p) {
            CompilePass pass{p, 0, {{0, true}}};
            const uint32_t mip = rng() % 4, slice = rng() % 2;
            const CompileRange range{mip, 1 + rng() % (4 - mip), slice, 1 + rng() % (2 - slice)};
            pass.entryStates = {{0, range, rng() % 2 ? readState : writeState}};
            if (rng() % 2) pass.exitStates = {{0, range, readState}};
            randomStates.structure.passes.push_back(std::move(pass));
        }
        auto plan = workspace.Compile(std::make_shared<const GraphCompileInput>(randomStates), cancelled);
        ENSURE(plan->states.complete && plan->stateValidationError.empty());
    }
    std::puts("Fresh compiler ownership, oracle, ordering and state tests passed.");
}
