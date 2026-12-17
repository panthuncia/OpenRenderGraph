#include "Render/RenderGraph/PersistentGraph.h"
#include "Render/RenderGraph/GraphReplay.h"
#include "GraphReplayRunner.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/RelocationHold.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <numeric>
#include <fstream>
#include <string>

using namespace org::persistent;
using namespace org::compiler;
void SetAdmission(BindingVersion& binding, uint32_t index, uint32_t generation) {
    auto state = std::make_shared<PreparedBackingState>();
    state->graphResourceID = index + 1;
    state->resource = {index + 1,generation};
    state->shape = binding.shape;
    auto regions = std::make_shared<std::vector<PreparedStateRegion>>();
    if (binding.shape.mips && binding.shape.slices)
        regions->push_back({{0,binding.shape.mips,0,binding.shape.slices},
            {static_cast<uint64_t>(rhi::ResourceAccessType::Common),0,
                static_cast<uint64_t>(rhi::ResourceSyncState::All),false}});
    state->regions = std::move(regions);
    binding.identity = (uint64_t{generation} << 32) | (index + 1);
    binding.admission = std::move(state);
}
// What one hold costs, taken and dropped, with the reference it keeps: an upload and work recorded outside the graphs take one for
// each resource they touch.
int RunHolds(uint32_t frames, uint32_t runs) {
    constexpr uint32_t kResources = 256;
    std::vector<std::shared_ptr<org::Resource>> resources;
    for (uint32_t i = 0; i < kResources; ++i) resources.push_back(org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, 256));
    std::vector<org::relocation::Hold> holds;
    holds.reserve(kResources);
    for (uint32_t run = 0; run < runs; ++run) {
        const auto begin = std::chrono::steady_clock::now();
        for (uint32_t frame = 0; frame < frames; ++frame) {
            for (const auto& resource : resources) holds.emplace_back(resource, org::relocation::HoldReason::Upload);
            holds.clear();
        }
        const std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - begin;
        std::printf("{\"run\":%u,\"scope\":\"relocation_holds\",\"resources\":%u,\"ns_per_hold\":%.2f}\n", run, kResources, took.count() / frames / kResources);
    }
    return 0;
}
// A steady graph beside uploads that each write backings made for it: the ledgers hold what is alive, and no frame stands out
// however many backings came and went. keep: nothing names the backings that went, for comparison.
int RunShortLived(uint32_t frames, uint32_t perFrame, bool keep) {
    constexpr uint32_t kSteady = 650, kPasses = 176, kUploadsAlive = 3;
    // Before everything that holds a binding: the owners of the bindings write to them when they go.
    // A freed index is the next one given out, with a new generation.
    std::vector<uint32_t> freed, generations(kSteady, 1);
    org::GoneBackings gone;
    CompileWorkspace workspace;
    std::atomic_bool cancelled{false};
    auto sequencer = std::make_shared<ResourceSequencer>();
    if (!keep) sequencer->gone = &gone;
    GraphProgram program, empty;
    {
        auto edit = program.BeginEdit();
        for (uint32_t i = 0; i < kSteady; ++i) {
            BindingVersion binding;
            binding.backingRevision = 1;
            binding.shape = {1,1,false};
            binding.owner = std::make_shared<const uint32_t>(i);
            SetAdmission(binding, i, 1);
            edit.AddResource(binding.shape, std::move(binding));
        }
        for (uint32_t i = 0; i < kPasses; ++i) {
            const auto pass = edit.AddPass({});
            for (uint32_t k = 0; k < 22; ++k)
                edit.Declare(pass, {(i * 17 + k) % kSteady,1}, {}, {static_cast<uint64_t>(k ? rhi::ResourceAccessType::ShaderResource
                    : rhi::ResourceAccessType::UnorderedAccess),0,static_cast<uint64_t>(rhi::ResourceSyncState::ComputeShading),k == 0});
        }
        if (!program.Install(edit, edit.Build(workspace, cancelled))) return 1;
    }
    const auto steady = program.Select();
    SynchronousAdmission graphs(4, {}, sequencer), uploads(8, {}, sequencer);
    const std::vector<CompileQueue> uploadQueues{{}};
    const CompileResourceState copied{static_cast<uint64_t>(rhi::ResourceAccessType::CopyDest),0,static_cast<uint64_t>(rhi::ResourceSyncState::Copy),true};
    std::deque<std::shared_ptr<const SelectedPublication>> alive;
    std::vector<ExecutionTimelinePoint> queues(steady->executable->graph->structure->queues.size());
    for (uint32_t i = 0; i < queues.size(); ++i) queues[i] = {i + 1,0};
    std::array<ExecutionTimelinePoint,1> uploadQueue{{{100,0}}};
    std::vector<double> samples;
    samples.reserve(frames);
    size_t peakStates = 0, peakAccesses = 0, peakWaiting = 0;
    uint64_t made = 0, steadyChanges = 0;
    std::pair<double, uint32_t> slowest;
    const auto timed = [&](double& took, auto&& fn) {
        const auto begin = std::chrono::steady_clock::now();
        fn();
        took += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    };
    for (uint32_t frame = 0; frame < frames; ++frame) {
        std::vector<ExternalAccess> accesses;
        for (uint32_t i = 0; i < perFrame; ++i) {
            uint32_t index = static_cast<uint32_t>(generations.size());
            if (freed.empty()) generations.push_back(0);
            else { index = freed.back(); freed.pop_back(); }
            BindingVersion binding;
            binding.backingRevision = 1;
            binding.shape = {1,1,false};
            SetAdmission(binding, index, ++generations[index]);
            binding.owner = std::shared_ptr<const void>(binding.admission.get(), [&, index, handle = binding.admission->resource](const void*) {
                gone.Note(handle);
                freed.push_back(index);
            });
            accesses.push_back({std::move(binding), {0,1,0,1}, copied});
            ++made;
        }
        auto publication = BuildExternalPublication(empty, uploadQueues, 0, accesses, workspace);
        accesses.clear();
        double took = 0;
        timed(took, [&] {
            auto upload = uploads.Prepare(publication, uploadQueue);
            GraphExecutionTimeline receipt;
            receipt.batches.resize(1);
            receipt.batches[0].signal = {100,++uploadQueue[0].value};
            uploads.Commit(upload, receipt);
        });
        alive.push_back(std::move(publication));
        if (alive.size() > kUploadsAlive) {
            alive.pop_front();
            const std::array<ExecutionTimelinePoint,1> done{{{100,uploadQueue[0].value - kUploadsAlive}}};
            timed(took, [&] { uploads.RetireCompleted(done); });
        }
        const auto changes = sequencer->accesses.Changes();
        timed(took, [&] {
            auto admission = graphs.PrepareAtSubmission(steady, queues);
            GraphExecutionTimeline receipt;
            receipt.batches.resize(steady->executable->graph->batches.size());
            for (uint32_t i = 0; i < receipt.batches.size(); ++i) {
                auto& queue = queues[steady->executable->graph->batches[i].queue];
                ++queue.value;
                receipt.batches[i].signal = queue;
            }
            graphs.Commit(admission, receipt);
            graphs.RetireCompleted(queues);
        });
        if (frame >= 8) steadyChanges += sequencer->accesses.Changes() - changes;
        if (took > slowest.first) slowest = {took, frame};
        samples.push_back(took);
        peakStates = (std::max)(peakStates, uploads.StateBackingCount());
        peakAccesses = (std::max)(peakAccesses, uploads.HazardBackingCount());
        peakWaiting = (std::max)(peakWaiting, gone.Waiting());
    }
    const auto percentile = [&](double fraction) { return samples[static_cast<size_t>(std::ceil(samples.size() * fraction)) - 1]; };
    const auto mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    const auto lateMean = std::accumulate(samples.end() - frames / 4, samples.end(), 0.0) / (frames / 4);
    std::sort(samples.begin(), samples.end());
    std::printf("{\"scope\":\"short_lived_backings\",\"kept\":%s,\"frames\":%u,\"made\":%llu,\"mean_ms\":%.6f,\"last_quarter_mean_ms\":%.6f,\"p50_ms\":%.6f,\"p99_ms\":%.6f,\"p999_ms\":%.6f,\"max_ms\":%.6f,\"max_frame\":%u,\"peak_state_backings\":%zu,\"peak_hazard_backings\":%zu,\"peak_waiting\":%zu,\"steady_changes\":%llu}\n",
        keep ? "true" : "false", frames, static_cast<unsigned long long>(made), mean, lateMean, percentile(.5), percentile(.99), percentile(.999), samples.back(),
        slowest.second, peakStates, peakAccesses, peakWaiting, static_cast<unsigned long long>(steadyChanges));
    // Alive: the uploads kept, the one being made, and those the bounded take has not come to.
    const size_t bound = kSteady + size_t{perFrame} * (kUploadsAlive + 3);
    if (!keep && (peakStates > bound || peakAccesses > bound || steadyChanges)) {
        std::fprintf(stderr, "The ledgers hold backings that went, or the steady graph was admitted anew for them (bound %zu)\n", bound);
        return 1;
    }
    return 0;
}
int Run(int argc, char** argv) {
    std::string replayPath, exportPath, sequencePath;
    bool streaming = true;
    bool grouped = false;
    bool checkTarget = false, passed = true, holds = false;
    // Measured frames per run (after 1000 warm-up frames), and runs. ctest takes fewer: a full run takes about a minute in Debug.
    uint32_t frames = 10000, runs = 5;
    uint32_t shortLived = 0;
    bool keepGone = false;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 < argc && std::string(argv[i]) == "--replay") replayPath = argv[++i];
        else if (i + 1 < argc && std::string(argv[i]) == "--sequence") sequencePath = argv[++i];
        else if (i + 1 < argc && std::string(argv[i]) == "--write-replay") exportPath = argv[++i];
        else if (std::string(argv[i]) == "--static") streaming = false;
        else if (std::string(argv[i]) == "--groups") grouped = true;
        else if (std::string(argv[i]) == "--check-target") checkTarget = true;
        else if (std::string(argv[i]) == "--holds") holds = true;
        else if (i + 1 < argc && std::string(argv[i]) == "--short-lived") shortLived = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (std::string(argv[i]) == "--keep-gone") keepGone = true;
        else if (i + 1 < argc && std::string(argv[i]) == "--frames") frames = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (i + 1 < argc && std::string(argv[i]) == "--runs") runs = static_cast<uint32_t>(std::stoul(argv[++i]));
        else { std::fprintf(stderr,"Usage: [--replay FILE] [--write-replay FILE] [--static] [--groups] [--check-target] [--frames N] [--runs N] | --sequence FILE | --holds | --short-lived N [--keep-gone] [--frames N]\n"); return 2; }
    }
    if (!frames || !runs) { std::fprintf(stderr,"--frames and --runs must be positive\n"); return 2; }
    if (holds) return RunHolds(frames, runs);
    if (shortLived) return RunShortLived(frames, shortLived, keepGone);
    if (!sequencePath.empty()) {
        if (!replayPath.empty() || !exportPath.empty() || !streaming || grouped || checkTarget)
            throw std::invalid_argument("Sequence replay must be run without synthetic benchmark options");
        std::ifstream input(sequencePath);
        const auto result = org::test::RunGraphReplaySequence(ReadGraphReplaySequence(input));
        auto samples = result.admissionMs; std::sort(samples.begin(),samples.end());
        const auto percentile = [&](double fraction) {
            return samples.empty() ? 0.0 : samples[static_cast<size_t>(std::ceil(samples.size()*fraction))-1];
        };
        const auto mean = samples.empty() ? 0.0 : std::accumulate(samples.begin(),samples.end(),0.0)/samples.size();
        std::printf("{\"scope\":\"sequence_numeric_bindings_and_admission\",\"submissions\":%zu,\"binding_changes\":%zu,\"producer_waits\":%zu,\"incoming_reports\":%zu,\"incoming_revisions\":%zu,\"retired_frames\":%zu,\"peak_retained_frames\":%zu,\"bootstrap_ms\":%.6f,\"publication_ms\":%.6f,\"critical_path_ms\":%.6f,\"admission_mean_ms\":%.6f,\"admission_p50_ms\":%.6f,\"admission_p95_ms\":%.6f,\"admission_p99_ms\":%.6f,\"admission_max_ms\":%.6f,\"digest\":%llu}\n",
            result.submissions,result.bindingChanges,result.producerWaits,result.incomingReports,result.incomingRevisions,result.retiredFrames,result.peakRetainedFrames,
            result.bootstrapMs,result.publicationMs,result.criticalPathMs,mean,percentile(.5),percentile(.95),percentile(.99),
            samples.empty() ? 0.0 : samples.back(),static_cast<unsigned long long>(result.digest));
        return 0;
    }
    if (grouped && !replayPath.empty()) throw std::invalid_argument("Group workload uses synthetic declarations; omit --replay");
    GraphCompileStructure replay;
    if (!replayPath.empty()) {
        std::ifstream input(replayPath);
        replay = ReadGraphReplay(input);
    }
    GraphProgram program; CompileWorkspace workspace; std::atomic_bool cancelled{false};
    const auto resourceCount = replayPath.empty() ? 650u : static_cast<uint32_t>(replay.resourceIDs.size());
    if (!resourceCount) return 2;
    const auto passCount = replayPath.empty() ? 176u : static_cast<uint32_t>(replay.passes.size());
    std::vector<ResourceGroupId> groups;
    std::vector<BindingToken> recordingBindings;
    {
        auto initial = program.BeginEdit();
        if (!replayPath.empty()) initial.SetQueues(replay.queues);
        for (uint32_t i = 0; i < resourceCount; ++i) {
            BindingVersion binding; binding.identity = i + 1; binding.backingRevision = 1;
            binding.shape = replayPath.empty() ? CompileResourceShape{1,1,false} : replay.resourceShapes[i];
            binding.owner = std::make_shared<const uint32_t>(i);
            SetAdmission(binding, i, 1);
            initial.AddResource(binding.shape, std::move(binding));
        }
        if (grouped) {
            for (uint32_t start = 0; start < resourceCount; start += 32) {
                std::vector<ResourceSlotId> members;
                for (uint32_t i = start; i < (std::min)(start + 32,resourceCount); ++i) members.push_back({i,1});
                groups.push_back(initial.AddGroup({1,1,false},std::move(members)));
            }
        }
        for (uint32_t i = 0; i < passCount; ++i) {
            if (!replayPath.empty()) { initial.AddPass(replay.passes[i]); continue; }
            CompilePass pass;
            if (grouped) {
                const auto id = initial.AddPass(std::move(pass));
                const bool write = i < groups.size();
                initial.DeclareGroupAccess(id,groups[i % groups.size()],
                    {static_cast<uint64_t>(write ? rhi::ResourceAccessType::UnorderedAccess : rhi::ResourceAccessType::ShaderResource),
                        0,static_cast<uint64_t>(rhi::ResourceSyncState::ComputeShading),write},i);
                continue;
            }
            const auto id = initial.AddPass(std::move(pass));
            for (uint32_t k = 0; k < 22; ++k) {
                const uint32_t resource = (i * 17 + k) % 650;
                const bool write = k == 0;
                recordingBindings.push_back(initial.Declare(id,{resource,1},{},
                    {static_cast<uint64_t>(write ? rhi::ResourceAccessType::UnorderedAccess
                    : rhi::ResourceAccessType::ShaderResource),0,static_cast<uint64_t>(rhi::ResourceSyncState::ComputeShading),write}));
            }
        }
        for (auto [from,to] : replay.explicitEdges) initial.AddOrdering({from,1},{to,1});
        for (auto [from,to] : replay.placementEdges) initial.AddPlacementOrdering({from,1},{to,1});
        if (!program.Install(initial, initial.Build(workspace, cancelled))) return 1;
    } // Bootstrap edit must not retain every initial backing for the replay.
    if (!exportPath.empty()) {
        std::ofstream output(exportPath);
        WriteGraphReplay(output,*program.Select()->executable->graph->structure);
    }
    for (uint32_t run = 0; run < runs; ++run) {
        SynchronousAdmission admission;
        std::vector<ExecutionTimelinePoint> queues(program.Select()->executable->graph->structure->queues.size());
        for (uint32_t i = 0; i < queues.size(); ++i) queues[i] = {i+1,0};
        std::vector<double> samples; samples.reserve(frames);
        uint64_t digest = 0;
        uint64_t generationBuilds = 0, bindingChanges = 0;
        double publicationBuildMs = 0;
        std::vector<SynchronousAdmission::RetirementTicket> retirements;
        size_t peakStateBackings = 0, peakHazardBackings = 0, peakRetirements = 0;
        uint64_t retiredBindings = 0;
        for (uint32_t frame = 0; frame < frames + 1000; ++frame) {
            const auto begin = std::chrono::steady_clock::now();
            // Include maintenance in the timed scope rather than hiding its
            // owner-thread cost. The previous iteration's CPU roots are gone.
            std::erase_if(retirements,[&](const auto& ticket) {
                if (!admission.RetireBackingMetadata(ticket)) return false;
                if (!admission.RetireAliasMetadata(ticket)) return false;
                ++retiredBindings;
                return true;
            });
            if (streaming && frame % 7 == 0) {
                auto edit = program.BeginEdit();
                auto binding = program.Select()->bindings.At({frame % resourceCount,1});
                retirements.push_back(SynchronousAdmission::CaptureRetirement(binding));
                ++binding.backingRevision;
                SetAdmission(binding, frame % resourceCount, static_cast<uint32_t>(binding.backingRevision));
                binding.owner = std::make_shared<const uint64_t>(binding.identity);
                edit.ReplaceBinding({frame % resourceCount,1}, std::move(binding));
                if (!program.Install(edit, edit.Build(workspace, cancelled))) return 2;
                if (frame >= 1000) ++bindingChanges;
            }
            if (grouped && streaming && frame % 127 == 0) {
                auto edit = program.BeginEdit();
                const auto group = groups[(frame / 127) % groups.size()];
                const uint32_t start = group.index * 32;
                const uint32_t full = (std::min)(32u,resourceCount-start);
                const auto selected = program.Select();
                const uint32_t size = selected->logical->groups[group.index].members.size() == full ? full / 2 : full;
                std::vector<ResourceSlotId> members;
                for (uint32_t i = 0; i < size; ++i) members.push_back({start+i,1});
                edit.ReplaceGroupMembers(group,std::move(members));
                const auto buildBegin = std::chrono::steady_clock::now();
                auto ready = edit.Build(workspace,cancelled);
                const auto buildEnd = std::chrono::steady_clock::now();
                if (!program.Install(edit,std::move(ready))) return 2;
                if (frame >= 1000) {
                    ++generationBuilds;
                    publicationBuildMs += std::chrono::duration<double,std::milli>(buildEnd-buildBegin).count();
                }
            }
            const auto selected = program.Select();
            auto prepared = admission.Prepare(selected, queues);
            for (uint32_t i = 0; i < resourceCount; ++i) digest += selected->bindings.At({i,1}).identity;
            for (auto token : recordingBindings) digest += selected->Resolve(token).identity;
            const auto end = std::chrono::steady_clock::now();
            if (frame >= 1000) samples.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
            GraphExecutionTimeline receipt;
            receipt.batches.resize(selected->executable->graph->batches.size());
            for (uint32_t i = 0; i < receipt.batches.size(); ++i) {
                auto& queue = queues[selected->executable->graph->batches[i].queue];
                ++queue.value;
                receipt.batches[i].signal = queue;
            }
            admission.Commit(prepared, receipt);
            admission.RetireCompleted(queues);
            peakStateBackings = (std::max)(peakStateBackings,admission.StateBackingCount());
            peakHazardBackings = (std::max)(peakHazardBackings,admission.HazardBackingCount());
            peakRetirements = (std::max)(peakRetirements,retirements.size());
        }
        std::erase_if(retirements,[&](const auto& ticket) {
            if (!admission.RetireBackingMetadata(ticket) || !admission.RetireAliasMetadata(ticket)) return false;
            ++retiredBindings;
            return true;
        });
        if (!retirements.empty() || admission.StateBackingCount() > resourceCount
            || admission.HazardBackingCount() > resourceCount)
            throw std::runtime_error("Streaming retirement failed to bound admission metadata");
        const auto mean = std::accumulate(samples.begin(),samples.end(),0.0)/samples.size();
        std::sort(samples.begin(),samples.end());
        const auto percentile = [&](double fraction) { return samples[static_cast<size_t>(std::ceil(samples.size()*fraction))-1]; };
        passed &= mean <= 1.0 && percentile(.99) <= 2.0;
        std::printf("{\"run\":%u,\"scope\":\"%s\",\"workload\":\"%s\",\"frames\":%u,\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"max_ms\":%.6f,\"digest\":%llu,\"binding_changes\":%llu,\"generation_builds\":%llu,\"publication_build_ms\":%.6f,\"retired_bindings_including_warmup\":%llu,\"peak_state_backings\":%zu,\"peak_hazard_backings\":%zu,\"peak_retirement_tickets\":%zu}\n",
            run,grouped ? "synthetic_groups_bindings_and_admission" :
                (recordingBindings.empty() ? "synthetic_bindings_and_admission" : "synthetic_typed_bindings_and_admission"),
            streaming ? "streaming" : "static",frames,mean,percentile(.5),percentile(.95),percentile(.99),samples.back(),static_cast<unsigned long long>(digest),
            static_cast<unsigned long long>(bindingChanges),static_cast<unsigned long long>(generationBuilds),publicationBuildMs,
            static_cast<unsigned long long>(retiredBindings),peakStateBackings,peakHazardBackings,peakRetirements);
    }
    return checkTarget && !passed ? 3 : 0;
}
int main(int argc, char** argv) {
    try { return Run(argc,argv); }
    catch (const std::exception& error) { std::fprintf(stderr,"%s\n",error.what()); return 1; }
}
