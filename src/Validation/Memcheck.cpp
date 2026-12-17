#include "Render/Validation/Memcheck.h"

#include <algorithm>

#include <resource_states.h>

#include "Render/RenderGraph/RhiExecution.h"

namespace org::memcheck {

rhi::memcheck::WriteKind WriteKindOf(uint64_t access) noexcept {
    using rhi::memcheck::WriteKind;
    if (access & (rhi::UnorderedAccess | rhi::UnorderedAccessClear)) return WriteKind::UnorderedAccess;
    if (access & (rhi::RenderTarget | rhi::RenderTargetClear)) return WriteKind::RenderTarget;
    if (access & (rhi::DepthReadWrite | rhi::DepthStencilClear)) return WriteKind::DepthStencil;
    if (access & rhi::CopyDest) return WriteKind::CopyDest;
    return WriteKind::Unknown;
}

std::shared_ptr<const rhi::memcheck::ListAnnotation> AnnotateBatch(const compiler::RenderFrameSnapshot& frame, uint32_t batch) {
    if (!rhi::memcheck::Active() || !frame.publication || !frame.publication->executable || !frame.initialStates) return {};
    const auto& graph = *frame.publication->executable->graph;
    if (!graph.structure || batch >= graph.batches.size()) return {};
    const auto& structure = *graph.structure;
    const auto& backings = *frame.initialStates;
    auto annotation = std::make_shared<rhi::memcheck::ListAnnotation>();
    annotation->kind = rhi::memcheck::ListKind::Passes;
    // Aliased transients whose bytes another resource held before: their first pass in this batch starts their contents.
    std::vector<uint32_t> starts;
    if (batch < graph.aliasFirstResourcesByBatch.size())
        for (const auto resource : graph.aliasFirstResourcesByBatch[batch])
            if (resource < backings.size() && backings[resource].aliasHeapIdentity && !backings[resource].aliasContinues)
                starts.push_back(resource);
    const auto handleOf = [&](uint32_t resource) {
        return resource < backings.size() ? backings[resource].resource : rhi::ResourceHandle{};
    };
    for (const auto passIndex : graph.batches[batch].passes) {
        if (passIndex >= structure.passes.size()) continue;
        const auto& pass = structure.passes[passIndex];
        rhi::memcheck::PassAnnotation out;
        if (pass.preparedPassIndex < frame.passes.size()) out.name = std::string(frame.passes[pass.preparedPassIndex].DebugName());
        if (out.name.empty() && passIndex < structure.diagnosticPassNames.size()) out.name = structure.diagnosticPassNames[passIndex];
        out.batch = batch;
        out.frame = frame.frameNumber;
        out.mayNotWrite = pass.mayNotWrite;
        out.atExecution = pass.recordAtExecution;
        std::vector<uint32_t> stated;
        const auto addUse = [&](const compiler::CompileStateUse& use) {
            const auto handle = handleOf(use.resource);
            if (!handle.valid()) return;
            rhi::memcheck::DeclaredUse declared;
            declared.resource = handle;
            declared.write = use.state.write;
            declared.how = use.state.write ? WriteKindOf(use.state.access) : rhi::memcheck::WriteKind::Unknown;
            declared.mip = use.range.mip;
            declared.mips = use.range.mips;
            declared.slice = use.range.slice;
            declared.slices = use.range.slices;
            declared.aspects = use.aspects;
            declared.byteOffset = use.byteOffset;
            declared.byteSize = use.byteSize;
            if (const auto start = std::ranges::find(starts, use.resource); start != starts.end()) {
                declared.startsContents = true;
                starts.erase(start);
            }
            out.uses.push_back(declared);
            stated.push_back(use.resource);
        };
        for (const auto& use : pass.entryStates) addUse(use);
        for (const auto& use : pass.exitStates) addUse(use);
        // Accesses without a state (dependency-only uses of stateful resources) cover the whole resource.
        for (const auto& access : pass.accesses) {
            if (std::ranges::find(stated, access.resourceIndex) != stated.end()) continue;
            const auto handle = handleOf(access.resourceIndex);
            if (!handle.valid()) continue;
            rhi::memcheck::DeclaredUse declared;
            declared.resource = handle;
            declared.write = access.write;
            out.uses.push_back(declared);
        }
        annotation->passes.push_back(std::move(out));
    }
    return annotation;
}

std::shared_ptr<const rhi::memcheck::ListAnnotation> AnnotateAccesses(rhi::memcheck::ListKind kind, std::string label,
    std::vector<rhi::memcheck::DeclaredUse> accesses) {
    if (!rhi::memcheck::Active()) return {};
    auto annotation = std::make_shared<rhi::memcheck::ListAnnotation>();
    annotation->kind = kind;
    annotation->label = std::move(label);
    annotation->accesses = std::move(accesses);
    return annotation;
}

} // namespace org::memcheck
