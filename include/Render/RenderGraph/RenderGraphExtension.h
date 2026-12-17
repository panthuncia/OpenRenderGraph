#pragma once

// What a graph extension (RenderGraph::RegisterExtension) and the passes it contributes are described with. Kept apart from
// RenderGraph.h so that extension headers need only a forward declaration of the graph.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "Render/QueueKind.h"

namespace org {

class RenderGraph;
class RenderGraphPass;
class RenderPass;
class ResourceRegistry;
struct ModuleManifest;
class ModuleBindingScope;
class IResourceProvider;

enum class ExternalInsertKind : uint8_t { Begin, End, Before, After };

struct ExternalInsertPoint {
	int priority = 0;

	// default: preserve extension-local emission order
	bool keepExtensionOrder = true;

	// Anchor keys are pass names. For an extension with module bindings they may be symbolic anchors, which the graph
	// resolves through the bindings (ModuleBindings::anchors) when it orders the passes.
	std::vector<std::string> after;   // anchor keys that must precede this pass
	std::vector<std::string> before;  // anchor keys that must follow this pass
	// Anchor keys that order this pass only when the graph has them. A missing required anchor is logged as a warning. A
	// missing optional one is skipped without a message. Use these for passes that only some builds have, such as a host's
	// optional reflections.
	std::vector<std::string> afterIfPresent;
	std::vector<std::string> beforeIfPresent;

	static ExternalInsertPoint Begin(int prio = 0) { ExternalInsertPoint p; p.priority = prio; p.before.push_back("__rg_begin__"); return p; }
	static ExternalInsertPoint End(int prio = 0) { ExternalInsertPoint p; p.priority = prio; p.after.push_back("__rg_end__");   return p; }

	static ExternalInsertPoint After(std::string a, int prio = 0) { ExternalInsertPoint p; p.priority = prio; p.after.push_back(std::move(a)); return p; }
	static ExternalInsertPoint Before(std::string a, int prio = 0) { ExternalInsertPoint p; p.priority = prio; p.before.push_back(std::move(a)); return p; }

	static ExternalInsertPoint Between(std::string a, std::string b, int prio = 0) {
		ExternalInsertPoint p; p.priority = prio;
		p.after.push_back(std::move(a));
		p.before.push_back(std::move(b));
		return p;
	}

	ExternalInsertPoint& AlsoAfter(std::string a) { after.push_back(std::move(a)); return *this; }
	ExternalInsertPoint& AlsoBefore(std::string a) { before.push_back(std::move(a)); return *this; }
	ExternalInsertPoint& AlsoAfterIfPresent(std::string a) { afterIfPresent.push_back(std::move(a)); return *this; }
	ExternalInsertPoint& AlsoBeforeIfPresent(std::string a) { beforeIfPresent.push_back(std::move(a)); return *this; }
};

// Every pass is a RenderPass; its queue is declaration data (ExternalPassDesc::preferredQueueKind, PassBuilder::PreferQueue).
enum class PassType {
	Unknown,
	Render
};

struct ExternalPassDesc {
	PassType type = PassType::Unknown;
	std::string name;
	std::string techniquePath;
	std::optional<ExternalInsertPoint> where;
	std::shared_ptr<RenderPass> pass;
	std::optional<QueueKind> preferredQueueKind;
	std::optional<QueueAssignmentPolicy> queueAssignmentPolicy;
	// A queue the extension made (RenderGraph::CreateQueue in Initialize, of the pass's queue kind): the pass runs only there,
	// also when that queue is ManualOnly. Work on other queues waits for it through the graph's cross-queue waits as usual.
	// Empty, or no such queue: by kind and policy as above.
	std::string queueName;

	bool isGeometryPass = false; // Optional: opts pass into statistics tracking for rasterization
	bool collectStatistics = true;
	// Persistent execution: the host epoch the pass runs in. persistent::AllEpochs
	// means every epoch. See SetPersistentEpochOrder.
	uint32_t epoch = UINT32_MAX;
	// A symbolic epoch, resolved through the extension's module bindings (ModuleBindings::epochs) before the graph filters
	// passes by epoch. When set and bound, it replaces `epoch`. Unbound, strict bindings fail the build. Otherwise `epoch`
	// stays as it is and the graph logs a warning. Empty: none.
	std::string symbolicEpoch;
	// The module binding scope the pass's names translate through, when it is not the gathering extension's: a host that
	// gathers a module's passes through a wrapper or forwards them to another graph keeps them in the module's scope. The
	// pass's symbolic epoch and anchors resolve through it too. Null: the gathering extension's scope.
	std::shared_ptr<const ModuleBindingScope> bindingScope;
	// Persistent execution only. The pass is recorded when the epoch executes, not ahead with the other passes:
	// - of an external epoch (SetExternalPersistentEpochs): in ExternalEpochExecution::Execute, on the host's thread, into the
	//   host's command buffer. It must run on the graphics queue.
	// - of any other epoch, when the graph records such passes inline (RenderGraph::Impl::SetInlineAtExecution): when the execution
	//   submits its batch, on the submitting thread (a ticket's: after the run's commit), into a primary list of the graph's,
	//   submitted in the batch's place.
	// Its batch holds only passes recorded at execution. Its barriers come from admission and are recorded around it. Use it for
	// work that is only known at that point, such as a CPU cull's draws. A typed pass recorded so may also skip a run whose work
	// it knows then to be empty (TypedRenderGraphPass's SkipsAtExecution). An extension should ask
	// RenderGraph::PassEpochRecordsAtExecution before it sets this: otherwise the graph refuses the pass.
	bool recordAtExecution = false;
	// Persistent execution only. The pass may skip its writes in some runs. A region graph's merged anchors are gated at run
	// time, for example, and one may draw nothing. So a resource this pass writes first is not known to be written in every
	// run. The alias planners then keep it out of shared memory, unless a pass without this flag writes it first.
	bool mayNotWrite = false;
	// The pass keeps its place among the passes that keep theirs (RenderPassBuilder::KeepOrder).
	bool keepOrder = false;

	static ExternalPassDesc Render(std::string name, std::shared_ptr<RenderPass> renderPass) {
		ExternalPassDesc desc{};
		desc.type = PassType::Render;
		desc.name = std::move(name);
		desc.pass = std::move(renderPass);
		return desc;
	}

	// The same pass on the compute or copy queue: queue semantics are declaration data, not inheritance.
	static ExternalPassDesc Compute(std::string name, std::shared_ptr<RenderPass> computePass) {
		ExternalPassDesc desc = Render(std::move(name), std::move(computePass));
		desc.preferredQueueKind = QueueKind::Compute;
		return desc;
	}

	static ExternalPassDesc Copy(std::string name, std::shared_ptr<RenderPass> copyPass) {
		ExternalPassDesc desc = Render(std::move(name), std::move(copyPass));
		desc.preferredQueueKind = QueueKind::Copy;
		return desc;
	}

	ExternalPassDesc& At(ExternalInsertPoint insertPoint) & {
		where = std::move(insertPoint);
		return *this;
	}

	ExternalPassDesc At(ExternalInsertPoint insertPoint) && {
		where = std::move(insertPoint);
		return std::move(*this);
	}

	ExternalPassDesc& PreferQueue(QueueKind queueKind) & {
		preferredQueueKind = queueKind;
		queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
		return *this;
	}

	ExternalPassDesc PreferQueue(QueueKind queueKind) && {
		preferredQueueKind = queueKind;
		queueAssignmentPolicy = QueueAssignmentPolicy::ForcePreferred;
		return std::move(*this);
	}

	ExternalPassDesc& OnQueue(std::string name) & {
		queueName = std::move(name);
		return *this;
	}

	ExternalPassDesc OnQueue(std::string name) && {
		queueName = std::move(name);
		return std::move(*this);
	}

	ExternalPassDesc& AutomaticQueueAssignment() & {
		queueAssignmentPolicy = QueueAssignmentPolicy::Automatic;
		return *this;
	}

	ExternalPassDesc AutomaticQueueAssignment() && {
		queueAssignmentPolicy = QueueAssignmentPolicy::Automatic;
		return std::move(*this);
	}

	ExternalPassDesc& RecordAtExecution() & {
		recordAtExecution = true;
		return *this;
	}

	ExternalPassDesc RecordAtExecution() && {
		recordAtExecution = true;
		return std::move(*this);
	}

	ExternalPassDesc& MayNotWrite() & {
		mayNotWrite = true;
		return *this;
	}

	ExternalPassDesc MayNotWrite() && {
		mayNotWrite = true;
		return std::move(*this);
	}

	ExternalPassDesc& KeepOrder() & {
		keepOrder = true;
		return *this;
	}

	ExternalPassDesc KeepOrder() && {
		keepOrder = true;
		return std::move(*this);
	}


	ExternalPassDesc& GeometryPass(bool enabled = true) & {
		isGeometryPass = enabled;
		return *this;
	}

	ExternalPassDesc GeometryPass(bool enabled = true) && {
		isGeometryPass = enabled;
		return std::move(*this);
	}

	ExternalPassDesc& Technique(std::string path) & {
		techniquePath = std::move(path);
		return *this;
	}

	ExternalPassDesc Technique(std::string path) && {
		techniquePath = std::move(path);
		return std::move(*this);
	}

	ExternalPassDesc& CollectStatistics(bool enabled = true) & {
		collectStatistics = enabled;
		return *this;
	}

	ExternalPassDesc CollectStatistics(bool enabled = true) && {
		collectStatistics = enabled;
		return std::move(*this);
	}

	ExternalPassDesc& Epoch(uint32_t value) & {
		epoch = value;
		return *this;
	}

	ExternalPassDesc Epoch(uint32_t value) && {
		epoch = value;
		return std::move(*this);
	}

	ExternalPassDesc& SymbolicEpoch(std::string name) & {
		symbolicEpoch = std::move(name);
		return *this;
	}

	ExternalPassDesc SymbolicEpoch(std::string name) && {
		symbolicEpoch = std::move(name);
		return std::move(*this);
	}
};

struct IRenderGraphExtension {
	virtual ~IRenderGraphExtension() = default;
	// What the extension declares as a module (ModuleBindings.h): its imports, anchors and epochs. The graph reads it once,
	// when the extension is registered, validates it, and checks the imports when the extension's passes are declared.
	// Null: the extension is no module, and nothing is checked.
	virtual const ModuleManifest* GetManifest() const { return nullptr; }
	// The provider of the module's exports, which the graph registers after PrepareForBuild. Null: the extension itself, if
	// it is an IResourceProvider. A host's wrapper around a module's extension forwards it.
	virtual IResourceProvider* GetExportProvider() { return nullptr; }
	virtual void PrepareForBuild(RenderGraph& rg) { (void)rg; }
	// Called on the building thread when the build that PrepareForBuild began has ended, built or failed. State an extension
	// keeps for the build's thread (such as a snapshot its lookups read) ends here.
	virtual void FinishBuild(RenderGraph& rg) { (void)rg; }

	// Called once from RenderGraph::Impl::Setup() after queue registry is populated.
	// Extensions can create queues, allocate upload instances, etc.
	virtual void Initialize(RenderGraph& rg) { (void)rg; }

	// Called before renderer teardown waits on/destroys graph-owned work.
	virtual void Shutdown(RenderGraph& rg) { (void)rg; }

	// lets systems react to registry recreation without RenderGraph including them
	virtual void OnRegistryReset(ResourceRegistry* /*registry*/) {}

	// main hook: inject passes.
	// In a graph of one epoch (rg.PassEpochFilter() is not persistent::AllEpochs) only that epoch's passes and the untagged ones
	// are taken. A host builds one such graph per epoch, so an extension whose passes cost something to make should make only those.
	virtual void GatherStructuralPasses(RenderGraph& rg, std::vector<ExternalPassDesc>& out) = 0;

	// Called after each execution of the graph, on the thread that executed it. Submit GPU work recorded outside the
	// graph here, through rg.GetExternalClient(). It runs after the execution, so it can read what the execution wrote.
	// Not called for tickets (GraphHost's async epochs).
	virtual void AfterExecute(RenderGraph& rg) { (void)rg; }
};

} // namespace org
