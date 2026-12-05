// Module bindings (ModuleBindings.h) on a WARP device: a module's own resource names, anchors and epochs mapped to a host's.
//
// A "host" extension registers the host's buffers by name and may contribute passes. A "module" extension names only its
// logical resources and is registered with bindings. The scenarios:
// - identity: a module without bindings that names host resources works as before;
// - mapped: logical names in pass declarations, in the extension's RequestResourcePtr, in the pass's registry view and in
//   its redeclarations resolve to the host resources, and the graph notes the host name as looked up;
// - two instances of one module with different bindings;
// - anchors remapped to host passes, and dropped with "";
// - a symbolic epoch;
// - a required import that does not resolve, with a precise error;
// - an optional import that is unbound, so the module skips its pass;
// - strict bindings, which refuse a host name the module names directly and let its own names through;
// - manifest validation and a shape check;
// - shader slot aliases: a pass's named slot answers to the bound logical or host name as well.

#include "OpenRenderGraph/GraphHost.h"
#include "OpenRenderGraph/Runtime.h"
#include "Render/RenderGraph/ModuleBindings.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Render/PassBuilders.h"
#include "Render/Runtime/ScopedActiveGraphServices.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "Interfaces/IDynamicDeclaredResources.h"
#include "Resources/Buffers/Buffer.h"
#include "TestSupport.h"
#include "TestTaskService.h"

#include <rhi.h>
#include <rhi_interop_dx12.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t kCount = 64;
constexpr uint64_t kBytes = kCount * sizeof(uint32_t);

bool Write(org::Buffer& buffer, uint32_t value) {
	void* mapped = nullptr;
	buffer.GetAPIResource().Map(&mapped, 0, kBytes);
	if (!mapped) return false;
	auto* words = static_cast<uint32_t*>(mapped);
	for (uint32_t i = 0; i < kCount; ++i) words[i] = value;
	buffer.GetAPIResource().Unmap(0, kBytes);
	return true;
}

// The value every element holds, or 0 when they differ.
uint32_t Read(org::Buffer& buffer) {
	void* mapped = nullptr;
	buffer.GetAPIResource().Map(&mapped, 0, kBytes);
	if (!mapped) return 0;
	const auto* words = static_cast<const uint32_t*>(mapped);
	uint32_t value = words[0];
	for (uint32_t i = 1; i < kCount; ++i) if (words[i] != value) value = 0;
	buffer.GetAPIResource().Unmap(0, 0);
	return value;
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

struct CopyBindings { org::ResourceBindingToken source, destination; };

// Copies the buffer named `source` into the one named `destination`. A module's pass names its logical resources.
class NamedCopyPass final : public org::TypedRenderGraphPass<NamedCopyPass, org::EmptyPassFrameData, CopyBindings>,
	public org::IDynamicDeclaredResources {
public:
	NamedCopyPass(std::string source, std::string destination, bool redeclare = false)
		: m_source(std::move(source)), m_destination(std::move(destination)), m_redeclare(redeclare) {}
	CopyBindings Declare(org::PassBuilder& builder) {
		builder.PreferQueue(org::QueueKind::Graphics);
		++declarations;
		return {builder.CopySource(org::ResourceIdentifier{ m_source }), builder.CopyDestination(org::ResourceIdentifier{ m_destination })};
	}
	// Setup: the pass looks its source up through its registry view, by the name it declared.
	void Initialize() {
		setupSource = m_resourceRegistryView ? m_resourceRegistryView->RequestShared(org::ResourceIdentifier{ m_source }) : nullptr;
	}
	static void Record(const CopyBindings& bindings, org::PassRecordContext& recording) {
		recording.Commands().CopyBufferRegion(recording.Resolve(bindings.destination).GetHandle(), 0,
			recording.Resolve(bindings.source).GetHandle(), 0, kBytes);
	}
	// A redeclaring pass declares again every frame, outside the extension's build.
	bool DeclaredResourcesChanged() const override { return m_redeclare; }

	int declarations = 0;
	std::shared_ptr<org::Resource> setupSource;

private:
	std::string m_source, m_destination;
	bool m_redeclare = false;
};

using Named = std::vector<std::pair<std::string, std::shared_ptr<org::Resource>>>;

// The host: registers its resources by name, then contributes its passes.
struct HostState {
	Named resources;
	std::vector<org::ExternalPassDesc> passes;
};

class HostExtension final : public org::IRenderGraphExtension {
public:
	explicit HostExtension(std::shared_ptr<HostState> state) : m_state(std::move(state)) {}
	void PrepareForBuild(org::RenderGraph& graph) override {
		for (const auto& [name, resource] : m_state->resources) graph.RegisterResource(name, resource);
	}
	void GatherStructuralPasses(org::RenderGraph&, std::vector<org::ExternalPassDesc>& out) override {
		for (const auto& pass : m_state->passes) out.push_back(pass);
	}
private:
	std::shared_ptr<HostState> m_state;
};

// A module: registers resources it owns under its own names, may look one up, and contributes its passes. With an
// optional import, its passes are contributed only when the import is bound.
struct ModuleState {
	std::optional<org::ModuleManifest> manifest;
	Named owned;
	std::vector<org::ExternalPassDesc> passes;
	std::string lookup;          // looked up with RequestResourcePtr in GatherStructuralPasses
	std::string optionalImport;  // the passes need it
	// What the module saw.
	std::shared_ptr<org::Resource> lookedUp;
	std::optional<bool> optionalBound;
};

class ModuleExtension final : public org::IRenderGraphExtension {
public:
	explicit ModuleExtension(std::shared_ptr<ModuleState> state) : m_state(std::move(state)) {}
	const org::ModuleManifest* GetManifest() const override { return m_state->manifest ? &*m_state->manifest : nullptr; }
	void PrepareForBuild(org::RenderGraph& graph) override {
		for (const auto& [name, resource] : m_state->owned) graph.RegisterResource(name, resource);
	}
	void GatherStructuralPasses(org::RenderGraph& graph, std::vector<org::ExternalPassDesc>& out) override {
		if (!m_state->lookup.empty()) m_state->lookedUp = graph.RequestResourcePtr(org::ResourceIdentifier{ m_state->lookup }, true);
		if (!m_state->optionalImport.empty()) {
			m_state->optionalBound = graph.IsModuleImportBound(*this, m_state->optionalImport);
			if (!*m_state->optionalBound) return;
		}
		for (const auto& pass : m_state->passes) out.push_back(pass);
	}
private:
	std::shared_ptr<ModuleState> m_state;
};

std::shared_ptr<org::Buffer> MakeBuffer(rhi::HeapType heap, const char* name) {
	auto buffer = org::Buffer::CreateShared(heap, kBytes);
	buffer->SetName(name);
	return buffer;
}

}
namespace org {
struct RenderGraphTestAccess {
	static void CompileStructural(RenderGraph& graph) { graph.CompileStructural(); }
	static void AddShaderSlotAliases(RenderGraph& graph, const ModuleBindings& bindings) { graph.AddShaderSlotAliases(bindings); }
};
}
namespace {

// Builds a graph's structure from its extensions, as GraphInstance::Create does, without Setup. Returns the error, empty
// when the build succeeded.
std::string BuildStructure(org::RenderGraph& graph) {
	graph.UseRuntimeServices();
	org::runtime::ScopedActiveGraphServices services(graph.GetUploadService(), graph.GetDescriptorService());
	try {
		graph.PrepareExtensionsForBuild();
		org::RenderGraphTestAccess::CompileStructural(graph);
		graph.FinishExtensionsBuild();
	} catch (const std::exception& error) {
		graph.FinishExtensionsBuild();
		return error.what();
	}
	return {};
}

org::ExternalPassDesc CopyDesc(std::string name, std::shared_ptr<NamedCopyPass> pass) {
	return org::ExternalPassDesc::Render(std::move(name), std::move(pass));
}

int TestLogicalNames() {
	CHECK(org::IsValidModuleLogicalName("HairIn::Camera"));
	CHECK(org::IsValidModuleLogicalName("Hair"));
	CHECK(!org::IsValidModuleLogicalName(""));
	CHECK(!org::IsValidModuleLogicalName("HairIn.Camera"));
	CHECK(!org::IsValidModuleLogicalName("::HairIn"));
	CHECK(!org::IsValidModuleLogicalName("HairIn::"));
	CHECK(!org::IsValidModuleLogicalName("HairIn::::Camera"));
	CHECK(!org::IsValidModuleLogicalName("HairIn:Camera"));
	org::ModuleManifest manifest;
	manifest.module = "Hair";
	manifest.imports.push_back({ .logical = "HairIn::Camera" });
	org::ValidateModuleManifest(manifest);
	manifest.imports.push_back({ .logical = "HairIn.Depth" });
	bool rejected = false;
	try { org::ValidateModuleManifest(manifest); } catch (const std::invalid_argument& error) { rejected = Contains(error.what(), "HairIn.Depth"); }
	CHECK(rejected);
	return 0;
}

// Without bindings, and with logical names mapped to the host's: the copy lands in the host's buffer either way.
int TestIdentityAndMapped(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
	for (const bool mapped : { false, true }) {
		auto source = MakeBuffer(rhi::HeapType::Upload, "host.source");
		auto destination = MakeBuffer(rhi::HeapType::Readback, "host.destination");
		auto host = std::make_shared<HostState>();
		host->resources = { { "Host::Source", source }, { "Host::Destination", destination } };
		auto module = std::make_shared<ModuleState>();
		auto pass = mapped ? std::make_shared<NamedCopyPass>("ModIn::Source", "ModOut::Destination", true)
			: std::make_shared<NamedCopyPass>("Host::Source", "Host::Destination");
		module->passes.push_back(CopyDesc("Mod::Copy", pass));
		module->lookup = mapped ? "ModIn::Source" : "Host::Source";
		org::ModuleBindings bindings;
		if (mapped) bindings.resources = { { "ModIn::Source", "Host::Source" }, { "ModOut::Destination", "Host::Destination" } };
		{
			org::GraphHost graphHost({ .runtime = runtime });
			graphHost.AddExtension("test.host", [host] { return std::make_unique<HostExtension>(host); });
			graphHost.AddExtension("test.module", [module] { return std::make_unique<ModuleExtension>(module); }, {}, bindings);
			uint32_t value = mapped ? 0x2000u : 0x1000u;
			for (int frame = 0; frame < 4; ++frame) {
				++value;
				CHECK(Write(*source, value));
				graphHost.ExecuteFrame(nullptr, [](org::RenderGraph&) {});
				CHECK(device.WaitIdle() == rhi::Result::Ok);
				CHECK(Read(*destination) == value);
			}
			// The extension's own lookup, and the pass's registry view in Setup, both resolve to the host's buffer.
			CHECK(module->lookedUp == source);
			CHECK(pass->setupSource == source);
			// The graph notes the host name, so a host's rebuild by name still finds the graph.
			auto* graph = graphHost.Graph();
			CHECK(graph && graph->LookedUp(org::ResourceIdentifier{ "Host::Source" }));
			if (mapped) {
				CHECK(!graph->LookedUp(org::ResourceIdentifier{ "ModIn::Source" }));
				// Redeclared every frame under the bindings it was first declared with.
				CHECK(pass->declarations > 2);
			}
		}
		CHECK(device.WaitIdle() == rhi::Result::Ok);
	}
	return 0;
}

// One module class, two instances, each bound to other host buffers.
int TestTwoInstances(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
	auto sourceA = MakeBuffer(rhi::HeapType::Upload, "host.source-a");
	auto sourceB = MakeBuffer(rhi::HeapType::Upload, "host.source-b");
	auto destinationA = MakeBuffer(rhi::HeapType::Readback, "host.destination-a");
	auto destinationB = MakeBuffer(rhi::HeapType::Readback, "host.destination-b");
	auto host = std::make_shared<HostState>();
	host->resources = { { "Host::SourceA", sourceA }, { "Host::SourceB", sourceB },
		{ "Host::DestinationA", destinationA }, { "Host::DestinationB", destinationB } };
	const auto makeModule = [](const char* passName) {
		auto module = std::make_shared<ModuleState>();
		module->passes.push_back(CopyDesc(passName, std::make_shared<NamedCopyPass>("ModIn::Source", "ModOut::Destination")));
		return module;
	};
	auto moduleA = makeModule("ModA::Copy");
	auto moduleB = makeModule("ModB::Copy");
	org::ModuleBindings bindingsA, bindingsB;
	bindingsA.resources = { { "ModIn::Source", "Host::SourceA" }, { "ModOut::Destination", "Host::DestinationA" } };
	bindingsB.resources = { { "ModIn::Source", "Host::SourceB" }, { "ModOut::Destination", "Host::DestinationB" } };
	{
		org::GraphHost graphHost({ .runtime = runtime });
		graphHost.AddExtension("test.host", [host] { return std::make_unique<HostExtension>(host); });
		graphHost.AddExtension("test.module.a", [moduleA] { return std::make_unique<ModuleExtension>(moduleA); }, {}, bindingsA);
		graphHost.AddExtension("test.module.b", [moduleB] { return std::make_unique<ModuleExtension>(moduleB); }, {}, bindingsB);
		for (uint32_t frame = 0; frame < 3; ++frame) {
			CHECK(Write(*sourceA, 0xA000u + frame));
			CHECK(Write(*sourceB, 0xB000u + frame));
			graphHost.ExecuteFrame(nullptr, [](org::RenderGraph&) {});
			CHECK(device.WaitIdle() == rhi::Result::Ok);
			CHECK(Read(*destinationA) == 0xA000u + frame);
			CHECK(Read(*destinationB) == 0xB000u + frame);
		}
	}
	CHECK(device.WaitIdle() == rhi::Result::Ok);
	return 0;
}

// The host fills its target with A, then reads it back. The module writes B into the target between the two, through
// symbolic anchors. Bound to the host's passes, the readback sees B. Bound to "", the constraints are dropped: the module's
// pass has none left and runs first, so the host's fill wins and the readback sees A.
int TestAnchors(rhi::Device device, const std::shared_ptr<org::Runtime>& runtime) {
	constexpr uint32_t kA = 0x0A0A0A0Au, kB = 0x0B0B0B0Bu;
	for (const bool bound : { true, false }) {
		auto constantA = MakeBuffer(rhi::HeapType::Upload, "host.constant-a");
		auto constantB = MakeBuffer(rhi::HeapType::Upload, "host.constant-b");
		auto target = MakeBuffer(rhi::HeapType::DeviceLocal, "host.target");
		auto readback = MakeBuffer(rhi::HeapType::Readback, "host.readback");
		CHECK(Write(*constantA, kA));
		CHECK(Write(*constantB, kB));
		auto host = std::make_shared<HostState>();
		host->resources = { { "Host::ConstantA", constantA }, { "Host::ConstantB", constantB }, { "Host::Target", target },
			{ "Host::Readback", readback } };
		host->passes.push_back(CopyDesc("Host::Fill", std::make_shared<NamedCopyPass>("Host::ConstantA", "Host::Target")));
		host->passes.push_back(CopyDesc("Host::Read", std::make_shared<NamedCopyPass>("Host::Target", "Host::Readback"))
			.At(org::ExternalInsertPoint::After("Host::Fill")));
		auto module = std::make_shared<ModuleState>();
		module->passes.push_back(CopyDesc("Mod::Write", std::make_shared<NamedCopyPass>("ModIn::Value", "ModOut::Target"))
			.At(org::ExternalInsertPoint::Between("mod.after-fill", "mod.before-read")));
		org::ModuleBindings bindings;
		bindings.resources = { { "ModIn::Value", "Host::ConstantB" }, { "ModOut::Target", "Host::Target" } };
		bindings.anchors = bound
			? std::unordered_map<std::string, std::string>{ { "mod.after-fill", "Host::Fill" }, { "mod.before-read", "Host::Read" } }
			: std::unordered_map<std::string, std::string>{ { "mod.after-fill", "" }, { "mod.before-read", "" } };
		{
			org::GraphHost graphHost({ .runtime = runtime });
			graphHost.AddExtension("test.host", [host] { return std::make_unique<HostExtension>(host); });
			graphHost.AddExtension("test.module", [module] { return std::make_unique<ModuleExtension>(module); }, {}, bindings);
			for (int frame = 0; frame < 2; ++frame) {
				graphHost.ExecuteFrame(nullptr, [](org::RenderGraph&) {});
				CHECK(device.WaitIdle() == rhi::Result::Ok);
			}
			CHECK(Read(*readback) == (bound ? kB : kA));
		}
		CHECK(device.WaitIdle() == rhi::Result::Ok);
	}
	return 0;
}

// The scenarios below build only the structure of one graph, and look at the passes it took or the error it threw.
struct Structure {
	std::shared_ptr<HostState> host = std::make_shared<HostState>();
	std::shared_ptr<ModuleState> module = std::make_shared<ModuleState>();
	std::shared_ptr<org::Buffer> source = MakeBuffer(rhi::HeapType::Upload, "host.source");
	std::shared_ptr<org::Buffer> destination = MakeBuffer(rhi::HeapType::Readback, "host.destination");
	Structure() {
		host->resources = { { "Host::Source", source }, { "Host::Destination", destination } };
	}
	// Builds a graph of the host and the module; returns the build's error, empty on success. `graph` stays for inspection.
	std::string Build(const std::shared_ptr<org::Runtime>& runtime, org::ModuleBindings bindings, uint32_t epochFilter = UINT32_MAX) {
		graph = std::make_unique<org::RenderGraph>(runtime);
		graph->SetPassEpochFilter(epochFilter);
		graph->RegisterExtension(std::make_unique<HostExtension>(host), "test.host");
		graph->RegisterExtension(std::make_unique<ModuleExtension>(module), "test.module", std::move(bindings));
		return BuildStructure(*graph);
	}
	std::unique_ptr<org::RenderGraph> graph;
};

org::ModuleBindings MappedBindings() {
	org::ModuleBindings bindings;
	bindings.resources = { { "ModIn::Source", "Host::Source" }, { "ModOut::Destination", "Host::Destination" } };
	return bindings;
}

int TestSymbolicEpoch(const std::shared_ptr<org::Runtime>& runtime) {
	const auto build = [&](std::optional<uint32_t> epoch, bool strict, std::string& error) {
		Structure structure;
		structure.module->passes.push_back(CopyDesc("Mod::Simulate", std::make_shared<NamedCopyPass>("ModIn::Source", "ModOut::Destination"))
			.SymbolicEpoch("mod.simulate"));
		auto bindings = MappedBindings();
		if (epoch) bindings.epochs = { { "mod.simulate", *epoch } };
		bindings.strict = strict;
		bindings.ownedPrefix = "Mod::";
		error = structure.Build(runtime, std::move(bindings), 2);
		return error.empty() && structure.graph->GetRenderPassByName("Mod::Simulate") != nullptr;
	};
	std::string error;
	// Bound to the graph's epoch: taken. Bound to another: filtered out.
	CHECK(build(2u, false, error));
	CHECK(!build(3u, false, error) && error.empty());
	// Unbound in strict bindings: an error naming the epoch.
	CHECK(!build(std::nullopt, true, error));
	CHECK(Contains(error, "symbolic epoch 'mod.simulate'") && Contains(error, "Mod::Simulate"));
	return 0;
}

int TestRequiredImportMissing(const std::shared_ptr<org::Runtime>& runtime) {
	Structure structure;
	structure.module->manifest = org::ModuleManifest{ .module = "Mod", .imports = { { .logical = "ModIn::Source" }, { .logical = "ModIn::Missing" } } };
	structure.module->passes.push_back(CopyDesc("Mod::Copy", std::make_shared<NamedCopyPass>("ModIn::Source", "ModOut::Destination")));
	auto bindings = MappedBindings();
	bindings.resources.emplace("ModIn::Missing", "Host::Missing");
	const auto error = structure.Build(runtime, std::move(bindings));
	CHECK(Contains(error, "Module 'Mod'"));
	CHECK(Contains(error, "'ModIn::Missing'"));
	CHECK(Contains(error, "'Host::Missing'"));
	CHECK(Contains(error, "pass 'Mod::Copy'"));
	return 0;
}

int TestOptionalImport(const std::shared_ptr<org::Runtime>& runtime) {
	for (const bool registered : { false, true }) {
		Structure structure;
		if (registered) structure.host->resources.emplace_back("Host::Extra", MakeBuffer(rhi::HeapType::Upload, "host.extra"));
		structure.module->manifest = org::ModuleManifest{ .module = "Mod",
			.imports = { { .logical = "ModIn::Source" }, { .logical = "ModIn::Extra", .required = false } } };
		structure.module->optionalImport = "ModIn::Extra";
		structure.module->passes.push_back(CopyDesc("Mod::Extra", std::make_shared<NamedCopyPass>("ModIn::Extra", "ModOut::Destination")));
		auto bindings = MappedBindings();
		bindings.resources.emplace("ModIn::Extra", "Host::Extra");
		const auto error = structure.Build(runtime, std::move(bindings));
		CHECK(error.empty());
		CHECK(structure.module->optionalBound == registered);
		CHECK((structure.graph->GetRenderPassByName("Mod::Extra") != nullptr) == registered);
	}
	// Not mapped, and not a name the graph has: unbound too.
	Structure structure;
	structure.module->optionalImport = "ModIn::Unmapped";
	const auto error = structure.Build(runtime, MappedBindings());
	CHECK(error.empty() && structure.module->optionalBound == false);
	return 0;
}

int TestStrict(const std::shared_ptr<org::Runtime>& runtime) {
	{
		// The module names a host resource directly: refused.
		Structure structure;
		structure.module->passes.push_back(CopyDesc("Mod::Copy", std::make_shared<NamedCopyPass>("Host::Source", "ModOut::Destination")));
		auto bindings = MappedBindings();
		bindings.strict = true;
		bindings.ownedPrefix = "Mod::";
		const auto error = structure.Build(runtime, std::move(bindings));
		CHECK(Contains(error, "strict bindings do not map resource 'Host::Source'"));
	}
	{
		// Mapped names and the module's own ("Mod::") pass. The module registers its scratch buffer under its own name.
		Structure structure;
		structure.module->owned = { { "Mod::Scratch", MakeBuffer(rhi::HeapType::Readback, "module.scratch") } };
		structure.module->passes.push_back(CopyDesc("Mod::Copy", std::make_shared<NamedCopyPass>("ModIn::Source", "Mod::Scratch")));
		auto bindings = MappedBindings();
		bindings.strict = true;
		bindings.ownedPrefix = "Mod::";
		const auto error = structure.Build(runtime, std::move(bindings));
		CHECK(error.empty());
		CHECK(structure.graph->GetRenderPassByName("Mod::Copy") != nullptr);
	}
	return 0;
}

// Declares one buffer by name as a shader resource and keeps the use layout, to inspect its named shader slots.
struct SlotBindings { org::ResourceBindingToken resource; };
class NamedReadPass final : public org::TypedRenderGraphPass<NamedReadPass, org::EmptyPassFrameData, SlotBindings> {
public:
	explicit NamedReadPass(std::string name) : m_name(std::move(name)) {}
	SlotBindings Declare(org::PassBuilder& builder) {
		auto use = builder.ShaderResource(org::ResourceIdentifier{ m_name });
		layout = builder.ResourceUses();
		return { use.Resource() };
	}
	static void Record(const SlotBindings&, org::PassRecordContext&) {}
	bool Names(const char* name) const { return layout && layout->FindNamedView(org::ResourceIdentifier{ name }.hash) != nullptr; }
	std::shared_ptr<const org::ResourceUseLayout> layout;
private:
	std::string m_name;
};

// A module pass that declares a logical name also answers to the host name it is bound to (host-written shader text in a
// module pass), and a host pass that declares a host name also answers to the logical names bound to it (a host shader
// that includes module headers). Unbound names get no alias.
int TestShaderSlotAliases(const std::shared_ptr<org::Runtime>& runtime) {
	Structure structure;
	auto hostRead = std::make_shared<NamedReadPass>("Host::Source");
	auto hostUnbound = std::make_shared<NamedReadPass>("Host::Destination");
	auto moduleRead = std::make_shared<NamedReadPass>("ModIn::Source");
	structure.host->passes.push_back(org::ExternalPassDesc::Render("Host::Read", hostRead));
	structure.host->passes.push_back(org::ExternalPassDesc::Render("Host::ReadUnbound", hostUnbound));
	structure.module->passes.push_back(org::ExternalPassDesc::Render("Mod::Read", moduleRead));
	org::ModuleBindings bindings;
	bindings.resources = { { "ModIn::Source", "Host::Source" } };
	CHECK(structure.Build(runtime, std::move(bindings)).empty());
	CHECK(hostRead->Names("Host::Source") && hostRead->Names("ModIn::Source"));
	CHECK(moduleRead->Names("ModIn::Source") && moduleRead->Names("Host::Source"));
	CHECK(hostUnbound->Names("Host::Destination") && !hostUnbound->Names("ModOut::Destination"));

	// A graph the module is not made into (GraphHost passes every extension's bindings to every graph it builds): a host pass
	// still answers to the logical name.
	auto host = std::make_shared<HostState>();
	host->resources = { { "Host::Source", MakeBuffer(rhi::HeapType::Upload, "host.source") } };
	auto otherRead = std::make_shared<NamedReadPass>("Host::Source");
	host->passes.push_back(org::ExternalPassDesc::Render("Host::Read", otherRead));
	org::RenderGraph graph(runtime);
	graph.RegisterExtension(std::make_unique<HostExtension>(host), "test.host");
	org::ModuleBindings other;
	other.resources = { { "ModIn::Source", "Host::Source" } };
	org::RenderGraphTestAccess::AddShaderSlotAliases(graph, other);
	CHECK(BuildStructure(graph).empty());
	CHECK(otherRead->Names("Host::Source") && otherRead->Names("ModIn::Source"));
	return 0;
}

int TestShapeAndManifest(const std::shared_ptr<org::Runtime>& runtime) {
	{
		// A texture import bound to a buffer.
		Structure structure;
		structure.module->manifest = org::ModuleManifest{ .module = "Mod",
			.imports = { { .logical = "ModIn::Source", .kind = org::ResourceKind::Texture } } };
		structure.module->passes.push_back(CopyDesc("Mod::Copy", std::make_shared<NamedCopyPass>("ModIn::Source", "ModOut::Destination")));
		const auto error = structure.Build(runtime, MappedBindings());
		CHECK(Contains(error, "expects a texture") && Contains(error, "'Host::Source'"));
	}
	{
		// A dotted logical name: refused when the extension is registered.
		Structure structure;
		structure.module->manifest = org::ModuleManifest{ .module = "Mod", .imports = { { .logical = "ModIn.Source" } } };
		org::RenderGraph graph(runtime);
		bool rejected = false;
		try { graph.RegisterExtension(std::make_unique<ModuleExtension>(structure.module), "test.module"); }
		catch (const std::invalid_argument&) { rejected = true; }
		CHECK(rejected);
	}
	return 0;
}
} // namespace

int main() {
	if (const int line = TestLogicalNames()) return line;
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	CHECK(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))));
	CHECK(SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))));
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	rhi::DevicePtr device;
	CHECK(!rhi::Failed(rhi::CreateD3D12Device(create, device)) && device);
	auto runtime = org::Runtime::Create({ .device = device.Get(), .backend = rhi::Backend::D3D12, .tasks = std::make_shared<org::test::TestTaskService>(2) });
	if (const int line = TestIdentityAndMapped(device.Get(), runtime)) return line;
	if (const int line = TestTwoInstances(device.Get(), runtime)) return line;
	if (const int line = TestAnchors(device.Get(), runtime)) return line;
	if (const int line = TestSymbolicEpoch(runtime)) return line;
	if (const int line = TestRequiredImportMissing(runtime)) return line;
	if (const int line = TestOptionalImport(runtime)) return line;
	if (const int line = TestStrict(runtime)) return line;
	if (const int line = TestShapeAndManifest(runtime)) return line;
	if (const int line = TestShaderSlotAliases(runtime)) return line;
	CHECK(device.Get().WaitIdle() == rhi::Result::Ok);
	runtime.reset();
	std::puts("PASS: ModuleBindingsTests");
	return 0;
}
