#pragma once

// Module bindings connect a reusable module to the graph of a host that does not share its names.
//
// A module is an extension (IRenderGraphExtension) written against names of its own: logical resource names such as
// "HairIn::Camera", symbolic anchors such as "shading.before-lighting-resolve", and symbolic epochs. The host gives each
// extension instance a ModuleBindings table when it registers it (GraphHost::AddExtension, RenderGraph::RegisterExtension).
// The graph then translates the module's names into the host's:
// - Resource lookups and registrations made by the extension or by its passes (declarations, RequestResourcePtr,
//   RegisterResource, resolvers, provider keys) go to the bound host resource.
// - Anchors in a pass's ExternalInsertPoint go to the bound host pass. An anchor bound to "" drops that constraint.
// - A pass's symbolic epoch (ExternalPassDesc::SymbolicEpoch) goes to the bound host epoch.
//
// A name the table does not map passes through unchanged, so an extension without bindings behaves as before. In strict
// bindings, a name that is neither mapped nor under ownedPrefix is an error. That catches a module that names a host
// resource directly.
//
// Shader slot names stay logical. A pass's ResourceDescriptorIndex(name) slots, the names in its declared use layout
// (NameUseViews) and the prefix checks of its ResourceRegistryView all use the module's own names. Only the graph's lookups
// are translated. A declared slot also answers to the other name of a binding (RenderGraph::ShaderSlotAliases): in a module
// pass, to the host name its logical name is bound to; in any pass, to the logical names bound to the host name it declared.
// So host-written shader text (a host's implementation of a module's shader interface) and host shaders that include a
// module's headers bind either way.
//
// Resource ownership. A manifest's exports are the resources the module makes. The graph registers the extension as the
// provider of each export (when the extension is an IResourceProvider), under the export's host name, unless the host supplies
// it (ModuleBindings::supplied). So:
// - a host that binds nothing reads the module's resources by their logical names;
// - a host that binds an export to a name of its own reads the module's resource under that name;
// - a host that supplies an export registers it itself, and the module's provider is not asked for it.
// A build that needs an export nobody registered fails naming the module and the export. An export that someone other than its
// owner registers (the host, for one it does not supply, or the module, for one the host supplies) fails naming both.
//
// Logical names in a manifest are "::"-segmented and contain no dots, for example "HairIn::Camera". ResourceIdentifier splits
// names on "::" only, and prefix checks (ownedPrefix, PipelineBindOptions::absentPrefixes, feature domains) compare
// segments or raw text. A dotted name would be one segment to one check and several words to a reader, so manifests are
// validated against it (ValidateModuleManifest).

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <rhi.h>

#include "Resources/ResourceIdentifier.h"

namespace org {

class RenderGraph;

// The kind of resource a module import expects, for the shape check at build.
enum class ResourceKind : uint8_t { Buffer, Texture };

// How long a module's resource lives, and who changes its size (Module_Resource_Ownership.md, section 2).
// - Frame: sized from the build's inputs (render extent, settings). Only a new graph changes it.
// - Persistent: kept across builds (RenderGraph::KeptState). Its contents change by the module's own passes; it is never resized
//   while graphs run.
// - Published: sized by content, which changes while frames run. New versions are built off the frame thread and published, and
//   each frame binds the version it accepted (ORGModuleServices' IModulePublicationService).
// The fourth class, Imported, is the host's: a module's imports (ModuleImport).
enum class ResourceLifetime : uint8_t { Frame, Persistent, Published };

// One resource a module needs from its host, as its manifest declares it.
struct ModuleImport {
	// The module's own name, "::"-segmented, no dots, for example "HairIn::Camera".
	std::string logical;
	// A required import that does not resolve when the module's passes are declared fails the build. An optional one leaves
	// RenderGraph::IsModuleImportBound false, so the module can skip the passes that need it.
	bool required = true;
	// Shape checks, made at build when set and when the bound resource is registered.
	std::optional<ResourceKind> kind;
	std::optional<rhi::Format> format;
};

// One resource a module makes, as its manifest declares it.
struct ModuleExport {
	// The module's own name, "::"-segmented, no dots, for example "Oit::Accumulation". A binding may map it to a host name.
	std::string logical;
	ResourceKind kind = ResourceKind::Buffer;
	ResourceLifetime lifetime = ResourceLifetime::Frame;
};

// What a module declares about itself. IRenderGraphExtension::GetManifest returns it.
struct ModuleManifest {
	std::string module;                       // for example "Hair"
	std::vector<ModuleImport> imports;
	std::vector<ModuleExport> exports;        // the resources the module makes
	std::vector<std::string> anchorsUsed;     // symbolic anchors the module places passes against
	std::vector<std::string> anchorsExported; // symbolic anchors the module defines (pass names it guarantees)
	std::vector<std::string> epochsUsed;
};

// What a host supplies for one extension instance.
struct ModuleBindings {
	std::unordered_map<std::string, std::string> resources; // logical name -> host resource name ("" = bound to nothing)
	std::unordered_map<std::string, std::string> anchors;   // symbolic anchor -> host pass name ("" = no such point; the constraint is dropped)
	std::unordered_map<std::string, uint32_t> epochs;       // symbolic epoch -> host epoch index
	bool strict = false;     // true: a name absent from the maps is an error, unless the module owns it
	std::string ownedPrefix; // in strict mode, names starting with this (for example "Hair::") are module-owned and pass through
	// Exports, by logical name, that the host registers itself (under the bound name). The module's provider is not asked for
	// them. Each must be an export of the module's manifest.
	std::unordered_set<std::string> supplied;

	bool Empty() const noexcept { return resources.empty() && anchors.empty() && epochs.empty() && !strict && supplied.empty(); }
};

// Whether name is a valid logical name for a manifest: not empty, "::"-segmented with no empty segment, and no dots.
bool IsValidModuleLogicalName(std::string_view name) noexcept;
// Throws std::invalid_argument, naming the module and the name, when an import's or an export's logical name is not valid, is
// listed twice, or is both imported and exported.
void ValidateModuleManifest(const ModuleManifest& manifest);
// Throws std::invalid_argument, naming the module, when bindings supply a name that is not one of the manifest's exports. Without
// a manifest, any supplied name is an error.
void ValidateSuppliedExports(const ModuleManifest* manifest, const ModuleBindings& bindings, std::string_view extensionId);

// One extension instance's bindings and manifest, as the graph applies them. The graph makes one per extension that has
// bindings or a manifest. The passes of that extension keep a shared pointer to it (PassParameters::moduleBindings), so
// their later redeclarations and their registry views translate the same way.
class ModuleBindingScope {
public:
	ModuleBindingScope(std::string extensionId, ModuleBindings bindings, std::optional<ModuleManifest> manifest);

	const std::string& ExtensionId() const noexcept { return m_extensionId; }
	const ModuleBindings& Bindings() const noexcept { return m_bindings; }
	const ModuleManifest* Manifest() const noexcept { return m_manifest ? &*m_manifest : nullptr; }
	// The manifest's module name, or the extension id without a manifest. For messages.
	const std::string& ModuleName() const noexcept { return m_manifest && !m_manifest->module.empty() ? m_manifest->module : m_extensionId; }
	// Whether resource names are translated at all. False for a scope with only a manifest, anchors or epochs.
	bool Translates() const noexcept { return m_translates; }

	// The host identifier for a logical one: the bound name, or the logical one itself when the table does not map it.
	// Throws std::runtime_error when the name is bound to nothing, and in strict mode when it is neither mapped nor owned.
	// The returned reference is either `logical` or one the scope owns.
	const ResourceIdentifier& ToHost(const ResourceIdentifier& logical) const;
	// The host name bound to a logical name, or nullopt when the table does not map it. Does not apply strict mode.
	std::optional<std::string_view> MappedHostName(std::string_view logical) const noexcept;
	// Whether strict mode lets an unmapped name through: under ownedPrefix, or a concrete resource ID (digits only).
	bool PassesUnmapped(std::string_view name) const noexcept;
	// The host anchor for a symbolic one, or nullopt when the binding drops the constraint. Strict mode throws for an anchor
	// that is neither mapped nor owned.
	std::optional<std::string> ResolveAnchor(const std::string& anchor) const;
	// The host epoch bound to a symbolic epoch, or nullopt when the table does not map it.
	std::optional<uint32_t> ResolveEpoch(std::string_view symbolic) const noexcept;
	// The manifest's export with this logical name, or null.
	const ModuleExport* FindExport(std::string_view logical) const noexcept;
	// Whether the host supplies this export (ModuleBindings::supplied).
	bool IsSupplied(std::string_view logical) const noexcept { return m_bindings.supplied.contains(std::string(logical)); }
	// The host name an export is registered under: the bound name, or the logical one. Empty when it is bound to nothing.
	std::string ExportHostName(const ModuleExport& entry) const;
	// "Module 'M' (extension 'id')", for messages.
	std::string Describe() const;

private:
	std::string m_extensionId;
	ModuleBindings m_bindings;
	std::optional<ModuleManifest> m_manifest;
	// The host names of m_bindings.resources, parsed once, so a translated lookup costs one hash lookup.
	std::unordered_map<std::string, ResourceIdentifier> m_hostResources;
	bool m_translates = false;
};

namespace detail {
	// The binding scope the graph applies on this thread while it calls into an extension or one of its passes. Lookups on
	// `graph` made on this thread translate through it. Null when none is applied for that graph.
	const ModuleBindingScope* ActiveModuleBindingScope(const RenderGraph* graph) noexcept;

	// Applies a scope on this thread for a graph until destroyed, then restores the previous one. A null scope clears the
	// translation for the guard's lifetime. With enabled false the guard does nothing, so a graph without translating
	// bindings pays nothing.
	class ModuleBindingScopeGuard {
	public:
		ModuleBindingScopeGuard(const RenderGraph* graph, const ModuleBindingScope* scope, bool enabled) noexcept;
		~ModuleBindingScopeGuard();
		ModuleBindingScopeGuard(const ModuleBindingScopeGuard&) = delete;
		ModuleBindingScopeGuard& operator=(const ModuleBindingScopeGuard&) = delete;

	private:
		const RenderGraph* m_previousGraph = nullptr;
		const ModuleBindingScope* m_previousScope = nullptr;
		bool m_enabled = false;
	};
} // namespace detail

} // namespace org
