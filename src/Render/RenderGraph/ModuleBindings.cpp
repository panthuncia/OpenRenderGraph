#include "Render/RenderGraph/ModuleBindings.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace org {

bool IsValidModuleLogicalName(std::string_view name) noexcept {
	if (name.empty() || name.find('.') != std::string_view::npos) return false;
	size_t start = 0;
	while (true) {
		const size_t separator = name.find("::", start);
		const size_t end = separator == std::string_view::npos ? name.size() : separator;
		const std::string_view segment = name.substr(start, end - start);
		// An empty segment comes from a leading, trailing or doubled separator. A lone ':' is a typo for one.
		if (segment.empty() || segment.find(':') != std::string_view::npos) return false;
		if (separator == std::string_view::npos) return true;
		start = separator + 2;
	}
}

void ValidateModuleManifest(const ModuleManifest& manifest) {
	std::unordered_set<std::string_view> seen;
	const auto check = [&](const std::string& logical, const char* what) {
		if (!IsValidModuleLogicalName(logical)) {
			throw std::invalid_argument("Module '" + manifest.module + "': " + what + " '" + logical
				+ "' is not a valid logical name. Logical names are \"::\"-segmented, with no empty segment and no dots.");
		}
		if (!seen.insert(logical).second) {
			throw std::invalid_argument("Module '" + manifest.module + "': " + what + " '" + logical
				+ "' is listed twice, or is both imported and exported");
		}
	};
	for (const auto& import : manifest.imports) check(import.logical, "import");
	for (const auto& entry : manifest.exports) check(entry.logical, "export");
}

void ValidateSuppliedExports(const ModuleManifest* manifest, const ModuleBindings& bindings, std::string_view extensionId) {
	for (const auto& logical : bindings.supplied) {
		const bool exported = manifest && std::ranges::any_of(manifest->exports, [&](const ModuleExport& entry) { return entry.logical == logical; });
		if (exported) continue;
		const std::string module = manifest && !manifest->module.empty() ? manifest->module : std::string(extensionId);
		throw std::invalid_argument("Module '" + module + "' (extension '" + std::string(extensionId) + "'): the bindings supply '"
			+ logical + "', which is not one of the module's exports");
	}
}

ModuleBindingScope::ModuleBindingScope(std::string extensionId, ModuleBindings bindings, std::optional<ModuleManifest> manifest)
	: m_extensionId(std::move(extensionId)), m_bindings(std::move(bindings)), m_manifest(std::move(manifest)) {
	m_hostResources.reserve(m_bindings.resources.size());
	for (const auto& [logical, host] : m_bindings.resources) m_hostResources.emplace(logical, ResourceIdentifier{ host });
	m_translates = !m_bindings.resources.empty() || m_bindings.strict;
}

const ResourceIdentifier& ModuleBindingScope::ToHost(const ResourceIdentifier& logical) const {
	if (!m_translates) return logical;
	// Identifiers parsed from text keep it in `name`. One built from segments alone is joined once.
	std::string joined;
	const std::string* text = &logical.name;
	if (text->empty() && !logical.segments.empty()) {
		joined = logical.ToString();
		text = &joined;
	}
	const std::string& name = *text;
	if (name.empty()) return logical;
	if (const auto found = m_hostResources.find(name); found != m_hostResources.end()) {
		if (found->second.segments.empty()) {
			throw std::runtime_error("Module '" + ModuleName() + "' (extension '" + m_extensionId + "'): resource '" + name
				+ "' is bound to nothing, so it cannot be looked up");
		}
		return found->second;
	}
	if (m_bindings.strict && !PassesUnmapped(name)) {
		throw std::runtime_error("Module '" + ModuleName() + "' (extension '" + m_extensionId + "'): strict bindings do not map resource '"
			+ name + "', and it is not under the module's prefix '" + m_bindings.ownedPrefix + "'");
	}
	return logical;
}

std::optional<std::string_view> ModuleBindingScope::MappedHostName(std::string_view logical) const noexcept {
	// The maps are keyed by std::string. Lookups here are rare (validation), so a temporary key is fine.
	const auto found = m_bindings.resources.find(std::string(logical));
	if (found == m_bindings.resources.end()) return std::nullopt;
	return std::string_view{ found->second };
}

bool ModuleBindingScope::PassesUnmapped(std::string_view name) const noexcept {
	if (!m_bindings.ownedPrefix.empty() && name.starts_with(m_bindings.ownedPrefix)) return true;
	// A pass's registry view names a concrete resource by its global ID in decimal. That is no host name.
	return !name.empty() && std::all_of(name.begin(), name.end(), [](char c) { return c >= '0' && c <= '9'; });
}

std::optional<std::string> ModuleBindingScope::ResolveAnchor(const std::string& anchor) const {
	if (const auto found = m_bindings.anchors.find(anchor); found != m_bindings.anchors.end()) {
		if (found->second.empty()) return std::nullopt;
		return found->second;
	}
	// A host pass name the bindings map to is already resolved (a host that resolved the anchor before the graph did).
	const bool hostName = std::any_of(m_bindings.anchors.begin(), m_bindings.anchors.end(),
		[&](const auto& entry) { return !entry.second.empty() && entry.second == anchor; });
	if (m_bindings.strict && !hostName && !PassesUnmapped(anchor)) {
		throw std::runtime_error("Module '" + ModuleName() + "' (extension '" + m_extensionId + "'): strict bindings do not map anchor '"
			+ anchor + "', and it is not under the module's prefix '" + m_bindings.ownedPrefix + "'");
	}
	return anchor;
}

std::optional<uint32_t> ModuleBindingScope::ResolveEpoch(std::string_view symbolic) const noexcept {
	const auto found = m_bindings.epochs.find(std::string(symbolic));
	if (found == m_bindings.epochs.end()) return std::nullopt;
	return found->second;
}

const ModuleExport* ModuleBindingScope::FindExport(std::string_view logical) const noexcept {
	if (!m_manifest) return nullptr;
	for (const auto& entry : m_manifest->exports)
		if (entry.logical == logical) return &entry;
	return nullptr;
}

std::string ModuleBindingScope::ExportHostName(const ModuleExport& entry) const {
	if (const auto mapped = MappedHostName(entry.logical)) return std::string(*mapped);
	return entry.logical;
}

std::string ModuleBindingScope::Describe() const {
	return "Module '" + ModuleName() + "' (extension '" + m_extensionId + "')";
}

namespace detail {
	namespace {
		struct ActiveScope {
			const RenderGraph* graph = nullptr;
			const ModuleBindingScope* scope = nullptr;
		};
		thread_local ActiveScope t_activeScope;
	} // namespace

	const ModuleBindingScope* ActiveModuleBindingScope(const RenderGraph* graph) noexcept {
		return t_activeScope.graph == graph ? t_activeScope.scope : nullptr;
	}

	ModuleBindingScopeGuard::ModuleBindingScopeGuard(const RenderGraph* graph, const ModuleBindingScope* scope, bool enabled) noexcept
		: m_enabled(enabled) {
		if (!m_enabled) return;
		m_previousGraph = t_activeScope.graph;
		m_previousScope = t_activeScope.scope;
		t_activeScope = { graph, scope };
	}

	ModuleBindingScopeGuard::~ModuleBindingScopeGuard() {
		if (m_enabled) t_activeScope = { m_previousGraph, m_previousScope };
	}
} // namespace detail

} // namespace org
