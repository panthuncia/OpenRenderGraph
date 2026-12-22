#include <OpenRenderGraph/ContributorLoader.h>

#include <OpenRenderGraph/ContributorHost.h>

#include <spdlog/spdlog.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

namespace org::contributor {

namespace {

// `file` is absolute. The module's own folder is searched for the DLLs it needs, the current directory is not.
void* OpenLibrary(const std::filesystem::path& file, std::string& why) {
#ifdef _WIN32
	void* library = LoadLibraryExW(file.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
	if (!library) why = "Windows error " + std::to_string(GetLastError());
#else
	void* library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!library) if (const char* text = dlerror()) why = text;
#endif
	return library;
}

ORGGetContributorModule FindEntry(void* library) noexcept {
#ifdef _WIN32
	return reinterpret_cast<ORGGetContributorModule>(GetProcAddress(static_cast<HMODULE>(library), ORG_CONTRIBUTOR_MODULE_ENTRY));
#else
	return reinterpret_cast<ORGGetContributorModule>(dlsym(library, ORG_CONTRIBUTOR_MODULE_ENTRY));
#endif
}

void CloseLibrary(void* library) noexcept {
#ifdef _WIN32
	FreeLibrary(static_cast<HMODULE>(library));
#else
	dlclose(library);
#endif
}

} // namespace

std::unique_ptr<LoadedContributor> LoadedContributor::Load(const std::filesystem::path& file, Error* error) {
	std::unique_ptr<LoadedContributor> module(new LoadedContributor);
	const auto fail = [&](ORGStatus status, const std::string& what) -> std::unique_ptr<LoadedContributor> {
		if (error) *error = { status, "contributor module " + file.filename().string() + ": " + what };
		return nullptr;  // the module goes here: ~LoadedContributor
	};

	module->m_api.structSize = sizeof(module->m_api);
	if (const auto status = ContributorHost::GetAPI(ORG_RENDER_GRAPH_API_CURRENT, &module->m_api); status != ORG_RG_OK)
		return fail(status, "there is no ContributorHost to load it into");
	std::error_code pathError;
	const auto absolute = std::filesystem::absolute(file, pathError);
	std::string why;
	module->m_library = pathError ? nullptr : OpenLibrary(absolute, why);
	if (!module->m_library) return fail(ORG_RG_E_MISSING_DEPENDENCY, "cannot be loaded (" + (pathError ? pathError.message() : why) + ")");
	const auto entry = FindEntry(module->m_library);
	if (!entry) return fail(ORG_RG_E_MISSING_DEPENDENCY, "has no " ORG_CONTRIBUTOR_MODULE_ENTRY);

	ORGContributorModule description{};
	description.structSize = sizeof(description);
	ORGStatus status = ORG_RG_E_CALLBACK_FAILED;
	try { status = entry(ORG_RENDER_GRAPH_API_CURRENT, &description); } catch (...) {}
	if (status != ORG_RG_OK) return fail(status, std::string("refused the host: ") + module->m_api.StatusString(status));
	if (description.apiVersion != ORG_RENDER_GRAPH_API_CURRENT)
		return fail(ORG_RG_E_UNSUPPORTED_VERSION, "was built for version " + std::to_string(description.apiVersion)
			+ " of the contributor ABI, the host has version " + std::to_string(ORG_RENDER_GRAPH_API_CURRENT));
	if (description.structSize < sizeof(description) || !description.id || !description.start)
		return fail(ORG_RG_E_INVALID_ARGUMENT, "describes itself incompletely");
	module->m_id = description.id;
	if (description.displayName) module->m_displayName = description.displayName;
	if (description.version) module->m_version = description.version;

	status = ORG_RG_E_CALLBACK_FAILED;
	try { status = description.start(&module->m_api, &module->m_registration); } catch (...) {}
	if (status != ORG_RG_OK) return fail(status, std::string("did not start: ") + module->m_api.StatusString(status));
	module->m_stop = description.stop;
	if (!module->m_registration) return fail(ORG_RG_E_INVALID_ARGUMENT, "started without registering a contributor");
	return module;
}

LoadedContributor::~LoadedContributor() {
	if (!TryUnload())
		spdlog::warn("Contributor module {} stays loaded: frames may still use it. Call TryUnload until it is true first", m_id);
}

void LoadedContributor::BeginUnload() noexcept {
	// Refused when the module unregistered itself or the host is gone. Both are on the way out already.
	if (m_registration) m_api.BeginUnregister(m_registration);
}

bool LoadedContributor::TryUnload() noexcept {
	if (!m_library) return true;
	BeginUnload();
	if (!Retired()) return false;
	Free();
	return true;
}

bool LoadedContributor::Retired() const noexcept {
	if (!m_registration) return true;
	ORGRegistrationState state = ORG_RG_REGISTRATION_ACTIVE;
	const auto status = m_api.GetRegistrationState(m_registration, &state);
	// Without a host, its registry has shut down and called the module for the last time.
	return status == ORG_RG_E_RUNTIME_UNAVAILABLE || (status == ORG_RG_OK && state == ORG_RG_REGISTRATION_RETIRED);
}

void LoadedContributor::Free() noexcept {
	if (m_stop) try { m_stop(); } catch (...) {}
	CloseLibrary(m_library);
	m_library = nullptr;
	m_stop = nullptr;
	m_registration = 0;
}

} // namespace org::contributor
