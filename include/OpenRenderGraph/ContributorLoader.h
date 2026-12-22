#pragma once

#include <OpenRenderGraph/ContributorModule.h>

#include <filesystem>
#include <memory>
#include <string>

namespace org::contributor {

/**
 * @brief A contributor module (ContributorModule.h) loaded from a file, and its way out of the process.
 *
 * A module can be unloaded only once no graph, packet or callback uses its code. That takes a structural build without it
 * and the end of the frames in flight, so unloading takes several frames:
 * - BeginUnload unregisters it. The host's ContributorHost::Poll then requests the build.
 * - TryUnload, once per frame, unloads it when its registration has retired.
 * Unloading after the ContributorHost was destroyed (itself after the graph) also works.
 */
class LoadedContributor {
public:
	struct Error { ORGStatus status = ORG_RG_OK; std::string message; };

	/// Loads a module and starts it with the process's ContributorHost, which must exist. On failure returns null with the
	/// reason in `error`, and the file is not loaded. Failures are:
	/// - a file that does not load, or has no ORG_GetContributorModule,
	/// - another version of the contributor ABI,
	/// - an incomplete description, or a start that fails or registers nothing.
	static std::unique_ptr<LoadedContributor> Load(const std::filesystem::path& file, Error* error = nullptr);

	/// Unregisters and unloads the module if it can go now. Otherwise the file stays loaded for the life of the process,
	/// with a warning: frames may still call it.
	~LoadedContributor();
	LoadedContributor(const LoadedContributor&) = delete;
	LoadedContributor& operator=(const LoadedContributor&) = delete;

	/// Unregisters the module. Its passes leave the graph at the next structural build. Any thread.
	void BeginUnload() noexcept;
	/// Unregisters the module if BeginUnload has not, and unloads it if its registration has retired. True once it is
	/// unloaded. Call it on the thread that owns the ContributorHost.
	bool TryUnload() noexcept;

	const std::string& Id() const noexcept { return m_id; }
	const std::string& DisplayName() const noexcept { return m_displayName; }
	const std::string& Version() const noexcept { return m_version; }
	/// For ORGRenderGraphAPI::GetDiagnostic. 0 once it is unloaded.
	ORGRegistrationHandle Registration() const noexcept { return m_registration; }

private:
	LoadedContributor() = default;
	bool Retired() const noexcept;
	void Free() noexcept;

	void* m_library = nullptr;
	void(ORG_RG_CALL* m_stop)(void) = nullptr;
	ORGRenderGraphAPI m_api{};
	ORGRegistrationHandle m_registration = 0;
	std::string m_id, m_displayName, m_version;
};

} // namespace org::contributor
