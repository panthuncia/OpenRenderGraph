#ifndef OPEN_RENDER_GRAPH_CONTRIBUTOR_MODULE_H
#define OPEN_RENDER_GRAPH_CONTRIBUTOR_MODULE_H

/* A contributor module: a DLL that a host loads from a file, starts, stops and unloads (ContributorLoader.h is the host's
 * side). It exports one function, ORG_GetContributorModule, which describes it. What it adds to the graph goes through the
 * contributor ABI (ContributorAPI.h).
 *
 * A DLL that something else loads (an SKSE plugin, for example) needs none of this. It finds the host's exported
 * ORG_GetRenderGraphAPI itself and registers. See docs/contributor-dll.md. */

#include <OpenRenderGraph/ContributorAPI.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ORGContributorModule {
	uint32_t structSize;
	uint32_t apiVersion;     /* the ORG_RENDER_GRAPH_API_CURRENT the module was built with */
	const char* id;          /* the id of the contributor it registers */
	const char* displayName; /* optional */
	const char* version;     /* the module's own, optional */
	/* Registers the module's contributor and gives its registration. The table is valid only during the call: copy it. A
	 * module that fails returns an error with nothing registered and nothing kept: stop does not follow. A module that already
	 * runs returns ORG_RG_E_DUPLICATE_ID (a host may load one file twice). */
	ORGStatus(ORG_RG_CALL* start)(const ORGRenderGraphAPI* api, ORGRegistrationHandle* registration);
	/* Optional. The last call into the module before it is unloaded, once its registration is retired:
	 * end its threads and free what it holds. If the host shut down first, the shutdown callback ran before, and the host's
	 * objects (pipelines) are gone. */
	void(ORG_RG_CALL* stop)(void);
} ORGContributorModule;

/* The module's one export. The host sets out->structSize. Return ORG_RG_E_UNSUPPORTED_VERSION when apiVersion, the host's, is
 * not the module's, and ORG_RG_E_INVALID_ARGUMENT when out->structSize is too small. The strings live as long as the module. */
typedef ORGStatus(ORG_RG_CALL* ORGGetContributorModule)(uint32_t apiVersion, ORGContributorModule* out);
#define ORG_CONTRIBUTOR_MODULE_ENTRY "ORG_GetContributorModule"

#ifdef __cplusplus
}
#endif
#endif
