/* Contributor modules a host must refuse (ContributorModuleTests.cpp). The build makes one DLL per REFUSED_ name. */

#include <OpenRenderGraph/ContributorModule.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#if defined(REFUSED_NO_ENTRY)
EXPORT int SomethingElse(void) { return 0; }
#else
static ORGStatus ORG_RG_CALL Start(const ORGRenderGraphAPI* api, ORGRegistrationHandle* registration)
{
	(void)api; (void)registration;
#if defined(REFUSED_START_FAILS)
	return ORG_RG_E_NOT_READY;
#else
	return ORG_RG_OK; /* REFUSED_NOT_REGISTERED; the others are refused before */
#endif
}

EXPORT ORGStatus ORG_RG_CALL ORG_GetContributorModule(uint32_t apiVersion, ORGContributorModule* out)
{
	(void)apiVersion;
#if defined(REFUSED_REFUSES_HOST)
	(void)out; (void)Start;
	return ORG_RG_E_UNSUPPORTED_VERSION;
#else
	out->structSize = sizeof(*out);
	out->apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	out->id = "refused.module";
	out->start = Start;
#if defined(REFUSED_OTHER_VERSION)
	out->apiVersion = 1;
#elif defined(REFUSED_SMALL_STRUCT)
	out->structSize = 16;
#elif defined(REFUSED_NO_START)
	out->start = 0;
#endif
	return ORG_RG_OK;
#endif
}
#endif
