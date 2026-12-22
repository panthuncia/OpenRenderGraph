#ifndef ORG_CONTRIBUTOR_MODULE_SAMPLE_H
#define ORG_CONTRIBUTOR_MODULE_SAMPLE_H

/* What ContributorModuleSample.c and its host agree on. */

#include <OpenRenderGraph/ORGTypes.h>

/* The host's export the sample writes: a raw buffer of 64 uints, element i = ORG_SAMPLE_VALUE(frameIndex) + i. */
#define ORG_SAMPLE_HOST_OUTPUT "host.output"
#define ORG_SAMPLE_VALUE(frameIndex) (1000u * ((uint32_t)(frameIndex) + 1u))

typedef struct ORGContributorModuleSampleCounts {
	uint32_t prepared, recorded, completed, destroyed; /* packets */
	uint32_t activated, retired;                       /* generations */
	uint32_t retiredWithPackets;                       /* generations retired before their packets were destroyed: a host's error */
} ORGContributorModuleSampleCounts;
/* Exported as "ORGContributorModuleSampleReport". */
typedef void(ORG_RG_CALL* ORGContributorModuleSampleReportFn)(ORGContributorModuleSampleCounts* out);

#endif
