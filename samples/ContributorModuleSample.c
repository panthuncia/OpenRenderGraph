/* A contributor module (ContributorModule.h) in C, with nothing of OpenRenderGraph linked: the headers alone. A host loads it
 * with org::contributor::LoadedContributor (tests/ContributorModuleTests.cpp does; docs/contributor-dll.md walks through it).
 *
 * It adds two passes: a compute pass that writes frame-dependent values into a buffer of its own, with a pipeline made through
 * the host's pipeline service, and a copy pass that copies them into the host's export "host.output".
 *
 * ORGContributorModuleSampleReport tells a test what the module counted. A real module has no such export. */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>

#include <stdlib.h>
#include <string.h>

#include <OpenRenderGraph/ContributorModule.h>

#include "ContributorModuleSample.h"
#include "ContributorModuleSampleShader.h" /* g_shader: ContributorModuleSample.hlsl as DXIL, made by the build */

#define VALUE_COUNT 64u
#define VALUE_BYTES (VALUE_COUNT * 4u)
#define BINDING_VALUES 1u
#define BINDING_OUTPUT 2u

/* The module. userData is not used: one DLL is one contributor. */
static ORGRenderGraphAPI g_api;
static ORGPipelineService g_pipelines;
static basicrhi_c_pipeline g_pipeline;
static int g_havePipeline;
static int g_running;

/* What it counted, by generation where a generation's end matters. */
#define GENERATION_SLOTS 64u
static volatile LONG g_live[GENERATION_SLOTS];
static volatile LONG g_prepared, g_recorded, g_completed, g_destroyed, g_activated, g_retired, g_retiredWithPackets;

/* One frame's packet. The module allocates and frees it. */
typedef struct Packet {
	ORGGenerationHandle generation;
	basicrhi_c_pipeline pipeline;
	basicrhi_c_pipeline_layout layout;
	uint32_t constants[3];
} Packet;

static const ORGBindingInfo* FindBinding(const ORGBindingInfo* bindings, uint32_t count, ORGBinding binding)
{
	for (uint32_t i = 0; i < count; ++i)
		if (bindings[i].binding == binding) return &bindings[i];
	return NULL;
}

/* ---- Recording: on any thread, maybe after the next frame was prepared. Only the packet and the context are read. ---- */

static void ORG_RG_CALL RecordWrite(const void* data, const ORGRecordContext* context)
{
	const Packet* packet = (const Packet*)data;
	const basicrhi_c_borrowed_recorder_v1* recorder = &context->recorder;
	const basicrhi_c_byte_span constants = { packet->constants, sizeof(packet->constants) };
	recorder->bind_layout(recorder->context, recorder->borrow_token, packet->layout);
	recorder->bind_pipeline(recorder->context, recorder->borrow_token, packet->pipeline);
	recorder->push_constants(recorder->context, recorder->borrow_token, 4u /* compute */, 0, 0, 0, constants);
	recorder->dispatch(recorder->context, recorder->borrow_token, (VALUE_COUNT + 63u) / 64u, 1, 1);
	InterlockedIncrement(&g_recorded);
}

static void ORG_RG_CALL RecordCopy(const void* data, const ORGRecordContext* context)
{
	const ORGBindingInfo* source = FindBinding(context->bindings, context->bindingCount, BINDING_VALUES);
	const ORGBindingInfo* destination = FindBinding(context->bindings, context->bindingCount, BINDING_OUTPUT);
	const basicrhi_c_borrowed_recorder_v1* recorder = &context->recorder;
	(void)data;
	if (!source || !destination) return;
	recorder->copy_buffer(recorder->context, recorder->borrow_token, destination->resource, 0, source->resource, 0, VALUE_BYTES);
	InterlockedIncrement(&g_recorded);
}

static void ORG_RG_CALL Completed(const void* data, uint64_t submission)
{
	(void)data; (void)submission;
	InterlockedIncrement(&g_completed);
}

static void ORG_RG_CALL Destroy(void* data)
{
	Packet* packet = (Packet*)data;
	InterlockedDecrement(&g_live[packet->generation % GENERATION_SLOTS]);
	InterlockedIncrement(&g_destroyed);
	free(packet);
}

/* ---- Preparation: once a frame per pass. Everything recording needs goes into the packet. ---- */

static ORGStatus MakePacket(const ORGPrepareContext* context, ORGPreparedPass* out, Packet** made)
{
	Packet* packet = (Packet*)calloc(1, sizeof(Packet));
	if (!packet) return ORG_RG_E_INTERNAL;
	packet->generation = context->frame->generation;
	out->data = packet;
	out->completed = Completed;
	out->destroy = Destroy;
	InterlockedIncrement(&g_live[packet->generation % GENERATION_SLOTS]);
	InterlockedIncrement(&g_prepared);
	*made = packet;
	return ORG_RG_OK;
}

static ORGStatus ORG_RG_CALL PrepareWrite(void* userData, const ORGPrepareContext* context, ORGPreparedPass* out)
{
	const ORGBindingInfo* values = FindBinding(context->bindings, context->bindingCount, BINDING_VALUES);
	Packet* packet;
	ORGStatus status;
	(void)userData;
	if (!values || values->descriptorIndex == UINT32_MAX) return ORG_RG_E_INVALID_ARGUMENT;
	status = MakePacket(context, out, &packet);
	if (status != ORG_RG_OK) return status;
	packet->pipeline = g_pipeline;
	packet->layout = g_pipelines.computeLayout;
	packet->constants[0] = values->descriptorIndex;
	packet->constants[1] = ORG_SAMPLE_VALUE(context->frame->frameIndex);
	packet->constants[2] = VALUE_COUNT;
	out->record = RecordWrite;
	return ORG_RG_OK;
}

static ORGStatus ORG_RG_CALL PrepareCopy(void* userData, const ORGPrepareContext* context, ORGPreparedPass* out)
{
	Packet* packet;
	(void)userData;
	out->record = RecordCopy;
	return MakePacket(context, out, &packet);
}

/* ---- Declarations: at every structural build of the host's graph. ---- */

static ORGResourceAccessDesc Access(const char* resource, ORGBinding binding, ORGAccessKind kind, uint32_t viewFlags)
{
	ORGResourceAccessDesc access = { sizeof(access), ORG_RENDER_GRAPH_API_CURRENT };
	access.resourceId = resource;
	access.binding = binding;
	access.access = kind;
	access.range.mipCount = UINT32_MAX;
	access.range.arraySize = UINT32_MAX;
	access.viewFlags = viewFlags;
	access.elementCount = UINT32_MAX;
	return access;
}

static ORGStatus ORG_RG_CALL Build(void* userData, ORGBuildHandle build)
{
	const char* const afterWrite[] = { "sample.write" };
	ORGResourceDesc values = { sizeof(values), ORG_RENDER_GRAPH_API_CURRENT };
	ORGResourceAccessDesc accesses[2];
	ORGPassDesc write = { sizeof(write), ORG_RENDER_GRAPH_API_CURRENT };
	ORGPassDesc copy = { sizeof(copy), ORG_RENDER_GRAPH_API_CURRENT };
	ORGStatus status;
	(void)userData;

	values.id = "sample.values";
	values.lifetime = ORG_RG_RESOURCE_PERSISTENT;
	values.dimension = ORG_RG_RESOURCE_BUFFER;
	values.heapClass = ORG_RG_HEAP_DEVICE_LOCAL;
	values.sizing = ORG_RG_SIZE_ABSOLUTE;
	values.byteSize = VALUE_BYTES;
	values.mipLevels = values.sampleCount = 1;
	values.allowedUsages = ORG_RG_USAGE_UNORDERED_ACCESS | ORG_RG_USAGE_COPY_SOURCE;
	status = g_api.DeclareResource(build, &values);
	if (status != ORG_RG_OK) return status;

	accesses[0] = Access("sample.values", BINDING_VALUES, ORG_RG_ACCESS_UNORDERED_ACCESS, ORG_RG_VIEW_FLAG_RAW_BUFFER);
	write.id = "sample.write";
	write.kind = ORG_RG_PASS_COMPUTE;
	write.queue = ORG_RG_QUEUE_FORCE_GRAPHICS;
	write.accesses = accesses;
	write.accessCount = 1;
	write.prepare = PrepareWrite;
	status = g_api.DeclarePass(build, &write);
	if (status != ORG_RG_OK) return status;

	accesses[0] = Access("sample.values", BINDING_VALUES, ORG_RG_ACCESS_COPY_SOURCE, 0);
	accesses[1] = Access(ORG_SAMPLE_HOST_OUTPUT, BINDING_OUTPUT, ORG_RG_ACCESS_COPY_DESTINATION, 0);
	copy.id = "sample.copy";
	copy.kind = ORG_RG_PASS_COPY;
	copy.queue = ORG_RG_QUEUE_FORCE_GRAPHICS;
	copy.after = afterWrite;
	copy.afterCount = 1;
	copy.accesses = accesses;
	copy.accessCount = 2;
	copy.prepare = PrepareCopy;
	return g_api.DeclarePass(build, &copy);
}

static void ORG_RG_CALL Activated(void* userData, ORGGenerationHandle generation)
{
	(void)userData; (void)generation;
	InterlockedIncrement(&g_activated);
}

static void ORG_RG_CALL Retired(void* userData, ORGGenerationHandle generation)
{
	(void)userData;
	/* No packet of the generation is left: the host destroyed them first. */
	if (InterlockedCompareExchange(&g_live[generation % GENERATION_SLOTS], 0, 0) != 0) InterlockedIncrement(&g_retiredWithPackets);
	InterlockedIncrement(&g_retired);
}

/* ---- The module's life ---- */

static void ReleasePipeline(void)
{
	if (g_havePipeline) g_pipelines.device->destroy_pipeline(g_pipelines.device->context, g_pipeline, 0);
	g_havePipeline = 0;
}

/* The host shuts down with the module registered: its pipelines go with it. */
static void ORG_RG_CALL Shutdown(void* userData)
{
	(void)userData;
	ReleasePipeline();
}

static ORGStatus ORG_RG_CALL Start(const ORGRenderGraphAPI* api, ORGRegistrationHandle* registration)
{
	basicrhi_c_pipeline_desc_v1 pipeline = { sizeof(pipeline) };
	ORGContributorDesc desc = { sizeof(desc), ORG_RENDER_GRAPH_API_CURRENT };
	ORGStatus status;
	if (g_running) return ORG_RG_E_DUPLICATE_ID;
	g_api = *api;
	status = g_api.QueryService(ORG_PIPELINE_SERVICE_ID, ORG_PIPELINE_SERVICE_VERSION_1, &g_pipelines, sizeof(g_pipelines));
	if (status != ORG_RG_OK) return status;
	/* A module for hosts of both backends carries SPIR-V too and chooses here. */
	if (g_pipelines.backend != ORG_RG_BACKEND_D3D12) return ORG_RG_E_UNSUPPORTED_CAPABILITY;
	pipeline.kind = BASICRHI_C_PIPELINE_COMPUTE;
	pipeline.layout = g_pipelines.computeLayout;
	pipeline.compute_shader.data = g_shader;
	pipeline.compute_shader.size_bytes = sizeof(g_shader);
	if (g_pipelines.device->create_pipeline(g_pipelines.device->context, &pipeline, &g_pipeline) != BASICRHI_C_OK)
		return ORG_RG_E_UNSUPPORTED_CAPABILITY;
	g_havePipeline = 1;

	desc.id = "sample.module";
	desc.kind = ORG_RG_CONTRIBUTOR_OPTIONAL;
	desc.build = Build;
	desc.generationActivated = Activated;
	desc.generationRetired = Retired;
	desc.shutdown = Shutdown;
	status = g_api.RegisterContributor(&desc, registration);
	if (status != ORG_RG_OK) { ReleasePipeline(); return status; }
	g_running = 1;
	return ORG_RG_OK;
}

static void ORG_RG_CALL Stop(void)
{
	ReleasePipeline();
	g_running = 0;
}

__declspec(dllexport) ORGStatus ORG_RG_CALL ORG_GetContributorModule(uint32_t apiVersion, ORGContributorModule* out)
{
	if (apiVersion != ORG_RENDER_GRAPH_API_CURRENT) return ORG_RG_E_UNSUPPORTED_VERSION;
	if (!out || out->structSize < sizeof(*out)) return ORG_RG_E_INVALID_ARGUMENT;
	memset(out, 0, sizeof(*out));
	out->structSize = sizeof(*out);
	out->apiVersion = ORG_RENDER_GRAPH_API_CURRENT;
	out->id = "sample.module";
	out->displayName = "Contributor module sample";
	out->version = "1.0";
	out->start = Start;
	out->stop = Stop;
	return ORG_RG_OK;
}

__declspec(dllexport) void ORG_RG_CALL ORGContributorModuleSampleReport(ORGContributorModuleSampleCounts* out)
{
	out->prepared = (uint32_t)g_prepared;
	out->recorded = (uint32_t)g_recorded;
	out->completed = (uint32_t)g_completed;
	out->destroyed = (uint32_t)g_destroyed;
	out->activated = (uint32_t)g_activated;
	out->retired = (uint32_t)g_retired;
	out->retiredWithPackets = (uint32_t)g_retiredWithPackets;
}
