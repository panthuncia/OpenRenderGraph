// Review 2026-12-26, orggraph-F4. No device.
//
// WriteGraphReplay leaves out the fields the compile structure has gained since format version 3, so a captured graph
// (ORG_GRAPH_REPLAY_OUTPUT) replays as another graph, with another schedule.
// Expected: what is read back equals what was written (GraphCompileStructure::operator==). diagnosticPassNames and
// diagnosticResourceNames are trace labels and are not tested.
//
// Returns 0: passed, 1: the bug, 2: broken control.
#include "Render/RenderGraph/GraphReplay.h"

#include <cstdio>
#include <exception>
#include <functional>
#include <sstream>
#include <utility>

using namespace org::compiler;

namespace {

GraphCompileStructure Base() {
	GraphCompileStructure structure;
	structure.resourceIDs = {101, 102};
	structure.resourceShapes = {{2, 3, true}, {1, 1, false}};
	structure.queues = {{0, true}, {0, true}};
	for (uint32_t i = 0; i < 2; ++i) {
		CompilePass pass;
		pass.originalOrder = i;
		pass.preparedPassIndex = i;
		pass.compatibleQueueSlots = {0, 1};
		pass.preferredQueueSlot = i;
		pass.accesses = {{i, true}};
		pass.entryStates = {CompileStateUse{i, CompileRange{}, CompileResourceState{1, 2, 3, true}}};
		structure.passes.push_back(std::move(pass));
	}
	structure.explicitEdges = {{0, 1}};
	return structure;
}

bool RoundTrips(const GraphCompileStructure& structure) {
	std::stringstream stream;
	WriteGraphReplay(stream, structure);
	return ReadGraphReplay(stream) == structure;
}

}  // namespace

int main() try {
	if (!RoundTrips(Base())) {
		std::printf("CONTROL broken: a structure of version 3 fields does not round trip\n");
		return 2;
	}
	std::printf("CONTROL ok\n");
	const std::pair<const char*, std::function<void(GraphCompileStructure&)>> fields[] = {
		{"CompilePass::recordAtExecution", [](auto& s) { s.passes[1].recordAtExecution = true; }},
		{"CompilePass::mayNotWrite", [](auto& s) { s.passes[1].mayNotWrite = true; }},
		{"CompilePass::keepOrder", [](auto& s) { s.passes[1].keepOrder = true; }},
		{"CompileQueue::copyLayoutsCommon", [](auto& s) { s.queues[1].copyLayoutsCommon = true; }},
		{"CompileQueue::orderRenderTargets", [](auto& s) { s.queues[1].orderRenderTargets = true; }},
		{"CompileResourceShape::commonLayoutOnly", [](auto& s) { s.resourceShapes[0].commonLayoutOnly = true; }},
		{"shuffleSeed", [](auto& s) { s.shuffleSeed = 7; }},
		{"orderByLevel", [](auto& s) { s.orderByLevel = true; }},
		{"onePassPerBatch", [](auto& s) { s.onePassPerBatch = true; }},
		{"transients", [](auto& s) { s.transients = {{4096, 1}, {0, 0}}; }},
	};
	int lost = 0;
	for (const auto& [name, set] : fields) {
		auto structure = Base();
		set(structure);
		if (RoundTrips(structure)) continue;
		std::printf("BUG orggraph-F4: expected %s to survive the round trip, got its default\n", name);
		++lost;
	}
	if (lost) return 1;
	std::printf("PASS orggraph-F4\n");
	return 0;
} catch (const std::exception& error) {
	std::printf("CONTROL broken: %s\n", error.what());
	return 2;
}
