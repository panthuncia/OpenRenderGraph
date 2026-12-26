// Review round 4, area pgraph: CPU structures of OpenRenderGraph against simple models. No device.
// Usage: pgraph_cpu <upload|runslots> [seed] [cases]
// Exit: 0 pass, 1 bug, 2 the control or the setup is broken.
#include "Render/RunSlots.h"
#include "Render/Runtime/BufferUploadPolicy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

// ---- Upload coalescing: what a flush writes must bring the GPU's copy to the CPU mirror. ----

// The GPU's side of the buffer.
class Uploads final : public org::runtime::IUploadService {
public:
	std::vector<uint8_t> gpu = std::vector<uint8_t>(256, 0xEE);
	size_t dropRegion = SIZE_MAX;  // the control's planted error
	std::string wrong;

	void UploadDataBatch(org::runtime::UploadTarget, std::span<const org::runtime::UploadRegion> regions, const char*, int) override {
		size_t end = 0;
		for (size_t i = 0; i < regions.size(); ++i) {
			const auto& region = regions[i];
			if (i && region.dstOffset < end) wrong = "regions out of order or overlapping at " + std::to_string(region.dstOffset);
			end = region.dstOffset + region.size;
			if (end > gpu.size()) { wrong = "a region past the buffer"; return; }
			if (i != dropRegion) std::memcpy(gpu.data() + region.dstOffset, region.data, region.size);
		}
	}
	void PostTextureSubresources(org::runtime::UploadTarget, rhi::Format, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		std::shared_ptr<const std::vector<rhi::helpers::SubresourceData>>, std::shared_ptr<const void>, const char*, int) override {}
	void Initialize() override {}
	void SetUploadResolveContext(org::runtime::UploadResolveContext) override {}
	std::shared_ptr<org::RenderPass> GetUploadPass() const override { return nullptr; }
	void UploadData(const void*, size_t, org::runtime::UploadTarget, size_t, const char*, int) override {}
	void UploadTextureSubresources(org::runtime::UploadTarget, rhi::Format, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		const rhi::helpers::SubresourceData*, uint32_t, const char*, int) override {}
	void QueueResourceCopy(const std::shared_ptr<org::Resource>&, const std::shared_ptr<org::Resource>&, size_t) override {}
	void ProcessDeferredReleases(uint32_t) override {}
	std::shared_ptr<org::TrackedUploadTicket> QueueTrackedStreamingUploadSegments(std::span<const org::StreamingUploadSegment>, size_t,
		org::WorkerOwnedDestination, size_t) override { return nullptr; }
	void Cleanup() override {}
};

// One frame loop of a coalesced buffer. Empty when every flush did its work; `trace` gets the steps since the flush before.
std::string UploadCase(uint64_t seed, uint32_t frames, uint32_t writes, size_t drop, std::string& trace) {
	std::mt19937_64 random(seed);
	const auto pick = [&](size_t count) { return size_t(random() % count); };
	org::runtime::BufferUploadPolicyState policy;
	Uploads uploads;
	std::vector<uint8_t> mirror(16 + pick(48), 0);
	policy.SetPolicy({org::runtime::UploadPolicyTag::Coalesced}, mirror.size());
	const auto write = [&](size_t begin, size_t size) {
		for (size_t i = begin; i < begin + size; ++i) mirror[i] = uint8_t(random());
		trace += (trace.empty() ? "[" : ", [") + std::to_string(begin) + ", " + std::to_string(begin + size) + ")";
		if (pick(4)) policy.StageWrite(mirror.data() + begin, size, begin, mirror.size());
		else policy.CommitBulkRegion(begin, size);
	};
	write(0, mirror.size());
	for (uint32_t frame = 0; frame < frames; ++frame) {
		policy.BeginFrame();
		for (uint32_t n = uint32_t(pick(writes + 1)); n-- > 0;) switch (pick(8)) {
			case 0: {  // grows: the new bytes are written
				const size_t from = mirror.size(), to = (std::min<size_t>)(200, from + 1 + pick(20));
				if (to == from) break;
				mirror.resize(to);
				policy.OnBufferResized(to);
				write(from, to - from);
				break;
			}
			case 1:  // the data ends earlier
				mirror.resize(1 + pick(mirror.size()));
				policy.TrimPendingWork(mirror.size());
				trace += ", trim to " + std::to_string(mirror.size());
				break;
			default: {
				const size_t begin = pick(mirror.size());
				write(begin, (std::min)(mirror.size() - begin, pick(3) ? 1 + pick(6) : 1 + pick(mirror.size())));
			}
		}
		uploads.dropRegion = drop;
		policy.FlushToUploadService(uploads, {}, [&](size_t begin, size_t size) -> const void* {
			if (begin + size > mirror.size()) { uploads.wrong = "a range past the data's end"; return uploads.gpu.data(); }
			return mirror.data() + begin;
		});
		if (!uploads.wrong.empty()) return uploads.wrong;
		if (policy.HasPendingWork()) return "work is pending after a flush";
		for (size_t i = 0; i < mirror.size(); ++i)
			if (uploads.gpu[i] != mirror[i]) return "byte " + std::to_string(i) + " was staged and not uploaded";
		trace.clear();
	}
	return {};
}

int Upload(uint64_t seed, uint64_t cases) {
	std::string trace;
	size_t seen = 0;
	for (uint64_t i = 0; i < 50; ++i, trace.clear()) seen += !UploadCase(i, 1, 0, 0, trace).empty();
	if (seen < 48) { std::printf("CONTROL broken: %zu of 50 dropped regions seen\n", seen); return 2; }
	std::puts("CONTROL ok");
	size_t failed = 0;
	for (uint64_t i = 0; i < cases; ++i) {
		trace.clear();
		const auto wrong = UploadCase(seed + i, 12, 8, SIZE_MAX, trace);
		if (!wrong.empty() && ++failed <= 10)
			std::printf("BUG pgraph-4: expected a flush that uploads every staged byte, got (seed %llu) %s; staged since the last flush: %s\n", static_cast<unsigned long long>(seed + i),
				wrong.c_str(), trace.c_str());
	}
	std::printf("upload: %zu of %llu cases failed\n", failed, static_cast<unsigned long long>(cases));
	if (!failed) return 0;
	for (uint32_t writes = 1; writes <= 4; ++writes)
		for (uint64_t i = 0; i < 3000; ++i) {
			trace.clear();
			if (const auto wrong = UploadCase(seed + i, 2, writes, SIZE_MAX, trace); !wrong.empty()) {
				std::printf("  small case (at most %u writes): %s; staged: %s\n", writes, wrong.c_str(), trace.c_str());
				return 1;
			}
		}
	return 1;
}

// ---- Values per run: a value is found by its own run alone, and a move makes `to` exactly what was stored at `from`. ----

int RunSlots(uint64_t seed, uint64_t cases) {
	size_t failed = 0, found = 0;
	for (uint64_t at = 0; at < cases && failed < 10; ++at) {
		std::mt19937_64 random(seed + at);
		const auto pick = [&](size_t count) { return size_t(random() % count); };
		constexpr size_t kSlots = 3, kRuns = 5;
		std::array<std::unique_ptr<org::RunSlots<int>>, kSlots> slots;
		for (auto& slot : slots) slot = std::make_unique<org::RunSlots<int>>();
		std::array<std::array<int, kRuns>, kSlots> model{};  // 0: none
		std::array<org::RunRef, kRuns> runs{};
		for (uint32_t i = 0; i < kRuns; ++i) runs[i] = i == kRuns - 1 ? org::RunRef::Copy(i, 2) : org::RunRef{i, 1};
		std::string trace;
		int next = 1;
		for (uint32_t step = 0; step < 60; ++step) {
			const size_t s = pick(kSlots), r = pick(kRuns), to = pick(kRuns);
			switch (pick(8)) {
				case 0: case 1: case 2:
					slots[s]->Store(runs[r], std::make_shared<const int>(next));
					model[s][r] = next++;
					trace += "store " + std::to_string(s) + "@" + std::to_string(r) + "; ";
					break;
				case 3: {
					const auto value = slots[s]->Take(runs[r]);
					if ((value ? *value : 0) != model[s][r]) { std::printf("BUG pgraph-runslots: expected to take %d, got %d (seed %llu): %s\n", model[s][r], value ? *value : 0,
						static_cast<unsigned long long>(seed + at), trace.c_str()); ++failed; }
					model[s][r] = 0;
					trace += "take " + std::to_string(s) + "@" + std::to_string(r) + "; ";
					break;
				}
				case 4: case 5:
					org::RunSlotsRegistry::MoveAll(runs[r], runs[to]);
					if (r != to) for (auto& row : model) { row[to] = row[r]; row[r] = 0; }
					trace += "move " + std::to_string(r) + " to " + std::to_string(to) + "; ";
					break;
				case 6:  // the lease retires and its index opens again
					if (runs[r].Leased()) { ++runs[r].generation; for (auto& row : model) row[r] = 0; trace += "reopen " + std::to_string(r) + "; "; }
					break;
				case 7:
					if (pick(4)) { org::RunSlotsRegistry::DropAll(runs[r]); for (auto& row : model) row[r] = 0; trace += "drop " + std::to_string(r) + "; "; }
					else { slots[s]->Clear(); model[s] = {}; trace += "clear " + std::to_string(s) + "; "; }
					break;
			}
			bool wrong = false;
			for (size_t i = 0; i < kSlots && !wrong; ++i) for (size_t run = 0; run < kRuns && !wrong; ++run) {
				const auto value = slots[i]->Find(runs[run]);
				found += bool(value);
				wrong = (value ? *value : 0) != model[i][run] || slots[i]->Holds(runs[run]) != (model[i][run] != 0);
				if (wrong) std::printf("BUG pgraph-runslots: expected %d at slots %zu run %zu, got %d (seed %llu): %.600s\n", model[i][run], i, run, value ? *value : 0,
					static_cast<unsigned long long>(seed + at), trace.c_str());
			}
			if (wrong) { ++failed; break; }
		}
	}
	if (!found) { std::puts("CONTROL broken: no value was ever found"); return 2; }
	std::puts("CONTROL ok");
	return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IONBF, 0);
	const std::string mode = argc > 1 ? argv[1] : "";
	const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 0x51;
	const uint64_t cases = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 4000;
	try {
		if (mode == "upload") return Upload(seed, cases);
		if (mode == "runslots") return RunSlots(seed, cases);
	} catch (const std::exception& error) {
		std::printf("SETUP failed: %s\n", error.what());
		return 2;
	}
	std::puts("usage: pgraph_cpu <upload|runslots> [seed] [cases]");
	return 2;
}
