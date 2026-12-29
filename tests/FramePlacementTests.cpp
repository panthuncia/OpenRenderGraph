// Frame placement without a device: how a layout matches uses across epochs and keeps places (FramePlacementVersion), and when
// the host proposes one (FramePlacement). No block memory is acquired here.
// Run by PersistentVulkanHostTests' "placement" mode, before its device part.
#include "Render/RenderGraph/FramePlacement.h"
#include "../src/Host/FramePlacement.h"
#include "TestSupport.h"
#include "TestTaskService.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

namespace {
constexpr uint64_t kMB = 1024ull * 1024ull;

org::PlacementUse Use(uint64_t key, uint64_t objectId, uint32_t first, uint32_t last, uint64_t size = 4 * kMB) {
	org::PlacementUse use;
	use.key = key;
	use.objectId = objectId;
	use.name = "test.resource";
	use.firstRank = first;
	use.lastRank = last;
	use.firstUseWrites = true;
	use.writeGuaranteed = true;
	use.eligible = true;
	use.size = size;
	use.alignment = 65536;
	use.memoryClass = 1;
	use.backendMask = 1;
	return use;
}

std::shared_ptr<const org::PlacementSummary> Summary(uint32_t epoch, uint32_t ranks, std::vector<org::PlacementUse> uses) {
	org::PlacementSummary summary;
	summary.epoch = epoch;
	summary.rankCount = ranks;
	summary.memory = org::PlacementMemory::SharedArena;
	summary.uses = std::move(uses);
	summary.Finish();
	return std::make_shared<const org::PlacementSummary>(std::move(summary));
}

org::FramePlacementInputs Inputs(std::vector<std::shared_ptr<const org::PlacementSummary>> summaries) {
	org::FramePlacementInputs inputs;
	inputs.epochOrder = {1, 2};
	inputs.summaries = std::move(summaries);
	return inputs;
}

// No two placed resources share bytes while both live, and every one lies inside its block at its alignment.
bool Sound(const org::FramePlacementVersion& version) {
	const auto& entries = version.Entries();
	for (size_t i = 0; i < entries.size(); ++i) {
		const auto& a = entries[i];
		if (!a.placed) continue;
		if (a.offset % a.alignment || a.offset + a.size > version.Blocks()[a.block].capacity) return false;
		for (size_t j = 0; j < i; ++j) {
			const auto& b = entries[j];
			if (b.placed && a.block == b.block && a.frameFirst <= b.frameLast && b.frameFirst <= a.frameLast && a.offset < b.offset + b.size
				&& b.offset < a.offset + a.size)
				return false;
		}
	}
	return true;
}

// How many resources both versions place, and place differently.
size_t Moved(const org::FramePlacementVersion& from, const org::FramePlacementVersion& to) {
	size_t moved = 0;
	for (const auto& entry : to.Entries()) {
		const auto* was = entry.placed ? from.Find(entry.key, entry.uses.front().epoch) : nullptr;
		if (was && was->placed && (was->offset != entry.offset || from.Blocks()[was->block].poolID != to.Blocks()[entry.block].poolID)) ++moved;
	}
	return moved;
}

int TestStablePlacement() {
	using Version = org::FramePlacementVersion;
	const std::vector<org::PlacementUse> one{Use(1, 100, 0, 3, 8 * kMB), Use(2, 101, 2, 5, 4 * kMB), Use(3, 102, 4, 9, 6 * kMB)};
	const std::vector<org::PlacementUse> two{Use(1, 200, 0, 4, 5 * kMB), Use(2, 201, 3, 7, 9 * kMB)};
	const auto compute = [](std::vector<org::PlacementUse> first, std::vector<org::PlacementUse> second,
							 std::shared_ptr<const Version> previous, uint64_t id) {
		auto inputs = Inputs({Summary(1, 10, std::move(first)), Summary(2, 10, std::move(second))});
		inputs.previous = std::move(previous);
		return Version::Compute(inputs, id);
	};
	const std::shared_ptr<const Version> base = compute(one, two, nullptr, 1);
	ENSURE(Sound(*base) && base->Bytes() == base->FreshBytes());
	// The same summaries, and new resources under the same keys: the same places.
	ENSURE(compute(one, two, base, 2)->PlacementHash() == base->PlacementHash());
	auto remade = one;
	for (auto& use : remade) use.objectId += 1000;
	ENSURE(compute(remade, two, base, 2)->PlacementHash() == base->PlacementHash());
	// Another rank that conflicts with nothing.
	auto ranks = one;
	ranks[2].lastRank = 8;
	const auto reranked = compute(ranks, two, base, 2);
	ENSURE(Sound(*reranked) && reranked->PlacementHash() == base->PlacementHash() && reranked->LayoutHash() != base->LayoutHash());
	// One more resource, one less, and one of another size: the others stay.
	auto more = one;
	more.push_back(Use(4, 103, 0, 9, 32 * kMB));
	const auto added = compute(more, two, base, 2);
	ENSURE(Sound(*added) && Moved(*base, *added) == 0 && added->PlacementHash() != base->PlacementHash());
	// It went in a block of its own, so only its epoch changes. Another layout with the same change is the same one.
	ENSURE(added->Blocks().size() == 2 && added->Blocks()[0].poolID == base->Blocks()[0].poolID && added->Blocks()[0].capacity == base->Blocks()[0].capacity);
	ENSURE(added->Bytes() == base->Bytes() + 32 * kMB && added->ChangedEpochs(base.get()) == std::vector<uint32_t>{1});
	ENSURE(compute(more, two, base, 3)->LayoutHash() == added->LayoutHash());
	// Without it again, its block goes and the others are where they were.
	const auto back = compute(one, two, added, 4);
	ENSURE(back->Blocks().size() == 1 && back->PlacementHash() == base->PlacementHash());
	const auto removed = compute({one[1], one[2]}, two, base, 2);
	ENSURE(Sound(*removed) && Moved(*base, *removed) == 0);
	auto sizes = one;
	sizes[0].size = 16 * kMB;
	const auto resized = compute(sizes, two, base, 2);
	ENSURE(Sound(*resized) && Moved(*base, *resized) <= 1);
	for (const auto& entry : resized->Entries())
		ENSURE(entry.objectId == 100 || entry.offset == base->FindObject(entry.objectId)->offset);

	// A gap too large to keep is reported, and packing afresh closes it.
	const std::shared_ptr<const Version> large = compute({Use(1, 100, 0, 9, 256 * kMB), Use(2, 101, 0, 9, 8 * kMB)}, {}, nullptr, 1);
	const bool above = large->FindObject(101)->offset > 0;
	const auto gap = compute({above ? Use(2, 101, 0, 9, 8 * kMB) : Use(1, 100, 0, 9, 256 * kMB)}, {}, large, 2);
	ENSURE(!large->Fragmented() && above && gap->Fragmented() && gap->Bytes() == 264 * kMB && gap->FreshBytes() == 8 * kMB);
	ENSURE(!compute({Use(2, 101, 0, 9, 8 * kMB)}, {}, nullptr, 3)->Fragmented());
	// Emptying its block closes it, and nothing more is to gain then.
	{
		auto inputs = Inputs({Summary(1, 10, {Use(2, 101, 0, 9, 8 * kMB)}), Summary(2, 10, {})});
		inputs.previous = large;
		const std::shared_ptr<const Version> compact = Version::Compact(inputs, 4, 4 * kMB);
		ENSURE(compact && Sound(*compact) && compact->Bytes() == 8 * kMB && compact->Blocks()[0].poolID != large->Blocks()[0].poolID);
		ENSURE(compact->Emptied() == std::vector<uint64_t>{large->Blocks()[0].poolID} && compact->BaseId() == large->Id());
		// The same emptied block again gives the same layout.
		inputs.emptied = compact->Emptied();
		ENSURE(Version::Compute(inputs, 5)->LayoutHash() == compact->LayoutHash());
		inputs.emptied.clear();
		inputs.previous = compact;
		ENSURE(!Version::Compact(inputs, 6, 4 * kMB));
	}

	// Random frames, each a few edits away from the last.
	std::mt19937 random(12345);
	const auto pick = [&](uint32_t below) { return static_cast<uint32_t>(random() % below); };
	for (int frame = 0; frame < 40; ++frame) {
		std::vector<org::PlacementUse> uses[2];
		uint64_t key = 1;
		const auto make = [&](int epoch) {
			const auto first = pick(20);
			auto use = Use(key, key + epoch * 10000, first, first + pick(20 - first), (1 + pick(40)) * kMB / 2);
			use.alignment = pick(4) ? 65536 : 4 * kMB;
			use.memoryClass = static_cast<uint8_t>(1 + pick(3));
			++key;
			return use;
		};
		for (int epoch = 0; epoch < 2; ++epoch)
			for (int i = 0; i < 25; ++i) uses[epoch].push_back(make(epoch));
		const auto run = [&](std::shared_ptr<const Version> previous) {
			auto inputs = Inputs({Summary(1, 20, uses[0]), Summary(2, 20, uses[1])});
			inputs.previous = std::move(previous);
			return Version::Compute(inputs, 1);
		};
		std::shared_ptr<const Version> last = run(nullptr);
		for (int edit = 0; edit < 12; ++edit) {
			auto& list = uses[pick(2)];
			const auto at = pick(static_cast<uint32_t>(list.size()));
			const auto what = pick(4);
			if (what == 0) list.push_back(make(&list == &uses[1]));
			else if (what == 1) list.erase(list.begin() + at);
			else if (what == 2) list[at].size = (1 + pick(40)) * kMB / 2;
			else list[at].lastRank = list[at].firstRank + pick(20 - list[at].firstRank);
			const std::shared_ptr<const Version> next = run(last);
			ENSURE(Sound(*next));
			// Only a change of lifetime can push others out: one that lives longer keeps its place before smaller ones.
			ENSURE(Moved(*last, *next) <= (what == 3 ? 25u : what == 2 ? 1u : 0u));
			last = next;
		}
		// Emptying blocks one at a time ends, and gives memory back each time.
		for (int step = 0; step < 50; ++step) {
			auto inputs = Inputs({Summary(1, 20, uses[0]), Summary(2, 20, uses[1])});
			inputs.previous = last;
			const std::shared_ptr<const Version> next = Version::Compact(inputs, 1, kMB);
			if (!next) break;
			ENSURE(step < 49 && Sound(*next) && next->Bytes() + kMB <= last->Bytes());
			last = next;
		}
		ENSURE(last->Bytes() <= last->FreshBytes() + last->FreshBytes() / 2);
	}
	std::puts("frame placement: resources keep their places");
	return 0;
}
}  // namespace

int TestFramePlacementCompute() {
	if (const int line = TestStablePlacement()) return line;
	// The peak: the first position where the most bytes live, over every epoch, and what lives there.
	{
		const auto version = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {Use(1, 100, 0, 2, 8 * kMB), Use(2, 200, 2, 3, 4 * kMB)}),
				Summary(2, 6, {Use(3, 300, 0, 2, 6 * kMB), Use(4, 400, 2, 4, 16 * kMB), Use(5, 500, 3, 5, 2 * kMB)})}), 1);
		const auto peak = version->PeakOfClass(1);
		ENSURE(peak.bytes == 22 * kMB && version->BytesOfClass(1) >= peak.bytes);
		ENSURE(peak.position == version->Slots()[1].base + 2);
		ENSURE(peak.entries.size() == 2);
		ENSURE(version->Entries()[peak.entries[0]].objectId == 400 && version->Entries()[peak.entries[1]].objectId == 300);
		ENSURE(version->PeakOfClass(3).entries.empty() && version->PeakOfClass(3).bytes == 0);
	}
	// Same keys in two epochs but different identities: two resources, one per epoch. Each is found by its epoch's key.
	{
		const auto version = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {Use(7, 100, 0, 3)}), Summary(2, 4, {Use(7, 200, 0, 3)})}), 1);
		ENSURE(version->Entries().size() == 2);
		const auto* first = version->Find(7, 1);
		const auto* second = version->Find(7, 2);
		ENSURE(first && second && first != second);
		ENSURE(!first->MultiEpoch() && !second->MultiEpoch());
		ENSURE(first->placed && second->placed);
		ENSURE(version->FindObject(100) == first && version->FindObject(200) == second);
		// Never live together (different slots), so they share bytes.
		ENSURE(first->offset == second->offset);
	}
	// One identity in two epochs, under different keys (ordinals differ between the graphs): one resource over both, its
	// contents kept from the first to the second. Only a versioned one is placed.
	{
		const auto versioned = [](org::PlacementUse use) {
			use.versioned = true;
			return use;
		};
		const auto version = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {versioned(Use(7, 100, 2, 3)), Use(8, 300, 0, 1), Use(5, 400, 0, 1)}),
				Summary(2, 4, {versioned(Use(9, 100, 0, 1)), Use(5, 400, 0, 1)})}), 1);
		ENSURE(version->FindObject(400)->MultiEpoch() && !version->FindObject(400)->placed);
		const auto* shared = version->FindObject(100);
		ENSURE(shared && shared->MultiEpoch() && shared->placed);
		ENSURE(version->Find(7, 1) == shared && version->Find(9, 2) == shared && !version->Find(9, 1));
		ENSURE(shared->uses.size() == 2 && shared->uses.front().epoch == 1 && shared->uses.back().epoch == 2);
		// The other resource of epoch 1 ends before the shared one starts: they may share bytes.
		const auto* other = version->FindObject(300);
		ENSURE(other && !other->MultiEpoch());
	}
	// A rebuild that makes an epoch's own resources again (new identities, same keys) keeps the layout. A new object that
	// several epochs share is a new layout.
	{
		const auto before = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {Use(7, 100, 0, 3), Use(8, 500, 0, 1)}), Summary(2, 4, {Use(8, 500, 2, 3)})}), 1);
		const auto rebuilt = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {Use(7, 101, 0, 3), Use(8, 500, 0, 1)}), Summary(2, 4, {Use(8, 500, 2, 3)})}), 2);
		ENSURE(before->LayoutHash() == rebuilt->LayoutHash());
		const auto newShared = org::FramePlacementVersion::Compute(
			Inputs({Summary(1, 4, {Use(7, 100, 0, 3), Use(8, 501, 0, 1)}), Summary(2, 4, {Use(8, 501, 2, 3)})}), 3);
		ENSURE(before->LayoutHash() != newShared->LayoutHash());
		// And the entries are in the same order whatever the identities.
		for (size_t i = 0; i < before->Entries().size(); ++i) ENSURE(before->Entries()[i].key == rebuilt->Entries()[i].key);
	}
	// A summary's hash holds the identities, so a new object under a key makes the host compute again.
	{
		const auto a = Summary(1, 4, {Use(7, 100, 0, 3)});
		const auto b = Summary(1, 4, {Use(7, 101, 0, 3)});
		ENSURE(a->hash != b->hash);
	}
	// Repeated keys in one summary still merge and are not eligible (a graph that gave two candidates one key).
	{
		const auto summary = Summary(1, 4, {Use(7, 100, 0, 1), Use(7, 101, 2, 3)});
		ENSURE(summary->uses.size() == 1 && !summary->uses.front().eligible);
	}
	// The host side: a layout is proposed once the summaries are quiet, and changes nothing until it is adopted.
	{
		org::FramePlacement placement({0, 1, 2, 3}, std::make_shared<org::test::TestTaskService>(1));
		org::FramePlacement::Settings settings;
		settings.enabled = true;
		settings.settle = std::chrono::milliseconds(10);
		settings.missingEpochs = std::chrono::milliseconds(100);
		settings.rest = std::chrono::milliseconds(50);
		settings.compactAfter = std::chrono::milliseconds(0);
		placement.SetSettings(settings);
		placement.SetFrameEpochs({1, 2, 3});
		const auto proposed = [&](int milliseconds) {
			auto found = placement.Proposed();
			for (int wait = 0; wait < milliseconds / 5 && !found; ++wait) {
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
				found = placement.Proposed();
			}
			return found;
		};
		org::PlacementSummary upload;
		upload.epoch = 0;
		upload.Finish();
		placement.Publish(upload);
		placement.Publish(*Summary(1, 4, {Use(7, 100, 0, 3, 64 * kMB)}));
		placement.Publish(*Summary(2, 4, {Use(9, 200, 0, 3)}));
		// Epoch 3 reports nothing, which holds the first one back for a bounded time.
		ENSURE(!placement.Proposed());
		const auto first = proposed(2000);
		ENSURE(first && !placement.Current() && first->Find(7, 1) && first->Find(9, 2) && !first->HasEpoch(3));
		placement.Adopt(first);
		ENSURE(placement.Current() == first && !placement.Proposed());
		// The same uses, or other ranks that move nothing: no proposal.
		placement.Publish(*Summary(2, 6, {Use(9, 200, 2, 5)}));
		ENSURE(!proposed(150) && placement.Current() == first);
		// One more resource of epoch 2, live with the other: only its epoch changes.
		placement.Publish(*Summary(2, 6, {Use(9, 200, 2, 5), Use(10, 201, 0, 5, 80 * kMB)}));
		const auto second = proposed(2000);
		ENSURE(second && second->BaseId() == first->Id() && second->ChangedEpochs(first.get()) == std::vector<uint32_t>{2} && placement.Current() == first);
		ENSURE(!second->ContinuesBase());  // the first layout was in use when epoch 2 reported this
		// Without the large resources there are gaps, and with time to close them a layout that does is proposed.
		placement.Publish(*Summary(1, 4, {Use(8, 101, 0, 3)}));
		placement.Publish(*Summary(2, 6, {Use(9, 200, 2, 5)}));
		placement.Adopt(second);
		const auto third = proposed(2000);
		ENSURE(third && third->Emptied().empty() && third->Fragmented());
		ENSURE(third->ContinuesBase());  // both reports came before the second layout was adopted
		placement.Adopt(third);
		ENSURE(!proposed(150));
		settings.compactAfter = std::chrono::milliseconds(30);
		placement.SetSettings(settings);
		const auto compact = proposed(2000);
		ENSURE(compact && !compact->Emptied().empty() && compact->ContinuesBase() && compact->Bytes() == 4 * kMB);
		// A summary that changes nothing about the places leaves that proposal as it is.
		placement.Publish(*Summary(2, 7, {Use(9, 200, 2, 5)}));
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
		ENSURE(placement.Proposed() && placement.Proposed()->PlacementHash() == compact->PlacementHash());
		placement.Adopt(placement.Proposed());
		ENSURE(!proposed(150) && placement.Current()->Bytes() == 4 * kMB);
		// A versioned resource epoch 1 writes and epoch 2 reads keeps its lifetime over both while epoch 2 doesn't use it.
		const auto versioned = [](org::PlacementUse use) {
			use.versioned = true;
			return use;
		};
		settings.compactAfter = std::chrono::milliseconds(0);
		placement.SetSettings(settings);
		placement.Publish(*Summary(1, 4, {Use(8, 101, 0, 3), versioned(Use(11, 300, 2, 3))}));
		placement.Publish(*Summary(2, 7, {Use(9, 200, 2, 5), versioned(Use(12, 300, 0, 1))}));
		const auto both = proposed(2000);
		ENSURE(both && both->FindObject(300)->placed && both->FindObject(300)->MultiEpoch() && !both->ContinuesBase());
		placement.Adopt(both);
		placement.Publish(*Summary(2, 7, {Use(9, 200, 2, 5)}));
		ENSURE(!proposed(150) && placement.Latest()->FindObject(300)->UseIn(2));
		// Nothing uses it any more: it is out of the layout.
		placement.Publish(*Summary(1, 4, {Use(8, 101, 0, 3)}));
		const auto without = proposed(2000);
		ENSURE(without && !without->FindObject(300));
		// Off: nothing is in use or proposed.
		settings.enabled = false;
		placement.SetSettings(settings);
		ENSURE(!placement.Current() && !placement.Proposed());
	}
	std::puts("frame placement: identities, keys, proposals and adoption");
	return 0;
}
