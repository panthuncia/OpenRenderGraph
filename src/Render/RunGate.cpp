#include "Render/RunGate.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <span>
#include <vector>

#include "OpenRenderGraph/Runtime.h"

namespace org {

namespace {
// Every live gate, by slot. A gate takes a slot when it is made. When it dies it frees the slot, which bumps the slot's
// generation. The touched lists name a gate by slot and generation, so a walk can tell that a gate died after it was listed,
// without the gate taking itself out of every list.
// GatesMutex guards the table. The walks (CopyOpenAll, ClearOpenAll) hold it while they use the gates they found, so none dies
// under them. Opens and closes take no lock: the caller holds a reference to the gate.
std::mutex& GatesMutex() {
	static auto* mutex = new std::mutex;
	return *mutex;
}
struct GateSlot {
	const RunGate* gate = nullptr;
	uint32_t generation = 0;
};
std::vector<GateSlot>& Gates() {
	static auto* gates = new std::vector<GateSlot>;
	return *gates;
}
std::vector<uint32_t>& FreeGateSlots() {
	static auto* slots = new std::vector<uint32_t>;
	return *slots;
}
// Per lease index, the gates opened since the last ClearOpenAll, so a copy moves only those. A gate is listed once (its
// m_listed flag). Only the thread that holds the lease's write window uses a list (the ownership rule in LatchBlock's class
// comment), so no lock guards it. The array is fixed, so it never moves under a writer of another lease.
std::vector<RunGate::Listed>& Touched(uint32_t lease) {
	static auto* touched = new std::array<std::vector<RunGate::Listed>, Runtime::kMaxSlots>;
	return (*touched)[lease];
}
// Under GatesMutex: whether the listed gate is still the one alive in its slot.
bool Alive(const RunGate::Listed& listed) {
	return listed.slot < Gates().size() && Gates()[listed.slot].generation == listed.generation;
}
}

std::shared_ptr<LatchBlock> RunGate::CreateLatch(std::string_view name, uint32_t entries, std::string* error) {
	const auto fail = [&](const char* reason) -> std::shared_ptr<LatchBlock> {
		if (error) *error = reason;
		return nullptr;
	};
	if (!entries) return fail("no entries");
	const auto* runtime = Runtime::Current();
	if (!runtime || !runtime->Arena()) return fail("no runtime");
	// A run's region is zeroed when allocated, so every run starts closed.
	return LatchBlock::Create(std::string(name), entries * kEntryBytes);
}

RunGate::RunGate(std::shared_ptr<LatchBlock> latch, uint32_t entries)
	: m_latch(std::move(latch)), m_entries(entries), m_words((entries + 63) / 64) {
	m_blocks = std::make_unique<std::atomic<Block*>[]>((Runtime::kMaxSlots + kBlockLeases - 1) / kBlockLeases);
	MakeBlock(0);
	const std::lock_guard lock(GatesMutex());
	auto& gates = Gates();
	auto& free = FreeGateSlots();
	if (free.empty()) {
		m_slot = static_cast<uint32_t>(gates.size());
		gates.emplace_back();
	} else {
		m_slot = free.back();
		free.pop_back();
	}
	gates[m_slot].gate = this;
	m_slotGeneration = gates[m_slot].generation;
}

RunGate::~RunGate() {
	// The touched lists may still name the gate. A walk skips it once its slot's generation moved on.
	const std::lock_guard lock(GatesMutex());
	auto& slot = Gates()[m_slot];
	slot.gate = nullptr;
	++slot.generation;
	FreeGateSlots().push_back(m_slot);
	for (uint32_t i = 0; i < (Runtime::kMaxSlots + kBlockLeases - 1) / kBlockLeases; ++i) delete m_blocks[i].load(std::memory_order_acquire);
}

RunGate::Block& RunGate::MakeBlock(uint32_t lease) const {
	auto& place = m_blocks[lease / kBlockLeases];
	if (auto* block = place.load(std::memory_order_acquire)) return *block;
	auto made = std::make_unique<Block>();
	made->open = std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(kBlockLeases) * m_words);
	// The writer of another lease of this block may make it too. The first one stays.
	Block* found = nullptr;
	if (place.compare_exchange_strong(found, made.get(), std::memory_order_acq_rel, std::memory_order_acquire)) return *made.release();
	return *found;
}

bool RunGate::IsListed(uint32_t lease) const noexcept {
	const auto* block = FindBlock(lease);
	return block && block->listed[lease % kBlockLeases].load(std::memory_order_relaxed);
}

void RunGate::CopyOpenAll(const RunRef& from, const RunRef& to) {
	if (from.lease >= Runtime::kMaxSlots || to.lease >= Runtime::kMaxSlots || from.lease == to.lease) return;
	const std::lock_guard lock(GatesMutex());
	auto& target = Touched(to.lease);
	const auto& source = Touched(from.lease);
	// A gate open in the target's last run but not in the source is copied closed.
	for (const auto& listed : target) {
		if (!Alive(listed)) continue;
		const auto* gate = listed.gate;
		if (!gate->IsListed(from.lease)) gate->CopyOpen(from, to);
		gate->MakeBlock(to.lease).listed[to.lease % kBlockLeases].store(false, std::memory_order_relaxed);
	}
	target.clear();
	for (const auto& listed : source) {
		if (!Alive(listed)) continue;
		listed.gate->CopyOpen(from, to);
		listed.gate->MakeBlock(to.lease).listed[to.lease % kBlockLeases].store(true, std::memory_order_relaxed);
		target.push_back(listed);
	}
}

void RunGate::ClearOpenAll(const RunRef& run) {
	if (run.lease >= Runtime::kMaxSlots) return;
	const std::lock_guard lock(GatesMutex());
	auto& touched = Touched(run.lease);
	for (const auto& listed : touched) {
		if (!Alive(listed)) continue;
		const auto* gate = listed.gate;
		auto* block = gate->FindBlock(run.lease);
		if (!block) continue;
		auto* row = gate->Row(*block, run.lease);
		for (uint32_t i = 0; i < gate->m_words; ++i) row[i].store(0, std::memory_order_release);
		block->listed[run.lease % kBlockLeases].store(false, std::memory_order_relaxed);
	}
	touched.clear();
}

void RunGate::Write(const RunRef& run, uint32_t entry, const std::array<uint32_t, 4>& words, bool work) const {
	if (entry >= m_entries) return;
	m_latch->Write(run, Offset(entry), std::as_bytes(std::span(words)));
	if (run.lease >= Runtime::kMaxSlots) return;
	auto* block = FindBlock(run.lease);
	if (!block) {
		if (!work) return;
		block = &MakeBlock(run.lease);
	}
	auto& word = Row(*block, run.lease)[entry / 64];
	const uint64_t bit = uint64_t{1} << (entry % 64);
	// Only this thread writes the lease's words (the ownership rule), so a load and a store replace a locked read-modify-write.
	// Readers on other threads (IsOpen) read after the window closes, and the hand-off that follows orders them.
	const uint64_t old = word.load(std::memory_order_relaxed);
	if (work) {
		if (old & bit) return;
		word.store(old | bit, std::memory_order_release);
		// Listed already, unless this is the gate's first opening at the lease since its clear.
		auto& isListed = block->listed[run.lease % kBlockLeases];
		if (!isListed.load(std::memory_order_relaxed)) {
			Touched(run.lease).push_back(Listed{this, m_slot, m_slotGeneration});
			isListed.store(true, std::memory_order_relaxed);
		}
	} else if (old & bit) {
		word.store(old & ~bit, std::memory_order_release);
	}
}

void RunGate::Close(const RunRef& run) const {
	// Only what was opened is cleared in a staging run, so the stage's copy moves only the entries opened since.
	m_latch->Zero(run);
	if (run.lease >= Runtime::kMaxSlots) return;
	auto* block = FindBlock(run.lease);
	if (!block) return;
	auto* row = Row(*block, run.lease);
	for (uint32_t i = 0; i < m_words; ++i) row[i].store(0, std::memory_order_release);
}

void RunGate::CopyOpen(const RunRef& from, const RunRef& to) const {
	if (from.lease >= Runtime::kMaxSlots || to.lease >= Runtime::kMaxSlots || from.lease == to.lease) return;
	auto* source = FindBlock(from.lease);
	auto* target = FindBlock(to.lease);
	if (!target) {
		if (!source) return;
		target = &MakeBlock(to.lease);
	}
	const auto* sourceRow = source ? Row(*source, from.lease) : nullptr;
	auto* targetRow = Row(*target, to.lease);
	for (uint32_t i = 0; i < m_words; ++i)
		targetRow[i].store(sourceRow ? sourceRow[i].load(std::memory_order_acquire) : 0, std::memory_order_release);
}

bool RunGate::IsOpen(const RunRef& run, uint32_t entry) const {
	if (entry >= m_entries || run.lease >= Runtime::kMaxSlots) return true;
	auto* block = FindBlock(run.lease);
	if (!block) return false;
	const auto word = Row(*block, run.lease)[entry / 64].load(std::memory_order_acquire);
	return ((word >> (entry % 64)) & 1) != 0;
}

void RunGate::OpenDispatch(const RunRef& run, uint32_t entry, uint32_t x, uint32_t y, uint32_t z) const {
	Write(run, entry, {x, y, z, 0}, x && y && z);
}

void RunGate::OpenDraw(const RunRef& run, uint32_t entry, uint32_t vertices, uint32_t instances) const {
	Write(run, entry, {vertices, instances, 0, 0}, vertices && instances);
}

} // namespace org
