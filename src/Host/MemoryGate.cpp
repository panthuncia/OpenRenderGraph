// org::memory: the wait for device memory.
#include "OpenRenderGraph/MemoryGate.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <limits>

#include <rhi_freed_memory.h>
#include <spdlog/spdlog.h>

namespace org::memory {

namespace {

GateHost g_host;

// A turn for each need, so that one waiting thread of each at a time asks the driver. What the host can't do without must not queue
// behind a thousand textures.
std::array<std::mutex, 2> g_turns;
// The load in which a dispensable wait ended without memory, plus one.
std::atomic<uint64_t> g_gaveUpIn{0};

uint64_t ThisLoad() noexcept { return (g_host.load ? g_host.load() : 0) + 1; }

double MiB(uint64_t bytes) noexcept { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

} // namespace

bool MemoryPatience::Refused(uint64_t freedBefore, uint64_t bytes, Clock::time_point now) noexcept {
	if (m_tries++ == 0) {
		m_start = m_lastFreed = now;
	} else if (freedBefore > m_freed) {
		m_lastFreed = now;
	}
	m_freed = freedBefore;
	m_waitsFor = freedBefore + (std::max)(bytes, uint64_t{1});
	m_retryAt = now + kRetry;
	if (m_hopeless) return false;
	if (m_need == Need::CanDoWithout) return now - m_start < kNothingFreed;
	return now - m_lastFreed < kNothingFreed && now - m_start < kMostForMust;
}

void SetGateHost(const GateHost& host) noexcept { g_host = host; }

Shortage::Shortage(uint64_t bytes) noexcept
	: m_bytes(static_cast<int64_t>((std::min)(bytes, static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())))) {
	if (g_host.wanted && m_bytes) g_host.wanted(m_bytes);
}

Shortage::~Shortage() {
	if (g_host.wanted && m_bytes) g_host.wanted(-m_bytes);
}

std::string DescribeFree() { return g_host.describe ? g_host.describe() : std::string("unknown"); }

void MemoryWait::Trying() noexcept { m_freedBefore = rhi::FreedMemoryBytes(); }

void MemoryWait::Refused(const OutOfMemory& refusal) {
	if (!m_patience) {
		if (!g_host.mayWait || !g_host.mayWait(m_need)) {
			if (m_relieved || !g_host.relieve) GiveUp(refusal);
			m_relieved = true;
			g_host.relieve();
			return;
		}
		spdlog::warn("[Memory] no memory for {}: waiting for some to come free ({}). Free: {}", m_what, refusal.what(), DescribeFree());
		m_shortage.emplace(refusal.bytes);
		m_turn = std::unique_lock(g_turns[static_cast<size_t>(m_need)]);
		// Read behind the turn: the one before may have given up.
		m_patience.emplace(m_need, g_gaveUpIn.load(std::memory_order_relaxed) == ThisLoad());
	}
	if (!m_patience->Refused(m_freedBefore, refusal.bytes, MemoryPatience::Clock::now())) GiveUp(refusal);
	(void)rhi::WaitForFreedMemory(m_patience->WaitsFor(), MemoryPatience::kRetry);
}

void MemoryWait::GiveUp(const OutOfMemory& refusal) {
	const auto waited = m_patience ? m_patience->Waited(MemoryPatience::Clock::now()).count() : 0;
	const auto text = std::format("{}. {:.1f} MiB were asked for, and not enough came free in {} ms. Free: {}", refusal.what(), MiB(refusal.bytes), waited,
		DescribeFree());
	if (m_patience) {
		if (m_need == Need::CanDoWithout) g_gaveUpIn.store(ThisLoad(), std::memory_order_relaxed);
		spdlog::error("[Memory] no memory for {}: {}", m_what, text);
	}
	m_patience.reset();
	throw OutOfMemory(text, refusal.bytes);
}

void MemoryWait::Made() noexcept {
	if (!m_patience) return;
	if (m_need == Need::CanDoWithout) g_gaveUpIn.store(0, std::memory_order_relaxed);
	try {
		spdlog::info("[Memory] {} has its memory after {} ms", m_what, m_patience->Waited(MemoryPatience::Clock::now()).count());
	} catch (...) {
	}
}

} // namespace org::memory
