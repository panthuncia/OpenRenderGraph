#pragma once

#include <filesystem>
#include <string_view>
#include <utility>

#include <rhi_allocator.h>

#if ORG_ENABLE_GPU_LEDGER
#include "OpenRenderGraph/GpuMemoryLedger.h"
#endif

/**
 * How owners of GPU memory and the host talk to the GPU memory ledger (GpuMemoryLedger.h). Without ORG_ENABLE_GPU_LEDGER every
 * function here is empty: no call, no branch and no string is left at the call site.
 */
namespace org::gpu_ledger {

inline constexpr bool kBuilt = ORG_ENABLE_GPU_LEDGER != 0;

/** @brief Installs the ledger the ORG_GPU_LEDGER switch asks for, with its reports in a folder. Call before a device is made. */
inline void Install([[maybe_unused]] const std::filesystem::path& reportDirectory) {
#if ORG_ENABLE_GPU_LEDGER
	if (!reportDirectory.empty()) GpuMemoryLedger::SetReportDirectory(reportDirectory);
	GpuMemoryLedger::Install();
#endif
}

#if ORG_ENABLE_GPU_LEDGER
/**
 * @brief Makes one of each mistake the checks look for, on a small heap of the device, and logs how many kinds the ledger found.
 * Returns that number. Needs level 2 and an idle device.
 */
uint32_t RunSelfTest(rhi::Device& device);
/** @brief RunSelfTest once, when ORG_GPU_LEDGER_SELFTEST asks for it. */
void SelfTestIfAsked(rhi::Device& device);
#else
inline void SelfTestIfAsked(rhi::Device&) noexcept {}
#endif

/**
 * @brief Whether recordings tell the ledger which descriptors their passes read (ORG_GPU_LEDGER_HANDLES). Install decides it, before
 * anything is recorded, and it never changes. Without the ledger it is the constant false, so what it guards is not compiled in.
 */
#if ORG_ENABLE_GPU_LEDGER
inline bool NotesHandles() noexcept { return GpuMemoryLedger::NotesHandles(); }
#else
constexpr bool NotesHandles() noexcept { return false; }
#endif

/** @brief Names the owner of an allocation's bytes, for reports. name: returns the text, and runs only while the ledger is on. */
template<class Name>
void NoteOwner([[maybe_unused]] rhi::ma::Allocation* allocation, [[maybe_unused]] Name&& name) {
#if ORG_ENABLE_GPU_LEDGER
	if (auto* ledger = GpuMemoryLedger::Get()) ledger->NoteAllocationOwner(allocation, std::forward<Name>(name)());
#endif
}

} // namespace org::gpu_ledger
