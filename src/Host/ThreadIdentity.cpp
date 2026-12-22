#include "OpenRenderGraph/ThreadIdentity.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

namespace org {

void NameCurrentThread(const wchar_t* name) noexcept {
#if defined(_WIN32)
	SetThreadDescription(GetCurrentThread(), name);
#else
	(void)name;
#endif
}

#if defined(_WIN32)
namespace {
int NativePriority(ThreadPriority priority) noexcept {
	switch (priority) {
	case ThreadPriority::Lowest: return THREAD_PRIORITY_LOWEST;
	case ThreadPriority::BelowNormal: return THREAD_PRIORITY_BELOW_NORMAL;
	case ThreadPriority::AboveNormal: return THREAD_PRIORITY_ABOVE_NORMAL;
	case ThreadPriority::Normal: break;
	}
	return THREAD_PRIORITY_NORMAL;
}
} // namespace
#endif

void SetCurrentThreadPriority(ThreadPriority priority) noexcept {
#if defined(_WIN32)
	SetThreadPriority(GetCurrentThread(), NativePriority(priority));
#else
	(void)priority;
#endif
}

void SetPriorityOfThread(uint32_t number, ThreadPriority priority) noexcept {
#if defined(_WIN32)
	if (const HANDLE thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, number)) {
		SetThreadPriority(thread, NativePriority(priority));
		CloseHandle(thread);
	}
#else
	(void)number;
	(void)priority;
#endif
}

uint32_t CurrentThreadNumber() noexcept {
#if defined(_WIN32)
	return static_cast<uint32_t>(GetCurrentThreadId());
#else
	// One address per thread, folded to 32 bits. Never 0.
	static thread_local const char tag = 0;
	const auto address = reinterpret_cast<uintptr_t>(&tag);
	return static_cast<uint32_t>(address ^ (address >> 32)) | 1u;
#endif
}

} // namespace org
