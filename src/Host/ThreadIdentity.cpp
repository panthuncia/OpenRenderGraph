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

void SetCurrentThreadPriority(ThreadPriority priority) noexcept {
#if defined(_WIN32)
	int value = THREAD_PRIORITY_NORMAL;
	switch (priority) {
	case ThreadPriority::Lowest: value = THREAD_PRIORITY_LOWEST; break;
	case ThreadPriority::BelowNormal: value = THREAD_PRIORITY_BELOW_NORMAL; break;
	case ThreadPriority::Normal: value = THREAD_PRIORITY_NORMAL; break;
	case ThreadPriority::AboveNormal: value = THREAD_PRIORITY_ABOVE_NORMAL; break;
	}
	SetThreadPriority(GetCurrentThread(), value);
#else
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
