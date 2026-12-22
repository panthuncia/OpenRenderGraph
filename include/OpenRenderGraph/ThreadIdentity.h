#pragma once

// Names and priorities for the threads ORG and its modules start. The OS sees the name (debuggers, profilers, a CPU
// census) and the priority. Both do nothing where the platform has neither.

#include <cstdint>

namespace org {

enum class ThreadPriority {
	Lowest,
	BelowNormal,
	Normal,
	AboveNormal,
};

// Names the calling thread.
void NameCurrentThread(const wchar_t* name) noexcept;

// Sets the calling thread's priority within its process's priority class.
void SetCurrentThreadPriority(ThreadPriority priority) noexcept;

// The same for another thread of this process, by its CurrentThreadNumber. The caller knows that it still runs.
void SetPriorityOfThread(uint32_t number, ThreadPriority priority) noexcept;

// The calling thread's OS id. Never 0, so 0 can mean "no thread".
uint32_t CurrentThreadNumber() noexcept;

} // namespace org
