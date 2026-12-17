#pragma once

// Names and priorities for the threads ORG and its modules start. The OS sees the name (debuggers, profilers, a CPU
// census) and the priority. Both do nothing where the platform has neither.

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

} // namespace org
