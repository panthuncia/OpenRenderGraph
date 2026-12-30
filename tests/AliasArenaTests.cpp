// When the memory of an alias pool that no graph places into goes (PersistentAliasArena). No device: the pools here have no memory.
#include "Render/RenderGraph/PersistentAliasArena.h"
#include "TestSupport.h"

#include <cstdio>
#include <cstdlib>

using org::PersistentAliasArena;

int main() {
	constexpr uint64_t frames = 120;
	const int first = 0, second = 0, third = 0;  // three graphs, by address
	PersistentAliasArena arena;
	auto& pool = arena.pools[1];

	// The last graph placed into it is destroyed, and no graph is planned after that. The pool must still go.
	pool.required[&first] = 1024;
	ENSURE(!pool.IdleFor(&second, 5000, frames));
	arena.Forget(&first);
	for (uint64_t frame = 5001; frame < 5001 + frames; ++frame) ENSURE(!pool.IdleFor(&second, frame, frames));
	ENSURE(pool.IdleFor(&second, 5001 + frames, frames));

	// Each graph counts its own frames: an older graph's higher number is no idle time.
	pool.required[&first] = 1024;
	ENSURE(!pool.IdleFor(&third, 1, frames));
	pool.required.erase(&first);
	ENSURE(!pool.IdleFor(&third, 2, frames));
	ENSURE(!pool.IdleFor(&second, 9000, frames));
	// The graph that counted ends: another one starts again.
	arena.Forget(&third);
	ENSURE(!pool.IdleFor(&second, 9001, frames));
	ENSURE(!pool.IdleFor(&second, 9000 + frames, frames));
	ENSURE(pool.IdleFor(&second, 9001 + frames, frames));

	// Placed into again in between: the idle time starts anew.
	pool.required[&first] = 1024;
	ENSURE(!pool.IdleFor(&second, 9200, frames));
	pool.required.erase(&first);
	ENSURE(!pool.IdleFor(&second, 9201, frames));
	ENSURE(pool.IdleFor(&second, 9201 + frames, frames));
	std::puts("Alias arena tests passed");
}
