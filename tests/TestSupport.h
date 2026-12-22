#pragma once

// OpenRenderGraph's test assertions, one report format for every test: "FAIL <file>:<line>: <what failed>".

#include <chrono>
#include <cstdio>
#include <cstdlib>

#define ORG_TEST_REPORT(what) std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, what)

// In a function returning int (0: passed): returns the failing line.
#define CHECK(...) do { if (!(__VA_ARGS__)) { ORG_TEST_REPORT(#__VA_ARGS__); return __LINE__; } } while (false)

// Anywhere (lambdas, void functions): ends the test.
#define ENSURE(...) do { if (!(__VA_ARGS__)) { ORG_TEST_REPORT(#__VA_ARGS__); std::abort(); } } while (false)

// In a function returning int: returns 1, with a description of what failed.
#define REQUIRE(condition, message) do { if (!(condition)) { ORG_TEST_REPORT(message); return 1; } } while (false)

namespace org::test {

// How long a test waits for what another thread does, before it fails. On a busy PC that thread may get no time for seconds, so a
// number of rounds says nothing: `for (const Deadline deadline; !done() && !deadline.Passed();)`.
class Deadline {
public:
    bool Passed() const { return std::chrono::steady_clock::now() >= m_end; }
private:
    std::chrono::steady_clock::time_point m_end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
};

} // namespace org::test
