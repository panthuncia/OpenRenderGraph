// Fails when a header that many files include reaches one that is edited often (no device).
//
// Reads the include lines under the include root given as the argument, whether or not a condition would skip them, and prints
// the chain of includes that leads to a forbidden header.

#include <algorithm>
#include <array>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;

// Included by most files that declare passes or own resources.
constexpr std::array<std::string_view, 5> kWide{
	"RenderPasses/Base/TypedRenderGraphPass.h",
	"Render/LatchBlock.h",
	"Resources/Buffers/Buffer.h",
	"Resources/ExternalTextureResource.h",
	"OpenRenderGraph/EpochRecordings.h",
};
// The graph's and the host's classes.
constexpr std::array<std::string_view, 3> kClasses{
	"Render/RenderGraph/RenderGraph.h",
	"OpenRenderGraph/GraphHost.h",
	"OpenRenderGraph/Host/GraphHostClass.h",
};

std::string Text(const fs::path& a_path) { return a_path.lexically_normal().generic_string(); }

// The headers a file includes that exist under the root or beside the file, as paths relative to the root.
std::vector<std::string> Includes(const fs::path& a_root, const std::string& a_header) {
	std::vector<std::string> found;
	std::ifstream file(a_root / a_header);
	for (std::string line; std::getline(file, line);) {
		const auto hash = line.find_first_not_of(" \t");
		if (hash == std::string::npos || line[hash] != '#') continue;
		const auto word = line.find_first_not_of(" \t", hash + 1);
		if (word == std::string::npos || line.compare(word, 7, "include") != 0) continue;
		const auto open = line.find_first_of("<\"", word + 7);
		if (open == std::string::npos) continue;
		const auto close = line.find_first_of(">\"", open + 1);
		if (close == std::string::npos) continue;
		const auto name = line.substr(open + 1, close - open - 1);
		for (const auto& candidate : {fs::path(a_header).parent_path() / name, fs::path(name)}) {
			const auto text = Text(candidate);
			if (!fs::is_regular_file(a_root / text)) continue;
			found.push_back(text);
			break;
		}
	}
	return found;
}

bool Forbidden(const std::string& a_header) {
	return std::ranges::contains(kClasses, std::string_view(a_header)) || a_header.ends_with("Impl.h") || a_header.starts_with("../");
}

// Whether the header reaches none it must not. Prints the chain to each one it does.
bool Check(const fs::path& a_root, const std::string& a_header) {
	if (!fs::is_regular_file(a_root / a_header)) {
		std::printf("FAILED: %s is missing\n", a_header.c_str());
		return false;
	}
	bool ok = true;
	std::map<std::string, std::string> from{{a_header, {}}};
	std::deque<std::string> open{a_header};
	while (!open.empty()) {
		const auto header = std::move(open.front());
		open.pop_front();
		for (const auto& next : Includes(a_root, header)) {
			if (!from.emplace(next, header).second) continue;
			if (!Forbidden(next)) {
				open.push_back(next);
				continue;
			}
			ok = false;
			std::string chain = next;
			for (auto step = header; !step.empty(); step = from.at(step)) chain = step + "\n    -> " + chain;
			std::printf("FAILED: %s reaches %s:\n    %s\n", a_header.c_str(), next.c_str(), chain.c_str());
		}
	}
	return ok;
}
}  // namespace

int main(int argc, char** argv) {
	if (argc < 2) {
		std::printf("usage: HeaderReachTests <include root>\n");
		return 2;
	}
	const fs::path root = argv[1];
	// The walk finds what it looks for: the umbrella does reach the classes.
	const auto umbrella = Includes(root, "OpenRenderGraph/GraphHost.h");
	if (!std::ranges::contains(umbrella, std::string(kClasses[0])) || !std::ranges::contains(umbrella, std::string(kClasses[2]))) {
		std::printf("FAILED: OpenRenderGraph/GraphHost.h does not include the graph and the host\n");
		return 1;
	}
	std::vector<std::string> headers(kWide.begin(), kWide.end());
	headers.emplace_back("Render/RenderGraph/RenderGraphTypes.h");
	for (const auto& entry : fs::directory_iterator(root / "OpenRenderGraph/Host"))
		headers.push_back(Text(fs::relative(entry.path(), root)));
	bool ok = true;
	for (const auto& header : headers) ok = Check(root, header) && ok;
	if (ok) std::printf("%zu headers reach neither the graph's nor the host's class\n", headers.size());
	return ok ? 0 : 1;
}
