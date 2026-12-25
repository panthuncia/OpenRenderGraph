#pragma once

#include <rhi.h>

#include <iterator>

namespace org::capture {

// A format's name, as in rhi::Format.
inline const char* FormatName(uint32_t format) noexcept {
	static constexpr const char* kNames[]{
		"Unknown", "R32G32B32A32_Typeless", "R32G32B32A32_Float", "R32G32B32A32_UInt", "R32G32B32A32_SInt", "R32G32B32_Typeless",
		"R32G32B32_Float", "R32G32B32_UInt", "R32G32B32_SInt", "R16G16B16A16_Typeless", "R16G16B16A16_Float", "R16G16B16A16_UNorm",
		"R16G16B16A16_UInt", "R16G16B16A16_SNorm", "R16G16B16A16_SInt", "R32G32_Typeless", "R32G32_Float", "R32G32_UInt", "R32G32_SInt",
		"R10G10B10A2_Typeless", "R10G10B10A2_UNorm", "R10G10B10A2_UInt", "R11G11B10_Float", "R8G8B8A8_Typeless", "R8G8B8A8_UNorm",
		"R8G8B8A8_UNorm_sRGB", "R8G8B8A8_UInt", "R8G8B8A8_SNorm", "R8G8B8A8_SInt", "R16G16_Typeless", "R16G16_Float", "R16G16_UNorm",
		"R16G16_UInt", "R16G16_SNorm", "R16G16_SInt", "R32_Typeless", "D32_Float", "R32_Float", "R32_UInt", "R32_SInt", "R8G8_Typeless",
		"R8G8_UNorm", "R8G8_UInt", "R8G8_SNorm", "R8G8_SInt", "R16_Typeless", "R16_Float", "R16_UNorm", "R16_UInt", "R16_SNorm", "R16_SInt",
		"R8_Typeless", "R8_UNorm", "R8_UInt", "R8_SNorm", "R8_SInt", "BC1_Typeless", "BC1_UNorm", "BC1_UNorm_sRGB", "BC2_Typeless", "BC2_UNorm",
		"BC2_UNorm_sRGB", "BC3_Typeless", "BC3_UNorm", "BC3_UNorm_sRGB", "BC4_Typeless", "BC4_UNorm", "BC4_SNorm", "BC5_Typeless", "BC5_UNorm",
		"BC5_SNorm", "B8G8R8A8_Typeless", "B8G8R8A8_UNorm", "B8G8R8A8_UNorm_sRGB", "BC6H_Typeless", "BC6H_UF16", "BC6H_SF16", "BC7_Typeless",
		"BC7_UNorm", "BC7_UNorm_sRGB", "R24G8_Typeless", "D24_UNorm_S8_UInt", "R24_UNorm_X8_Typeless", "R32G8X24_Typeless",
		"D32_Float_S8X24_UInt", "R32_Float_X8X24_Typeless", "D16_UNorm", "B8G8R8X8_Typeless", "B8G8R8X8_UNorm", "B8G8R8X8_UNorm_sRGB",
		"A8_UNorm", "B5G6R5_UNorm", "B5G5R5A1_UNorm", "B4G4R4A4_UNorm", "R9G9B9E5_SharedExp",
	};
	static_assert(std::size(kNames) == static_cast<size_t>(rhi::kLastFormat) + 1);
	return format < std::size(kNames) ? kNames[format] : "?";
}

}  // namespace org::capture
