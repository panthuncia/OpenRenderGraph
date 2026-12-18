#pragma once

#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <rhi.h>

namespace org {

enum class BindlessViewKind : uint8_t {
    ShaderResource, UnorderedAccess, NonShaderVisibleUnorderedAccess,
    RenderTarget, DepthStencil, ConstantBuffer
};

struct BindlessViewRequest {
    BindlessViewKind kind = BindlessViewKind::ShaderResource;
    uint32_t variant = UINT32_MAX; // Default view for the requested kind.
    uint32_t mip = 0;
    uint32_t slice = 0;
};

// Value snapshot copied from a published resource version. Slots are immutable
// for that version and their ownership is carried by FrozenExecutionBindings.
struct BindlessResourceViews {
    struct View {
        BindlessViewKind kind{};
        uint32_t variant = UINT32_MAX;
        uint32_t mip = 0;
        uint32_t slice = 0;
        rhi::DescriptorSlot descriptor{};
    };
    rhi::ResourceDesc description{};
    rhi::ClearValue clear{};
    bool hasClear = false;
    uint32_t defaultSrvVariant = UINT32_MAX;
    std::vector<View> views;

    rhi::DescriptorSlot Resolve(BindlessViewRequest request) const {
        if (request.kind == BindlessViewKind::ShaderResource && request.variant == UINT32_MAX)
            request.variant = defaultSrvVariant;
        for (const auto& view : views)
            if (view.kind == request.kind && view.variant == request.variant
                && view.mip == request.mip && view.slice == request.slice)
                return view.descriptor;
        throw std::out_of_range("Declared resource does not publish the requested bindless view; kind="
            + std::to_string(static_cast<uint32_t>(request.kind))
            + " variant=" + std::to_string(request.variant)
            + " mip=" + std::to_string(request.mip)
            + " slice=" + std::to_string(request.slice)
            + "; " + Describe());
    }
    // The resource these views were made for and every view, for an error that has to say why a view is missing: a UAV
    // request on a resource created without RF_AllowUnorderedAccess, or views snapshotted before the resource made them.
    // Kinds are BindlessViewKind values; variant -1 is the kind's default view.
    std::string Describe() const {
        std::string text = "resource type=" + std::to_string(static_cast<uint32_t>(description.type))
            + " flags=0x" + ToHex(static_cast<uint32_t>(description.resourceFlags));
        if (description.type == rhi::ResourceType::Buffer) {
            text += " bytes=" + std::to_string(description.buffer.sizeBytes);
        } else if (description.type != rhi::ResourceType::Unknown) {
            text += " " + std::to_string(description.texture.width) + "x" + std::to_string(description.texture.height)
                + "x" + std::to_string(description.texture.depthOrLayers)
                + " mips=" + std::to_string(description.texture.mipLevels)
                + " format=" + std::to_string(static_cast<uint32_t>(description.texture.format));
        }
        text += "; " + std::to_string(views.size()) + " views (kind:variant:mip:slice)";
        for (const auto& view : views) {
            text += " " + std::to_string(static_cast<uint32_t>(view.kind)) + ":"
                + (view.variant == UINT32_MAX ? std::string("-1") : std::to_string(view.variant)) + ":"
                + std::to_string(view.mip) + ":" + std::to_string(view.slice);
        }
        return text;
    }
    static std::string ToHex(uint32_t value) {
        static constexpr char digits[] = "0123456789abcdef";
        std::string text;
        do { text.insert(text.begin(), digits[value & 0xF]); value >>= 4; } while (value);
        return text;
    }
    uint32_t SliceCount(BindlessViewRequest request) const noexcept {
        if (request.kind == BindlessViewKind::ShaderResource && request.variant == UINT32_MAX)
            request.variant = defaultSrvVariant;
        uint32_t count = 0;
        for (const auto& view : views)
            if (view.kind == request.kind && view.variant == request.variant && view.mip == request.mip)
                count = (std::max)(count, view.slice + 1);
        return count;
    }
};

} // namespace org
