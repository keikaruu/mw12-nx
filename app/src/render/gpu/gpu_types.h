// MW12 renderer: the GPU seam's API-neutral types (docs/d1-gpu-seam.md, docs/d2-deko3d-backend.md).
#pragma once

#include <cstdint>

#include <rex/ui/vulkan/api.h>  // VkFormat and friends: the seam's vocabulary for formats and states

namespace mw12::render::gpu {

// One mip level (all its layers) of a buffer -> image copy (texture uploads).
struct BufferImageLevel {
  uint64_t buffer_offset;
  uint32_t row_texels, rows;  // the buffer's row length and image height, in texels
  uint32_t level, layers;
  uint32_t width, height, depth;
};

// Image aspects (the bits match VkImageAspectFlags).
using Aspects = uint32_t;
constexpr Aspects kColor = 1, kDepth = 2, kStencil = 4, kDepthStencil = kDepth | kStencil;

// A draw's fixed-function state: the renderer's pipeline key without its shaders. Enumerations hold Vulkan's values
// (the seam's vocabulary for now; deko3d maps them); blending is the guest's RB_BLENDCONTROL per target.
struct PipelineState {
  uint8_t topology, primitive_restart, cull_mode, front_face_cw;
  uint8_t depth_test, depth_write, depth_compare, stencil_test;
  uint32_t stencil_front, stencil_back;  // fail | pass << 3 | depth_fail << 6 | compare << 9
  uint8_t color_count, depth_bias, depth_clamp;
  VkFormat color_formats[4];
  VkFormat depth_format;
  uint32_t blend[4];     // RB_BLENDCONTROL, 0 = blending off
  uint32_t write_masks;  // 4 bits per target
  uint8_t attribute_count, binding_count;
  struct Attribute {
    uint8_t binding;
    uint16_t offset;
    VkFormat format;
  } attributes[16];
  uint16_t strides[16];
};

// Resources (D2b). Formats and sampler modes are Vulkan's values (the vocabulary); each backend maps them.
enum class ImageKind : uint8_t { k2D, k3D, kCube };  // cube: 2D with 6 layers
namespace usage {
constexpr uint32_t kSampled = 1, kRender = 2, kDepthStencil = 4, kCopySrc = 8, kCopyDst = 16, kStorage = 32;
}
struct ImageDesc {
  ImageKind kind = ImageKind::k2D;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 1, height = 1, depth = 1, levels = 1, layers = 1;
  uint32_t usage = 0;
};
enum class ViewKind : uint8_t { k2D, k3D, kCube };
// Swizzle selects: 0-3 the components (R, G, B, A), 4 zero, 5 one (the Xenos texture fetch's selects).
struct ViewDesc {
  ViewKind kind = ViewKind::k2D;
  VkFormat format = VK_FORMAT_UNDEFINED;
  Aspects aspects = kColor;
  uint32_t levels = 1, layers = 1;
  uint8_t swizzle[4] = {0, 1, 2, 3};
  // From a Xenos swizzle word (3 bits per component).
  void SetSwizzle(uint32_t xenos) {
    for (uint32_t c = 0; c < 4; ++c) swizzle[c] = uint8_t((xenos >> (c * 3)) & 7) > 5 ? 5 : uint8_t((xenos >> (c * 3)) & 7);
  }
};
struct SamplerDesc {
  bool mag_linear = true, min_linear = true, mip_linear = false;
  VkSamplerAddressMode address[3] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                     VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
  float min_lod = 0.0f, max_lod = VK_LOD_CLAMP_NONE, lod_bias = 0.0f;
  float max_anisotropy = 1.0f;  // 1: off
  VkBorderColor border = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
};

// A clear value, a rectangle and a viewport as the seam takes them (the Vulkan structures' layouts).
union ClearValue {
  float color[4];
  struct {
    float depth;
    uint32_t stencil;
  } depth_stencil;
};
struct Rect {
  int32_t x, y;
  uint32_t width, height;
};
struct Viewport {
  float x, y, width, height, min_depth, max_depth;
};

}  // namespace mw12::render::gpu
