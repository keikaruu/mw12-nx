// MW12 renderer: a resolved depth buffer as the color texture the game samples from the same memory.
//
// On the 360 a depth resolve writes 32-bit words (depth << 8 | stencil, the depth 24-bit unorm or 20e4
// float); the game also fetches those words with color formats (k_8_8_8_8: stencil in x, the depth's
// bytes in y, z, w). The host keeps depth in a depth/stencil image, so such a texture is rebuilt here.
//
// Compile: glslangValidator -V -S comp --vn depth_to_color_cs -o depth_to_color_cs.h depth_to_color.cs.glsl
#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0) uniform texture2D depth_image;
layout(set = 0, binding = 1) uniform utexture2D stencil_image;
layout(set = 0, binding = 2, rgba8) uniform writeonly image2D color_image;

layout(push_constant) uniform Push {
  uvec2 size;
  uint float_depth;  // 1: k_24_8_FLOAT (20e4)
} push;

// 20e4: 20-bit mantissa, 4-bit exponent with bias 15, no sign, values in [0, 2).
uint Float32To20e4(float value) {
  value = clamp(value, 0.0, 1.9999998);
  if (value < exp2(-14.0)) {
    return uint(round(value * exp2(34.0)));
  }
  int exponent;
  float fraction = frexp(value, exponent);  // value = fraction * 2^exponent, fraction in [0.5, 1)
  uint mantissa = uint(round((fraction * 2.0 - 1.0) * 1048576.0));
  uint biased = uint(exponent - 1 + 15);
  if (mantissa >= 1048576u) {
    return (biased + 1u) << 20;
  }
  return (biased << 20) | mantissa;
}

void main() {
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= push.size.x || p.y >= push.size.y) {
    return;
  }
  float depth = texelFetch(depth_image, ivec2(p), 0).r;
  uint stencil = texelFetch(stencil_image, ivec2(p), 0).r;
  uint depth24 = push.float_depth != 0u ? Float32To20e4(depth) : uint(round(clamp(depth, 0.0, 1.0) * 16777215.0));
  imageStore(color_image, ivec2(p), unpackUnorm4x8((depth24 << 8) | (stencil & 0xFFu)));
}
