// MW12 renderer: resolves written back into guest memory (see guest_writeback.h).
//
// The destination layout follows the SDK's GetResolveInfo: the rectangle keeps its coordinates in the
// destination surface, which is tiled with the destination pitch.

#include "tiling.h"
#include "guest_writeback.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <rex/cvar.h>
REXCVAR_DEFINE_INT32(mw12_rgba8_writeback, 0, "MW12",
                     "RGBA8 resolve writes: 0 scalar, 1 grouped, 2 verify grouped against scalar")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_rgba16_writeback, 0, "MW12",
                     "RGBA16 resolve writes: 0 scalar, 1 grouped, 2 verify grouped against scalar")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_d24_writeback, 0, "MW12",
                     "D24 resolve writes: 0 scalar, 1 grouped, 2 verify grouped against scalar")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/system/xmemory.h>

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
namespace texture_util = rex::graphics::texture_util;

namespace {

uint16_t FloatToHalf(float value) {
  // IEEE half with rounding to nearest even, flushing denormals (as the GPU's conversion).
  uint32_t f;
  std::memcpy(&f, &value, 4);
  const uint32_t sign = (f >> 16) & 0x8000;
  int32_t exponent = int32_t((f >> 23) & 0xFF) - 127 + 15;
  uint32_t mantissa = f & 0x7FFFFF;
  if (((f >> 23) & 0xFF) == 0xFF) {
    return uint16_t(sign | 0x7C00 | (mantissa ? 0x200 : 0));
  }
  if (exponent <= 0) {
    return uint16_t(sign);
  }
  if (exponent >= 31) {
    return uint16_t(sign | 0x7BFF);
  }
  uint32_t half = sign | (uint32_t(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return uint16_t(half);
}

uint32_t Float32To20e4(float value) {
  // 20-bit mantissa, 4-bit exponent (bias 15), no sign; values in [0, 2).
  value = std::clamp(value, 0.0f, 1.9999998f);
  if (value < std::ldexp(1.0f, -14)) {
    return uint32_t(std::lround(value * std::ldexp(1.0f, 34)));  // denormal: mantissa / 2^20 * 2^-14
  }
  int exponent;
  const float fraction = std::frexp(value, &exponent);  // value = fraction * 2^exponent, fraction in [0.5, 1)
  const int biased = exponent - 1 + 15;
  uint32_t mantissa = uint32_t(std::lround((fraction * 2.0f - 1.0f) * 1048576.0f));
  if (mantissa >= 1048576) {
    return (uint32_t(biased + 1) << 20);
  }
  return (uint32_t(biased) << 20) | mantissa;
}

struct Texel {
  float c[4];
};

Texel Decode(VkFormat format, const uint8_t* p) {
  Texel t{{0, 0, 0, 1}};
  switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
      for (int i = 0; i < 4; ++i) t.c[i] = float(p[i]) / 255.0f;
      break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
      uint32_t v;
      std::memcpy(&v, p, 4);
      t.c[0] = float(v & 0x3FF) / 1023.0f;
      t.c[1] = float((v >> 10) & 0x3FF) / 1023.0f;
      t.c[2] = float((v >> 20) & 0x3FF) / 1023.0f;
      t.c[3] = float(v >> 30) / 3.0f;
    } break;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16_SFLOAT: {
      const int n = format == VK_FORMAT_R16G16_SFLOAT ? 2 : 4;
      for (int i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, p + i * 2, 2);
        t.c[i] = rex::xenos_half_to_float(h);
      }
      if (n == 2) {
        t.c[2] = 0.0f;
      }
    } break;
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16_SNORM: {
      const int n = format == VK_FORMAT_R16G16_SNORM ? 2 : 4;
      for (int i = 0; i < n; ++i) {
        int16_t v;
        std::memcpy(&v, p + i * 2, 2);
        // A k_16_16(_16_16) render target (fixed point, -32...32) is kept as value / 32.
        t.c[i] = std::max(float(v) / 32767.0f, -1.0f) * 32.0f;
      }
      if (n == 2) {
        t.c[2] = 0.0f;
      }
    } break;
    case VK_FORMAT_R32_SFLOAT:
      std::memcpy(&t.c[0], p, 4);
      t.c[1] = t.c[2] = 0.0f;
      break;
    case VK_FORMAT_R32G32_SFLOAT:
      std::memcpy(&t.c[0], p, 8);
      t.c[2] = 0.0f;
      break;
    default:
      break;
  }
  return t;
}

// std::lround of a non-negative float, without the libm call (on the A57 it was a call per component): in double,
// x + 0.5 is exact, and for x >= 0 rounding half up is rounding half away from zero.
inline uint32_t RoundNonNegative(float x) {
  return uint32_t(double(x) + 0.5);
}

uint32_t PackUnorm(float v, uint32_t bits) {
  const float max_value = float((1u << bits) - 1);
  return RoundNonNegative(std::clamp(v, 0.0f, 1.0f) * max_value);
}

// Encodes into up to 4 dwords; returns the element size in bytes (0: not handled).
uint32_t Encode(uint32_t format, const Texel& t, uint32_t out[4]) {
  switch (format) {
    case 2:  // k_8
      out[0] = PackUnorm(t.c[0], 8);
      return 1;
    case 10:  // k_8_8
      out[0] = PackUnorm(t.c[0], 8) | (PackUnorm(t.c[1], 8) << 8);
      return 2;
    case 6:   // k_8_8_8_8
    case 14:  // k_8_8_8_8_A
    case 50:  // k_8_8_8_8_AS_16_16_16_16
      out[0] = PackUnorm(t.c[0], 8) | (PackUnorm(t.c[1], 8) << 8) | (PackUnorm(t.c[2], 8) << 16) |
               (PackUnorm(t.c[3], 8) << 24);
      return 4;
    case 7:   // k_2_10_10_10
    case 54:  // k_2_10_10_10_AS_16_16_16_16
      out[0] = PackUnorm(t.c[0], 10) | (PackUnorm(t.c[1], 10) << 10) | (PackUnorm(t.c[2], 10) << 20) |
               (PackUnorm(t.c[3], 2) << 30);
      return 4;
    // Resolves write unsigned data for the fixed-point formats (the SDK's xenos.h).
    case 24:  // k_16
      out[0] = PackUnorm(t.c[0], 16);
      return 2;
    case 25:  // k_16_16
      out[0] = PackUnorm(t.c[0], 16) | (PackUnorm(t.c[1], 16) << 16);
      return 4;
    case 26:  // k_16_16_16_16
      out[0] = PackUnorm(t.c[0], 16) | (PackUnorm(t.c[1], 16) << 16);
      out[1] = PackUnorm(t.c[2], 16) | (PackUnorm(t.c[3], 16) << 16);
      return 8;
    case 30:  // k_16_FLOAT
      out[0] = FloatToHalf(t.c[0]);
      return 2;
    case 31:  // k_16_16_FLOAT
      out[0] = FloatToHalf(t.c[0]) | (uint32_t(FloatToHalf(t.c[1])) << 16);
      return 4;
    case 32:  // k_16_16_16_16_FLOAT
      out[0] = FloatToHalf(t.c[0]) | (uint32_t(FloatToHalf(t.c[1])) << 16);
      out[1] = FloatToHalf(t.c[2]) | (uint32_t(FloatToHalf(t.c[3])) << 16);
      return 8;
    case 36:  // k_32_FLOAT
      std::memcpy(&out[0], &t.c[0], 4);
      return 4;
    case 37:  // k_32_32_FLOAT
      std::memcpy(&out[0], &t.c[0], 8);
      return 8;
    case 38:  // k_32_32_32_32_FLOAT
      std::memcpy(&out[0], &t.c[0], 16);
      return 16;
    default:
      return 0;
  }
}

uint32_t Swap32(uint32_t v, uint32_t endian) {
  switch (endian) {
    case 1:
      return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
    case 2:
    case 4:
    case 5:
      return __builtin_bswap32(v);
    case 3:
      return (v << 16) | (v >> 16);
    default:
      return v;
  }
}

void Store(uint8_t* dst, uint32_t words[4], uint32_t bytes, uint32_t endian) {
  if (bytes < 4) {
    // 8/16-bit elements: 8-in-16 swaps the bytes of a 16-bit element; other modes leave them.
    uint16_t v = uint16_t(words[0]);
    if (bytes == 2 && endian == 1) {
      v = uint16_t((v << 8) | (v >> 8));
    }
    std::memcpy(dst, &v, bytes);
    return;
  }
  const uint32_t count = bytes / 4;
  uint32_t swapped[4];
  for (uint32_t i = 0; i < count; ++i) {
    swapped[i] = Swap32(words[i], endian);
  }
  if (endian == 4 && count >= 2) {
    for (uint32_t i = 0; i + 1 < count; i += 2) {
      std::swap(swapped[i], swapped[i + 1]);
    }
  } else if (endian == 5 && count == 4) {
    std::swap(swapped[0], swapped[3]);
    std::swap(swapped[1], swapped[2]);
  }
  std::memcpy(dst, swapped, bytes);
}

uint32_t Log2(uint32_t v) {
  uint32_t r = 0;
  while (v >>= 1) ++r;
  return r;
}

}  // namespace

uint32_t ReadbackBytesPerTexel(VkFormat host_format) {
  switch (host_format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R32G32_SFLOAT:
      return 8;
    default:
      return 0;
  }
}

uint32_t ResolveElementBytes(const ResolveDestination& dest) {
  uint32_t probe[4];
  return dest.depth ? 4 : Encode(dest.format, Texel{{0, 0, 0, 0}}, probe);
}

namespace {

enum class WritebackGroup { kNone, kRgba8, kRgba16, kD24 };

#if defined(__aarch64__)
uint8x16_t WordShuffle(uint32_t channels) {
  uint8_t lanes[16];
  for (uint32_t i = 0; i < 16; ++i) {
    lanes[i] = uint8_t(((channels >> ((i & 3) * 8)) & 3) + (i & ~3u));
  }
  return vld1q_u8(lanes);
}

bool CanGroupRgba8(const ResolveDestination& dest, VkFormat host_format, uint32_t x0,
                  uint32_t width) {
  return host_format == VK_FORMAT_R8G8B8A8_UNORM &&
         (dest.format == 6 || dest.format == 14 || dest.format == 50) &&
         !dest.depth && dest.exp_bias == 0 && width <= UINT32_MAX - x0;
}

void WriteRgba8Groups(uint8_t* base, const ResolveDestination& dest, const uint8_t* texels,
                      uint32_t x0, uint32_t y0, uint32_t width, uint32_t height,
                      uint32_t pitch_aligned) {
  if (x0 >= pitch_aligned) {
    return;
  }
  const uint32_t count = std::min(width, pitch_aligned - x0);
  // Each byte of the transformed identity word names its source channel.
  const uint32_t channels = Swap32(dest.swap ? 0x03000102u : 0x03020100u, dest.endian);
  const auto shuffle = WordShuffle(channels);
  for (uint32_t y = 0; y < height; ++y) {
    TiledRow2D row(dest.pitch, 2, int32_t(y0 + y));
    const uint8_t* src = texels + size_t(y) * width * 4;
    const auto scalar = [&](uint32_t x) {
      uint32_t word;
      std::memcpy(&word, src + size_t(x) * 4, 4);
      if (dest.swap) {
        word = (word & 0xFF00FF00u) | ((word & 0xFFu) << 16) | ((word >> 16) & 0xFFu);
      }
      word = Swap32(word, dest.endian);
      std::memcpy(base + row.At(int32_t(x0 + x)), &word, 4);
    };
    uint32_t x = 0;
    for (; x < count && ((x0 + x) & 3); ++x) {
      scalar(x);
    }
    for (; count - x >= 4; x += 4) {
      // With four bytes per texel, the low two x bits occupy contiguous address bits.
      const auto pixels = vld1q_u8(src + size_t(x) * 4);
      vst1q_u8(base + row.At(int32_t(x0 + x)), vqtbl1q_u8(pixels, shuffle));
    }
    for (; x < count; ++x) {
      scalar(x);
    }
  }
}

bool CanGroupRgba16(const ResolveDestination& dest, VkFormat host_format, uint32_t x0,
                   uint32_t width) {
  return dest.format == 26 && !dest.depth &&
         (host_format == VK_FORMAT_R16G16B16A16_SNORM || host_format == VK_FORMAT_R16G16B16A16_SFLOAT) &&
         width <= UINT32_MAX - x0;
}

void WriteRgba16Groups(uint8_t* base, const ResolveDestination& dest, const uint8_t* texels,
                       uint32_t x0, uint32_t y0, uint32_t width, uint32_t height,
                       uint32_t pitch_aligned, const uint16_t* table, bool linear_snorm) {
  if (x0 >= pitch_aligned) {
    return;
  }
  const uint32_t count = std::min(width, pitch_aligned - x0);
  uint32_t lanes[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
  if (dest.swap) {
    lanes[0] = 0x03020504u;
    lanes[1] = 0x07060100u;
    lanes[2] = 0x0B0A0D0Cu;
    lanes[3] = 0x0F0E0908u;
  }
  for (uint32_t& lane : lanes) {
    lane = Swap32(lane, dest.endian);
  }
  if (dest.endian == 4) {
    std::swap(lanes[0], lanes[1]);
    std::swap(lanes[2], lanes[3]);
  }
  const auto shuffle = vld1q_u8(reinterpret_cast<const uint8_t*>(lanes));
  for (uint32_t y = 0; y < height; ++y) {
    TiledRow2D row(dest.pitch, 3, int32_t(y0 + y));
    const uint8_t* src = texels + size_t(y) * width * 8;
    const auto scalar = [&](uint32_t x) {
      uint16_t raw[4];
      std::memcpy(raw, src + size_t(x) * 8, 8);
      const uint32_t r = table[raw[dest.swap ? 2 : 0]];
      const uint32_t b = table[raw[dest.swap ? 0 : 2]];
      uint32_t words[4] = {r | (uint32_t(table[raw[1]]) << 16),
                           b | (uint32_t(table[raw[3]]) << 16), 0, 0};
      Store(base + row.At(int32_t(x0 + x)), words, 8, dest.endian);
    };
    uint32_t x = 0;
    if ((x0 & 1) && count) {
      scalar(x++);
    }
    for (; count - x >= 2; x += 2) {
      const uint8_t* pair = src + size_t(x) * 8;
      uint8x16_t pixels;
      if (linear_snorm) {
        const auto raw = vreinterpretq_s16_u8(vld1q_u8(pair));
        const auto positive = vreinterpretq_u16_s16(vmaxq_s16(raw, vdupq_n_s16(0)));
        // The two thresholds reproduce the reference's rounded float multiplication.
        const auto correction = vorrq_u16(vcgeq_u16(positive, vdupq_n_u16(16368)),
                                         vceqq_u16(vandq_u16(positive, vdupq_n_u16(0xFFF0)),
                                                    vdupq_n_u16(16336)));
        pixels = vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(positive, 1), correction, 15));
      } else {
        uint16_t raw[8], converted[8];
        std::memcpy(raw, pair, 16);
        for (uint32_t i = 0; i < 8; ++i) {
          converted[i] = table[raw[i]];
        }
        pixels = vld1q_u8(reinterpret_cast<const uint8_t*>(converted));
      }
      vst1q_u8(base + row.At(int32_t(x0 + x)), vqtbl1q_u8(pixels, shuffle));
    }
    if (x < count) {
      scalar(x);
    }
  }
}

bool CanGroupD24(const ResolveDestination& dest, VkFormat host_format, uint32_t x0,
                 uint32_t width) {
  return dest.depth && !dest.depth_float && host_format == VK_FORMAT_D24_UNORM_S8_UINT &&
         width <= UINT32_MAX - x0;
}

void WriteD24Groups(uint8_t* base, const ResolveDestination& dest, const uint8_t* texels,
                    const uint8_t* stencil, uint32_t x0, uint32_t y0, uint32_t width,
                    uint32_t height, uint32_t pitch_aligned) {
  if (x0 >= pitch_aligned) {
    return;
  }
  const uint32_t count = std::min(width, pitch_aligned - x0);
  // The original writer stores each texel as a single dword, even in endian modes 4 and 5.
  const auto shuffle = WordShuffle(Swap32(0x03020100u, dest.endian));
  for (uint32_t y = 0; y < height; ++y) {
    TiledRow2D row(dest.pitch, 2, int32_t(y0 + y));
    const size_t first = size_t(y) * width;
    const uint8_t* src = texels + first * 4;
    const uint8_t* stencil_row = stencil ? stencil + first : nullptr;
    const auto scalar = [&](uint32_t x) {
      uint32_t raw;
      std::memcpy(&raw, src + size_t(x) * 4, 4);
      const uint32_t word = Swap32((raw << 8) | (stencil_row ? stencil_row[x] : 0), dest.endian);
      std::memcpy(base + row.At(int32_t(x0 + x)), &word, 4);
    };
    uint32_t x = 0;
    for (; x < count && ((x0 + x) & 3); ++x) {
      scalar(x);
    }
    for (; count - x >= 4; x += 4) {
      uint32_t raw_stencil = 0;
      if (stencil_row) {
        std::memcpy(&raw_stencil, stencil_row + x, sizeof(raw_stencil));
      }
      const auto stencil16 = vmovl_u8(vcreate_u8(raw_stencil));
      const auto stencil32 = vmovl_u16(vget_low_u16(stencil16));
      const auto depth = vreinterpretq_u32_u8(vld1q_u8(src + size_t(x) * 4));
      const auto words = vorrq_u32(vshlq_n_u32(depth, 8), stencil32);
      vst1q_u8(base + row.At(int32_t(x0 + x)), vqtbl1q_u8(vreinterpretq_u8_u32(words), shuffle));
    }
    for (; x < count; ++x) {
      scalar(x);
    }
  }
}
#endif

// Writes into base (the destination's first byte); fast: the identity pairs may skip the per-component conversion.
bool WriteResolve(uint8_t* base, const ResolveDestination& dest, VkFormat host_format, const uint8_t* texels,
                  const uint8_t* stencil, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, bool fast,
                  [[maybe_unused]] WritebackGroup grouping = WritebackGroup::kNone) {
  const uint32_t host_bpp = ReadbackBytesPerTexel(host_format);
  if (!host_bpp || !dest.pitch) {
    return false;
  }
  const float scale = dest.exp_bias ? std::ldexp(1.0f, dest.exp_bias) : 1.0f;
  // The element size of the destination.
  uint32_t probe[4];
  const uint32_t element_bytes =
      dest.depth ? 4 : Encode(dest.format, Texel{{0, 0, 0, 0}}, probe);
  if (!element_bytes) {
    static uint64_t reported = 0;
    if (!(reported & (1ull << (dest.format & 63)))) {
      reported |= 1ull << (dest.format & 63);
      REXLOG_WARN("[mw12r] resolve writeback: destination format {} not handled", dest.format);
    }
    return false;
  }
  const uint32_t log2_bpp = Log2(element_bytes);
  const uint32_t pitch_aligned = (dest.pitch + 31) & ~31u;
#if defined(__aarch64__)
  if (fast && grouping == WritebackGroup::kRgba8) {
    WriteRgba8Groups(base, dest, texels, x0, y0, width, height, pitch_aligned);
    return true;
  }
  if (fast && grouping == WritebackGroup::kD24) {
    WriteD24Groups(base, dest, texels, stencil, x0, y0, width, height, pitch_aligned);
    return true;
  }
#endif
  // The common pairs whose decode and encode undo each other (no exponent bias): the guest word is the host word,
  // with red and blue exchanged when the resolve swaps them. Bit for bit what the general path writes, without a
  // float conversion and a rounding call per component.
  const bool rgba8 = host_format == VK_FORMAT_R8G8B8A8_UNORM && (dest.format == 6 || dest.format == 14 ||
                                                                  dest.format == 50);
  const bool rgb10a2 = host_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && (dest.format == 7 || dest.format == 54);
  // k_16_16_16_16 from a fixed-point 16_16_16_16 target (kept as value / 32 in SNORM) or a 16-bit float one, with
  // any exponent bias (the game's luminance chain resolves with -5): the general path's float operations, in the
  // same order, without its per-texel switches.
  const bool fixed16 = host_format == VK_FORMAT_R16G16B16A16_SNORM;
  if (fast && !dest.depth && dest.format == 26 && (fixed16 || host_format == VK_FORMAT_R16G16B16A16_SFLOAT)) {
    // The conversion of a 16-bit component depends on its value alone: done once for all 65536 (the same float
    // operations, in the same order), a texel is four lookups. The luminance chain's ~30 readbacks a frame were
    // more than half of the readback thread's time (8-9 ns a texel on the PC).
    struct Table {
      bool fixed16;
      int32_t bias;
      std::unique_ptr<uint16_t[]> values;
      bool linear_snorm;
    };
    static thread_local std::vector<Table> tables;
    const uint16_t* table = nullptr;
    [[maybe_unused]] bool linear_snorm = false;
    for (const Table& t : tables) {
      if (t.fixed16 == fixed16 && t.bias == dest.exp_bias) {
        table = t.values.get();
        linear_snorm = t.linear_snorm;
      }
    }
    if (!table) {
      auto values = std::make_unique<uint16_t[]>(65536);
#if defined(__aarch64__)
      const bool check_linear_snorm = fixed16 && dest.exp_bias == -5;
      linear_snorm = check_linear_snorm;
#endif
      for (uint32_t raw = 0; raw < 65536; ++raw) {
        float value = fixed16 ? std::max(float(int16_t(uint16_t(raw))) / 32767.0f, -1.0f) * 32.0f
                              : rex::xenos_half_to_float(uint16_t(raw));
        if (scale != 1.0f) {
          value *= scale;
        }
        values[raw] = uint16_t(PackUnorm(value, 16));
#if defined(__aarch64__)
        if (linear_snorm) {
          const uint32_t positive = raw <= 0x7FFF ? raw : 0;
          const uint32_t correction = positive >= 16368 || (positive & 0xFFF0) == 16336;
          linear_snorm = values[raw] == (positive * 2 + correction);
        }
#endif
      }
      table = values.get();
      tables.push_back({fixed16, dest.exp_bias, std::move(values), linear_snorm});
#if defined(__aarch64__)
      if (check_linear_snorm) {
        REXLOG_INFO("[mw12r] RGBA16 formula against 65536 scalar values: {}",
                    linear_snorm ? "matched" : "using lookup table");
      }
#endif
    }
#if defined(__aarch64__)
    if (grouping == WritebackGroup::kRgba16) {
      WriteRgba16Groups(base, dest, texels, x0, y0, width, height, pitch_aligned, table, linear_snorm);
      return true;
    }
#endif
    for (uint32_t y = 0; y < height; ++y) {
      const uint32_t gy = y0 + y;
      TiledRow2D tiled_row(dest.pitch, log2_bpp, int32_t(gy));
      for (uint32_t x = 0; x < width; ++x) {
        const uint32_t gx = x0 + x;
        if (gx >= pitch_aligned) {
          break;
        }
        const uint8_t* src = texels + (size_t(y) * width + x) * 8;
        uint16_t raw[4];
        std::memcpy(raw, src, 8);
        uint32_t c[4] = {table[raw[0]], table[raw[1]], table[raw[2]], table[raw[3]]};
        if (dest.swap) {
          std::swap(c[0], c[2]);
        }
        uint32_t words[4] = {c[0] | (c[1] << 16), c[2] | (c[3] << 16), 0, 0};
        Store(base + tiled_row.At(int32_t(gx)), words, 8,
              dest.endian);
      }
    }
    return true;
  }
  // k_16_16_FLOAT from a 16-bit float two-component target (no red/blue swap: it would bring in the zero third
  // component): per component, the general path's half -> float, bias, float -> half, by table.
  if (fast && !dest.depth && !dest.swap && dest.format == 31 && host_format == VK_FORMAT_R16G16_SFLOAT) {
    static thread_local std::vector<std::pair<int32_t, std::unique_ptr<uint16_t[]>>> tables;
    const uint16_t* table = nullptr;
    for (const auto& [bias, values] : tables) {
      if (bias == dest.exp_bias) table = values.get();
    }
    if (!table) {
      auto values = std::make_unique<uint16_t[]>(65536);
      for (uint32_t raw = 0; raw < 65536; ++raw) {
        float value = rex::xenos_half_to_float(uint16_t(raw));
        if (scale != 1.0f) {
          value *= scale;
        }
        values[raw] = uint16_t(FloatToHalf(value));
      }
      table = values.get();
      tables.emplace_back(dest.exp_bias, std::move(values));
    }
    for (uint32_t y = 0; y < height; ++y) {
      TiledRow2D tiled_row(dest.pitch, log2_bpp, int32_t(y0 + y));
      for (uint32_t x = 0; x < width; ++x) {
        const uint32_t gx = x0 + x;
        if (gx >= pitch_aligned) {
          break;
        }
        uint16_t raw[2];
        std::memcpy(raw, texels + (size_t(y) * width + x) * 4, 4);
        uint32_t words[4] = {uint32_t(table[raw[0]]) | (uint32_t(table[raw[1]]) << 16), 0, 0, 0};
        Store(base + tiled_row.At(int32_t(gx)), words, 4, dest.endian);
      }
    }
    return true;
  }
  // k_32_FLOAT from a 32-bit float target: the bits as they are (the general path's swap brings in its zero third
  // component).
  if (fast && !dest.depth && scale == 1.0f && host_format == VK_FORMAT_R32_SFLOAT && dest.format == 36) {
    for (uint32_t y = 0; y < height; ++y) {
      const uint32_t gy = y0 + y;
      TiledRow2D tiled_row(dest.pitch, log2_bpp, int32_t(gy));
      for (uint32_t x = 0; x < width; ++x) {
        const uint32_t gx = x0 + x;
        if (gx >= pitch_aligned) {
          break;
        }
        uint32_t words[4] = {0, 0, 0, 0};
        if (!dest.swap) {
          std::memcpy(&words[0], texels + (size_t(y) * width + x) * 4, 4);
        }
        Store(base + tiled_row.At(int32_t(gx)), words, 4,
              dest.endian);
      }
    }
    return true;
  }
  if (fast && !dest.depth && scale == 1.0f && (rgba8 || rgb10a2)) {
    for (uint32_t y = 0; y < height; ++y) {
      const uint32_t gy = y0 + y;
      TiledRow2D tiled_row(dest.pitch, log2_bpp, int32_t(gy));
      for (uint32_t x = 0; x < width; ++x) {
        const uint32_t gx = x0 + x;
        if (gx >= pitch_aligned) {
          break;
        }
        uint32_t word;
        std::memcpy(&word, texels + (size_t(y) * width + x) * 4, 4);
        if (dest.swap) {
          word = rgba8 ? (word & 0xFF00FF00u) | ((word & 0xFFu) << 16) | ((word >> 16) & 0xFFu)
                       : (word & 0xC00FFC00u) | ((word & 0x3FFu) << 20) | ((word >> 20) & 0x3FFu);
        }
        uint32_t words[4] = {word, 0, 0, 0};
        Store(base + tiled_row.At(int32_t(gx)), words, 4,
              dest.endian);
      }
    }
    return true;
  }
  for (uint32_t y = 0; y < height; ++y) {
    TiledRow2D tiled_row(dest.pitch, log2_bpp, int32_t(y0 + y));
    for (uint32_t x = 0; x < width; ++x) {
      const uint32_t gx = x0 + x;
      if (gx >= pitch_aligned) {
        break;  // a row of the destination is its pitch wide
      }
      const int32_t offset = tiled_row.At(int32_t(gx));
      uint32_t words[4] = {};
      const uint8_t* src = texels + (size_t(y) * width + x) * host_bpp;
      if (dest.depth) {
        // k_24_8 / k_24_8_FLOAT: depth in the upper 24 bits, stencil in the lower 8.
        uint32_t depth24;
        if (host_format == VK_FORMAT_D24_UNORM_S8_UINT) {
          uint32_t raw;
          std::memcpy(&raw, src, 4);
          depth24 = dest.depth_float ? Float32To20e4(float(raw & 0xFFFFFF) / float(0xFFFFFF)) : (raw & 0xFFFFFF);
        } else {
          float d;
          std::memcpy(&d, src, 4);
          depth24 = dest.depth_float ? Float32To20e4(d)
                                     : RoundNonNegative(std::clamp(d, 0.0f, 1.0f) * float(0xFFFFFF));
        }
        words[0] = (depth24 << 8) | (stencil ? stencil[size_t(y) * width + x] : 0);
      } else {
        Texel t = Decode(host_format, src);
        if (scale != 1.0f) {
          for (float& c : t.c) c *= scale;
        }
        if (dest.swap) {
          std::swap(t.c[0], t.c[2]);
        }
        Encode(dest.format, t, words);
      }
      Store(base + offset, words, element_bytes, dest.endian);
    }
  }
  return true;
}

}  // namespace

bool WriteResolveToGuest(rex::memory::Memory* memory, const ResolveDestination& dest, VkFormat host_format,
                         const uint8_t* texels, const uint8_t* stencil, uint32_t x0, uint32_t y0,
                         uint32_t width, uint32_t height) {
  uint8_t* base = memory->TranslatePhysical(dest.base & 0x1FFFFFFF);
  // Diagnostics: the kinds of readbacks (destination and host formats, depth, scale, size), each logged once.
  {
    static std::atomic<uint32_t> seen[64] = {};
    const uint32_t key = (dest.format & 63) | (uint32_t(host_format) & 0xFF) << 6 | uint32_t(dest.depth) << 14 |
                         uint32_t(dest.exp_bias != 0) << 15 | (std::min<uint32_t>(width * height, 0xFFFF) << 16);
    const uint32_t slot = (key * 2654435761u) >> 26;
    if (seen[slot].exchange(key, std::memory_order_relaxed) != key) {
      static std::atomic<uint32_t> logged{0};
      if (logged++ < 64) {
        REXLOG_INFO("[mw12r] readback kind: dest format {} host {} depth {} exp bias {} swap {} endian {} {}x{}",
                    dest.format, int(host_format), dest.depth, dest.exp_bias, dest.swap, dest.endian, width, height);
      }
    }
  }
  // MW12_VERIFY_WRITEBACK=1 (diagnostics): both paths into scratch copies of the destination, compared.
  static const bool verify = std::getenv("MW12_VERIFY_WRITEBACK") != nullptr;
  WritebackGroup grouping = WritebackGroup::kNone;
#if defined(__aarch64__)
  WritebackGroup candidate = WritebackGroup::kNone;
  int32_t mode = 0;
  if (CanGroupRgba8(dest, host_format, x0, width)) {
    candidate = WritebackGroup::kRgba8;
    mode = REXCVAR_GET(mw12_rgba8_writeback);
  } else if (CanGroupRgba16(dest, host_format, x0, width)) {
    candidate = WritebackGroup::kRgba16;
    mode = REXCVAR_GET(mw12_rgba16_writeback);
  } else if (CanGroupD24(dest, host_format, x0, width)) {
    candidate = WritebackGroup::kD24;
    mode = REXCVAR_GET(mw12_d24_writeback);
  }
  static std::atomic<uint32_t> started[4], completed[4];
  if (mode == 1) {
    grouping = candidate;
  } else if (mode == 2 && dest.pitch) {
    const auto format_index = static_cast<uint32_t>(candidate);
    constexpr const char* names[] = {"none", "RGBA8", "RGBA16", "D24"};
    const char* kind = names[format_index];
    const uint32_t check = started[format_index].fetch_add(1, std::memory_order_relaxed);
    if (check < 128) {
      const size_t span = size_t((dest.pitch + 31) & ~31u) * ((y0 + height + 31) & ~31u) *
                          (candidate == WritebackGroup::kRgba16 ? 8 : 4) + 64;
      std::vector<uint8_t> scalar(span, 0xCD), grouped(span, 0xCD);
      const bool scalar_ok = WriteResolve(scalar.data(), dest, host_format, texels, stencil, x0, y0, width,
                                          height, true);
      const bool grouped_ok = WriteResolve(grouped.data(), dest, host_format, texels, stencil, x0, y0, width,
                                           height, true, candidate);
      if (scalar_ok != grouped_ok || scalar != grouped) {
        REXLOG_ERROR("[mw12r] {} grouped writeback mismatch at check {}", kind, check + 1);
      }
      if (completed[format_index].fetch_add(1, std::memory_order_acq_rel) == 127) {
        REXLOG_INFO("[mw12r] {} grouped writeback reached 128 checks", kind);
      }
    }
  }
#endif
  if (verify) {
    const size_t span = size_t((dest.pitch + 31) & ~31u) * ((y0 + height + 31) & ~31u) * 16 + 64;
    std::vector<uint8_t> general(span, 0xCD), quick(span, 0xCD);
    WriteResolve(general.data(), dest, host_format, texels, stencil, x0, y0, width, height, false);
    WriteResolve(quick.data(), dest, host_format, texels, stencil, x0, y0, width, height, true, grouping);
    static std::atomic<uint32_t> checked{0}, differed{0};
    const bool same = general == quick;
    differed += same ? 0 : 1;
    if (++checked % 500 == 0 || !same) {
      REXLOG_INFO("[mw12r] writeback verify: {} checked, {} differed (format {} host {} {}x{})", checked.load(),
                  differed.load(), dest.format, int(host_format), width, height);
    }
  }
  // Time by kind (format pair, depth, size), reported every 4096 readbacks: what the readback thread's time is.
  struct KindTime {
    std::atomic<uint32_t> key{0};
    std::atomic<uint64_t> ns{0}, count{0}, texels{0};
  };
  static KindTime kinds[32];
  static std::atomic<uint64_t> total{0};
  const auto start = std::chrono::steady_clock::now();
  const bool ok = WriteResolve(base, dest, host_format, texels, stencil, x0, y0, width, height, true, grouping);
  const uint64_t ns =
      uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
  const uint32_t kind = (dest.format & 63) | (uint32_t(host_format) & 0x3FF) << 6 | uint32_t(dest.depth) << 16 |
                        uint32_t(dest.depth_float) << 17 | uint32_t(dest.exp_bias != 0) << 18 | 1u << 31;
  for (KindTime& k : kinds) {
    uint32_t expected = 0;
    if (k.key.load(std::memory_order_relaxed) == kind ||
        k.key.compare_exchange_strong(expected, kind, std::memory_order_relaxed)) {
      k.ns += ns;
      ++k.count;
      k.texels += uint64_t(width) * height;
      break;
    }
  }
  if ((++total & 4095) == 0) {
    std::string line;
    for (KindTime& k : kinds) {
      const uint32_t key = k.key.load(std::memory_order_relaxed);
      if (!key || !k.count) continue;
      line += fmt::format(" | fmt {} host {} depth {}{} bias {}: {} x, {:.0f} texels each, {:.0f} ns/texel, {:.2f} ms",
                          key & 63, (key >> 6) & 0x3FF, (key >> 16) & 1, (key >> 17) & 1 ? " float" : "",
                          (key >> 18) & 1, k.count.load(), double(k.texels) / double(k.count),
                          double(k.ns) / double(std::max<uint64_t>(k.texels, 1)), double(k.ns) / 1e6);
    }
    REXLOG_INFO("[mw12r] readback write time by kind (last 4096){}", line);
    for (KindTime& k : kinds) {
      k.ns = 0;
      k.count = 0;
      k.texels = 0;
    }
  }
  return ok;
}

}  // namespace mw12::render
