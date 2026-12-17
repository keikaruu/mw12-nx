// MW12 renderer: textures loaded from guest memory (see texture_cache.h).
//
// The guest layout (pitch, tiling, slices) comes from the SDK's Xenos format layer (rexcore:
// texture_util / FormatInfo, no GPU emulation involved). Blocks are untiled and byte-swapped on the
// CPU into the upload arena and copied into an image; DXT/DXN/DXT5A blocks go to the BC formats as
// they are. Every stored mip level is loaded (the packed mip tail as the SDK lays it out).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <rex/graphics/pipeline/texture/conversion.h>
#include <rex/graphics/pipeline/texture/info.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/xenos.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/system/xmemory.h>

#include "gpu/gpu.h"
#include "tiling.h"
#include "texture_cache.h"

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
namespace texture_util = rex::graphics::texture_util;
using rex::graphics::FormatInfo;

namespace {

enum class Convert { kCopy, k1555, k4444, k655, kDepth24, kDepth20e4, kUnsupported };

struct HostFormat {
  VkFormat format = VK_FORMAT_UNDEFINED;
  Convert convert = Convert::kUnsupported;
};

HostFormat HostFormatOf(uint32_t format, bool is_signed) {
  const auto pick = [&](VkFormat unorm, VkFormat snorm) {
    return HostFormat{is_signed ? snorm : unorm, Convert::kCopy};
  };
  switch (format) {
    case 2: return pick(VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM);                   // k_8
    case 3: return {VK_FORMAT_R8G8B8A8_UNORM, Convert::k1555};                     // k_1_5_5_5
    case 4: return {VK_FORMAT_B5G6R5_UNORM_PACK16, Convert::kCopy};                // k_5_6_5 (R low)
    case 5: return {VK_FORMAT_R8G8B8A8_UNORM, Convert::k655};                      // k_6_5_5
    case 6:
    case 14:
    case 50: return pick(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM);     // k_8_8_8_8
    case 7:
    case 54: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, Convert::kCopy};          // k_2_10_10_10
    case 8:
    case 9: return pick(VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM);                    // k_8_A / k_8_B
    case 10: return pick(VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM);              // k_8_8
    case 15: return {VK_FORMAT_R8G8B8A8_UNORM, Convert::k4444};                    // k_4_4_4_4
    case 18:
    case 51: return {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, Convert::kCopy};              // DXT1
    case 19:
    case 52: return {VK_FORMAT_BC2_UNORM_BLOCK, Convert::kCopy};                   // DXT2/3
    case 20:
    case 53: return {VK_FORMAT_BC3_UNORM_BLOCK, Convert::kCopy};                   // DXT4/5
    // Depth words (depth << 8 | stencil) as R32 float depth, like the SDK.
    case 22: return {VK_FORMAT_R32_SFLOAT, Convert::kDepth24};                     // k_24_8
    case 23: return {VK_FORMAT_R32_SFLOAT, Convert::kDepth20e4};                   // k_24_8_FLOAT
    case 24: return pick(VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM);                // k_16
    case 25: return pick(VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM);          // k_16_16
    case 26: return pick(VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM);
    // The _EXPAND formats hold 16-bit floats (the SDK's texture tables).
    case 27: return {VK_FORMAT_R16_SFLOAT, Convert::kCopy};                        // k_16_EXPAND
    case 28: return {VK_FORMAT_R16G16_SFLOAT, Convert::kCopy};                     // k_16_16_EXPAND
    case 29: return {VK_FORMAT_R16G16B16A16_SFLOAT, Convert::kCopy};               // k_16_16_16_16_EXPAND
    case 30: return {VK_FORMAT_R16_SFLOAT, Convert::kCopy};
    case 31: return {VK_FORMAT_R16G16_SFLOAT, Convert::kCopy};
    case 32: return {VK_FORMAT_R16G16B16A16_SFLOAT, Convert::kCopy};
    case 36: return {VK_FORMAT_R32_SFLOAT, Convert::kCopy};
    case 37: return {VK_FORMAT_R32G32_SFLOAT, Convert::kCopy};
    case 38: return {VK_FORMAT_R32G32B32A32_SFLOAT, Convert::kCopy};
    case 49: return pick(VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK);    // DXN
    case 59: return pick(VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_SNORM_BLOCK);    // DXT5A
    default: return {};
  }
}

float DepthWordToFloat(Convert kind, uint32_t word) {
  const uint32_t depth = word >> 8;
  if (kind == Convert::kDepth24) {
    return float(depth) / float(0xFFFFFF);
  }
  const uint32_t mantissa = depth & 0xFFFFF, exponent = depth >> 20;  // 20e4
  return exponent ? std::ldexp(1.0f + float(mantissa) / 1048576.0f, int(exponent) - 15)
                  : std::ldexp(float(mantissa) / 1048576.0f, -14);
}

uint32_t Log2Floor(uint32_t v) {
  uint32_t r = 0;
  while (v >>= 1) ++r;
  return r;
}

// One converted 16-bit texel to RGBA8 (component 0 in the low bits, as Xenos stores it).
uint32_t Convert16(Convert kind, uint16_t v) {
  const auto scale = [](uint32_t value, uint32_t bits) { return (value * 255 + ((1u << bits) - 1) / 2) / ((1u << bits) - 1); };
  uint32_t r, g, b, a;
  switch (kind) {
    case Convert::k1555:
      r = scale(v & 0x1F, 5); g = scale((v >> 5) & 0x1F, 5); b = scale((v >> 10) & 0x1F, 5); a = (v >> 15) ? 255 : 0;
      break;
    case Convert::k4444:
      r = scale(v & 0xF, 4); g = scale((v >> 4) & 0xF, 4); b = scale((v >> 8) & 0xF, 4); a = scale(v >> 12, 4);
      break;
    case Convert::k655:
      r = scale(v & 0x3F, 6); g = scale((v >> 6) & 0x1F, 5); b = scale((v >> 11) & 0x1F, 5); a = 255;
      break;
    default:
      return 0;
  }
  return r | (g << 8) | (b << 16) | (a << 24);
}

}  // namespace

uint64_t TextureCache::TextureKey(const uint32_t* fetch) {
  // Everything that defines the image and its view; not the sampler state (clamp, filters).
  const uint32_t words[6] = {fetch[0] & ~(0x1FFu << 10), fetch[1], fetch[2], fetch[3] & 0x7FFFF,
                             fetch[4] & 0x3FC /* mip levels */, fetch[5] & ~0x1FFu};
  uint64_t hash = 14695981039346656037ull;
  for (uint32_t w : words) {
    hash = (hash ^ w) * 1099511628211ull;
  }
  return hash;
}

REXCVAR_DEFINE_BOOL(mw12_staged_rows, true, "MW12",
                    "MW12 renderer: texture rows detiled into cached memory, then copied to the upload in one go");
REXCVAR_DEFINE_BOOL(mw12_tiled_runs, true, "MW12",
                    "MW12 renderer: tiled 2D textures copied in runs of consecutive blocks (off: block by block)");
REXCVAR_DEFINE_BOOL(mw12_zero_texture_check, false, "MW12",
                    "MW12 renderer diagnostics: textures read from all-zero memory are checked every 60 frames; "
                    "one whose memory holds data now without a reload due is logged ([zero-tex])");
REXCVAR_DEFINE_BOOL(mw12_hot_snapshot, true, "MW12",
                    "MW12 renderer: texture loads read hot pages (mw12_hot_pages) from the copy the last poll took, "
                    "not from guest memory the CPU may be rewriting (off: as before, torn 4 KB pages possible)");

namespace {

// MW12_TILE_VERIFY=1: every row copied in runs is compared with the block-by-block copy (PC check).
const bool verify_tiles = std::getenv("MW12_TILE_VERIFY") != nullptr;
uint64_t tile_mismatches_ = 0, tile_rows_checked_ = 0;

// One block of 1, 2, 4, 8 or 16 bytes with the guest's endian swap, inline (CopySwapBlock is a call and a switch
// per texel; a 1024x1024 RGBA8 texture is a million of them on the record thread while the city streams in).
inline void SwapBlock(xenos::Endian endian, uint8_t* dst, const uint8_t* src, uint32_t bytes) {
  uint32_t words[4];
  if (bytes < 4 || endian == xenos::Endian::kNone) {
    if (bytes == 2 && endian == xenos::Endian::k8in16) {
      dst[0] = src[1];
      dst[1] = src[0];
      return;
    }
    if (bytes >= 4 || endian == xenos::Endian::kNone) {
      std::memcpy(dst, src, bytes);
      return;
    }
    rex::graphics::texture_conversion::CopySwapBlock(endian, dst, src, bytes);
    return;
  }
  std::memcpy(words, src, bytes);
  for (uint32_t i = 0; i < bytes / 4; ++i) {
    const uint32_t w = words[i];
    switch (endian) {
      case xenos::Endian::k8in16:
        words[i] = ((w & 0x00FF00FFu) << 8) | ((w >> 8) & 0x00FF00FFu);
        break;
      case xenos::Endian::k8in32:
        words[i] = __builtin_bswap32(w);
        break;
      case xenos::Endian::k16in32:
        words[i] = (w << 16) | (w >> 16);
        break;
      default:
        break;
    }
  }
  std::memcpy(dst, words, bytes);
}

// A contiguous run of whole blocks with the guest's endian swap, the swap chosen at compile time (a loop the
// compiler vectorises; bytes is a multiple of the swap unit).
template <xenos::Endian E>
inline void CopySwapRun(uint8_t* dst, const uint8_t* src, uint32_t bytes) {
  if constexpr (E == xenos::Endian::k8in16) {
    for (uint32_t i = 0; i < bytes; i += 2) {
      uint16_t v;
      std::memcpy(&v, src + i, 2);
      v = uint16_t((v << 8) | (v >> 8));
      std::memcpy(dst + i, &v, 2);
    }
  } else if constexpr (E == xenos::Endian::k8in32) {
    for (uint32_t i = 0; i < bytes; i += 4) {
      uint32_t v;
      std::memcpy(&v, src + i, 4);
      v = __builtin_bswap32(v);
      std::memcpy(dst + i, &v, 4);
    }
  } else if constexpr (E == xenos::Endian::k16in32) {
    for (uint32_t i = 0; i < bytes; i += 4) {
      uint32_t v;
      std::memcpy(&v, src + i, 4);
      v = (v << 16) | (v >> 16);
      std::memcpy(dst + i, &v, 4);
    }
  } else {
    std::memcpy(dst, src, bytes);
  }
}

// In an aligned group of 8 blocks of a tiled 2D row, the blocks lie in a few runs of consecutive bytes (one for
// 1-2 byte blocks, two of 16 bytes for 4-byte blocks, ...): their first block, length and offset from the group's.
struct TileRun {
  uint32_t first, count;
  int32_t delta;
};
uint32_t TileRuns(uint32_t pitch_aligned, uint32_t log2_bpb, TileRun runs[8]) {
  int32_t delta[8];
  const int32_t origin = TiledOffset2D(0, 0, pitch_aligned, log2_bpb);
  for (int32_t i = 0; i < 8; ++i) {
    delta[i] = TiledOffset2D(i, 0, pitch_aligned, log2_bpb) - origin;
  }
  uint32_t count = 0;
  for (uint32_t i = 0; i < 8;) {
    uint32_t j = i + 1;
    while (j < 8 && delta[j] == delta[j - 1] + (1 << log2_bpb)) {
      ++j;
    }
    runs[count++] = {i, j - i, delta[i]};
    i = j;
  }
  return count;
}

// One row of blocks of a tiled 2D level copied run by run (gx0: the first guest block, a multiple of 8).
template <xenos::Endian E>
void CopyTiledRow(uint8_t* dst_row, const uint8_t* guest, int32_t slice_offset, uint32_t pitch_aligned,
                  uint32_t log2_bpb, int32_t gx0, int32_t gy, uint32_t blocks_w, const TileRun* runs,
                  uint32_t run_count) {
  const uint32_t bpb = 1u << log2_bpb;
  const uint32_t whole = blocks_w & ~7u;
  // Specialize full 16-byte runs only. Retain the scalar tail and unusual layouts.
  bool regular = whole >= 16 && (run_count == 2 || run_count == 4 || run_count == 8);
  for(uint32_t j=0; regular && j<run_count; ++j)
    regular = runs[j].count*bpb == 16 && runs[j].first*bpb == j*16;
  const auto fast = [&]<unsigned N>() {
    for(uint32_t bx=0; bx<whole; bx+=8){
      const uint8_t* group = guest + slice_offset + TiledOffset2D(gx0+int32_t(bx),gy,pitch_aligned,log2_bpb);
      for(unsigned j=0;j<N;++j)
        CopySwapRun<E>(dst_row + bx*bpb + j*16, group + runs[j].delta, 16);
    }
  };
  if(regular && run_count==2) fast.template operator()<2>();
  else if(regular && run_count==4) fast.template operator()<4>();
  else if(regular && run_count==8) fast.template operator()<8>();
  else
  for (uint32_t bx = 0; bx < whole; bx += 8) {
    const uint8_t* group = guest + slice_offset + TiledOffset2D(gx0 + int32_t(bx), gy, pitch_aligned, log2_bpb);
    for (uint32_t r = 0; r < run_count; ++r) {
      CopySwapRun<E>(dst_row + (bx + runs[r].first) * bpb, group + runs[r].delta, runs[r].count * bpb);
    }
  }
  for (uint32_t bx = whole; bx < blocks_w; ++bx) {
    CopySwapRun<E>(dst_row + bx * bpb,
                   guest + slice_offset + TiledOffset2D(gx0 + int32_t(bx), gy, pitch_aligned, log2_bpb), bpb);
  }
}

}  // namespace

TextureCache::Texture TextureCache::Load(const uint32_t* fetch, const Texture* reuse) {
  Texture texture;
  xenos::xe_gpu_texture_fetch_t f;
  std::memcpy(&f, fetch, sizeof(f));
  const uint32_t format = uint32_t(f.format);
  const FormatInfo* info = FormatInfo::Get(format);
  const bool is_signed = uint32_t(f.sign_x) == 1;
  const HostFormat host = HostFormatOf(format, is_signed);
  if (!info || host.convert == Convert::kUnsupported) {
    if (unsupported_++ < 32) {
      REXLOG_WARN("[mw12r] texture format {} not supported yet", format);
    }
    return texture;
  }
  // Size, the pages of the base and of the mips and the stored levels, as the SDK reads the fetch constant.
  uint32_t width_minus_1 = 0, height_minus_1 = 0, depth_minus_1 = 0, base_page = 0, mip_page = 0,
           mip_min_level = 0, mip_max_level = 0;
  texture_util::GetSubresourcesFromFetchConstant(f, &width_minus_1, &height_minus_1, &depth_minus_1, &base_page,
                                                 &mip_page, &mip_min_level, &mip_max_level);
  if (!base_page) {
    // Mips without a base: not used by MW12.
    if (unsupported_++ < 32) {
      REXLOG_WARN("[mw12r] texture without a base level (format {})", format);
    }
    return texture;
  }
  const auto dimension = f.dimension;
  const bool is_3d = dimension == xenos::DataDimension::k3D;
  const bool is_cube = dimension == xenos::DataDimension::kCube;
  const uint32_t width = width_minus_1 + 1;
  const uint32_t height = dimension == xenos::DataDimension::k1D ? 1 : height_minus_1 + 1;
  const uint32_t depth = is_3d ? depth_minus_1 + 1 : 1;
  const uint32_t layers = is_3d ? 1 : depth_minus_1 + 1;
  const uint32_t level_count = mip_page ? std::min<uint32_t>(mip_max_level + 1, xenos::kTextureMaxMips) : 1;
  const auto layout = texture_util::GetGuestTextureLayout(
      dimension, f.pitch, width, height, is_3d ? depth : layers, f.tiled, xenos::TextureFormat(format),
      f.packed_mips, true, level_count - 1);
  const uint32_t block_w = info->block_width, block_h = info->block_height;
  const uint32_t bpb = info->bytes_per_block();
  const uint32_t log2_bpb = Log2Floor(bpb);
  const bool depth32 = host.convert == Convert::kDepth24 || host.convert == Convert::kDepth20e4;
  const bool expand16 = host.convert != Convert::kCopy && !depth32;  // 16-bit texels converted to RGBA8
  const uint32_t host_bpb = expand16 ? 4 : bpb;

  // Host layout: every level's slices one after another in the upload.
  struct Level {
    uint32_t width, height, depth, blocks_w, blocks_h, slices;
    VkDeviceSize offset;
  };
  Level levels[xenos::kTextureMaxMips];
  VkDeviceSize upload_bytes = 0;
  for (uint32_t l = 0; l < level_count; ++l) {
    Level& level = levels[l];
    level.width = std::max(width >> l, 1u);
    level.height = std::max(height >> l, 1u);
    level.depth = is_3d ? std::max(depth >> l, 1u) : 1u;
    level.blocks_w = (level.width + block_w - 1) / block_w;
    level.blocks_h = (level.height + block_h - 1) / block_h;
    level.slices = is_3d ? level.depth : layers;
    upload_bytes = (upload_bytes + 15) & ~VkDeviceSize(15);
    level.offset = upload_bytes;
    upload_bytes += VkDeviceSize(level.blocks_w) * host_bpb * level.blocks_h * level.slices;
  }
  gpu::Context::Upload upload;
  if (!upload_bytes || upload_bytes > gpu::Context::kArenaBlockSize || !vk_->Allocate(upload_bytes, 16, upload)) {
    return texture;
  }
  const uint32_t base = base_page << 12, mips = mip_page << 12;
  using Clock = std::chrono::steady_clock;
  const auto ns = [](Clock::time_point a, Clock::time_point b) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  const Clock::time_point phase_watch = Clock::now();
  // Streaming (dynamic, see Texture::streaming): reloaded in most frames (a reload, `reuse`, every other frame or
  // more), or a video plane - one byte a texel, linear, at least 128x64, reloaded again within a few frames (the
  // startup videos keep their frames in a ring of buffers, so each one is rewritten every few frames and never
  // reaches the first rule). reNut made a linear texture dynamic after two changed checks in a row.
  const uint32_t now = frame_.load(std::memory_order_relaxed);
  uint32_t reloads = 0, first_reload_frame = 0;
  bool streaming = false;
  const bool plane_shape = bpb == 1 && !f.tiled && !is_3d && !is_cube && width >= 128 && height >= 64;
  if (reuse) {
    reloads = reuse->reloads + 1;
    first_reload_frame = reuse->first_reload_frame ? reuse->first_reload_frame : now;
    const uint32_t span = now - first_reload_frame + 1;
    streaming = reuse->streaming || (reloads >= 8 && reloads * 2 >= span) ||
                (plane_shape && reloads >= 3 && now - reuse->load_frame <= 8);
    if (streaming && !reuse->streaming && (++stream_stats_[4] <= 16 || (stream_stats_[4] & 255) == 0)) {
      REXLOG_INFO("[mw12r] texture {:08X} ({}x{}, format {}) made dynamic after {} reloads", base_page << 12, width,
                  height, format, reloads);
    }
  }
  // The guest memory the texture occupies, watched for CPU writes from before it is read, so a write during
  // the read is not missed. A streaming one is not watched (its write faults made its pages hot, and the loads then
  // read some pages from the hot copies and others live): it is looked at once a frame (TextureCache::Get).
  {
    const uint32_t base_end =
        uint32_t(std::min<uint64_t>(uint64_t(base) + std::max(layout.base.level_data_extent_bytes, 1u), 0x20000000));
    texture.first_page = base >> 12;
    texture.last_page = (std::max(base_end, base + 1) - 1) >> 12;
    texture.load_epoch = write_epoch_.load(std::memory_order_acquire);
    MarkTexturePages(texture.first_page, texture.last_page);
    if (!streaming) {
      Watch(base, base_end - base);
      texture.watched = true;
    } else if (reuse && reuse->watched) {
      DropWatches(base, base_end - base);  // just made dynamic: its remaining watches go at once
    }
    if (level_count > 1) {
      const uint32_t mips_end =
          uint32_t(std::min<uint64_t>(uint64_t(mips) + std::max(layout.mips_total_extent_bytes, 1u), 0x20000000));
      texture.mip_first_page = mips >> 12;
      texture.mip_last_page = (std::max(mips_end, mips + 1) - 1) >> 12;
      MarkTexturePages(texture.mip_first_page, texture.mip_last_page);
      if (!streaming) {
        Watch(mips, mips_end - mips);
      } else if (reuse && reuse->watched) {
        DropWatches(mips, mips_end - mips);
      }
    }
  }
  // Hot pages (unwatched, compared once a frame on the ring thread) are read from the poll's copies, so the texture
  // holds exactly what the poll saw and its next change is stamped (reload). Read live, a page the CPU was rewriting
  // during the load stayed torn until the poll saw the page differ from its own copy, and never when it came back to
  // the copy's content. A few pages past the extent are taken along, as the copy loops may read up to them.
  constexpr uint32_t kSnapshotSlackPages = 16;
  const uint8_t* base_source = memory_->TranslatePhysical(base);
  const uint8_t* mips_source = level_count > 1 ? memory_->TranslatePhysical(mips) : nullptr;
  if (REXCVAR_GET(mw12_hot_snapshot) && !streaming) {
    if (const uint8_t* snapshot = HotSnapshot(texture.first_page,
                                              texture.last_page - texture.first_page + 1 + kSnapshotSlackPages,
                                              hot_scratch_[0])) {
      base_source = snapshot + (base & 0xFFF);
    }
    if (level_count > 1) {
      if (const uint8_t* snapshot = HotSnapshot(
              texture.mip_first_page, texture.mip_last_page - texture.mip_first_page + 1 + kSnapshotSlackPages,
              hot_scratch_[1])) {
        mips_source = snapshot + (mips & 0xFFF);
      }
    }
  }
  if (base == light_table_base_ && base && width == 64 && height == 1 &&
      format == 38 && !f.tiled && !f.packed_mips && layers == 1 && depth == 1 &&
      level_count == 1 && layout.base.level_data_extent_bytes <= sizeof(light_table_)) {
    base_source = light_table_;
  }
  if (REXCVAR_GET(mw12_zero_texture_check)) {
    const uint32_t bytes = std::min<uint32_t>(std::max(layout.base.level_data_extent_bytes, 1u), 1u << 20);
    texture.zero_load = std::all_of(base_source, base_source + bytes, [](uint8_t b) { return b == 0; });
    texture.zero_address = base;
    texture.zero_bytes = bytes;
  }
  const auto endian = xenos::Endian(f.endianness);
  const Clock::time_point phase_copy = Clock::now();
  load_phases_[0] += ns(phase_watch, phase_copy);
  bool any_blocks = false;
  uint8_t block[16];
  for (uint32_t l = 0; l < level_count; ++l) {
    // Where the level is stored: the base at base_address, the mips at mip_address at their offsets; the
    // levels from the packed one on lie in the packed mip tail, each at its place (GetPackedMipOffset).
    // With the tail at level 0, the base and the mips each have their own copy of it.
    const bool is_base = l == 0;
    const uint32_t stored = (is_base || layout.packed_level == 0) ? 0 : std::min(l, layout.packed_level);
    const texture_util::TextureGuestLayout::Level& guest_level = is_base ? layout.base : layout.mips[stored];
    const uint8_t* guest = is_base ? base_source : mips_source + layout.mip_offsets_bytes[stored];
    uint32_t packed_x = 0, packed_y = 0, packed_z = 0;
    if (f.packed_mips && l >= layout.packed_level) {
      texture_util::GetPackedMipOffset(width, height, depth, xenos::TextureFormat(format), l, packed_x, packed_y,
                                       packed_z);
    }
    const uint32_t pitch_blocks = guest_level.row_pitch_bytes / std::max(bpb, 1u);
    const Level& level = levels[l];
    const uint32_t host_row = level.blocks_w * host_bpb;
    // A linear texture copied as stored: whole rows (byte-swapped in their 16/32-bit words), not texel by texel
    // (the game's video frames, an 8-bit 1280x720 plane and two 640x360 ones every frame, cost ~4 ms of the PC's
    // record thread that way). The swap unit has to tile the row from a word boundary.
    const uint32_t swap_unit = endian == xenos::Endian::k8in16 ? 2u : endian == xenos::Endian::kNone ? 1u : 4u;
    const bool rows = !f.tiled && !is_3d && !expand16 && !depth32 && (packed_x * bpb) % swap_unit == 0 &&
                      (level.blocks_w * bpb) % swap_unit == 0 && guest_level.row_pitch_bytes % swap_unit == 0;
    any_blocks |= !rows;
    // A tiled 2D level copied as is: runs of consecutive blocks per group of 8 (TileRuns), not block by block.
    const bool tiled_runs = f.tiled && !is_3d && !expand16 && !depth32 && packed_x % 8 == 0 && bpb >= swap_unit &&
                            REXCVAR_GET(mw12_tiled_runs);
    TileRun runs[8];
    const uint32_t pitch_aligned = (pitch_blocks + 31) & ~31u;
    const uint32_t run_count = tiled_runs ? TileRuns(pitch_aligned, log2_bpb, runs) : 0;
    for (uint32_t slice = 0; slice < level.slices; ++slice) {
      uint8_t* dst_slice = upload.data + level.offset + VkDeviceSize(host_row) * level.blocks_h * slice;
      for (uint32_t by = 0; by < level.blocks_h; ++by) {
        uint8_t* const upload_row = dst_slice + VkDeviceSize(host_row) * by;
        // Rows are put together in cached memory and written to the upload (write-combined memory of the GPU) in
        // one copy: block-sized stores straight into it cost several times the detiling itself.
        const bool staged = !rows && host_row <= sizeof(staging_row_) && REXCVAR_GET(mw12_staged_rows);
        uint8_t* dst_row = staged ? staging_row_ : upload_row;
        struct Flush {
          uint8_t* to;
          const uint8_t* from;
          uint32_t bytes;
          ~Flush() {
            if (to != from) std::memcpy(to, from, bytes);
          }
        } flush{upload_row, dst_row, host_row};
        if (tiled_runs) {
          const int32_t slice_offset = int32_t(slice * guest_level.array_slice_stride_bytes);
          const int32_t gy = int32_t(by + packed_y);
          switch (endian) {
            case xenos::Endian::k8in16:
              CopyTiledRow<xenos::Endian::k8in16>(dst_row, guest, slice_offset, pitch_aligned, log2_bpb,
                                                  int32_t(packed_x), gy, level.blocks_w, runs, run_count);
              break;
            case xenos::Endian::k8in32:
              CopyTiledRow<xenos::Endian::k8in32>(dst_row, guest, slice_offset, pitch_aligned, log2_bpb,
                                                  int32_t(packed_x), gy, level.blocks_w, runs, run_count);
              break;
            case xenos::Endian::k16in32:
              CopyTiledRow<xenos::Endian::k16in32>(dst_row, guest, slice_offset, pitch_aligned, log2_bpb,
                                                   int32_t(packed_x), gy, level.blocks_w, runs, run_count);
              break;
            default:
              CopyTiledRow<xenos::Endian::kNone>(dst_row, guest, slice_offset, pitch_aligned, log2_bpb,
                                                 int32_t(packed_x), gy, level.blocks_w, runs, run_count);
              break;
          }
          if (verify_tiles) {
            // MW12_TILE_VERIFY: the block-by-block result of the same row, compared.
            uint8_t check[16 * 4096];
            TiledRow2D tiled_row(pitch_blocks, log2_bpb, gy);
            const uint32_t n = std::min<uint32_t>(level.blocks_w, sizeof(check) / 16);
            for (uint32_t bx = 0; bx < n; ++bx) {
              SwapBlock(endian, check + bx * bpb, guest + tiled_row.At(int32_t(bx + packed_x)) + slice_offset, bpb);
            }
            if (std::memcmp(check, dst_row, n * bpb) != 0 && tile_mismatches_++ < 8) {
              REXLOG_WARN("[mw12r] tiled runs differ: format {} {}x{} level {} row {} bpb {} endian {}", format,
                          width, height, l, by, bpb, uint32_t(endian));
            }
            ++tile_rows_checked_;
          }
          continue;
        }
        if (rows) {
          const uint32_t gy = by + packed_y;
          const uint8_t* src = guest + slice * guest_level.array_slice_stride_bytes + gy * guest_level.row_pitch_bytes +
                               packed_x * bpb;
          rex::graphics::texture_conversion::CopySwapBlock(endian, dst_row, src, level.blocks_w * bpb);
          continue;
        }
        TiledRow2D tiled_row(pitch_blocks, log2_bpb, int32_t(by + packed_y));
        for (uint32_t bx = 0; bx < level.blocks_w; ++bx) {
          const uint32_t gx = bx + packed_x, gy = by + packed_y;
          int32_t offset;
          if (f.tiled) {
            offset = is_3d ? texture_util::GetTiledOffset3D(int32_t(gx), int32_t(gy), int32_t(slice + packed_z),
                                                           pitch_blocks, guest_level.z_slice_stride_block_rows,
                                                           log2_bpb)
                           : tiled_row.At(int32_t(gx)) + int32_t(slice * guest_level.array_slice_stride_bytes);
          } else {
            offset = int32_t((is_3d ? (slice + packed_z) * guest_level.z_slice_stride_block_rows *
                                          guest_level.row_pitch_bytes
                                    : slice * guest_level.array_slice_stride_bytes) +
                             gy * guest_level.row_pitch_bytes + gx * bpb);
          }
          SwapBlock(endian, block, guest + offset, bpb);
          if (depth32) {
            uint32_t word;
            std::memcpy(&word, block, 4);
            const float value = DepthWordToFloat(host.convert, word);
            std::memcpy(dst_row + bx * 4, &value, 4);
          } else if (expand16) {
            uint16_t v;
            std::memcpy(&v, block, 2);
            const uint32_t rgba = Convert16(host.convert, v);
            std::memcpy(dst_row + bx * 4, &rgba, 4);
          } else {
            std::memcpy(dst_row + bx * bpb, block, bpb);
          }
        }
      }
    }
  }

  if (verify_tiles && tile_rows_checked_ && (loaded_ & 63) == 0) {
    REXLOG_INFO("[mw12r] tiled runs checked: {} rows, {} differ", tile_rows_checked_, tile_mismatches_);
  }
  const Clock::time_point phase_image = Clock::now();
  load_phases_[any_blocks ? 1 : 2] += ns(phase_copy, phase_image);
  load_phases_[4] += any_blocks ? upload_bytes : 0;  // the block-by-block loads' bytes
  ++load_phases_[any_blocks ? 5 : 6];
  struct ImagePhase {
    uint64_t* total;
    Clock::time_point start;
    ~ImagePhase() {
      *total += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    }
  } image_phase{&load_phases_[3], phase_image};
  gpu::ImageDesc image_info;
  image_info.kind = is_3d ? gpu::ImageKind::k3D : is_cube ? gpu::ImageKind::kCube : gpu::ImageKind::k2D;
  image_info.format = host.format;
  image_info.width = width;
  image_info.height = height;
  image_info.depth = depth;
  image_info.levels = level_count;
  image_info.layers = layers;
  image_info.usage = gpu::usage::kSampled | gpu::usage::kCopyDst;
  // A reload (CPU-written textures, every frame for some): the image already there is written again, after the
  // draws recorded so far that sample it. A new image cost an allocation and a GPU mapping.
  const bool reused = reuse && reuse->image && reuse->view && reuse->slot && reuse->format == host.format &&
                      reuse->width == width && reuse->height == height && reuse->levels == level_count;
  const uint64_t pool_key = PoolKey(image_info.kind, image_info.format, width, height, depth, level_count,
                                    is_3d ? 1 : layers);
  if (reused) {
    texture.image = reuse->image;
    texture.allocation = reuse->allocation;
  } else if (!TakePooledImage(pool_key, texture.image, texture.allocation) &&
             !gpu::CreateImage(*vk_, image_info, texture.image, texture.allocation)) {
    // Out of memory (the renderer relieves the pressure at the swap): sampled as missing until then.
    memory_short_ = true;
    Texture missing;
    missing.load_failed = true;
    return missing;
  }
  texture.pooled = true;
  texture.depth = depth;
  texture.kind = image_info.kind;
  gpu::Commands gpu(*vk_);
  gpu.PrepareImageForUpload(texture.image, level_count, layers, reused);
  gpu::BufferImageLevel regions[xenos::kTextureMaxMips]{};
  for (uint32_t l = 0; l < level_count; ++l) {
    const Level& level = levels[l];
    regions[l] = {upload.offset + level.offset, level.blocks_w * block_w, level.blocks_h * block_h, l, layers,
                  level.width, level.height, level.depth};
  }
  gpu.CopyBufferToImage(upload.buffer, texture.image, regions, level_count);
  if (vk_->crumbs_on()) vk_->Crumb("outside: texture upload");
  ++gpu_writes_;  // the renderer's barrier tracking: sampled after a barrier

  gpu::ViewDesc view_info;
  view_info.kind = is_3d ? gpu::ViewKind::k3D : is_cube ? gpu::ViewKind::kCube : gpu::ViewKind::k2D;
  view_info.format = host.format;
  view_info.levels = level_count;
  uint32_t swizzle = f.swizzle;
  if (depth32) {
    // Every component is the depth (the SDK's RRRR host swizzle).
    for (uint32_t c = 0; c < 4; ++c) {
      if (((swizzle >> (c * 3)) & 7) < 4) {
        swizzle &= ~(7u << (c * 3));
      }
    }
  }
  view_info.SetSwizzle(swizzle);
  if (reused) {
    texture.view = reuse->view;
    texture.heap = reuse->heap;
    texture.slot = reuse->slot;
  } else {
    if (!gpu::CreateView(*vk_, texture.image, view_info, texture.view)) {
      gpu::DestroyImageLater(*vk_, texture.image, texture.allocation);
      return Texture();
    }
    texture.heap = is_3d ? 1 : is_cube ? 2 : 0;
    texture.slot = AllocateSlot(texture.heap);
    if (texture.slot) {
      WriteImage(texture.heap, texture.slot, texture.view);
    }
  }
  texture.width = width;
  texture.height = height;
  texture.format = host.format;
  texture.layers = is_3d ? depth : layers;
  texture.levels = level_count;
  texture.load_frame = frame_.load(std::memory_order_relaxed);
  texture.reloads = reloads;
  texture.first_reload_frame = first_reload_frame;
  texture.streaming = streaming;
  texture.video_plane = streaming && plane_shape;
  // The base level's bytes and a hash of what was read (live memory): a streaming texture is compared with it once
  // a frame (TextureCache::StreamingCheck).
  texture.content_address = base;
  texture.content_bytes = uint32_t(std::min<uint64_t>(uint64_t(levels[0].blocks_w) * levels[0].blocks_h * bpb,
                                                      UINT32_MAX));
  if (streaming && base_source) {
    texture.content_hash = ContentHash(base_source, texture.content_bytes);
    texture.change_frame = reuse && reuse->streaming && reuse->content_hash == texture.content_hash
                               ? reuse->change_frame
                               : texture.load_frame;
    // Diagnostics: the memory held a frame loaded before the last one (the decoder had not written the next one yet,
    // or read too late): counted, not blocked (both hashes from live memory).
    if (reuse && reuse->streaming) {
      std::memcpy(texture.recent_hashes, reuse->recent_hashes, sizeof(texture.recent_hashes));
      for (uint32_t i = 1; i < 4; ++i) {
        if (texture.recent_hashes[i] == texture.content_hash && texture.content_hash != reuse->content_hash) {
          ++stream_stats_[5];
          break;
        }
      }
    }
    std::memmove(texture.recent_hashes + 1, texture.recent_hashes, sizeof(texture.recent_hashes[0]) * 3);
    texture.recent_hashes[0] = texture.content_hash;
  }
  if ((++loaded_ & 255) == 1) {
    REXLOG_INFO("[mw12r] textures loaded: {} ({} unsupported)", loaded_, unsupported_);
  }
  return texture;
}

}  // namespace mw12::render
