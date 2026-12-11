// MW12 renderer: the Xenos 2D texture tiling (texture_util::GetTiledOffset2D) for loops over rows of blocks.
//
// The address of block (x, y) mixes the bits of x and y, but the bits of x & 7 land on their own bits: inside an
// aligned group of 8 blocks of a row, the offset is the group's offset plus a delta that depends only on x & 7 and
// the block size. A row walks its blocks with one full computation per 8 blocks and a table lookup for the others,
// all inline - the per-block call into the SDK cost most of a texture load (and of a resolve written back) on the
// console's CPU. tools/tiling_check.cpp checks it against the SDK's formula block by block.
#pragma once

#include <cstdint>

namespace mw12::render {

// texture_util::GetTiledOffset2D, inline (pitch already aligned to 32 blocks).
inline int32_t TiledOffset2D(int32_t x, int32_t y, uint32_t pitch_aligned, uint32_t log2_bpb) {
  const int32_t macro = ((x >> 5) + (y >> 5) * int32_t(pitch_aligned >> 5)) << (log2_bpb + 7);
  const int32_t micro = ((x & 7) + ((y & 0xE) << 2)) << log2_bpb;
  const int32_t offset = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + ((y & 1) << 4);
  return ((offset & ~0x1FF) << 3) + ((y & 16) << 7) + ((offset & 0x1C0) << 2) +
         (((((y & 8) >> 2) + (x >> 3)) & 3) << 6) + (offset & 0x3F);
}

// The blocks of one row y of a tiled 2D surface, walked left to right (any order works; consecutive x are cheap).
class TiledRow2D {
 public:
  // pitch: the surface's pitch in blocks (aligned to 32 here, as the SDK does); log2_bpb: log2 of bytes per block.
  TiledRow2D(uint32_t pitch, uint32_t log2_bpb, int32_t y)
      : pitch_aligned_((pitch + 31) & ~31u), log2_bpb_(log2_bpb), y_(y) {
    const int32_t origin = TiledOffset2D(0, 0, pitch_aligned_, log2_bpb);
    for (int32_t i = 0; i < 8; ++i) {
      delta_[i] = TiledOffset2D(i, 0, pitch_aligned_, log2_bpb) - origin;
    }
  }
  int32_t At(int32_t x) {
    const int32_t group = x >> 3;
    if (group != group_) {
      group_ = group;
      group_offset_ = TiledOffset2D(group << 3, y_, pitch_aligned_, log2_bpb_);
    }
    return group_offset_ + delta_[x & 7];
  }

 private:
  uint32_t pitch_aligned_, log2_bpb_;
  int32_t y_;
  int32_t group_ = -1, group_offset_ = 0;
  int32_t delta_[8];
};

}  // namespace mw12::render
