// Small hot lookups, ported from their PPC listings. Their callers (checked in the generated code) read only r3 after
// the call; r3 is reproduced with all 64 bits, the other volatile registers are not.
//
// id 6 sub_89326078 (0.2 %, 119 call sites): binary search (lower bound) of the signed key r4 in u16 [r3] entries of
//   8 bytes at [r3 + 8] (key = first word); returns the index or -1.
// id 7 sub_89119B30 (0.2 %): marks a node of the bounds tree (r4) and its ancestors dirty (bit 0 of +80), parents by
//   the u16 at +64 (0xFFFF = root), nodes at [[r3 + 0x4DC44] + 96 * index] (the tree of bounds_refit.cpp).
// id 8 sub_89093C28 (0.1 %): open-addressing hash lookup: size [r3], empty key [r3 + 4], keys [r3 + 8], from
//   key % size wrapping round; returns [r3 + 12] + slot (not scaled) or 0.
// id 9 sub_895C4518 (0.1 %): the same with keys [r3], empty key -1, size [r3 + 8]; returns [r3 + 4] + 4 * slot or 0.
#include "hot_common.h"

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline uint32_t Ld16(uint8_t* base, uint32_t a) {
  const uint8_t* p = Guest(base, a);
  return (uint32_t(p[0]) << 8) | p[1];
}

void BinarySearch(PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32;
  const int32_t key = ctx.r4.s32;
  const uint32_t first = Ld(base, obj + 8);
  const uint32_t end = first + (Ld16(base, obj) << 3);
  int32_t count = int32_t(end - first) >> 3;
  uint32_t at = first;
  while (count > 0) {
    const int32_t half = count >> 1;
    const uint32_t mid = at + (uint32_t(half) << 3);
    if (int32_t(Ld(base, mid)) < key) {
      count = count - half - 1;
      at = mid + 8;
    } else {
      count = half;
    }
  }
  if (at == end || int32_t(Ld(base, at)) != key) {
    ctx.r3.s64 = -1;
  } else {
    ctx.r3.s64 = int32_t(at - first) >> 3;
  }
}

void MarkDirty(PPCContext& ctx, uint8_t* base) {
  uint32_t node = ctx.r4.u32;
  StoreU32(Guest(base, node + 80), Ld(base, node + 80) | 1);
  uint32_t parent = Ld16(base, node + 64);
  if (parent == 0xFFFFu) return;
  const uint32_t nodes_at = ctx.r3.u32 + 0x4DC44;
  while (true) {
    node = Ld(base, nodes_at) + parent * 96;  // the array pointer is reloaded every step, as the original does
    StoreU32(Guest(base, node + 80), Ld(base, node + 80) | 1);
    parent = Ld16(base, node + 64);
    if (parent == 0xFFFFu) return;
  }
}

void HashLookup12(PPCContext& ctx, uint8_t* base) {
  const uint32_t t = ctx.r3.u32, key = ctx.r4.u32;
  const uint32_t size = Ld(base, t);
  const uint32_t q = size ? key / size : 0;
  const uint64_t start64 = ctx.r4.u64 - uint64_t(int64_t(int32_t(q)) * int64_t(int32_t(size)));  // r6
  const uint32_t start = uint32_t(start64);
  uint64_t slot = start64;  // r9, a 64-bit register in the original
  if (start < size) {
    const uint32_t keys = Ld(base, t + 8);
    for (uint32_t off = start * 4; uint32_t(slot) < size; ++slot, off += 4) {
      const uint32_t v = Ld(base, keys + off);
      if (v == key) {
        ctx.r3.u64 = uint64_t(Ld(base, t + 12)) + slot;
        return;
      }
      if (v == Ld(base, t + 4)) {
        ctx.r3.u64 = 0;
        return;
      }
    }
  }
  slot = 0;
  if (start != 0) {
    const uint32_t keys = Ld(base, t + 8);
    for (uint32_t off = 0; uint32_t(slot) < start; ++slot, off += 4) {
      const uint32_t v = Ld(base, keys + off);
      if (v == key) {
        ctx.r3.u64 = uint64_t(Ld(base, t + 12)) + slot;
        return;
      }
      if (v == Ld(base, t + 4)) break;
    }
  }
  ctx.r3.u64 = 0;
}

void HashLookup4(PPCContext& ctx, uint8_t* base) {
  const uint32_t t = ctx.r3.u32, key = ctx.r4.u32;
  const uint32_t size = Ld(base, t + 8);
  const uint32_t q = size ? key / size : 0;
  const uint32_t start = uint32_t(ctx.r4.u64 - uint64_t(int64_t(int32_t(q)) * int64_t(int32_t(size))));
  auto found = [&](uint32_t slot) { ctx.r3.u64 = uint64_t(Ld(base, t + 4)) + uint64_t(uint32_t(slot << 2)); };
  if (start < size) {
    const uint32_t keys = Ld(base, t);
    for (uint32_t slot = start; slot < size; ++slot) {
      const uint32_t v = Ld(base, keys + slot * 4);
      if (v == key) return found(slot);
      if (v == 0xFFFFFFFFu) {
        ctx.r3.u64 = 0;
        return;
      }
    }
  }
  if (start != 0) {
    const uint32_t keys = Ld(base, t);
    for (uint32_t slot = 0; slot < start; ++slot) {
      const uint32_t v = Ld(base, keys + slot * 4);
      if (v == key) return found(slot);
      if (v == 0xFFFFFFFFu) break;
    }
  }
  ctx.r3.u64 = 0;
}

// Verify ranges for MarkDirty: the node and every ancestor's flag word.
mw12::hot::GuestRanges DirtyRanges(const PPCContext& ctx, uint8_t* base) {
  mw12::hot::GuestRanges r{{ctx.r4.u32 + 80, 4}};
  uint32_t parent = Ld16(base, ctx.r4.u32 + 64);
  for (int depth = 0; parent != 0xFFFFu && depth < 64; ++depth) {
    const uint32_t node = Ld(base, ctx.r3.u32 + 0x4DC44) + parent * 96;
    r.push_back({node + 80, 4});
    parent = Ld16(base, node + 64);
  }
  return r;
}

}  // namespace

MW12_HOT_REWRITE(6, sub_89326078, BinarySearch, ::mw12::hot::GuestRanges{}, 0)
MW12_HOT_REWRITE(7, sub_89119B30, MarkDirty, DirtyRanges(ctx, base), 0)
MW12_HOT_REWRITE(8, sub_89093C28, HashLookup12, ::mw12::hot::GuestRanges{}, 0)
MW12_HOT_REWRITE(9, sub_895C4518, HashLookup4, ::mw12::hot::GuestRanges{}, 0)
