// sub_89503DD8 (hot id 13, 0.2 % of main's samples): resets three tables of an object. Ported from the PPC listing
// (mw12_recomp.123.cpp). Each table's 128-byte cache lines are zeroed (dcbzl: memset of the aligned line, which may
// start before the table and end after it) just ahead of the entry being written, exactly as the original walks
// them, then the entry's fields are set:
//   [r3 + 0], count [r3 + 4], 24-byte entries: +0 / +2 / +6 / +8 u16 0xFFFF, +4 u16 0, +12 byte 0xFF,
//     +10 / +11 / +22 / +23 byte 0; also [r3 + 56] = [r3 + 60] = 0 first.
//   [r3 + 8], count [r3 + 12], 12-byte entries: +0..+8 five u16 0xFFFF, +10 byte 0.
//   [r3 + 32], count [r3 + 36], 256-byte entries: +4 / +12 u32 0, +20 / +32 / +34 u16 0, +116..+155 u16 0.
// The counts are re-read every step (signed), the table pointers for the line zeroing once. The 4 call sites read
// no register afterwards.
#include "hot_common.h"

extern "C" void __imp__sub_89503DD8(PPCContext& __restrict, uint8_t*);

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline void St16(uint8_t* base, uint32_t a, uint32_t v) {
  uint8_t* p = Guest(base, a);
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
inline void St8(uint8_t* base, uint32_t a, uint32_t v) { *Guest(base, a) = uint8_t(v); }

// The original's line zeroing ahead of entry i: lines from `zeroed` while below (i + 1) * size, not for the last entry.
void ZeroAhead(uint8_t* base, uint32_t table, uint32_t& zeroed, int32_t i, int32_t count, uint32_t size) {
  if (i + 1 >= count) return;
  const uint32_t end = uint32_t(i + 1) * size;
  while (zeroed < end) {
    std::memset(Guest(base, (zeroed + table) & ~127u), 0, 128);
    zeroed += 128;
  }
}

void TableReset(PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32;
  {
    const uint32_t table = Ld(base, obj);
    StoreU32(Guest(base, obj + 60), 0);
    StoreU32(Guest(base, obj + 56), 0);
    uint32_t zeroed = 0;
    for (int32_t i = 0; i < int32_t(Ld(base, obj + 4)); ++i) {
      ZeroAhead(base, table, zeroed, i, int32_t(Ld(base, obj + 4)), 24);
      const uint32_t e = Ld(base, obj) + uint32_t(i) * 24;
      St8(base, e + 23, 0);
      St16(base, e + 0, 0xFFFF);
      St16(base, e + 2, 0xFFFF);
      St16(base, e + 4, 0);
      St8(base, e + 12, 0xFF);
      St8(base, e + 22, 0);
      St8(base, e + 10, 0);
      St16(base, e + 6, 0xFFFF);
      St8(base, e + 11, 0);
      St16(base, e + 8, 0xFFFF);
    }
  }
  {
    const uint32_t table = Ld(base, obj + 8);
    uint32_t zeroed = 0;
    for (int32_t i = 0; i < int32_t(Ld(base, obj + 12)); ++i) {
      ZeroAhead(base, table, zeroed, i, int32_t(Ld(base, obj + 12)), 12);
      const uint32_t e = Ld(base, obj + 8) + uint32_t(i) * 12;
      St8(base, e + 10, 0);
      for (uint32_t f = 0; f < 10; f += 2) St16(base, e + f, 0xFFFF);
    }
  }
  {
    const uint32_t table = Ld(base, obj + 32);
    uint32_t zeroed = 0;
    for (int32_t i = 0; i < int32_t(Ld(base, obj + 36)); ++i) {
      ZeroAhead(base, table, zeroed, i, int32_t(Ld(base, obj + 36)), 256);
      const uint32_t e = Ld(base, obj + 32) + uint32_t(i) * 256;
      StoreU32(Guest(base, e + 4), 0);
      StoreU32(Guest(base, e + 12), 0);
      St16(base, e + 20, 0);
      std::memset(Guest(base, e + 116), 0, 40);
      St16(base, e + 32, 0);
      St16(base, e + 34, 0);
    }
  }
}

// Verify: every byte the original may write: the three tables (with their line zeroing, a line before and after)
// and the two words at +56.
mw12::hot::GuestRanges Ranges(const PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32;
  mw12::hot::GuestRanges r{{obj + 56, 8}};
  const uint32_t sizes[3] = {24, 12, 256}, at[3] = {0, 8, 32};
  for (int t = 0; t < 3; ++t) {
    const uint32_t table = Ld(base, obj + at[t]);
    const int32_t count = int32_t(Ld(base, obj + at[t] + 4));
    if (count <= 0) continue;
    const uint32_t first = table & ~127u;
    const uint32_t last = (table + uint32_t(count) * sizes[t] + 127 + 128) & ~127u;
    r.push_back({first, last - first});
  }
  return r;
}

}  // namespace

MW12_HOT_REWRITE(13, sub_89503DD8, TableReset, Ranges(ctx, base), 0)
