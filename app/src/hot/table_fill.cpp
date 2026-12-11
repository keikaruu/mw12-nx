// sub_89504040 (hot id 14, 0.2 % of main's samples): lays out the per-cell lists of an object's 256-byte cells in one
// u16 pool and fills them from the two entry tables reset by sub_89503DD8 (table_reset.cpp). Ported from the PPC
// listing (mw12_recomp.50.cpp; loc_ names are its labels). All address arithmetic is 32-bit, indexes sign-extended
// from 16 / 8 bits as the original's extsh / extsb do.
//
// Object: [+0] 24-byte entries (count +4), [+8] 12-byte entries (count +12), [+24] 8-byte records (count +56),
// [+32] 256-byte cells (count +36), [+48] the u16 pool. Cell: +0/+8/+16/+24/+28/+36..+112 list pointers into the
// pool, sized by the counts at +4/+12 (u32), +20/+32/+34/+116..+154 (u16) which are then zeroed and used as fill
// counters; +52 / +104 / +112 more list pointers with u16 counters at +124 / +150 / +154. The 2 call sites read no
// register afterwards.
#include "hot_common.h"

extern "C" void __imp__sub_89504040(PPCContext& __restrict, uint8_t*);

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline uint32_t Ld16(uint8_t* base, uint32_t a) {
  const uint8_t* p = Guest(base, a);
  return (uint32_t(p[0]) << 8) | p[1];
}
inline int32_t Ld16s(uint8_t* base, uint32_t a) { return int16_t(Ld16(base, a)); }
inline void St16(uint8_t* base, uint32_t a, uint32_t v) {
  uint8_t* p = Guest(base, a);
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
inline uint32_t Cell(uint8_t* base, uint32_t obj, int32_t index) { return (uint32_t(index) << 8) + Ld(base, obj + 32); }
// Append `value` to the u16 list at [cell + list] whose u16 counter is at cell + counter.
inline void Push16(uint8_t* base, uint32_t cell, uint32_t list, uint32_t counter, uint32_t value) {
  const int32_t n = Ld16s(base, cell + counter);
  St16(base, Ld(base, cell + list) + uint32_t(n) * 2, value);
  St16(base, cell + counter, uint32_t(n + 1));
}

void TableFill(PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32;
  // loc_89504064: list pointers of every cell.
  uint32_t off = 0;
  for (int32_t i = 0; i < int32_t(Ld(base, obj + 36)); ++i) {
    const uint32_t e = Ld(base, obj + 32) + uint32_t(i) * 256;
    const uint32_t n4 = Ld(base, e + 4), n12 = Ld(base, e + 12);
    StoreU32(Guest(base, e + 0), Ld(base, obj + 48) + off * 2);
    StoreU32(Guest(base, e + 4), 0);
    off += n4;
    const int32_t n20 = Ld16s(base, e + 20);
    StoreU32(Guest(base, e + 12), 0);
    StoreU32(Guest(base, e + 8), off * 2 + Ld(base, obj + 48));
    off += n12;
    St16(base, e + 20, 0);
    StoreU32(Guest(base, e + 16), off * 2 + Ld(base, obj + 48));
    off += uint32_t(n20);
    for (uint32_t k = 0; k < 2; ++k) {  // loc_895040D4
      StoreU32(Guest(base, e + 24 + 4 * k), off * 2 + Ld(base, obj + 48));
      const int32_t n = Ld16s(base, e + 32 + 2 * k);
      St16(base, e + 32 + 2 * k, 0);
      off += uint32_t(n);
    }
    for (uint32_t k = 0; k < 20; ++k) {  // loc_89504108: halved counts, rounded toward zero (srawi + addze)
      const int32_t n = Ld16s(base, e + 116 + 2 * k);
      StoreU32(Guest(base, e + 36 + 4 * k), off * 2 + Ld(base, obj + 48));
      St16(base, e + 116 + 2 * k, 0);
      off += uint32_t(n / 2);
    }
  }
  // loc_8950415C: the 24-byte entries.
  for (int32_t i = 0; i < int32_t(Ld(base, obj + 4)); ++i) {
    const uint32_t e = Ld(base, obj) + uint32_t(i) * 24;
    if (*Guest(base, e + 23) == 0) continue;
    const uint32_t cell = Cell(base, obj, Ld16s(base, e));
    const uint32_t n = Ld(base, cell + 4);
    St16(base, Ld(base, cell) + n * 2, uint32_t(i));
    StoreU32(Guest(base, cell + 4), n + 1);
    if (*Guest(base, e + 10) != 0) Push16(base, cell, 24, 32, Ld16(base, e + 6));
    if (*Guest(base, e + 11) != 0) Push16(base, cell, 28, 34, Ld16(base, e + 8));
  }
  // loc_89504228: the 12-byte entries.
  for (int32_t i = 0; i < int32_t(Ld(base, obj + 12)); ++i) {
    const uint32_t e = Ld(base, obj + 8) + uint32_t(i) * 12;
    if (*Guest(base, e + 10) == 0) continue;
    const uint32_t cell = Cell(base, obj, Ld16s(base, e));
    const uint32_t n = Ld(base, cell + 12);
    St16(base, Ld(base, cell + 8) + n * 2, uint32_t(i));
    StoreU32(Guest(base, cell + 12), n + 1);
    if (const uint32_t v = Ld16(base, e + 8); v != 0xFFFF) Push16(base, cell, 16, 20, v);
    if (const uint32_t v = Ld16(base, e + 2); v != 0xFFFF) Push16(base, cell, 52, 124, v);
    if (const uint32_t v = Ld16(base, e + 4); v != 0xFFFF) Push16(base, cell, 104, 150, v);
    if (const uint32_t v = Ld16(base, e + 6); v != 0xFFFF) Push16(base, cell, 112, 154, v);
  }
  // loc_89504334: the 8-byte records {s8 cell, s8 slot, u16 value}: list [cell + 4 * (slot + 9)], counter
  // u16 [cell + 2 * (slot + 58)].
  for (int32_t i = 0; i < int32_t(Ld(base, obj + 56)); ++i) {
    const uint32_t r = Ld(base, obj + 24) + uint32_t(i) * 8;
    const int32_t c = int8_t(*Guest(base, r));
    const int32_t slot = int8_t(*Guest(base, r + 1));
    const uint32_t value = Ld16(base, r + 2);
    const uint32_t cell = Cell(base, obj, c);
    const int32_t n = Ld16s(base, cell + uint32_t(slot + 58) * 2);
    const uint32_t list = Ld(base, cell + uint32_t(slot + 9) * 4);
    St16(base, list + uint32_t(n) * 2, value);
    const int32_t slot2 = int8_t(*Guest(base, r + 1));  // re-read after the store, as the original does
    St16(base, cell + uint32_t(slot2 + 58) * 2, uint32_t(int16_t(n + 1)));
  }
}

// Verify: every write lands in the cells or in the pool up to the final offset, computed here from the same counts.
mw12::hot::GuestRanges Ranges(const PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32;
  const int32_t cells = int32_t(Ld(base, obj + 36));
  if (cells <= 0) return {};
  uint32_t off = 0;
  for (int32_t i = 0; i < cells; ++i) {
    const uint32_t e = Ld(base, obj + 32) + uint32_t(i) * 256;
    off += Ld(base, e + 4) + Ld(base, e + 12) + uint32_t(Ld16s(base, e + 20)) + uint32_t(Ld16s(base, e + 32)) +
           uint32_t(Ld16s(base, e + 34));
    for (uint32_t k = 0; k < 20; ++k) off += uint32_t(Ld16s(base, e + 116 + 2 * k) / 2);
  }
  return {{Ld(base, obj + 32), uint32_t(cells) * 256}, {Ld(base, obj + 48), off * 2 + 2}};
}

}  // namespace

MW12_HOT_REWRITE(14, sub_89504040, TableFill, Ranges(ctx, base), 0)
