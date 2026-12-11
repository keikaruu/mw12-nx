// sub_896090B0 (hot id 11, 1.1 % of main's samples): walks two lists sorted by a signed key (8-byte entries {key,
// u8 slot, u8 removed, u16 id}) and updates two sets: an entry of list A (r3) is added to set X (r6) after
// sub_8960E778(Y, entry, vector, r5), or removed from X when its "removed" byte is set; an entry of list B (r4) the
// same with the sets swapped. The lower key goes first (B on a tie). Ported from the PPC listing (mw12_recomp.46.cpp).
//
// List: +0 entries, +8 vector table (16 bytes a slot), +12 count. Set: +0 u16 ids, +4 vectors (16 bytes), +12 count;
// added at the end (the vector permuted by the controls at 0x88F5C6A0 / 0x88F5C6B0, vperm + vsldoi 8), removed by
// moving the last one into its place. The two call sites read no register afterwards. Callees have side effects:
// verify mode only counts the calls.
#include "hot_common.h"

extern "C" {
REX_FUNC(sub_8960E778);
void __imp__sub_896090B0(PPCContext& __restrict, uint8_t*);
}

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline uint32_t Ld16(uint8_t* base, uint32_t a) {
  const uint8_t* p = Guest(base, a);
  return (uint32_t(p[0]) << 8) | p[1];
}
inline void St16(uint8_t* base, uint32_t a, uint32_t v) {
  uint8_t* p = Guest(base, a);
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}

constexpr uint32_t kPermHigh = 0x88F5C6A0;  // v7: the first half of the stored vector
constexpr uint32_t kPermLow = 0x88F5C6B0;   // v0: the second half

void Append(uint8_t* base, uint32_t set, uint32_t id, uint32_t vector) {
  const uint32_t count = Ld(base, set + 12);
  const uint32_t ids = Ld(base, set), vectors = Ld(base, set + 4);
  StoreU32(Guest(base, set + 12), count + 1);
  St16(base, ids + count * 2, id);
  uint8_t v[16], hi[16], lo[16], out[16];
  std::memcpy(v, Guest(base, vector & ~15u), 16);
  const uint8_t* c7 = Guest(base, kPermHigh);
  const uint8_t* c0 = Guest(base, kPermLow);
  for (int i = 0; i < 16; ++i) {
    hi[i] = v[c7[i] & 15];  // vperm v, v, control: both halves are v
    lo[i] = v[c0[i] & 15];
  }
  std::memcpy(out, hi + 8, 8);  // vsldoi 8: bytes 8..23 of hi | lo
  std::memcpy(out + 8, lo, 8);
  std::memcpy(Guest(base, (vectors + count * 16) & ~15u), out, 16);
}

void Remove(uint8_t* base, uint32_t set, uint32_t id) {
  const uint32_t count = Ld(base, set + 12);
  if (count == 0) return;
  const uint32_t ids = Ld(base, set);
  for (uint32_t i = 0; i < Ld(base, set + 12); ++i) {
    if (Ld16(base, ids + i * 2) != id) continue;
    const uint32_t vectors = Ld(base, set + 4);
    const uint32_t last_id = Ld16(base, ids + count * 2 - 2);
    StoreU32(Guest(base, set + 12), count - 1);
    St16(base, ids + i * 2, last_id);
    std::memcpy(Guest(base, (vectors + i * 16) & ~15u), Guest(base, (vectors + count * 16 - 16) & ~15u), 16);
    return;
  }
}

// One entry: added (after sub_8960E778(other set, entry, vector, param)) or removed.
void Step(PPCContext& ctx, uint8_t* base, uint32_t entry, uint32_t list, uint32_t set, uint32_t other, uint32_t param) {
  const uint32_t id = Ld16(base, entry + 6);
  if (*Guest(base, entry + 5) != 0) {
    Remove(base, set, id);
    return;
  }
  const uint32_t vector = (uint32_t(*Guest(base, entry + 4)) << 4) + Ld(base, list + 8);
  ctx.r3.u64 = other;
  ctx.r4.u64 = entry;
  ctx.r5.u64 = vector;
  ctx.r6.u64 = param;
  sub_8960E778(ctx, base);
  Append(base, set, Ld16(base, entry + 6), vector);
}

void SetMerge(PPCContext& ctx, uint8_t* base) {
  const uint32_t a = ctx.r3.u32, b = ctx.r4.u32, param = ctx.r5.u32, x = ctx.r6.u32, y = ctx.r7.u32;
  const uint32_t na = Ld(base, a + 12), nb = Ld(base, b + 12);
  if (na == 0 || nb == 0) return;
  const uint32_t old_r1 = ctx.r1.u32;
  const uint32_t frame = old_r1 - 224;
  StoreU32(Guest(base, frame), old_r1);
  ctx.r1.u64 = frame;
  uint32_t ea = Ld(base, a), eb = Ld(base, b);
  int32_t ka = int32_t(Ld(base, ea)), kb = int32_t(Ld(base, eb));
  uint32_t i = 0, j = 0;
  while (true) {
    if (kb > ka) {
      Step(ctx, base, ea, a, x, y, param);
      if (++i >= na) break;
      ea += 8;
      ka = int32_t(Ld(base, ea));
    } else {
      Step(ctx, base, eb, b, y, x, param);
      if (++j >= nb) break;
      eb += 8;
      kb = int32_t(Ld(base, eb));
    }
  }
  ctx.r1.u64 = old_r1;
}

}  // namespace

REX_HOOK_RAW(sub_896090B0) {
  if (!mw12::hot::On(11)) {
    __imp__sub_896090B0(ctx, base);
    return;
  }
  if (mw12::hot::Verifying()) mw12::hot::Entered(11, "sub_896090B0");
  SetMerge(ctx, base);
}
