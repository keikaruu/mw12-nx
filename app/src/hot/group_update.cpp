// sub_8919DBD8 (hot id 12, 0.7 % of main's samples): updates the items of every active group and collects the keys
// of the items that report a change. Ported from the PPC listing (mw12_recomp.159.cpp).
//
// r3 = owner, f1 = time step. Owner: +0x1A2B4 u16 group count, [+0x1A2BC] groups of 20 bytes {+0 u16 item count,
// +8 item array, +16 controller}, +32 key list (u32), +5984 its count. For each group whose controller's vtable[4]
// returns an odd r3, every item's vtable[3](item, f1) runs; a non-zero low byte means "changed": the key at
// [[item + 8] + 12] is appended to the list unless already there. An item may remove itself from its group (the
// group's count drops): the same index is then run again. Returns r3 = list count != 0. The call site reads only
// r3. Virtual calls have side effects: verify mode only counts the calls.
#include "hot_common.h"

extern "C" void __imp__sub_8919DBD8(PPCContext& __restrict, uint8_t*);

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline uint32_t Ld16(uint8_t* base, uint32_t a) {
  const uint8_t* p = Guest(base, a);
  return (uint32_t(p[0]) << 8) | p[1];
}

// object->vtable[slot](object) with r3 = object (and f1 as set by the caller); returns r3.
uint32_t VCall(PPCContext& ctx, uint8_t* base, uint32_t object, uint32_t slot) {
  ctx.r3.u64 = object;
  const uint32_t target = Ld(base, Ld(base, object) + 4 * slot);
  REX_CALL_INDIRECT_FUNC(target);
  return ctx.r3.u32;
}

void GroupUpdate(PPCContext& ctx, uint8_t* base) {
  const uint32_t owner = ctx.r3.u32;
  const double dt = ctx.f1.f64;
  const uint32_t groups_count = Ld16(base, owner + 0x1A2B4);
  const uint32_t old_r1 = ctx.r1.u32;
  const uint32_t frame = old_r1 - 176;
  StoreU32(Guest(base, frame), old_r1);
  ctx.r1.u64 = frame;
  const uint32_t list = owner + 32, list_count = owner + 32 + 5952;
  for (uint32_t g = 0; g < groups_count; ++g) {
    const uint32_t group = Ld(base, owner + 0x1A2BC) + g * 20;
    if (!(VCall(ctx, base, Ld(base, group + 16), 4) & 1)) continue;
    int32_t count = int32_t(Ld16(base, group));
    for (int32_t k = 0; k < count; ++k) {
      const uint32_t item = Ld(base, Ld(base, group + 8) + uint32_t(k) * 4);
      ctx.f1.f64 = dt;
      if (uint8_t(VCall(ctx, base, item, 3)) == 0) continue;
      const int32_t now = int32_t(Ld16(base, group));
      if (now != count) {  // the item left the group: run this index again
        count = now;
        --k;
        continue;
      }
      const uint32_t key = Ld(base, Ld(base, item + 8) + 12);
      const uint32_t n0 = Ld(base, list_count);
      bool found = false;
      for (uint32_t i = 0; n0 != 0 && i < Ld(base, list_count); ++i) {
        if (Ld(base, list + i * 4) == key) {
          found = true;
          break;
        }
      }
      if (!found) {
        StoreU32(Guest(base, list + n0 * 4), key);
        StoreU32(Guest(base, list_count), Ld(base, list_count) + 1);
      }
    }
  }
  ctx.r1.u64 = old_r1;
  ctx.r3.u64 = Ld(base, owner + 5984) != 0 ? 1 : 0;
}

}  // namespace

REX_HOOK_RAW(sub_8919DBD8) {
  if (!mw12::hot::On(12)) {
    __imp__sub_8919DBD8(ctx, base);
    return;
  }
  if (mw12::hot::Verifying()) mw12::hot::Entered(12, "sub_8919DBD8");
  GroupUpdate(ctx, base);
}
