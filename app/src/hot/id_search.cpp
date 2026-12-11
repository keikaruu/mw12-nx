// sub_894EB080 (hot id 5, 0.3 % of main's samples, 31 call sites): is the 16-bit id r4 among the 80 signed 16-bit
// entries at r3 + 10888? Returns r3 = 1 / 0 (callers read only r3, as its low byte). Ported from the PPC listing
// (mw12_recomp.151.cpp); the integer volatile registers r7..r10 are left as the original leaves them.
#include "hot_common.h"

namespace {

using mw12::hot::Guest;

void IdSearch(PPCContext& ctx, uint8_t* base) {
  const uint32_t table = ctx.r3.u32 + 10888;
  const int32_t want = int16_t(uint16_t(ctx.r4.u32));
  const uint8_t* p = Guest(base, table);
  uint32_t i = 0;
  int32_t value = 0;
  uint32_t raw = 0;
  bool found = false;
  for (; i < 80; ++i) {
    raw = (uint32_t(p[2 * i]) << 8) | p[2 * i + 1];
    value = int16_t(raw);
    if (value == want) {
      found = true;
      break;
    }
  }
  // Registers as the original leaves them in the context (its r11 is a local): r10 = index, r8 = entry, r7 = entry
  // sign-extended, r9 = r4 sign-extended (64-bit, extsh).
  ctx.r9.s64 = want;
  ctx.r10.u64 = i;
  ctx.r8.u64 = raw;
  ctx.r7.s64 = value;
  ctx.r3.u64 = found ? 1 : 0;
}

}  // namespace

MW12_HOT_REWRITE(5, sub_894EB080, IdSearch, ::mw12::hot::GuestRanges{}, 0x780u)
