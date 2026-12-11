// sub_8918C980 (hot id 10, 1.3 % of main's samples, the top function left after ids 0-9): per-object visibility
// update. Ported from the PPC listing (mw12_recomp.50.cpp; loc_ names are its labels).
//
// r3 = object, r5 = a context passed on (r30), r6 = a manager (r29). Object: +4 u16 id, +12 / +16 a model link,
// +20 float last factor, +24 flags (1 active, 2 inline link, 4 pending refresh, 8 / 0x10 / 0x20 options), +25 byte,
// +26 u16. The factor = sub_894822E8(r5, flag bits, +26) * the link's float (+76), optionally refined by
// sub_89185CB0. Visible = factor > [0x88F00DF0]. Not active and visible: vtable[0](obj), sub_8918B028, set active.
// Active and not visible: event {3, 0, id} to sub_8919EB10(r6), clear active. Active and visible: with flag 4, a
// 48-byte record {15, 0, vector from vtable[0](obj) + 48, id} into sub_891CCC88(r6 + 16, 48, -1) and clear flag 4;
// without it and when the factor changed, the same with {13, vector from sub_89187710}.
//
// Callees get pointers into this function's guest stack frame (r1 - 192, records at +80 / +96 / +112 / +128), so the
// frame is the original's: same address, same offsets, bytes not written left as they are. The one call site reads
// no register afterwards. Float math as the recompiled code does it: doubles, fmuls rounded to single.
// Not verifiable by running twice (the callees have side effects): checked by porting review and the console run.
#include "hot_common.h"

#include <rex/ppc/func.h>

extern "C" {
REX_FUNC(sub_89185CB0);
REX_FUNC(sub_894822E8);
REX_FUNC(sub_8918B028);
REX_FUNC(sub_8919EB10);
REX_FUNC(sub_891CCC88);
REX_FUNC(sub_89187710);
REX_FUNC(sub_899AC840);
void __imp__sub_8918C980(PPCContext& __restrict, uint8_t*);
}

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

inline uint32_t Ld(uint8_t* base, uint32_t a) { return LoadU32(Guest(base, a)); }
inline uint32_t Ld8(uint8_t* base, uint32_t a) { return *Guest(base, a); }
inline uint32_t Ld16(uint8_t* base, uint32_t a) {
  const uint8_t* p = Guest(base, a);
  return (uint32_t(p[0]) << 8) | p[1];
}
inline void St16(uint8_t* base, uint32_t a, uint32_t v) {
  uint8_t* p = Guest(base, a);
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
inline double LdF(uint8_t* base, uint32_t a) {
  const uint32_t v = Ld(base, a);
  float f;
  std::memcpy(&f, &v, 4);
  return double(f);
}
inline void StF(uint8_t* base, uint32_t a, double d) {
  const float f = float(d);
  uint32_t v;
  std::memcpy(&v, &f, 4);
  StoreU32(Guest(base, a), v);
}

// obj->vtable[0](obj); returns r3.
uint32_t VCall0(PPCContext& ctx, uint8_t* base, uint32_t obj) {
  ctx.r3.u64 = obj;
  const uint32_t target = Ld(base, Ld(base, obj));
  REX_CALL_INDIRECT_FUNC(target);  // the generated code's table lookup (mw12_pch.h, the module's PCH)
  return ctx.r3.u32;
}

// The 48-byte record at frame + 96 {kind, 0, 16-byte vector at frame + 112, u16 id at frame + 128}, handed to
// sub_891CCC88(manager + 16, 48, -1), then copied there with the game's small memcpy.
void SendRecord(PPCContext& ctx, uint8_t* base, uint32_t frame, uint32_t manager, uint32_t kind, uint32_t vector,
                uint32_t id) {
  StoreU32(Guest(base, frame + 96), kind);
  std::memcpy(Guest(base, (frame + 112) & ~15u), Guest(base, vector & ~15u), 16);
  StoreU32(Guest(base, frame + 100), 0);
  St16(base, frame + 128, id);
  ctx.r3.u64 = manager + 16;
  ctx.r4.s64 = 48;
  ctx.r5.s64 = -1;
  sub_891CCC88(ctx, base);
  ctx.r4.s64 = int64_t(frame) + 96;
  ctx.r5.s64 = 48;
  sub_899AC840(ctx, base);
}

void Visibility(PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32, context = ctx.r5.u32, manager = ctx.r6.u32;
  const uint32_t old_r1 = ctx.r1.u32;
  const uint32_t frame = old_r1 - 192;
  StoreU32(Guest(base, frame), old_r1);  // stwu back chain
  ctx.r1.u64 = frame;

  const uint32_t flags0 = Ld8(base, obj + 24);
  const uint32_t link = (flags0 & 2) ? obj + 12 : Ld(base, Ld(base, obj + 12) + 40) + Ld(base, obj + 16) + 64;
  const uint32_t model = Ld(base, link);
  double f31 = LdF(base, Ld(base, link + 4) + Ld(base, model + 40) + 76);
  if (flags0 & 0x20) {
    const uint32_t at = Ld(base, link + 4) + Ld(base, model + 40);
    ctx.r3.u64 = obj;
    ctx.r5.u64 = uint64_t(at) + 32;
    ctx.f1.f64 = LdF(base, at + 76);
    sub_89185CB0(ctx, base);
    f31 = ctx.f1.f64;
  }
  // loc_8918CA08
  const uint32_t flags1 = Ld8(base, obj + 24);
  uint32_t bits = Ld8(base, obj + 25);
  if (!(flags1 & 0x10)) bits |= 32;
  if (flags1 & 8) bits |= 4;
  ctx.r3.u64 = context;
  ctx.r4.u64 = bits;
  ctx.r5.u64 = Ld16(base, obj + 26);
  sub_894822E8(ctx, base);
  const double factor = double(float(ctx.f1.f64 * f31));
  const double last = LdF(base, obj + 20);
  const bool changed = !(last == factor) || __builtin_isnan(last) || __builtin_isnan(factor);
  StF(base, obj + 20, factor);
  const double threshold = LdF(base, 0x88F00DF0);
  const bool visible = !__builtin_isnan(factor) && !__builtin_isnan(threshold) && factor > threshold;
  // loc_8918CA78
  const uint32_t flags2 = Ld8(base, obj + 24);
  if (!(flags2 & 1)) {
    if (visible) {
      const uint32_t r = VCall0(ctx, base, obj);
      ctx.r3.u64 = obj;
      ctx.r4.u64 = r;
      ctx.r5.u64 = manager;
      sub_8918B028(ctx, base);
      *Guest(base, obj + 24) = uint8_t(Ld8(base, obj + 24) | 1);
    }
  } else if (!visible) {
    // loc_8918CADC: event {3, 0, id} at frame + 80.
    const uint32_t id = Ld16(base, obj + 4);
    StoreU32(Guest(base, frame + 84), 0);
    StoreU32(Guest(base, frame + 80), 3);
    *Guest(base, frame + 90) = 0;
    St16(base, frame + 88, id);
    ctx.r3.u64 = manager;
    ctx.r4.s64 = int64_t(frame) + 80;
    sub_8919EB10(ctx, base);
    *Guest(base, obj + 24) = uint8_t(Ld8(base, obj + 24) & 0xFEu);
  } else if (flags2 & 4) {
    // loc_8918CB24
    const uint32_t r = VCall0(ctx, base, obj);
    SendRecord(ctx, base, frame, manager, 15, r + 48, Ld16(base, obj + 4));
    *Guest(base, obj + 24) = uint8_t(Ld8(base, obj + 24) & ~4u);
  } else if (changed) {
    // loc_8918CBA0
    const uint32_t id = Ld16(base, obj + 4);
    ctx.r3.s64 = int64_t(frame) + 80;
    ctx.r4.u64 = obj;
    sub_89187710(ctx, base);
    SendRecord(ctx, base, frame, manager, 13, ctx.r3.u32, id);
  }
  ctx.r1.u64 = old_r1;
}

}  // namespace

REX_HOOK_RAW(sub_8918C980) {
  if (!mw12::hot::On(10)) {
    __imp__sub_8918C980(ctx, base);
    return;
  }
  if (mw12::hot::Verifying()) {
    // Callees with side effects: no second run. Count the calls only.
    mw12::hot::Entered(10, "sub_8918C980");
  }
  Visibility(ctx, base);
}
