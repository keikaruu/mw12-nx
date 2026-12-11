// sub_89605C18 (hot id 3, the top function of main's own samples, 1.7 %): refit of one node of a 4-ary bounds tree
// (r3 = owner object, r4 = node index), recursing into dirty children. Ported from the PPC listing
// (mw12_recomp.102.cpp); the loc_ names below are its labels.
//
// Owner: [obj + 0x4DC44] = node array P (96-byte nodes), [obj + 0x4DC58] = mask array F (a word per node); item
// vectors at obj + 0x13700 + 16 * k. Node: +0 / +16 / +32 / +48 float4, +66 u16 first child (0xFFFF none), +68 s32
// item count, +72 item list base, +76 u16 first item, +80 flags (bit 0 dirty), +84 OR of the items' masks.
//
// VMX float semantics as the recompiled code has them (simde, exact SSE): max(a, b) = a > b ? a : b, min(a, b) =
// a < b ? a : b, operand order kept; add / sub / mul in single precision under the same host FPCR. Lanes are PPC
// word order. Callers (sub_8960DA.., sub_8960DC.., and the recursion) return right after the call; r3 is kept,
// the other volatile registers are not reproduced.
#include "hot_common.h"

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

struct V {
  float f[4];
};

inline float LoadF(const uint8_t* p) {
  const uint32_t v = LoadU32(p);
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}

inline void StoreF(uint8_t* p, float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  StoreU32(p, v);
}

inline V LoadV(uint8_t* base, uint32_t address) {
  const uint8_t* p = Guest(base, address & ~15u);
  return V{{LoadF(p), LoadF(p + 4), LoadF(p + 8), LoadF(p + 12)}};
}

inline void StoreV(uint8_t* base, uint32_t address, const V& v) {
  uint8_t* p = Guest(base, address & ~15u);
  for (int i = 0; i < 4; ++i) StoreF(p + 4 * i, v.f[i]);
}

inline uint32_t LoadU16(uint8_t* base, uint32_t address) {
  const uint8_t* p = Guest(base, address);
  return (uint32_t(p[0]) << 8) | p[1];
}

inline float Max(float a, float b) { return a > b ? a : b; }
inline float Min(float a, float b) { return a < b ? a : b; }

constexpr uint32_t kLoInit = 0x89B966D0;   // v62 start (min accumulator)
constexpr uint32_t kHiInit = 0x89B96730;   // v63 start (max accumulator), also the "empty" test
constexpr uint32_t kMargin = 0x89B96690;   // widening when the node has items
constexpr uint32_t kPermute = 0x88F00DE0;  // vperm control of the +16 vector

void Refit(uint8_t* base, uint32_t obj, uint32_t index) {
  const uint32_t idx = index & 0xFFFFu;
  const uint32_t nodes = LoadU32(Guest(base, obj + 0x4DC44));
  const uint32_t masks = LoadU32(Guest(base, obj + 0x4DC58));
  const uint32_t node = nodes + idx * 96;
  const uint32_t my_mask = masks + idx * 4;
  auto u32 = [base](uint32_t a) { return LoadU32(Guest(base, a)); };
  auto put = [base](uint32_t a, uint32_t v) { StoreU32(Guest(base, a), v); };

  uint32_t item = int32_t(u32(node + 68)) > 0 ? u32(node + 72) + (LoadU16(base, node + 76) << 3) : 0;
  put(my_mask, 0);
  put(node + 84, 0);
  float radius[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  V lo = LoadV(base, kLoInit), hi = LoadV(base, kHiInit);
  // loc_89605CB8: the node's items.
  while (item != 0) {
    const uint32_t slot = ((item - obj) >> 3) & 0xFFFFu;
    const uint32_t bits = u32(item) | u32(node + 84);
    const V it = LoadV(base, obj + ((slot + 4976) << 4));
    put(node + 84, bits);
    const uint32_t next = LoadU16(base, item + 4);
    const float w1 = it.f[1], w3 = it.f[3];
    const float sum = w1 + w3, diff = w1 - w3;
    for (int l = 0; l < 4; ++l) {
      radius[l] = Max(w3, radius[l]);
      hi.f[l] = Max(hi.f[l], sum);
      lo.f[l] = Min(lo.f[l], diff);
    }
    if (next == 0xFFFFu) break;
    item = (next << 3) + u32(node + 72);
  }
  // loc_89605D20
  V n32 = LoadV(base, node + 32);
  n32.f[0] = radius[0];
  StoreV(base, node + 32, n32);
  if (int32_t(u32(node + 68)) > 0 && u32(node + 72) + (LoadU16(base, node + 76) << 3) != 0) {
    const V margin = LoadV(base, kMargin);
    for (int l = 0; l < 4; ++l) {
      hi.f[l] = hi.f[l] + margin.f[l];
      lo.f[l] = lo.f[l] - margin.f[l];
    }
  }
  // loc_89605D68
  V n48 = LoadV(base, node + 48);
  n48.f[1] = hi.f[1];
  n48.f[0] = lo.f[0];
  StoreV(base, node + 48, n48);
  put(my_mask, u32(node + 84));
  const uint32_t first_child = LoadU16(base, node + 66);
  if (first_child != 0xFFFFu) {
    const uint32_t masks2 = u32(obj + 0x4DC58);
    const uint32_t nodes2 = u32(obj + 0x4DC44);
    for (uint32_t k = 0; k < 4; ++k) {
      const uint32_t child = nodes2 + first_child * 96 + k * 96;
      if (u32(child + 80) & 1) Refit(base, obj, (first_child + k) & 0xFFFFu);
      // loc_89605DEC
      V a = LoadV(base, node + 32);
      a.f[0] = Max(LoadV(base, child + 32).f[0], a.f[0]);
      StoreV(base, node + 32, a);
      V m = LoadV(base, node + 48);
      m.f[0] = Min(m.f[0], LoadV(base, child + 48).f[0]);
      StoreV(base, node + 48, m);
      m.f[1] = Max(m.f[1], LoadV(base, child + 48).f[1]);
      StoreV(base, node + 48, m);
      put(my_mask, u32(masks2 + 4 * (first_child + k)) | u32(my_mask));
    }
  }
  // loc_89605E6C
  V m = LoadV(base, node + 48);
  const V empty = LoadV(base, kHiInit);
  const float w1 = m.f[1];
  if (w1 == empty.f[0] && w1 == empty.f[1] && w1 == empty.f[2] && w1 == empty.f[3]) {
    // loc_89605ED0
    m.f[2] = 0.0f;
    StoreV(base, node + 48, m);
  } else {
    const float half = float(1) * 0.5f;  // vcsxwfp128 v58, 1(int), 1
    m.f[2] = (w1 - m.f[0]) * half;
    StoreV(base, node + 48, m);
    V n0 = LoadV(base, node);
    n0.f[1] = (m.f[1] + m.f[0]) * half;
    StoreV(base, node, n0);
  }
  // loc_89605EDC
  V c = LoadV(base, node + 32);
  c.f[3] = c.f[1] + c.f[0];
  StoreV(base, node + 32, c);
  // vperm of splat(c.w3) | splat(node48.w2), then word 2 = c.w3; stored at node + 16.
  uint8_t src[32];
  uint32_t a_bits, b_bits;
  const float b = LoadV(base, node + 48).f[2];
  std::memcpy(&a_bits, &c.f[3], 4);
  std::memcpy(&b_bits, &b, 4);
  for (int i = 0; i < 4; ++i) {
    StoreU32(src + 4 * i, a_bits);
    StoreU32(src + 16 + 4 * i, b_bits);
  }
  const uint8_t* control = Guest(base, kPermute);
  uint8_t out[16];
  for (int i = 0; i < 16; ++i) out[i] = src[control[i] & 31];
  StoreU32(out + 8, a_bits);
  std::memcpy(Guest(base, (node + 16) & ~15u), out, 16);
  put(node + 80, u32(node + 80) & ~1u);
}

void Native(PPCContext& ctx, uint8_t* base) { Refit(base, ctx.r3.u32, ctx.r4.u32); }

// Verify: the node, its four children and their mask words (deeper levels are cleaned by the native pass first and
// read by the original as they are).
mw12::hot::GuestRanges Ranges(const PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32, idx = ctx.r4.u32 & 0xFFFFu;
  const uint32_t nodes = LoadU32(Guest(base, obj + 0x4DC44));
  const uint32_t masks = LoadU32(Guest(base, obj + 0x4DC58));
  const uint32_t node = nodes + idx * 96;
  mw12::hot::GuestRanges r{{node, 96}, {masks + idx * 4, 4}};
  const uint32_t first_child = LoadU16(base, node + 66);
  if (first_child != 0xFFFFu) {
    r.push_back({nodes + first_child * 96, 4 * 96});
    r.push_back({masks + first_child * 4, 16});
  }
  return r;
}

}  // namespace

extern "C" void __imp__sub_89605C18(PPCContext& __restrict, uint8_t*);

namespace {

// True when no child of the node is dirty: the call does not recurse, so native and original do the same work (the
// verify timing only counts those; with recursion the native pass cleans the grandchildren the original then skips).
bool Leafish(const PPCContext& ctx, uint8_t* base) {
  const uint32_t obj = ctx.r3.u32, idx = ctx.r4.u32 & 0xFFFFu;
  const uint32_t nodes = LoadU32(Guest(base, obj + 0x4DC44));
  const uint32_t first_child = LoadU16(base, nodes + idx * 96 + 66);
  if (first_child == 0xFFFFu) return true;
  for (uint32_t k = 0; k < 4; ++k) {
    if (LoadU32(Guest(base, nodes + (first_child + k) * 96 + 80)) & 1) return false;
  }
  return true;
}

void VerifyRefit(PPCContext& ctx, uint8_t* base) {
  mw12::hot::Entered(3, "sub_89605C18");
  const bool timed = Leafish(ctx, base);
  const mw12::hot::GuestRanges ranges = Ranges(ctx, base);
  std::vector<std::vector<uint8_t>> before, after_native;
  for (const auto& [address, bytes] : ranges) {
    const uint8_t* p = Guest(base, address);
    before.emplace_back(p, p + bytes);
  }
  PPCContext mine = ctx;
  const uint64_t t0 = mw12::hot::NowNs();
  Native(mine, base);
  const uint64_t t1 = mw12::hot::NowNs();
  for (size_t i = 0; i < ranges.size(); ++i) {  // all results first, then all restores (ranges may overlap)
    const uint8_t* p = Guest(base, ranges[i].first);
    after_native.emplace_back(p, p + ranges[i].second);
  }
  for (size_t i = ranges.size(); i-- > 0;) {
    std::memcpy(Guest(base, ranges[i].first), before[i].data(), before[i].size());
  }
  const uint64_t t2 = mw12::hot::NowNs();
  __imp__sub_89605C18(ctx, base);
  if (timed) mw12::hot::AddTime(3, t1 - t0, mw12::hot::NowNs() - t2);
  mw12::hot::Compare(3, "sub_89605C18", mine, ctx, base, ranges, after_native, 0);
}

}  // namespace

REX_HOOK_RAW(sub_89605C18) {
  if (!mw12::hot::On(3)) {
    __imp__sub_89605C18(ctx, base);
    return;
  }
  if (mw12::hot::Verifying()) {
    VerifyRefit(ctx, base);
    return;
  }
  Native(ctx, base);
}
