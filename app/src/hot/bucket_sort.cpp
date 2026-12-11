// sub_8948EAB8 (hot id 4, 0.7 % of main's samples): sorts a list of 16-bit ids into ten lists of an object by two
// byte tables of types. Ported from the PPC listing (mw12_recomp.170.cpp); the recompiled code keeps its ten list
// cursors and counters on the guest stack (a load and a store with byte swaps per item), here they are registers.
//
// r4 = source: +4 count n, +8 k, +12 u16 ids[n]; the bytes B = r4 + 2 * (k + 6) (B[i] belongs to ids[i]).
// r5 = object: ten (list, count) pairs, the counts zeroed first and set to the number of ids added at the end.
// r7 = optional byte map M (0 = none): an id s with M[s] == 0 is dropped, else M[s] = B[i].
// Type t = T1[s] (s = the id sign-extended): 1, 2, 3, 6 pick a list; 4, 5, > 6 drop; 0 goes on to u = T2[s]:
// 0, 1, 2, 4, 5, 6 pick a list; 3, > 6 drop.
// The original also stores r7 at [r1 + 52] (its parameter save area in the caller's frame): kept. Callers (6) read no
// register after the call; r3 is set as the original leaves it.
#include "hot_common.h"

namespace {

using mw12::hot::Guest;
using mw12::hot::LoadU32;
using mw12::hot::StoreU32;

constexpr uint32_t kTypes1 = 0x89B00EB0;  // T1
constexpr uint32_t kTypes2 = 0x89AFE7D0;  // T2

struct List {
  uint32_t entries;  // offset in the object of entry 0
  uint32_t count;    // offset of its counter
};
// Index: 0..5 = u 0, 1, 2, 4, 5, 6; 6..9 = t 1, 2, 3, 6.
constexpr List kLists[10] = {
    {4, 6604},         // u 0
    {6608, 8248},      // u 1
    {8252, 9492},      // u 2
    {12004, 16356},    // u 4
    {16360, 16488},    // u 5
    {9760, 12000},     // u 6
    {9496, 9756},      // t 1
    {16556, 17440},    // t 2
    {16492, 16524},    // t 3
    {16528, 16552},    // t 6
};
constexpr int kZeroOrder[10] = {0, 1, 2, 6, 5, 3, 4, 8, 9, 7};  // as the original zeroes them (any order works)
// List by t (index t) and by u (index u); -1 = drop.
constexpr int kByT[7] = {-2, 6, 7, 8, -1, -1, 9};
constexpr int kByU[7] = {0, 1, 2, -1, 3, 4, 5};

void BucketSort(PPCContext& ctx, uint8_t* base) {
  const uint32_t src = ctx.r4.u32, obj = ctx.r5.u32, map = ctx.r7.u32;
  StoreU32(Guest(base, ctx.r1.u32 + 52), map);
  const uint32_t n = LoadU32(Guest(base, src + 4));
  const uint32_t bytes = src + 2 * (LoadU32(Guest(base, src + 8)) + 6);
  for (int i : kZeroOrder) StoreU32(Guest(base, obj + kLists[i].count), 0);
  uint32_t added[10] = {};
  for (uint32_t i = 0; i < n; ++i) {
    const uint8_t* idp = Guest(base, src + 12 + 2 * i);
    const uint16_t id = uint16_t((idp[0] << 8) | idp[1]);
    const int32_t s = int16_t(id);
    if (map) {
      uint8_t* m = Guest(base, map + uint32_t(s));
      if (*m == 0) continue;
      *m = *Guest(base, bytes + i);
    }
    const uint8_t t = *Guest(base, kTypes1 + uint32_t(s));
    if (t > 6) continue;
    int list = kByT[t];
    if (list == -2) {
      const uint8_t u = *Guest(base, kTypes2 + uint32_t(s));
      if (u > 6) continue;
      list = kByU[u];
    }
    if (list < 0) continue;
    const uint32_t k = added[list]++;
    uint8_t* out = Guest(base, obj + kLists[list].entries + 2 * k);
    out[0] = uint8_t(id >> 8);
    out[1] = uint8_t(id);
  }
  uint32_t last = 0;
  // The original's final order of read-add-store (the last one, t 2's counter, is left in r3).
  constexpr int kAddOrder[10] = {0, 1, 2, 6, 8, 9, 7, 5, 3, 4};
  for (int i : kAddOrder) {
    uint8_t* c = Guest(base, obj + kLists[i].count);
    const uint32_t v = LoadU32(c) + added[i];
    StoreU32(c, v);
    if (i == 7) last = v;
  }
  ctx.r3.u64 = last;
}

mw12::hot::GuestRanges Ranges(const PPCContext& ctx) {
  mw12::hot::GuestRanges r{{ctx.r5.u32 + 4, 17440}, {ctx.r1.u32 + 52, 4}};
  if (ctx.r7.u32 >= 32768u) r.push_back({ctx.r7.u32 - 32768u, 65536});
  return r;
}

}  // namespace

MW12_HOT_REWRITE(4, sub_8948EAB8, BucketSort, Ranges(ctx), 0)
