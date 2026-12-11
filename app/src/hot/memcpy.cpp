// The game's memcpy family (its CRT), native for non-overlapping copies.
//
// sub_899AC840 (hot id 1, 0.5 % of main's samples, 1833 call sites): the small copy helper - head bytes to an
// 8-byte boundary, 8-byte words, tail bytes, plus word paths for misaligned sources; 290 PPC instructions, returns r3 =
// dst (reloaded from the stack). sub_896497A8 (hot id 2): memcpy(dst, src, n) - under 256 bytes the helper above,
// else a head to a 128-byte destination boundary with the helper, the 128-byte blocks with sub_8964D390 (aligned
// source, already native in hawaii_overrides.cpp) or sub_8964D6B4 (unaligned source, lvsl/vperm, 0.4 % of main), and
// the tail with the helper; returns r3 = dst.
//
// For non-overlapping ranges both write exactly dst[0, n) = src[0, n) (forward copies; the guest code reads up to
// one aligned quadword past the source, which changes nothing). Overlapping ranges run the original, whose result
// depends on its chunk order. Callers are compiler-emitted memcpy calls: r3 is the only register they may read
// (the PPC ABI's volatile registers r4..r12 are not reproduced; nothing reads them after a CRT call).
#include "hot_common.h"

#include <atomic>

#include <rex/logging.h>

namespace {

using mw12::hot::CopyForward;
using mw12::hot::Guest;
using mw12::hot::OneSpan;

bool Disjoint(uint32_t dst, uint32_t src, uint32_t n) {
  return uint64_t(dst) + n <= src || uint64_t(src) + n <= dst;
}

bool NativeCopy(PPCContext& ctx, uint8_t* base) {
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, n = ctx.r5.u32;
  if (!OneSpan(dst, n) || !OneSpan(src, n) || !Disjoint(dst, src, n)) return false;
  if (n) CopyForward(Guest(base, dst), Guest(base, src), n);
  // r3 stays as it came in, all 64 bits (both originals return the incoming r3: reloaded from the stack / kept in r27).
  return true;
}

// Verify mode: like VerifyCall, but a copy whose source changes between the two runs (another thread or the GPU
// writing it) is counted apart instead of compared, and a differing copy is checked against the source itself.
void VerifyCopy(int id, const char* name, PPCContext& ctx, uint8_t* base, void (*native)(PPCContext&, uint8_t*),
                mw12::hot::GuestFunc* original) {
  mw12::hot::Entered(id, name);
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, n = ctx.r5.u32;
  if (!n || !OneSpan(dst, n) || !OneSpan(src, n) || !Disjoint(dst, src, n)) {
    original(ctx, base);
    return;
  }
  uint8_t* d = Guest(base, dst);
  const uint8_t* s = Guest(base, src);
  const std::vector<uint8_t> src_before(s, s + n), dst_before(d, d + n);
  PPCContext mine = ctx;
  std::vector<std::vector<uint8_t>> mine_dst;
  // Alternating order (the first run pays the cold destination). Either way the guest ends with one version's bytes
  // and the comparison below is symmetric: `mine_dst` holds the first run's bytes, memory the second's.
  static thread_local uint32_t parity = 0;
  if (++parity & 1) {
    const uint64_t t0 = mw12::hot::NowNs();
    original(ctx, base);
    const uint64_t t1 = mw12::hot::NowNs();
    mine_dst.emplace_back(d, d + n);
    std::memcpy(d, dst_before.data(), n);
    const uint64_t t2 = mw12::hot::NowNs();
    native(mine, base);
    mw12::hot::AddTime(id, mw12::hot::NowNs() - t2, t1 - t0);
  } else {
    const uint64_t t0 = mw12::hot::NowNs();
    native(mine, base);
    const uint64_t t1 = mw12::hot::NowNs();
    mine_dst.emplace_back(d, d + n);
    std::memcpy(d, dst_before.data(), n);
    const uint64_t t2 = mw12::hot::NowNs();
    original(ctx, base);
    mw12::hot::AddTime(id, t1 - t0, mw12::hot::NowNs() - t2);
  }
  static std::atomic<uint64_t> changed{0};
  if (std::memcmp(s, src_before.data(), n) != 0) {
    const uint64_t c = ++changed;
    if (c % 100 == 1) REXLOG_INFO("[hot] {} (id {}): {} copies skipped, source changed during the check", name, id, c);
    return;
  }
  if (std::memcmp(mine_dst[0].data(), src_before.data(), n) != 0 || std::memcmp(d, src_before.data(), n) != 0) {
    REXLOG_WARN("[hot] {} (id {}) {:08X} <- {:08X} +{}: first run {} the source, second run {} the source", name, id, dst,
                src, n, std::memcmp(mine_dst[0].data(), src_before.data(), n) ? "differs from" : "equals",
                std::memcmp(d, src_before.data(), n) ? "differs from" : "equals");
  }
  mw12::hot::Compare(id, name, mine, ctx, base, {{dst, n}}, mine_dst, 0);
}

}  // namespace

#define MW12_HOT_COPY(id, func)                                                                        \
  extern "C" void __imp__##func(PPCContext& __restrict, uint8_t*);                                       \
  namespace {                                                                                            \
  void Native_##func(PPCContext& ctx, uint8_t* base) {                                                   \
    if (!NativeCopy(ctx, base)) __imp__##func(ctx, base);                                                \
  }                                                                                                      \
  }                                                                                                      \
  REX_HOOK_RAW(func) {                                                                                   \
    if (!::mw12::hot::On(id)) {                                                                          \
      __imp__##func(ctx, base);                                                                          \
      return;                                                                                            \
    }                                                                                                    \
    if (::mw12::hot::Verifying()) {                                                                      \
      VerifyCopy(id, #func, ctx, base, &Native_##func, &__imp__##func);                                  \
      return;                                                                                            \
    }                                                                                                    \
    Native_##func(ctx, base);                                                                            \
  }

MW12_HOT_COPY(1, sub_899AC840)
MW12_HOT_COPY(2, sub_896497A8)
