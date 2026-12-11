// Hot guest functions rewritten natively (branch exp/hot-rewrites, docs/hot-rewrites.md).
//
// Each rewrite is a REX_HOOK_RAW override of one recompiled function, with an id (0..127) of its own. Switches:
// - build: CMake option MW12_HOT_REWRITES (OFF = none of app/src/hot/ is built);
// - live (mw12.toml or remote.py cvar): mw12_hot (default false) = true turns them on; mw12_hot_off / mw12_hot_off2
//   are bit masks of ids 0..63 / 64..127 that run the original (bisecting a glitch without a rebuild);
// - MW12_HOT_VERIFY=1 (env, PC autotest): every call runs the native version on a copy of the context, restores the
//   guest memory ranges the rewrite declares, runs the original, and counts differences (log lines "[hot]").
//
// Contract of a rewrite: the guest-visible results equal the original's - the return registers, every guest memory
// byte outside the dead stack area below r1, and the integer volatile registers r4..r12 where the rewrite file says
// so. Vector and float volatile registers are not reproduced unless the file says so; a rewrite is only written for
// a function whose callers (checked in the generated code) read nothing but its return registers.
#pragma once

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/ppc.h>

REXCVAR_DECLARE(bool, mw12_hot);
REXCVAR_DECLARE(uint64_t, mw12_hot_off);
REXCVAR_DECLARE(uint64_t, mw12_hot_off2);

namespace mw12::hot {

// Host address of a guest address, as the recompiled code computes it (REX_RAW_ADDR): on Windows and macOS arm64 the
// 0xE0000000 physical range sits 4 KB further in the host mapping.
inline uint8_t* Guest(uint8_t* base, uint32_t address) {
#if defined(_WIN32) || (defined(__APPLE__) && defined(__aarch64__))
  return base + address + (address >= 0xE0000000u ? 0x1000u : 0u);
#else
  return base + address;
#endif
}

inline uint32_t LoadU32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return __builtin_bswap32(v);
}

inline void StoreU32(uint8_t* p, uint32_t v) {
  v = __builtin_bswap32(v);
  std::memcpy(p, &v, 4);
}

// A guest range [address, address + bytes) as one host span (inside 4 GB, not across the 0xE0000000 mapping step).
inline bool OneSpan(uint32_t address, uint64_t bytes) {
  const uint64_t end = uint64_t(address) + bytes;
  return end <= 0x100000000ull && (address >= 0xE0000000u || end <= 0xE0000000ull);
}

// Byte copy without the compiler's memcpy idiom (newlib's memcpy uses DC ZVA and pairs on pages the SDK may be
// watching; plain 16-byte accesses are what the recompiled code does). Forward; callers exclude overlaps.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-loop-distribute-patterns")))
#endif
inline void CopyForward(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
  uint64_t i = 0;
  for (; i + 16 <= bytes; i += 16) {
    uint8_t v[16];
    __builtin_memcpy(v, src + i, 16);
    __builtin_memcpy(dst + i, v, 16);
  }
  for (; i < bytes; ++i) dst[i] = src[i];
}

// True when rewrite `id` runs natively.
inline bool On(int id) {
  if (!REXCVAR_GET(mw12_hot)) return false;
  const uint64_t mask = id < 64 ? REXCVAR_GET(mw12_hot_off) : REXCVAR_GET(mw12_hot_off2);
  return ((mask >> (id & 63)) & 1) == 0;
}

bool Verifying();

// Verify mode: count a call of rewrite `id` (compared or not) and print the 10-second summary.
void Entered(int id, const char* name);
// Verify mode: time of one native and one original run of `id` (the summary prints their ratio). The native one runs
// first on cold caches, so the ratio leans toward the original.
uint64_t NowNs();
void AddTime(int id, uint64_t native_ns, uint64_t original_ns);

using GuestRanges = std::vector<std::pair<uint32_t, uint32_t>>;  // guest address, bytes
using GuestFunc = void(PPCContext& __restrict, uint8_t*);

// Verify mode: `native` on a copy of the context, then the original on the real one (the guest keeps the original's
// results). `ranges` are the guest memory the function may write outside the dead stack area; `volatile_mask` the
// integer registers r0..r31 (bit n = rn) the rewrite reproduces besides r3.
void VerifyCall(int id, const char* name, PPCContext& ctx, uint8_t* base, void (*native)(PPCContext&, uint8_t*),
                GuestFunc* original, const GuestRanges& ranges, uint32_t volatile_mask);

// The comparison and the "[hot]" report of VerifyCall, for rewrites with a verify of their own: `mine` = context
// after the native version, `ctx` = after the original, `after_native` = the bytes of `ranges` the native one left.
void Compare(int id, const char* name, const PPCContext& mine, const PPCContext& ctx, uint8_t* base,
             const GuestRanges& ranges, const std::vector<std::vector<uint8_t>>& after_native,
             uint32_t volatile_mask);

}  // namespace mw12::hot

// One rewrite: id, guest function, native body `Native(PPCContext&, uint8_t*)`, the guest ranges it may write (an
// expression over ctx/base), the integer registers it reproduces.
#define MW12_HOT_REWRITE(id, func, Native, ranges_expr, volatile_mask)                                      \
  extern "C" void __imp__##func(PPCContext& __restrict, uint8_t*);                                         \
  REX_HOOK_RAW(func) {                                                                                     \
    if (!::mw12::hot::On(id)) {                                                                            \
      __imp__##func(ctx, base);                                                                            \
      return;                                                                                              \
    }                                                                                                      \
    if (::mw12::hot::Verifying()) {                                                                        \
      ::mw12::hot::Entered(id, #func);                                                                     \
      ::mw12::hot::VerifyCall(id, #func, ctx, base, &Native, &__imp__##func, (ranges_expr), volatile_mask); \
      return;                                                                                              \
    }                                                                                                      \
    Native(ctx, base);                                                                                     \
  }
