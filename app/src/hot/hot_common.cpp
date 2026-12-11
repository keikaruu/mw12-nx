// Switches and verify mode of the native rewrites of hot guest functions (hot_common.h).
#include "hot_common.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

#include <rex/logging.h>

REXCVAR_DEFINE_BOOL(mw12_hot, false, "MW12",
                    "Native rewrites of hot guest functions (app/src/hot/); off by default, true turns them on (live)");
REXCVAR_DEFINE_UINT64(mw12_hot_off, 0, "MW12",
                      "Bit mask of hot rewrite ids 0..63 that run the recompiled original instead (live)");
REXCVAR_DEFINE_UINT64(mw12_hot_off2, 0, "MW12",
                      "Bit mask of hot rewrite ids 64..127 that run the recompiled original instead (live)");

namespace mw12::hot {

bool Verifying() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_HOT_VERIFY");
    return v && *v == '1';
  }();
  return on;
}

namespace {

struct Stats {
  std::atomic<uint64_t> entered{0};         // verify-mode calls of the hook, compared or not
  std::atomic<uint64_t> calls{0};           // compared
  std::atomic<uint64_t> result_diffs{0};    // r3 or guest memory
  std::atomic<uint64_t> volatile_diffs{0};  // a reproduced volatile register only
  std::atomic<uint64_t> native_ns{0};       // time of the native runs that were timed
  std::atomic<uint64_t> original_ns{0};     // time of the original runs that were timed
  const char* name = nullptr;
};
std::array<Stats, 128> g_stats;

// Every 10 s: one line per rewrite that ran.
void MaybeSummary() {
  static std::atomic<int64_t> last{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t prev = last.load(std::memory_order_relaxed);
  if (now - prev < 10 || !last.compare_exchange_strong(prev, now)) return;
  for (size_t id = 0; id < g_stats.size(); ++id) {
    const Stats& s = g_stats[id];
    if (!s.entered.load()) continue;
    const double native = double(s.native_ns.load()), original = double(s.original_ns.load());
    REXLOG_INFO("[hot] summary id {} {}: {} calls, {} compared, {} result diffs, {} volatile diffs; time native / "
                "original {:.2f} ({:.0f} / {:.0f} ns a call)",
                id, s.name ? s.name : "?", s.entered.load(), s.calls.load(), s.result_diffs.load(),
                s.volatile_diffs.load(), original > 0 ? native / original : 0.0,
                s.calls.load() ? native / double(s.calls.load()) : 0.0,
                s.calls.load() ? original / double(s.calls.load()) : 0.0);
  }
}

const PPCRegister& Gpr(const PPCContext& c, int n) {
  const PPCRegister* const regs[32] = {&c.r0,  &c.r1,  &c.r2,  &c.r3,  &c.r4,  &c.r5,  &c.r6,  &c.r7,
                                       &c.r8,  &c.r9,  &c.r10, &c.r11, &c.r12, &c.r13, &c.r14, &c.r15,
                                       &c.r16, &c.r17, &c.r18, &c.r19, &c.r20, &c.r21, &c.r22, &c.r23,
                                       &c.r24, &c.r25, &c.r26, &c.r27, &c.r28, &c.r29, &c.r30, &c.r31};
  return *regs[n];
}

}  // namespace

uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

void AddTime(int id, uint64_t native_ns, uint64_t original_ns) {
  Stats& s = g_stats[id & 127];
  s.native_ns += native_ns;
  s.original_ns += original_ns;
}

void Entered(int id, const char* name) {
  Stats& s = g_stats[id & 127];
  s.name = name;
  ++s.entered;
  MaybeSummary();
}

void VerifyCall(int id, const char* name, PPCContext& ctx, uint8_t* base, void (*native)(PPCContext&, uint8_t*),
                GuestFunc* original, const GuestRanges& ranges, uint32_t volatile_mask) {
  // Guest memory before, then the native version's results, then restore and run the original.
  std::vector<std::vector<uint8_t>> before, after_native;
  for (const auto& [address, bytes] : ranges) {
    const uint8_t* p = Guest(base, address);
    before.emplace_back(p, p + bytes);
  }
  PPCContext mine = ctx;
  // A rewrite that writes no guest memory (no ranges) runs in alternating order, so neither version always pays the
  // cold caches; one that writes runs native first (its results are restored before the original runs).
  static thread_local uint32_t parity = 0;
  if (ranges.empty() && (++parity & 1)) {
    const uint64_t t0 = NowNs();
    original(ctx, base);
    const uint64_t t1 = NowNs();
    native(mine, base);
    AddTime(id, NowNs() - t1, t1 - t0);
    Compare(id, name, mine, ctx, base, ranges, after_native, volatile_mask);
    return;
  }
  const uint64_t t0 = NowNs();
  native(mine, base);
  const uint64_t t1 = NowNs();
  // All results first, then all restores: ranges may overlap (a restore must not feed the next range's capture).
  for (size_t i = 0; i < ranges.size(); ++i) {
    const uint8_t* p = Guest(base, ranges[i].first);
    after_native.emplace_back(p, p + ranges[i].second);
  }
  for (size_t i = ranges.size(); i-- > 0;) {
    std::memcpy(Guest(base, ranges[i].first), before[i].data(), before[i].size());
  }
  const uint64_t t2 = NowNs();
  original(ctx, base);
  AddTime(id, t1 - t0, NowNs() - t2);
  Compare(id, name, mine, ctx, base, ranges, after_native, volatile_mask);
}

void Compare(int id, const char* name, const PPCContext& mine, const PPCContext& ctx, uint8_t* base,
             const GuestRanges& ranges, const std::vector<std::vector<uint8_t>>& after_native,
             uint32_t volatile_mask) {
  std::string what;
  bool result_diff = mine.r3.u64 != ctx.r3.u64 || mine.r1.u64 != ctx.r1.u64;
  if (result_diff) {
    what += fmt::format(" r3 native {:X} original {:X}, r1 native {:X} original {:X};", mine.r3.u64, ctx.r3.u64,
                        mine.r1.u64, ctx.r1.u64);
  }
  for (size_t i = 0; i < ranges.size(); ++i) {
    const uint8_t* p = Guest(base, ranges[i].first);
    if (std::memcmp(p, after_native[i].data(), after_native[i].size()) != 0) {
      result_diff = true;
      size_t at = 0;
      while (p[at] == after_native[i][at]) ++at;
      size_t count = 0;
      for (size_t k = at; k < after_native[i].size(); ++k) count += p[k] != after_native[i][k];
      what += fmt::format(" memory {:08X}+{}: first at +{} ({:08X}) native {:02X} original {:02X}, {} bytes differ;",
                          ranges[i].first, ranges[i].second, at, ranges[i].first + uint32_t(at),
                          after_native[i][at], p[at], count);
    }
  }
  bool volatile_diff = false;
  for (int n = 0; n < 32; ++n) {
    if (n != 3 && ((volatile_mask >> n) & 1) && Gpr(mine, n).u64 != Gpr(ctx, n).u64) {
      volatile_diff = true;
      what += fmt::format(" r{} native {:X} original {:X};", n, Gpr(mine, n).u64, Gpr(ctx, n).u64);
    }
  }
  Stats& s = g_stats[id & 127];
  ++s.calls;
  const uint64_t rd = result_diff ? ++s.result_diffs : s.result_diffs.load();
  const uint64_t vd = volatile_diff ? ++s.volatile_diffs : s.volatile_diffs.load();
  if ((result_diff && rd <= 10) || (volatile_diff && vd <= 10)) {
    REXLOG_WARN("[hot] {} (id {}) differs:{}", name, id, what);
  }
}

}  // namespace mw12::hot
