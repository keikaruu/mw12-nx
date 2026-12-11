// Runtime side of the generated streamer-state hooks (see tools/gen_state_hooks.py).
// Logs the first hit of every state and, every 3 s, how often each state ran.

#include <chrono>
#include "keep_thread.h"
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

#include <rex/logging.h>

#ifdef MW12_BLOCK_COUNT
#ifndef MW12_FN_COUNTING
#error "MW12_BLOCK_COUNT needs MW12_FN_COUNTING (the window thread and the entry cross-check live there)"
#endif
#include <new>
#include <thread>
#include <vector>

#include "block_count.h"

// Runtime of the block counters of block_count.h (experiment, see tools/block_instrument.py).
namespace mw12bc {
std::atomic<int> g_epoch{kBanks - 1};  // idle bank until the first window starts
namespace {
std::atomic<ThreadRec*> g_threads{nullptr};
}  // namespace

ThreadRec* Slow() {
  auto* r = new ThreadRec();
  for (int b = 0; b < kBanks; ++b) {
    r->bank[b] = new std::atomic<uint64_t>[kMw12BcSlots]();  // value-initialised: zero
    r->inflight[b].store(0, std::memory_order_relaxed);
  }
  r->next = g_threads.load(std::memory_order_relaxed);
  while (!g_threads.compare_exchange_weak(r->next, r, std::memory_order_release, std::memory_order_relaxed)) {
  }
  return r;
}

// After g_epoch was moved away from `old`: wait until no thread is inside a call that started in `old`.
// `residual` = calls still inside when the timeout ended (0 when drained).
bool Drain(int old, int timeout_ms, int64_t* residual) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    int64_t in = 0;
    for (auto* r = g_threads.load(std::memory_order_acquire); r; r = r->next)
      in += r->inflight[old].load(std::memory_order_seq_cst);
    *residual = in;
    if (in == 0) return true;
    if (std::chrono::steady_clock::now() > end) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

std::vector<uint64_t> SumBank(int bank) {
  std::vector<uint64_t> s(kMw12BcSlots, 0);
  for (auto* r = g_threads.load(std::memory_order_acquire); r; r = r->next)
    for (int i = 0; i < kMw12BcSlots; ++i) s[i] += r->bank[bank][i].load(std::memory_order_relaxed);
  return s;
}
}  // namespace mw12bc
#endif

#ifdef MW12_FN_COUNTING
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
std::atomic<Mw12FnCounter*> g_head{nullptr};

using Snapshot = std::unordered_map<const Mw12FnCounter*, uint64_t>;
Snapshot Snap() {
  Snapshot s;
  for (auto* c = g_head.load(); c; c = c->next) s[c] = c->n.load(std::memory_order_relaxed);
  return s;
}

// MW12_FN_COUNTS="<file>,a1,a2,b1,b2": seconds after DLL load. Writes, per function, the call
// counts inside window A [a1,a2] and window B [b1,b2].
// MW12_FN_COUNTS_GO="<file>": wait until that file exists (the user positions the game first, then creates
// it), delete it, and count the windows relative to that moment instead of DLL load.
void CountThread(std::string path, int a1, int a2, int b1, int b2) {
  if (const char* go = std::getenv("MW12_FN_COUNTS_GO"); go && *go) {
    while (!std::filesystem::exists(go)) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::error_code ec;
    std::filesystem::remove(go, ec);
  }
  const auto t0 = std::chrono::steady_clock::now();
#ifdef MW12_BLOCK_COUNT
  // Window boundaries of the block counters: switch the bank, take the FN snapshot at once (its skew to the switch
  // is recorded), then drain the old bank and read it. a2 == b1 (contiguous windows) is the supported layout.
  struct BcWin {
    std::vector<uint64_t> sum;
    bool drained = false;
    int64_t residual = -1, flip_to_fnsnap_us = 0, drain_us = 0;
  } bcA, bcB;
  auto ns = [] { return std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now().time_since_epoch()).count(); };
  auto at = [&](int s, int new_bank, int old_bank, BcWin* out) {
    std::this_thread::sleep_until(t0 + std::chrono::seconds(s));
    const int64_t t_flip = ns();
    mw12bc::g_epoch.store(new_bank, std::memory_order_seq_cst);
    Snapshot snap = Snap();
    const int64_t t_fn = ns();
    if (out) {
      out->flip_to_fnsnap_us = t_fn - t_flip;
      out->drained = mw12bc::Drain(old_bank, 3000, &out->residual);
      out->drain_us = ns() - t_fn;
      out->sum = mw12bc::SumBank(old_bank);
    }
    return snap;
  };
  Snapshot sa1 = at(a1, 0, 2, nullptr);
  Snapshot sa2 = at(a2, b1 == a2 ? 1 : 2, 0, &bcA);
  Snapshot sb1 = (b1 == a2) ? sa2 : at(b1, 1, 2, nullptr);  // same boundary as the end of A: exact
  Snapshot sb2 = at(b2, 2, 1, &bcB);
  if (FILE* f = std::fopen((path + ".blocks.txt").c_str(), "w")) {
    std::fprintf(f, "# meta slots=%d a=[%d,%d] b=[%d,%d]\n", mw12bc::kMw12BcSlots, a1, a2, b1, b2);
    std::fprintf(f, "# winA drained=%d residual=%lld flip_to_fnsnap_us=%lld drain_us=%lld\n", int(bcA.drained),
                 (long long)bcA.residual, (long long)bcA.flip_to_fnsnap_us, (long long)bcA.drain_us);
    std::fprintf(f, "# winB drained=%d residual=%lld flip_to_fnsnap_us=%lld drain_us=%lld\n", int(bcB.drained),
                 (long long)bcB.residual, (long long)bcB.flip_to_fnsnap_us, (long long)bcB.drain_us);
    std::fprintf(f, "# slot countA countB\n");
    for (int i = 0; i < mw12bc::kMw12BcSlots; ++i)
      std::fprintf(f, "%d %llu %llu\n", i, (unsigned long long)bcA.sum[i], (unsigned long long)bcB.sum[i]);
    std::fclose(f);
  }
#else
  auto at = [&](int s) { std::this_thread::sleep_until(t0 + std::chrono::seconds(s)); return Snap(); };
  Snapshot sa1 = at(a1), sa2 = at(a2), sb1 = at(b1), sb2 = at(b2);
#endif
  struct Row { const char* name; uint64_t a, b; };
  std::vector<Row> rows;
  for (auto& [c, v] : sb2) {
    auto get = [&](Snapshot& s) { auto it = s.find(c); return it == s.end() ? 0ull : it->second; };
    const uint64_t a = get(sa2) - get(sa1), b = v - get(sb1);
    if (a || b) rows.push_back({c->name, a, b});
  }
  std::sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) { return x.b > y.b; });
  if (FILE* f = std::fopen(path.c_str(), "w")) {
    std::fprintf(f, "# windowA=[%d,%d]s windowB=[%d,%d]s\n# countA countB function\n", a1, a2, b1,
                 b2);
    for (auto& r : rows) std::fprintf(f, "%llu %llu %s\n", (unsigned long long)r.a,
                                      (unsigned long long)r.b, r.name);
    std::fclose(f);
  }
}

struct CountStarter {
  CountStarter() {
    const char* spec = std::getenv("MW12_FN_COUNTS");
    if (!spec || !*spec) return;
    std::string s(spec);
    auto c = s.find(',');
    if (c == std::string::npos) return;
    int a1 = 30, a2 = 40, b1 = 70, b2 = 80;
    std::sscanf(s.c_str() + c + 1, "%d,%d,%d,%d", &a1, &a2, &b1, &b2);
    mw12::KeepThread(std::thread(CountThread, s.substr(0, c), a1, a2, b1, b2));
  }
} g_count_starter;
}  // namespace

Mw12FnCounter::Mw12FnCounter(const char* nm) : name(nm) {
  next = g_head.load();
  while (!g_head.compare_exchange_weak(next, this)) {
  }
}
#endif

void Mw12StateHit(unsigned site, const char* label) {
  static std::mutex m;
  static std::map<unsigned, uint64_t> interval, total;
  static std::map<unsigned, const char*> names;
  static auto last = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(m);
  names[site] = label;
  if (total[site]++ == 0) {
    REXLOG_INFO("[state] first hit {:08X} {}", site, label);
  }
  ++interval[site];
  const auto now = std::chrono::steady_clock::now();
  if (now - last >= std::chrono::seconds(3)) {
    std::string s;
    for (auto& [k, v] : interval) {
      if (v) s += std::string(names[k]) + " x" + std::to_string(v) + "; ";
    }
    REXLOG_INFO("[state] last 3s: {}", s);
    interval.clear();
    last = now;
  }
}
