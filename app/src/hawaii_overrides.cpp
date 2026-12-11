// Overrides in hawaii.xex.dll.
// Linked into the DLL target (see CMakeLists.txt). A strong symbol defined here wins over
// the weak generated guest function or over the kernel export imported from rexruntime.

#include <algorithm>
#include <atomic>
#include "keep_thread.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/logging.h>

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/ppc.h>
#include <rex/system/kernel_state.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {
// Real implementation of a kernel import, looked up in rexruntime.dll by its exported name.
PPCFunc* RealImport(const char* name) {
#ifdef _WIN32
  for (const char* mod : {"rexruntime.dll", "rexruntimed.dll", "rexruntimerd.dll"}) {
    if (HMODULE h = GetModuleHandleA(mod)) {
      if (auto* f = reinterpret_cast<PPCFunc*>(GetProcAddress(h, name))) return f;
    }
  }
#endif
  return nullptr;
}
}  // namespace

// ---------------------------------------------------------------------------------------
// Storage device selection. On a console the system broadcasts XN_SYS_STORAGEDEVICESCHANGED
// (0x0B) once the user has picked a device; the SDK only completes the overlapped call.
// Experiment: send the notification shortly after XamShowDeviceSelectorUI.
// ---------------------------------------------------------------------------------------
REX_HOOK_RAW(__imp__XamShowDeviceSelectorUI) {
  static PPCFunc* real = RealImport("__imp__XamShowDeviceSelectorUI");
  real(ctx, base);
  mw12::KeepThread(std::thread([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    rex::system::kernel_state()->BroadcastNotification(0x0000000B, 1);
  }));
}

// ---------------------------------------------------------------------------------------
// Offline mode.
// The SDK answers XNetGetTitleXnAddr with "static IP present", so the game starts EA's
// Blaze online stack and later dereferences an uninitialised allocator. A console without
// a network cable returns XNET_GET_XNADDR_NONE (1) and a zeroed address, and the game then
// stays offline.
// ---------------------------------------------------------------------------------------
REX_HOOK_RAW(__imp__NetDll_XNetGetTitleXnAddr) {
  constexpr uint32_t kXnAddrNone = 0x00000001;  // XNET_GET_XNADDR_NONE
  constexpr uint32_t kXnAddrSize = 36;          // sizeof(XNADDR)
  if (ctx.r4.u32) {
    std::memset(base + ctx.r4.u32, 0, kXnAddrSize);
  }
  ctx.r3.u64 = kXnAddrNone;
}

// ---------------------------------------------------------------------------------------
// No Xbox Live. On a real console the game hangs on the loading screen when it tries to log
// in to EA's (now dead) servers; it only does that for a Live-enabled profile. The SDK's
// profile claims to be "local | online", so:
//  - XamUserGetXUID: an online XUID (mask without the offline bit) -> no such user.
//  - XnpLogonGetStatus: bare SDK stub (leaves r3 = caller, writes nothing) -> zeroed status.
// ---------------------------------------------------------------------------------------
REX_HOOK_RAW(__imp__XamUserGetXUID) {
  static PPCFunc* real = RealImport("__imp__XamUserGetXUID");
  const uint32_t mask = ctx.r4.u32;
  if (!(mask & 1) && (mask & (2 | 4))) {
    if (ctx.r5.u32) std::memset(base + ctx.r5.u32, 0, 8);
    ctx.r3.u64 = 0x80070525;  // X_E_NO_SUCH_USER
    return;
  }
  real(ctx, base);
}

REX_HOOK_RAW(__imp__NetDll_XnpLogonGetStatus) {
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    REXLOG_WARN("[mw12] XnpLogonGetStatus(r4={:08X}, r5={:08X}) -> not logged on", ctx.r4.u32,
                ctx.r5.u32);
  }
  if (ctx.r4.u32) std::memset(base + ctx.r4.u32, 0, 16);
  ctx.r3.u64 = 0;
}

// XNetLogonGetTitleID is a bare SDK stub that leaves r3 untouched; the game feeds the
// result into the Blaze setup. Return the real title id.
REX_HOOK_RAW(__imp__XNetLogonGetTitleID) {
  (void)base;
  ctx.r3.u64 = 0x45410961;
}

#if MW12_DIAGNOSTICS  // ---- diagnostics (cmake -DMW12_DIAGNOSTICS=ON) ----------------------
// ---------------------------------------------------------------------------------------
// Memory arbitrator clients (vtables at 0x88F053A4..0x88F05394). Each client interface has
//   m0: state  (0 = holds no memory, 2 = holds memory)
//   m1: request release
//   m2: release done? (1 = released)
// Diagnostic wrappers: call the original and log result changes.
// ---------------------------------------------------------------------------------------
namespace {
void ArbLog(const char* label, const char* fn, uint32_t result) {
  static std::mutex m;
  static std::unordered_map<std::string, std::pair<uint32_t, uint64_t>> last;
  std::lock_guard<std::mutex> lock(m);
  auto& e = last[fn];
  ++e.second;
  if (e.second == 1 || e.first != result || (e.second & 0xFFF) == 0) {
    REXLOG_INFO("[arb] {:<13} {} -> {} (call #{})", label, fn, result, e.second);
  }
  e.first = result;
}
}  // namespace

#define MW12_TRACE_ARB(fn, label)                              \
  extern "C" void __imp__##fn(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(fn) {                                           \
    __imp__##fn(ctx, base);                                    \
    ArbLog(label, #fn, ctx.r3.u32);                            \
  }

MW12_TRACE_ARB(sub_892B27D8, "AutologImage.0")
MW12_TRACE_ARB(sub_892B27E0, "AutologImage.1")
MW12_TRACE_ARB(sub_892B27E8, "AutologImage.2")
MW12_TRACE_ARB(sub_892B2818, "Graphics.0")
MW12_TRACE_ARB(sub_892B2850, "Graphics.1")
MW12_TRACE_ARB(sub_892B2858, "Graphics.2")
MW12_TRACE_ARB(sub_892B2878, "Movie.0")
MW12_TRACE_ARB(sub_892B28A8, "Movie.1")
MW12_TRACE_ARB(sub_892B28D0, "Movie.2")
MW12_TRACE_ARB(sub_892B2928, "OnlinePolicy.0")
MW12_TRACE_ARB(sub_892B2950, "OnlinePolicy.1")
MW12_TRACE_ARB(sub_892B2970, "OnlinePolicy.2")
MW12_TRACE_ARB(sub_892B29E8, "Store.0")
MW12_TRACE_ARB(sub_892B29F0, "Store.1")
MW12_TRACE_ARB(sub_892B29F8, "Store.2")
MW12_TRACE_ARB(sub_892B2A18, "Screenshot.0")
MW12_TRACE_ARB(sub_892B2A38, "Screenshot.1")
MW12_TRACE_ARB(sub_892B2A48, "Screenshot.2")

// Script-binding natives found by tools/binding_of.py (name -> function registered next to it).
MW12_TRACE_ARB(sub_89285838, "IsProgressionReady")
MW12_TRACE_ARB(sub_8929AB38, "IsProgressionReady?prev")
MW12_TRACE_ARB(sub_89287CB8, "IsLoadingScreenShowing")
MW12_TRACE_ARB(sub_89287D30, "ShouldLoadingScreenBeShowing")
MW12_TRACE_ARB(sub_8946AF40, "IsLoading")
MW12_TRACE_ARB(sub_8946D050, "IsReadyForToS?a")
MW12_TRACE_ARB(sub_89476120, "IsReadyForToS?b")
MW12_TRACE_ARB(sub_894564E0, "ReadyForRequest?a")
MW12_TRACE_ARB(sub_89456580, "ReadyForRequest?b")
MW12_TRACE_ARB(sub_89322F48, "IsInGameIntro?a")
MW12_TRACE_ARB(sub_893257F8, "IsInGameIntro?b")
MW12_TRACE_ARB(sub_893AD668, "PageReady")
MW12_TRACE_ARB(sub_89285D88, "SwitchToGameplayLoadWorld")
MW12_TRACE_ARB(sub_89284A58, "SetIntroLoadComplete")
MW12_TRACE_ARB(sub_8928AF38, "SetNewGameIntroCompleted")
MW12_TRACE_ARB(sub_89293158, "IsIntroRace")
MW12_TRACE_ARB(sub_893230C0, "WorldLoaded")
MW12_TRACE_ARB(sub_89321F68, "HasIntroLoadCompleted")
MW12_TRACE_ARB(sub_8928FA50, "ShowLoadingScreen")
MW12_TRACE_ARB(sub_89287C48, "ClearLoadingScreenLayout")
MW12_TRACE_ARB(sub_89285EC8, "ToggleLoadingScreenOff")
MW12_TRACE_ARB(sub_892849F0, "SetAllowLoadingScreen")
MW12_TRACE_ARB(sub_89285928, "ShouldPlayNewGameIntro")
MW12_TRACE_ARB(sub_89286E08, "IsExitLoadingScreenButtonPressed")
MW12_TRACE_ARB(sub_892A5F50, "SetIntroEventNext")
MW12_TRACE_ARB(sub_893230F0, "InIntro?")
MW12_TRACE_ARB(sub_893259C0, "IntroTime?")
MW12_TRACE_ARB(sub_892DD2A8, "PlayerAsyncRequest424")
MW12_TRACE_ARB(sub_89446688, "caller89446688")
MW12_TRACE_ARB(sub_892E0C78, "caller892E0C78")
MW12_TRACE_ARB(sub_892DFF00, "caller892DFF00")
MW12_TRACE_ARB(sub_892DD340, "PlayerAsyncPoll")
MW12_TRACE_ARB(sub_892AEFC8, "ev.IntroStarted")
MW12_TRACE_ARB(sub_892AF0A8, "ev.RequestGameState")
MW12_TRACE_ARB(sub_892AF110, "ev.GameStateUpdate")
MW12_TRACE_ARB(sub_892AF278, "ev.GameStateUnavailable")
MW12_TRACE_ARB(sub_89281508, "name.IntroStarted")
MW12_TRACE_ARB(sub_89281520, "name.RequestGameState")
MW12_TRACE_ARB(sub_89281538, "name.GameStateUnavailable")
MW12_TRACE_ARB(sub_89281550, "name.GameStateUpdate")
#endif  // MW12_DIAGNOSTICS

// ---------------------------------------------------------------------------------------
// Network module requests (0x8911xxxx). A request task is { u32 id; u32 info; u32 state;
// u32 error; ... } with state 1 = waiting, 2 = answered. sub_8911E660 polls the module's
// answer queue and fills error/info/state from a matching answer. The module's own update is
// stubbed (sub_89121C18), so nothing ever answers. Answer every waiting request with a
// connection error, like a console without network; the game then takes its error paths
// (e.g. login step Connect -> sub_8934AD38 -> online error -> sequence finished).
// ---------------------------------------------------------------------------------------
extern "C" void __imp__sub_8911E660(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8911E660) {
  const uint32_t task = ctx.r3.u32;
  __imp__sub_8911E660(ctx, base);
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  auto wr = [&](uint32_t a, uint32_t v) {
    *reinterpret_cast<uint32_t*>(base + a) = __builtin_bswap32(v);
  };
  {
    static std::mutex m;
    static std::unordered_map<uint64_t, bool> seen;
    std::lock_guard<std::mutex> lock(m);
    const uint64_t key = (uint64_t(task) << 32) | rd(task + 8);
    if (!seen[key]) {
      seen[key] = true;
      REXLOG_INFO("[mw12] poll task@{:08X} id={:08X} info={:08X} state={} err={:08X}", task,
                  rd(task), rd(task + 4), rd(task + 8), rd(task + 12));
    }
  }
  if (rd(task + 8) == 1 && !std::getenv("MW12_REAL_NET")) {
    constexpr uint32_t kConnectionError = 1;
    REXLOG_WARN("[mw12] network request id={:08X} answered with error {} (no network)", rd(task),
                kConnectionError);
    wr(task + 12, kConnectionError);  // error
    wr(task + 4, 0);                  // info
    wr(task + 8, 2);                  // answered
  }
}

// ---------------------------------------------------------------------------------------
// D3D GPU hang check. sub_89663868 waits for a GPU fence; when the fence has not moved for
// longer than the timeout at 0x89ABB63C (timed with the KTHREAD clock at +0x58) it calls
// sub_89672950, which prints "ERR[D3D]: The GPU is hung!" and resets the GPU through its
// registers (ring re-init, soft reset, polling status registers the emulator does not model).
// On the Switch the GPU thread stalls for seconds compiling shaders (NAK) when entering
// gameplay, the check fires and the reset never completes. Returning 0 is the "keep waiting"
// answer: the caller restarts its timer and polls the fence again.
// ---------------------------------------------------------------------------------------
REX_HOOK_RAW(sub_89672950) {
  static std::atomic<uint32_t> reports{0};
  if (reports.fetch_add(1, std::memory_order_relaxed) < 8) {
    REXLOG_WARN("[mw12] D3D GPU hang check fired (GPU slow, not hung): reset skipped, waiting on");
  }
  ctx.r3.u64 = 0;
}

// ---------------------------------------------------------------------------------------
// D3D predicated tiling: bin masks of a recorded command list. sub_8967C158(state, list, flush)
// walks a chain of blocks ([end][entries of 16 bytes: packet pointer, extents as four u16]...,
// then the next block's address at end, 0xC0000000 last) and, for every entry, sets two bits per
// tile its extents touch in the SET_BIN_MASK packet it points to (+8). state = device + 116,
// copied by the 0x80 token of the command list: [?][tile count][tile rects, 16 bytes each, <= 15].
// The console hangs (loading into gameplay, ring idle, Main in the swap fence wait) had one thread
// at 100 % inside its tile loop, which counts down from tile count - 1: a count of 0 runs it 2^32
// times per entry. nir12 checked the count before calling the original and still hung in it (the
// original reads the count again: 0 by then); nir13's copy of the state in a guest scratch buffer
// crashed on an unmapped system heap page. The pass is done here instead, the same way, from a host
// copy of the state read once: a bad count or a chain with no terminator is reported and the pass
// skipped (one list may draw wrong instead of the game hanging), and a state that reads differently
// after the pass is reported too.
// ---------------------------------------------------------------------------------------
extern "C" REX_FUNC(sub_89671A30);
REX_HOOK_RAW(sub_8967C158) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<volatile uint32_t*>(base + a)); };
  auto rd16 = [&](uint32_t a) {
    return uint32_t(__builtin_bswap16(*reinterpret_cast<volatile uint16_t*>(base + a)));
  };
  const uint32_t state = ctx.r3.u32, list = ctx.r4.u32, flush = ctx.r5.u32;
  uint32_t copy[62];
  for (uint32_t i = 0; i < 62; ++i) copy[i] = rd(state + i * 4);
  const uint32_t tiles = copy[1];
  uint32_t blocks = 0, entries = 0;
  bool chain_ok = true;
  for (uint32_t block = list; block != 0xC0000000u; ++blocks) {
    if (blocks >= 65536 || block < 0x40000000u) {
      chain_ok = false;
      break;
    }
    const uint32_t end = rd(block);
    if (end < block + 4 || end - block > 0x100000u) {
      chain_ok = false;
      break;
    }
    entries += (end - block - 4) / 16;
    block = rd(end);
  }
  if (tiles - 1 >= 15 || !chain_ok) {
    static std::atomic<uint32_t> reports{0};
    if (reports.fetch_add(1, std::memory_order_relaxed) < 16) {
      std::string bytes;
      for (uint32_t i = 0; i < 16; ++i) bytes += fmt::format(" {:08X}", copy[i]);
      std::string head;
      for (uint32_t i = 0; i < 24 && list >= 0x40000000u; i += 4) head += fmt::format(" {:08X}", rd(list + i));
      REXLOG_WARN("[mw12] tiling bin masks skipped: state {:08X} tiles {} | chain {} ({} blocks, {} entries) "
                  "list {:08X} flush {} | state:{} | list:{}",
                  state, tiles, chain_ok ? "ok" : "BROKEN", blocks, entries, list, flush, bytes, head);
    }
    return;
  }
  for (uint32_t block = list;;) {
    const uint32_t end = rd(block);
    uint32_t entry = block + 4;
    for (; entry < end; entry += 16) {
      // Extents in units of 8 pixels; a tile rect [x0, y0, x1, y1) in pixels.
      const uint32_t left = rd16(entry + 4) << 3, right = (rd16(entry + 6) + 1) << 3;
      const uint32_t top = rd16(entry + 8) << 3, bottom = (rd16(entry + 10) + 1) << 3;
      uint32_t mask = 0;
      for (int32_t t = int32_t(tiles) - 1; t >= 0; --t) {
        const uint32_t* r = &copy[2 + uint32_t(t) * 4];
        mask <<= 2;
        if (r[0] < right && r[2] > left && r[1] < bottom && r[3] > top) mask |= 3;
      }
      *reinterpret_cast<volatile uint32_t*>(base + rd(entry) + 8) = __builtin_bswap32(mask | 0x80000000u);
    }
    const uint32_t next = rd(entry);
    if (flush) {
      ctx.r3.u64 = block;
      ctx.r4.u64 = end;
      ctx.r5.u64 = 0;
      sub_89671A30(ctx, base);
    }
    if (next == 0xC0000000u) break;
    block = next;
  }
  if (rd(state + 4) != tiles) {
    static std::atomic<uint32_t> changes{0};
    const uint32_t n = changes.fetch_add(1, std::memory_order_relaxed);
    if (n < 16 || (n & 1023) == 0) {
      REXLOG_WARN("[mw12] tiling state {:08X} reads differently after the bin-mask pass (#{}): tiles {} -> {}",
                  state, n + 1, tiles, rd(state + 4));
    }
  }
}

// ---------------------------------------------------------------------------------------
// Job system bitmap scan. The job threads call sub_898D7968(bitmap, count16, count128) over and
// over: it only reads [r3, r3 + r4 * 8 + r5 * 128) (lvx, 16 bytes per step) and returns a value
// computed from it, not an address. That bitmap is GPU output (memexport), so on the Switch its page
// is write-watched, i.e. unmapped, and every lvx faulted and was emulated: ~70,000 faults a second
// in a race, ~16 % of a core per job thread. The range is copied here into a guest scratch buffer
// of the thread (system heap, never watched), reading the memory itself (the shadow on the Switch:
// the same bytes an emulated read returns), and the original runs on the copy.
// ---------------------------------------------------------------------------------------
#if defined(__SWITCH__)
extern "C" void* RexGmShadowFor(uint64_t window_address);
extern "C" uint32_t RexGmGeneration(void);
// The shadow of a window address, cached per thread and page against the SDK's generation (as its exception
// handler does): RexGmShadowFor takes the guest memory lock, which the job threads queued on (~9 % of each).
static const uint8_t* ShadowFor(uint64_t address) {
  struct Entry {
    uint64_t page = ~0ull;
    const uint8_t* shadow = nullptr;
    uint32_t generation = 0;
  };
  static thread_local Entry cache[8];
  const uint64_t page = address >> 12;
  Entry& e = cache[page & 7];
  const uint32_t generation = RexGmGeneration();
  if (e.page != page || e.generation != generation || !e.shadow) {
    const auto* shadow = static_cast<const uint8_t*>(RexGmShadowFor(page << 12));
    if (!shadow) {
      return nullptr;
    }
    e.page = page;
    e.shadow = shadow;
    e.generation = generation;
  }
  return e.shadow + (address & 0xFFF);
}
#endif
extern "C" void __imp__sub_898D7968(PPCContext& __restrict, uint8_t*);
// Host bytes of the guest range [first, first + bytes) readable without faults (the shadow on the Switch), or null.
// Also used by the native scan (hot/job_scan.cpp).
extern "C" const uint8_t* Mw12JobScanSource(uint8_t* base, uint32_t first, uint64_t bytes) {
#if defined(__SWITCH__)
  // The shadow of one 4 MB backing chunk is contiguous; across chunks fall back to the original.
  const uint8_t* shadow_first = ShadowFor(reinterpret_cast<uint64_t>(base + first));
  const uint8_t* shadow_last = ShadowFor(reinterpret_cast<uint64_t>(base + first + bytes - 1));
  if (!shadow_first || shadow_last != shadow_first + (bytes - 1)) {
    return nullptr;
  }
  return shadow_first;
#else
  (void)bytes;
  // As REX_RAW_ADDR on Windows / macOS arm64: the 0xE0000000 view sits 4 KB further.
  return base + first + (first >= 0xE0000000u ? 0x1000u : 0u);
#endif
}
static thread_local uint32_t g_job_scan_scratch = 0;
// The calling thread's scratch copy of the last scanned range (hot/job_scan.cpp verify mode).
extern "C" uint32_t Mw12JobScanScratch() { return g_job_scan_scratch; }
extern "C" void Mw12JobScanCopy(PPCContext& __restrict ctx, uint8_t* base) {
  constexpr uint32_t kScratchSize = 0x10000;
  uint32_t& scratch = g_job_scan_scratch;
  const uint32_t start = ctx.r3.u32;
  const uint64_t length = uint64_t(ctx.r4.u32) * 8 + uint64_t(ctx.r5.u32) * 128;
  const uint32_t first = start & ~uint32_t(15);
  const uint64_t end = (uint64_t(start) + length + 15) & ~uint64_t(15);
  const uint64_t bytes = end - first;
  if (!length || bytes > kScratchSize || end > 0x100000000ull) {
    __imp__sub_898D7968(ctx, base);
    return;
  }
  const uint8_t* source = Mw12JobScanSource(base, first, bytes);
  if (!source) {
    __imp__sub_898D7968(ctx, base);
    return;
  }
  if (!scratch) {
    scratch = REX_KERNEL_MEMORY()->SystemHeapAlloc(kScratchSize, 16);
    if (!scratch) {
      __imp__sub_898D7968(ctx, base);
      return;
    }
  }
  std::memcpy(base + scratch, source, size_t(bytes));
  ctx.r3.u64 = scratch + (start - first);
  __imp__sub_898D7968(ctx, base);
}
#if !defined(MW12_HOT_REWRITES)
// With the hot rewrites built, hot/job_scan.cpp owns this hook and falls back to Mw12JobScanCopy.
REX_HOOK_RAW(sub_898D7968) { Mw12JobScanCopy(ctx, base); }
#endif

// ---------------------------------------------------------------------------------------
// The game's memory copy and fill routines (its CRT, VMX). Recompiled, every lvx128 byte-swaps the
// vector and every store swaps it back, and stvlx128 stores byte by byte: sub_8964D390 is 201 PPC
// instructions and 7,796 host ones. Together ~45 ms of a core per second at stock (console nir20).
// Native here with plain 16-byte loads and stores, only for the cases that match the guest code
// exactly (alignment, lengths); anything else runs the original. The loops are kept out of the
// compiler's memcpy/memset idioms: newlib's versions use DC ZVA and pairs on pages the SDK may be
// watching, plain 16-byte accesses are what the recompiled code did.
// ---------------------------------------------------------------------------------------
#if defined(__GNUC__) && !defined(__clang__)
#define MW12_NO_MEM_IDIOMS __attribute__((optimize("no-tree-loop-distribute-patterns")))
#else
#define MW12_NO_MEM_IDIOMS
#endif
namespace {
MW12_NO_MEM_IDIOMS void Copy16s(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
  for (uint64_t i = 0; i < bytes; i += 16) {
    uint8_t v[16];
    __builtin_memcpy(v, src + i, 16);
    __builtin_memcpy(dst + i, v, 16);
  }
}
// A 128-byte block at a time, all of it loaded before any of it is stored (as the guest's eight lvx then
// eight stores do), so an overlapping copy gives the guest's result.
MW12_NO_MEM_IDIOMS void Copy128s(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
  for (uint64_t i = 0; i < bytes; i += 128) {
    uint8_t block[128];
    Copy16s(block, src + i, 128);
    Copy16s(dst + i, block, 128);
  }
}
MW12_NO_MEM_IDIOMS void Fill(uint8_t* dst, uint8_t value, uint64_t bytes) {
  uint8_t v[16];
  for (int i = 0; i < 16; ++i) v[i] = value;
  uint64_t i = 0;
  for (; i + 16 <= bytes; i += 16) __builtin_memcpy(dst + i, v, 16);
  for (; i < bytes; ++i) dst[i] = value;
}
bool InGuest(uint64_t address, uint64_t bytes) { return address + bytes <= 0x100000000ull; }

}  // namespace

REXCVAR_DEFINE_BOOL(mw12_native_guest, true, "MW12",
                    "Native versions of the game's memcpy, memset and zlib inflate_fast (false: the recompiled "
                    "originals, for A/B runs)");

namespace {
// mw12_native_guest = false runs the recompiled originals instead (A/B on the console with one build).
bool NativeGuest() {
  static const bool on = REXCVAR_GET(mw12_native_guest);
  return on;
}

// MW12_VERIFY_CRT=1 (PC): after the native version, the original runs on a copy of the context over the
// memory the native one wrote; the registers it leaves and the bytes it writes must match (the first
// 20,000 calls of each function; overlapping copies are skipped, the source changed).
bool VerifyCrt() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_VERIFY_CRT");
    return v && *v == '1';
  }();
  return on;
}
void VerifyAgainst(const char* name, std::atomic<uint32_t>& checked, const PPCContext& native_ctx,
                   PPCContext before, uint8_t* base, uint32_t dst, uint64_t bytes,
                   void (*original)(PPCContext& __restrict, uint8_t*), bool all_regs) {
  const uint32_t call = checked.fetch_add(1, std::memory_order_relaxed);
  if (call >= 20000 || bytes > (1u << 22)) {
    return;
  }
  if (call == 999 || call == 19999) {
    REXLOG_INFO("[crt] {}: {} calls checked", name, call + 1);
  }
  std::vector<uint8_t> written(base + dst, base + dst + bytes);
  original(before, base);
  const bool same_memory = std::memcmp(written.data(), base + dst, bytes) == 0;
  // r3 always; r4-r12 only for the leaf copy, which defines them (the others leave scratch values).
  static constexpr PPCRegister PPCContext::*kRegs[] = {&PPCContext::r3, &PPCContext::r4, &PPCContext::r5,
                                                      &PPCContext::r6, &PPCContext::r7, &PPCContext::r8,
                                                      &PPCContext::r9, &PPCContext::r10, &PPCContext::r11,
                                                      &PPCContext::r12};
  bool same_regs = true;
  for (auto reg : kRegs) {
    if ((before.*reg).u32 != (native_ctx.*reg).u32) same_regs = false;
    if (!all_regs) break;
  }
  if (!same_memory || !same_regs) {
    REXLOG_ERROR("[crt] {} differs at dst {:08X} ({} bytes): memory {}, registers {}", name, dst, bytes,
                 same_memory ? "same" : "DIFFERENT", same_regs ? "same" : "DIFFERENT");
  }
}
}  // namespace

// sub_89649678(dst, src, len): whole 128-byte blocks (len rounded down), 16-byte aligned source and
// destination (lvx128 / stvx128 align down); dcbzl first zeroes the 128-byte line holding dst, for any
// len > 0. r3 is kept.
extern "C" void __imp__sub_89649678(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89649678) {
  if (!NativeGuest()) {
    __imp__sub_89649678(ctx, base);
    return;
  }
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, len = ctx.r5.u32;
  const uint64_t bytes = len & ~127u;
  if (((dst | src) & 15) || !InGuest(dst & ~127u, 128) || !InGuest(dst, bytes) || !InGuest(src, bytes)) {
    __imp__sub_89649678(ctx, base);
    return;
  }
  std::optional<PPCContext> before;  // MW12_VERIFY_CRT only: copying the ~2.5 KB context cost more than the call
  if (VerifyCrt()) before.emplace(ctx);
  if (len) {
    Fill(base + (dst & ~127u), 0, 128);
  }
  Copy128s(base + dst, base + src, bytes);
  const uint32_t first = dst & ~127u;
  const uint64_t end = std::max<uint64_t>(uint64_t(dst) + bytes, len ? uint64_t(first) + 128 : uint64_t(dst));
  if (VerifyCrt() && (uint64_t(src) + bytes <= first || src >= end)) {
    static std::atomic<uint32_t> checked{0};
    VerifyAgainst("memcpy128 sub_89649678", checked, ctx, *before, base, first, end - first, __imp__sub_89649678,
                  false);
  }
}

// sub_89649C00(dst, value, len): memset of len bytes with the low byte of r4 (zero lines through dcbzl,
// the rest stvx128 with a stride read from 0x89ABAEEC, which must be 16). r3 is kept.
extern "C" void __imp__sub_89649C00(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89649C00) {
  if (!NativeGuest()) {
    __imp__sub_89649C00(ctx, base);
    return;
  }
  const uint32_t dst = ctx.r3.u32, len = ctx.r5.u32;
  const uint32_t stride = __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + 0x89ABAEECu));
  if (stride != 16 || !InGuest(dst, len)) {
    __imp__sub_89649C00(ctx, base);
    return;
  }
  std::optional<PPCContext> before;
  if (VerifyCrt()) before.emplace(ctx);
  Fill(base + dst, uint8_t(ctx.r4.u32), len);
  if (VerifyCrt()) {
    static std::atomic<uint32_t> checked{0};
    VerifyAgainst("memset sub_89649C00", checked, ctx, *before, base, dst, len, __imp__sub_89649C00, false);
  }
}

// sub_8964D390(dst, src, len): leaf copy of len bytes in 128-byte blocks, both 16-byte aligned; len must be
// a non-zero multiple of 128 (otherwise its unsigned loop runs off: the original is left to it). Returns
// with r3 and r4 advanced by len, r5 = 0 and r6-r10 = 16..80 (its offsets).
extern "C" void __imp__sub_8964D390(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8964D390) {
  if (!NativeGuest()) {
    __imp__sub_8964D390(ctx, base);
    return;
  }
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, len = ctx.r5.u32;
  if (!len || (len & 127) || ((dst | src) & 15) || !InGuest(dst, len) || !InGuest(src, len)) {
    __imp__sub_8964D390(ctx, base);
    return;
  }
  std::optional<PPCContext> before;
  if (VerifyCrt()) before.emplace(ctx);
  Copy128s(base + dst, base + src, len);
  const bool verify = VerifyCrt() && (uint64_t(src) + len <= dst || src >= uint64_t(dst) + len);
  ctx.r3.u64 = uint32_t(dst + len);
  ctx.r4.u64 = uint32_t(src + len);
  ctx.r5.u64 = 0;
  ctx.r6.u64 = 16;
  ctx.r7.u64 = 32;
  ctx.r8.u64 = 48;
  ctx.r9.u64 = 64;
  ctx.r10.u64 = 80;
  // r11 and r12 (96, 112 in the guest) are locals of the generated code: the original leaves them in ctx as
  // they were (MW12_VERIFY_CRT showed it), so this does too.
  if (verify) {
    static std::atomic<uint32_t> checked{0};
    VerifyAgainst("copy sub_8964D390", checked, ctx, *before, base, dst, len, __imp__sub_8964D390, true);
  }
}

// ---------------------------------------------------------------------------------------
// inflate_fast of the game's zlib 1.1.3 ("1.1.3" and its messages at 0x8997B000-0x8997E300), as EA changed
// it: exop flags 0x20 = length / distance, 0x40 = end of block, 0xE0 = "not a direct code"; a zero length is
// an error; the loop runs while 258 bytes of window are free (0xFFFF when the stream's mode, [z->state + 12],
// is 9). The hottest guest function at stock (the jobs inflate the streamed bundles, ~48 ms of a core per
// second, console nir20); ported here instruction block by instruction block from the PPC (the loc_ labels).
// Guest structures: s (inflate_blocks_state) +28 bitk, +32 bitb, +40 window, +44 end, +48 read, +52 write;
// z (z_stream) +0 next_in, +4 avail_in, +8 total_in, +24 msg, +28 state; huft entries 8 bytes (exop, bits,
// pad, base:32); inflate_mask at 0x89AD70F0.
// ---------------------------------------------------------------------------------------
namespace {
inline uint32_t Slw(uint32_t x, uint32_t s) { return (s & 0x20) ? 0 : x << (s & 31); }
inline uint32_t Srw(uint32_t x, uint32_t s) { return (s & 0x20) ? 0 : x >> (s & 31); }

uint32_t InflateFast(uint8_t* base, uint32_t bl, uint32_t bd, uint32_t tl, uint32_t td, uint32_t s, uint32_t z) {
  const auto rd8 = [base](uint32_t a) -> uint32_t { return base[a]; };
  const auto rd32 = [base](uint32_t a) {
    uint32_t v;
    std::memcpy(&v, base + a, 4);
    return __builtin_bswap32(v);
  };
  const auto wr32 = [base](uint32_t a, uint32_t v) {
    v = __builtin_bswap32(v);
    std::memcpy(base + a, &v, 4);
  };
  constexpr uint32_t kMask = 0x89AD70F0;  // inflate_mask[17]
  const auto mask = [&](uint32_t i) { return rd32(kMask + i * 4); };

  const uint32_t read = rd32(s + 48);
  uint32_t q = rd32(s + 52), p = rd32(z + 0), n = rd32(z + 4), b = rd32(s + 32), k = rd32(s + 28);
  uint32_t m = q < read ? read - q - 1 : rd32(s + 44) - q;
  const uint32_t ml = mask(bl), md = mask(bd);
  const uint32_t limit = rd32(rd32(z + 28) + 12) == 9 ? 0xFFFF : 258;
  uint32_t ret = 0, msg = 0;
  const auto grab = [&](uint32_t& bits, uint32_t& count, uint32_t bytes) {
    do {
      bits |= Slw(rd8(p), count);
      --n;
      ++p;
      count += 8;
    } while (--bytes);
  };

  for (;;) {
    // loc_8997D600: GRABBITS(20)
    if (k < 20) {
      grab(b, k, ((19 - k) >> 3) + 1);
    }
    uint32_t t = tl + ((ml & b) << 3);
    uint32_t e = rd8(t);
    if (e == 0) {
      const uint32_t bits = rd8(t + 1);
      b = Srw(b, bits);
      k -= bits;
    } else {
      // loc_8997D65C
      uint32_t bits = rd8(t + 1);
      uint32_t bb = Srw(b, bits), kk = k - bits;
      bool literal = false;
      if (!(e & 0x20)) {
        for (;;) {
          // loc_8997D674
          if (e & 0xE0) {
            // loc_8997D9D4: end of block, or an invalid literal/length code
            b = bb;
            k = kk;
            if (e & 0x40) {
              ret = 1;
            } else {
              ret = 0xFFFFFFFDu;
              msg = 0x89023328;
            }
            goto finish;
          }
          t += ((mask(e) & bb) + rd32(t + 4)) << 3;
          e = rd8(t);
          bits = rd8(t + 1);
          if (e == 0) {
            // loc_8997D8A4
            b = Srw(bb, bits);
            k = kk - bits;
            literal = true;
            break;
          }
          bb = Srw(bb, bits);
          kk -= bits;
          if (e & 0x20) {
            break;
          }
        }
      }
      if (!literal) {
        // loc_8997D6BC: length
        const uint32_t ex = e & 31;
        const uint32_t c = (mask(ex) & bb) + rd32(t + 4);
        if (c == 0) {
          // loc_8997D924
          b = bb;
          k = kk;
          ret = 0xFFFFFFFDu;
          msg = 0x89023328;
          goto finish;
        }
        uint32_t k2 = kk - ex, b2 = Srw(bb, ex);
        if (k2 < 15) {
          grab(b2, k2, ((14 - k2) >> 3) + 1);
        }
        // loc_8997D714: distance
        t = td + ((md & b2) << 3);
        e = rd8(t);
        bits = rd8(t + 1);
        b2 = Srw(b2, bits);
        k2 -= bits;
        while (!(e & 0x20)) {
          // loc_8997D73C
          if (e & 0xE0) {
            // loc_8997D970: invalid distance code
            b = b2;
            k = k2;
            ret = 0xFFFFFFFDu;
            msg = 0x89023310;
            goto finish;
          }
          t += ((mask(e) & b2) + rd32(t + 4)) << 3;
          e = rd8(t);
          bits = rd8(t + 1);
          b2 = Srw(b2, bits);
          k2 -= bits;
        }
        // loc_8997D77C
        const uint32_t ed = e & 31;
        if (k2 < ed) {
          grab(b2, k2, ((ed - k2 - 1) >> 3) + 1);
        }
        // loc_8997D7B8
        const uint32_t d = (mask(ed) & b2) + rd32(t + 4);
        b = Srw(b2, ed);
        k = k2 - ed;
        const uint32_t window = rd32(s + 40);
        m -= c;
        uint32_t r = q - d;
        uint32_t left = c;
        if (r < window) {
          const uint32_t end = rd32(s + 44);
          do {
            r += end - window;
          } while (r < window);
          uint32_t to_end = end - r;
          if (c > to_end) {
            left = c - to_end;
            do {
              base[q++] = base[r++];
            } while (--to_end);
            r = window;
          }
        }
        // loc_8997D844 / loc_8997D874 (and the second half of a wrapped copy): byte by byte, forward
        // (the source may overlap what is being written).
        if (left < 3 && left == c) {
          static std::atomic<bool> warned{false};
          if (!warned.exchange(true)) {
            REXLOG_WARN("[inflate] match of {} bytes (the guest loop would not stop)", left);
          }
        }
        do {
          base[q++] = base[r++];
        } while (--left);
        goto next;
      }
    }
    // loc_8997D8AC: literal
    base[q++] = uint8_t(rd32(t + 4));
    --m;
  next:
    // loc_8997D8BC
    if (m < limit || n < 10) {
      break;
    }
  }
finish : {
  // loc_8997D8CC and the error paths: return the whole bytes still in the bit buffer, store the state.
  const uint32_t consumed = rd32(z + 4) - n;
  const uint32_t c = std::min(k >> 3, consumed);
  k -= c << 3;
  p -= c;
  n += c;
  if (msg) {
    wr32(z + 24, msg);
  }
  wr32(s + 32, b);
  wr32(s + 28, k);
  wr32(z + 4, n);
  const uint32_t total = rd32(z + 8) - rd32(z + 0) + p;
  wr32(z + 0, p);
  wr32(z + 8, total);
  wr32(s + 52, q);
}
  return ret;
}
}  // namespace

extern "C" void __imp__sub_8997D590(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8997D590) {
  if (!NativeGuest()) {
    __imp__sub_8997D590(ctx, base);
    return;
  }
  const uint32_t s = ctx.r7.u32, z = ctx.r8.u32;
  if (!VerifyCrt()) {
    ctx.r3.s64 = int32_t(InflateFast(base, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, s, z));
    return;
  }
  // MW12_VERIFY_CRT=1: the native result is kept aside, the memory put back and the original run; the two
  // must agree (return value, the z_stream and blocks state fields, the window bytes it may write).
  static std::atomic<uint32_t> checked{0};
  const uint32_t call = checked.fetch_add(1, std::memory_order_relaxed);
  if (call >= 20000) {
    ctx.r3.s64 = int32_t(InflateFast(base, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, s, z));
    return;
  }
  if (call == 99 || call == 999 || call == 19999) {
    REXLOG_INFO("[inflate] {} calls checked", call + 1);
  }
  const auto rd32 = [base](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + a)); };
  const uint32_t q = rd32(s + 52), read = rd32(s + 48);
  const uint32_t m = q < read ? read - q - 1 : rd32(s + 44) - q;
  const std::vector<uint8_t> z0(base + z, base + z + 32), s0(base + s, base + s + 64), w0(base + q, base + q + m);
  const PPCContext before = ctx;  // verify path only
  const uint32_t native = InflateFast(base, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r6.u32, s, z);
  const std::vector<uint8_t> z1(base + z, base + z + 32), s1(base + s, base + s + 64), w1(base + q, base + q + m);
  std::memcpy(base + z, z0.data(), 32);
  std::memcpy(base + s, s0.data(), 64);
  std::memcpy(base + q, w0.data(), m);
  ctx = before;
  __imp__sub_8997D590(ctx, base);
  const bool same = ctx.r3.u32 == native && std::memcmp(base + z, z1.data(), 32) == 0 &&
                    std::memcmp(base + s, s1.data(), 64) == 0 && std::memcmp(base + q, w1.data(), m) == 0;
  if (!same) {
    REXLOG_ERROR("[inflate] native differs: return {:08X} vs {:08X}, z {}, s {}, window {}", native, ctx.r3.u32,
                 std::memcmp(base + z, z1.data(), 32) ? "DIFFERENT" : "same",
                 std::memcmp(base + s, s1.data(), 64) ? "DIFFERENT" : "same",
                 std::memcmp(base + q, w1.data(), m) ? "DIFFERENT" : "same");
  }
}

#if MW12_DIAGNOSTICS  // ---- diagnostics ------------------------------------------------
// ---------------------------------------------------------------------------------------
// Loading gate. During the loading screen the game flow polls this every frame: it waits
// until the network module (0x8911xxxx) answers a request (task state [obj+88]: 0 = done,
// 2 = answered -> reset -> done, else pending). The answers are produced by the online
// update we stub below (sub_89121C18), so the request never completes and loading never
// finishes. Report the task as finished - the same outcome as the failure path.
// ---------------------------------------------------------------------------------------
#if 0  // disabled while tracing the real network path
REX_HOOK_RAW(sub_8934ACB8) {
  (void)base;
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    REXLOG_WARN("[mw12] network task wait (sub_8934ACB8) forced to completed");
  }
  ctx.r3.u64 = 1;
}

// The object above is EA's online login sequence (step table at 0x88F261E8: Connect, Login,
// SilentLogin, AcceptTofS, EntitleGame, GetEntitlements, ..., 26 = finished). Its per-frame
// Update (sub_8934AB30) returns 1 when idle (byte [this+144] == 0) or finished. No network
// answers ever arrive here, so end the sequence right away: mark it idle and report done.
REX_HOOK_RAW(sub_8934AB30) {
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    REXLOG_WARN("[mw12] online login sequence (sub_8934AB30) ended (offline)");
  }
  base[ctx.r3.u32 + 144] = 0;
  ctx.r3.u64 = 1;
}
#endif

// Trace: inputs of "should the loading screen be shown" (sub_89307290, object in r3).
extern "C" void __imp__sub_89307290(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89307290) {
  const uint32_t o = ctx.r3.u32;
  __imp__sub_89307290(ctx, base);
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t sub = rd(o + 4);
  const uint32_t f[] = {ctx.r3.u32 & 0xFF, base[o + 9657], base[o + 9655], rd(o + 9232),
                        base[o + 9646], sub ? uint32_t(base[sub + 232]) : 0xEEu, base[o + 9647],
                        rd(o + 9696), rd(o + 9700)};
  static std::mutex m;
  static uint32_t last[9] = {0xFFFFFFFF};
  std::lock_guard<std::mutex> lock(m);
  if (std::memcmp(last, f, sizeof(f)) == 0) return;
  std::memcpy(last, f, sizeof(f));
  REXLOG_INFO("[loadscr] obj={:08X} show={} b9657={} b9655={} w9232={:08X} b9646={} sub232={} "
              "b9647={} mask={:08X}{:08X}",
              o, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]);
}

// Trace: the checks sub_8931D338 makes before setting the "world ready" flag [obj+9647].
// Each callee logs its result (on change) only while called from sub_8931D338.
static thread_local bool g_in_ready_check = false;
static void ReadyLog(const char* name, uint32_t r3_in, uint32_t ret) {
  static std::mutex m;
  static std::unordered_map<std::string, uint64_t> last;
  std::lock_guard<std::mutex> lock(m);
  const uint64_t v = (uint64_t(r3_in) << 32) | ret;
  auto it = last.find(name);
  if (it != last.end() && it->second == v) return;
  last[name] = v;
  REXLOG_INFO("[ready] {} (r3={:08X}) -> {:08X}", name, r3_in, ret);
}
#define MW12_READY_CHECK(fn, label)                              \
  extern "C" void __imp__##fn(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(fn) {                                             \
    const uint32_t in = ctx.r3.u32;                              \
    __imp__##fn(ctx, base);                                      \
    if (g_in_ready_check) ReadyLog(label, in, ctx.r3.u32);       \
  }
extern "C" void __imp__sub_89128078(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89128078) {
  const uint32_t m = ctx.r3.u32;
  __imp__sub_89128078(ctx, base);
  if (!g_in_ready_check) return;
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t idx = rd(m + 32484);
  const uint32_t slot = idx == 0xFFFFFFFF ? 0 : rd(m + (idx + 8068) * 4);
  const uint32_t f156 = idx == 0xFFFFFFFF ? 0 : rd(m + 16 + idx * 1968 + 156);
  ReadyLog("LocalPlayer.idx", m, idx);
  ReadyLog("LocalPlayer.slot", m, slot);
  ReadyLog("LocalPlayer.f156", m, f156);
  ReadyLog("LocalPlayer.ret", m, ctx.r3.u32);
}
MW12_READY_CHECK(sub_892C95D8, "Busy?(must be 0)")
MW12_READY_CHECK(sub_89213520, "Check213520")
MW12_READY_CHECK(sub_89207B58, "Check207B58")
MW12_READY_CHECK(sub_89185840, "Streamer185840")
MW12_READY_CHECK(sub_8918A958, "AreaLoaded18A958")
extern "C" void __imp__sub_8931D338(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8931D338) {
  const uint32_t o = ctx.r3.u32;
  g_in_ready_check = true;
  __imp__sub_8931D338(ctx, base);
  g_in_ready_check = false;
  uint32_t t;
  std::memcpy(&t, base + o + 9800, 4);
  t = __builtin_bswap32(t);
  float timer;
  std::memcpy(&timer, &t, 4);
  ReadyLog("flag9647", o, base[o + 9647]);
  ReadyLog("timer9800(x1000)", o, uint32_t(int32_t(timer * 1000)));
}

// Trace: log every change of the login sequence state seen by Update / IsDone.
extern "C" void __imp__sub_8934AB30(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8934ACB8(PPCContext& __restrict, uint8_t*);
static void LoginTrace(const char* what, uint32_t obj, uint32_t ret, uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  struct Key { uint32_t obj, ret, step, next, active, tstate; const char* what; };
  static std::mutex m;
  static std::unordered_map<uint32_t, Key> last;
  const Key k{obj, ret, rd(obj + 136), rd(obj + 140), base[obj + 144], rd(obj + 88), what};
  std::lock_guard<std::mutex> lock(m);
  auto it = last.find(obj ^ (what[0] << 24));
  if (it != last.end() && it->second.ret == k.ret && it->second.step == k.step &&
      it->second.next == k.next && it->second.active == k.active && it->second.tstate == k.tstate)
    return;
  last[obj ^ (what[0] << 24)] = k;
  REXLOG_INFO("[login] {} obj={:08X} ret={} step={} next={} active={} task_state={} err={:08X}",
              what, obj, ret, k.step, k.next, k.active, k.tstate, rd(obj + 92));
}
REX_HOOK_RAW(sub_8934AB30) {
  const uint32_t obj = ctx.r3.u32;
  __imp__sub_8934AB30(ctx, base);
  LoginTrace("Update", obj, ctx.r3.u32, base);
}
REX_HOOK_RAW(sub_8934ACB8) {
  const uint32_t obj = ctx.r3.u32;
  __imp__sub_8934ACB8(ctx, base);
  LoginTrace("IsDone", obj, ctx.r3.u32, base);
}
#endif  // MW12_DIAGNOSTICS

// ---------------------------------------------------------------------------------------
// Blaze/Autolog. After "Press Start" the game updates EA's online code, which dereferences
// a NULL allocator (obj+0x240) in several handlers (sub_895FD810, sub_895FC230, ...).
// Telling the game that the network is down (above) did not change that path, so the whole
// online manager (called once per item from the main loop) is skipped.
// ---------------------------------------------------------------------------------------
// Experiment: stub only the Blaze update (called by the Autolog manager sub_89123460) so
// the rest of the manager keeps running. Previously the whole manager was stubbed.
// MW12_REAL_NET=1 runs the real update instead (and disables the error injection above).
static bool RealNet() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_REAL_NET");
    return v && *v == '1';
  }();
  return on;
}
extern "C" void __imp__sub_89121C18(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89121C18) {
  if (RealNet()) {
    __imp__sub_89121C18(ctx, base);
    return;
  }
  ctx.r3.u64 = 0;
}

#if MW12_DIAGNOSTICS  // ---- diagnostics ------------------------------------------------
// Trace: failed allocations through the Blaze/online allocator (vtable 0x88F057F8 slot 1):
// heap = [[this+4]+0], then the generic heap allocator sub_897D2E70.
extern "C" void __imp__sub_89599200(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89599200) {
  const uint32_t self = ctx.r3.u32, size = ctx.r4.u32, r5 = ctx.r5.u32, r6 = ctx.r6.u32;
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t heap = rd(rd(self + 4));
  __imp__sub_89599200(ctx, base);
  static std::atomic<int> fails{0};
  if (ctx.r3.u32 == 0 && fails.fetch_add(1) < 20) {
    REXLOG_WARN("[blaze] alloc FAILED this={:08X} heap={:08X} size={} r5={:08X} r6={:08X}", self,
                heap, size, r5, r6);
  }
}

extern "C" void __imp__sub_89815648(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89815648) {
  REXLOG_INFO("[blaze] RegisterAPI hub={:08X} type={} api={:08X}", ctx.r3.u32, ctx.r4.u32,
              ctx.r5.u32);
  __imp__sub_89815648(ctx, base);
}
extern "C" void __imp__sub_89808F58(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89808F58) {
  const uint32_t mem = ctx.r3.u32;
  __imp__sub_89808F58(ctx, base);
  REXLOG_INFO("[blaze] API ctor mem={:08X} -> {:08X}", mem, ctx.r3.u32);
}
#endif  // MW12_DIAGNOSTICS

// Testing aid: MW12_SKIP_CUTSCENES=1 makes the script native IsSkipCutsceneButtonPressed
// (sub_89287DC0) always report "pressed", so the intro and other cutscenes skip themselves.
// The original pushes ([input+424] == 2) as the result: sub_8998D300 / sub_8998D318 set up the
// call frame, sub_8998E018 pushes a bool.
extern "C" void __imp__sub_89287DC0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8998D300(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8998D318(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8998E018(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89287DC0) {
  static const bool skip = [] {
    const char* v = std::getenv("MW12_SKIP_CUTSCENES");
    return v && *v == '1';
  }();
  if (!skip) {
    __imp__sub_89287DC0(ctx, base);
    return;
  }
  const uint64_t frame = ctx.r3.u64;
  __imp__sub_8998D300(ctx, base);
  ctx.r3.u64 = frame;
  ctx.r4.u64 = 0;
  __imp__sub_8998D318(ctx, base);
  ctx.r3.u64 = frame;
  ctx.r4.u64 = 1;
  __imp__sub_8998E018(ctx, base);
  ctx.r3.u64 = 1;
}

#if MW12_DIAGNOSTICS  // ---- diagnostics (to the end of the file) ---------------------------
// Trace: D3D async command buffer calls. sub_896620E0(dev, call) allocates the call's signal
// slot ([call+128]) and emits "wait until slot == -1"; sub_896622D8(dev, call, a, b) writes the
// -1 (only when a or b is non-zero). Logs per call object: the first few setups/signals.
extern "C" void __imp__sub_896620E0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_896622D8(PPCContext& __restrict, uint8_t*);
static void AsyncCallLog(const char* what, uint32_t call, uint32_t a, uint32_t b, uint32_t slot,
                         uint32_t lr) {
  static std::mutex m;
  static std::unordered_map<uint64_t, int> counts;
  std::lock_guard<std::mutex> lock(m);
  int& n = counts[(uint64_t(call) << 8) | uint8_t(what[0] + what[1])];
  if (n++ < 3 || (n & (n - 1)) == 0) {
    REXLOG_INFO("[acall] {} call={:08X} a={:08X} b={:08X} slot={:08X} lr={:08X} (#{})", what, call,
                a, b, slot, lr, n);
  }
}
// Game wrappers: sub_895DA630(wrapper, device) inserts [wrapper+8] into the GPU stream;
// sub_895DA720(wrapper) ends recording of [wrapper+4] and signals [wrapper+8].
extern "C" void __imp__sub_895DA630(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_895DA720(PPCContext& __restrict, uint8_t*);
// GPU hang fix (first gameplay frame). Each view double-buffers its wrapper (A/B per frame).
// The render job (sub_89987E78) reads the view's *current* wrapper when it starts, not the
// one of the frame it was kicked for. Under emulation the job starts ~300 ms late, the main
// thread has already moved on to the next frame (A -> B -> A), and the job records/signals A
// while B was inserted into the GPU stream and never gets signalled: the GPU waits forever.
// Fix: remember inserted, not yet ended wrappers per inserting call site and, when a job
// starts, hand it the oldest pending one. MW12_NO_ASYNC_FIX=1 disables this.
namespace {
std::mutex g_pending_mutex;
std::unordered_map<uint32_t, std::vector<uint32_t>> g_pending;  // insert lr -> wrappers
bool AsyncFixEnabled() {  // MW12_ASYNC_FIX=1 enables the (experimental) workarounds below
  static const bool on = [] {
    const char* v = std::getenv("MW12_ASYNC_FIX");
    return v && *v == '1';
  }();
  return on;
}
}  // namespace
REX_HOOK_RAW(sub_895DA630) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t w = ctx.r3.u32;
  AsyncCallLog("Insert(wrapper)", rd(w + 8), w, rd(w + 4), 0, uint32_t(ctx.lr));
  if (rd(w + 8)) {  // only wrappers that carry an async call need a matching end
    std::lock_guard<std::mutex> lock(g_pending_mutex);
    g_pending[uint32_t(ctx.lr)].push_back(w);
  }
  __imp__sub_895DA630(ctx, base);
}
REX_HOOK_RAW(sub_895DA720) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t w = ctx.r3.u32;
  AsyncCallLog("End(wrapper)", rd(w + 8), w, rd(w + 4), 0, uint32_t(ctx.lr));
  {
    std::lock_guard<std::mutex> lock(g_pending_mutex);
    for (auto& [lr, q] : g_pending) {
      if (auto it = std::find(q.begin(), q.end(), w); it != q.end()) {
        q.erase(it);
        break;
      }
    }
  }
  __imp__sub_895DA720(ctx, base);
}
// sub_894B3658(view, ...) begins a view's frame: when the view uses async calls
// ([view+20244]) it flips the frame index [view+20264] (0/1); the current wrapper is
// [view + (index+5056)*4]. Before the flip, wait until the current frame's wrapper (if it
// was inserted) has been ended by its render job, so the job cannot pick up the next frame's
// wrapper instead. Bounded wait so that a wrong assumption cannot deadlock the game.
extern "C" void __imp__sub_894B3658(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_894B3658) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t view = ctx.r3.u32;
  // Experiment (default): keep the frame index at 0. Only the index-0 render jobs ever run
  // (their job data holds the index-0 wrappers), so single buffering keeps the inserted
  // wrapper and the one the job records/signals the same.
  if (AsyncFixEnabled() && base[view + 20244]) {
    __imp__sub_894B3658(ctx, base);
    if (rd(view + 20264) != 0) {
      static std::atomic<int> logs{0};
      if (logs.fetch_add(1) < 5) REXLOG_INFO("[acall] view {:08X}: frame index pinned to 0", view);
      *reinterpret_cast<uint32_t*>(base + view + 20264) = 0;
    }
    return;
  }
  if (false) {
    const uint32_t w = rd(view + (rd(view + 20264) + 5056) * 4);
    auto pending = [&] {
      std::lock_guard<std::mutex> lock(g_pending_mutex);
      for (auto& [lr, q] : g_pending) {
        if (std::find(q.begin(), q.end(), w) != q.end()) return true;
      }
      return false;
    };
    if (w && pending()) {
      const auto start = std::chrono::steady_clock::now();
      while (pending() && std::chrono::steady_clock::now() - start < std::chrono::seconds(2)) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - start).count();
      static std::atomic<int> logs{0};
      if (pending()) {
        REXLOG_WARN("[acall] view {:08X}: wrapper {:08X} still pending after {} ms", view, w, ms);
      } else if (logs.fetch_add(1) < 20) {
        REXLOG_INFO("[acall] view {:08X}: waited {} ms for wrapper {:08X}", view, ms, w);
      }
    }
  }
  __imp__sub_894B3658(ctx, base);
}

static void FrameEvent(char kind, uint32_t job, uint32_t gen, uint32_t x, uint32_t alive);
static void FrameHistoryDump(uint8_t* base);

// Job system statistics (gameplay crash: the job pool runs out after ~30 s).
//  - free-list pop sub_898D7558(list, link offset) / push sub_898D7538(list, link offset, node)
//  - pool grow sub_898D80E0(pool, count): allocates count nodes via [pool+264] vtable[1]
//  - job creation sub_898D96E0 / sub_898D9718 (counted per call site)
// A thread prints the totals every 5 s.
namespace {
std::mutex g_jobstat_mutex;
std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> g_list_ops;  // list -> pops, pushes
std::unordered_map<uint32_t, uint64_t> g_creators;                       // lr -> count (window)
// Free-list pops made while a job is being created, per (list, creator lr): shows which
// creator takes the nodes of a pool that keeps growing.
std::unordered_map<uint64_t, uint64_t> g_pops_by_creator;
thread_local uint32_t t_creator = 0;
std::unordered_map<uint32_t, int> g_grown_pools;  // pool -> grow count
void JobStatsThreadOnce() {
  static std::once_flag once;
  std::call_once(once, [] {
    mw12::KeepThread(std::thread([] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> lists;
        std::vector<std::pair<uint32_t, uint64_t>> creators;
        {
          std::lock_guard<std::mutex> lock(g_jobstat_mutex);
          lists.assign(g_list_ops.begin(), g_list_ops.end());
          creators.assign(g_creators.begin(), g_creators.end());
          g_creators.clear();
        }
        // Lists whose pops exceed pushes the most (nodes taken and not returned).
        std::sort(lists.begin(), lists.end(), [](const auto& a, const auto& b) {
          return int64_t(a.second.first - a.second.second) > int64_t(b.second.first - b.second.second);
        });
        std::string s;
        for (size_t i = 0; i < lists.size() && i < 8; ++i) {
          s += fmt::format(" {:08X}:pop={},push={},out={}", lists[i].first, lists[i].second.first,
                           lists[i].second.second,
                           int64_t(lists[i].second.first - lists[i].second.second));
        }
        REXLOG_INFO("[jobstat] lists{}", s);
        std::sort(creators.begin(), creators.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        s.clear();
        for (size_t i = 0; i < creators.size() && i < 30; ++i) {
          s += fmt::format(" {:08X}={}", creators[i].first, creators[i].second);
        }
        REXLOG_INFO("[jobstat] creators(5s){}", s);
        // For every pool that grew: which creators popped its nodes (cumulative).
        std::vector<std::pair<uint64_t, uint64_t>> pops;
        std::unordered_map<uint32_t, int> grown;
        {
          std::lock_guard<std::mutex> lock(g_jobstat_mutex);
          pops.assign(g_pops_by_creator.begin(), g_pops_by_creator.end());
          grown = g_grown_pools;
        }
        std::sort(pops.begin(), pops.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (const auto& [pool, n] : grown) {
          s.clear();
          int shown = 0;
          for (const auto& [key, cnt] : pops) {
            if (uint32_t(key >> 32) != pool || shown >= 12) continue;
            s += fmt::format(" {:08X}={}", uint32_t(key), cnt);
            ++shown;
          }
          REXLOG_INFO("[jobstat] pool {:08X} (grew {}x) pops by creator:{}", pool, n, s);
        }
      }
    }));
  });
}
}  // namespace
extern "C" void __imp__sub_898D7558(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898D7538(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898D80E0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898D9718(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D7558) {
  const uint32_t list = ctx.r3.u32;
  __imp__sub_898D7558(ctx, base);
  if (ctx.r3.u32) {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_list_ops[list].first;
    if (t_creator) ++g_pops_by_creator[(uint64_t(list) << 32) | t_creator];
  }
}
REX_HOOK_RAW(sub_898D7538) {
  const uint32_t list = ctx.r3.u32;
  {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_list_ops[list].second;
  }
  __imp__sub_898D7538(ctx, base);
}
REX_HOOK_RAW(sub_898D80E0) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t pool = ctx.r3.u32, count = ctx.r4.u32;
  static std::atomic<int> grows{0};
  const int g = grows.fetch_add(1);
  {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_grown_pools[pool];
  }
  const uint32_t alloc = rd(pool + 264);
  REXLOG_WARN("[jobstat] pool {:08X} grow #{} by {} nodes of {} bytes (+{}), allocator={:08X} "
              "vt={:08X} fn={:08X}",
              pool, g, count, rd(pool + 268), rd(pool + 272), alloc, alloc ? rd(alloc) : 0,
              alloc ? rd(rd(alloc) + 4) : 0);
  __imp__sub_898D80E0(ctx, base);
}
REX_HOOK_RAW(sub_898D9718) {
  JobStatsThreadOnce();
  {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_creators[uint32_t(ctx.lr)];
  }
  const uint32_t prev = t_creator;
  const uint32_t desc = ctx.r5.u32;
  t_creator = uint32_t(ctx.lr);
  __imp__sub_898D9718(ctx, base);
  t_creator = prev;
  const uint32_t out = ctx.r3.u32;
  FrameEvent('c', __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + out + 4)),
             __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + out + 8)), desc, 1);
}

// Other job API entry points that allocate pool nodes (dependencies, waits, notifications):
// attribute their pops to the game call site. Pops outside any of these are attributed to the
// direct caller of the pool allocator sub_898D8650 (marked with bit 1).
#define MW12_JOB_API_SITE(fn)                                    \
  extern "C" void __imp__##fn(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(fn) {                                             \
    const uint32_t prev = t_creator;                             \
    if (!prev) t_creator = uint32_t(ctx.lr) | 1;                 \
    __imp__##fn(ctx, base);                                      \
    t_creator = prev;                                            \
  }
MW12_JOB_API_SITE(sub_898DA088)
MW12_JOB_API_SITE(sub_898DA2A0)
MW12_JOB_API_SITE(sub_898DA350)
MW12_JOB_API_SITE(sub_898DA400)
extern "C" void __imp__sub_898D8650(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D8650) {
  const uint32_t prev = t_creator;
  if (!prev) t_creator = uint32_t(ctx.lr) | 2;
  __imp__sub_898D8650(ctx, base);
  t_creator = prev;
}

// Job execution: sub_898D8AC8(job, ...) runs [job+24] (the job function). Count starts and
// returns per job function in 5 s windows; a function that starts but never returns is stuck.
namespace {
std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> g_job_runs;  // func -> starts, ends
std::once_flag g_job_runs_once;
}  // namespace
extern "C" void __imp__sub_898D8AC8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D8AC8) {
  const uint32_t fn = __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + ctx.r3.u32 + 24));
  std::call_once(g_job_runs_once, [] {
    mw12::KeepThread(std::thread([] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> v;
        {
          std::lock_guard<std::mutex> lock(g_jobstat_mutex);
          v.assign(g_job_runs.begin(), g_job_runs.end());
          g_job_runs.clear();
        }
        std::sort(v.begin(), v.end(),
                  [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        std::string s;
        for (size_t i = 0; i < v.size() && i < 40; ++i) {
          s += fmt::format(" {:08X}={}", v[i].first, v[i].second.first);
          if (v[i].second.second != v[i].second.first) s += fmt::format("(end {})", v[i].second.second);
        }
        REXLOG_INFO("[jobstat] runs(5s){}", s);
      }
    }));
  });
  {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_job_runs[fn].first;
  }
  __imp__sub_898D8AC8(ctx, base);
  std::lock_guard<std::mutex> lock(g_jobstat_mutex);
  ++g_job_runs[fn].second;
}

// Audio chain black box. Each audio update makes the head PreMix job of the new batch wait for
// the tail PostMix of the previous batch: sub_898DA1A8(tail handle, token, 1) at 0x898B5938
// (handle = {?, job, generation}; token from sub_898D78A8 = {0x80000001, 0, job, 0, 0, 0}
// and bumps [job+32]; sub_898D9E70(token) releases it). Remember the last such link; when the
// chain stalls, dump both jobs, and with MW12_AUDIO_KICK=1 release the head's token by hand.
namespace {
struct AudioLink {
  uint32_t tail_h[3];
  uint32_t tail_gen_at_link;
  uint32_t head_job;
  std::chrono::steady_clock::time_point when;
};
std::mutex g_audio_link_mutex;
AudioLink g_audio_link{};
bool g_audio_link_valid = false;
// History of recent links (both call sites), dumped once at the first stall.
struct AudioLinkHist {
  uint32_t lr, tail_job, tail_gen_handle, tail_gen_at_link, head_job;
  std::chrono::steady_clock::time_point when;
};
AudioLinkHist g_link_hist[512];
uint32_t g_link_hist_n = 0;
}  // namespace
extern "C" void __imp__sub_898DA1A8(PPCContext& __restrict, uint8_t*);
static void AudioLinkRecord(PPCContext& ctx, uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t lr = uint32_t(ctx.lr);
  if (lr < 0x898B5900 || lr > 0x898B5960) return;
  const uint32_t h = ctx.r3.u32, t = ctx.r4.u32;
  AudioLink l{};
  for (int i = 0; i < 3; ++i) l.tail_h[i] = rd(h + 4 * i);
  l.tail_gen_at_link = l.tail_h[1] ? rd(l.tail_h[1]) : 0;
  l.head_job = rd(t + 8);
  l.when = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(g_audio_link_mutex);
  g_link_hist[g_link_hist_n++ % 512] = {lr, l.tail_h[1], l.tail_h[2], l.tail_gen_at_link, l.head_job,
                                       l.when};
  if (lr < 0x898B5930) return;  // only the tail link (0x898B5938) is the chain link
  g_audio_link = l;
  g_audio_link_valid = true;
}
static void AudioLinkHistoryDump(uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  std::lock_guard<std::mutex> lock(g_audio_link_mutex);
  const auto now = std::chrono::steady_clock::now();
  const uint32_t n = std::min<uint32_t>(g_link_hist_n, 512);
  REXLOG_WARN("[audio] STALL history ({} links, oldest first): ms_ago lr tail(gen_handle/gen_at_link/"
              "gen_now waits desc fn) -> head(gen waits desc fn)",
              n);
  for (uint32_t i = 0; i < n; ++i) {
    const AudioLinkHist& h = g_link_hist[(g_link_hist_n - n + i) % 512];
    auto st = [&](uint32_t job) {
      if (!job) return std::string("-");
      return fmt::format("{:08X}[gen {:X} waits {} desc {:08X} fn {:08X}]", job, rd(job),
                         rd(job + 32), rd(job + 0x54), rd(job + 24));
    };
    REXLOG_WARN("[audio]   {:6} {:08X} tail {:08X} {:X}/{:X} {} -> head {}",
                std::chrono::duration_cast<std::chrono::milliseconds>(now - h.when).count(), h.lr,
                h.tail_job, h.tail_gen_handle, h.tail_gen_at_link, st(h.tail_job), st(h.head_job));
  }
}
REX_HOOK_RAW(sub_898DA1A8) {  // add dependency: also a pool-node allocation site
  AudioLinkRecord(ctx, base);
  {
    auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
    const uint32_t dep_job = rd(ctx.r3.u32 + 4), dep_gen = rd(ctx.r3.u32 + 8);
    FrameEvent('l', dep_job, dep_gen, rd(ctx.r4.u32 + 8), dep_job && rd(dep_job) == dep_gen);
  }
  const uint32_t prev = t_creator;
  if (!prev) t_creator = uint32_t(ctx.lr) | 1;
  __imp__sub_898DA1A8(ctx, base);
  t_creator = prev;
}

// Per-frame recorder of the audio mixing job graph. PreMix (sub_898B3DD0, job fn) skips the
// frame when its frame id r6 != epoch [obj+180]; otherwise sub_898A87B0(obj) builds the voice
// graph (S0 -> mix jobs -> barriers) whose last barrier the frame's PostMix waits for. While
// sub_898A87B0 runs, the job create/link hooks append to the thread's current record.
namespace {
struct GraphEvent {
  char kind;  // 'c' create, 'l' link
  uint32_t job, gen, desc_or_head, alive;
};
struct FrameRecord {
  uint32_t obj, pre_job, pre_gen, post_job, post_gen, epoch;
  uint32_t n_events;
  GraphEvent ev[48];
  std::chrono::steady_clock::time_point when;
};
std::mutex g_frame_mutex;
FrameRecord g_frames[1024];
uint32_t g_frames_n = 0;
uint64_t g_premix_skipped = 0;
thread_local FrameRecord* t_frame = nullptr;
}  // namespace
static void FrameEvent(char kind, uint32_t job, uint32_t gen, uint32_t x, uint32_t alive) {
  if (!t_frame || t_frame->n_events >= 48) return;
  t_frame->ev[t_frame->n_events++] = {kind, job, gen, x, alive};
}
extern "C" void __imp__sub_898A87B0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898B3DD0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898B3DD0) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  if (ctx.r6.u32 != rd(ctx.r3.u32 + 180)) {
    std::lock_guard<std::mutex> lock(g_frame_mutex);
    if (g_premix_skipped++ < 20) {
      REXLOG_INFO("[audio] PreMix skips frame: id {:08X} != epoch {:08X}", ctx.r6.u32,
                  rd(ctx.r3.u32 + 180));
    }
  }
  __imp__sub_898B3DD0(ctx, base);
}
REX_HOOK_RAW(sub_898A87B0) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t obj = ctx.r3.u32;
  FrameRecord rec{};
  rec.obj = obj;
  rec.when = std::chrono::steady_clock::now();
  rec.epoch = rd(obj + 180);
  const uint32_t idx = rd(rd(obj + 424));
  const uint32_t pre_h = rd(obj + 408) + idx * 12, post_h = rd(obj + 412) + idx * 12;
  rec.pre_job = rd(pre_h + 4);
  rec.pre_gen = rd(pre_h + 8);
  rec.post_job = rd(post_h + 4);
  rec.post_gen = rd(post_h + 8);
  t_frame = &rec;
  __imp__sub_898A87B0(ctx, base);
  t_frame = nullptr;
  bool test_dump = false;
  {
    std::lock_guard<std::mutex> lock(g_frame_mutex);
    g_frames[g_frames_n++ % 1024] = rec;
    static const bool test = std::getenv("MW12_FRAMES_TEST") != nullptr;
    test_dump = test && g_frames_n == 2000;
    if (g_frames_n == 1 || g_frames_n % 1000 == 0) {
      REXLOG_INFO("[audio] graph builds recorded: {} (last: {} events)", g_frames_n, rec.n_events);
    }
  }
  if (test_dump) FrameHistoryDump(base);  // self-check of the dump format (title screen)
}
static void FrameHistoryDump(uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  auto st = [&](uint32_t job, uint32_t gen) {
    if (!job) return std::string("-");
    const uint32_t now = rd(job);
    return fmt::format("{:08X}g{:X}{}w{}", job, gen, now == gen ? "(PENDING)" : "(done)",
                       rd(job + 32));
  };
  std::lock_guard<std::mutex> lock(g_frame_mutex);
  const uint32_t n = std::min<uint32_t>(g_frames_n, 1024);
  const auto now = std::chrono::steady_clock::now();
  REXLOG_WARN("[audio] FRAMES ({} recorded, premix skipped {}), oldest first", g_frames_n,
              g_premix_skipped);
  for (uint32_t i = 0; i < n; ++i) {
    const FrameRecord& r = g_frames[(g_frames_n - n + i) % 1024];
    std::string evs;
    for (uint32_t k = 0; k < r.n_events; ++k) {
      const GraphEvent& e = r.ev[k];
      if (e.kind == 'c') {
        evs += fmt::format(" c:{}:{:X}", st(e.job, e.gen), e.desc_or_head & 0xFFFF);
      } else {
        evs += fmt::format(" l:{}{}->{:08X}", st(e.job, e.gen), e.alive ? "" : "(dead)",
                           e.desc_or_head);
      }
    }
    REXLOG_WARN("[audio] F {:5}ms ep{:X} pre {} post {} |{}",
                std::chrono::duration_cast<std::chrono::milliseconds>(now - r.when).count(),
                r.epoch, st(r.pre_job, r.pre_gen), st(r.post_job, r.post_gen), evs);
  }
}

// Lost-wakeup repair (default on; MW12_AUDIO_REPAIR=0 disables). In gameplay (first seen in
// a tunnel) a mixing-graph job sometimes never gets the wake-up from a dependency that did
// complete, the audio chain stops (no sound) and every later frame queues behind it until the
// job pool runs out. From the recorded graphs of the last frames, find a job that has not
// run yet (generation unchanged), waits for exactly one more dependency, and whose recorded
// dependencies have all completed; release that one dependency (as the lost continuation
// would have). One job per call, so a job is never released twice.
extern "C" void __imp__sub_898D9E70(PPCContext& __restrict, uint8_t*);
static bool AudioRepairLostWakeup(PPCContext& ctx, uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  struct Node {
    uint32_t gen = 0;
    bool known = false;
    int deps = 0, deps_done = 0;
  };
  std::unordered_map<uint32_t, Node> nodes;  // dependent job -> state
  {
    std::lock_guard<std::mutex> lock(g_frame_mutex);
    const uint32_t n = std::min<uint32_t>(g_frames_n, 16);
    for (uint32_t i = 0; i < n; ++i) {
      const FrameRecord& r = g_frames[(g_frames_n - n + i) % 1024];
      nodes[r.post_job].gen = r.post_gen;
      nodes[r.post_job].known = true;
      for (uint32_t k = 0; k < r.n_events; ++k) {
        const GraphEvent& e = r.ev[k];
        if (e.kind == 'c') {
          nodes[e.job] = Node{e.gen, true, 0, 0};
        } else if (e.desc_or_head) {
          Node& d = nodes[e.desc_or_head];
          ++d.deps;
          if (rd(e.job) != e.gen) ++d.deps_done;  // dependency has completed since
        }
      }
    }
  }
  for (const auto& [job, nd] : nodes) {
    if (!job || !nd.known || nd.deps == 0 || nd.deps_done != nd.deps) continue;
    if (rd(job) != nd.gen || rd(job + 32) != 1) continue;  // already ran, or waits for more
    // Release one dependency: token {0x80000001, 0, job, 0, 0, 0} in free guest stack space.
    PPCContext saved = ctx;
    const uint32_t tok = (ctx.r1.u32 - 0x400) & ~0xFu;
    const uint32_t words[6] = {0x80000001u, 0, job, 0, 0, 0};
    for (int i = 0; i < 6; ++i) {
      *reinterpret_cast<uint32_t*>(base + tok + 4 * i) = __builtin_bswap32(words[i]);
    }
    ctx.r1.u64 = tok - 0x100;
    ctx.r3.u64 = tok;
    __imp__sub_898D9E70(ctx, base);
    ctx = saved;
    static std::atomic<int> repairs{0};
    REXLOG_WARN("[audio] REPAIR #{}: released lost wake-up of job {:08X} (gen {:X}, {} deps done, "
                "desc {:08X} fn {:08X})",
                repairs.fetch_add(1) + 1, job, nd.gen, nd.deps, rd(job + 0x54), rd(job + 24));
    return true;
  }
  return false;
}

// Called when the audio chain looks stalled: dump the last head/tail link and optionally
// release the head job's dependency token (MW12_AUDIO_KICK=1).
extern "C" void __imp__sub_898D9E70(PPCContext& __restrict, uint8_t*);
static void AudioStallHandle(PPCContext& ctx, uint8_t* base) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  AudioLink l;
  {
    std::lock_guard<std::mutex> lock(g_audio_link_mutex);
    if (!g_audio_link_valid) return;
    l = g_audio_link;
  }
  auto dump = [&](const char* what, uint32_t job) {
    if (!job) return;
    std::string s;
    for (uint32_t o = 0; o < 0x60; o += 4) s += fmt::format(" {:08X}", rd(job + o));
    REXLOG_WARN("[audio] STALL {} job {:08X}:{}", what, job, s);
  };
  const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - l.when).count();
  REXLOG_WARN("[audio] STALL last link {} ms ago: tail handle {:08X} {:08X} {:08X} (gen at link "
              "{:08X}, now {:08X}), head job {:08X} waits={}",
              age, l.tail_h[0], l.tail_h[1], l.tail_h[2], l.tail_gen_at_link,
              l.tail_h[1] ? rd(l.tail_h[1]) : 0, l.head_job, l.head_job ? rd(l.head_job + 32) : 0);
  dump("tail", l.tail_h[1]);
  dump("head", l.head_job);
  static bool history_dumped = false;
  if (!history_dumped) {
    history_dumped = true;
    AudioLinkHistoryDump(base);
    FrameHistoryDump(base);
  }
  static const bool repair = [] {
    const char* v = std::getenv("MW12_AUDIO_REPAIR");
    return !(v && *v == '0');
  }();
  if (repair && AudioRepairLostWakeup(ctx, base)) return;
  static const bool kick = [] {
    const char* v = std::getenv("MW12_AUDIO_KICK");
    return v && *v == '1';
  }();
  if (!kick || !l.head_job || rd(l.head_job + 32) == 0) return;
  // Build a token {0x80000001, 0, head, 0, 0, 0} in free guest stack space below r1 and
  // release it, as the tail's continuation would have.
  PPCContext saved = ctx;
  const uint32_t tok = (ctx.r1.u32 - 0x400) & ~0xFu;
  const uint32_t words[6] = {0x80000001u, 0, l.head_job, 0, 0, 0};
  for (int i = 0; i < 6; ++i) {
    *reinterpret_cast<uint32_t*>(base + tok + 4 * i) = __builtin_bswap32(words[i]);
  }
  ctx.r1.u64 = tok - 0x100;
  ctx.r3.u64 = tok;
  __imp__sub_898D9E70(ctx, base);
  ctx = saved;
  REXLOG_WARN("[audio] STALL kick: released one dependency of head job {:08X} (waits now {})",
              l.head_job, rd(l.head_job + 32));
  std::lock_guard<std::mutex> lock(g_audio_link_mutex);
  g_audio_link_valid = false;  // one kick per recorded link
}

// Audio frames due: sub_8989A720(obj, target). In mode 1 it asks the renderer object
// [obj+232] (vtable slot 25) how much is queued, converts the shortfall with [obj+124] and
// subtracts the in-flight frame count [[obj+432]] (capped to 63). Log the inputs on change.
extern "C" void __imp__sub_8989A720(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8989A720) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  auto rf = [&](uint32_t a) {
    const uint32_t v = rd(a);
    float f;
    std::memcpy(&f, &v, 4);
    return f;
  };
  const uint32_t obj = ctx.r3.u32, target = ctx.r4.u32;
  const uint32_t pending_before = rd(rd(obj + 432));
  const uint32_t sp = ctx.r1.u32;
  __imp__sub_8989A720(ctx, base);
  // The renderer call writes its result to the caller frame at sp-128+80 / +84.
  const uint32_t queued = rd(sp - 128 + 84);
  const uint32_t result = ctx.r3.u32;
  // Stall detection: frames are in flight but none is due for 1.5 s -> black box dump.
  {
    static std::chrono::steady_clock::time_point stall_since{};
    static bool stalled = false;
    const auto now = std::chrono::steady_clock::now();
    if (result == 0 && pending_before > 0) {
      if (!stalled) {
        stalled = true;
        stall_since = now;
      } else if (now - stall_since > std::chrono::milliseconds(500)) {
        AudioStallHandle(ctx, base);
        stall_since = now;  // at most one dump/repair per 0.5 s
      }
    } else {
      stalled = false;
    }
  }
  static std::atomic<uint64_t> calls{0};
  static std::atomic<uint32_t> last_result{0xFFFFFFFF};
  const uint64_t n = calls.fetch_add(1);
  if (last_result.exchange(result) != result || (n % 2000) == 0) {
    REXLOG_INFO("[audio] due #{} obj={:08X} target={} queued={:08X} (x256={}) pending={} k124={} "
                "k60={} -> {} renderer={:08X} fn={:08X}",
                n, obj, target, queued, int32_t(queued) << 8, pending_before, rf(obj + 124),
                rf(obj + 60), result, rd(obj + 232),
                rd(obj + 232) ? rd(rd(rd(obj + 232)) + 100) : 0);
  }
}

// Audio update diagnostics. sub_8910E638(sys) runs the audio update only in state
// [sys+0x12EE8] == 9; sub_898B57D8(snd, frames, ...) processes the due audio frames, gated by
// the flag byte [0x89BC54C1] and the mode word [0x89BC54CC] (2 = the audio thread itself
// drives the frames). Log every change of these values.
extern "C" void __imp__sub_8910E638(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898B57D8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8910E638) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t state = rd(ctx.r3.u32 + 0x12EE8);
  static std::atomic<uint32_t> last{0xFFFFFFFF};
  if (last.exchange(state) != state) {
    REXLOG_INFO("[audio] system {:08X} state -> {}", ctx.r3.u32, state);
  }
  __imp__sub_8910E638(ctx, base);
}
REX_HOOK_RAW(sub_898B57D8) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t frames = ctx.r4.u32, enabled = base[0x89BC54C1], mode = rd(0x89BC54CC);
  const uint64_t key = (uint64_t(std::min<uint32_t>(frames, 1)) << 40) | (uint64_t(enabled) << 32) | mode;
  static std::atomic<uint64_t> last{~0ull};
  static std::atomic<uint64_t> calls{0};
  const uint64_t n = calls.fetch_add(1);
  if (last.exchange(key) != key || (n % 3000) == 0) {
    REXLOG_INFO("[audio] update #{} snd={:08X} frames={} enabled={} mode={} r5={:08X} r6={}", n,
                ctx.r3.u32, frames, enabled, mode, ctx.r5.u32, ctx.r6.u32);
  }
  __imp__sub_898B57D8(ctx, base);
}

// Trace the render job kick: sub_898D96E0(job object, ..., r7 = job data) creates an instance,
// sub_898DA4C8(handle) submits it, sub_899896F8(ctx, data) is the job body.
extern "C" void __imp__sub_898D96E0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898DA4C8(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_899896F8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D96E0) {
  const uint32_t r3 = ctx.r3.u32, r4 = ctx.r4.u32, r5 = ctx.r5.u32, r6 = ctx.r6.u32,
                 r7 = ctx.r7.u32, lr = uint32_t(ctx.lr);
  JobStatsThreadOnce();
  {
    std::lock_guard<std::mutex> lock(g_jobstat_mutex);
    ++g_creators[lr];
  }
  const uint32_t prev_creator = t_creator;
  t_creator = lr;
  __imp__sub_898D96E0(ctx, base);
  t_creator = prev_creator;
  FrameEvent('c', __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + ctx.r3.u32 + 4)),
             __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + ctx.r3.u32 + 8)), r5, 1);
  const bool render = (r7 & 0xFFFF0000) == 0xA4280000;
  if (render) {
    static std::atomic<int> n{0};
    if (n.fetch_add(1) < 200) {
      REXLOG_INFO("[job] create job={:08X} r4={:08X} r5={:08X} r6={:08X} data={:08X} -> {:08X} lr={:08X}",
                  r3, r4, r5, r6, r7, ctx.r3.u32, lr);
    }
  }
}
REX_HOOK_RAW(sub_898DA4C8) {
  const uint32_t h = ctx.r3.u32, lr = uint32_t(ctx.lr);
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t w0 = rd(h), w1 = rd(h + 4), w2 = rd(h + 8);
  // Submitting allocates one continuation node per dependency; attribute those pops too.
  const uint32_t prev_creator = t_creator;
  t_creator = lr | 1;  // odd = submit site (job create sites are even)
  __imp__sub_898DA4C8(ctx, base);
  t_creator = prev_creator;
  if ((h & 0xFFFF0000) == 0xA4280000) {
    static std::atomic<int> n{0};
    if (n.fetch_add(1) < 200) {
      REXLOG_INFO("[job] submit h={:08X} [{:08X} {:08X} {:08X}] -> {:08X} lr={:08X}", h, w0, w1, w2,
                  ctx.r3.u32, lr);
    }
  }
}
REX_HOOK_RAW(sub_899896F8) {
  static std::atomic<int> n{0};
  if (n.fetch_add(1) < 200) {
    REXLOG_INFO("[job] run ctx={:08X} data={:08X}", ctx.r3.u32, ctx.r4.u32);
  }
  __imp__sub_899896F8(ctx, base);
}

// The render job that records a frame's command buffer and ends [ctx+22676] (a wrapper).
extern "C" void __imp__sub_89987E78(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89987E78) {
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t c = ctx.r3.u32, data = ctx.r4.u32;
  const uint32_t w = rd(c + 22676);
  AsyncCallLog("Job(start)", w ? rd(w + 8) : 0, w, c, data, uint32_t(ctx.lr));
  __imp__sub_89987E78(ctx, base);
}
REX_HOOK_RAW(sub_896620E0) {
  const uint32_t call = ctx.r4.u32, lr = uint32_t(ctx.lr);
  __imp__sub_896620E0(ctx, base);
  AsyncCallLog("Wait", call, ctx.r3.u32, 0,
               __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + call + 128)), lr);
}
REX_HOOK_RAW(sub_896622D8) {
  const uint32_t call = ctx.r4.u32, a = ctx.r5.u32, b = ctx.r6.u32, lr = uint32_t(ctx.lr);
  const uint32_t slot = __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + call + 128));
  __imp__sub_896622D8(ctx, base);
  AsyncCallLog("Signal", call, a, b, slot, lr);
}

// Trace: D3D async command buffer recording start (device r3, call object r4). It first
// waits for the fence [obj+8] of the object's previous use.
extern "C" void __imp__sub_89661998(PPCContext& __restrict, uint8_t*);
static uint8_t* g_async_base = nullptr;
REX_HOOK_RAW(sub_89661998) {
  g_async_base = base;
  const uint32_t dev = ctx.r3.u32, obj = ctx.r4.u32;
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  struct InFlight {
    uint32_t obj, fence, dev;
    std::chrono::steady_clock::time_point start;
    bool reported;
  };
  static std::mutex m;
  static std::unordered_map<uint32_t, InFlight> inflight;  // by host thread id
  static std::unordered_map<uint32_t, bool> seen_objs;
  static std::once_flag watchdog;
  std::call_once(watchdog, [] {
    mw12::KeepThread(std::thread([] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::lock_guard<std::mutex> lock(m);
        for (auto& [tid, f] : inflight) {
          if (!f.reported && std::chrono::steady_clock::now() - f.start > std::chrono::seconds(2)) {
            f.reported = true;
            REXLOG_WARN("[async] STUCK begin record obj={:08X} waits prev_fence={:08X} dev={:08X} "
                        "tid={}",
                        f.obj, f.fence, f.dev, tid);
            // MW12_DUMP_VA=<hex addr>[,<hex len>]: dump guest memory (e.g. the async call
            // object named by the D3D hang message) once something is stuck.
            static bool dumped = false;
            if (const char* spec = std::getenv("MW12_DUMP_VA"); spec && !dumped) {
              dumped = true;
              char* end = nullptr;
              const uint32_t va = static_cast<uint32_t>(std::strtoul(spec, &end, 16));
              const uint32_t len = *end == ',' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 16)) : 0x100;
              const uint8_t* mb = g_async_base;
              for (uint32_t o = 0; o < len; o += 16) {
                auto w = [&](uint32_t k) {
                  return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(mb + va + o + k));
                };
                REXLOG_WARN("[dump] {:08X}: {:08X} {:08X} {:08X} {:08X}", va + o, w(0), w(4), w(8), w(12));
              }
            }
          }
        }
      }
    }));
  });
  const uint32_t tid = GetCurrentThreadId();
  {
    std::lock_guard<std::mutex> lock(m);
    if (!seen_objs[obj]) {
      seen_objs[obj] = true;
      REXLOG_INFO("[async] new object obj={:08X} prev_fence={:08X} dev={:08X} caller={:08X}", obj,
                  rd(obj + 8), dev, uint32_t(ctx.lr));
    }
    inflight[tid] = {obj, rd(obj + 8), dev, std::chrono::steady_clock::now(), false};
  }
  __imp__sub_89661998(ctx, base);
  std::lock_guard<std::mutex> lock(m);
  inflight.erase(tid);
}

// Trace: Blaze API creation (sub_8980ADE8, hub in r3). It allocates 724 bytes through the
// Blaze allocator in slot 2 of the table at 0x89BC19F0 and registers the result at
// [hub+1408]; a failed allocation registers NULL and the update later crashes.
extern "C" void __imp__sub_8980ADE8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8980ADE8) {
  const uint32_t hub = ctx.r3.u32;
  auto rd = [&](uint32_t a) { return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + a)); };
  const uint32_t before = rd(hub + 1408);
  __imp__sub_8980ADE8(ctx, base);
  const uint32_t a2 = rd(0x89BC19F0 + 8), a3 = rd(0x89BC19F0 + 12);
  REXLOG_INFO("[blaze] CreateAPI hub={:08X} slot1408 {:08X}->{:08X} alloc2={:08X} vt={:08X} "
              "fn2={:08X} alloc3={:08X} alloc0={:08X}",
              hub, before, rd(hub + 1408), a2, a2 ? rd(a2) : 0, a2 ? rd(rd(a2) + 8) : 0, a3,
              rd(0x89BC19F0));
  std::string slots;
  for (uint32_t off = 1392; off < 1460; off += 4) slots += fmt::format(" {}:{:08X}", off, rd(hub + off));
  REXLOG_INFO("[blaze] hub slots:{}", slots);
}
#endif  // MW12_DIAGNOSTICS (to the end of the file)
