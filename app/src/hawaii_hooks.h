// Debug hooks for hawaii.xex.dll, referenced from config/hawaii_xex.toml ([[midasm_hook]]).
// Force-included into every translation unit of the DLL target (see CMakeLists.txt),
// because generated code calls hooks by bare name without a declaration.

#pragma once

// ---- Optional per-function call counters (cmake -DMW12_FN_COUNTING=ON) -------------------
// The generated prologue expands to the Tracy macro ZoneNamedN when guest profiling is on.
// Tracy.hpp has an include guard, so after including it here our definition survives the
// later #include in the PCH.
#ifdef MW12_FN_COUNTING
#include <atomic>
#include <cstdint>
struct Mw12FnCounter {
  const char* name;
  std::atomic<uint64_t> n{0};
  Mw12FnCounter* next = nullptr;
  explicit Mw12FnCounter(const char* nm);
};
#ifndef REXGLUE_PROFILE_GUEST_FUNCTIONS
#define REXGLUE_PROFILE_GUEST_FUNCTIONS 1
#endif
#ifndef REXGLUE_ENABLE_PROFILING
#define REXGLUE_ENABLE_PROFILING 1
#endif
#include <tracy/Tracy.hpp>
#undef ZoneNamedN
#define ZoneNamedN(var, nm, active) \
  static Mw12FnCounter var(nm);     \
  var.n.fetch_add(1, std::memory_order_relaxed)
#ifndef PROFILE_FUNCTION_DISPATCHED
#define PROFILE_FUNCTION_DISPATCHED()
#endif
#endif

#include <atomic>
#include <chrono>
#include <cstdint>

#include <rex/logging.h>
#include <rex/ppc.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>

#include "state_hooks.h"

inline uint32_t Mw12Peek32(uint32_t guest_addr) {
  const uint8_t* base = rex::system::kernel_state()->memory()->virtual_membase();
  return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + guest_addr));
}

// Poll point in sub_89663868 (main-thread wait loop): before `lwz r8,0(r11)`.
// r11 = guest pointer of the polled variable, r9 = the value cached by the waiter.
inline void Mw12HookPoll(PPCRegister& r11, PPCRegister& r9, PPCRegister& r8, PPCRegister& r30,
                         PPCRegister& r31) {
  static std::atomic<int64_t> last_ms{0};
  static std::atomic<uint64_t> calls{0};
  ++calls;
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t prev = last_ms.load();
  if (now - prev < 2000 || !last_ms.compare_exchange_strong(prev, now)) return;
  const uint32_t ptr = r11.u32;
  const uint32_t obj = r31.u32;
  REXLOG_INFO(
      "[poll] var@{:08X}={:08X} r8={:08X} r9={:08X} thread-time(r30)={} obj={:08X} "
      "obj+8={:08X} obj+12={:08X} calls={}",
      ptr, ptr ? Mw12Peek32(ptr) : 0xDEADDEAD, r8.u32, r9.u32, r30.u32, obj,
      obj ? Mw12Peek32(obj + 8) : 0, obj ? Mw12Peek32(obj + 12) : 0, calls.load());
}

// Loop condition in sub_896670E0: `while ((target - awaited) < (target - current))`, i.e. wait
// until the counter `current` reaches `awaited`. Hooked right before the `cmplw`.
inline void Mw12HookWait(PPCRegister& r9, PPCRegister& r11, PPCRegister& r10, PPCRegister& r30,
                         PPCRegister& r31) {
  static std::atomic<int64_t> last_ms{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t prev = last_ms.load();
  if (now - prev < 2000 || !last_ms.compare_exchange_strong(prev, now)) return;
  const uint32_t target = r10.u32;
  const uint32_t current = target - r11.u32;
  REXLOG_INFO("[wait] awaited={:#x} ({}) current={:#x} ({}) target={:#x} remaining={}", r30.u32,
              r30.u32, current, current, target, int32_t(r30.u32 - current));
  (void)r9;
  (void)r31;
}

// sub_895FD810 entry: (this, obj, ?, ?) - obj is later dereferenced at +1408.
inline void Mw12HookSaveEntry(PPCRegister& r3, PPCRegister& r4, PPCRegister& r5, PPCRegister& r6) {
  const uint32_t obj = r4.u32;
  REXLOG_INFO("[hook] sub_895FD810 enter this={:08X} obj={:08X} r5={:08X} r6={:08X}  "
              "obj+1408={:08X} obj+1412={:08X} obj+1184={:08X}",
              r3.u32, obj, r5.u32, r6.u32, obj ? Mw12Peek32(obj + 1408) : 0xDEADDEAD,
              obj ? Mw12Peek32(obj + 1412) : 0xDEADDEAD, obj ? Mw12Peek32(obj + 1184) : 0xDEADDEAD);
}

// 0x895FD898, just before `lwz r11,1408(r29)` which yields the null pointer.
inline void Mw12HookSaveField(PPCRegister& r29) {
  const uint32_t obj = r29.u32;
  REXLOG_INFO("[hook] sub_895FD810 @895FD898 r29={:08X} [r29+1408]={:08X}", obj,
              obj ? Mw12Peek32(obj + 1408) : 0xDEADDEAD);
}
