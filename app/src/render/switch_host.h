// Switch-only pieces shared by the renderer's threads (ring: gpu_system.cpp, record: renderer.cpp, targets.cpp).
#pragma once

#if defined(__SWITCH__)
#include <algorithm>
#include <chrono>
#include <cstdint>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <switch/result.h>

extern "C" {
#include <switch/kernel/svc.h>
}

extern "C" uint32_t RexSwitchCurrentThreadHandle();
REXCVAR_DECLARE(int32_t, switch_audio_core);

// mesa-switch's draw-path shortcuts written for this game (nvk_cmd_buffer.h): their control structures, read by name.
// Only the leading fields, whose order is the documented contract (version 1). The field names are mesa-switch's
// (medir = measure, entorno = environment switch, motor = engine mask, por_motor / por_shaders = copies by the copy
// engine / by shaders).
extern "C" {
struct Mw12NvkDibujo {
  int32_t version, medir, medir_fallos, entorno;
};
struct Mw12NvkCopias {
  int32_t version, motor;
  uint64_t por_motor, por_shaders;
};
extern Mw12NvkDibujo nvk_switch_dibujo __attribute__((weak));
extern Mw12NvkCopias nvk_switch_copias __attribute__((weak));
}

namespace mw12::render {

struct CorePlacement {
  int32_t preferred = 0, priority = 0;
  uint32_t mask = 0;
};

inline bool PreferFourthCore(const char* role, CorePlacement* original = nullptr) {
  constexpr int32_t kFourthCore = 3;
  constexpr uint32_t kFourthCoreBit = 1u << kFourthCore;
  constexpr int32_t kCooperativePriority = 0x3B;
  const Handle thread = RexSwitchCurrentThreadHandle();
  uint64_t allowed = 0, original_mask = 0;
  int32_t original_priority = 0, original_core = 0;
  if (REXCVAR_GET(switch_audio_core) == kFourthCore ||
      R_FAILED(svcGetInfo(&allowed, InfoType_CoreMask, CUR_PROCESS_HANDLE, 0)) ||
      !(allowed & kFourthCoreBit) ||
      R_FAILED(svcGetThreadCoreMask(&original_core, &original_mask, thread)) ||
      !(original_mask & ~uint64_t(kFourthCoreBit)) ||
      R_FAILED(svcGetThreadPriority(&original_priority, thread))) {
    REXLOG_INFO("[cores] {} core 3 unavailable; using original placement", role);
    return false;
  }
  // The compositor can preempt this worker on core 3 at 0x3B or lower priority.
  const int32_t priority = std::max(original_priority, kCooperativePriority);
  if (priority != original_priority && R_FAILED(svcSetThreadPriority(thread, priority))) {
    REXLOG_WARN("[cores] {} priority change rejected; using original placement", role);
    return false;
  }
  const uint32_t mask = uint32_t(original_mask) | kFourthCoreBit;
  const auto result = svcSetThreadCoreMask(thread, kFourthCore, mask);
  if (R_FAILED(result)) {
    if (priority != original_priority) svcSetThreadPriority(thread, original_priority);
    REXLOG_WARN("[cores] {} core 3 rejected ({:X}); using original affinity", role, result);
    return false;
  }
  if (original) *original = {original_core, original_priority, uint32_t(original_mask)};
  REXLOG_INFO("[cores] {} prefers core 3, mask {:X}, priority {:X}", role, mask, priority);
  return true;
}

inline void RestoreCorePlacement(const char* role, const CorePlacement& original) {
  const Handle thread = RexSwitchCurrentThreadHandle();
  // Restore affinity before raising the priority, so a failed affinity change
  // cannot leave a high-priority thread eligible for the system core.
  const Result mask = svcSetThreadCoreMask(thread, original.preferred, original.mask);
  if (R_FAILED(mask)) {
    REXLOG_WARN("[cores] {} affinity restore rejected ({:X}); retained cooperative priority", role, mask);
  } else if (const Result priority = svcSetThreadPriority(thread, original.priority); R_FAILED(priority)) {
    REXLOG_WARN("[cores] {} priority restore rejected ({:X})", role, priority);
  } else {
    REXLOG_INFO("[cores] {} placement restored", role);
  }
}

// Live core mask of the calling thread from a cvar, polled at most every ~100 ms.
struct LiveCoreMask {
  uint32_t initial = 0x7;
  bool have_initial = false;
  int32_t applied = 0;
  std::chrono::steady_clock::time_point last{};
  void Poll(const char* role, int32_t asked) {
    const auto now = std::chrono::steady_clock::now();
    if (have_initial && now - last < std::chrono::milliseconds(100)) {
      return;
    }
    last = now;
    if (!have_initial) {
      have_initial = true;
      int32_t preferred = 0;
      uint64_t mask = 0;
      if (svcGetThreadCoreMask(&preferred, &mask, RexSwitchCurrentThreadHandle()) == 0 && mask) {
        initial = uint32_t(mask);
      }
    }
    if (asked == applied) {
      return;
    }
    applied = asked;
    const uint32_t mask = asked ? uint32_t(asked) & 0xF : initial;
    const uint32_t rc = svcSetThreadCoreMask(RexSwitchCurrentThreadHandle(), -1, mask);
    REXLOG_INFO("[cores] {} mask {:X}: {:X}", role, mask, rc);
  }
};

}  // namespace mw12::render
#endif
