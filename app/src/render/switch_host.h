// Switch-only pieces shared by the renderer's threads (ring: gpu_system.cpp, record: renderer.cpp, targets.cpp).
#pragma once

#if defined(__SWITCH__)
#include <chrono>
#include <cstdint>

#include <rex/logging.h>

extern "C" {
#include <switch/kernel/svc.h>
}

extern "C" uint32_t RexSwitchCurrentThreadHandle();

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
