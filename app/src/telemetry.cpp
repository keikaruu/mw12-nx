// FPS counter and per-frame gameplay telemetry (camera, player car, controller input).
//
// Both run in the VdSwap import hook, i.e. once per presented frame on the game's render
// thread, where calling the game's own getter functions is safe.
//  - FPS: logged as "[fps] N" once per second (always on, one atomic increment per frame).
//  - Telemetry: MW12_TELEMETRY=<file.csv> writes one CSV row per frame for building one's own
//    car physics / chase camera elsewhere. Coordinates are the game's world space (metres,
//    Y up). Columns:
//      t_ms, frame,
//      cam_x, cam_y, cam_z, cam_dir_x, cam_dir_y, cam_dir_z, cam_fov_deg,
//      car_valid, car_m00..car_m33 (4x4 transform, row-major; rows 0-2 = axes, row 3 = pos),
//      rpm, steer, pad_buttons, pad_lx, pad_ly, pad_rx, pad_ry, pad_lt, pad_rt, car_idx, speed_mph
//
// Data sources (found through the game's script natives):
//  camera   [[0x89AE5658+52]+4]: +320 position, +304 direction, +336 FOV (radians)
//           (GetCameraPosition / GetCameraDirection / GetCameraFov)
//  player   manager m = [[0x89B6F420]+0x2AB10], local index [m+32484], slot [m+(i+8068)*4],
//           player = m+16+i*1968, vehicle index [player+156]
//           (the manager root is 0 in free roam: then the local car is vehicle 0)
//  vehicle  vehicles = [0x89AE5658+36]; validity sub_891A4FC8(vehicles, v); transform
//           sub_89435298(out, -, v) (inside GetTransform); RPM sub_894385F8(vehicles, v)
//           (GetPlayerRPM); speed sub_894384E8(vehicles, v) (GetPlayerSpeedMPH); steering
//           sub_8928ED00(i) (GetSteering, events only)
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <rex/hook.h>
#include <rex/logging.h>
#include <rex/ppc.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "../../sdk/thirdparty/renderdoc/renderdoc_app.h"
#endif

extern "C" void __imp__sub_891A4FC8(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89435298(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_894385F8(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_894384E8(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8928ED00(PPCContext& __restrict, uint8_t*);

namespace {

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

uint32_t Rd32(const uint8_t* base, uint32_t a) {
  uint32_t v;
  std::memcpy(&v, base + a, 4);
  return __builtin_bswap32(v);
}
float RdF(const uint8_t* base, uint32_t a) {
  const uint32_t v = Rd32(base, a);
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}

// ---- FPS -------------------------------------------------------------------------------
std::atomic<uint32_t> g_frames{0};
uint64_t g_frame_index = 0;
std::chrono::steady_clock::time_point g_fps_start{};

void FpsTick() {
  ++g_frame_index;
  const auto now = std::chrono::steady_clock::now();
  if (g_fps_start.time_since_epoch().count() == 0) g_fps_start = now;
  const uint32_t n = g_frames.fetch_add(1) + 1;
  const auto elapsed = now - g_fps_start;
  if (elapsed >= std::chrono::seconds(1)) {
    const double secs = std::chrono::duration<double>(elapsed).count();
    REXLOG_INFO("[fps] {:.1f}", n / secs);
    g_frames = 0;
    g_fps_start = now;
  }
}

// ---- Controller input (latest state of user 0) -----------------------------------------
std::atomic<uint64_t> g_pad_lo{0};  // buttons | lt<<16 | rt<<24 | lx<<32 | ly<<48
std::atomic<uint32_t> g_pad_hi{0};  // rx | ry<<16

// ---- Telemetry ---------------------------------------------------------------------------
FILE* g_tel = nullptr;
std::once_flag g_tel_once;
std::chrono::steady_clock::time_point g_tel_t0;

void TelemetryOpen() {
  const char* path = std::getenv("MW12_TELEMETRY");
  if (!path || !*path) return;
  g_tel = std::fopen(path, "w");
  if (!g_tel) {
    REXLOG_WARN("[telemetry] cannot open {}", path);
    return;
  }
  std::setvbuf(g_tel, nullptr, _IOFBF, 1 << 16);
  std::fprintf(g_tel,
               "t_ms,frame,cam_x,cam_y,cam_z,cam_dir_x,cam_dir_y,cam_dir_z,cam_fov_deg,car_valid");
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) std::fprintf(g_tel, ",car_m%d%d", r, c);
  }
  std::fprintf(g_tel, ",rpm,steer,pad_buttons,pad_lx,pad_ly,pad_rx,pad_ry,pad_lt,pad_rt,car_idx,speed_mph\n");
  g_tel_t0 = std::chrono::steady_clock::now();
  REXLOG_INFO("[telemetry] writing {}", path);
}

void TelemetrySample(PPCContext& ctx, uint8_t* base) {
  std::call_once(g_tel_once, TelemetryOpen);
  if (!g_tel) return;
  constexpr uint32_t kGlobals = 0x89AE5658;  // lis -30290 (0x89AE) + 22104 (0x5658)
  constexpr uint32_t kPlayerRoot = 0x89B6F420;

  // Camera.
  float cam[7] = {};
  const uint32_t cam_holder = Rd32(base, kGlobals + 52);
  const uint32_t cam_obj = cam_holder ? Rd32(base, cam_holder + 4) : 0;
  if (cam_obj) {
    for (int i = 0; i < 3; ++i) cam[i] = RdF(base, cam_obj + 320 + 4 * i);
    for (int i = 0; i < 3; ++i) cam[3 + i] = RdF(base, cam_obj + 304 + 4 * i);
    cam[6] = RdF(base, cam_obj + 336) * 57.2957795f;
  }

  // Player car. The player manager exists only in events (races, pursuits); in free roam its
  // root is 0 and the local player's car is vehicle 0.
  bool car_valid = false;
  float m[16] = {};
  float rpm = 0, steer = 0, speed = 0;
  int32_t car_idx = -1;
  const uint32_t vehicles = Rd32(base, kGlobals + 36);
  const uint32_t root = Rd32(base, kPlayerRoot);
  const uint32_t mgr = root ? Rd32(base, root + 0x2AB10) : 0;
  const uint32_t idx = mgr ? Rd32(base, mgr + 32484) : 0xFFFFFFFF;
  bool have_player = false;
  if (mgr && idx < 32 && Rd32(base, mgr + (idx + 8068) * 4) != 0) {
    car_idx = static_cast<int32_t>(Rd32(base, mgr + 16 + idx * 1968 + 156));
    have_player = true;
  } else if (!root) {
    car_idx = 0;
  }
  if (car_idx >= 0 && vehicles) {
    PPCContext saved = ctx;
    const uint32_t scratch = (ctx.r1.u32 - 0x1000) & ~0xFu;  // free guest stack space
    ctx.r1.u64 = scratch - 0x800;
    ctx.r3.u64 = vehicles;
    ctx.r4.u64 = uint32_t(car_idx);
    __imp__sub_891A4FC8(ctx, base);
    if (ctx.r3.u32 & 0xFF) {
      ctx.r1.u64 = scratch - 0x800;
      ctx.r3.u64 = scratch;
      ctx.r4.u64 = vehicles;
      ctx.r5.u64 = uint32_t(car_idx);
      __imp__sub_89435298(ctx, base);  // transform of vehicle r5
      const uint32_t mat = ctx.r3.u32;
      if (mat) {
        for (int i = 0; i < 16; ++i) m[i] = RdF(base, mat + 4 * i);
        car_valid = true;
      }
      ctx.r1.u64 = scratch - 0x800;
      ctx.r3.u64 = vehicles;
      ctx.r4.u64 = uint32_t(car_idx);
      __imp__sub_894385F8(ctx, base);  // RPM
      rpm = static_cast<float>(ctx.f1.f64);
      ctx.r1.u64 = scratch - 0x800;
      ctx.r3.u64 = vehicles;
      ctx.r4.u64 = uint32_t(car_idx);
      __imp__sub_894384E8(ctx, base);  // speed (mph)
      speed = static_cast<float>(ctx.f1.f64);
      if (have_player) {
        ctx.r1.u64 = scratch - 0x800;
        ctx.r3.u64 = idx;
        __imp__sub_8928ED00(ctx, base);
        steer = static_cast<float>(ctx.f1.f64);
      }
    }
    ctx = saved;
  }
  static uint32_t debug_rows = 0;
  if ((debug_rows++ % 600) == 0) {
    REXLOG_INFO("[telemetry] root={:08X} mgr={:08X} idx={} car_idx={} vehicles={:08X} valid={} "
                "car=({:.1f},{:.1f},{:.1f}) cam=({:.1f},{:.1f},{:.1f}) speed={:.1f} rpm={:.0f}",
                root, mgr, int32_t(idx), car_idx, vehicles, car_valid, m[12], m[13], m[14],
                cam[0], cam[1], cam[2], speed, rpm);
  }

  const uint64_t lo = g_pad_lo.load(std::memory_order_relaxed);
  const uint32_t hi = g_pad_hi.load(std::memory_order_relaxed);
  const double t_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_tel_t0)
          .count();
  std::fprintf(g_tel, "%.3f,%llu,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.3f,%d", t_ms,
               static_cast<unsigned long long>(g_frame_index), cam[0], cam[1], cam[2], cam[3],
               cam[4], cam[5], cam[6], car_valid ? 1 : 0);
  for (float v : m) std::fprintf(g_tel, ",%.5f", v);
  std::fprintf(g_tel, ",%.2f,%.4f,%u,%d,%d,%d,%d,%u,%u,%d,%.3f\n", rpm, steer,
               static_cast<unsigned>(lo & 0xFFFF), static_cast<int16_t>(lo >> 32),
               static_cast<int16_t>(lo >> 48), static_cast<int16_t>(hi & 0xFFFF),
               static_cast<int16_t>(hi >> 16), static_cast<unsigned>((lo >> 16) & 0xFF),
               static_cast<unsigned>((lo >> 24) & 0xFF), car_idx, speed);
  static uint32_t rows = 0;
  if ((++rows % 60) == 0) std::fflush(g_tel);
}

// ---- RenderDoc capture of whole guest frames -----------------------------------------------
// Under RenderDoc (tools/play.ps1 -RenderDoc), F11 captures everything the GPU thread submits
// during the next two guest frames (VdSwap to VdSwap). RenderDoc's own F12 only catches the
// presenter's blit, which runs at its own pace.
void RenderDocTick() {
#ifdef _WIN32
  static RENDERDOC_API_1_0_0* api = [] {
    RENDERDOC_API_1_0_0* a = nullptr;
    if (HMODULE m = GetModuleHandleA("renderdoc.dll")) {
      auto get_api = reinterpret_cast<pRENDERDOC_GetAPI>(GetProcAddress(m, "RENDERDOC_GetAPI"));
      if (!get_api || !get_api(eRENDERDOC_API_Version_1_0_0, reinterpret_cast<void**>(&a))) {
        a = nullptr;
      }
    }
    if (a) REXLOG_INFO("[renderdoc] attached: F11 captures two guest frames");
    return a;
  }();
  if (!api) return;
  static int frames_left = 0;
  static bool key_was_down = false;
  if (frames_left > 0) {
    if (--frames_left == 0) {
      const uint32_t ok = api->EndFrameCapture(nullptr, nullptr);
      REXLOG_INFO("[renderdoc] capture finished (ok={})", ok);
    }
    return;
  }
  // MW12_RDC_FRAME=<n>: capture at guest frame n without a key press (automated runs).
  static const uint64_t auto_frame = [] {
    const char* v = std::getenv("MW12_RDC_FRAME");
    return v && *v ? std::strtoull(v, nullptr, 10) : 0ull;
  }();
  // MW12_REMOTE_INPUT (tools/autotest.ps1, see the SDK's mnk_input_driver.cpp): a new "<sequence> F11" line
  // captures without the window having focus. Read every 15 guest frames.
  static const char* remote_path = std::getenv("MW12_REMOTE_INPUT");
  static unsigned long long remote_sequence = 0;
  bool remote_f11 = false;
  if (remote_path && *remote_path && g_frame_index % 15 == 0) {
    if (FILE* f = std::fopen(remote_path, "r")) {
      unsigned long long sequence = 0;
      char name[16] = {};
      if (std::fscanf(f, "%llu %15s", &sequence, name) == 2 && sequence != remote_sequence) {
        remote_sequence = sequence;
        remote_f11 = std::strcmp(name, "F11") == 0;
      }
      std::fclose(f);
    }
  }
  const bool key_down = (GetAsyncKeyState(VK_F11) & 0x8000) != 0 || remote_f11 ||
                        (auto_frame && g_frame_index == auto_frame);
  if (key_down && !key_was_down) {
    api->StartFrameCapture(nullptr, nullptr);
    frames_left = 2;
    REXLOG_INFO("[renderdoc] capture started");
  }
  key_was_down = key_down;
#endif
}

bool TelemetryEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_TELEMETRY");
    return v && *v;
  }();
  return on;
}

}  // namespace

REX_HOOK_RAW(__imp__VdSwap) {
  static PPCFunc* real = RealImport("__imp__VdSwap");
  FpsTick();
  RenderDocTick();
  if (TelemetryEnabled()) TelemetrySample(ctx, base);
  real(ctx, base);
}

REX_HOOK_RAW(__imp__XamInputGetState) {
  static PPCFunc* real = RealImport("__imp__XamInputGetState");
  const uint32_t user = ctx.r3.u32, state = ctx.r5.u32;
  real(ctx, base);
  if (user == 0 && state && ctx.r3.u32 == 0) {
    auto rd16 = [&](uint32_t a) {
      uint16_t v;
      std::memcpy(&v, base + a, 2);
      return static_cast<uint16_t>(__builtin_bswap16(v));
    };
    const uint32_t g = state + 4;  // X_INPUT_STATE.gamepad
    const uint64_t lo = uint64_t(rd16(g)) | (uint64_t(base[g + 2]) << 16) |
                        (uint64_t(base[g + 3]) << 24) | (uint64_t(rd16(g + 4)) << 32) |
                        (uint64_t(rd16(g + 6)) << 48);
    g_pad_lo.store(lo, std::memory_order_relaxed);
    g_pad_hi.store(uint32_t(rd16(g + 8)) | (uint32_t(rd16(g + 10)) << 16),
                   std::memory_order_relaxed);
  }
}
