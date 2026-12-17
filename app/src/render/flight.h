// MW12 (2026-11-16, docs/cpu-path-plan.md stage 0): the flight recorder on the old PM4 renderer, one row per main
// game frame in a ring of the last 4096 frames, dumped on request to <log dir>/flight.csv ("[mw12-flight] wrote" line;
// read by tools/switch/flight.py).
//
// A row is one main thread frame: from one return of the frame limiter (sub_89630390, once a frame on main) to the
// next. Its columns:
//  - main: wall and CPU of the frame, split into the limiter call, the D3D fence waits (sub_896670E0) and the job
//    waits (sub_898DADF8, outermost only; the jobs main runs inside them count in the wait), the rest is main's own
//    code; preemption = own wall - own CPU (Horizon gives no ready time). Jobs main ran (all, and inside waits), wall.
//  - sim_periods: the period count the limiter returned at the frame's start (1/60 s units; with mw12_sim_30hz the
//    game runs half as many 1/30 s steps).
//  - the renderer threads and the GPU over the same wall window (not by guest frame: the ring and record threads
//    run a frame or two behind main): ring busy (ExecuteRing) and CPU, guest swaps the ring saw, record busy (packet
//    spans) and CPU, GPU busy of the submissions whose times came back in the window (deko3d timestamps, read when a
//    slot is reused: lags by the frames in flight).
//  - the audio mixer job (sub_898A6B18) wall and CPU, other jobs on the non-main threads (wall, outermost).
// The game DLL's hooks (spin_waits.cpp) reach the executable's recorder by export on PC and directly on the Switch.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define MW12_FLIGHT_EXPORT __declspec(dllexport)
#else
#define MW12_FLIGHT_EXPORT
#endif

extern "C" {
// Main's frame, ns unless named. version = kMw12FlightVersion; valid = 0 when the recorder was off at the frame's
// start (its split is incomplete).
struct Mw12FlightMain {
  uint32_t version, valid;
  uint64_t wall_ns, cpu_ns;
  uint64_t limiter_ns, limiter_cpu_ns;
  uint64_t fence_ns, fence_cpu_ns, fences;
  uint64_t jobwait_ns, jobwait_cpu_ns, jobwaits;
  uint64_t main_jobs_ns, main_jobs_in_wait_ns, main_jobs;
  uint64_t sim_periods;
  uint64_t mixer_ns, mixer_cpu_ns, mixer_runs;
  uint64_t worker_jobs_ns, worker_jobs;
};
constexpr uint32_t kMw12FlightVersion = 1;

// Non-zero while recording: the hooks time their spans only then.
MW12_FLIGHT_EXPORT const std::atomic<int32_t>* mw12_flight_flag();
// Main, at each limiter return (also while off: it polls mw12_flight / mw12_flight_dump).
MW12_FLIGHT_EXPORT void mw12_flight_main_frame(const Mw12FlightMain* frame);
}

namespace mw12::render::flight {
// Executable side, fed by the renderer's threads (monotonic, never reset).
extern std::atomic<bool> g_on;                    // == *mw12_flight_flag() != 0
extern std::atomic<bool> g_running;               // the old renderer's ring thread runs
extern std::atomic<uint64_t> g_ring_busy_ns;      // ring thread, ExecuteRing
extern std::atomic<uint64_t> g_record_busy_ns;    // record thread, spans with packets queued
extern std::atomic<uint64_t> g_gpu_busy_ns;       // deko3d submission times as they come back
extern std::atomic<uint32_t> g_ring_handle;       // real thread handles (Switch), for their CPU time
extern std::atomic<uint32_t> g_record_handle;
#if defined(MW12_DEKO3D)
enum class TestProfile : int32_t { Config, Control, Readback, Verify, Geometry, TextureConstants, BakedPipeline };
extern std::atomic<TestProfile> g_test_profile;

inline int TestSetting(int configured, TestProfile candidate, int verify = 0) {
  const auto profile = g_test_profile.load(std::memory_order_relaxed);
  if (profile == TestProfile::Config) return configured;
  if (profile == TestProfile::Verify) return verify;
  return profile == candidate;
}

struct OverlayStats {
  std::array<float, 96> frame_ms{};
  size_t next = 0, count = 0;
  float main_cpu = 0, job_wait = 0, fence_wait = 0, limiter = 0;
  float ring_cpu = 0, record_cpu = 0, gpu_busy = 0, mixer_cpu = 0, sim_periods = 0;
};
void SetOverlayEnabled(bool enabled);
bool ReadOverlay(OverlayStats& stats);
void SetTestProfile(TestProfile profile);
void DumpTestFlight();
#endif
}  // namespace mw12::render::flight
