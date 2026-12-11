// The game's busy-wait loops sleep briefly per iteration instead of spinning a core.
//
// The profile of gameplay (main thread ~97% of a core) showed two spins that are pure waiting:
//  - frame limiter sub_89630390: polls the kernel millisecond tick (sub_89649DA0, the call that
//    returns to 0x89630428) until the frame's time is due. The tick has 1 ms resolution, so a
//    0.5 ms sleep per poll keeps the timing; the limiter's schedule is cumulative (no drift).
//  - GPU fence wait sub_896670E0: calls sub_89663868 once per iteration (spin hints, timeout
//    bookkeeping) until the GPU passes the fence; a sleep there delays the wake-up <= 0.5 ms.
//  - job wait poll sub_898D6F50: one step of the job system's "wait until done, running jobs meanwhile"
//    loop (sub_898DADF8 and others). With a negative timeout it never sleeps, so the main thread spun
//    there (12% of its samples on the console) on the same three cores as the job workers it waits
//    for: it now yields its core first.
// On the PC this only frees a core; on a 3-core Switch the spins would steal time from the
// audio and job threads. MW12_SPIN_SPIN=1 restores the original spinning (for comparison).
#include <atomic>
#include <bit>
#include <chrono>
#include <string>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/logging.h>
#include <rex/ppc.h>
#include "render/flight.h"

#include <thread>

#include <rex/system/frame_trace.h>
#include <rex/system/guest_fence_signal.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

REXCVAR_DEFINE_INT32(mw12_job_wait_mode, 0, "MW12",
                     "How a job wait step with no sleep gives the core away: 0 yield (sched_yield), 1 yield with core "
                     "migration (Switch), 2 yield to any thread (Switch), 3 sleep 50 us, 4 sleep until a job "
                     "finishes (at most 200 us)");
REXCVAR_DEFINE_INT32(mw12_main_priority, 0, "MW12",
                     "Switch: the game main thread's Horizon priority (0: the guest default 0x3B); applied live once "
                     "a frame");
REXCVAR_DEFINE_INT32(mw12_worker_priority, 0, "MW12",
                     "Switch: the Horizon priority of the game's four job workers (the threads running job "
                     "sub_8997E958; 0: the guest default 0x3B); applied live at their next job");
REXCVAR_DEFINE_INT32(mw12_mixer_priority, 0, "MW12",
                     "Switch: the Horizon priority of the game's audio mixer thread (the one running job "
                     "sub_898A6B18; 0: the guest default 0x3B); applied live at its next job");
REXCVAR_DEFINE_BOOL(mw12_skip_mixer, false, "MW12",
                    "Diagnostic: the audio mixer's job (sub_898A6B18) returns without running (silence) - measures "
                    "what its CPU costs the other threads");
REXCVAR_DEFINE_INT32(mw12_main_cores, 0, "MW12",
                     "Switch: cores the game's main thread may run on (bit mask, 1 = core 0; 0: any of 0-3, as "
                     "before); applied live once a frame");
REXCVAR_DEFINE_INT32(mw12_worker_cores, 0, "MW12",
                     "Switch: cores the game's four job workers may run on (bit mask; 0: any of 0-3); applied live");
REXCVAR_DEFINE_INT32(mw12_mixer_cores, 0, "MW12",
                     "Switch: cores the game's audio mixer thread may run on (bit mask; 0: any of 0-3); applied live");

#if defined(__SWITCH__)
extern "C" bool RexSwitchSetCurrentThreadPriorityOk(int priority);  // sdk/src/core/threading_switch.h
extern "C" uint32_t RexSwitchCurrentThreadHandle();
extern "C" uint64_t RexSwitchThreadCpuNs(uint32_t handle);  // MW12 (mw12_flight)
extern "C" uint32_t svcSetThreadCoreMask(uint32_t handle, int32_t preferred_core, uint32_t affinity_mask);
extern "C" void svcSleepThread(int64_t nano);
#endif

extern "C" void __imp__sub_89649DA0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89663868(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_898D6F50(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_896670E0(PPCContext& __restrict, uint8_t*);

namespace {

constexpr uint32_t kLimiterPollReturn = 0x89630428;

bool SpinSleepEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_SPIN_SPIN");
    return !(v && *v == '1');
  }();
  return on;
}

void SleepMicroseconds(int64_t us) {
#ifdef _WIN32
  // High-resolution waitable timer: sub-millisecond sleeps without changing the global timer
  // resolution.
  thread_local HANDLE timer =
      CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                             TIMER_ALL_ACCESS);
  if (timer) {
    LARGE_INTEGER due;
    due.QuadPart = -us * 10;  // relative, 100 ns units
    if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
      WaitForSingleObject(timer, INFINITE);
      return;
    }
  }
  SwitchToThread();
#else
  std::this_thread::sleep_for(std::chrono::microseconds(us));
#endif
}

std::atomic<uint32_t> g_limiter_sleeps{0}, g_fence_sleeps{0}, g_job_yields{0}, g_fence_waits{0};
std::atomic<uint64_t> g_fence_wait_us{0};  // time inside the D3D GPU fence wait (sub_896670E0)

void CountAndReport(std::atomic<uint32_t>& counter) {
  counter.fetch_add(1, std::memory_order_relaxed);
  // The clock only every 1024 calls: on the console steady_clock::now() is a clock_gettime, and with the job
  // wait yielding thousands of times a second it was 17% of the main thread.
  static std::atomic<uint32_t> calls{0};
  if ((calls.fetch_add(1, std::memory_order_relaxed) & 1023) != 0) {
    return;
  }
  static std::atomic<int64_t> last_report{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  int64_t last = last_report.load(std::memory_order_relaxed);
  if (now - last >= 5 && last_report.compare_exchange_strong(last, now)) {
    if (last != 0) {
      const double secs = double(now - last);
      REXLOG_INFO("[spin] sleeps instead of spinning: frame limiter {:.0f}/s, GPU fence {:.0f}/s, job wait "
                  "yields {:.0f}/s | D3D GPU fence waits {:.0f}/s, {:.0f} ms/s",
                  g_limiter_sleeps.exchange(0) / secs, g_fence_sleeps.exchange(0) / secs,
                  g_job_yields.exchange(0) / secs, g_fence_waits.exchange(0) / secs,
                  double(g_fence_wait_us.exchange(0)) / 1e3 / secs);
    } else {
      g_limiter_sleeps = 0;
      g_fence_sleeps = 0;
      g_job_yields = 0;
    }
  }
}

}  // namespace

// Kernel millisecond tick read ([[0x89300940]+16]); only the frame limiter's poll sleeps.
REX_HOOK_RAW(sub_89649DA0) {
  if (ctx.lr == kLimiterPollReturn && SpinSleepEnabled()) {
    SleepMicroseconds(500);
    CountAndReport(g_limiter_sleeps);
  }
  __imp__sub_89649DA0(ctx, base);
}

// One iteration of the GPU fence wait: until the renderer writes results to guest memory, at most 0.5 ms
// (mw12_fence_wake; fence_signal.cpp), else a fixed 0.5 ms sleep.
REX_HOOK_RAW(sub_89663868) {
  if (SpinSleepEnabled()) {
    thread_local uint64_t seen = 0;
    if (!rex::system::WaitGuestFenceProgress(seen, 500)) {
      SleepMicroseconds(500);
    }
    CountAndReport(g_fence_sleeps);
  }
  __imp__sub_89663868(ctx, base);
}

// Job waits by event (mw12_job_wait_mode 4). The frame timeline in town (2026-11-09) showed the main thread still in
// a job wait 3.4 ms a frame after the job it waited for had ended: each poll step yielded its core to the threads of
// the same priority on that core (job workers, the audio mixer, background threads, all 0x3B since the game's own
// priorities are ignored) and got it back only after their time slice. Here the step sleeps until any job finishes
// (sub_898DA5D0, which runs a job and marks it done, returns; at most 200 us, for completions that do not go through it) and wakes at once when one does.
namespace {
std::mutex g_job_mutex;
std::condition_variable g_job_cv;
std::atomic<uint64_t> g_jobs_finished{0};
std::atomic<int32_t> g_job_waiters{0};
thread_local uint64_t t_jobs_seen = 0;

void JobFinished() {
  g_jobs_finished.fetch_add(1, std::memory_order_release);
  if (g_job_waiters.load(std::memory_order_acquire) > 0) {
    // Under the lock: a waiter that just found no progress is either asleep already or sees the new count.
    { std::lock_guard lock(g_job_mutex); }
    g_job_cv.notify_all();
  }
}

void WaitForJobProgress() {
  if (g_jobs_finished.load(std::memory_order_acquire) == t_jobs_seen) {
    g_job_waiters.fetch_add(1, std::memory_order_acq_rel);
    {
      std::unique_lock lock(g_job_mutex);
      g_job_cv.wait_for(lock, std::chrono::microseconds(200), [] {
        return g_jobs_finished.load(std::memory_order_acquire) != t_jobs_seen;
      });
    }
    g_job_waiters.fetch_sub(1, std::memory_order_acq_rel);
  }
  t_jobs_seen = g_jobs_finished.load(std::memory_order_acquire);
}

thread_local bool t_is_main = false;  // set by the frame limiter, which only the main thread runs

// MW12 (2026-11-16, docs/cpu-path-plan.md stage 0): the flight recorder's main side (render/flight.h). The recorder
// lives in the executable: by export on PC (resolved when this module loads, after the executable), linked directly
// on the Switch. Spans are timed only while its flag is set; main's split is kept by main alone.
#ifdef _WIN32
template <typename T>
T ResolveExe(const char* name) {
  return reinterpret_cast<T>(GetProcAddress(GetModuleHandleW(nullptr), name));
}
const auto g_flight_frame = ResolveExe<decltype(&mw12_flight_main_frame)>("mw12_flight_main_frame");
const std::atomic<int32_t>* const g_flight_flag = [] {
  const auto flag = ResolveExe<decltype(&mw12_flight_flag)>("mw12_flight_flag");
  return flag && g_flight_frame ? flag() : nullptr;
}();
#else
const auto g_flight_frame = &mw12_flight_main_frame;
const std::atomic<int32_t>* const g_flight_flag = mw12_flight_flag();
#endif

inline bool FlightOn() { return g_flight_flag && g_flight_flag->load(std::memory_order_relaxed) != 0; }

inline uint64_t FlightNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

// The calling thread's CPU time (Horizon's tick count; a system call). 0 off the Switch.
inline uint64_t FlightCpuNs() {
#if defined(__SWITCH__)
  thread_local const uint32_t handle = RexSwitchCurrentThreadHandle();
  return handle ? RexSwitchThreadCpuNs(handle) : 0;
#else
  return 0;
#endif
}

inline uint64_t FlightSince(uint64_t now, uint64_t then) { return now >= then ? now - then : 0; }

// Main only.
Mw12FlightMain g_fl_main{};
bool g_fl_frame_on = false;    // the recorder was on at this frame's start
uint64_t g_fl_frame_ns = 0, g_fl_frame_cpu = 0;
uint64_t g_fl_periods = 0;     // what the limiter returned at this frame's start
uint32_t g_fl_wait_depth = 0;  // job waits open on main
// Other threads (job runs).
std::atomic<uint64_t> g_fl_mixer_ns{0}, g_fl_mixer_cpu_ns{0}, g_fl_mixer_runs{0};
std::atomic<uint64_t> g_fl_worker_ns{0}, g_fl_worker_runs{0};
thread_local uint32_t t_fl_job_depth = 0;

// At each limiter return (main): the frame that ends here to the recorder, the next one begins.
void FlightFrameEnd(uint64_t now_ns, uint64_t now_cpu, uint32_t periods) {
  if (!g_flight_frame) {
    return;
  }
  Mw12FlightMain& m = g_fl_main;
  m.version = kMw12FlightVersion;
  m.valid = g_fl_frame_on && g_fl_frame_ns ? 1u : 0u;
  m.wall_ns = g_fl_frame_ns ? FlightSince(now_ns, g_fl_frame_ns) : 0;
  m.cpu_ns = g_fl_frame_cpu && now_cpu ? FlightSince(now_cpu, g_fl_frame_cpu) : 0;
  m.sim_periods = g_fl_periods;
  m.mixer_ns = g_fl_mixer_ns.exchange(0, std::memory_order_relaxed);
  m.mixer_cpu_ns = g_fl_mixer_cpu_ns.exchange(0, std::memory_order_relaxed);
  m.mixer_runs = g_fl_mixer_runs.exchange(0, std::memory_order_relaxed);
  m.worker_jobs_ns = g_fl_worker_ns.exchange(0, std::memory_order_relaxed);
  m.worker_jobs = g_fl_worker_runs.exchange(0, std::memory_order_relaxed);
  g_flight_frame(&m);  // may turn the flag on or off
  m = Mw12FlightMain{};
  g_fl_frame_on = FlightOn();
  g_fl_frame_ns = g_fl_frame_on ? now_ns : 0;
  g_fl_frame_cpu = g_fl_frame_on ? (now_cpu ? now_cpu : FlightCpuNs()) : 0;
  g_fl_periods = periods;
}
}  // namespace

// One step of a job wait (r3 predicate, r4 its argument, r5 sleep in ms when >= 0): with no sleep asked it
// yields the core first, so the job workers it waits for run.
REX_HOOK_RAW(sub_898D6F50) {
  rex::trace::Point(rex::trace::kJobPoll, uint32_t(ctx.lr), uint32_t(ctx.r5.u32));
  if (ctx.r5.s32 < 0 && SpinSleepEnabled()) {
    switch (REXCVAR_GET(mw12_job_wait_mode)) {
#if defined(__SWITCH__)
      case 1:
        svcSleepThread(-1);  // yield, and let the kernel move this thread to another core
        break;
      case 2:
        svcSleepThread(-2);  // yield to any thread
        break;
#endif
      case 3:
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        break;
      case 4:
        WaitForJobProgress();
        break;
      default:
        std::this_thread::yield();
        break;
    }
    CountAndReport(g_job_yields);
  }
  __imp__sub_898D6F50(ctx, base);
}

#if defined(__SWITCH__)
// The game's main thread: its Horizon priority (mw12_main_priority, applied once a frame from the frame limiter,
// which only the main thread runs). The frame timeline (town, 2026-11-09) showed it is the frame's critical path and
// shares cores at the same priority 0x3B with the audio mixer (2.8 ms chunks) and the job workers: in its job waits
// it yields its core to them and gets it back late.
// Placement of the game's key threads (priority and cores), set by each thread itself when its settings change: the
// main thread from the frame limiter (only it runs that), a job worker at its next worker job (sub_8997E958), the
// audio mixer at its next mixing job (sub_898A6B18). On the Xbox 360 the game gave the main thread and its four
// workers hardware threads of their own (0; 1, 2, 3, 5) and the mixer another (4); here they share three cores at
// one priority (0x3B) with background threads, and Horizon queues a woken thread on its last core even when another
// core is free.
struct Placement {
  int32_t priority = 0;
  int32_t cores = 0;
};

void ApplyPlacement(const char* role, Placement& applied, int32_t priority_asked, int32_t cores_asked) {
  if (priority_asked != applied.priority) {
    applied.priority = priority_asked;
    const int32_t priority = priority_asked ? priority_asked : 0x3B;
    const bool ok = RexSwitchSetCurrentThreadPriorityOk(priority);
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
      REXLOG_INFO("[spin] {} priority {:#x}: {}", role, priority, ok ? "set" : "FAILED");
    }
  }
  if (cores_asked != applied.cores) {
    applied.cores = cores_asked;
    const uint32_t mask = cores_asked ? uint32_t(cores_asked) & 0xF : 0xF;
    // Preferred core -1: none (the kernel may run it on any core of the mask).
    const uint32_t rc = mask ? svcSetThreadCoreMask(RexSwitchCurrentThreadHandle(), -1, mask) : 1;
    static std::atomic<uint32_t> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
      REXLOG_INFO("[spin] {} cores {:X}: {}", role, mask, rc == 0 ? "set" : fmt::format("FAILED {:X}", rc));
    }
  }
}

void ApplyMainPriority() {
  static Placement applied;
  ApplyPlacement("main thread", applied, REXCVAR_GET(mw12_main_priority), REXCVAR_GET(mw12_main_cores));
}

void ApplyWorkerPriority() {
  thread_local Placement applied;
  ApplyPlacement("job worker", applied, REXCVAR_GET(mw12_worker_priority), REXCVAR_GET(mw12_worker_cores));
}

void ApplyMixerPlacement() {
  thread_local Placement applied;
  ApplyPlacement("audio mixer", applied, REXCVAR_GET(mw12_mixer_priority), REXCVAR_GET(mw12_mixer_cores));
}
#endif

// The D3D GPU fence wait as a whole (its iterations are sub_89663868 above): how long the game's threads wait for
// the renderer, per second in the [spin] report. The first calls are logged with their arguments.
REX_HOOK_RAW(sub_896670E0) {
  const auto start = std::chrono::steady_clock::now();
  const uint32_t r3 = ctx.r3.u32, r4 = ctx.r4.u32, r5 = ctx.r5.u32, lr = uint32_t(ctx.lr);
  // MW12 (mw12_flight): main's fence waits (outside job waits, which count whole: main's split stays exclusive).
  // Wall only: their CPU was 0.09 ms a frame (stage 0, flight_old1) for ~100 svc reads (~50 waits), most of the
  // recorder's 0.33-0.42 fps cost; main_fence_cpu stays 0 and main_own_cpu carries it.
  const bool flight = t_is_main && g_fl_wait_depth == 0 && FlightOn();
  {
    rex::trace::Span span(rex::trace::kFenceWait, lr, r4);
    __imp__sub_896670E0(ctx, base);
  }
  const auto took = std::chrono::steady_clock::now() - start;
  if (flight) {
    g_fl_main.fence_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(took).count());
    ++g_fl_main.fences;
  }
  const uint64_t us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(took).count());
  g_fence_waits.fetch_add(1, std::memory_order_relaxed);
  g_fence_wait_us.fetch_add(us, std::memory_order_relaxed);
  static std::atomic<uint32_t> logged{0};
  if (us > 1000 && logged.fetch_add(1, std::memory_order_relaxed) < 12) {
    REXLOG_INFO("[spin] D3D fence wait {} us: r3 {:08X} r4 {:08X} r5 {:08X} lr {:08X}", us, r3, r4, r5, lr);
  }
}

// Frame timeline spans (frame_trace.h) on the game's frame limiter, its job waits and its job runs.
extern "C" void __imp__sub_89630390(PPCContext& __restrict, uint8_t*);
// Off by the user's decision 2026-11-23: 1/30 s steps break the car's collisions (wheel sinks, clips into fences),
// and physics substeps inside them did not fix it (docs/experiments.md 2026-11-23).
REXCVAR_DEFINE_BOOL(mw12_sim_30hz, false, "MW12",
                    "Experiment: the game's own slow-frame path (steps of 1/30 s) is forced on and the elapsed period "
                    "count is rounded to an even number (with a carry, so the game speed stays exact)");

namespace {
uint32_t LoadBE32(const uint8_t* base, uint32_t addr) {
  return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + addr));
}
uint64_t LoadBE64(const uint8_t* base, uint32_t addr) {
  return __builtin_bswap64(*reinterpret_cast<const uint64_t*>(base + addr));
}
void StoreBE32(uint8_t* base, uint32_t addr, uint32_t v) {
  *reinterpret_cast<uint32_t*>(base + addr) = __builtin_bswap32(v);
}

}  // namespace

// Live traffic density: sub_8920F940(r3 = Traffic object T) runs at the start of every traffic update and computes the
// effective density float at T+0xA3080 (= T+0xA3078 * T+0xA3070). The spawn code reads it (0 = no spawns, the spawn
// interval is inversely proportional to it), so scaling it after the call changes how much traffic is spawned.
extern "C" void __imp__sub_8920F940(PPCContext& __restrict, uint8_t*);
REXCVAR_DEFINE_DOUBLE(mw12_traffic_scale, 1.0, "MW12",
                      "Traffic density multiplier (0.5-1.0, 1.0 = unchanged): scales the effective density the game "
                      "computes at the start of each traffic update");

REX_HOOK_RAW(sub_8920F940) {
  const uint32_t traffic = ctx.r3.u32;
  __imp__sub_8920F940(ctx, base);
  static double last_logged = 1.0;
  static uint32_t calls = 0;
  double scale = REXCVAR_GET(mw12_traffic_scale);
  if (!(scale >= 0.5)) scale = 0.5;
  if (scale > 1.0) scale = 1.0;
  if (scale != last_logged) {
    REXLOG_INFO("[traffic] density scale {}", scale);
    last_logged = scale;
  }
  const bool apply = scale != 1.0 && traffic;
  float before = 0.0f;
  float after = 0.0f;
  if (traffic) {
    const uint32_t raw = LoadBE32(base, traffic + 0xA3080);
    std::memcpy(&before, &raw, sizeof(before));
    after = apply ? float(before * scale) : before;
    if (apply) {
      uint32_t out;
      std::memcpy(&out, &after, sizeof(out));
      StoreBE32(base, traffic + 0xA3080, out);
    }
  }
  if (++calls % 600 == 0) {
    REXLOG_INFO("[traffic] density unscaled {} scaled {} (calls {})", before, after, calls);
  }
}

REX_HOOK_RAW(sub_89630390) {
  t_is_main = true;
#if defined(__SWITCH__)
  ApplyMainPriority();
#endif
  // MW12 (mw12_flight): the limiter's call is part of main's split; its return ends main's frame (after the trace
  // span below has closed: destroyed in reverse order).
  struct FlightEnd {
    PPCContext& ctx;
    bool timed;
    uint64_t ns, cpu;
    ~FlightEnd() {
      const uint64_t now_ns = FlightNowNs();
      const uint64_t now_cpu = timed || FlightOn() ? FlightCpuNs() : 0;
      if (timed) {
        g_fl_main.limiter_ns += FlightSince(now_ns, ns);
        g_fl_main.limiter_cpu_ns += FlightSince(now_cpu, cpu);
      }
      FlightFrameEnd(now_ns, now_cpu, ctx.r3.u32);  // the period count the game is given (after the rounding)
    }
  };
  const bool flight = g_fl_frame_on && FlightOn();
  FlightEnd flight_end{ctx, flight, flight ? FlightNowNs() : 0, flight ? FlightCpuNs() : 0};
  rex::trace::Span span(rex::trace::kLimiter, uint32_t(ctx.lr));
  static uint64_t calls = 0, sum_ret = 0, sum_ret2 = 0, sum_60c = 0, sum_608 = 0, no_apath = 0;
  static uint32_t carry = 0;
  static bool have_orig = false, first = true;
  static uint8_t orig = 0;
  const uint32_t L = ctx.r3.u32, out_addr = ctx.r6.u32;
  const uint32_t obj = L - 0x5FC5C0;
  const bool on = REXCVAR_GET(mw12_sim_30hz);
  if (first) {
    first = false;
    REXLOG_INFO("[sim30] obj {:08X} L {:08X} byte[+204] {} bytes[+5FC628..2B] {} {} {} {} int[+5FC610] {} int[+268] {} "
                "period(L+32) {} min {} max {}",
                obj, L, *(base + obj + 204), *(base + obj + 0x5FC628), *(base + obj + 0x5FC629),
                *(base + obj + 0x5FC62A), *(base + obj + 0x5FC62B), int32_t(LoadBE32(base, obj + 0x5FC610)),
                int32_t(LoadBE32(base, obj + 268)), int64_t(LoadBE64(base, L + 32)), ctx.r4.s32, ctx.r5.s32);
  }
  if (calls > 0) {  // what the previous call's frame was given
    sum_60c += LoadBE32(base, obj + 0x5FC60C);
    sum_608 += LoadBE32(base, obj + 0x5FC608);
  }
  if (*(base + obj + 204) == 0) ++no_apath;
  uint8_t* flag = base + obj + 0x5FC62A;
  if (on) {
    if (!have_orig) {
      have_orig = true;
      orig = *flag;
    }
    *flag = 1;
  } else if (have_orig) {
    *flag = orig;
    have_orig = false;
    carry = 0;
  }
  __imp__sub_89630390(ctx, base);
  const int32_t ret = ctx.r3.s32;
  int32_t ret2 = ret;
  if (on) {
    const uint32_t total = uint32_t(ret) + carry;
    ret2 = int32_t(total & ~1u);
    carry = total & 1u;
    if (ret2 < 2) {
      ret2 = 2;
      carry = 0;
    }
    ctx.r3.u64 = uint64_t(uint32_t(ret2));
    if (out_addr) {  // the sim clock increment keeps its difference to the step count
      const int32_t out = int32_t(LoadBE32(base, out_addr));
      StoreBE32(base, out_addr, uint32_t(out + (ret2 - ret)));
    }
  }
  ++calls;
  sum_ret += uint32_t(ret);
  sum_ret2 += uint32_t(ret2);
  if (calls % 600 == 0) {
    const double n = 600.0;
    REXLOG_INFO("[sim30] calls {} on {} avg ret {:.3f} avg ret' {:.3f} avg [5FC60C] {:.3f} avg [5FC608] {:.3f} "
                "frames with byte[+204]==0: {}",
                calls, on, sum_ret / n, sum_ret2 / n, sum_60c / n, sum_608 / n, no_apath);
    sum_ret = sum_ret2 = sum_60c = sum_608 = no_apath = 0;
  }
}

extern "C" void __imp__sub_898DADF8(PPCContext& __restrict, uint8_t*);
// sub_898DADF8(handle, ...): waits until the job [handle+4] is done, running other jobs meanwhile.
REX_HOOK_RAW(sub_898DADF8) {
  const bool on = rex::trace::Active();
  if (on) {
    const uint32_t handle = ctx.r3.u32;
    const uint32_t job = handle ? __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + handle + 4)) : 0;
    rex::trace::detail::Record(rex::trace::kJobWait, 'B', handle, job);
  }
  // MW12 (mw12_flight): main's outermost job waits (the jobs it runs meanwhile count in the wait).
  const bool flight = t_is_main && g_fl_wait_depth == 0 && FlightOn();
  const uint64_t flight_ns = flight ? FlightNowNs() : 0, flight_cpu = flight ? FlightCpuNs() : 0;
  if (t_is_main) ++g_fl_wait_depth;
  __imp__sub_898DADF8(ctx, base);
  if (t_is_main) --g_fl_wait_depth;
  if (flight) {
    g_fl_main.jobwait_ns += FlightSince(FlightNowNs(), flight_ns);
    g_fl_main.jobwait_cpu_ns += FlightSince(FlightCpuNs(), flight_cpu);
    ++g_fl_main.jobwaits;
  }
  if (on) rex::trace::detail::Record(rex::trace::kJobWait, 'E', 0, 0);
}

#if !MW12_DIAGNOSTICS  // the diagnostic build counts job runs in hawaii_overrides.cpp
// sub_898D8AC8(job, ...) runs the job function [job+24].
extern "C" void __imp__sub_898D8AC8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D8AC8) {
  const uint32_t fn = __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + ctx.r3.u32 + 24));
#if defined(__SWITCH__)
  if (fn == 0x8997E958 && !t_is_main) {  // the workers' own job: this thread is one of the four
    ApplyWorkerPriority();
  } else if (fn == 0x898A6B18 && !t_is_main) {  // the audio mixer's job
    ApplyMixerPlacement();
  }
#endif
  if (fn == 0x898A6B18 && REXCVAR_GET(mw12_skip_mixer)) return;  // diagnostic: silence the mixer
  const bool on = rex::trace::Active();
  if (on) {
    rex::trace::detail::Record(rex::trace::kJob, 'B', fn, ctx.r3.u32);
  }
  // MW12 (mw12_flight): job runs by thread (outermost), wall; CPU time for the mixer only (a system call each side).
  const bool flight = t_fl_job_depth == 0 && FlightOn();
  const bool mixer = flight && fn == 0x898A6B18 && !t_is_main;
  const uint64_t flight_ns = flight ? FlightNowNs() : 0, flight_cpu = mixer ? FlightCpuNs() : 0;
  ++t_fl_job_depth;
  __imp__sub_898D8AC8(ctx, base);
  --t_fl_job_depth;
  if (flight) {
    const uint64_t took = FlightSince(FlightNowNs(), flight_ns);
    if (t_is_main) {
      g_fl_main.main_jobs_ns += took;
      ++g_fl_main.main_jobs;
      if (g_fl_wait_depth) g_fl_main.main_jobs_in_wait_ns += took;
    } else if (mixer) {
      g_fl_mixer_ns.fetch_add(took, std::memory_order_relaxed);
      g_fl_mixer_cpu_ns.fetch_add(FlightSince(FlightCpuNs(), flight_cpu), std::memory_order_relaxed);
      g_fl_mixer_runs.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_fl_worker_ns.fetch_add(took, std::memory_order_relaxed);
      g_fl_worker_runs.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (on) rex::trace::detail::Record(rex::trace::kJob, 'E', 0, 0);
}

// sub_898DA5D0(job, ...): runs a job (sub_898D8AC8), then marks it done (atomic updates of its counters), starts its
// continuation and returns its node to the free list. A waiter can see the job done only after this returns: the
// trace showed the main thread polling 20 us after sub_898D8AC8 returned, still finding it not done.
extern "C" void __imp__sub_898DA5D0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898DA5D0) {
  __imp__sub_898DA5D0(ctx, base);
  JobFinished();
}

// Job creation sub_898D9718(..., r5 descriptor): returns a handle whose [+4] is the new job.
extern "C" void __imp__sub_898D9718(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D9718) {
  const uint32_t desc = ctx.r5.u32;
  __imp__sub_898D9718(ctx, base);
  if (rex::trace::Active() && ctx.r3.u32) {
    rex::trace::detail::Record(rex::trace::kJobCreate, 'P',
                               __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + ctx.r3.u32 + 4)), desc);
  }
}
#endif

