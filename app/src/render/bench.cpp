// MW12 renderer: in-game A/B benchmark (--mw12_bench).
//
// One console run compares several settings: the plan is a list of phases, each a label, a length and the cvars it
// sets ("A:30;B:30:mw12_barrier_narrow=true;A2:30"). It starts once the 3D scene has run 300 frames (2000+ draws),
// so the player loads the save and stands still for the whole plan. Each phase starts from the values the cvars had
// before the benchmark, then applies its own; at the end everything is put back.
//
// Phases are whole 10 s periods. On the console the profiler calls BenchPeriod at the end of each report period and
// prints the returned label in the next period's header ("mode: bench B"), so the per-thread CPU of rex_perfil.log
// splits by phase exactly. The log gets one line per phase: fps, GPU time a frame, share of frames over 34.5 / 40 ms
// and the longest frame.

#include "bench.h"

#include <chrono>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>

REXCVAR_DEFINE_STRING(mw12_bench, "", "MW12",
                      "MW12 renderer: in-game A/B benchmark plan, phases separated by ';', each "
                      "'label:seconds[:cvar=value,cvar=value]' (seconds rounded to 10 s periods), e.g. "
                      "'A:30;B:30:mw12_barrier_narrow=true;A2:30'. Starts after 300 frames of the 3D scene; "
                      "the log gets a [bench] line per phase and rex_perfil.log labels each period. "
                      "clock_cpu/clock_gpu/clock_mem=MHz set the console's clocks for a phase (clock sweeps)");

#if defined(__SWITCH__)
extern "C" void RexSwitchPerfSetPeriodHook(const char* (*hook)(void));
extern "C" int RexSwitchBenchClock(int module, int mhz);
#endif

namespace mw12::render {

namespace {

using Clock = std::chrono::steady_clock;

struct Phase {
  std::string label;
  std::string settings_text;
  uint32_t periods = 1;
  std::vector<std::pair<std::string, std::string>> settings;
};

struct Totals {
  uint64_t frames = 0, over33 = 0, over40 = 0;
  double max_ms = 0.0;
  uint64_t gpu_ns_start = 0;
  Clock::time_point start;
};

std::mutex g_mutex;
std::vector<Phase> g_plan;
int g_phase = -1;  // -1: waiting for the 3D scene
uint32_t g_periods_left = 0;
bool g_done = false, g_scene = false;
std::map<std::string, std::string> g_originals;
std::string g_label;  // the label the profiler prints (kept alive between calls)
Totals g_totals;
Clock::time_point g_last_swap;
uint64_t g_gpu_ns = 0;

std::vector<Phase> Parse(const std::string& text) {
  std::vector<Phase> plan;
  size_t at = 0;
  while (at < text.size()) {
    size_t end = text.find(';', at);
    if (end == std::string::npos) end = text.size();
    const std::string item = text.substr(at, end - at);
    at = end + 1;
    if (item.empty()) continue;
    Phase phase;
    const size_t c1 = item.find(':');
    phase.label = item.substr(0, c1);
    if (c1 != std::string::npos) {
      const size_t c2 = item.find(':', c1 + 1);
      const int seconds = std::atoi(item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1).c_str());
      phase.periods = uint32_t(std::max(1, (seconds + 5) / 10));
      if (c2 != std::string::npos) {
        phase.settings_text = item.substr(c2 + 1);
        size_t s = 0;
        while (s < phase.settings_text.size()) {
          size_t e = phase.settings_text.find(',', s);
          if (e == std::string::npos) e = phase.settings_text.size();
          const std::string kv = phase.settings_text.substr(s, e - s);
          const size_t eq = kv.find('=');
          if (eq != std::string::npos) phase.settings.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
          s = e + 1;
        }
      }
    }
    plan.push_back(std::move(phase));
  }
  return plan;
}

// Clock settings of a phase (MHz, on the console through the clock sysmodule's override): clock_cpu, clock_gpu,
// clock_mem. A phase without one runs at the clocks the sysmodule chooses.
int ClockModule(const std::string& name) {
  if (name == "clock_cpu") return 0;
  if (name == "clock_gpu") return 1;
  if (name == "clock_mem") return 2;
  return -1;
}

bool g_clock_set[3] = {};

void SetClock(int module, int mhz) {
#if defined(__SWITCH__)
  if (!RexSwitchBenchClock(module, mhz)) {
    REXLOG_WARN("[bench] clock module {} to {} MHz not applied (no clock sysmodule?)", module, mhz);
    return;
  }
#endif
  g_clock_set[module] = mhz != 0;
}

// Back to the values from before the benchmark, then this phase's (g_mutex held).
void Apply(const Phase* phase) {
  for (const auto& [name, value] : g_originals) {
    rex::cvar::SetFlagByName(name, value);
  }
  bool wanted[3] = {};
  if (phase) {
    for (const auto& [name, value] : phase->settings) {
      const int module = ClockModule(name);
      if (module >= 0) {
        wanted[module] = true;
        SetClock(module, std::atoi(value.c_str()));
      }
    }
  }
  for (int m = 0; m < 3; ++m) {
    if (g_clock_set[m] && !wanted[m]) SetClock(m, 0);
  }
  if (!phase) return;
  for (const auto& [name, value] : phase->settings) {
    if (ClockModule(name) >= 0) continue;
    if (!g_originals.count(name)) g_originals[name] = rex::cvar::GetFlagByName(name);
    if (!rex::cvar::SetFlagByName(name, value)) {
      REXLOG_WARN("[bench] {} = {} not applied (unknown, invalid or not changeable at runtime)", name, value);
    }
  }
}

void StartPhase() {
  const Phase& phase = g_plan[size_t(g_phase)];
  Apply(&phase);
  g_periods_left = phase.periods;
  g_totals = Totals();
  g_totals.start = Clock::now();
  g_totals.gpu_ns_start = g_gpu_ns;
  g_last_swap = g_totals.start;
  g_label = "bench " + phase.label;
  REXLOG_INFO("[bench] phase {} starts: {} s{}{}", phase.label, phase.periods * 10,
              phase.settings_text.empty() ? "" : ", ", phase.settings_text);
}

void EndPhase() {
  const Phase& phase = g_plan[size_t(g_phase)];
  const double seconds = std::chrono::duration<double>(Clock::now() - g_totals.start).count();
  const uint64_t frames = std::max<uint64_t>(1, g_totals.frames);
  REXLOG_INFO("[bench] phase {} ({}): {:.0f} s, {:.2f} fps, GPU busy {:.1f} ms a frame, frames over 34.5 ms "
              "{:.0f} %, over 40 ms {:.0f} %, longest {:.0f} ms",
              phase.label, phase.settings_text.empty() ? "as configured" : phase.settings_text, seconds,
              double(g_totals.frames) / seconds, double(g_gpu_ns - g_totals.gpu_ns_start) / 1e6 / double(frames),
              100.0 * double(g_totals.over33) / double(frames), 100.0 * double(g_totals.over40) / double(frames),
              g_totals.max_ms);
}

// The end of a 10 s period: the label of the next one (nullptr: none).
const char* BenchPeriod() {
  std::lock_guard lock(g_mutex);
  if (g_plan.empty() || g_done) return nullptr;
  if (g_phase < 0) {
    if (!g_scene) return "bench: waiting for the 3D scene";
    g_phase = 0;
    StartPhase();
    return g_label.c_str();
  }
  if (--g_periods_left > 0) return g_label.c_str();
  EndPhase();
  if (size_t(++g_phase) >= g_plan.size()) {
    Apply(nullptr);
    g_done = true;
    REXLOG_INFO("[bench] done: settings back as they were");
    return nullptr;
  }
  StartPhase();
  return g_label.c_str();
}

}  // namespace

void BenchStart() {
  {
    std::lock_guard lock(g_mutex);
    g_plan = Parse(REXCVAR_GET(mw12_bench));
    if (g_plan.empty()) return;
    std::string text;
    for (const Phase& p : g_plan) text += fmt::format(" {}:{}s", p.label, p.periods * 10);
    REXLOG_INFO("[bench] plan:{} (starts after 300 frames of the 3D scene)", text);
  }
#if defined(__SWITCH__)
  RexSwitchPerfSetPeriodHook(&BenchPeriod);
#else
  std::thread([]() {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::seconds(10));
      BenchPeriod();
      std::lock_guard lock(g_mutex);
      if (g_done) return;
    }
  }).detach();
#endif
}

void BenchOnSwap(uint64_t heavy_frames, uint64_t gpu_busy_ns) {
  std::lock_guard lock(g_mutex);
  if (g_plan.empty() || g_done) return;
  g_gpu_ns = gpu_busy_ns;
  g_scene = g_scene || heavy_frames >= 300;
  if (g_phase < 0) return;
  const Clock::time_point now = Clock::now();
  const double ms = std::chrono::duration<double, std::milli>(now - g_last_swap).count();
  g_last_swap = now;
  ++g_totals.frames;
  g_totals.over33 += ms > 34.5;  // past the 30 fps cap and its jitter
  g_totals.over40 += ms > 40.0;
  g_totals.max_ms = std::max(g_totals.max_ms, ms);
}

}  // namespace mw12::render
