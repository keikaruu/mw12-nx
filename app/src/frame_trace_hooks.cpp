// Frame timeline (rex/system/frame_trace.h): spans on the stages of the game's main-thread frame, so a capture
// shows where the main thread's own time goes (it is the critical path in town: ~36 ms of its own code a frame).
// The functions come from the main thread's stack samples on the console (rex_perfil.log, town, 2026-11-09):
//   sub_890E37F8 frame -> sub_890E2C48 (update: sub_89232E50 ...) then sub_890DBE48 (render submission ...).
// Each hook is one relaxed load while no capture runs.
#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/ppc.h>
#include <rex/system/frame_trace.h>

#if defined(__SWITCH__)
extern "C" uint32_t RexSwitchCurrentThreadHandle();
extern "C" uint64_t RexSwitchThreadCpuNs(uint32_t handle);
#elif defined(_WIN32)
#include <windows.h>
#endif

REXCVAR_DEFINE_BOOL(mw12_sequential_trace_cpu, false, "MW12",
                    "Add main-thread CPU attribution to the sequential update in a frame capture");
REXCVAR_DEFINE_BOOL(mw12_sequential_trace_acc28_children, false, "MW12",
                    "Measure calls below 893ACC28 during sequential update CPU captures");
REXCVAR_DEFINE_BOOL(mw12_sequential_trace_af0_jobs, false, "MW12",
                    "Measure the queue and observed job body below 89240AF0 in ACC28 CPU captures");
#if defined(_WIN32)
REXCVAR_DECLARE(int32_t, mw12_frame_trace);
REXCVAR_DEFINE_INT32(mw12_sequential_trace_pc_after_steps, 0, "MW12",
                     "Arm an eight-frame timeline after this many sequential update calls on PC");
REXCVAR_DEFINE_BOOL(mw12_sequential_trace_pc_job_variants, false, "MW12",
                    "Census job variants and work sizes during AF0 CPU captures on PC");
#endif

#define MW12_TRACE_FUNC(addr)                                           \
  extern "C" void __imp__sub_##addr(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(sub_##addr) {                                            \
    rex::trace::Span span(rex::trace::kFunc, 0x##addr##u);              \
    __imp__sub_##addr(ctx, base);                                       \
  }

// The frame and its two halves.
MW12_TRACE_FUNC(890E37F8)
MW12_TRACE_FUNC(890E2C48)
MW12_TRACE_FUNC(890DBE48)
// Children of the update (sub_890E2C48), by sample share.
MW12_TRACE_FUNC(89232E50)
MW12_TRACE_FUNC(8919B850)
MW12_TRACE_FUNC(891194A8)
MW12_TRACE_FUNC(894FDC10)
MW12_TRACE_FUNC(8917D538)
MW12_TRACE_FUNC(891C8D48)
MW12_TRACE_FUNC(891F9790)
MW12_TRACE_FUNC(8919B510)
MW12_TRACE_FUNC(89232AB0)
MW12_TRACE_FUNC(89118E58)
MW12_TRACE_FUNC(8917E938)
MW12_TRACE_FUNC(891C9DE0)
// Children of sub_89232E50.
MW12_TRACE_FUNC(89230540)
MW12_TRACE_FUNC(89232D58)
MW12_TRACE_FUNC(8921C590)
// Work and waits inside sub_892C0D20, once per simulation step.
MW12_TRACE_FUNC(892AC3F0)
// The two producers under sub_89230540 and their common job submission.
MW12_TRACE_FUNC(8920AA28)
MW12_TRACE_FUNC(8922F018)
MW12_TRACE_FUNC(89209530)
// The worker callback sub_89989E78 dispatches to one of these two bodies.
MW12_TRACE_FUNC(8998C438)
// Children of the render half (sub_890DBE48).
MW12_TRACE_FUNC(894B9FD0)
MW12_TRACE_FUNC(89119308)
MW12_TRACE_FUNC(89114EF8)
MW12_TRACE_FUNC(894BBDC0)

namespace {

constexpr uint32_t kSequentialTraceCalibration = 0x4D324341;  // M2CA
constexpr uint32_t kSequentialTraceCalibrationBatch = 0x4D324342;  // M2CB
thread_local bool g_sequential_trace = false;
thread_local bool g_acc28_children = false;
thread_local bool g_af0_jobs = false;

uint64_t SequentialCpuClock() {
#if defined(__SWITCH__)
  thread_local const uint32_t handle = RexSwitchCurrentThreadHandle();
  return handle ? RexSwitchThreadCpuNs(handle) : 0;
#elif defined(_WIN32)
  ULONG64 cycles = 0;
  return QueryThreadCycleTime(GetCurrentThread(), &cycles) ? cycles : 0;
#else
  return 0;
#endif
}

// Keep the regular func span layout; an end payload of zero means no CPU sample.
// The remaining values encode elapsed Switch nanoseconds or Windows thread cycles plus one.
class SequentialTraceSpan {
 public:
  explicit SequentialTraceSpan(uint32_t address, uint32_t payload = 0) {
    rex::trace::detail::Record(rex::trace::kFunc, 'B', address, payload);
    cpu_start_ = SequentialCpuClock();
  }
  ~SequentialTraceSpan() {
    const uint64_t end = SequentialCpuClock();
    const uint64_t elapsed = end - cpu_start_;
    const uint32_t payload = cpu_start_ && end >= cpu_start_ && elapsed < UINT32_MAX
                                 ? static_cast<uint32_t>(elapsed) + 1
                                 : 0;
    rex::trace::detail::Record(rex::trace::kFunc, 'E', 0, payload);
  }
  SequentialTraceSpan(const SequentialTraceSpan&) = delete;
  SequentialTraceSpan& operator=(const SequentialTraceSpan&) = delete;

 private:
  uint64_t cpu_start_;
};

class SequentialTraceScope {
 public:
  explicit SequentialTraceScope(bool& enabled) : enabled_(enabled), previous_(enabled) { enabled_ = true; }
  ~SequentialTraceScope() { enabled_ = previous_; }

 private:
  bool& enabled_;
  bool previous_;
};

thread_local uint32_t traced_update_job = 0;

uint32_t GuestWord(const uint8_t* base, uint32_t address) {
  return __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + address));
}

void MarkUpdateJob(uint8_t* base, uint32_t job, uint32_t stage) {
  if (job && GuestWord(base, job + 24) == 0x89989E78) {
    rex::trace::detail::Record(rex::trace::kMark, 'P', stage, job);
  }
}

}  // namespace

extern "C" void __imp__sub_892C0D20(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_892C0D20) {
#if defined(_WIN32)
  // This function is called by the main update in gameplay state. Do not arm at process startup.
  static int32_t steps_to_capture = REXCVAR_GET(mw12_sequential_trace_pc_after_steps);
  if (steps_to_capture > 0 && --steps_to_capture == 0) {
    REXCVAR_SET(mw12_frame_trace, 8);
  }
#endif
  thread_local bool calibration_pending = true;
  if (rex::trace::Active() && REXCVAR_GET(mw12_sequential_trace_cpu)) {
    // Measure both clocks and the span writer on an empty body. Keep these out of the parent span.
    if (calibration_pending) {
      SequentialTraceSpan batch(kSequentialTraceCalibrationBatch);
      for (int i = 0; i < 8; ++i) {
        SequentialTraceSpan calibration(kSequentialTraceCalibration);
      }
      calibration_pending = false;
    }
    SequentialTraceScope scope(g_sequential_trace);
    SequentialTraceSpan span(0x892C0D20);
    __imp__sub_892C0D20(ctx, base);
    return;
  }
  calibration_pending = true;
  rex::trace::Span span(rex::trace::kFunc, 0x892C0D20);
  __imp__sub_892C0D20(ctx, base);
}

#define MW12_SEQUENTIAL_CHILD(addr, legacy_span)                                  \
  extern "C" void __imp__sub_##addr(PPCContext& __restrict, uint8_t*);               \
  REX_HOOK_RAW(sub_##addr) {                                                      \
    if (g_sequential_trace) {                                                     \
      SequentialTraceSpan span(0x##addr##u);                                      \
      __imp__sub_##addr(ctx, base);                                               \
    } else if constexpr (legacy_span) {                                           \
      rex::trace::Span span(rex::trace::kFunc, 0x##addr##u);                         \
      __imp__sub_##addr(ctx, base);                                               \
    } else {                                                                     \
      __imp__sub_##addr(ctx, base);                                               \
    }                                                                            \
  }

MW12_SEQUENTIAL_CHILD(892B1778, true)
MW12_SEQUENTIAL_CHILD(8937C5D0, true)
MW12_SEQUENTIAL_CHILD(893A9110, false)
MW12_SEQUENTIAL_CHILD(893BE820, false)

#undef MW12_SEQUENTIAL_CHILD

extern "C" void __imp__sub_893ACC28(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_893ACC28) {
  if (!g_sequential_trace) {
    __imp__sub_893ACC28(ctx, base);
    return;
  }
  SequentialTraceSpan span(0x893ACC28);
  if (REXCVAR_GET(mw12_sequential_trace_acc28_children)) {
    SequentialTraceScope scope(g_acc28_children);
    __imp__sub_893ACC28(ctx, base);
    return;
  }
  __imp__sub_893ACC28(ctx, base);
}

#define MW12_ACC28_CHILD(addr)                                                    \
  extern "C" void __imp__sub_##addr(PPCContext& __restrict, uint8_t*);              \
  REX_HOOK_RAW(sub_##addr) {                                                      \
    if (g_acc28_children) {                                                      \
      SequentialTraceSpan span(0x##addr##u);                                      \
      __imp__sub_##addr(ctx, base);                                               \
    } else {                                                                     \
      __imp__sub_##addr(ctx, base);                                               \
    }                                                                            \
  }

// Each distinct direct call target in 893ACC28, ordered by first call site. The
// existing 893BE820 hook already participates. Nested calls remain visible.
MW12_ACC28_CHILD(890DB198)
MW12_ACC28_CHILD(890DB188)
MW12_ACC28_CHILD(89240A68)
MW12_ACC28_CHILD(893961D0)
MW12_ACC28_CHILD(895C0EC8)
MW12_ACC28_CHILD(8947E4C8)
MW12_ACC28_CHILD(89252FC0)
MW12_ACC28_CHILD(89240BF8)
MW12_ACC28_CHILD(893A1958)
MW12_ACC28_CHILD(893AC588)
MW12_ACC28_CHILD(8939ECC8)
MW12_ACC28_CHILD(893A7900)
MW12_ACC28_CHILD(893BDAF8)
MW12_ACC28_CHILD(893BF240)
MW12_ACC28_CHILD(895B77A8)
MW12_ACC28_CHILD(893AC900)
MW12_ACC28_CHILD(8939A7B0)
MW12_ACC28_CHILD(8939A9D0)
MW12_ACC28_CHILD(893BD570)
MW12_ACC28_CHILD(89253180)
MW12_ACC28_CHILD(89395720)
MW12_ACC28_CHILD(890E1618)
MW12_ACC28_CHILD(893AA948)
MW12_ACC28_CHILD(89445D78)
MW12_ACC28_CHILD(893ABF08)
MW12_ACC28_CHILD(893A6F78)
MW12_ACC28_CHILD(893A6540)
MW12_ACC28_CHILD(8939C840)
MW12_ACC28_CHILD(893A0068)
MW12_ACC28_CHILD(893A3568)
MW12_ACC28_CHILD(893A6860)
MW12_ACC28_CHILD(893D5C58)
MW12_ACC28_CHILD(89395208)
MW12_ACC28_CHILD(89399770)
MW12_ACC28_CHILD(893998F8)
MW12_ACC28_CHILD(8923BED0)

#undef MW12_ACC28_CHILD

extern "C" void __imp__sub_89240AF0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89240AF0) {
  if (!g_acc28_children) {
    __imp__sub_89240AF0(ctx, base);
    return;
  }
  SequentialTraceSpan span(0x89240AF0);
  if (REXCVAR_GET(mw12_sequential_trace_af0_jobs)) {
    SequentialTraceScope scope(g_af0_jobs);
    __imp__sub_89240AF0(ctx, base);
    return;
  }
  __imp__sub_89240AF0(ctx, base);
}

#define MW12_AF0_CHILD(addr)                                         \
  extern "C" void __imp__sub_##addr(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(sub_##addr) {                                         \
    if (g_af0_jobs) {                                                \
      SequentialTraceSpan span(0x##addr##u);                          \
      __imp__sub_##addr(ctx, base);                                  \
      return;                                                       \
    }                                                               \
    __imp__sub_##addr(ctx, base);                                    \
  }

MW12_AF0_CHILD(8923E7E0)
MW12_AF0_CHILD(898D6D80)
MW12_AF0_CHILD(898DAFA8)
MW12_AF0_CHILD(890DC3F8)
#if !defined(_WIN32)
MW12_AF0_CHILD(89244340)
#endif

#undef MW12_AF0_CHILD

#if defined(_WIN32)
namespace {

constexpr uint32_t kJobSortCensus = 0x4D324A30;  // M2J0
constexpr uint32_t kJobIteratorCensus = 0x4D324A31;
constexpr uint32_t kJobIndirectTarget = 0x4D324A32;

struct JobIteratorCensus {
  uint32_t iterator;
  uint32_t indices = 0;
};

thread_local JobIteratorCensus* g_job_iterator = nullptr;

uint32_t PcGuestWord(const uint8_t* base, uint32_t address) {
  return GuestWord(base + (address >= 0xE0000000u ? 0x1000u : 0u), address);
}

uint32_t JobSortCensus(const uint8_t* base, uint32_t object) {
  const uint32_t count = PcGuestWord(base, object + 4800);
  // Avoid reading beyond a validated, bounded range. A missing census never changes the guest call.
  if (count > 4096 || uint64_t(object) + uint64_t(count) * 8 > UINT32_MAX) {
    return UINT32_MAX;
  }
  // The actual comparator (8923AA38) compares the unsigned word at offset +4.
  bool descending = false;
  bool tie = false;
  if (count > 1) {
    uint32_t previous = PcGuestWord(base, object + 4);
    for (uint32_t i = 1; i < count; ++i) {
      const uint32_t key = PcGuestWord(base, object + 8 * i + 4);
      descending |= key < previous;
      tie |= key == previous;
      previous = key;
    }
  }
  return (count << 2) | (tie ? 2u : 0u) | (descending ? 1u : 0u);
}

}  // namespace

extern "C" void __imp__sub_89244340(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89244340) {
  if (!g_af0_jobs) {
    __imp__sub_89244340(ctx, base);
    return;
  }
  uint32_t payload = 0;
  if (REXCVAR_GET(mw12_sequential_trace_pc_job_variants)) {
    const uint32_t variant = ctx.r3.u32;
    payload = (variant < 3 ? variant : 3) + 1;
    if (variant == 0) {
      rex::trace::detail::Record(rex::trace::kMark, 'P', kJobSortCensus, JobSortCensus(base, ctx.r4.u32));
    } else if (variant == 2) {
      rex::trace::detail::Record(rex::trace::kMark, 'P', kJobIndirectTarget, ctx.r4.u32);
    }
  }
  SequentialTraceSpan span(0x89244340, payload);
  __imp__sub_89244340(ctx, base);
}

extern "C" void __imp__sub_893972E0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_893972E0) {
  if (!g_af0_jobs || !REXCVAR_GET(mw12_sequential_trace_pc_job_variants)) {
    __imp__sub_893972E0(ctx, base);
    return;
  }
  // In this function the guest iterator lives at frame + 88, after a 144-byte frame allocation.
  JobIteratorCensus census{ctx.r1.u32 - 56};
  auto* previous = g_job_iterator;
  g_job_iterator = &census;
  __imp__sub_893972E0(ctx, base);
  g_job_iterator = previous;
  rex::trace::detail::Record(rex::trace::kMark, 'P', kJobIteratorCensus, census.indices);
}

extern "C" void __imp__sub_8923A938(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_8923A938) {
  auto* census = g_job_iterator;
  const bool own_iterator = census && ctx.r3.u32 == census->iterator;
  __imp__sub_8923A938(ctx, base);
  if (own_iterator && ctx.r3.u32 < 600) {
    ++census->indices;
  }
}
#endif

extern "C" void __imp__sub_8998AC48(PPCContext& __restrict, uint8_t*);

REX_HOOK_RAW(sub_8998AC48) {
  if (!rex::trace::Active()) {
    __imp__sub_8998AC48(ctx, base);
    return;
  }

#if defined(__SWITCH__)
  const auto* params = base + ctx.r4.u32;
  const uint32_t first = __builtin_bswap16(*reinterpret_cast<const uint16_t*>(params + 4));
  const uint32_t last = __builtin_bswap16(*reinterpret_cast<const uint16_t*>(params + 6));
  if (first <= last && last <= 256) {
    const uint32_t entries = __builtin_bswap32(*reinterpret_cast<const uint32_t*>(params + 24));
    uint32_t active = 0, cross_range = 0;
    for (uint32_t i = first; i < last; ++i) {
      const auto* entry = base + entries + i * 128;
      if (entry[107] & 1) {
        ++active;
        if ((entry[106] & 15) == 3) {
          const uint32_t partner = __builtin_bswap16(*reinterpret_cast<const uint16_t*>(entry + 98));
          cross_range += partner != 65535 && (partner < first || partner >= last);
        }
      }
    }
    rex::trace::detail::Record(rex::trace::kMark, 'P', 0x8998AC48, first | (last << 9) | (active << 18));
    rex::trace::detail::Record(rex::trace::kMark, 'P', 0x8998A230, cross_range);
  }
  thread_local const uint32_t handle = RexSwitchCurrentThreadHandle();
  const uint64_t cpu_start = handle ? RexSwitchThreadCpuNs(handle) : 0;
#endif
  {
    rex::trace::Span span(rex::trace::kFunc, 0x8998AC48);
    __imp__sub_8998AC48(ctx, base);
  }
#if defined(__SWITCH__)
  const uint64_t cpu_end = handle ? RexSwitchThreadCpuNs(handle) : 0;
  if (cpu_start && cpu_end >= cpu_start) {
    rex::trace::detail::Record(rex::trace::kMark, 'P', 0x8998AC49, uint32_t((cpu_end - cpu_start) / 1000));
  }
#endif
}

extern "C" void __imp__sub_898D9B50(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D9B50) {
  const bool trace = rex::trace::Active();
  const uint32_t submission = ctx.r3.u32;
  __imp__sub_898D9B50(ctx, base);
  if (trace) {
    // The guest stores the created job pointer in the submission before wiring dependencies.
    const auto job = __builtin_bswap32(*reinterpret_cast<const uint32_t*>(base + submission + 56));
    MarkUpdateJob(base, job, 0x898D9B50);
  }
}

extern "C" void __imp__sub_898D9DE0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D9DE0) {
  const uint32_t job = ctx.r4.u32;
  if (!rex::trace::Active() || !job || GuestWord(base, job + 24) != 0x89989E78) {
    __imp__sub_898D9DE0(ctx, base);
    return;
  }
  const uint32_t scheduler = ctx.r3.u32;
  const uint32_t flags = GuestWord(base, job + 28);
  // Queue tags follow the branch in the guest routine: synchronous, bounded queue, or one of two lists.
  const uint32_t route = base[scheduler + 4001] ? 0 : (flags & 2) ? 1 : (flags & 32) ? 3 : 2;
  rex::trace::detail::Record(rex::trace::kMark, 'P', 0x898D9DE0, job);
  rex::trace::detail::Record(rex::trace::kMark, 'P', 0x898D9DE1 + route, job);
  const uint32_t previous = traced_update_job;
  traced_update_job = job;
  rex::trace::Span span(rex::trace::kFunc, 0x898D9DE0, job);
  __imp__sub_898D9DE0(ctx, base);
  traced_update_job = previous;
}

extern "C" void __imp__sub_898D8D98(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D8D98) {
  const uint32_t job = traced_update_job;
  if (!job || !rex::trace::Active()) {
    __imp__sub_898D8D98(ctx, base);
    return;
  }
  rex::trace::Span span(rex::trace::kFunc, 0x898D8D98, job);
  __imp__sub_898D8D98(ctx, base);
  rex::trace::detail::Record(rex::trace::kMark, 'P', ctx.r3.u32 ? 0x898D8D99 : 0x898D8D9A, job);
}

extern "C" void __imp__sub_898D82B8(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_898D82B8) {
  if (traced_update_job && rex::trace::Active()) {
    rex::trace::Span span(rex::trace::kFunc, 0x898D82B8, ctx.r3.u32);
    __imp__sub_898D82B8(ctx, base);
  } else {
    __imp__sub_898D82B8(ctx, base);
  }
}
