// Diagnostics (env MW12_GPU_WAIT_DIAG=1): the game's GPU-waits-for-CPU slots.
//
// D3D's sub_896620E0 makes the GPU wait (WAIT_REG_MEM) until a slot flag becomes 0xFFFFFFFF, and
// sub_896622D8 writes that flag (reached from sub_89662450 and sub_89662B00, called by the game's
// sub_895DA630 / sub_895DA720). With the MW12 renderer the flag is never written; these hooks log who
// emits and who releases, and on which thread, to compare with the Xenos emulation path. The first 40
// calls of each are logged.

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include <rex/hook.h>
#include <rex/logging.h>
#include <rex/ppc.h>

extern "C" void __imp__sub_896620E0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_896622D8(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89662450(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89662B00(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_895DA630(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_895DA720(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8997E9C8(PPCContext& __restrict, uint8_t*);

namespace {

bool Enabled() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_GPU_WAIT_DIAG");
    return v && *v == '1';
  }();
  return on;
}

uint32_t Load32(uint8_t* base, uint32_t address) {
  return __builtin_bswap32(*reinterpret_cast<uint32_t*>(base + address));
}

void Log(std::atomic<uint32_t>& count, const char* what, PPCContext& ctx, uint8_t* base) {
  if (!Enabled() || count.fetch_add(1, std::memory_order_relaxed) >= 40) {
    return;
  }
  const uint32_t object = ctx.r4.u32;
  // obj+128 holds the flag address while the GPU waits on it (sub_896620E0).
  const uint32_t flag = object ? Load32(base, object + 128) : 0;
  REXLOG_INFO("[gpuwait] {} r3 {:08X} r4 {:08X} r5 {:08X} r6 {:08X} lr {:08X} obj+128 {:08X}", what,
              ctx.r3.u32, object, ctx.r5.u32, ctx.r6.u32, uint32_t(ctx.lr), flag);
}

std::atomic<uint32_t> g_emit{0}, g_release{0}, g_flush{0}, g_b00{0}, g_game630{0}, g_game720{0}, g_job{0};

uint32_t Load16(uint8_t* base, uint32_t address) {
  return __builtin_bswap16(*reinterpret_cast<uint16_t*>(base + address));
}

}  // namespace

std::atomic<bool> g_triggered{false};  // set by the first slot wait: the job log starts there

REX_HOOK_RAW(sub_896620E0) {
  g_triggered.store(true, std::memory_order_relaxed);
  Log(g_emit, "emit wait (sub_896620E0)", ctx, base);
  __imp__sub_896620E0(ctx, base);
}

REX_HOOK_RAW(sub_896622D8) {
  Log(g_release, "release (sub_896622D8)", ctx, base);
  __imp__sub_896622D8(ctx, base);
}

REX_HOOK_RAW(sub_89662450) {
  Log(g_flush, "sub_89662450", ctx, base);
  __imp__sub_89662450(ctx, base);
}

REX_HOOK_RAW(sub_89662B00) {
  Log(g_b00, "sub_89662B00", ctx, base);
  __imp__sub_89662B00(ctx, base);
}

REX_HOOK_RAW(sub_895DA630) {
  Log(g_game630, "game sub_895DA630", ctx, base);
  __imp__sub_895DA630(ctx, base);
}

REX_HOOK_RAW(sub_895DA720) {
  Log(g_game720, "game sub_895DA720", ctx, base);
  __imp__sub_895DA720(ctx, base);
}

// The render job (sub_8997E9C8(obj, job)): copies 128 bytes from [job+0] to obj+4352 and splits the u16
// item count at offset 30 of them by part [job+152] of [job+153]; an empty range stores 0 at [job+68]
// and returns without recording (the slot is then never released).
REX_HOOK_RAW(sub_8997E9C8) {
  const bool log = Enabled() && g_triggered.load(std::memory_order_relaxed) &&
                   g_job.fetch_add(1, std::memory_order_relaxed) < 400;
  const uint32_t job = ctx.r4.u32;
  uint32_t source = 0, count = 0, part = 0, parts = 0;
  if (log && job) {
    source = Load32(base, job + 0);
    count = source ? Load16(base, source + 30) : 0;
    part = base[job + 152];
    parts = base[job + 153];
  }
  __imp__sub_8997E9C8(ctx, base);
  if (log) {
    REXLOG_INFO("[gpuwait] job sub_8997E9C8 obj {:08X} job {:08X} source {:08X} count {} part {}/{} -> [job+68] {:08X}",
                ctx.r3.u32, job, source, count, part, parts, job ? Load32(base, job + 68) : 0);
  }
}
