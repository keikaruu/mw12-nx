// sub_898D7968 (hot id 0): the job scheduler's scan for the next job to run (main + the four job workers; 1.4 % of
// main's samples in town, codegen_study/main_excl_full.txt; ~44 ms CPU a second over all threads, 30fps-plan.md).
//
// Guest semantics (recompiled listing, mw12_recomp.109.cpp): r3 = table of 16-byte entries, each two 8-byte job
// records {word A, word B}; a record is a candidate when A != 0 and (B & (r6 << 24)) != 0, its key is B & 0xFFFFFF.
// Two segments: r4 / 2 entries at a 16-byte stride (record numbers +2 an entry), then r5 entries at a 128-byte stride
// (record numbers +16 an entry). The scan keeps the smallest key (strictly smaller replaces) of the first records
// and of the second records separately, record numbers starting at 0 and 1; it returns the record number of the
// smaller of the two (the second's on a tie), -1 when there is no candidate.
//
// The original builds its constants on the stack below r1 (dead scratch) and keeps them in VMX registers; here they
// are integers. Callers (sub_898D7F48, mw12_recomp.126.cpp, both call sites) read only r3 afterwards; r4..r10 are
// reproduced anyway, the vector registers v0, v8..v13 are not.
//
// The table is GPU output (memexport): on the Switch its page is write-watched (unmapped), so it is read through the
// shadow (Mw12JobScanSource, hawaii_overrides.cpp), as the older hook there does by copying it to scratch first.
#include "hot_common.h"

extern "C" const uint8_t* Mw12JobScanSource(uint8_t* base, uint32_t first, uint64_t bytes);
extern "C" void Mw12JobScanCopy(PPCContext& __restrict ctx, uint8_t* base);
extern "C" uint32_t Mw12JobScanScratch();

namespace {

using mw12::hot::LoadU32;

void JobScan(PPCContext& ctx, uint8_t* base) {
  const uint32_t start = ctx.r3.u32;
  const uint64_t length = uint64_t(ctx.r4.u32) * 8 + uint64_t(ctx.r5.u32) * 128;
  const uint32_t first = start & ~15u;
  const uint64_t end = (uint64_t(start) + length + 15) & ~uint64_t(15);
  const uint8_t* source = nullptr;
  // An odd r4 never meets the first segment end (16-byte steps): the original runs off; leave it to it.
  if (ctx.r4.u32 & 1) {
    Mw12JobScanCopy(ctx, base);
    return;
  }
  if (length) {
    if (end - first > 0x10000 || end > 0x100000000ull ||
        !(source = Mw12JobScanSource(base, first, end - first))) {
      Mw12JobScanCopy(ctx, base);
      return;
    }
  }
  const uint32_t mask = (ctx.r6.u32 & 0xFFu) << 24;
  const uint32_t end0 = ctx.r3.u32 + (ctx.r4.u32 << 3);
  const uint32_t end1 = end0 + (ctx.r5.u32 << 7);
  uint32_t key1 = ~0u, key3 = ~0u, idx1 = ~0u, idx3 = ~0u;
  uint32_t c1 = 0, c3 = 1;
  uint32_t p = ctx.r3.u32;
  uint32_t last_step = 0;
  for (int seg = 0; seg < 2; ++seg) {
    const uint32_t end = seg == 0 ? end0 : end1;
    const uint32_t inc = seg == 0 ? 2 : 16;
    const uint32_t step = seg == 0 ? 16 : 128;
    while (p != end) {
      const uint8_t* e = source + ((p & ~0xFu) - first);
      const uint32_t a1 = LoadU32(e), b1 = LoadU32(e + 4), a3 = LoadU32(e + 8), b3 = LoadU32(e + 12);
      const uint32_t k1 = b1 & 0xFFFFFFu, k3 = b3 & 0xFFFFFFu;
      if (a1 != 0 && (b1 & mask) != 0 && key1 > k1) {
        key1 = k1;
        idx1 = c1;
      }
      if (a3 != 0 && (b3 & mask) != 0 && key3 > k3) {
        key3 = k3;
        idx3 = c3;
      }
      c1 += inc;
      c3 += inc;
      p += step;
      last_step = step;
    }
  }
  // Integer registers as the original leaves them.
  const int64_t r1 = ctx.r1.s64;
  ctx.r4.s64 = 1;
  ctx.r10.s64 = r1 - 128;
  ctx.r9.u64 = key1;
  if (last_step != 0) {
    ctx.r5.s64 = r1 - 96;
    ctx.r6.s64 = r1 - 108;
    ctx.r7.s64 = r1 - 160;
    ctx.r8.u64 = last_step;
  } else {
    ctx.r5.s64 = r1 - 144;
    ctx.r7.u64 = mask;
    ctx.r8.s64 = 8;
  }
  ctx.r3.u64 = key1 < key3 ? idx1 : idx3;
}

}  // namespace

// Off: the older copy-to-scratch hook (Mw12JobScanCopy). Verify: compared against that hook.
REX_HOOK_RAW(sub_898D7968) {
  if (!mw12::hot::On(0)) {
    Mw12JobScanCopy(ctx, base);
    return;
  }
  if (mw12::hot::Verifying()) {
    // Both versions over the same bytes: the original runs on the scratch copy (Mw12JobScanCopy), then the native
    // one over that copy (other threads change the live table between two reads of it).
    mw12::hot::Entered(0, "sub_898D7968");
    PPCContext mine = ctx;
    const uint32_t start = ctx.r3.u32;
    const uint64_t length = uint64_t(ctx.r4.u32) * 8 + uint64_t(ctx.r5.u32) * 128;
    const uint32_t first = start & ~15u;
    const uint64_t end = (uint64_t(start) + length + 15) & ~uint64_t(15);
    // The same conditions under which Mw12JobScanCopy uses its scratch copy.
    const bool copied = length && end - first <= 0x10000 && end <= 0x100000000ull &&
                        Mw12JobScanSource(base, first, end - first) != nullptr;
    const uint64_t t0 = mw12::hot::NowNs();
    Mw12JobScanCopy(ctx, base);
    const uint64_t t1 = mw12::hot::NowNs();
    const uint32_t scratch = Mw12JobScanScratch();
    if (copied && scratch) {
      mine.r3.u64 = scratch + (start - first);
      const uint64_t t2 = mw12::hot::NowNs();
      JobScan(mine, base);
      mw12::hot::AddTime(0, mw12::hot::NowNs() - t2, t1 - t0);
      mw12::hot::Compare(0, "sub_898D7968", mine, ctx, base, {}, {}, 0x7F0u);
    }
    return;
  }
  JobScan(ctx, base);
}
