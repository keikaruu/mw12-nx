// Hot DSP functions of the game's audio mixer, written natively.
//
// On the console the mixer thread (guest code, ~75% of a core) spent ~28% of its time in one function, a biquad
// filter: the recompiled code rounds every single-precision operation through double (fcvt pairs), keeps the
// argument FPRs in the context (a load and a store around every operation) and byte-swaps each sample. Here the
// same arithmetic runs on host floats in registers.
//
// MW12_DSP_RECOMPILED=1 runs the recompiled functions instead. MW12_VERIFY_DSP=1 (diagnostics) runs the
// recompiled function and the native one with the recompiled code's arithmetic on the same input, compares them
// bit for bit, and reports how far the single-precision version (the one used) is from them.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <rex/hook.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ppc.h>

REXCVAR_DEFINE_BOOL(mw12_native_voice_block, false, "MW12",
                    "Use the native audio voice-block dispatcher");

extern "C" void __imp__sub_898A6798(PPCContext& __restrict, uint8_t*);
extern "C" void sub_89896898(PPCContext& __restrict, uint8_t*);
extern "C" void sub_89885D30(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89884F90(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89885DF0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8987F0C0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89878860(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8987F1F0(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_89885A30(PPCContext& __restrict, uint8_t*);
extern "C" void __imp__sub_8987E3B8(PPCContext& __restrict, uint8_t*);

namespace {

bool UseRecompiled() {
  static const bool on = [] {
    const char* v = std::getenv("MW12_DSP_RECOMPILED");
    return v && *v == '1';
  }();
  return on;
}

bool Verify() {
  static const bool on = std::getenv("MW12_VERIFY_DSP") != nullptr;
  return on;
}

// Host address of a guest address, as the recompiled code computes it (REX_RAW_ADDR): on Windows and macOS arm64 the
// 0xE0000000 physical range sits 4 KB further in the host mapping.
inline uint8_t* Guest(uint8_t* base, uint32_t address) {
#if defined(_WIN32) || (defined(__APPLE__) && defined(__aarch64__))
  return base + address + (address >= 0xE0000000u ? 0x1000u : 0u);
#else
  return base + address;
#endif
}

inline float LoadF(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  v = __builtin_bswap32(v);
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}

inline void StoreF(uint8_t* p, float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  v = __builtin_bswap32(v);
  std::memcpy(p, &v, 4);
}

inline uint32_t LoadU32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return __builtin_bswap32(v);
}

inline void StoreU32(uint8_t* p, uint32_t v) {
  v = __builtin_bswap32(v);
  std::memcpy(p, &v, 4);
}

// The recompiled code's arithmetic: fused multiply-adds in double, every result rounded to single.
struct RecompiledMath {
  static float Mul(float a, float b) { return float(double(a) * double(b)); }
  static float Madd(float a, float b, float c) { return float(std::fma(double(a), double(b), double(c))); }
  static float Nmsub(float a, float b, float c) { return float(-std::fma(double(a), double(b), -double(c))); }
  static float Add(float a, float b) { return float(double(a) + double(b)); }
  static float Sub(float a, float b) { return float(double(a) - double(b)); }
  static constexpr bool kShortChain = false;  // the guest's order, for MW12_VERIFY_DSP
};

// Single precision, as the PowerPC rounds fmadds (once, to single): the recompiled code's double rounding differs
// from it in the last bit, rarely.
struct SingleMath {
  static float Mul(float a, float b) { return a * b; }
  static float Madd(float a, float b, float c) { return std::fmaf(a, b, c); }
  static float Nmsub(float a, float b, float c) { return -std::fmaf(a, b, -c); }
  static float Add(float a, float b) { return a + b; }
  static float Sub(float a, float b) { return a - b; }
  // The y[n-2] term first: it is known a sample early, so one multiply-add a sample is left on the recursion's
  // dependency chain instead of two (the filter's time on the console is that chain's latency).
  static constexpr bool kShortChain = true;
};

/*
 * sub_89884F90(state r3, out r4, in r5, coefficients r6, count r7): a biquad in direct form I over count samples
 * (big-endian floats), 8 per step; counts that are not a multiple of 8 go to the generic sub_89884EF0.
 * Coefficients: a1, a2, b0, b1, b2; state: x[-1], x[-2], y[-1], y[-2]; k is a constant added to the feed-forward
 * part (the guest's [0x88F55BA8]). The operations are those of the guest code, in its order:
 *   ff[n] = ((x[n-1]*b1 + x[n-2]*b2) + x[n]*b0) + k   (n >= 2; n = 0 and 1 are grouped differently)
 *   y[n]  = (ff[n] - y[n-1]*a1) - y[n-2]*a2
 * Each step reads its 8 inputs before writing its 8 outputs (in place works, as in the guest).
 */
template <typename M>
void Biquad8(uint8_t* state, uint8_t* out, const uint8_t* in, const uint8_t* coefficients, uint32_t count, float k) {
  const float a1 = LoadF(coefficients), a2 = LoadF(coefficients + 4);
  const float b0 = LoadF(coefficients + 8), b1 = LoadF(coefficients + 12), b2 = LoadF(coefficients + 16);
  float x1 = LoadF(state), x2 = LoadF(state + 4), y1 = LoadF(state + 8), y2 = LoadF(state + 12);
  for (uint32_t i = 0; i < count; i += 8) {
    float x[8];
    for (uint32_t j = 0; j < 8; ++j) {
      x[j] = LoadF(in + (i + j) * 4);
    }
    float ff[8];
    ff[0] = M::Add(M::Madd(x1, b1, M::Madd(x2, b2, M::Mul(x[0], b0))), k);
    ff[1] = M::Add(M::Madd(x1, b2, M::Madd(x[0], b1, M::Mul(x[1], b0))), k);
    for (uint32_t j = 2; j < 8; ++j) {
      ff[j] = M::Add(M::Madd(x[j], b0, M::Madd(x[j - 2], b2, M::Mul(x[j - 1], b1))), k);
    }
    for (uint32_t j = 0; j < 8; ++j) {
      const float y = M::kShortChain ? M::Nmsub(y1, a1, M::Nmsub(y2, a2, ff[j]))
                                     : M::Nmsub(y2, a2, M::Nmsub(y1, a1, ff[j]));
      StoreF(out + (i + j) * 4, y);
      y2 = y1;
      y1 = y;
    }
    x1 = x[7];
    x2 = x[6];
  }
  StoreF(state, x1);
  StoreF(state + 4, x2);
  StoreF(state + 8, y1);
  StoreF(state + 12, y2);
}

constexpr uint32_t kBiquadConstant = 0x88F55BA8;

// MW12_VERIFY_DSP: the recompiled function's results against both native versions.
void VerifyBiquad(PPCContext& ctx, uint8_t* base) {
  const uint32_t state = ctx.r3.u32, out = ctx.r4.u32, in = ctx.r5.u32, coefficients = ctx.r6.u32, count = ctx.r7.u32;
  const float k = LoadF(base + kBiquadConstant);
  const size_t bytes = size_t(count) * 4;
  // The guest's inputs and the output range as they were (they may be the same memory).
  std::vector<uint8_t> in_before(Guest(base, in), Guest(base, in) + bytes), out_before(Guest(base, out), Guest(base, out) + bytes);
  uint8_t state_before[16];
  std::memcpy(state_before, Guest(base, state), 16);
  __imp__sub_89884F90(ctx, base);
  std::vector<uint8_t> want_out(Guest(base, out), Guest(base, out) + bytes);
  uint8_t want_state[16];
  std::memcpy(want_state, Guest(base, state), 16);
  // Native, recompiled arithmetic, on copies (in place when the guest's call was).
  std::vector<uint8_t> got_out = out == in ? in_before : out_before;
  uint8_t got_state[16];
  std::memcpy(got_state, state_before, 16);
  Biquad8<RecompiledMath>(got_state, got_out.data(), out == in ? got_out.data() : in_before.data(),
                          Guest(base, coefficients), count, k);
  std::vector<uint8_t> single_out = out == in ? in_before : out_before;
  uint8_t single_state[16];
  std::memcpy(single_state, state_before, 16);
  Biquad8<SingleMath>(single_state, single_out.data(), out == in ? single_out.data() : in_before.data(),
                      Guest(base, coefficients), count, k);
  static std::atomic<uint64_t> calls{0}, differed{0};
  static std::atomic<uint32_t> worst_ulps{0};
  const bool same = got_out == want_out && std::memcmp(got_state, want_state, 16) == 0;
  differed += same ? 0 : 1;
  uint32_t ulps = 0;
  for (size_t i = 0; i < bytes; i += 4) {
    int32_t a, b;
    std::memcpy(&a, &want_out[i], 4);
    std::memcpy(&b, &single_out[i], 4);
    a = int32_t(__builtin_bswap32(uint32_t(a)));
    b = int32_t(__builtin_bswap32(uint32_t(b)));
    ulps = std::max<uint32_t>(ulps, uint32_t(std::abs(int64_t(a) - int64_t(b))));
  }
  uint32_t worst = worst_ulps.load();
  while (ulps > worst && !worst_ulps.compare_exchange_weak(worst, ulps)) {
  }
  if (++calls % 2000 == 0 || !same) {
    REXLOG_INFO("[dsp] biquad verify: {} calls, {} differed from the recompiled code; single precision at most {} "
                "ulps from it",
                calls.load(), differed.load(), worst_ulps.load());
  }
}

/*
 * sub_89885DF0(dst r3, src r4, count r6 floats, gain f1): dst[i] += src[i] * gain (a mix bus accumulation, 5 % of
 * the mixer thread on the console). The guest does it with vmaddfp, 32 floats a step, when both buffers are aligned
 * to 128 bytes and count is a multiple of 64, else with fmadds one by one: either way one rounding (fused).
 */
void MixAdd(uint8_t* dst, const uint8_t* src, uint32_t count, float gain) {
  uint32_t i = 0;
#if defined(__aarch64__)
  const float32x4_t g = vdupq_n_f32(gain);
  for (; i + 8 <= count; i += 8) {
    float32x4_t d0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(dst + i * 4)));
    float32x4_t d1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(dst + i * 4 + 16)));
    const float32x4_t s0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(src + i * 4)));
    const float32x4_t s1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(src + i * 4 + 16)));
    d0 = vfmaq_f32(d0, s0, g);
    d1 = vfmaq_f32(d1, s1, g);
    vst1q_u8(dst + i * 4, vrev32q_u8(vreinterpretq_u8_f32(d0)));
    vst1q_u8(dst + i * 4 + 16, vrev32q_u8(vreinterpretq_u8_f32(d1)));
  }
#endif
  for (; i < count; ++i) {
    StoreF(dst + i * 4, std::fma(LoadF(src + i * 4), gain, LoadF(dst + i * 4)));
  }
}

void VerifyMixAdd(PPCContext& ctx, uint8_t* base) {
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, count = ctx.r6.u32;
  const float gain = float(ctx.f1.f64);
  const size_t bytes = size_t(count) * 4;
  std::vector<uint8_t> dst_before(Guest(base, dst), Guest(base, dst) + bytes), src_before(Guest(base, src), Guest(base, src) + bytes);
  __imp__sub_89885DF0(ctx, base);
  std::vector<uint8_t> got = dst_before;
  MixAdd(got.data(), src == dst ? got.data() : src_before.data(), count, gain);
  // The recompiled vector path rounds the product and the sum separately (vmaddfp as mul + add); the native one
  // rounds once, as the PPC's vmaddfp and fmadds do: a differing call is expected, by at most an ulp or so.
  static std::atomic<uint64_t> calls{0}, differed{0};
  const bool same = std::memcmp(got.data(), Guest(base, dst), bytes) == 0;
  differed += same ? 0 : 1;
  // Near zero (a product cancelling the sum) the two roundings differ by a residue, so the difference is measured
  // in absolute terms and against the largest sample.
  float diff = 0.0f, peak = 0.0f;
  for (size_t i = 0; i < bytes; i += 4) {
    const float a = LoadF(got.data() + i), b = LoadF(Guest(base, dst) + i);
    diff = std::max(diff, std::fabs(a - b));
    peak = std::max(peak, std::fabs(b));
  }
  static std::atomic<uint32_t> worst_bits{0}, worst_peak_bits{0};
  uint32_t bits;
  std::memcpy(&bits, &diff, 4);
  uint32_t worst = worst_bits.load();
  while (bits > worst && !worst_bits.compare_exchange_weak(worst, bits)) {
  }
  if (bits >= worst) {
    uint32_t p;
    std::memcpy(&p, &peak, 4);
    worst_peak_bits.store(p);
  }
  if (++calls % 20000 == 0) {
    float w, wp;
    const uint32_t wb = worst_bits.load(), wpb = worst_peak_bits.load();
    std::memcpy(&w, &wb, 4);
    std::memcpy(&wp, &wpb, 4);
    REXLOG_INFO("[dsp] mix-add verify: {} calls, {} differed from the recompiled code; largest difference {:g} (the "
                "call's peak sample {:g})",
                calls.load(), differed.load(), w, wp);
  }
}

/*
 * sub_8987F0C0(dst r3, src r4, count r6 floats, gain f1): dst[i] = src[i] * gain (3 % of the mixer thread). The guest
 * uses vmulfp, 32 floats a step, on buffers aligned to 128 bytes with count a multiple of 64, else fmuls: one
 * rounding either way, so the native version matches bit for bit.
 */
void Scale(uint8_t* dst, const uint8_t* src, uint32_t count, float gain) {
  uint32_t i = 0;
#if defined(__aarch64__)
  const float32x4_t g = vdupq_n_f32(gain);
  for (; i + 8 <= count; i += 8) {
    const float32x4_t s0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(src + i * 4)));
    const float32x4_t s1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(src + i * 4 + 16)));
    vst1q_u8(dst + i * 4, vrev32q_u8(vreinterpretq_u8_f32(vmulq_f32(s0, g))));
    vst1q_u8(dst + i * 4 + 16, vrev32q_u8(vreinterpretq_u8_f32(vmulq_f32(s1, g))));
  }
#endif
  for (; i < count; ++i) {
    StoreF(dst + i * 4, LoadF(src + i * 4) * gain);
  }
}

void VerifyScale(PPCContext& ctx, uint8_t* base) {
  const uint32_t dst = ctx.r3.u32, src = ctx.r4.u32, count = ctx.r6.u32;
  const float gain = float(ctx.f1.f64);
  const size_t bytes = size_t(count) * 4;
  std::vector<uint8_t> dst_before(Guest(base, dst), Guest(base, dst) + bytes), src_before(Guest(base, src), Guest(base, src) + bytes);
  __imp__sub_8987F0C0(ctx, base);
  std::vector<uint8_t> got = dst_before;
  if (src == dst) {
    got = src_before;
  }
  Scale(got.data(), src == dst ? got.data() : src_before.data(), count, gain);
  static std::atomic<uint64_t> calls{0}, differed{0};
  differed += std::memcmp(got.data(), Guest(base, dst), bytes) == 0 ? 0 : 1;
  if (++calls % 20000 == 0) {
    REXLOG_INFO("[dsp] scale verify: {} calls, {} differed from the recompiled code", calls.load(), differed.load());
  }
}

/*
 * sub_89878860(?, dst r4, ?, ring r6, offset r7 bytes, mode r8, count1 r9, count2 r10): 16-bit PCM from a ring buffer
 * to floats (3.7 % of the mixer thread). Mode 1 (one channel): count1 samples from ring + (offset & ~1), then count2
 * from the ring's start, each sample / 32768 (vcsxwfp ..,15 or lha + fcfid + fmuls) - exact, so the native version
 * matches bit for bit. Other modes (interleaved channels, a byte permute) stay recompiled.
 */
void Pcm16Mono(uint8_t* dst, const uint8_t* src, uint32_t count) {
  uint32_t i = 0;
#if defined(__aarch64__)
  const float32x4_t k = vdupq_n_f32(1.0f / 32768.0f);
  for (; i + 8 <= count; i += 8) {
    const int16x8_t s = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8(src + i * 2)));
    const float32x4_t lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), k);
    const float32x4_t hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s))), k);
    vst1q_u8(dst + i * 4, vrev32q_u8(vreinterpretq_u8_f32(lo)));
    vst1q_u8(dst + i * 4 + 16, vrev32q_u8(vreinterpretq_u8_f32(hi)));
  }
#endif
  for (; i < count; ++i) {
    const int16_t v = int16_t((src[i * 2] << 8) | src[i * 2 + 1]);
    StoreF(dst + i * 4, float(v) * (1.0f / 32768.0f));
  }
}

void Pcm16MonoCall(PPCContext& ctx, uint8_t* base, uint8_t* dst) {
  const uint32_t ring = ctx.r6.u32, offset = ctx.r7.u32 & ~1u;
  const uint32_t count1 = uint32_t(std::max(int32_t(ctx.r9.u32), 0));
  const uint32_t count2 = uint32_t(std::max(int32_t(ctx.r10.u32), 0));
  Pcm16Mono(dst, Guest(base, ring) + offset, count1);
  Pcm16Mono(dst + size_t(count1) * 4, Guest(base, ring), count2);
}

void VerifyPcm16(PPCContext& ctx, uint8_t* base) {
  static std::atomic<uint64_t> calls{0}, mono{0}, differed{0};
  ++calls;
  const bool is_mono = ctx.r8.u32 == 1;
  const uint32_t count = uint32_t(std::max(int32_t(ctx.r9.u32), 0)) + uint32_t(std::max(int32_t(ctx.r10.u32), 0));
  if (is_mono && count < (1u << 16)) {
    ++mono;
    PPCContext copy = ctx;
    std::vector<uint8_t> got(size_t(count) * 4);
    Pcm16MonoCall(copy, base, got.data());
    __imp__sub_89878860(ctx, base);
    const uint8_t* want = Guest(base, copy.r4.u32);
    if (std::memcmp(got.data(), want, got.size()) != 0) {
      if (++differed <= 6) {
        size_t i = 0;
        while (i < count && std::memcmp(got.data() + i * 4, want + i * 4, 4) == 0) ++i;
        uint32_t g = 0, w = 0;
        std::memcpy(&g, got.data() + i * 4, 4);
        std::memcpy(&w, want + i * 4, 4);
        REXLOG_INFO("[dsp] pcm16 differs: dst {:08X} ring {:08X} offset {} counts {} {} r3 {:08X} r5 {:08X}, "
                    "first at {} native {:08X} recompiled {:08X}",
                    copy.r4.u32, copy.r6.u32, copy.r7.u32, int32_t(copy.r9.u32), int32_t(copy.r10.u32),
                    copy.r3.u32, copy.r5.u32, i, __builtin_bswap32(g), __builtin_bswap32(w));
      }
    }
  } else {
    __imp__sub_89878860(ctx, base);
  }
  if (calls % 20000 == 0) {
    REXLOG_INFO("[dsp] pcm16 verify: {} calls, {} one channel, {} of them differed from the recompiled code",
                calls.load(), mono.load(), differed.load());
  }
}

/*
 * sub_8987F1F0(dst r3, src r4, count r7, gain f1, delta f2): gain ramp (1.6 % of the mixer thread). The first 64
 * samples get gain + delta * ramp[i] (ramp from eight constant vectors in the image, a step vector added per 32
 * samples, vmaddfp = multiply and add rounded separately), the rest the constant gain fma(delta, end, gain). Only the
 * shape the guest loops handle is taken (count & ~3 = 64 + 32k, 128-byte aligned dst because of dcbzl, 16-byte
 * aligned src because of lvx); anything else stays recompiled.
 */
bool RampShapeOk(const PPCContext& ctx) {
  const uint32_t n = ctx.r7.u32 & ~3u;
  return n >= 96 && n < (1u << 20) && (n - 64) % 32 == 0 && (ctx.r3.u32 & 127) == 0 && (ctx.r4.u32 & 15) == 0;
}

// dst and src are host pointers (they may be equal: in place); base is only read for the constants.
void RampTo(uint8_t* dst, const uint8_t* src, uint32_t n, const PPCContext& ctx, const uint8_t* base) {
  const float f1 = float(ctx.f1.f64), f2 = float(ctx.f2.f64);
  const float step = float(ctx.f2.f64 * double(LoadF(base + 0x88F00E14)));
  const float end_gain = std::fma(f2, LoadF(base + 0x8900CEB0), f1);
  float g[4] = {f1, float(ctx.f1.f64 + ctx.f2.f64), std::fma(f2, LoadF(base + 0x88F00BB4), f1),
                std::fma(f2, LoadF(base + 0x88F1565C), f1)};
  // Ramp vectors in the order the guest applies them to the 2nd..8th block of four samples and the next group's 1st.
  static const uint32_t kRamp[8] = {0x88F5B160, 0x89013E30, 0x89013E00, 0x89013F00,
                                    0x89013E10, 0x89013E20, 0x89013F30, 0x89013E40};
  for (int iteration = 0; iteration < 2; ++iteration) {
    float next[8][4];
    for (int v = 0; v < 8; ++v) {
      for (int lane = 0; lane < 4; ++lane) {
        const float product = LoadF(base + kRamp[v] + lane * 4) * step;
        next[v][lane] = product + g[lane];
      }
    }
    for (int block = 0; block < 8; ++block) {
      const float* gain = block == 0 ? g : next[block - 1];
      for (int lane = 0; lane < 4; ++lane) {
        const uint32_t at = (iteration * 32 + block * 4 + lane) * 4;
        StoreF(dst + at, LoadF(src + at) * gain[lane]);
      }
    }
    std::memcpy(g, next[7], sizeof(g));
  }
  Scale(dst + 256, src + 256, n - 64, end_gain);
}

void VerifyRamp(PPCContext& ctx, uint8_t* base) {
  static std::atomic<uint64_t> calls{0}, taken{0}, differed{0};
  ++calls;
  if (RampShapeOk(ctx)) {
    ++taken;
    const PPCContext saved = ctx;
    const uint32_t n = ctx.r7.u32 & ~3u;
    const std::vector<uint8_t> src(Guest(base, ctx.r4.u32), Guest(base, ctx.r4.u32) + size_t(n) * 4);
    std::vector<uint8_t> got(size_t(n) * 4);
    RampTo(got.data(), src.data(), n, saved, base);
    __imp__sub_8987F1F0(ctx, base);
    differed += std::memcmp(got.data(), Guest(base, saved.r3.u32), got.size()) == 0 ? 0 : 1;
  } else {
    __imp__sub_8987F1F0(ctx, base);
  }
  if (calls % 20000 == 0) {
    REXLOG_INFO("[dsp] ramp verify: {} calls, {} in the native shape, {} of them differed from the recompiled code",
                calls.load(), taken.load(), differed.load());
  }
}

/*
 * sub_89885A30(count r3, src r4 floats, dst r5, index r6 (u32), position r7 (u32, fraction in its upper 16 bits),
 * step r8 (16.16)): linear resampling, 2.9 % of the mixer thread. Per output: t = float(fraction) * K (K the float
 * at 0x89013E54, 1/65536), out = fma(src[i + 1] - src[i], t, src[i]) in single precision, then the 16.16 position
 * advances by step. The guest unrolls 8 outputs a step from the same start position (fraction + k * step), which is
 * the same arithmetic as advancing one at a time. Index and position are written back.
 */
constexpr uint32_t kResampleConstant = 0x89013E54;

void Resample(uint8_t* base, uint32_t count, uint32_t src, uint8_t* dst, uint8_t* index_p, uint8_t* position_p,
              uint32_t step) {
  const float k = LoadF(base + kResampleConstant);
  uint32_t index = LoadU32(index_p);
  uint32_t fraction = LoadU32(position_p) >> 16;
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* s = Guest(base, src + index * 4);
    const float s0 = LoadF(s), s1 = LoadF(s + 4);
    const float t = float(fraction) * k;
    StoreF(dst + i * 4, std::fma(s1 - s0, t, s0));
    fraction += step;
    index += fraction >> 16;
    fraction &= 0xFFFF;
  }
  StoreU32(position_p, fraction << 16);
  StoreU32(index_p, index);
}

void VerifyResample(PPCContext& ctx, uint8_t* base) {
  const uint32_t count = ctx.r3.u32, src = ctx.r4.u32, dst = ctx.r5.u32, index = ctx.r6.u32, position = ctx.r7.u32,
                 step = ctx.r8.u32;
  const size_t bytes = size_t(count) * 4;
  std::vector<uint8_t> got(Guest(base, dst), Guest(base, dst) + bytes);
  uint8_t index_word[4], position_word[4];
  std::memcpy(index_word, Guest(base, index), 4);
  std::memcpy(position_word, Guest(base, position), 4);
  // The native version first, on copies (src is read from guest memory, which the guest call does not write).
  Resample(base, count, src, got.data(), index_word, position_word, step);
  __imp__sub_89885A30(ctx, base);
  static std::atomic<uint64_t> calls{0}, differed{0};
  const bool same = std::memcmp(got.data(), Guest(base, dst), bytes) == 0 &&
                    std::memcmp(index_word, Guest(base, index), 4) == 0 &&
                    std::memcmp(position_word, Guest(base, position), 4) == 0;
  differed += same ? 0 : 1;
  if (++calls % 20000 == 0) {
    REXLOG_INFO("[dsp] resample verify: {} calls, {} differed from the recompiled code", calls.load(),
                differed.load());
  }
}

/*
 * sub_8987E3B8(filter r3, voice r4): a 4th-order IIR (5 feed-forward, 4 feedback taps) over 256 samples of each of
 * the filter's channels ([filter+40]), from the voice's buffer [voice+30860] into [voice+30864]; the two buffer
 * pointers are swapped afterwards (ping-pong). Buffer descriptor: data at +4, channel stride in floats at +14 (u16).
 * Filter: b0..b4 at 0..16, a1..a4 at 24..36; per channel 20 bytes of history at [filter+44] (u16 offset; inputs,
 * newest first, 5 slots of which the last is only written) and at [filter+46] + 4 (outputs, newest first).
 * 2.5 % of the mixer thread; the recompiled loop reloads the 9 coefficients every sample. The guest's order:
 *   fb = ((y2*a2 + y1*a1) + y3*a3) + y4*a4
 *   ff = ((((x1*b1 + x0*b0) + x2*b2) + x3*b3) + x4*b4
 *   y0 = (ff - fb) + k
 */
constexpr uint32_t kIirSamples = 256;

inline uint32_t LoadU16(const uint8_t* p) {
  return uint32_t(p[0]) << 8 | p[1];
}

template <typename M>
void Iir4(uint8_t* base, uint32_t filter_address, uint32_t voice_address, float k) {
  uint8_t* filter = Guest(base, filter_address);
  uint8_t* voice = Guest(base, voice_address);
  const uint32_t in_desc = LoadU32(voice + 30860), out_desc = LoadU32(voice + 30864);
  const uint8_t* in_d = Guest(base, in_desc);
  const uint8_t* out_d = Guest(base, out_desc);
  float b[5], a[4];
  for (int i = 0; i < 5; ++i) b[i] = LoadF(filter + i * 4);
  for (int i = 0; i < 4; ++i) a[i] = LoadF(filter + 24 + i * 4);
  const uint32_t channels = LoadU32(filter + 40);
  const uint32_t x_offset = LoadU16(filter + 44), y_offset = LoadU16(filter + 46);
  for (uint32_t ch = 0; ch < channels; ++ch) {
    uint8_t* xh = Guest(base, filter_address + x_offset + ch * 20);
    uint8_t* yh = Guest(base, filter_address + y_offset + ch * 20);
    const uint8_t* in = Guest(base, LoadU32(in_d + 4) + LoadU16(in_d + 14) * ch * 4);
    uint8_t* out = Guest(base, LoadU32(out_d + 4) + LoadU16(out_d + 14) * ch * 4);
    float x1 = LoadF(xh), x2 = LoadF(xh + 4), x3 = LoadF(xh + 8), x4 = LoadF(xh + 12), x5 = 0.0f;
    float y1 = LoadF(yh + 4), y2 = LoadF(yh + 8), y3 = LoadF(yh + 12), y4 = LoadF(yh + 16);
    for (uint32_t i = 0; i < kIirSamples; ++i) {
      x5 = x4;
      x4 = x3;
      x3 = x2;
      x2 = x1;
      x1 = LoadF(in + i * 4);  // x0 of this sample
      const float fb = M::Madd(a[3], y4, M::Madd(a[2], y3, M::Madd(a[0], y1, M::Mul(a[1], y2))));
      const float ff = M::Madd(x5, b[4], M::Madd(b[3], x4, M::Madd(x3, b[2], M::Madd(b[0], x1, M::Mul(b[1], x2)))));
      const float y0 = M::Add(M::Sub(ff, fb), k);
      StoreF(out + i * 4, y0);
      y4 = y3;
      y3 = y2;
      y2 = y1;
      y1 = y0;
    }
    StoreF(xh, x1);
    StoreF(xh + 4, x2);
    StoreF(xh + 8, x3);
    StoreF(xh + 12, x4);
    StoreF(xh + 16, x5);
    StoreF(yh + 4, y1);
    StoreF(yh + 8, y2);
    StoreF(yh + 12, y3);
    StoreF(yh + 16, y4);
  }
  StoreU32(voice + 30864, in_desc);
  StoreU32(voice + 30860, out_desc);
}

// Guest memory an Iir4 call writes: the two buffer pointers, the histories and the output channels.
struct IirSnapshot {
  std::vector<std::pair<uint8_t*, std::vector<uint8_t>>> ranges;
  void Add(uint8_t* p, size_t n) { ranges.emplace_back(p, std::vector<uint8_t>(p, p + n)); }
  void Restore() const {
    for (auto it = ranges.rbegin(); it != ranges.rend(); ++it) std::memcpy(it->first, it->second.data(), it->second.size());
  }
  bool Matches() const {
    for (const auto& [p, bytes] : ranges) {
      if (std::memcmp(p, bytes.data(), bytes.size()) != 0) return false;
    }
    return true;
  }
};

IirSnapshot SnapshotIir(uint8_t* base, uint32_t filter_address, uint32_t voice_address) {
  IirSnapshot s;
  uint8_t* filter = Guest(base, filter_address);
  uint8_t* voice = Guest(base, voice_address);
  s.Add(voice + 30860, 8);
  const uint8_t* out_d = Guest(base, LoadU32(voice + 30864));
  const uint32_t channels = LoadU32(filter + 40);
  for (uint32_t ch = 0; ch < channels; ++ch) {
    s.Add(Guest(base, filter_address + LoadU16(filter + 44) + ch * 20), 20);
    s.Add(Guest(base, filter_address + LoadU16(filter + 46) + ch * 20), 20);
    s.Add(Guest(base, LoadU32(out_d + 4) + LoadU16(out_d + 14) * ch * 4), kIirSamples * 4);
  }
  return s;
}

// MW12_VERIFY_DSP: native (recompiled arithmetic) first, its results kept, memory restored, then the recompiled
// function; the guest is left with the recompiled results.
void VerifyIir(PPCContext& ctx, uint8_t* base) {
  const uint32_t filter = ctx.r3.u32, voice = ctx.r4.u32;
  const IirSnapshot before = SnapshotIir(base, filter, voice);
  Iir4<RecompiledMath>(base, filter, voice, LoadF(base + kBiquadConstant));
  IirSnapshot native;
  for (const auto& [p, bytes] : before.ranges) native.Add(p, bytes.size());
  before.Restore();
  __imp__sub_8987E3B8(ctx, base);
  static std::atomic<uint64_t> calls{0}, differed{0};
  const bool same = native.Matches();
  differed += same ? 0 : 1;
  if (++calls % 2000 == 0 || (!same && differed.load() <= 5)) {
    REXLOG_INFO("[dsp] iir4 verify: {} calls, {} differed from the recompiled code", calls.load(), differed.load());
  }
}

// The generated timer leaf only reads the guest timebase. Disabled start probes
// leave r3 alone, while disabled end probes also supply zero in r3.
uint32_t VoiceProfileTick(PPCContext& ctx, uint8_t* base, uint32_t mask, bool end) {
  const uint32_t profile = REX_LOAD_U32(0x89BC54A0u);
  if (profile && !(REX_LOAD_U32(profile + 340) & mask)) {
    ctx.r3.u64 = REX_QUERY_TIMEBASE();
    return ctx.r3.u32;
  }
  if (end) {
    ctx.r3.u64 = 0;
  }
  return 0;
}

void MixVoiceBlock(PPCContext& ctx, uint8_t* base) {
  constexpr uint32_t kBlockProfile = 8, kVoiceProfile = 4, kEffectProfile = 1;
  constexpr uint32_t kBlock = 30872, kBlockTime = 30876;
  constexpr uint32_t kScratchOwner = 30856, kScratchFirst = 30860;
  constexpr uint32_t kBlockHeader = 30848, kScratchGain = 30888;
  constexpr uint32_t kSamples = 256;
  const uint64_t mixer_arg = ctx.r3.u64;
  const uint32_t mixer = ctx.r3.u32, block = ctx.r4.u32;

  // Keep the original frame layout for the calls that still run guest code.
  const uint32_t sp = ctx.r1.u32 - 240;
  REX_STORE_U64(ctx.r1.u32 - 144, 0);
  REX_STORE_U64(ctx.r1.u32 - 136, 0);
  REX_STORE_U64(ctx.r1.u32 - 128, 0);
  REX_STORE_U32(sp, ctx.r1.u32);
  ctx.r1.u32 = sp;

  const uint32_t block_start = VoiceProfileTick(ctx, base, kBlockProfile, false);
  REX_STORE_U32(mixer + kBlock, block);
  for (uint32_t i = 0; i < 3; ++i) {
    REX_LOOP_BARRIER();
    ctx.r10.u64 = REX_LOAD_U32(mixer + kScratchOwner);
    ctx.r9.u64 = kSamples;
    ctx.r8.u64 = REX_LOAD_U32(mixer + i * 4);
    ctx.r7.u64 = REX_LOAD_U32(mixer + 12 + i * 4);
    ctx.r6.u64 = REX_LOAD_U32(ctx.r10.u32 + 304) & 0xff;
    const uint32_t descriptor = ctx.r7.u32;
    REX_STORE_U32(descriptor, ctx.r10.u32);
    REX_STORE_U16(descriptor + 12, 0);
    REX_STORE_U16(descriptor + 14, kSamples);
    REX_STORE_U8(descriptor + 16, ctx.r6.u8);
    REX_STORE_U32(descriptor + 4, ctx.r8.u32);
    REX_STORE_U32(mixer + kScratchFirst + i * 4, descriptor);
  }

  ctx.r10.u64 = REX_LOAD_U32(mixer + kBlock);
  const uint32_t first = REX_LOAD_U16(block + 42);
  const uint32_t count = REX_LOAD_U16(ctx.r10.u32 + 40);
  uint64_t status = 0;
  if (count) {
    const float time_scale = LoadF(Guest(base, 0x88F082ACu));
    const float reset_gain = LoadF(Guest(base, 0x88F00DF0u));
    const float scratch_gain = LoadF(Guest(base, 0x88F00BBCu));
    ctx.r9.s64 = ctx.r10.s64 = -1997537280;  // lis r9/r10,0x88F0

    for (uint32_t i = first; i < first + count; ++i) {
      REX_LOOP_BARRIER();
      const uint32_t current_block = REX_LOAD_U32(mixer + kBlock);
      ctx.r10.u64 = REX_LOAD_U32(current_block + 8);
      const uint32_t entry = ctx.r10.u32 + i * 8;
      const uint32_t voice_start = VoiceProfileTick(ctx, base, kVoiceProfile, false);
      const uint32_t voice = REX_LOAD_U32(entry);
      const uint32_t effects = REX_LOAD_U32(voice + 24);
      REX_STORE_U32(voice + 76, 0);
      StoreF(Guest(base, mixer + kScratchGain), scratch_gain);
      const uint32_t decode_index = REX_LOAD_U8(voice + 90);
      REX_STORE_U8(voice + 96, 0);

      uint32_t effect_index = 0;
      status = 1;
      if (decode_index < 255) {
        const uint32_t input_block = REX_LOAD_U32(mixer + kBlock);
        ctx.r6.u64 = voice;
        ctx.r5.u64 = entry;
        ctx.r4.u64 = effects;
        ctx.r3.u64 = mixer_arg;
        REX_STORE_U64(mixer + kBlockHeader, REX_LOAD_U64(input_block));
        sub_89896898(ctx, base);
        effect_index = REX_LOAD_U8(voice + 90) + 1u;
        status = ctx.r3.u64;
      }
      const uint32_t input_block = REX_LOAD_U32(mixer + kBlock);
      REX_STORE_U64(mixer + kBlockHeader, REX_LOAD_U64(input_block));

      if (uint32_t(status) == 1) {
        for (; effect_index < REX_LOAD_U8(voice + 88); ++effect_index) {
          REX_LOOP_BARRIER();
          const uint32_t effect_start = VoiceProfileTick(ctx, base, kEffectProfile, false);
          const uint32_t effect = REX_LOAD_U32(voice + (26 + effect_index) * 4);
          ctx.r4.u64 = mixer_arg;
          ctx.r3.u64 = effect;
          REX_STORE_U32(effect + 4, 0);
          const uint32_t effect_type = REX_LOAD_U32(effects + effect_index * 8);
          const uint32_t previous_count = REX_LOAD_U8(voice + 89);
          ctx.r9.u64 = uint64_t(previous_count) - effect_index;
          ctx.r10.u64 = REX_LOAD_U32(effect_type + 8);
          ctx.r5.u64 = effect_index > previous_count;
          REX_CALL_INDIRECT_FUNC(ctx.r10.u32);
          status = ctx.r3.u64;
          if (uint32_t(status) == 0) {
            ctx.r6.u64 = kSamples;
            ctx.r5.u64 = effect;
            ctx.r4.u64 = voice;
            ctx.r3.u64 = mixer_arg;
            sub_89885D30(ctx, base);
            status = ctx.r3.u64;
            if (uint32_t(status) == 0) {
              break;
            }
          } else if (effect_index == 0) {
            StoreF(Guest(base, voice + 60), reset_gain);
          }
          const uint32_t effect_end = VoiceProfileTick(ctx, base, kEffectProfile, true);
          const uint32_t effect_time = REX_LOAD_U32(effect + 4);
          REX_STORE_U32(effect + 4, effect_time - effect_start + effect_end);
        }
        if (uint32_t(status) == 1) {
          REX_STORE_U8(voice + 89, REX_LOAD_U8(voice + 88));
        }
      }

      const uint32_t voice_end = VoiceProfileTick(ctx, base, kVoiceProfile, true);
      const uint32_t elapsed = REX_LOAD_U32(voice + 76) - voice_start + voice_end;
      const float prev_a = LoadF(Guest(base, voice + 4));
      const uint32_t history_index = REX_LOAD_U32(voice + 12);
      const float prev_b = LoadF(Guest(base, voice + 8));
      ctx.r9.s64 = static_cast<int32_t>(elapsed);
      ctx.r10.u64 = (history_index + 1) * 4;
      REX_STORE_U32(voice + 76, elapsed);
      REX_STORE_U64(sp + 80, ctx.r9.u64);
      const float ticks = float(ctx.r9.s64);
      ctx.f13.f64 = double(ticks);
      const float average = RecompiledMath::Mul(
          RecompiledMath::Add(RecompiledMath::Add(prev_b, prev_a), ticks), time_scale);
      StoreF(Guest(base, voice), average);
      StoreF(Guest(base, voice + ctx.r10.u32), ticks);
      REX_STORE_U32(voice + 12, REX_LOAD_U32(voice + 12) == 0);
    }
  }

  const uint32_t block_end = VoiceProfileTick(ctx, base, kBlockProfile, true);
  ctx.r3.u64 = status;
  REX_STORE_U32(mixer + kBlockTime, block_end - block_start);
  ctx.r10.u64 = REX_LOAD_U32(block + 12);
  REX_STORE_U32(ctx.r10.u32, block_end - block_start);
  ctx.r1.s64 += 240;
}

}  // namespace

REX_HOOK_RAW(sub_898A6798) {
  if (REXCVAR_GET(mw12_native_voice_block) && !UseRecompiled()) {
    MixVoiceBlock(ctx, base);
  } else {
    __imp__sub_898A6798(ctx, base);
  }
}

REX_HOOK_RAW(sub_8987E3B8) {
  if (UseRecompiled() || LoadU32(Guest(base, ctx.r3.u32) + 40) > 64) {
    __imp__sub_8987E3B8(ctx, base);
    return;
  }
  if (Verify()) {
    VerifyIir(ctx, base);
    return;
  }
  // The guest's float operations run with denormals kept (FPSCR non-IEEE mode off).
  ctx.fpscr.disableFlushMode();
  Iir4<SingleMath>(base, ctx.r3.u32, ctx.r4.u32, LoadF(base + kBiquadConstant));
}

REX_HOOK_RAW(sub_8987F1F0) {
  if (Verify()) {
    VerifyRamp(ctx, base);
    return;
  }
  if (UseRecompiled() || !RampShapeOk(ctx)) {
    __imp__sub_8987F1F0(ctx, base);
    return;
  }
  RampTo(Guest(base, ctx.r3.u32), Guest(base, ctx.r4.u32), ctx.r7.u32 & ~3u, ctx, base);
}

REX_HOOK_RAW(sub_89878860) {
  const uint32_t count = uint32_t(std::max(int32_t(ctx.r9.u32), 0)) + uint32_t(std::max(int32_t(ctx.r10.u32), 0));
  if (Verify()) {
    VerifyPcm16(ctx, base);
    return;
  }
  if (UseRecompiled() || ctx.r8.u32 != 1 || count >= (1u << 16)) {
    __imp__sub_89878860(ctx, base);
    return;
  }
  Pcm16MonoCall(ctx, base, Guest(base, ctx.r4.u32));
}

REX_HOOK_RAW(sub_8987F0C0) {
  if (UseRecompiled() || ctx.r6.u32 > (1u << 20)) {
    __imp__sub_8987F0C0(ctx, base);
    return;
  }
  if (Verify()) {
    VerifyScale(ctx, base);
    return;
  }
  Scale(Guest(base, ctx.r3.u32), Guest(base, ctx.r4.u32), ctx.r6.u32, float(ctx.f1.f64));
}

REX_HOOK_RAW(sub_89885DF0) {
  if (UseRecompiled() || ctx.r6.u32 > (1u << 20)) {
    __imp__sub_89885DF0(ctx, base);
    return;
  }
  if (Verify()) {
    VerifyMixAdd(ctx, base);
    return;
  }
  MixAdd(Guest(base, ctx.r3.u32), Guest(base, ctx.r4.u32), ctx.r6.u32, float(ctx.f1.f64));
}

REX_HOOK_RAW(sub_89884F90) {
  const uint32_t count = ctx.r7.u32;
  if ((count & 7) != 0 || count == 0 || UseRecompiled()) {
    __imp__sub_89884F90(ctx, base);  // the generic version (sub_89884EF0) for other counts
    return;
  }
  if (Verify()) {
    VerifyBiquad(ctx, base);
    return;
  }
  // The guest's float operations run with denormals kept (FPSCR non-IEEE mode off).
  ctx.fpscr.disableFlushMode();
  Biquad8<SingleMath>(Guest(base, ctx.r3.u32), Guest(base, ctx.r4.u32), Guest(base, ctx.r5.u32), Guest(base, ctx.r6.u32), count,
                      LoadF(base + kBiquadConstant));
}

REX_HOOK_RAW(sub_89885A30) {
  const uint32_t count = ctx.r3.u32, src = ctx.r4.u32, dst = ctx.r5.u32;
  // Large counts take the guest's masked main-loop path; overlap of source and output is not expected.
  const bool overlap = dst < src + (count + 2) * 4 && src < dst + count * 4;
  if (UseRecompiled() || count == 0 || count >= 32768 || overlap) {
    __imp__sub_89885A30(ctx, base);
    return;
  }
  if (Verify()) {
    VerifyResample(ctx, base);
    return;
  }
  Resample(base, count, src, Guest(base, dst), Guest(base, ctx.r6.u32), Guest(base, ctx.r7.u32), ctx.r8.u32);
}
