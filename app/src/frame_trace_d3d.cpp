// Frame timeline (rex/system/frame_trace.h): spans on the game's Direct3D submit path, to measure what encoding the
// GPU commands costs the game's threads, and to see how each device's command buffers reach the ring.
// Span b = r3 (the device or object).
// One relaxed load per call while off.
#include <rex/hook.h>
#include <rex/ppc.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/system/frame_trace.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>
#include <array>
#include <bit>
#include <cstring>
#if defined(_WIN32)
#include <windows.h>
#else
extern "C" bool Mw12DirectStreamActive();
#endif

#include "render/direct_stream.h"

REXCVAR_DEFINE_INT32(mw12_direct_verify_device, 0, "MW12",
                     "Compare D3D-origin ALU constant runs with emitted PM4 on this device (-1: all)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_direct_indexed_census, false, "MW12",
                    "Frame trace: classify indexed draws by dirty banks and ordinary D3D tail eligibility")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_direct_indexed_verify_stride, 0, "MW12",
                    "Compare the direct encoder with PM4 every Nth indexed call per thread (0: off)");
#if defined(__SWITCH__)
REXCVAR_DECLARE(bool, mw12_renderer);
REXCVAR_DEFINE_INT32(mw12_direct_alu_device, 0, "MW12",
                     "Emit a packed direct ALU record on this D3D recording device (0: off)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif
REXCVAR_DEFINE_INT32(mw12_direct_indexed_device, 0, "MW12",
                     "Direct indexed D3D device address (0: off, -1: all eligible devices)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace {
constexpr uint32_t kLastWritten = 48;

uint32_t IndexedWordsIfFits(uint32_t writer, uint32_t soft, uint32_t hard, uint64_t vs, uint64_t ps,
                           uint32_t fetch, uint32_t state) {
  if (!writer || (writer & 3) || soft <= writer || hard <= writer) return 0;
  const uint32_t alu_groups = std::popcount(vs) + std::popcount(ps);
  const uint32_t fetch_groups = std::popcount(fetch);
  const uint32_t state_words = std::popcount(state);
  const uint32_t words = mw12::render::direct::kIndexedFixedWords + 16 * alu_groups + 6 * fetch_groups + state_words;
  // Bound the original sequence too. It can add headers and alignment before
  // each run and may switch segments before the fetch flush or draw tail.
  const uint32_t bytes = 4 * (words + 1) + 16 * alu_groups + 8 * fetch_groups + 4 * state_words + 16;
  return bytes < soft - writer && bytes < hard - writer ? words : 0;
}

template <bool Verify = false>
bool EmitDirectIndexed(PPCContext& ctx, uint8_t* base, uint32_t* scratch = nullptr) {
  namespace direct = mw12::render::direct;
  const uint32_t device = ctx.r3.u32;
  const uint32_t count = ctx.r7.u32;
  if (count > 65535 || REX_LOAD_U64(device + 16) || REX_LOAD_U64(device + 32) ||
      (REX_LOAD_U8(device + 11068) & 1)) {
    return false;
  }
  const uint64_t vs = REX_LOAD_U64(device);
  const uint64_t ps = REX_LOAD_U64(device + 8);
  const uint64_t fetch_state = REX_LOAD_U64(device + 24);
  const uint32_t fetch = uint32_t(fetch_state);
  const uint32_t state = uint32_t(std::rotl(fetch_state, 9) >> 32) & 0xfffff800u;
  const uint32_t writer = REX_LOAD_U32(device + kLastWritten);
  const uint32_t soft = REX_LOAD_U32(device + 56);
  const uint32_t hard = REX_LOAD_U32(device + 52);
  const uint32_t words = IndexedWordsIfFits(writer, soft, hard, vs, ps, fetch, state);
  if (!words) return false;
  const uint32_t index = REX_LOAD_U32(device + 12812);
  if (!index) return false;
  const uint32_t flags = REX_LOAD_U32(index);
  const bool wide = flags >> 31;
  const uint32_t address = REX_LOAD_U32(index + 24) + (ctx.r6.u32 << (wide ? 2 : 1));
  const uint32_t mode = REX_LOAD_U8(device + 12563);
  const uint32_t viz = (REX_LOAD_U8(device + 12498 + mode) & 0x3fu) | (mode ? 0x100u : 0);
  const uint32_t initiator = (count << 16) | (ctx.r4.u32 & 0x3fu) | (wide ? 0x800u : 0);
  const uint32_t dma_base = (address & 0x1fffffffu) + (((address >> 20) + 0x200u) & 0x1000u);
  const uint32_t dma_size = (std::rotl(flags, 1) & 0xc0000000u) | (wide ? count * 2 : count);
  uint32_t dest = writer;
  const auto write = [&](uint32_t value) {
    dest += 4;
    if constexpr (Verify) {
      *scratch++ = __builtin_bswap32(value);
    } else {
      REX_STORE_U32(dest, value);
    }
  };
  write(direct::IndexedHeader(words));
  write(uint32_t(vs >> 32));
  write(uint32_t(vs));
  write(uint32_t(ps >> 32));
  write(uint32_t(ps));
  write(fetch);
  write(state);
  const auto copy_runs = [&](uint64_t remaining, uint32_t source, uint32_t stride) {
    while (remaining) {
      const uint32_t start = std::countl_zero(remaining);
      const uint32_t run = std::countl_one(remaining << start);
      if constexpr (Verify) {
        std::memcpy(scratch, REX_RAW_ADDR(source + stride * start), stride * run);
        scratch += stride * run / 4;
      } else {
        std::memcpy(REX_RAW_ADDR(dest + 4), REX_RAW_ADDR(source + stride * start), stride * run);
      }
      dest += stride * run;
      const uint32_t end = start + run;
      remaining &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
    }
  };
  copy_runs(vs, (device + 1920) & ~15u, 64);
  copy_runs(ps, (device + 6016) & ~15u, 64);
  copy_runs(uint64_t(fetch) << 32, device + 1152, 24);
  copy_runs(uint64_t(state) << 32, device + 10596, 4);
  write(ctx.r5.u32);
  write(viz);
  write(initiator);
  write(dma_base);
  write(dma_size);
  if constexpr (Verify) return true;
  if (vs) REX_STORE_U64(device, 0);
  if (ps) REX_STORE_U64(device + 8, 0);
  if (fetch_state) REX_STORE_U64(device + 24, 0);
  REX_STORE_U32(device + kLastWritten, dest);
  ctx.r3.u64 = writer + 8;
  return true;
}

bool DirectIndexedRendererEnabled() {
#if defined(_WIN32)
  using IsActive = bool (*)();
  static const auto is_active = reinterpret_cast<IsActive>(
      GetProcAddress(GetModuleHandleW(nullptr), "Mw12DirectStreamActive"));
  return is_active && is_active();
#else
  return Mw12DirectStreamActive();
#endif
}

bool TraceGuestReadable(uint32_t address, uint32_t bytes) {
  auto* memory = rex::system::kernel_memory();
  const uint32_t last = address + bytes - 1;
  if (!memory || !address || last < address) return false;
  auto* heap = memory->LookupHeap(address);
  return heap && heap == memory->LookupHeap(last) &&
         heap->QueryRangeAccess(address, last) != rex::memory::PageAccess::kNoAccess;
}
}  // namespace

#define MW12_TRACE_D3D(addr)                                            \
  extern "C" void __imp__sub_##addr(PPCContext& __restrict, uint8_t*); \
  REX_HOOK_RAW(sub_##addr) {                                            \
    rex::trace::Span span(rex::trace::kFunc, 0x##addr##u, ctx.r3.u32);  \
    __imp__sub_##addr(ctx, base);                                       \
  }

// Draws (indexed, non-indexed, another variant) and RunCommandBuffer.
extern "C" void __imp__sub_89664EC8(PPCContext& __restrict, uint8_t*);
namespace {
[[gnu::noinline]] void VerifyDirectIndexed(PPCContext& ctx, uint8_t* base, bool log_result = false) {
  namespace direct = mw12::render::direct;
  const auto mark = [](uint8_t phase, uint32_t a, uint32_t b) {
    if (rex::trace::Active()) rex::trace::detail::Record(rex::trace::kMark, phase, a, b);
  };
  const uint32_t device = ctx.r3.u32;
  uint32_t reasons = 0;
  for (unsigned bank = 0; bank < 5; ++bank) {
    if (REX_LOAD_U64(device + 8 * bank)) reasons |= 1u << bank;
  }
  if (REX_LOAD_U8(device + 11068) & 1) reasons |= 1u << 5;
  if (ctx.r7.u32 > 65535) reasons |= 1u << 6;
  const uint32_t writer = REX_LOAD_U32(device + kLastWritten);
  const uint32_t hard_end = REX_LOAD_U32(device + 52);
  const uint64_t fetch_state = REX_LOAD_U64(device + 24);
  const uint32_t fetch = uint32_t(fetch_state);
  const uint32_t state = uint32_t(std::rotl(fetch_state, 9) >> 32) & 0xfffff800u;
  if (!IndexedWordsIfFits(writer, REX_LOAD_U32(device + 56), hard_end, REX_LOAD_U64(device),
                          REX_LOAD_U64(device + 8), fetch, state)) {
    reasons |= 1u << 7;
  }
  mark('J', device, reasons);
  if (!(reasons & ~0xbu)) {
    const uint32_t index = REX_LOAD_U32(device + 12812);
    if (TraceGuestReadable(index, 28)) {
      std::array<uint32_t, 2500> encoded;
      if (!EmitDirectIndexed<true>(ctx, base, encoded.data())) {
        __imp__sub_89664EC8(ctx, base);
        return;
      }
      uint32_t read = 0;
      const auto next = [&] { return __builtin_bswap32(encoded[read++]); };
      const uint32_t header = next();
      const uint64_t vs_high = next();
      const uint64_t vs = (vs_high << 32) | next();
      const uint64_t ps_high = next();
      const uint64_t ps = (ps_high << 32) | next();
      const uint32_t encoded_fetch = next();
      const uint32_t encoded_state = next();
      std::array<uint32_t, 2500> expected;
      uint32_t words = 0;
      const auto record_runs = [&](uint64_t mask, uint32_t reg, uint32_t stride) {
        while (mask) {
          const uint32_t start = std::countl_zero(mask);
          const uint32_t run = std::countl_one(mask << start);
          expected[words++] = ((stride * run - 1) << 16) | (reg + stride * start);
          for (uint32_t i = 0; i < stride * run; ++i) {
            expected[words++] = next();
          }
          const uint32_t end = start + run;
          mask &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
        }
      };
      record_runs(vs, 0x4000, 16);
      record_runs(ps, 0x4400, 16);
      record_runs(uint64_t(encoded_fetch) << 32, 0x4800, 6);
      if (encoded_fetch) {
        for (uint32_t word : {0x00025000u, 0u, 0x00025000u, 0u}) expected[words++] = word;
      }
      record_runs(uint64_t(encoded_state) << 32, 0x2280, 1);
      expected[words++] = 0x2102;
      expected[words++] = next();
      expected[words++] = 0xc0032201;
      for (uint32_t i = 0; i < 4; ++i) expected[words++] = next();
      __imp__sub_89664EC8(ctx, base);
      if (!log_result && !rex::trace::Active()) return;
      uint32_t result = UINT32_MAX;
      const uint32_t after = REX_LOAD_U32(device + kLastWritten);
      if (writer && after > writer && !((writer | after) & 3) && after - writer <= 12 * 1024 &&
          TraceGuestReadable(writer + 4, after - writer)) {
        result = header == direct::IndexedHeader(read - 1) ? 0 : UINT32_MAX;
        uint32_t cursor = writer;
        for (uint32_t i = 0; i < words && !result;) {
          while (cursor < after && REX_LOAD_U32(cursor + 4) == 0x80000000u) cursor += 4;
          const uint32_t length = 2 + ((expected[i] >> 16) & 0x3fffu);
          if (length > (after - cursor) / 4) {
            result = UINT32_MAX;
            break;
          }
          for (uint32_t end = i + length; i < end; ++i) {
            cursor += 4;
            const uint32_t observed = REX_LOAD_U32(cursor);
            if (observed != expected[i]) {
              mark('K', expected[i], observed);
              result = i + 1;
              break;
            }
          }
        }
        if (!result && cursor != after) result = words + 1;
      }
      mark('j', device, result);
      if (log_result) {
        REXLOG_INFO("[direct] indexed encoder comparison: result {} ({} PM4 words)", result, words);
      }
      return;
    }
  }
  __imp__sub_89664EC8(ctx, base);
}
}  // namespace

REX_HOOK_RAW(sub_89664EC8) {
  const uint32_t device = ctx.r3.u32;
  rex::trace::Span span(rex::trace::kFunc, 0x89664ec8u, device);
  if (rex::trace::Active() && REXCVAR_GET(mw12_direct_indexed_census)) {
    VerifyDirectIndexed(ctx, base);
    return;
  }
  if (const int32_t stride = REXCVAR_GET(mw12_direct_indexed_verify_stride); stride > 0) {
    thread_local uint32_t verify_counter = 0;
    if (++verify_counter >= uint32_t(stride)) {
      verify_counter = 0;
      VerifyDirectIndexed(ctx, base, true);
      return;
    }
  }
  const int32_t selection = REXCVAR_GET(mw12_direct_indexed_device);
  if (selection && (selection == -1 || uint32_t(selection) == device) && DirectIndexedRendererEnabled() &&
      EmitDirectIndexed(ctx, base)) {
    return;
  }
  __imp__sub_89664EC8(ctx, base);
}
MW12_TRACE_D3D(896645A8)
MW12_TRACE_D3D(89664AB0)
extern "C" void __imp__sub_89663110(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89663110) {
  rex::trace::Span span(rex::trace::kFunc, 0x89663110u, ctx.r3.u32);
  const uint32_t object = ctx.r4.u32;
  const uint32_t device = ctx.r3.u32;
  if (!rex::trace::Active() || !TraceGuestReadable(device, kLastWritten + 4)) {
    __imp__sub_89663110(ctx, base);
    return;
  }
  const uint32_t before = REX_LOAD_U32(device + kLastWritten);
  rex::trace::detail::Record(rex::trace::kMark, 'D', object, device);
  __imp__sub_89663110(ctx, base);
  if (!rex::trace::Active()) return;

  const uint32_t after = REX_LOAD_U32(device + kLastWritten);
  // A moved writer may have submitted multiple segments. Only inspect a single
  // contiguous append, and abandon it if any packet spans the end.
  if (!before || after <= before || after - before > 64 * 1024 ||
      ((before | after) & 3) || !TraceGuestReadable(before + 4, after - before)) {
    rex::trace::detail::Record(rex::trace::kMark, 'N', before, after);
    return;
  }
  const uint32_t words = (after - before) / 4;
  for (uint32_t offset = 0; offset < words;) {
    const uint32_t packet = before + 4 + offset * 4;
    const uint32_t header = REX_LOAD_U32(packet);
    const uint32_t kind = header >> 30;
    const uint32_t size = !header || kind == 2 ? 1 : kind == 1 ? 3 : 2 + ((header >> 16) & 0x3fff);
    if (size > words - offset) {
      rex::trace::detail::Record(rex::trace::kMark, 'N', packet, after);
      break;
    }
    const uint32_t opcode = (header >> 8) & 0x7f;
    if (kind == 3 && size == 3 && (opcode == 0x3f || opcode == 0x37)) {
      const uint32_t address = REX_LOAD_U32(packet + 4) & 0x1fffffffu;
      const uint32_t length = REX_LOAD_U32(packet + 8) & 0xfffffu;
      if (length >= 1024) {
        rex::trace::detail::Record(rex::trace::kMark, 'I', address, length);
      }
    }
    offset += size;
  }
}
// Emit helpers: runs of registers, ALU constants, fetch constants, the 0x2388 block (it carries the
// coherency / WAIT_REG_MEM sync packets: left alone), shaders, render targets.
MW12_TRACE_D3D(8966FF80)
extern "C" void __imp__sub_89670318(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_89670318) {
  const uint32_t device = ctx.r3.u32;
  rex::trace::Span span(rex::trace::kFunc, 0x89670318u, device);
  const int32_t selected = rex::trace::Active() ? REXCVAR_GET(mw12_direct_verify_device) : 0;
  const uint32_t first = ctx.r5.u32;
  const uint64_t mask = ctx.r4.u64;
  const uint32_t source = ctx.r6.u32 & ~15u;
#if defined(__SWITCH__)
  const auto direct_device = uint32_t(REXCVAR_GET(mw12_direct_alu_device));
  if (direct_device && direct_device == device && REXCVAR_GET(mw12_renderer) && !selected && mask &&
      (first == 0x4000 || first == 0x4400)) {
    const uint32_t before = REX_LOAD_U32(device + kLastWritten);
    const uint32_t limit = REX_LOAD_U32(device + 52);
    const uint32_t payload = 2 + 16 * std::popcount(mask);
    const uint32_t bytes = 4 * (payload + 1);
    if (before && !(before & 3) && limit > before && limit - before > bytes + 12) {
      namespace direct = mw12::render::direct;
      REX_STORE_U32(before + 4, direct::AluHeader(first == 0x4400, payload));
      REX_STORE_U32(before + 8, uint32_t(mask >> 32));
      REX_STORE_U32(before + 12, uint32_t(mask));
      uint32_t dest = before + 16;
      for (uint64_t remaining = mask; remaining;) {
        const uint32_t start = std::countl_zero(remaining);
        const uint32_t run = std::countl_one(remaining << start);
        std::memcpy(base + dest, base + source + 64 * start, 64 * run);
        dest += 64 * run;
        const uint32_t end = start + run;
        remaining &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
        ctx.r5.u64 = first + 16 * end;
      }
      REX_STORE_U32(device + kLastWritten, before + bytes);
      ctx.r4.u64 = before + bytes;
      return;
    }
  }
#endif
  if ((selected != -1 && (!selected || uint32_t(selected) != device)) ||
      (first != 0x4000 && first != 0x4400) || !mask ||
      !TraceGuestReadable(device, kLastWritten + 4) || !TraceGuestReadable(source, 4096)) {
    __imp__sub_89670318(ctx, base);
    return;
  }

  // The guest copies one aligned 64-byte constant block for each high-to-low
  // dirty bit. Prepare the expected runs directly from the API input.
  std::array<uint32_t, 1024 + 32> expected;
  uint32_t words = 0;
  uint64_t remaining = mask;
  while (remaining) {
    const uint32_t start = std::countl_zero(remaining);
    const uint32_t run = std::countl_one(remaining << start);
    expected[words++] = ((16 * run - 1) << 16) | (first + 16 * start);
    for (uint32_t word = 0; word < 16 * run; ++word) {
      expected[words++] = REX_LOAD_U32(source + 64 * start + 4 * word);
    }
    const uint32_t end = start + run;
    remaining &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
  }

  const uint32_t before = REX_LOAD_U32(device + kLastWritten);
  __imp__sub_89670318(ctx, base);
  if (!rex::trace::Active()) return;
  const uint32_t after = REX_LOAD_U32(device + kLastWritten);
  const bool forward = before && after > before && !((before | after) & 3);
  const uint32_t emitted_words = forward ? (after - before) / 4 : UINT32_MAX;
  // The inline PPC helper pads each payload to a 16-byte boundary. The
  // slow path can switch segments, so only compare the contiguous case.
  if (!forward || emitted_words < words || emitted_words > words + 32 * 3 ||
      !TraceGuestReadable(before + 4, 4 * emitted_words)) {
    rex::trace::detail::Record(rex::trace::kMark, 'U', device, words);
    rex::trace::detail::Record(rex::trace::kMark, 'u', emitted_words, before);
    return;
  }
  uint32_t actual = 0;
  for (uint32_t word = 0; word < words;) {
    while (actual < emitted_words && REX_LOAD_U32(before + 4 + 4 * actual) == 0x80000000u) {
      ++actual;
    }
    const uint32_t packet_words = 2 + (expected[word] >> 16);
    if (packet_words > emitted_words - actual) {
      rex::trace::detail::Record(rex::trace::kMark, 'X', device, word);
      return;
    }
    for (uint32_t end = word + packet_words; word < end; ++word, ++actual) {
      if (REX_LOAD_U32(before + 4 + 4 * actual) != expected[word]) {
        rex::trace::detail::Record(rex::trace::kMark, 'X', device, word);
        return;
      }
    }
  }
  if (actual != emitted_words) {
    rex::trace::detail::Record(rex::trace::kMark, 'X', device, words);
    return;
  }
  rex::trace::detail::Record(rex::trace::kMark, 'V', device, words);
}
MW12_TRACE_D3D(896701C0)
MW12_TRACE_D3D(89670040)
MW12_TRACE_D3D(896710B0)
MW12_TRACE_D3D(8966FBF0)
// Clear and Resolve.
MW12_TRACE_D3D(8967E990)
MW12_TRACE_D3D(8967EAC8)
// Buffer submission: the block switch, and every caller of the indirect-buffer writer sub_896675B0.
MW12_TRACE_D3D(89668568)
MW12_TRACE_D3D(89667FE0)
MW12_TRACE_D3D(89668520)
MW12_TRACE_D3D(89679750)
MW12_TRACE_D3D(896798E0)
MW12_TRACE_D3D(8967C670)
MW12_TRACE_D3D(8967CBE8)
MW12_TRACE_D3D(89678FD0)
// MW12_TRACE_D3D(89662B00)  // hooked in gpu_wait_diag.cpp (duplicate symbol on the PC link)
MW12_TRACE_D3D(89660920)

// sub_896675B0: writes an INDIRECT_BUFFER packet. Its arguments are not mapped yet: r3 in the span, r4-r7 as marks.
extern "C" void __imp__sub_896675B0(PPCContext& __restrict, uint8_t*);
REX_HOOK_RAW(sub_896675B0) {
  if (rex::trace::Active()) {
    rex::trace::detail::Record(rex::trace::kMark, 'P', ctx.r4.u32, ctx.r5.u32);
    rex::trace::detail::Record(rex::trace::kMark, 'P', ctx.r6.u32, ctx.r7.u32);
  }
  rex::trace::Span span(rex::trace::kFunc, 0x896675B0u, ctx.r3.u32);
  __imp__sub_896675B0(ctx, base);
}
