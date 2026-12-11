// MW12 renderer: the memexport word copy on the CPU (see memexport.h).
//
// The shader, as the SDK disassembles it (its disassembler prints every vertex fetch constant as vf0;
// the instruction's const_index 31, select 2 is vertex fetch constant 95, Direct3D's DrawPrimitiveUP
// data):
//     vfetch_full r0, r0.x, vf95, DataFormat=FMT_8_8_8_8, Stride=1, NumFormat=integer
//     mad eA, c1.xxxx, c255.xyxx, c0
//     max eM0, r0, r0
//     sgt oPos, -r_abs[0].xxxx, c255.xxxx      (never rasterized)
// Memexport semantics follow the SDK's translator (spirv_translator_memexport.cpp): eA.x is the stream
// base in dwords, eA.y the element index, eA.z the format (bits 8-13 color format, 0-2 endian, 16
// signed, 17 not normalized, 19 red/blue swap), eA.w the element count; y, z and w carry 2^23 in their
// exponent so the low 23 bits are the integer.

#include "trace_addr.h"
#include "memexport.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>

#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/system/xmemory.h>

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
using namespace rex::graphics;

namespace {

// The shader's microcode (dword values), from the SDK's dump of the running game.
constexpr uint32_t kWordCopyCode[] = {
    0x10011004, 0x00011200, 0xC6000000, 0x00002005, 0x00001200, 0xC2000000, 0x00001007,
    0x00001200, 0xC4000000, 0x00000004, 0x00002200, 0x00000000, 0x05F80000, 0x00062688,
    0x00000001, 0xC80F8020, 0x006C6000, 0x0B01FF00, 0xC80F8021, 0x00000000, 0xE2000000,
    0xC80F803E, 0x046C6C00, 0xA580FF00, 0x00000000, 0x00000000, 0x00000000,
};

constexpr uint32_t kAluConstantBase = 0x4000;    // vertex shader c0 (4 registers per constant)
constexpr uint32_t kFetchConstantBase = 0x4800;  // vertex fetch constant i: 2 registers at 0x4800 + 2 i
// The fetch instruction (dword 12 of the microcode): const_index (bits 20-24) * 3 + select (25-26).
constexpr uint32_t kSourceFetchConstant = ((kWordCopyCode[12] >> 20) & 0x1F) * 3 + ((kWordCopyCode[12] >> 25) & 3);
static_assert(kSourceFetchConstant == 95);
constexpr uint32_t kFormat8888 = 6;              // xenos::ColorFormat::k_8_8_8_8

float Constant(const uint32_t* registers, uint32_t index, uint32_t component) {
  return std::bit_cast<float>(registers[kAluConstantBase + index * 4 + component]);
}

}  // namespace

bool IsMemexportWordCopy(const uint32_t* guest_code, uint32_t dword_count) {
  if (dword_count != std::size(kWordCopyCode)) {
    return false;
  }
  for (uint32_t i = 0; i < dword_count; ++i) {
    if (__builtin_bswap32(guest_code[i]) != kWordCopyCode[i]) {
      return false;
    }
  }
  return true;
}

bool MemexportWordCopyRanges(const uint32_t* registers, uint32_t& source, uint32_t& source_length, uint32_t& dest,
                             uint32_t& dest_length) {
  const float c1x = Constant(registers, 1, 0);
  const float scale[4] = {Constant(registers, 255, 0), Constant(registers, 255, 1),
                          Constant(registers, 255, 0), Constant(registers, 255, 0)};
  uint32_t eA[4];
  for (uint32_t i = 0; i < 4; ++i) {
    volatile float product = c1x * scale[i];
    eA[i] = std::bit_cast<uint32_t>(product + Constant(registers, 0, i));
  }
  if ((eA[0] >> 30) != 1 || (eA[1] >> 23) != 0x96 || (eA[2] >> 23) != 0x96 || (eA[3] >> 23) != 0x96) {
    return false;
  }
  dest = (eA[0] << 2) & 0x1FFFFFFF;
  dest_length = (eA[3] & 0x7FFFFF) * 4;
  const uint32_t fetch0 = registers[kFetchConstantBase + kSourceFetchConstant * 2];
  const uint32_t fetch1 = registers[kFetchConstantBase + kSourceFetchConstant * 2 + 1];
  source = (fetch0 & ~3u) & 0x1FFFFFFF;
  source_length = ((fetch1 >> 2) & 0xFFFFFF) * 4;
  return true;
}

uint32_t ExecuteMemexportWordCopy(rex::memory::Memory* memory, const uint32_t* registers,
                                  const CommandStream::Draw& draw) {
  // eA = c1.xxxx * c255.xyxx + c0, in float like the GPU (no fused multiply-add).
  const float c1x = Constant(registers, 1, 0);
  const float scale[4] = {Constant(registers, 255, 0), Constant(registers, 255, 1),
                          Constant(registers, 255, 0), Constant(registers, 255, 0)};
  uint32_t eA[4];
  for (uint32_t i = 0; i < 4; ++i) {
    volatile float product = c1x * scale[i];  // keep the multiply and the add separate
    eA[i] = std::bit_cast<uint32_t>(product + Constant(registers, 0, i));
  }
  static std::atomic<uint32_t> logged{0};
  if (logged.fetch_add(1, std::memory_order_relaxed) < 6) {
    REXLOG_INFO("[mw12r] memexport word copy: eA {:08X} {:08X} {:08X} {:08X} c1.x {} c255.xy {} {} vf95 {:08X} "
                "{:08X} initiator {:08X} SQ_VS_CONST {:08X}",
                eA[0], eA[1], eA[2], eA[3], c1x, scale[0], scale[1],
                registers[kFetchConstantBase + kSourceFetchConstant * 2],
                registers[kFetchConstantBase + kSourceFetchConstant * 2 + 1], draw.initiator,
                registers[XE_GPU_REG_SQ_VS_CONST]);
  }
  if ((eA[0] >> 30) != 1 || (eA[1] >> 23) != 0x96 || (eA[2] >> 23) != 0x96 || (eA[3] >> 23) != 0x96) {
    return 0;  // the GPU ignores an invalid export address
  }
  const uint32_t base_bytes = eA[0] << 2;
  const uint32_t index = eA[1] & 0x7FFFFF;
  const uint32_t format_info = eA[2];
  const uint32_t count = eA[3] & 0x7FFFFF;
  if (Traced(base_bytes, count * 4)) {
    REXLOG_INFO("[trace] memexport word copy to {:08X} index {} count {} (draw initiator {:08X})", base_bytes, index,
                count, draw.initiator);
  }
  if (index >= count) {
    return 0;
  }
  if (((format_info >> 8) & 0x3F) != kFormat8888 || (format_info & (1u << 16))) {
    static bool reported = false;
    if (!reported) {
      reported = true;
      REXLOG_WARN("[mw12r] memexport word copy: unexpected stream format {:08X}", format_info);
    }
    return 0;
  }
  const bool normalized = !(format_info & (1u << 17));
  const bool swap_red_blue = (format_info & (1u << 19)) != 0;
  if ((format_info & 7) > 3) {
    return 0;  // 64/128-bit swaps move data across dwords: not used by this shader's stream
  }
  const auto export_endian = xenos::Endian(format_info & 3);

  // The source buffer (1 dword per vertex).
  const uint32_t fetch0 = registers[kFetchConstantBase + kSourceFetchConstant * 2];
  const uint32_t fetch1 = registers[kFetchConstantBase + kSourceFetchConstant * 2 + 1];
  const uint32_t source_base = (fetch0 & ~3u);  // address in dwords << 2 = bytes
  const auto source_endian = xenos::Endian(fetch1 & 3);

  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  const uint32_t vertex_count = initiator.num_indices;
  const uint32_t index_offset = registers[XE_GPU_REG_VGT_INDX_OFFSET];
  const bool indexed = initiator.source_select == xenos::SourceSelect::kDMA;
  const bool index32 = initiator.index_size == xenos::IndexFormat::kInt32;
  const auto index_endian = xenos::Endian(draw.index_size >> 30);

  uint32_t written = 0;
  for (uint32_t vertex = 0; vertex < vertex_count; ++vertex) {
    uint32_t vertex_index = vertex;
    if (indexed) {
      if (index32) {
        uint32_t raw;
        std::memcpy(&raw, memory->TranslatePhysical(draw.index_base + vertex * 4), 4);
        vertex_index = xenos::GpuSwap(raw, index_endian);
      } else {
        uint16_t raw;
        std::memcpy(&raw, memory->TranslatePhysical(draw.index_base + vertex * 2), 2);
        vertex_index = xenos::GpuSwap(raw, index_endian);
      }
    }
    vertex_index = (vertex_index + index_offset) & 0xFFFFFF;
    uint32_t raw;
    std::memcpy(&raw, memory->TranslatePhysical(source_base + vertex_index * 4), 4);
    const uint32_t value = xenos::GpuSwap(raw, source_endian);
    // FMT_8_8_8_8, integer: the four bytes as 0..255.
    float component[4] = {float(value & 0xFF), float((value >> 8) & 0xFF),
                          float((value >> 16) & 0xFF), float(value >> 24)};
    if (swap_red_blue) {
      std::swap(component[0], component[2]);
    }
    uint32_t packed = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      const float c = normalized ? std::clamp(component[i], 0.0f, 1.0f) * 255.0f
                                 : std::clamp(component[i], 0.0f, 255.0f);
      packed |= uint32_t(std::lround(c)) << (i * 8);
    }
    const uint32_t stored = xenos::GpuSwap(packed, export_endian);
    std::memcpy(memory->TranslatePhysical(base_bytes + index * 4), &stored, 4);
    ++written;
  }
  return written;
}

}  // namespace mw12::render
