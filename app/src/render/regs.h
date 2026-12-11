// MW12 renderer: reading the Xenos register file kept by the command stream.
//
// The register layouts (unions with bitfields) come from the SDK's rex/graphics/registers.h, which is
// header-only; nothing of the SDK's GPU emulation is linked.

#pragma once

#include <bit>
#include <algorithm>
#include <cstdint>

#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
namespace reg = rex::graphics::reg;
// The register indices (XE_GPU_REG_*).
using namespace rex::graphics;

class Regs {
 public:
  explicit Regs(const uint32_t* values) : values_(values) {}

  uint32_t operator[](uint32_t index) const { return values_[index]; }
  float Float(uint32_t index) const { return std::bit_cast<float>(values_[index]); }

  template <typename T>
  T Get() const {
    T value;
    value.value = values_[T::register_index];
    return value;
  }
  template <typename T>
  T Get(uint32_t index) const {
    T value;
    value.value = values_[index];
    return value;
  }

  // Shader constants: float c[i] of the vertex shader at 0x4000 + 4 * i, of the pixel shader at
  // 0x4000 + 4 * (256 + i) (as D3D lays them out: SQ_VS_CONST / SQ_PS_CONST bases 0 and 256).
  // The 512 float constants are shared: SQ_VS_CONST / SQ_PS_CONST place each stage's 256 (base in
  // float4 units, bits 0-8; D3D uses 0 and 256). A pixel base never written counts as 256.
  const uint32_t* VertexConstants() const {
    return values_ + 0x4000 + std::min<uint32_t>(values_[XE_GPU_REG_SQ_VS_CONST] & 0x1FF, 256) * 4;
  }
  const uint32_t* PixelConstants() const {
    const uint32_t ps_const = values_[XE_GPU_REG_SQ_PS_CONST];
    return values_ + 0x4000 + (ps_const ? std::min<uint32_t>(ps_const & 0x1FF, 256) : 256) * 4;
  }
  const uint32_t* FetchConstant(uint32_t dword_index) const { return values_ + 0x4800 + dword_index; }
  const uint32_t* BoolConstants() const { return values_ + 0x4900; }
  const uint32_t* LoopConstants() const { return values_ + 0x4908; }

  const uint32_t* raw() const { return values_; }

 private:
  const uint32_t* values_;
};

// Color render target registers per MRT index (RB_COLOR_INFO, RB_COLOR1_INFO...).
constexpr uint32_t kColorInfoRegisters[4] = {0x2001, 0x2003, 0x2004, 0x2005};
constexpr uint32_t kBlendControlRegisters[4] = {0x2201, 0x2209, 0x220A, 0x220B};

// Xenos EDRAM tiles are 80x16 samples of 32 bits.
constexpr uint32_t kEdramTileWidth = 80;
constexpr uint32_t kEdramTileHeight = 16;

}  // namespace mw12::render
