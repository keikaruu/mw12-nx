// MW12 renderer (Switch): the game's Xenos microcode translated straight into NIR for NVK (docs/nir-retranslator.md).
// No Mesa headers here: the renderer includes this file with its own flags.
#pragma once

#include <cstdint>
#include <string>

struct nir_shader;

namespace mw12::render {

// What a pipeline fixes about one of its shaders: emitted as constants in the NIR instead of read at run time.
struct NirShaderKey {
  uint32_t road_planar = 0;
  // Vertex shaders: the decode word of each vertex fetch instruction in program order (the shared block's v[79..82]
  // layout: destination swizzle, packed format, signed, normalized, exp_adjust).
  uint32_t fetch_codes[16] = {};
  // Bits 16-31 of each fetch slot's sampler word: exp_adjust (0-5, signed), PWL gamma per result component (6-9),
  // biased (2x - 1) per result component (10-13). Slots 0-15 pixel, 16-31 vertex.
  uint16_t texture_conversions[32] = {};
  // The library's SPEC_CONSTANT_* bits the pipeline sets (alpha test function, fixed16 render targets...).
  uint32_t spec_constants = 0;
  // Pixel shaders: the register that receives the pixel position and facing (SQ_CONTEXT_MISC param_gen), or
  // UINT32_MAX for none.
  uint32_t param_gen_register = UINT32_MAX;
  // The shared block carries NVK's combined image/sampler handle per slot (v[84 + slot]: x 2D, y 3D, z cube):
  // fetches sample by handle (one constant bank load) instead of through the heaps' descriptors.
  bool texture_handles = false;
  // deko3d's ABI instead of NVK's (docs/deko3d-plan.md): the three uniform buffers are read straight from constant
  // banks 2-4 (deko3d uniform buffers 0-2: vertex constants, pixel constants, the shared block) with ldc_nv, and
  // textures only by handle (texture_handles is implied). The NIR then goes to NAK without NVK's descriptor lowering.
  bool deko3d = false;
  // Vertex shaders: the interpolators the pipeline's pixel shader reads (bit N: interpolator N); the others are not
  // exported. deko3d links no stages: an unread export was computed and written anyway (depth-only passes too).
  uint16_t interpolators_read = 0xFFFF;
};

struct NirTranslation {
  nir_shader* shader = nullptr;  // owned: FreeNir
  std::string error;             // why there is no shader (an instruction not translated yet...)
};

// type 0 vertex, 1 pixel; guest_code in guest byte order.
NirTranslation TranslateXenosToNir(uint32_t type, const uint32_t* guest_code, uint32_t dword_count,
                                   const NirShaderKey& key);
void FreeNir(nir_shader* shader);

}  // namespace mw12::render
