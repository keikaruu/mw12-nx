// MW12 renderer, deko3d backend: a shader compiled by NAK and wrapped as a DKSH program (docs/deko3d-plan.md).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct nir_shader;

namespace mw12::render {

struct DekoShaderBinary {
  std::vector<uint8_t> control;  // DkShaderMaker::control (DkshHeader + one DkshProgramHeader), 0x100 bytes
  std::vector<uint8_t> code;     // the code section: 0x30 bytes, the SPH, the machine code; a multiple of 0x100
  uint32_t num_gprs = 0, num_instrs = 0, spills = 0;
  // A pixel shader: the interpolators (VARYING_SLOT_VAR0 + N, bit N) it still reads after NAK's optimisations - the
  // ones its vertex shader must export (NirShaderKey::interpolators_read).
  uint16_t interpolators_read = 0;
  uint64_t static_cycles = 0;
};

// nir from TranslateXenosToNir with NirShaderKey::deko3d; consumed (NAK lowers it in place). Horizon builds only.
bool CompileDekoShader(nir_shader* nir, DekoShaderBinary& out, std::string& error);
// Xenos rectangle lists for deko3d: a geometry shader passing on the vertex shader's outputs (a mask of
// VARYING_SLOT_*: the position and its VAR interpolators) with the fourth corner of each rectangle.
bool BuildRectListGeometryShader(uint64_t outputs, DekoShaderBinary& out, std::string& error);
// The outputs a shader writes (nir_shader_info::outputs_written), for callers without NIR's headers.
uint64_t NirOutputsWritten(const nir_shader* nir);
// When this file and the NIR translator were compiled: the shader disk cache (pipelines.cpp) drops its entries when
// either changes.
const char* DekoShaderBuildStamp();
// The deko3d self-test's pair (deko_test.cpp): a full-target triangle, coloured from deko3d uniform buffer 0.
bool BuildDekoTestShaders(DekoShaderBinary& vertex, DekoShaderBinary& fragment, std::string& error);

}  // namespace mw12::render
