// MW12 renderer, deko3d backend (docs/deko3d-plan.md): NIR from the Xenos translator (NirShaderKey::deko3d) compiled
// by NAK, called directly instead of through NVK, and wrapped as a DKSH program (control section + code section)
// that dkShaderInitialize takes.

#include "deko_shader.h"

#include <cstring>
#include <mutex>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"

namespace mw12::render {

namespace {

// DKSH layout (deko3d source/dksh.h).
constexpr uint32_t kDkshMagic = 0x48534B44;  // "DKSH"
struct DkshHeader {
  uint32_t magic, header_sz, control_sz, code_sz, programs_off, num_programs;
};
struct DkshProgramHeader {
  uint32_t type, entrypoint, num_gprs, constbuf1_off, constbuf1_sz, per_warp_scratch_sz;
  union {
    struct {
      uint32_t alt_entrypoint, alt_num_gprs;
    } vert;
    struct {
      bool has_table_3d1, early_fragment_tests, post_depth_coverage, persample_invocation;
      uint32_t table_3d1[4];
      uint32_t param_d8;
      uint16_t param_65b, param_489;
    } frag;
    uint32_t words[9];
  };
  uint32_t reserved;
};
static_assert(sizeof(DkshHeader) == 24, "DkshHeader");
static_assert(sizeof(DkshProgramHeader) == 64, "DkshProgramHeader");
constexpr uint32_t kDkshAlign = 0x100;
constexpr uint32_t kCodePadding = 0x30;  // the code section starts with 0x30 bytes before the SPH (uam's output)
constexpr uint32_t kSphBytes = 0x50;     // Maxwell's shader program header, 20 words

// The Switch's GM20B as NVK sees it (nouveau winsys: chipset 0x12b, shader model 53).
const nak_compiler* Compiler() {
  static std::once_flag once;
  static nak_compiler* compiler = nullptr;
  std::call_once(once, [] {
    nv_device_info info{};
    info.type = NV_DEVICE_TYPE_SOC;
    info.chipset = 0x12b;
    info.sm = 53;
    info.gpc_count = 1;
    info.tpc_count = 2;
    info.mp_per_tpc = 1;
    info.max_warps_per_mp = 64;
    info.cls_eng3d = 0xb197;    // MAXWELL_B
    info.cls_compute = 0xb1c0;  // MAXWELL_COMPUTE_B
    info.cls_copy = 0xb0b5;     // MAXWELL_DMA_COPY_A
    info.cls_eng2d = 0x902d;
    info.cls_m2mf = 0xa140;
    info.cls_gpfifo = 0xb06f;
    info.max_smem_per_wg_kB = 48;
    compiler = nak_compiler_create(&info);
  });
  return compiler;
}

uint32_t AlignUp(uint32_t value, uint32_t align) { return (value + align - 1) & ~(align - 1); }

}  // namespace

uint64_t NirOutputsWritten(const nir_shader* nir) { return nir->info.outputs_written; }

const char* XenosNirBuildStamp();  // xenos_nir.cpp

const char* DekoShaderBuildStamp() {
  static const std::string stamp = std::string(__DATE__ " " __TIME__ " / ") + XenosNirBuildStamp();
  return stamp.c_str();
}

bool BuildRectListGeometryShader(uint64_t outputs, DekoShaderBinary& out, std::string& error) {
  // Xenos rectangle lists (shaders/rect_list.gs.glsl, built here as NIR for NAK): every 3 vertices are 3 corners
  // of a rectangle; the corner with the right angle is opposite the longest edge, the fourth is a + b - c. Every
  // output the vertex shader writes (position and its vec4 interpolators) is passed on.
  const nak_compiler* nak = Compiler();
  if (!nak) {
    error = "nak_compiler_create failed";
    return false;
  }
  glsl_type_singleton_init_or_ref();
  nir_builder builder = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, nak_nir_options(nak), "rect_list_gs");
  nir_builder* b = &builder;
  nir_shader* s = b->shader;
  s->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
  s->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
  s->info.gs.vertices_in = 3;
  s->info.gs.vertices_out = 4;
  s->info.gs.invocations = 1;
  s->info.gs.active_stream_mask = 1;
  nir_variable* ins[64] = {};
  nir_variable* outs[64] = {};
  outputs |= uint64_t(1) << VARYING_SLOT_POS;
  for (uint32_t slot = 0; slot < 64; ++slot) {
    if (!(outputs & (uint64_t(1) << slot)) || (slot != VARYING_SLOT_POS && slot < VARYING_SLOT_VAR0)) {
      continue;
    }
    ins[slot] = nir_variable_create(s, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 3, 0), "in");
    ins[slot]->data.location = int(slot);
    outs[slot] = nir_variable_create(s, nir_var_shader_out, glsl_vec4_type(), "out");
    outs[slot]->data.location = int(slot);
  }
  nir_def* p[3];
  for (uint32_t i = 0; i < 3; ++i) {
    nir_def* pos = nir_load_array_var_imm(b, ins[VARYING_SLOT_POS], i);
    p[i] = nir_fdiv(b, nir_channels(b, pos, 0x3), nir_channel(b, pos, 3));
  }
  const auto length2 = [&](nir_def* v) { return nir_fdot2(b, v, v); };
  nir_def* d01 = length2(nir_fsub(b, p[1], p[0]));
  nir_def* d12 = length2(nir_fsub(b, p[2], p[1]));
  nir_def* d20 = length2(nir_fsub(b, p[0], p[2]));
  nir_def* c = nir_bcsel(b, nir_iand(b, nir_fge(b, d01, d12), nir_fge(b, d01, d20)), nir_imm_int(b, 2),
                         nir_bcsel(b, nir_fge(b, d12, d20), nir_imm_int(b, 0), nir_imm_int(b, 1)));
  nir_def* a = nir_bcsel(b, nir_ieq_imm(b, c, 2), nir_imm_int(b, 0), nir_iadd_imm(b, c, 1));
  nir_def* d = nir_bcsel(b, nir_ieq_imm(b, c, 0), nir_imm_int(b, 2), nir_iadd_imm(b, c, -1));
  // Strip c, a, b, fourth: triangles (c, a, b) and (a, fourth, b) share the diagonal and keep the input's winding.
  for (nir_def* corner : {c, a, d}) {
    for (uint32_t slot = 0; slot < 64; ++slot) {
      if (ins[slot]) nir_store_var(b, outs[slot], nir_load_array_var(b, ins[slot], corner), 0xF);
    }
    nir_emit_vertex(b, 0);
  }
  for (uint32_t slot = 0; slot < 64; ++slot) {
    if (ins[slot]) {
      nir_def* va = nir_load_array_var(b, ins[slot], a);
      nir_def* vb = nir_load_array_var(b, ins[slot], d);
      nir_def* vc = nir_load_array_var(b, ins[slot], c);
      nir_store_var(b, outs[slot], nir_fsub(b, nir_fadd(b, va, vb), vc), 0xF);
    }
  }
  nir_emit_vertex(b, 0);
  nir_end_primitive(b, 0);
  nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
  const bool ok = CompileDekoShader(s, out, error);
  ralloc_free(s);
  glsl_type_singleton_decref();
  return ok;
}

bool CompileDekoShader(nir_shader* nir, DekoShaderBinary& out, std::string& error) {
  out = {};
  const nak_compiler* nak = Compiler();
  if (!nak) {
    error = "nak_compiler_create failed";
    return false;
  }
  const bool fragment = nir->info.stage == MESA_SHADER_FRAGMENT;
  const bool geometry = nir->info.stage == MESA_SHADER_GEOMETRY;
  if (!fragment && !geometry && nir->info.stage != MESA_SHADER_VERTEX) {
    error = "only vertex, geometry and fragment shaders";
    return false;
  }
  // As the Vulkan runtime does with a NIR stage (vk_pipeline.c): the driver's compiler options, which NAK's passes
  // rely on (the translator builds with neutral ones).
  nir->options = nak_nir_options(nak);
  nak_preprocess_nir(nir, nak);
  nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
  out.interpolators_read = uint16_t(nir->info.inputs_read >> VARYING_SLOT_VAR0);
  nak_fs_key fs_key{};
  nak_shader_bin* bin = nak_compile_shader(nir, false, nak, nir_variable_mode(0), fragment ? &fs_key : nullptr, false);
  if (!bin) {
    error = "nak_compile_shader failed";
    return false;
  }
  const nak_shader_info& info = bin->info;

  DkshProgramHeader program{};
  program.type = fragment ? 1 : geometry ? 2 : 0;  // DkshProgramType_Fragment / _Geometry / _Vertex
  program.entrypoint = kCodePadding;
  program.num_gprs = info.num_gprs;
  program.per_warp_scratch_sz = info.slm_size * 32;  // slm_size is per thread
  if (fragment) {
    program.frag.early_fragment_tests = info.fs.early_fragment_tests;
    program.frag.post_depth_coverage = info.fs.post_depth_coverage;
    program.frag.persample_invocation = info.fs.uses_sample_shading;
    // uam's values (E:/NFS_MW12_NX_dump/deko3d_d0): by the number of colour outputs, from the SPH's omap (word 18,
    // 4 bits a target), and 0x11 when the shader writes depth.
    uint32_t outputs = 0;
    for (uint32_t target = 0; target < 8; ++target) {
      outputs += ((info.hdr[18] >> (target * 4)) & 0xF) != 0;
    }
    program.frag.param_d8 = outputs > 2 ? 0x20806080 : 0x087F6080;
    program.frag.param_65b = info.fs.writes_depth ? 0x11 : 0;
  }

  const uint32_t code_bytes = AlignUp(kCodePadding + kSphBytes + bin->code_size, kDkshAlign);
  out.code.assign(code_bytes, 0);
  std::memcpy(out.code.data() + kCodePadding, info.hdr, kSphBytes);
  std::memcpy(out.code.data() + kCodePadding + kSphBytes, bin->code, bin->code_size);

  DkshHeader header{};
  header.magic = kDkshMagic;
  header.header_sz = sizeof(DkshHeader);
  header.control_sz = kDkshAlign;
  header.code_sz = code_bytes;
  header.programs_off = sizeof(DkshHeader);
  header.num_programs = 1;
  out.control.assign(kDkshAlign, 0);
  std::memcpy(out.control.data(), &header, sizeof(header));
  std::memcpy(out.control.data() + sizeof(header), &program, sizeof(program));

  out.num_gprs = info.num_gprs;
  out.num_instrs = info.num_instrs;
  out.static_cycles = info.num_static_cycles;
  out.spills = info.num_spills_to_mem;
  nak_shader_bin_destroy(bin);
  return true;
}

bool BuildDekoTestShaders(DekoShaderBinary& vertex, DekoShaderBinary& fragment, std::string& error) {
  const nak_compiler* nak = Compiler();
  if (!nak) {
    error = "nak_compiler_create failed";
    return false;
  }
  // Vertex: a triangle over the whole target from the vertex index (no vertex buffers).
  nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, nak_nir_options(nak), "deko_test_vs");
  nir_variable* position = nir_variable_create(vb.shader, nir_var_shader_out, glsl_vec4_type(), "position");
  position->data.location = VARYING_SLOT_POS;
  nir_def* index = nir_load_vertex_id(&vb);
  nir_def* x = nir_bcsel(&vb, nir_ieq_imm(&vb, index, 1), nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
  nir_def* y = nir_bcsel(&vb, nir_ieq_imm(&vb, index, 2), nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
  nir_store_var(&vb, position, nir_vec4(&vb, x, y, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)), 0xF);
  // Fragment: the colour from deko3d uniform buffer 0 (constant bank 2), as the translator's deko3d ABI reads it.
  nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nak_nir_options(nak), "deko_test_fs");
  nir_variable* color = nir_variable_create(fb.shader, nir_var_shader_out, glsl_vec4_type(), "color");
  color->data.location = FRAG_RESULT_DATA0;
  _nir_ldc_nv_indices ldc{};
  ldc.align_mul = 16;
  nir_store_var(&fb, color, _nir_build_ldc_nv(&fb, 4, 32, nir_imm_int(&fb, 2), nir_imm_int(&fb, 0), ldc), 0xF);
  const bool ok = CompileDekoShader(vb.shader, vertex, error) && CompileDekoShader(fb.shader, fragment, error);
  ralloc_free(vb.shader);
  ralloc_free(fb.shader);
  return ok;
}

}  // namespace mw12::render
