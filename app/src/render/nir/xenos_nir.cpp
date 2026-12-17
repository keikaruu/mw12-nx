// MW12 renderer (Switch): Xenos microcode -> NIR (see xenos_nir.h, docs/nir-retranslator.md).
//
// The SDK's ShaderTranslator (xenia's, BSD) parses the microcode; this class turns each parsed instruction into NIR
// with the arithmetic of the shader library (tools/shaders/XenosRecomp, the translation whose images were checked:
// plain IEEE operations, log of |x|, rcp/rsq kept finite...) and the renderer's contract of
// tools/shaders/shader_common.h (sets 0-3 bindless heaps, set 4 the constant buffers, interpolator N at location N).
// What the pipeline fixes (vertex formats, texture conversions, alpha test, fixed16 targets) is emitted as
// constants, so no run-time branch is left for it.
#include "render/nir/xenos_nir.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <rex/graphics/format/ucode.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/pipeline/shader/translator.h>
#include <rex/string/buffer.h>

#include "nir.h"
#include "nir_builder.h"

namespace mw12::render {
namespace {

using rex::graphics::InstructionOperand;
using rex::graphics::InstructionResult;
using rex::graphics::InstructionStorageAddressingMode;
using rex::graphics::InstructionStorageSource;
using rex::graphics::InstructionStorageTarget;
using rex::graphics::ParsedAluInstruction;
using rex::graphics::ParsedExecInstruction;
using rex::graphics::ParsedTextureFetchInstruction;
using rex::graphics::ParsedVertexFetchInstruction;
using rex::graphics::Shader;
using rex::graphics::SwizzleSource;
namespace ucode = rex::graphics::ucode;
namespace xenos = rex::graphics::xenos;

// The library's specialisation bits (tools/shaders/shader_common.h).
constexpr uint32_t kSpecAlphaTest = 1u << 1;
constexpr uint32_t kSpecAlphaFuncShift = 16;
constexpr uint32_t kSpecFixed16Rt0 = 1u << 24;
constexpr uint32_t kSpecShadowGather = 1u << 10;  // slot 15 point-filtered (the renderer's kSpecShadowGather)

// The shared block (uint4 units, shader_common.h).
constexpr uint32_t kSharedSlotTextures = 0, kSharedSlotInvSize = 32, kSharedMisc = 64, kSharedAlpha = 65,
                   kSharedNdcOffset = 66, kSharedLoops = 71, kSharedMemExport = 83,
                   kSharedSlotHandles = 84;
constexpr uint32_t kSharedCount = 116;

constexpr float kFltMax = 3.402823466e+38f;

// An empty set of compiler options: Mesa replaces it with the driver's when the pipeline clones the shader.
const nir_shader_compiler_options kNoOptions = {};

class XenosNirTranslator : public rex::graphics::ShaderTranslator {
 public:
  explicit XenosNirTranslator(const NirShaderKey& key) : key_(key) {}

  nir_shader* TakeShader() {
    nir_shader* s = shader_;
    shader_ = nullptr;
    return s;
  }
  const std::string& error() const { return error_; }
  ~XenosNirTranslator() override {
    if (shader_) {
      ralloc_free(shader_);
    }
  }

 protected:
  void EmitTranslationError(const char* message, bool is_fatal) override {
    if (is_fatal && error_.empty()) {
      error_ = message;
    }
  }
  void Fail(const char* message) {
    if (error_.empty()) {
      error_ = message;
    }
  }

  void StartTranslation() override;
  std::vector<uint8_t> CompleteTranslation() override;

  void ProcessExecInstructionBegin(const ParsedExecInstruction& instr) override;
  void ProcessExecInstructionEnd(const ParsedExecInstruction& instr) override;
  void ProcessLoopStartInstruction(const rex::graphics::ParsedLoopStartInstruction& instr) override;
  void ProcessLoopEndInstruction(const rex::graphics::ParsedLoopEndInstruction& instr) override;
  void ProcessCallInstruction(const rex::graphics::ParsedCallInstruction&) override {
    Fail("call (not translated yet)");
  }
  void ProcessReturnInstruction(const rex::graphics::ParsedReturnInstruction&) override {
    Fail("return (not translated yet)");
  }
  void ProcessJumpInstruction(const rex::graphics::ParsedJumpInstruction& instr) override;
  // Shaders with jumps run their control flow as a dispatch loop (the library's `switch (pc)`): every control
  // flow instruction is `if (pc == i) { ...; pc = i + 1 unless it moved pc }`, a jump sets pc, the loop repeats
  // while pc is inside the program.
  void PreProcessControlFlowInstructions(std::vector<ucode::ControlFlowInstruction> instrs) override;
  void ProcessControlFlowInstructionBegin(uint32_t cf_index) override;
  void ProcessControlFlowInstructionEnd(uint32_t cf_index) override;
  void ProcessVertexFetchInstruction(const ParsedVertexFetchInstruction& instr) override;
  void ProcessTextureFetchInstruction(const ParsedTextureFetchInstruction& instr) override;
  void ProcessAluInstruction(const ParsedAluInstruction& instr, uint8_t) override;

 private:
  // --- Resources ---
  nir_def* UboVec4(uint32_t binding, nir_def* index, bool as_uint);
  nir_def* FloatConstant(uint32_t index, nir_def* relative);
  nir_def* SharedUint4(uint32_t index) { return UboVec4(2, nir_imm_int(b(), int(index)), true); }
  nir_def* SharedFloat4(uint32_t index) { return nir_u2f32(b(), SharedUint4(index)); }  // not used for bits
  nir_def* SharedBitsAsFloat(uint32_t index) { return SharedUint4(index); }

  // --- Registers and state ---
  nir_deref_instr* Register(uint32_t index, InstructionStorageAddressingMode mode);
  nir_def* LoadOperandStorage(const InstructionOperand& operand);
  nir_def* OperandComponents(nir_def* storage, const InstructionOperand& operand, uint32_t count = 4);
  void StoreResult(const InstructionResult& result, nir_def* value);
  nir_def* PredicateMatches(bool condition) {
    nir_def* p = nir_load_var(b(), var_p0_);
    return condition ? p : nir_inot(b(), p);
  }

  nir_def* VectorOperation(const ParsedAluInstruction& instr, nir_def* const* operands);
  nir_def* ScalarOperation(const ParsedAluInstruction& instr, nir_def* const* operands);
  nir_def* PwlGammaToLinear(nir_def* gamma);
  nir_def* PackNorm(nir_def* value, uint32_t bits, nir_def* is_signed, nir_def* normalized);
  nir_def* Swap32(nir_def* v, nir_def* endian);
  void MemExport(uint32_t element);
  nir_deref_instr* MemExportWindow();
  void PixelEpilogue();
  void VertexEpilogue();

  nir_builder* b() { return &builder_; }

  const NirShaderKey& key_;
  nir_shader* shader_ = nullptr;
  nir_builder builder_{};
  std::string error_;

  nir_variable* var_registers_ = nullptr;  // vec4[register count]
  nir_variable* var_p0_ = nullptr;
  nir_variable* var_ps_ = nullptr;
  nir_variable* var_a0_ = nullptr;
  nir_variable* var_al_ = nullptr;
  nir_variable* var_tex_lod_ = nullptr;
  nir_variable* var_ea_ = nullptr;     // memory export address (eA)
  nir_variable* var_em_[5] = {};      // memory export data (eM0-4)
  nir_variable* var_gradients_h_ = nullptr;  // vec3, setGradientH
  nir_variable* var_gradients_v_ = nullptr;  // vec3, setGradientV
  bool ShadowGatherApplies(const ParsedTextureFetchInstruction& instr, uint32_t slot) const {
    if (!is_pixel_shader() || slot != 15 || !(key_.spec_constants & kSpecShadowGather) ||
        instr.opcode != ucode::FetchOpcode::kTextureFetch || instr.dimension != xenos::FetchOpDimension::k2D ||
        key_.texture_conversions[15] != 0 || instr.attributes.use_register_lod ||
        instr.attributes.use_register_gradients) {
      return false;
    }
    auto tap = [](float o) { return std::fabs(o) <= 1.0f && o * 2.0f == std::floor(o * 2.0f); };
    return tap(instr.attributes.offset_x) && tap(instr.attributes.offset_y);
  }
  nir_variable* var_heap_2d_ = nullptr;
  nir_variable* var_heap_3d_ = nullptr;
  nir_variable* var_heap_cube_ = nullptr;
  nir_variable* var_cube_directions_ = nullptr;  // vec3[4]: directions kept by the cube instruction
  nir_variable* var_cube_index_ = nullptr;
  nir_variable* var_samplers_ = nullptr;
  nir_variable* var_ubo_[3] = {};
  nir_variable* var_inputs_[16] = {};       // pixel shader interpolators / vertex attributes
  nir_variable* var_interpolators_[16] = {};  // vertex shader exports
  nir_variable* var_position_ = nullptr;
  nir_variable* var_colors_[4] = {};
  nir_variable* var_depth_ = nullptr;
  uint32_t register_count_ = 0;
  uint32_t vertex_fetch_index_ = 0;
  uint32_t exec_ifs_ = 0;  // ifs the current exec opened
  bool dispatch_ = false;    // jumps: the dispatch loop on pc
  uint32_t cf_count_ = 0;
  uint32_t cf_current_ = 0;
  nir_variable* var_pc_ = nullptr;
  bool end_seen_ = false;
  // Loops: per nesting level the outer aL and the iteration counter (the Xenos keeps an aL stack).
  struct Loop {
    nir_variable* outer_al;
    nir_variable* counter;
    uint32_t constant;
  };
  std::vector<Loop> loops_;
  // exec_end clears `alive` (inside its condition); the execs after one test it.
  nir_variable* var_alive_ = nullptr;
};

// --- Resources -------------------------------------------------------------------------------------------------

nir_def* XenosNirTranslator::UboVec4(uint32_t binding, nir_def* index, bool as_uint) {
  if (key_.deko3d) {
    // deko3d: uniform buffer id N is constant bank N + 2 (c0 the driver's, c1 the shader's own constants).
    _nir_ldc_nv_indices ldc{};
    ldc.align_mul = 16;
    (void)as_uint;  // the bits are the same; the users interpret them
    return _nir_build_ldc_nv(b(), 4, 32, nir_imm_int(b(), int(binding + 2)), nir_imul_imm(b(), index, 16), ldc);
  }
  // As spirv_to_nir builds a uniform buffer access: resource index -> descriptor -> cast -> element. NVK's
  // descriptor lowering turns it into a constant bank access (the set 4 buffers are bound as banks).
  // (The nir_* index macros mix a positional and designated initializers, which C++ refuses.)
  _nir_vulkan_resource_index_indices index_info{};
  index_info.desc_set = 4;
  index_info.binding = binding;
  index_info.desc_type = nir_descriptor_type_uniform_buffer;
  index_info.resource_type = nir_resource_type_uniform_buffer;
  nir_def* resource = _nir_build_vulkan_resource_index(b(), 4, 32, nir_imm_int(b(), 0), index_info);
  _nir_load_vulkan_descriptor_indices descriptor_info{};
  descriptor_info.desc_type = nir_descriptor_type_uniform_buffer;
  nir_def* descriptor = _nir_build_load_vulkan_descriptor(b(), 4, 32, resource, descriptor_info);
  const glsl_type* element = as_uint ? glsl_uvec4_type() : glsl_vec4_type();
  const uint32_t length = binding == 2 ? kSharedCount : 256;
  const glsl_type* array = glsl_array_type(element, length, 16);
  nir_deref_instr* cast = nir_build_deref_cast_with_alignment(b(), descriptor, nir_var_mem_ubo, array, 0, 16, 0);
  return nir_load_deref(b(), nir_build_deref_array(b(), cast, index));
}

nir_def* XenosNirTranslator::FloatConstant(uint32_t index, nir_def* relative) {
  nir_def* i = nir_imm_int(b(), int(index));
  if (relative) {
    // As the library's accessors: the address register moves within the 256 constants.
    i = nir_umin(b(), nir_iadd(b(), i, relative), nir_imm_int(b(), 255));
  }
  return UboVec4(is_pixel_shader() ? 1 : 0, i, false);
}

// --- Translation set-up --------------------------------------------------------------------------------------------

void XenosNirTranslator::StartTranslation() {
  const bool pixel = is_pixel_shader();
  builder_ = nir_builder_init_simple_shader(pixel ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX, &kNoOptions,
                                            "%s", pixel ? "mw12_xenos_ps" : "mw12_xenos_vs");
  shader_ = builder_.shader;
  // Vertex shaders: no fused multiply-adds, as the library's `precise float4 oPos` (DXC's NoContraction). Other
  // passes over the same geometry still use library shaders with depth test EQUAL / LEQUAL: a position a bit
  // apart z-fought with them (console nir1: the road's white layer and flickering tunnel lights).
  if (!pixel) builder_.fp_math_ctrl = nir_fp_exact;

  register_count_ = std::max<uint32_t>(register_count(), 1);
  var_registers_ = nir_local_variable_create(builder_.impl, glsl_array_type(glsl_vec4_type(), register_count_, 0), "r");
  var_p0_ = nir_local_variable_create(builder_.impl, glsl_bool_type(), "p0");
  var_ps_ = nir_local_variable_create(builder_.impl, glsl_float_type(), "ps");
  var_a0_ = nir_local_variable_create(builder_.impl, glsl_int_type(), "a0");
  var_al_ = nir_local_variable_create(builder_.impl, glsl_int_type(), "aL");
  var_tex_lod_ = nir_local_variable_create(builder_.impl, glsl_float_type(), "texLod");
  nir_store_var(b(), var_p0_, nir_imm_false(b()), 1);
  nir_store_var(b(), var_ps_, nir_imm_float(b(), 0.0f), 1);
  nir_store_var(b(), var_a0_, nir_imm_int(b(), 0), 1);
  nir_store_var(b(), var_al_, nir_imm_int(b(), 0), 1);
  nir_store_var(b(), var_tex_lod_, nir_imm_float(b(), 0.0f), 1);
  var_gradients_h_ = nir_local_variable_create(builder_.impl, glsl_vec_type(3), "gradients_h");
  var_gradients_v_ = nir_local_variable_create(builder_.impl, glsl_vec_type(3), "gradients_v");
  nir_store_var(b(), var_gradients_h_, nir_imm_vec3(b(), 0.0f, 0.0f, 0.0f), 0x7);
  nir_store_var(b(), var_gradients_v_, nir_imm_vec3(b(), 0.0f, 0.0f, 0.0f), 0x7);
  var_ea_ = nir_local_variable_create(builder_.impl, glsl_vec4_type(), "eA");
  nir_store_var(b(), var_ea_, nir_imm_vec4(b(), 0, 0, 0, 0), 0xF);
  for (uint32_t i = 0; i < 5; ++i) {
    var_em_[i] = nir_local_variable_create(builder_.impl, glsl_vec4_type(), "eM");
    nir_store_var(b(), var_em_[i], nir_imm_vec4(b(), 0, 0, 0, 0), 0xF);
  }
  var_alive_ = nir_local_variable_create(builder_.impl, glsl_bool_type(), "alive");
  nir_store_var(b(), var_alive_, nir_imm_true(b()), 1);

  // Sets 0 and 3: the 2D image heap and the sampler heap (runtime arrays, as the library declares them).
  var_heap_2d_ = nir_variable_create(
      shader_, nir_var_uniform,
      glsl_array_type(glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), 0, 0), "g_Texture2DHeap");
  var_heap_2d_->data.descriptor_set = 0;
  var_heap_2d_->data.binding = 0;
  var_heap_2d_->data.resource_type = nir_resource_type_sampled_image;
  var_heap_3d_ = nir_variable_create(
      shader_, nir_var_uniform,
      glsl_array_type(glsl_texture_type(GLSL_SAMPLER_DIM_3D, false, GLSL_TYPE_FLOAT), 0, 0), "g_Texture3DHeap");
  var_heap_3d_->data.descriptor_set = 1;
  var_heap_3d_->data.binding = 0;
  var_heap_3d_->data.resource_type = nir_resource_type_sampled_image;
  var_heap_cube_ = nir_variable_create(
      shader_, nir_var_uniform,
      glsl_array_type(glsl_texture_type(GLSL_SAMPLER_DIM_CUBE, false, GLSL_TYPE_FLOAT), 0, 0), "g_TextureCubeHeap");
  var_heap_cube_->data.descriptor_set = 2;
  var_heap_cube_->data.binding = 0;
  var_heap_cube_->data.resource_type = nir_resource_type_sampled_image;
  var_cube_directions_ =
      nir_local_variable_create(builder_.impl, glsl_array_type(glsl_vec_type(3), 4, 0), "cube_directions");
  var_cube_index_ = nir_local_variable_create(builder_.impl, glsl_uint_type(), "cube_index");
  nir_store_var(b(), var_cube_index_, nir_imm_int(b(), 0), 1);
  for (uint32_t i = 0; i < 4; ++i) {
    nir_store_deref(b(), nir_build_deref_array_imm(b(), nir_build_deref_var(b(), var_cube_directions_), i),
                    nir_imm_vec3(b(), 0.0f, 0.0f, 1.0f), 0x7);
  }
  var_samplers_ = nir_variable_create(shader_, nir_var_uniform, glsl_array_type(glsl_bare_sampler_type(), 0, 0),
                                      "g_SamplerHeap");
  var_samplers_->data.descriptor_set = 3;
  var_samplers_->data.binding = 0;
  var_samplers_->data.resource_type = nir_resource_type_sampler;
  static const char* kUboNames[3] = {"g_UboVertex", "g_UboPixel", "g_UboShared"};
  for (uint32_t i = 0; i < 3; ++i) {
    const glsl_type* element = i == 2 ? glsl_uvec4_type() : glsl_vec4_type();
    const glsl_struct_field field = glsl_struct_field(glsl_array_type(element, i == 2 ? kSharedCount : 256, 16), "v");
    var_ubo_[i] = nir_variable_create(shader_, nir_var_mem_ubo,
                                      glsl_interface_type(&field, 1, GLSL_INTERFACE_PACKING_STD430, false, kUboNames[i]),
                                      kUboNames[i]);
    var_ubo_[i]->data.descriptor_set = 4;
    var_ubo_[i]->data.binding = i;
    var_ubo_[i]->data.resource_type = nir_resource_type_uniform_buffer;
  }

  // Registers start at 0 (as the library declares them).
  for (uint32_t r = 0; r < register_count_; ++r) {
    nir_store_deref(b(), nir_build_deref_array_imm(b(), nir_build_deref_var(b(), var_registers_), r),
                    nir_imm_vec4(b(), 0, 0, 0, 0), 0xF);
  }

  if (pixel) {
    // Interpolator N -> register N.
    const uint32_t count = std::min<uint32_t>(register_count_, 16);
    for (uint32_t i = 0; i < count; ++i) {
      nir_variable* in = nir_variable_create(shader_, nir_var_shader_in, glsl_vec4_type(), "interpolator");
      in->data.location = VARYING_SLOT_VAR0 + i;
      in->data.interpolation = INTERP_MODE_NONE;
      var_inputs_[i] = in;
      nir_store_deref(b(), nir_build_deref_array_imm(b(), nir_build_deref_var(b(), var_registers_), i),
                      nir_load_var(b(), in), 0xF);
    }
    // param_gen: the pixel position (minus the half pixel) and facing in one register.
    if (key_.param_gen_register < register_count_) {
      nir_def* coord = nir_channels(b(), nir_load_frag_coord(b()), 0x3);
      nir_def* face = nir_bcsel(b(), nir_load_front_face(b(), 1), nir_imm_float(b(), 1.0f), nir_imm_float(b(), -1.0f));
      nir_def* xy = nir_fmul(b(), nir_fadd_imm(b(), coord, -0.5f), nir_vec2(b(), face, nir_imm_float(b(), 1.0f)));
      nir_store_deref(b(),
                      nir_build_deref_array_imm(b(), nir_build_deref_var(b(), var_registers_), key_.param_gen_register),
                      nir_vec4(b(), nir_channel(b(), xy, 0), nir_channel(b(), xy, 1), nir_imm_float(b(), 0.0f),
                               nir_imm_float(b(), 0.0f)),
                      0xF);
    }
    for (uint32_t i = 0; i < 4; ++i) {
      var_colors_[i] = nir_variable_create(shader_, nir_var_shader_out, glsl_vec4_type(), "color");
      var_colors_[i]->data.location = FRAG_RESULT_DATA0 + i;
    }
  } else {
    var_position_ = nir_variable_create(shader_, nir_var_shader_out, glsl_vec4_type(), "position");
    var_position_->data.location = VARYING_SLOT_POS;
    var_position_->data.invariant = true;  // the library's `precise float4 oPos`
    nir_store_var(b(), var_position_, nir_imm_vec4(b(), 0, 0, 0, 0), 0xF);
    // Every interpolator written, zero by default (as the library): NVK drops the ones no pixel shader reads.
    for (uint32_t i = 0; i < 16; ++i) {
      if (!((key_.interpolators_read >> i) & 1)) {
        continue;  // no pixel shader reads it (its writes are left out, see ProcessAluInstruction's exports)
      }
      var_interpolators_[i] = nir_variable_create(shader_, nir_var_shader_out, glsl_vec4_type(), "interpolator");
      var_interpolators_[i]->data.location = VARYING_SLOT_VAR0 + i;
      nir_store_var(b(), var_interpolators_[i], nir_imm_vec4(b(), 0, 0, 0, 0), 0xF);
    }
  }
}

std::vector<uint8_t> XenosNirTranslator::CompleteTranslation() {
  for (; exec_ifs_; --exec_ifs_) {
    nir_pop_if(b(), nullptr);
  }
  if (!loops_.empty()) {
    Fail("loop without an end");
    return {};
  }
  if (dispatch_) {
    nir_break_if(b(), nir_uge_imm(b(), nir_load_var(b(), var_pc_), cf_count_));
    nir_pop_loop(b(), nullptr);
  }
  if (is_pixel_shader()) {
    PixelEpilogue();
  } else {
    VertexEpilogue();
  }
  nir_validate_shader(shader_, "mw12 xenos translation");
  // What spirv_to_nir leaves filled in (inputs read, outputs written, discard...), for NVK's passes before NAK's.
  nir_shader_gather_info(shader_, nir_shader_get_entrypoint(shader_));
  return {};
}

void XenosNirTranslator::VertexEpilogue() {
  // Position to host clip space (NDC scale and offset, then the half pixel), as the library's vertex shaders.
  nir_def* pos = nir_load_var(b(), var_position_);
  nir_def* misc = SharedUint4(kSharedMisc);
  nir_def* alpha = SharedUint4(kSharedAlpha);
  nir_def* offset = SharedUint4(kSharedNdcOffset);
  nir_def* half_pixel = nir_channels(b(), misc, 0xC);           // zw (float bits)
  nir_def* ndc_scale = nir_channels(b(), alpha, 0xC);           // zw
  nir_def* ndc_offset = nir_channels(b(), offset, 0x3);         // xy
  nir_def* w = nir_channel(b(), pos, 3);
  nir_def* xy = nir_channels(b(), pos, 0x3);
  xy = nir_fadd(b(), nir_fmul(b(), xy, ndc_scale), nir_fmul(b(), ndc_offset, w));
  xy = nir_fadd(b(), xy, nir_fmul(b(), half_pixel, w));
  if (key_.deko3d) {
    // deko3d (upper-left origin) puts clip y = +1 on image row 0, Vulkan puts -1 there: y negated here, so every
    // render target holds what it holds under Vulkan (a lower-left origin flipped the targets the textures read).
    xy = nir_vec2(b(), nir_channel(b(), xy, 0), nir_fneg(b(), nir_channel(b(), xy, 1)));
  }
  nir_store_var(b(), var_position_,
                nir_vec4(b(), nir_channel(b(), xy, 0), nir_channel(b(), xy, 1), nir_channel(b(), pos, 2), w), 0xF);
}

void XenosNirTranslator::PixelEpilogue() {
  if (key_.spec_constants & kSpecAlphaTest) {
    // alphaTestValue with the function the pipeline fixed: kill when the comparison fails.
    nir_def* alpha = nir_channel(b(), nir_load_var(b(), var_colors_[0]), 3);
    nir_def* threshold = nir_channel(b(), SharedUint4(kSharedAlpha), 0);
    nir_def* pass;
    switch ((key_.spec_constants >> kSpecAlphaFuncShift) & 7) {
      case 0: pass = nir_imm_false(b()); break;
      case 1: pass = nir_flt(b(), alpha, threshold); break;
      case 2: pass = nir_feq(b(), alpha, threshold); break;
      case 3: pass = nir_fge(b(), threshold, alpha); break;
      case 4: pass = nir_flt(b(), threshold, alpha); break;
      case 5: pass = nir_fneu(b(), alpha, threshold); break;
      case 6: pass = nir_fge(b(), alpha, threshold); break;
      default: pass = nir_imm_true(b()); break;
    }
    nir_terminate_if(b(), nir_inot(b(), pass));
  }
  for (uint32_t i = 0; i < 4; ++i) {
    if (key_.spec_constants & (kSpecFixed16Rt0 << i)) {
      // Signed fixed -32...32 targets are snorm images holding value / 32.
      nir_store_var(b(), var_colors_[i], nir_fmul_imm(b(), nir_load_var(b(), var_colors_[i]), 1.0 / 32.0), 0xF);
    }
  }
}

// --- Control flow ----------------------------------------------------------------------------------------------

void XenosNirTranslator::ProcessExecInstructionBegin(const ParsedExecInstruction& instr) {
  exec_ifs_ = 0;
  if (end_seen_) {
    // After an exec_end only what a conditional end left alive runs (folds away after an unconditional one).
    nir_push_if(b(), nir_load_var(b(), var_alive_));
    ++exec_ifs_;
  }
  switch (instr.type) {
    case ParsedExecInstruction::Type::kUnconditional:
      break;
    case ParsedExecInstruction::Type::kConditional: {
      // Vertex b0-15 are bits 0-15 of the shared booleans, pixel b0-15 (constants 128-143) bits 16-31.
      const uint32_t index = instr.bool_constant_index;
      uint32_t bit;
      if (index < 16) {
        bit = index;
      } else if (index >= 128 && index < 144) {
        bit = 16 + (index - 128);
      } else {
        Fail("boolean constant outside the shared block");
        bit = 0;
      }
      nir_def* bools = nir_channel(b(), SharedUint4(kSharedMisc), 0);
      nir_def* set = nir_i2b(b(), nir_iand_imm(b(), bools, 1u << bit));
      nir_push_if(b(), instr.condition ? set : nir_inot(b(), set));
      ++exec_ifs_;
      break;
    }
    case ParsedExecInstruction::Type::kPredicated:
      nir_push_if(b(), PredicateMatches(instr.condition));
      ++exec_ifs_;
      break;
  }
}

void XenosNirTranslator::ProcessExecInstructionEnd(const ParsedExecInstruction& instr) {
  if (instr.is_end) {
    // The shader ends here (inside the exec's condition when it has one).
    nir_store_var(b(), var_alive_, nir_imm_false(b()), 1);
    end_seen_ = true;
    if (dispatch_) {
      nir_store_var(b(), var_pc_, nir_imm_int(b(), int(cf_count_)), 1);
    }
  }
  for (; exec_ifs_; --exec_ifs_) {
    nir_pop_if(b(), nullptr);
  }
}

void XenosNirTranslator::PreProcessControlFlowInstructions(std::vector<ucode::ControlFlowInstruction> instrs) {
  using C = ucode::ControlFlowOpcode;
  bool jumps = false, calls = false, loops = false;
  for (const auto& cf : instrs) {
    jumps |= cf.opcode() == C::kCondJmp;
    calls |= cf.opcode() == C::kCondCall || cf.opcode() == C::kReturn;
    loops |= cf.opcode() == C::kLoopStart;
  }
  if (calls) {
    Fail("call / return (not translated yet)");
    return;
  }
  if (!jumps) {
    return;
  }
  if (loops) {
    Fail("loop in a shader with jumps (not translated yet)");
    return;
  }
  dispatch_ = true;
  cf_count_ = uint32_t(instrs.size());
  var_pc_ = nir_local_variable_create(builder_.impl, glsl_uint_type(), "pc");
  nir_store_var(b(), var_pc_, nir_imm_int(b(), 0), 1);
  nir_push_loop(b());
}

void XenosNirTranslator::ProcessControlFlowInstructionBegin(uint32_t cf_index) {
  cf_current_ = cf_index;
  if (dispatch_) {
    nir_push_if(b(), nir_ieq_imm(b(), nir_load_var(b(), var_pc_), cf_index));
  }
}

void XenosNirTranslator::ProcessControlFlowInstructionEnd(uint32_t cf_index) {
  if (dispatch_) {
    // On to the next instruction unless this one moved pc (a jump taken, the end of the program).
    nir_def* pc = nir_load_var(b(), var_pc_);
    nir_store_var(b(), var_pc_, nir_bcsel(b(), nir_ieq_imm(b(), pc, cf_index), nir_imm_int(b(), int(cf_index + 1)), pc),
                  1);
    nir_pop_if(b(), nullptr);
  }
}

void XenosNirTranslator::ProcessJumpInstruction(const rex::graphics::ParsedJumpInstruction& instr) {
  if (!dispatch_) {
    Fail("jump outside the dispatch loop");
    return;
  }
  using J = rex::graphics::ParsedJumpInstruction::Type;
  nir_def* taken;
  switch (instr.type) {
    case J::kUnconditional:
      taken = nir_imm_true(b());
      break;
    case J::kConditional: {
      const uint32_t index = instr.bool_constant_index;
      const uint32_t bit = index < 16 ? index : index >= 128 && index < 144 ? 16 + (index - 128) : 0;
      if (!(index < 16 || (index >= 128 && index < 144))) {
        Fail("boolean constant outside the shared block");
      }
      nir_def* set = nir_i2b(b(), nir_iand_imm(b(), nir_channel(b(), SharedUint4(kSharedMisc), 0), 1u << bit));
      taken = instr.condition ? set : nir_inot(b(), set);
      break;
    }
    default:
      taken = PredicateMatches(instr.condition);
      break;
  }
  nir_store_var(b(), var_pc_,
                nir_bcsel(b(), taken, nir_imm_int(b(), int(instr.target_address)), nir_load_var(b(), var_pc_)), 1);
}

void XenosNirTranslator::ProcessLoopStartInstruction(const rex::graphics::ParsedLoopStartInstruction& instr) {
  if (end_seen_) {
    Fail("loop after an exec_end");
    return;
  }
  // The loop constant (count bits 0-7, start of aL 8-15, signed step 16-23) as the GPU registers hold it.
  Loop loop;
  loop.constant = instr.loop_constant_index;
  loop.outer_al = nir_local_variable_create(builder_.impl, glsl_int_type(), "aL_outer");
  loop.counter = nir_local_variable_create(builder_.impl, glsl_int_type(), "loop_counter");
  nir_def* value = nir_channel(b(), SharedUint4(kSharedLoops + loop.constant / 4), loop.constant % 4);
  nir_store_var(b(), loop.outer_al, nir_load_var(b(), var_al_), 1);
  if (!instr.is_repeat) {
    nir_store_var(b(), var_al_, nir_ubitfield_extract_imm(b(), value, 8, 8), 1);
  }
  nir_store_var(b(), loop.counter, nir_imm_int(b(), 0), 1);
  nir_push_loop(b());
  // Runs count times (none when the count is 0).
  nir_def* count = nir_iand_imm(b(), value, 0xFF);
  nir_break_if(b(), nir_ige(b(), nir_load_var(b(), loop.counter), count));
  loops_.push_back(loop);
}

void XenosNirTranslator::ProcessLoopEndInstruction(const rex::graphics::ParsedLoopEndInstruction& instr) {
  if (loops_.empty()) {
    Fail("loop end without a loop start");
    return;
  }
  const Loop loop = loops_.back();
  loops_.pop_back();
  nir_def* value = nir_channel(b(), SharedUint4(kSharedLoops + loop.constant / 4), loop.constant % 4);
  nir_store_var(b(), loop.counter, nir_iadd_imm(b(), nir_load_var(b(), loop.counter), 1), 1);
  nir_store_var(b(), var_al_, nir_iadd(b(), nir_load_var(b(), var_al_), nir_ibitfield_extract_imm(b(), value, 16, 8)),
                1);
  if (instr.is_predicated_break) {
    nir_break_if(b(), PredicateMatches(instr.predicate_condition));
  }
  nir_pop_loop(b(), nullptr);
  nir_store_var(b(), var_al_, nir_load_var(b(), loop.outer_al), 1);
}

// --- Operands and results ----------------------------------------------------------------------------------------

nir_deref_instr* XenosNirTranslator::Register(uint32_t index, InstructionStorageAddressingMode mode) {
  nir_deref_instr* array = nir_build_deref_var(b(), var_registers_);
  if (mode == InstructionStorageAddressingMode::kAbsolute) {
    return nir_build_deref_array_imm(b(), array, std::min(index, register_count_ - 1));
  }
  nir_def* base = nir_load_var(b(), mode == InstructionStorageAddressingMode::kLoopRelative ? var_al_ : var_a0_);
  nir_def* i = nir_umin(b(), nir_iadd_imm(b(), base, index), nir_imm_int(b(), int(register_count_ - 1)));
  return nir_build_deref_array(b(), array, i);
}

nir_def* XenosNirTranslator::LoadOperandStorage(const InstructionOperand& operand) {
  switch (operand.storage_source) {
    case InstructionStorageSource::kRegister:
      return nir_load_deref(b(), Register(operand.storage_index, operand.storage_addressing_mode));
    case InstructionStorageSource::kConstantFloat: {
      nir_def* relative = nullptr;
      if (operand.storage_addressing_mode == InstructionStorageAddressingMode::kAddressRegisterRelative) {
        relative = nir_load_var(b(), var_a0_);
      } else if (operand.storage_addressing_mode == InstructionStorageAddressingMode::kLoopRelative) {
        relative = nir_load_var(b(), var_al_);
      }
      return FloatConstant(operand.storage_index, relative);
    }
    default:
      Fail("operand from a fetch constant");
      return nir_imm_vec4(b(), 0, 0, 0, 0);
  }
}

nir_def* XenosNirTranslator::OperandComponents(nir_def* storage, const InstructionOperand& operand, uint32_t count) {
  nir_def* c[4];
  for (uint32_t i = 0; i < count; ++i) {
    const SwizzleSource s = operand.GetComponent(i);
    if (s == SwizzleSource::k0) {
      c[i] = nir_imm_float(b(), 0.0f);
    } else if (s == SwizzleSource::k1) {
      c[i] = nir_imm_float(b(), 1.0f);
    } else {
      c[i] = nir_channel(b(), storage, uint32_t(s));
    }
  }
  nir_def* v = nir_vec(b(), c, count);
  if (operand.is_absolute_value) {
    v = nir_fabs(b(), v);
  }
  if (operand.is_negated) {
    v = nir_fneg(b(), v);
  }
  return v;
}

void XenosNirTranslator::StoreResult(const InstructionResult& result, nir_def* value) {
  const uint32_t mask = result.GetUsedWriteMask();
  if (!mask || result.storage_target == InstructionStorageTarget::kNone) {
    return;
  }
  if (result.is_clamped) {
    value = nir_fsat(b(), value);
  }
  nir_def* c[4];
  for (uint32_t i = 0; i < 4; ++i) {
    const SwizzleSource s = result.components[i];
    if (!(mask & (1u << i))) {
      c[i] = nir_imm_float(b(), 0.0f);
    } else if (s == SwizzleSource::k0) {
      c[i] = nir_imm_float(b(), 0.0f);
    } else if (s == SwizzleSource::k1) {
      c[i] = nir_imm_float(b(), 1.0f);
    } else {
      c[i] = nir_channel(b(), value, std::min<uint32_t>(uint32_t(s), value->num_components - 1));
    }
  }
  nir_def* v = nir_vec4(b(), c[0], c[1], c[2], c[3]);
  switch (result.storage_target) {
    case InstructionStorageTarget::kRegister:
      nir_store_deref(b(), Register(result.storage_index, result.storage_addressing_mode), v, mask);
      break;
    case InstructionStorageTarget::kInterpolator:
      if (result.storage_index < 16 && var_interpolators_[result.storage_index]) {
        nir_store_var(b(), var_interpolators_[result.storage_index], v, mask);
      }
      break;
    case InstructionStorageTarget::kPosition:
      nir_store_var(b(), var_position_, v, mask);
      break;
    case InstructionStorageTarget::kColor:
      if (result.storage_index < 4) {
        nir_store_var(b(), var_colors_[result.storage_index], v, mask);
      }
      break;
    case InstructionStorageTarget::kDepth:
      if (!var_depth_) {
        var_depth_ = nir_variable_create(shader_, nir_var_shader_out, glsl_float_type(), "depth");
        var_depth_->data.location = FRAG_RESULT_DEPTH;
      }
      nir_store_var(b(), var_depth_, nir_channel(b(), v, 0), 1);
      break;
    case InstructionStorageTarget::kExportAddress:
      nir_store_var(b(), var_ea_, v, mask);
      break;
    case InstructionStorageTarget::kExportData:
      // Every eM write stores one element at eA's index + n (the library's mw12MemExport after the write).
      if (result.storage_index < 5) {
        nir_store_var(b(), var_em_[result.storage_index], v, mask);
        MemExport(result.storage_index);
      }
      break;
    default:
      Fail("export target not translated yet (point size)");
      break;
  }
}

// --- ALU -------------------------------------------------------------------------------------------------------

nir_def* XenosNirTranslator::VectorOperation(const ParsedAluInstruction& instr, nir_def* const* storage) {
  auto op = [&](uint32_t i, uint32_t count = 4) { return OperandComponents(storage[i], instr.vector_operands[i], count); };
  auto broadcast = [&](nir_def* s) { return nir_vec4(b(), s, s, s, s); };
  using V = ucode::AluVectorOpcode;
  switch (instr.vector_opcode) {
    case V::kAdd: return nir_fadd(b(), op(0), op(1));
    case V::kMul: return nir_fmul(b(), op(0), op(1));
    case V::kMax:
    case V::kMaxA: {
      nir_def* a = op(0);
      if (instr.vector_opcode == V::kMaxA) {
        // a0 = clamp(floor(a.w + 0.5), -256, 255)
        nir_def* w = nir_ffloor(b(), nir_fadd_imm(b(), nir_channel(b(), a, 3), 0.5f));
        w = nir_fmin(b(), nir_fmax(b(), w, nir_imm_float(b(), -256.0f)), nir_imm_float(b(), 255.0f));
        nir_store_var(b(), var_a0_, nir_f2i32(b(), w), 1);
      }
      return nir_fmax(b(), a, op(1));  // max(a, a), the Xenos move, folds to a
    }
    case V::kMin: return nir_fmin(b(), op(0), op(1));
    case V::kSeq: return nir_b2f32(b(), nir_feq(b(), op(0), op(1)));
    case V::kSgt: return nir_b2f32(b(), nir_flt(b(), op(1), op(0)));
    case V::kSge: return nir_b2f32(b(), nir_fge(b(), op(0), op(1)));
    case V::kSne: return nir_b2f32(b(), nir_fneu(b(), op(0), op(1)));
    case V::kFrc: return nir_ffract(b(), op(0));
    case V::kTrunc: return nir_ftrunc(b(), op(0));
    case V::kFloor: return nir_ffloor(b(), op(0));
    case V::kMad: return nir_fadd(b(), nir_fmul(b(), op(0), op(1)), op(2));
    case V::kCndEq: return nir_bcsel(b(), nir_feq_imm(b(), op(0), 0.0), op(1), op(2));
    case V::kCndGe: return nir_bcsel(b(), nir_fge_imm(b(), op(0), 0.0), op(1), op(2));
    case V::kCndGt: return nir_bcsel(b(), nir_flt(b(), nir_imm_float(b(), 0.0f), op(0)), op(1), op(2));
    case V::kDp4: return broadcast(nir_fdot4(b(), op(0), op(1)));
    case V::kDp3: return broadcast(nir_fdot3(b(), op(0, 3), op(1, 3)));
    case V::kDp2Add:
      return broadcast(nir_fadd(b(), nir_fdot2(b(), op(0, 2), op(1, 2)), nir_channel(b(), op(2, 1), 0)));
    case V::kMax4: {
      nir_def* a = op(0);
      return broadcast(nir_fmax(b(), nir_fmax(b(), nir_channel(b(), a, 0), nir_channel(b(), a, 1)),
                                nir_fmax(b(), nir_channel(b(), a, 2), nir_channel(b(), a, 3))));
    }
    case V::kSetpEqPush:
    case V::kSetpNePush:
    case V::kSetpGtPush:
    case V::kSetpGePush: {
      nir_def* a = op(0);
      nir_def* c = op(1);
      auto compare = [&](nir_def* x) -> nir_def* {
        switch (instr.vector_opcode) {
          case V::kSetpEqPush: return nir_feq_imm(b(), x, 0.0);
          case V::kSetpNePush: return nir_fneu_imm(b(), x, 0.0);
          case V::kSetpGtPush: return nir_flt(b(), nir_imm_float(b(), 0.0f), x);
          default: return nir_fge_imm(b(), x, 0.0);
        }
      };
      // p0 = a.w == 0 && b.w op 0; result = (a.x == 0 && b.x op 0) ? 0 : a.x + 1
      nir_store_var(b(), var_p0_,
                    nir_iand(b(), nir_feq_imm(b(), nir_channel(b(), a, 3), 0.0), compare(nir_channel(b(), c, 3))), 1);
      nir_def* x_condition =
          nir_iand(b(), nir_feq_imm(b(), nir_channel(b(), a, 0), 0.0), compare(nir_channel(b(), c, 0)));
      return broadcast(
          nir_fadd_imm(b(), nir_bcsel(b(), x_condition, nir_imm_float(b(), -1.0f), nir_channel(b(), a, 0)), 1.0f));
    }
    case V::kKillEq:
    case V::kKillGt:
    case V::kKillGe:
    case V::kKillNe: {
      nir_def* a = op(0);
      nir_def* c = op(1);
      nir_def* cmp;
      switch (instr.vector_opcode) {
        case V::kKillEq: cmp = nir_feq(b(), a, c); break;
        case V::kKillGt: cmp = nir_flt(b(), c, a); break;
        case V::kKillGe: cmp = nir_fge(b(), a, c); break;
        default: cmp = nir_fneu(b(), a, c); break;
      }
      nir_terminate_if(b(), nir_bany(b(), cmp));
      return nir_imm_vec4(b(), 0, 0, 0, 0);
    }
    case V::kDst: {
      nir_def* a = op(0);
      nir_def* c = op(1);
      return nir_vec4(b(), nir_imm_float(b(), 1.0f), nir_fmul(b(), nir_channel(b(), a, 1), nir_channel(b(), c, 1)),
                      nir_channel(b(), a, 2), nir_channel(b(), c, 3));
    }
    case V::kCube: {
      // The library's cube(): the direction (src0.z, src0.w, src0.x) is kept for the cube fetch that follows,
      // which finds it by the index returned in w.
      nir_def* a = op(0);
      nir_def* direction = nir_vec3(b(), nir_channel(b(), a, 2), nir_channel(b(), a, 3), nir_channel(b(), a, 0));
      nir_def* index = nir_iand_imm(b(), nir_load_var(b(), var_cube_index_), 3);
      nir_store_deref(b(), nir_build_deref_array(b(), nir_build_deref_var(b(), var_cube_directions_), index),
                      direction, 0x7);
      nir_store_var(b(), var_cube_index_, nir_iadd_imm(b(), index, 1), 1);
      return nir_vec4(b(), nir_imm_float(b(), 0.0f), nir_imm_float(b(), 0.0f), nir_imm_float(b(), 0.0f),
                      nir_u2f32(b(), index));
    }
    default:
      Fail("vector operation not translated yet");

      return nir_imm_vec4(b(), 0, 0, 0, 0);
  }
}

nir_def* XenosNirTranslator::ScalarOperation(const ParsedAluInstruction& instr, nir_def* const* storage) {
  auto x = [&](uint32_t operand) {
    return nir_channel(b(), OperandComponents(storage[operand], instr.scalar_operands[operand], 1), 0);
  };
  auto xy = [&](nir_def*& a, nir_def*& c) {
    nir_def* v = OperandComponents(storage[0], instr.scalar_operands[0], 2);
    a = nir_channel(b(), v, 0);
    c = nir_channel(b(), v, 1);
  };
  nir_def* ps = nir_load_var(b(), var_ps_);
  nir_def* zero = nir_imm_float(b(), 0.0f);
  nir_def* one = nir_imm_float(b(), 1.0f);
  nir_def *a, *c;
  using S = ucode::AluScalarOpcode;
  switch (instr.scalar_opcode) {
    case S::kAdds: xy(a, c); return nir_fadd(b(), a, c);
    case S::kAddsPrev: return nir_fadd(b(), x(0), ps);
    case S::kMuls: xy(a, c); return nir_fmul(b(), a, c);
    case S::kMulsPrev:
    case S::kMulsPrev2: return nir_fmul(b(), x(0), ps);
    case S::kMaxs:
    case S::kMaxAs:
    case S::kMaxAsf: {
      xy(a, c);
      nir_def* f = instr.scalar_opcode == S::kMaxAsf ? nir_ffloor(b(), a) : nir_ffloor(b(), nir_fadd_imm(b(), a, 0.5f));
      if (instr.scalar_opcode != S::kMaxs) {
        f = nir_fmin(b(), nir_fmax(b(), f, nir_imm_float(b(), -256.0f)), nir_imm_float(b(), 255.0f));
        nir_store_var(b(), var_a0_, nir_f2i32(b(), f), 1);
      }
      return nir_fmax(b(), a, c);
    }
    case S::kMins: xy(a, c); return nir_fmin(b(), a, c);
    case S::kSeqs: return nir_b2f32(b(), nir_feq_imm(b(), x(0), 0.0));
    case S::kSgts: return nir_b2f32(b(), nir_flt(b(), zero, x(0)));
    case S::kSges: return nir_b2f32(b(), nir_fge_imm(b(), x(0), 0.0));
    case S::kSnes: return nir_b2f32(b(), nir_fneu_imm(b(), x(0), 0.0));
    case S::kFrcs: return nir_ffract(b(), x(0));
    case S::kTruncs: return nir_ftrunc(b(), x(0));
    case S::kFloors: return nir_ffloor(b(), x(0));
    case S::kExp: return nir_fexp2(b(), x(0));
    case S::kLogc:
    case S::kLog: return nir_fmax(b(), nir_flog2(b(), nir_fabs(b(), x(0))), nir_imm_float(b(), -kFltMax));
    case S::kRcpc:
    case S::kRcp:
      return nir_fmin(b(), nir_fmax(b(), nir_frcp(b(), x(0)), nir_imm_float(b(), -kFltMax)), nir_imm_float(b(), kFltMax));
    case S::kRcpf: {
      nir_def* r = nir_frcp(b(), x(0));
      return nir_bcsel(b(), nir_feq_imm(b(), nir_fabs(b(), r), INFINITY), zero, r);
    }
    case S::kRsqc:
    case S::kRsq: return nir_fmin(b(), nir_frsq(b(), nir_fabs(b(), x(0))), nir_imm_float(b(), kFltMax));
    case S::kRsqf: {
      nir_def* r = nir_frsq(b(), nir_fabs(b(), x(0)));
      return nir_bcsel(b(), nir_feq_imm(b(), r, INFINITY), zero, r);
    }
    case S::kSubs: xy(a, c); return nir_fsub(b(), a, c);
    case S::kSubsPrev: return nir_fsub(b(), x(0), ps);
    case S::kSetpEq:
    case S::kSetpNe:
    case S::kSetpGt:
    case S::kSetpGe: {
      a = x(0);
      nir_def* p;
      switch (instr.scalar_opcode) {
        case S::kSetpEq: p = nir_feq_imm(b(), a, 0.0); break;
        case S::kSetpNe: p = nir_fneu_imm(b(), a, 0.0); break;
        case S::kSetpGt: p = nir_flt(b(), zero, a); break;
        default: p = nir_fge_imm(b(), a, 0.0); break;
      }
      nir_store_var(b(), var_p0_, p, 1);
      return nir_bcsel(b(), p, zero, one);
    }
    case S::kSetpInv: {
      // Xenos: with src == 1 the counter goes back to 0 (the library's NFSMW form).
      a = x(0);
      nir_def* p = nir_feq_imm(b(), a, 1.0);
      nir_store_var(b(), var_p0_, p, 1);
      return nir_bcsel(b(), p, zero, nir_bcsel(b(), nir_feq_imm(b(), a, 0.0), one, a));
    }
    case S::kSetpPop: {
      a = nir_fadd_imm(b(), x(0), -1.0f);
      nir_def* p = nir_fge_imm(b(), nir_fneg(b(), a), 0.0);  // a - 1 <= 0
      nir_store_var(b(), var_p0_, p, 1);
      return nir_bcsel(b(), p, zero, a);
    }
    case S::kSetpClr:
      nir_store_var(b(), var_p0_, nir_imm_false(b()), 1);
      return nir_imm_float(b(), kFltMax);
    case S::kSetpRstr: {
      a = x(0);
      nir_def* p = nir_feq_imm(b(), a, 0.0);
      nir_store_var(b(), var_p0_, p, 1);
      return nir_bcsel(b(), p, zero, a);
    }
    case S::kKillsEq:
    case S::kKillsGt:
    case S::kKillsGe:
    case S::kKillsNe:
    case S::kKillsOne: {
      a = x(0);
      nir_def* k;
      switch (instr.scalar_opcode) {
        case S::kKillsEq: k = nir_feq_imm(b(), a, 0.0); break;
        case S::kKillsGt: k = nir_flt(b(), zero, a); break;
        case S::kKillsGe: k = nir_fge_imm(b(), a, 0.0); break;
        case S::kKillsNe: k = nir_fneu_imm(b(), a, 0.0); break;
        default: k = nir_feq_imm(b(), a, 1.0); break;
      }
      nir_terminate_if(b(), k);
      return nir_b2f32(b(), k);
    }
    case S::kSqrt: return nir_fsqrt(b(), x(0));
    case S::kMulsc0:
    case S::kMulsc1: return nir_fmul(b(), x(0), x(1));
    case S::kAddsc0:
    case S::kAddsc1: return nir_fadd(b(), x(0), x(1));
    case S::kSubsc0:
    case S::kSubsc1: return nir_fsub(b(), x(0), x(1));
    case S::kSin: return nir_fsin(b(), x(0));
    case S::kCos: return nir_fcos(b(), x(0));
    case S::kRetainPrev:
    default:
      return ps;
  }
}

void XenosNirTranslator::ProcessAluInstruction(const ParsedAluInstruction& instr, uint8_t) {
  if (instr.IsNop()) {
    return;
  }
  if (instr.is_predicated) {
    nir_push_if(b(), PredicateMatches(instr.predicate_condition));
  }
  // Both parts read their sources before either writes (the library's `rs` copy).
  nir_def* vector_storage[3] = {};
  for (uint32_t i = 0; i < instr.vector_operand_count; ++i) {
    vector_storage[i] = LoadOperandStorage(instr.vector_operands[i]);
  }
  nir_def* scalar_storage[2] = {};
  for (uint32_t i = 0; i < instr.scalar_operand_count; ++i) {
    scalar_storage[i] = LoadOperandStorage(instr.scalar_operands[i]);
  }
  const bool vector_used = instr.vector_and_constant_result.GetUsedWriteMask() != 0 ||
                           ucode::GetAluVectorOpcodeInfo(instr.vector_opcode).changed_state != 0;
  nir_def* vector = vector_used ? VectorOperation(instr, vector_storage) : nullptr;
  nir_def* scalar = nullptr;
  if (instr.scalar_opcode != ucode::AluScalarOpcode::kRetainPrev) {
    scalar = ScalarOperation(instr, scalar_storage);
    nir_store_var(b(), var_ps_, scalar, 1);
  } else {
    scalar = nir_load_var(b(), var_ps_);
  }
  if (vector) {
    StoreResult(instr.vector_and_constant_result, vector);
  } else if (instr.vector_and_constant_result.GetUsedWriteMask()) {
    StoreResult(instr.vector_and_constant_result, nir_imm_vec4(b(), 0, 0, 0, 0));  // constant 0/1 only
  }
  StoreResult(instr.scalar_result, nir_vec4(b(), scalar, scalar, scalar, scalar));
  if (instr.is_predicated) {
    nir_pop_if(b(), nullptr);
  }
}

// --- Memory export ---------------------------------------------------------------------------------------------

nir_def* XenosNirTranslator::PackNorm(nir_def* value, uint32_t bits, nir_def* is_signed, nir_def* normalized) {
  // The library's mw12PackNorm with the stream's run-time sign and normalisation.
  const float max_signed = float((1u << (bits - 1)) - 1), max_unsigned = float((1u << bits) - 1);
  nir_def* max = nir_bcsel(b(), is_signed, nir_imm_float(b(), max_signed), nir_imm_float(b(), max_unsigned));
  nir_def* clamped = nir_bcsel(b(), is_signed,
                               nir_fmin(b(), nir_fmax(b(), value, nir_imm_float(b(), -1.0f)), nir_imm_float(b(), 1.0f)),
                               nir_fsat(b(), value));
  nir_def* norm = nir_fround_even(b(), nir_fmul(b(), clamped, max));
  nir_def* low = nir_bcsel(b(), is_signed, nir_imm_float(b(), -max_signed - 1.0f), nir_imm_float(b(), 0.0f));
  nir_def* plain = nir_fmin(b(), nir_fmax(b(), nir_fround_even(b(), value), low), max);
  nir_def* v = nir_bcsel(b(), normalized, norm, plain);
  return nir_iand_imm(b(), nir_f2i32(b(), v), (bits == 32 ? 0xFFFFFFFFull : (1ull << bits) - 1));
}

nir_def* XenosNirTranslator::Swap32(nir_def* v, nir_def* endian) {
  // 1: 8 in 16, 2 / 4 / 5: 8 in 32, 3: 16 in 32 (the word order of 4 and 5 is done by the caller).
  nir_def* s16 = nir_ior(b(), nir_ishl_imm(b(), nir_iand_imm(b(), v, 0x00FF00FF), 8),
                         nir_iand_imm(b(), nir_ushr_imm(b(), v, 8), 0x00FF00FF));
  nir_def* s32 = nir_ior(b(), nir_ior(b(), nir_ishl_imm(b(), v, 24), nir_ishl_imm(b(), nir_iand_imm(b(), v, 0xFF00), 8)),
                         nir_ior(b(), nir_iand_imm(b(), nir_ushr_imm(b(), v, 8), 0xFF00), nir_ushr_imm(b(), v, 24)));
  nir_def* h32 = nir_ior(b(), nir_ishl_imm(b(), v, 16), nir_ushr_imm(b(), v, 16));
  nir_def* r = v;
  r = nir_bcsel(b(), nir_ieq_imm(b(), endian, 1), s16, r);
  r = nir_bcsel(b(), nir_ior(b(), nir_ieq_imm(b(), endian, 2), nir_uge_imm(b(), endian, 4)), s32, r);
  r = nir_bcsel(b(), nir_ieq_imm(b(), endian, 3), h32, r);
  return r;
}

void XenosNirTranslator::MemExport(uint32_t element) {
  // One element of a memory export stream (shader_common.h mw12MemExport): eA x the base in dwords, y the index,
  // z the format, w the element count (y-w carrying 2^23); the element lands in the window of guest memory bound
  // as set 5 (v[83]: its guest byte address and size).
  nir_def* a = nir_load_var(b(), var_ea_);
  nir_def* data = nir_load_var(b(), var_em_[element]);
  nir_def* ax = nir_channel(b(), a, 0);
  nir_def* ay = nir_channel(b(), a, 1);
  nir_def* az = nir_channel(b(), a, 2);
  nir_def* aw = nir_channel(b(), a, 3);
  nir_def* valid = nir_ieq_imm(b(), nir_ushr_imm(b(), ax, 30), 1);
  valid = nir_iand(b(), valid, nir_ieq_imm(b(), nir_ushr_imm(b(), ay, 23), 0x96));
  valid = nir_iand(b(), valid, nir_ieq_imm(b(), nir_ushr_imm(b(), az, 23), 0x96));
  valid = nir_iand(b(), valid, nir_ieq_imm(b(), nir_ushr_imm(b(), aw, 23), 0x96));
  nir_def* index = nir_iadd_imm(b(), nir_iand_imm(b(), ay, 0x7FFFFF), element);
  valid = nir_iand(b(), valid, nir_ult(b(), index, nir_iand_imm(b(), aw, 0x7FFFFF)));
  nir_def* info = nir_iand_imm(b(), az, 0x7FFFFF);
  nir_def* format = nir_iand_imm(b(), nir_ushr_imm(b(), info, 8), 0x3F);
  nir_def* endian = nir_iand_imm(b(), info, 7);
  nir_def* is_signed = nir_i2b(b(), nir_iand_imm(b(), info, 1u << 16));
  nir_def* normalized = nir_inot(b(), nir_i2b(b(), nir_iand_imm(b(), info, 1u << 17)));
  data = nir_bcsel(b(), nir_i2b(b(), nir_iand_imm(b(), info, 1u << 19)),
                   nir_vec4(b(), nir_channel(b(), data, 2), nir_channel(b(), data, 1), nir_channel(b(), data, 0),
                            nir_channel(b(), data, 3)),
                   data);
  nir_def* x = nir_channel(b(), data, 0);
  nir_def* y = nir_channel(b(), data, 1);
  nir_def* z = nir_channel(b(), data, 2);
  nir_def* w = nir_channel(b(), data, 3);
  nir_def* shared = SharedUint4(kSharedMemExport);
  nir_def* window_base = nir_channel(b(), shared, 0);
  nir_def* window_size = nir_channel(b(), shared, 1);

  auto write = [&](nir_def* const* words, uint32_t count) {
    nir_def* s[4];
    for (uint32_t i = 0; i < count; ++i) s[i] = Swap32(words[i], endian);
    if (count >= 2) {
      // 8 in 64: also the dwords of each qword; 8 in 128 (four words): reversed.
      nir_def* e4 = nir_ieq_imm(b(), endian, 4);
      nir_def* t0 = nir_bcsel(b(), e4, s[1], s[0]);
      nir_def* t1 = nir_bcsel(b(), e4, s[0], s[1]);
      if (count == 4) {
        nir_def* t2 = nir_bcsel(b(), e4, s[3], s[2]);
        nir_def* t3 = nir_bcsel(b(), e4, s[2], s[3]);
        nir_def* e5 = nir_ieq_imm(b(), endian, 5);
        s[0] = nir_bcsel(b(), e5, t3, t0);
        s[1] = nir_bcsel(b(), e5, t2, t1);
        s[2] = nir_bcsel(b(), e5, t1, t2);
        s[3] = nir_bcsel(b(), e5, t0, t3);
      } else {
        s[0] = t0;
        s[1] = t1;
      }
    }
    nir_def* byte_address = nir_iadd(b(), nir_ishl_imm(b(), ax, 2), nir_imul_imm(b(), index, count * 4));
    nir_def* inside = nir_iand(b(), nir_uge(b(), byte_address, window_base),
                               nir_uge(b(), nir_iadd(b(), window_base, window_size),
                                       nir_iadd_imm(b(), byte_address, count * 4)));
    nir_push_if(b(), inside);
    nir_def* dword = nir_ushr_imm(b(), nir_isub(b(), byte_address, window_base), 2);
    if (key_.deko3d) {
      // deko3d: the window's GPU address in v[83].zw (no descriptor sets), stored to with global stores.
      nir_def* window_address = nir_pack_64_2x32_split(b(), nir_channel(b(), shared, 2), nir_channel(b(), shared, 3));
      for (uint32_t i = 0; i < count; ++i) {
        nir_def* offset = nir_u2u64(b(), nir_ishl_imm(b(), nir_iadd_imm(b(), dword, i), 2));
        _nir_store_global_indices store{};
        store.write_mask = 1;
        store.align_mul = 4;
        _nir_build_store_global(b(), s[i], nir_iadd(b(), window_address, offset), store);
      }
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        nir_store_deref(b(), nir_build_deref_array(b(), MemExportWindow(), nir_iadd_imm(b(), dword, i)), s[i], 1);
      }
    }
    nir_pop_if(b(), nullptr);
  };

  nir_push_if(b(), valid);
  struct Format {
    uint32_t id;
    uint32_t count;
  };
  static const Format kFormats[] = {{6, 1}, {7, 1}, {25, 1}, {26, 2}, {31, 1}, {32, 2}, {36, 1}, {37, 2}, {38, 4}};
  for (const Format& f : kFormats) {
    nir_push_if(b(), nir_ieq_imm(b(), format, f.id));
    nir_def* words[4] = {};
    switch (f.id) {
      case 6:  // 8_8_8_8
        words[0] = nir_ior(b(), nir_ior(b(), PackNorm(x, 8, is_signed, normalized),
                                        nir_ishl_imm(b(), PackNorm(y, 8, is_signed, normalized), 8)),
                           nir_ior(b(), nir_ishl_imm(b(), PackNorm(z, 8, is_signed, normalized), 16),
                                   nir_ishl_imm(b(), PackNorm(w, 8, is_signed, normalized), 24)));
        break;
      case 7:  // 2_10_10_10
        words[0] = nir_ior(b(), nir_ior(b(), PackNorm(x, 10, is_signed, normalized),
                                        nir_ishl_imm(b(), PackNorm(y, 10, is_signed, normalized), 10)),
                           nir_ior(b(), nir_ishl_imm(b(), PackNorm(z, 10, is_signed, normalized), 20),
                                   nir_ishl_imm(b(), PackNorm(w, 2, is_signed, normalized), 30)));
        break;
      case 25:  // 16_16
        words[0] = nir_ior(b(), PackNorm(x, 16, is_signed, normalized),
                           nir_ishl_imm(b(), PackNorm(y, 16, is_signed, normalized), 16));
        break;
      case 26:  // 16_16_16_16
        words[0] = nir_ior(b(), PackNorm(x, 16, is_signed, normalized),
                           nir_ishl_imm(b(), PackNorm(y, 16, is_signed, normalized), 16));
        words[1] = nir_ior(b(), PackNorm(z, 16, is_signed, normalized),
                           nir_ishl_imm(b(), PackNorm(w, 16, is_signed, normalized), 16));
        break;
      case 31:  // 16_16_FLOAT
        words[0] = nir_pack_half_2x16_split(b(), x, y);
        break;
      case 32:  // 16_16_16_16_FLOAT
        words[0] = nir_pack_half_2x16_split(b(), x, y);
        words[1] = nir_pack_half_2x16_split(b(), z, w);
        break;
      case 36:  // 32_FLOAT
        words[0] = x;
        break;
      case 37:  // 32_32_FLOAT
        words[0] = x;
        words[1] = y;
        break;
      default:  // 38: 32_32_32_32_FLOAT
        words[0] = x;
        words[1] = y;
        words[2] = z;
        words[3] = w;
        break;
    }
    write(words, f.count);
    nir_pop_if(b(), nullptr);
  }
  nir_pop_if(b(), nullptr);
}

nir_deref_instr* XenosNirTranslator::MemExportWindow() {
  // Set 5: the window of guest memory, as spirv_to_nir builds a storage buffer access.
  _nir_vulkan_resource_index_indices index_info{};
  index_info.desc_set = 5;
  index_info.binding = 0;
  index_info.desc_type = nir_descriptor_type_storage_buffer;
  index_info.resource_type = nir_resource_type_read_write_storage_buffer;
  nir_def* resource = _nir_build_vulkan_resource_index(b(), 4, 32, nir_imm_int(b(), 0), index_info);
  _nir_load_vulkan_descriptor_indices descriptor_info{};
  descriptor_info.desc_type = nir_descriptor_type_storage_buffer;
  nir_def* descriptor = _nir_build_load_vulkan_descriptor(b(), 4, 32, resource, descriptor_info);
  return nir_build_deref_cast_with_alignment(b(), descriptor, nir_var_mem_ssbo,
                                             glsl_array_type(glsl_uint_type(), 0, 4), 0, 4, 0);
}

// --- Fetches ---------------------------------------------------------------------------------------------------

nir_def* XenosNirTranslator::PwlGammaToLinear(nir_def* gamma) {
  // The Xenos piecewise linear gamma (shader_common.h mw12PwlGammaToLinear), with selects.
  gamma = nir_fsat(b(), gamma);
  nir_def* ge96 = nir_fge_imm(b(), gamma, 96.0 / 255.0);
  nir_def* ge192 = nir_fge_imm(b(), gamma, 192.0 / 255.0);
  nir_def* ge64 = nir_fge_imm(b(), gamma, 64.0 / 255.0);
  nir_def* scale = nir_bcsel(b(), ge96, nir_bcsel(b(), ge192, nir_imm_float(b(), 8.0f / 1024.0f), nir_imm_float(b(), 4.0f / 1024.0f)),
                             nir_bcsel(b(), ge64, nir_imm_float(b(), 2.0f / 1024.0f), nir_imm_float(b(), 1.0f / 1024.0f)));
  nir_def* offset = nir_bcsel(b(), ge96, nir_bcsel(b(), ge192, nir_imm_float(b(), -1024.0f), nir_imm_float(b(), -256.0f)),
                              nir_bcsel(b(), ge64, nir_imm_float(b(), -64.0f), nir_imm_float(b(), 0.0f)));
  // linear = gamma * (255 * 1024 * scale) + offset; linear += trunc(linear * scale); linear / 1023
  nir_def* linear = nir_fadd(b(), nir_fmul(b(), gamma, nir_fmul_imm(b(), scale, 255.0 * 1024.0)), offset);
  linear = nir_fadd(b(), linear, nir_ftrunc(b(), nir_fmul(b(), linear, scale)));
  return nir_fmul_imm(b(), linear, 1.0 / 1023.0);
}

void XenosNirTranslator::ProcessTextureFetchInstruction(const ParsedTextureFetchInstruction& instr) {
  using F = ucode::FetchOpcode;
  if (instr.opcode == F::kSetTextureLod) {
    if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
    nir_def* v = OperandComponents(LoadOperandStorage(instr.operands[0]), instr.operands[0], 1);
    nir_store_var(b(), var_tex_lod_, nir_channel(b(), v, 0), 1);
    if (instr.is_predicated) nir_pop_if(b(), nullptr);
    return;
  }
  if (instr.opcode == F::kSetTextureGradientsHorz || instr.opcode == F::kSetTextureGradientsVert) {
    // The gradients of the fetches that use register gradients (xenia's tfetch_gradients_h / _v).
    if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
    nir_def* v = OperandComponents(LoadOperandStorage(instr.operands[0]), instr.operands[0], 3);
    nir_store_var(b(), instr.opcode == F::kSetTextureGradientsHorz ? var_gradients_h_ : var_gradients_v_, v, 0x7);
    if (instr.is_predicated) nir_pop_if(b(), nullptr);
    return;
  }
  if (instr.opcode == F::kGetTextureGradients) {
    // (ddx(f.x), ddy(f.x), ddx(f.y), ddy(f.y)), coarse, as xenia's translators; no texture.
    if (!instr.has_result()) return;
    if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
    nir_def* zero = nir_imm_float(b(), 0.0f);
    nir_def* value = nir_vec4(b(), zero, zero, zero, zero);
    if (is_pixel_shader()) {
      nir_def* f = OperandComponents(LoadOperandStorage(instr.operands[0]), instr.operands[0], 2);
      nir_def* fx = nir_channel(b(), f, 0);
      nir_def* fy = nir_channel(b(), f, 1);
      value = nir_vec4(b(), nir_ddx_coarse(b(), fx), nir_ddy_coarse(b(), fx), nir_ddx_coarse(b(), fy),
                       nir_ddy_coarse(b(), fy));
    }
    StoreResult(instr.result, value);
    if (instr.is_predicated) nir_pop_if(b(), nullptr);
    return;
  }
  if (instr.opcode != F::kTextureFetch && instr.opcode != F::kGetTextureWeights &&
      instr.opcode != F::kGetTextureComputedLod) {
    Fail("texture fetch operation not translated yet (border color fraction)");
    return;
  }
  if (!instr.has_result()) {
    return;
  }
  const bool weights = instr.opcode == F::kGetTextureWeights;
  const bool lod_query = instr.opcode == F::kGetTextureComputedLod;
  if (lod_query && !is_pixel_shader()) {
    // No derivatives outside pixel shaders: LOD 0.
    if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
    StoreResult(instr.result, nir_imm_vec4(b(), 0, 0, 0, 0));
    if (instr.is_predicated) nir_pop_if(b(), nullptr);
    return;
  }
  const xenos::FetchOpDimension dimension = instr.dimension;
  if (weights && dimension != xenos::FetchOpDimension::k2D) {
    Fail("texture weights of a 1D / 3D / cube fetch (not translated yet)");
    return;
  }
  if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
  const uint32_t slot = instr.operands[1].storage_index;
  nir_def* slot_words = SharedUint4(kSharedSlotTextures + slot);
  nir_def* inv_size = SharedUint4(kSharedSlotInvSize + slot);  // float bits: xy 1/size, zw host scale
  nir_def* source = LoadOperandStorage(instr.operands[0]);
  nir_def* coord;
  nir_variable* heap;
  uint32_t heap_word;
  glsl_sampler_dim sampler_dim;
  switch (dimension) {
    case xenos::FetchOpDimension::k1D:
      // 1D textures are 2D images of height 1 (the library's tfetch1D: no size scaling).
      coord = nir_vec2(b(), nir_channel(b(), OperandComponents(source, instr.operands[0], 1), 0),
                       nir_imm_float(b(), 0.5f));
      heap = var_heap_2d_;
      heap_word = 0;
      sampler_dim = GLSL_SAMPLER_DIM_2D;
      break;
    case xenos::FetchOpDimension::k2D:
      coord = OperandComponents(source, instr.operands[0], 2);
      if (instr.attributes.unnormalized_coordinates) {
        coord = nir_fmul(b(), coord, nir_channels(b(), inv_size, 0x3));
      }
      heap = var_heap_2d_;
      heap_word = 0;
      sampler_dim = GLSL_SAMPLER_DIM_2D;
      break;
    case xenos::FetchOpDimension::k3DOrStacked:
      coord = OperandComponents(source, instr.operands[0], 3);
      heap = var_heap_3d_;
      heap_word = 1;
      sampler_dim = GLSL_SAMPLER_DIM_3D;
      break;
    default: {
      // Cube: the direction the cube instruction kept, picked by the coordinate's z (the library's CubeMapData).
      nir_def* c = OperandComponents(source, instr.operands[0], 3);
      nir_def* index = nir_iand_imm(b(), nir_f2u32(b(), nir_channel(b(), c, 2)), 3);
      coord = nir_load_deref(b(), nir_build_deref_array(b(), nir_build_deref_var(b(), var_cube_directions_), index));
      heap = var_heap_cube_;
      heap_word = 2;
      sampler_dim = GLSL_SAMPLER_DIM_CUBE;
      break;
    }
  }
  nir_def* value;
  if (weights) {
    // getWeights2D: frac(coord * size + offset - 0.5), 0 where the coordinate is NaN.
    nir_def* size = nir_frcp(b(), nir_channels(b(), inv_size, 0x3));
    nir_def* w = nir_fadd(b(), nir_fmul(b(), coord, size),
                          nir_imm_vec2(b(), instr.attributes.offset_x - 0.5f, instr.attributes.offset_y - 0.5f));
    w = nir_ffract(b(), w);
    w = nir_bcsel(b(), nir_fneu(b(), coord, coord), nir_imm_vec2(b(), 0.0f, 0.0f), w);
    value = nir_vec4(b(), nir_channel(b(), w, 0), nir_channel(b(), w, 1), nir_imm_float(b(), 0.0f),
                     nir_imm_float(b(), 0.0f));
  } else if (ShadowGatherApplies(instr, slot)) {
    // A point-filtered shadow map tap at an offset of whole or half texels is one texel of the gather at a
    // half-texel shifted coordinate (the library's make_shadow_gather.py rewrite, exact under the same
    // conditions: the pipeline sets kSpecShadowGather only for a point-filtered slot 15). Taps sharing a gather
    // coordinate merge into one gather (NIR CSE): a 2x2 filter is one gather, a 3x3 one four.
    auto shift = [](float o) { return o > 0.0f ? o - 0.5f : o + 0.5f; };
    const float ox = instr.attributes.offset_x, oy = instr.attributes.offset_y;
    const float gx = shift(ox), gy = shift(oy);
    const bool hi_x = ox > 0.0f, hi_y = oy > 0.0f;
    nir_def* c = nir_fadd(b(), coord, nir_fmul(b(), nir_imm_vec2(b(), gx, gy), nir_channels(b(), inv_size, 0x3)));
    c = nir_fmul(b(), c, nir_channels(b(), inv_size, 0xC));
    nir_tex_builder t{};
    t.coord = c;
    t.dim = GLSL_SAMPLER_DIM_2D;
    t.dest_type = nir_type_float32;
    if (key_.texture_handles || key_.deko3d) {  // deko3d: handles only, no heaps
      t.texture_handle = nir_channel(b(), SharedUint4(kSharedSlotHandles + slot), 0);
    } else {
      t.texture_deref = nir_build_deref_array(b(), nir_build_deref_var(b(), var_heap_2d_), nir_channel(b(), slot_words, 0));
      t.sampler_deref = nir_build_deref_array(b(), nir_build_deref_var(b(), var_samplers_),
                                              nir_iand_imm(b(), nir_channel(b(), slot_words, 3), 0xFFFF));
    }
    nir_def* gathered = nir_build_tex_struct(b(), nir_texop_tg4, t);
    nir_instr_as_tex(nir_def_instr(gathered))->component = 0;
    // Gather order: x (i0, j1), y (i1, j1), z (i1, j0), w (i0, j0).
    const uint32_t component = hi_x ? (hi_y ? 1 : 2) : (hi_y ? 0 : 3);
    value = nir_vec4(b(), nir_channel(b(), gathered, component), nir_imm_float(b(), 0.0f), nir_imm_float(b(), 0.0f),
                     nir_imm_float(b(), 1.0f));
  } else {
    if (dimension == xenos::FetchOpDimension::k2D) {
      if (instr.attributes.offset_x != 0.0f || instr.attributes.offset_y != 0.0f) {
        coord = nir_fadd(b(), coord,
                         nir_fmul(b(), nir_imm_vec2(b(), instr.attributes.offset_x, instr.attributes.offset_y),
                                  nir_channels(b(), inv_size, 0x3)));
      }
      coord = nir_fmul(b(), coord, nir_channels(b(), inv_size, 0xC));
    }
    nir_tex_builder t{};
    t.coord = coord;
    t.dim = sampler_dim;
    t.dest_type = nir_type_float32;
    if (key_.texture_handles || key_.deko3d) {  // deko3d: handles only, no heaps
      // NVK's combined image/sampler word from the shared block: NVK leaves a fetch with a handle as it is and NAK
      // takes it directly (one constant bank load instead of the heap descriptors' ~11 instructions).
      t.texture_handle = nir_channel(b(), SharedUint4(kSharedSlotHandles + slot), heap_word);
    } else {
      t.texture_deref =
          nir_build_deref_array(b(), nir_build_deref_var(b(), heap), nir_channel(b(), slot_words, heap_word));
      t.sampler_deref = nir_build_deref_array(b(), nir_build_deref_var(b(), var_samplers_),
                                              nir_iand_imm(b(), nir_channel(b(), slot_words, 3), 0xFFFF));
    }
    // The LOD as the library (and xenia's translators) read the fetch.
    const float bias = instr.attributes.lod_bias;
    nir_texop op;
    const bool register_gradients = instr.attributes.use_register_gradients && !instr.attributes.use_register_lod &&
                                    instr.attributes.use_computed_lod;
    if (lod_query) {
      op = nir_texop_lod;
    } else if (instr.attributes.use_register_lod) {
      op = nir_texop_txl;
      t.lod = nir_fadd_imm(b(), nir_load_var(b(), var_tex_lod_), bias);
    } else if (register_gradients) {
      op = nir_texop_txd;  // the gradients set by setGradientH / setGradientV (added below)
    } else if (!instr.attributes.use_computed_lod || !is_pixel_shader()) {
      op = nir_texop_txl;
      t.lod = nir_imm_float(b(), bias);
    } else if (bias != 0.0f) {
      op = nir_texop_txb;
      t.bias = nir_imm_float(b(), bias);
    } else {
      op = nir_texop_tex;
    }
    // Explicit mip selection for the planar reflection only. Leave puddle mask, AO and cubemaps intact.
    const bool road = key_.road_planar && is_pixel_shader() && slot == 12 &&
        dimension == xenos::FetchOpDimension::k2D && op == nir_texop_txl && instr.attributes.use_register_lod;
    if (road && key_.road_planar == 3) {
      value = nir_imm_vec4(b(), 0, 0, 0, 1);
    } else {
      auto* requested_lod = t.lod;
      if (road) t.lod = nir_imm_float(b(), 0.f);
      value = nir_build_tex_struct(b(), op, t);
      if (road && key_.road_planar == 2) {
        // Reduce highlight clipping where the material requests coarser levels.
        auto* peak = nir_fmax(b(), nir_channel(b(),value,0),
                     nir_fmax(b(),nir_channel(b(),value,1),nir_channel(b(),value,2)));
        auto* amount = nir_fsat(b(),nir_fmul_imm(b(),requested_lod,0.33333333f));
        auto* excess = nir_fmax(b(),nir_fadd_imm(b(),peak,-0.0625f),nir_imm_float(b(),0.f));
        auto* gain = nir_frcp(b(),nir_fadd_imm(b(),nir_fmul_imm(b(),nir_fmul(b(),amount,excess),8.f),1.f));
        value = nir_fmul(b(),value,nir_vec4(b(),gain,gain,gain,nir_imm_float(b(),1.f)));
      }
    }
    if (op == nir_texop_txd) {
      const uint32_t n = dimension == xenos::FetchOpDimension::k2D || dimension == xenos::FetchOpDimension::k1D ? 2 : 3;
      nir_tex_instr* tex = nir_instr_as_tex(nir_def_instr(value));
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_trim_vector(b(), nir_load_var(b(), var_gradients_h_), n));
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_trim_vector(b(), nir_load_var(b(), var_gradients_v_), n));
    }
    if (lod_query) {
      // The computed LOD in x (the rest 0), as xenia's getCompTexLOD.
      value = nir_vec4(b(), nir_channel(b(), value, 0), nir_imm_float(b(), 0.0f), nir_imm_float(b(), 0.0f),
                       nir_imm_float(b(), 0.0f));
    }
    // The fetch constant's conversions, fixed by the pipeline: only the ones this slot has are emitted.
    const uint32_t conversions = slot < 32 ? key_.texture_conversions[slot] : 0;
    const uint32_t gamma = (conversions >> 6) & 15, biased = (conversions >> 10) & 15;
    const int32_t exp_adjust = int32_t(conversions << 26) >> 26;
    if (!lod_query && (gamma || biased || exp_adjust)) {
      nir_def* c[4];
      for (uint32_t i = 0; i < 4; ++i) {
        c[i] = nir_channel(b(), value, i);
        if (gamma & (1u << i)) c[i] = PwlGammaToLinear(c[i]);
        if (biased & (1u << i)) c[i] = nir_fadd_imm(b(), nir_fmul_imm(b(), c[i], 2.0), -1.0f);
      }
      value = nir_vec4(b(), c[0], c[1], c[2], c[3]);
      if (exp_adjust) value = nir_fmul_imm(b(), value, std::ldexp(1.0, exp_adjust));
    }
  }
  StoreResult(instr.result, value);
  if (instr.is_predicated) nir_pop_if(b(), nullptr);
}

void XenosNirTranslator::ProcessVertexFetchInstruction(const ParsedVertexFetchInstruction& instr) {
  if (!is_vertex_shader()) {
    Fail("vertex fetch in a pixel shader");
    return;
  }
  const uint32_t k = vertex_fetch_index_++;
  if (k >= 16) {
    Fail("more than 16 vertex fetches");
    return;
  }
  if (!instr.result.GetUsedWriteMask() && !instr.is_mini_fetch) {
    // A full fetch that only sets up the address for minis: its attribute still exists (location k).
  }
  if (instr.is_predicated) nir_push_if(b(), PredicateMatches(instr.predicate_condition));
  if (!var_inputs_[k]) {
    var_inputs_[k] = nir_variable_create(shader_, nir_var_shader_in, glsl_vec4_type(), "fetch");
    var_inputs_[k]->data.location = VERT_ATTRIB_GENERIC0 + k;
  }
  nir_def* data = nir_load_var(b(), var_inputs_[k]);
  // The renderer's decode word (mw12Fetch) with the pipeline's value: the Vulkan attribute format did the
  // conversion unless the format is packed (10_11_11, 11_11_10, 2_10_10_10 as raw bits in x).
  const uint32_t code = key_.fetch_codes[k];
  const uint32_t kind = (code >> 12) & 3;
  if (kind != 0) {
    const bool is_signed = (code & (1u << 14)) != 0;
    const bool normalized = (code & (1u << 15)) != 0;
    nir_def* bits = nir_channel(b(), data, 0);  // raw bits (R32_SFLOAT attribute)
    auto unpack = [&](uint32_t offset, uint32_t width) -> nir_def* {
      nir_def* raw = is_signed ? nir_ibitfield_extract_imm(b(), bits, offset, width)
                               : nir_ubitfield_extract_imm(b(), bits, offset, width);
      nir_def* v = is_signed ? nir_i2f32(b(), raw) : nir_u2f32(b(), raw);
      if (normalized) {
        if (is_signed) {
          v = nir_fmax(b(), nir_fmul_imm(b(), v, 1.0 / double((1u << (width - 1)) - 1)), nir_imm_float(b(), -1.0f));
        } else {
          v = nir_fmul_imm(b(), v, 1.0 / double((1u << width) - 1));
        }
      }
      return v;
    };
    if (kind == 1) {
      data = nir_vec4(b(), unpack(0, 11), unpack(11, 11), unpack(22, 10), nir_imm_float(b(), 1.0f));
    } else if (kind == 2) {
      data = nir_vec4(b(), unpack(0, 10), unpack(10, 11), unpack(21, 11), nir_imm_float(b(), 1.0f));
    } else {
      data = nir_vec4(b(), unpack(0, 10), unpack(10, 10), unpack(20, 10), unpack(30, 2));
    }
  }
  const int32_t exp_adjust = int32_t(code << 10) >> 26;
  if (exp_adjust) {
    data = nir_fmul_imm(b(), data, std::ldexp(1.0, exp_adjust));
  }
  // Destination swizzle (3 bits per component: 0-3 source, 4 zero, 5 one, 7 keep).
  nir_deref_instr* dst = Register(instr.result.storage_index, instr.result.storage_addressing_mode);
  nir_def* previous = nir_load_deref(b(), dst);
  nir_def* c[4];
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t select = (code >> (i * 3)) & 7;
    c[i] = select <= 3 ? nir_channel(b(), data, select)
           : select == 4 ? nir_imm_float(b(), 0.0f)
           : select == 5 ? nir_imm_float(b(), 1.0f)
                         : nir_channel(b(), previous, i);
  }
  nir_store_deref(b(), dst, nir_vec4(b(), c[0], c[1], c[2], c[3]), 0xF);
  if (instr.is_predicated) nir_pop_if(b(), nullptr);
}

}  // namespace

NirTranslation TranslateXenosToNir(uint32_t type, const uint32_t* guest_code, uint32_t dword_count,
                                   const NirShaderKey& key) {
  NirTranslation out;
  // GLSL types live as long as their singleton: the NIR returned outlives this call (NAK compiles it later), so one
  // reference is kept for the process. NVK held one of its own; without it (deko3d) the types were freed after the
  // translation and NAK crashed in nir_split_array_vars (console 2026-11-03).
  static const bool kept = (glsl_type_singleton_init_or_ref(), true);
  (void)kept;
  glsl_type_singleton_init_or_ref();
  Shader shader(type == 0 ? xenos::ShaderType::kVertex : xenos::ShaderType::kPixel, 0, guest_code, dword_count,
                std::endian::big);
  rex::string::StringBuffer disassembly;
  shader.AnalyzeUcode(disassembly);
  Shader::Translation* translation = shader.GetOrCreateTranslation(0);
  XenosNirTranslator translator(key);
  translator.TranslateAnalyzedShader(*translation);
  if (!translator.error().empty()) {
    out.error = translator.error();
  } else {
    out.shader = translator.TakeShader();
  }
  glsl_type_singleton_decref();
  return out;
}

void FreeNir(nir_shader* shader) {
  if (shader) {
    ralloc_free(shader);
  }
}

// When this translator was compiled (deko_shader.cpp DekoShaderBuildStamp: the shader disk cache's validity).
const char* XenosNirBuildStamp() { return __DATE__ " " __TIME__; }

}  // namespace mw12::render
