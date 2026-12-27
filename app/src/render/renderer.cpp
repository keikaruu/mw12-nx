// MW12 renderer: initialization, shaders, pipelines and draws (see renderer.h). Render targets,
// resolves and presentation are in targets.cpp.

#include "trace_addr.h"
#include "renderer.h"


#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <unordered_set>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/logging.h>
#include <rex/system/frame_trace.h>
#include <rex/runtime.h>
#include <rex/system/xmemory.h>
#include <rex/ui/vulkan/provider.h>

#include "flight.h"
#include "memexport.h"
#include "switch_host.h"

#if defined(__SWITCH__)
extern "C" void (*g_rex_before_exit)();                                // rex_app.cpp, the debug server
#endif
#include "shader_stats.h"
#include "shaders/rect_list_gs.h"
#include "texture_cache.h"
#if defined(__SWITCH__)
#include "deko_test.h"
#if defined(MW12_DEKO3D)
extern "C" {
#include <switch/display/native_window.h>
}
#include <switch.h>
#endif
#include "nir/deko_shader.h"
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/string/buffer.h>
#include "nir/xenos_nir.h"
// Mesa's internal stage input (src/vulkan/util/vk_internal_exts.h): a NIR shader in place of a SPIR-V module.
struct VkPipelineShaderStageNirCreateInfoMESA {
  VkStructureType sType;
  const void* pNext;
  nir_shader* nir;
};
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA = VkStructureType(1000290001);
#endif

#if defined(__SWITCH__)
extern "C" bool RexSwitchSetCurrentThreadPriorityOk(int priority);  // sdk/src/core/threading_switch.h
extern "C" uint32_t RexSwitchCurrentThreadHandle();
extern "C" bool RexSwitchSetThreadPriority(uint32_t handle, int priority);
extern "C" uint64_t RexSwitchThreadCpuNs(uint32_t handle);

REXCVAR_DEFINE_INT32(mw12_record_cores, 0, "MW12",
                     "Switch: cores the renderer's record thread may run on (bit mask, 1 = core 0, 8 = core 3; 0: as "
                     "created); applied live");

#endif

REXCVAR_DEFINE_INT32(mw12_dump_memexport, 0, "MW12",
                     "MW12 renderer: write the guest memory window of this many memory export draws "
                     "(before and after the draw) to mw12_dump_dir");
REXCVAR_DEFINE_INT32(mw12_dump_memexport_from, 0, "MW12",
                     "MW12 renderer: mw12_dump_memexport starts at this memory export draw (e.g. one in gameplay)");
REXCVAR_DECLARE(std::string, mw12_dump_dir);
REXCVAR_DECLARE(int32_t, mw12_resolve_readback_texels);
REXCVAR_DEFINE_BOOL(mw12_compact_shared, false, "MW12", "Upload only the active deko3d shared uniform ranges");
REXCVAR_DEFINE_INT32(mw12_shared_texture_payload, 0, "MW12",
                     "Reuse the prepared texture portion of shared constants when only draw inputs change: "
                     "0 off, 1 on, 2 compare with ordinary construction");
REXCVAR_DEFINE_BOOL(mw12_dump_at_memexport, false, "MW12",
                    "MW12 renderer: at the first draw of the texture-to-memory pixel shader (906A), write every "
                    "render target of the frame and every resolved image to mw12_dump_dir");

REXCVAR_DEFINE_BOOL(mw12_wait_pending_writes, true, "MW12",
                    "MW12 renderer: a WAIT_REG_MEM on a guest address the stream itself writes (a write queued "
                    "behind GPU work) is decided by the queued value instead of waiting for the GPU to drain");
REXCVAR_DEFINE_BOOL(mw12_cp_callbacks, true, "MW12",
                    "MW12 renderer: D3D's callback handshakes (a scratch register flag, an interrupt, a wait for the "
                    "game to clear the flag) run when the ring reaches them, as the command processor does, unless "
                    "the stream waited for GPU results since the last one (then after the GPU work before them)");
REXCVAR_DEFINE_INT32(mw12_record_priority, 0x3A, "MW12",
                     "MW12 renderer (Switch): Horizon priority of the record thread. 0x3B = the game threads' band "
                     "(time-sliced with ~10 of them: 29 ms of CPU a frame took 44 ms); 0x3A = just above them, kept "
                     "off the system core, every wait of the thread blocking, with a watchdog that lowers it back to "
                     "0x3B if it ever runs 250 ms without blocking");
REXCVAR_DEFINE_BOOL(mw12_skip_after_prepare, false, "MW12",
                    "Diagnostic: normal draws are prepared on the ring and then dropped (no record, no GPU work)");
REXCVAR_DEFINE_INT32(mw12_record_template_frame, -1, "MW12",
                     "Diagnostic: first of eight frames for the record template census")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_record_pipeline_template, 0, "MW12",
                     "Reuse resolved IB pipelines: 0 off, 1 use, 2 compare with normal lookup")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_direct_fuse_queue, false, "MW12",
                    "Publish the register delta and the following direct indexed draw together")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_direct_geometry_cache, false, "MW12",
                    "Reuse record viewport and scissor across shader changes on direct draws")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_record_lean, false, "MW12",
                    "MW12 renderer: the record thread leaves out its per-packet and per-draw diagnostics (phase "
                    "timers: the per-phase report reads 0; busy time measured per busy span and as thread CPU time), "
                    "reads the draws' cvars once a frame, and binds the index buffer only when it changes; live, "
                    "applied at the next swap");
REXCVAR_DEFINE_BOOL(mw12_profile_texture_mask_changes, false, "MW12",
                    "Count and sample clean shared texture slot checks on shader mask changes in lean mode.");
REXCVAR_DEFINE_BOOL(mw12_setup_cache, false, "MW12",
                    "MW12 renderer (with mw12_record_lean): a draw takes the last draw's setup (pass size, viewport, "
                    "scissor, pipeline key, and its pipeline with the same texture slots) while no register it is "
                    "made from changed, and looks up only the texture slots whose fetch constant changed; live, "
                    "applied at the next swap");
REXCVAR_DEFINE_BOOL(mw12_setup_verify, false, "MW12",
                    "MW12 renderer: with mw12_setup_cache, every draw that would take the kept setup recomputes it and "
                    "logs a difference ([verify] setup cache differs)");
REXCVAR_DECLARE(bool, mw12_barrier_tracking);
REXCVAR_DECLARE(bool, mw12_barrier_narrow);
REXCVAR_DECLARE(bool, mw12_depth_handover);
REXCVAR_DEFINE_BOOL(mw12_skip_gpu_draws, false, "MW12",
                    "Diagnostic: normal draws are recorded without their draw command (no GPU work for geometry)");
REXCVAR_DEFINE_BOOL(mw12_edge_pad_blit, true, "MW12",
                    "MW12 renderer: resolved images sampled with clamp past their texture's size get their edge "
                    "texels by two nearest blits (false: doubling copies, a barrier after each)");
REXCVAR_DEFINE_INT32(mw12_deko3d_sync_each, 0, "MW12",
                     "MW12 renderer on deko3d (bring-up): submit and wait after each of the first N commands; the "
                     "first the GPU does not finish is logged with the draw's shaders");
REXCVAR_DEFINE_BOOL(mw12_deko3d_own_storage, false, "MW12",
                    "MW12 renderer on deko3d: memory blocks in our own heap memory instead of deko3d's");
REXCVAR_DEFINE_BOOL(mw12_deko3d_selftest, false, "MW12",
                    "MW12 renderer (Switch) diagnostics: at start, a triangle drawn through a deko3d device of its own "
                    "with shaders from our NAK path, the pixels checked ([deko3d] self-test, docs/deko3d-plan.md D0)");
REXCVAR_DEFINE_BOOL(mw12_memexport_callback_sync, false, "MW12",
                    "MW12 renderer (diagnostics): D3D callbacks after a memory export draw wait until its results are "
                    "in guest memory (slow: the GPU drains at that callback)");
REXCVAR_DEFINE_BOOL(mw12_hot_pages, true, "MW12",
                    "MW12 renderer: guest pages the CPU keeps faulting on (writes; reads on Horizon) stop being "
                    "watched and are compared with a copy once a frame (TextureCache::Watch)");
REXCVAR_DEFINE_BOOL(mw12_shadow_gather, true, "MW12",
                    "MW12 renderer: shadow filters read with one gather where the library has the rewrite and the "
                    "sampler is point-filtered (the same texels)");
REXCVAR_DEFINE_BOOL(mw12_resolve_write_sync, false, "MW12",
                    "MW12 renderer diagnostics: vertices and indices read from a resolve's destination wait for its "
                    "write to guest memory (its range is taken generously: ~5 waits a frame in MW12, none needed)");
REXCVAR_DEFINE_STRING(mw12_resolve_readback_sync, "", "MW12",
                      "MW12 renderer diagnostics: the stream waits after a resolve read back to guest memory until it "
                      "has landed (\"\": never, \"all\": every such resolve, otherwise the resolves to the guest "
                      "addresses listed, 8 hex digits each, e.g. 1E898000,1C124000)");
REXCVAR_DEFINE_STRING(mw12_skip_ps, "", "MW12",
                      "MW12 renderer diagnostics: draws of these pixel shaders are skipped (the low 8 hex digits of "
                      "each id, comma-separated): what a shader costs the GPU, measured by removing its work (the "
                      "per-draw profile on deko3d gives a draw the time of the work before it)");
#if defined(__SWITCH__)
constexpr int32_t kMemexportSyncDefault = 0;  // 1 cost the console a third of its frame rate
#else
constexpr int32_t kMemexportSyncDefault = 1;
#endif
REXCVAR_DEFINE_BOOL(mw12_light_fence, false, "MW12", "Use a submission fence for synchronous light exports");
REXCVAR_DEFINE_INT32(mw12_memexport_sync, kMemexportSyncDefault, "MW12",
                     "MW12 renderer: memory export results the game's CPU reads (its lighting tile lists) must be "
                     "there first (0: no wait: now and then the previous frame's, sky-coloured blocks on edges against "
                     "the sky for a frame; 1: the stream waits after each export until it is in guest memory, as the "
                     "reference's synchronous readback; -34 % fps on the console, where it is off until the game's "
                     "reader is found; 2: no stream wait, but D3D's callback flags written after an export wait for "
                     "it, as the hardware's command processor would)");
REXCVAR_DEFINE_STRING(mw12_memexport_sync_windows, "", "MW12",
                      "MW12 renderer: mw12_memexport_sync 1 waits only after the exports to these windows (guest "
                      "addresses, 8 hex digits each, e.g. 1E88A000; \"\": every export)");
REXCVAR_DEFINE_STRING(mw12_tiles_never_far, "1E88A000", "MW12",
                      "MW12 renderer: the lighting tile classes the game's CPU reads (its memory export to this "
                      "window, e.g. 1E88A000: one word per 32x32 tile, rows of 64 words, 40 used) never say \"far\" "
                      "(0 -> FF0000FF): every tile is lit, the haze still follows each pixel's depth. The CPU reads "
                      "the classes of a frame or two before, so near geometry turning into a far tile was hazed to "
                      "sky colour (the sky squares) unless the stream waited for the export (-27 % fps)");
REXCVAR_DEFINE_BOOL(mw12_swap_sync, false, "MW12",
                    "MW12 renderer diagnostics: at every swap the stream waits until the GPU has done all work before it "
                    "and its results are in guest memory (no run-ahead past a frame)");
REXCVAR_DEFINE_BOOL(mw12_depth_zcull, true, "MW12",
                    "MW12 renderer: depth targets without TRANSFER_DST, so NVK gives them a ZCULL plane (hierarchical depth "
                    "culling); a grown depth target then starts empty");
REXCVAR_DEFINE_BOOL(mw12_resolve_swap, true, "MW12",
                    "MW12 renderer: a resolve of a whole colour target that clears it swaps the images instead of copying");
REXCVAR_DEFINE_BOOL(mw12_texture_post_spec, true, "MW12",
                    "MW12 renderer: pipelines are specialised on the fetch slots whose sampler word carries "
                    "conversions (g_SpecTexturePost); the others' conversion code is compiled out (false: all kept)");
REXCVAR_DEFINE_BOOL(mw12_mask_unwritten_rts, true, "MW12",
                    "MW12 renderer: colour targets the pixel shader does not export are left out of the write mask, as "
                    "the EDRAM keeps them (false: the register's mask only; host attachments get undefined values)");
#if defined(__SWITCH__)
REXCVAR_DEFINE_STRING(mw12_nir_shaders, "", "MW12",
                      "MW12 renderer (Switch): shaders translated from the microcode straight into NIR instead of the "
                      "library's SPIR-V (docs/nir-retranslator.md): \"all\", or library ids (hex, as the GPU profile "
                      "names them) of vertex or pixel shaders whose pipelines use it; empty = off");
REXCVAR_DEFINE_BOOL(mw12_nir_memexport, true, "MW12",
                    "MW12 renderer (Switch): shaders with memory export (the ones that start the render jobs) "
                    "translated into NIR too (false: they keep the library's SPIR-V)");
#endif
REXCVAR_DEFINE_BOOL(mw12_resolve_lazy_swap, true, "MW12",
                    "MW12 renderer: a resolve of a whole colour target without a clear swaps too, the target's content "
                    "copied back only if it is read before being cleared");
REXCVAR_DEFINE_BOOL(mw12_depth_clear_attachments, true, "MW12",
                    "MW12 renderer: Direct3D's depth clear rectangles as vkCmdClearAttachments instead of draws");
REXCVAR_DEFINE_BOOL(mw12_merge_tiles, true, "MW12",
                    "MW12 renderer: predicated tiling as one pass - the first tile (by bin select) is drawn, cleared "
                    "and resolved over the whole screen and the other tiles' commands (the same ones replayed) are "
                    "left out. PC gameplay: ~1150 draws a frame fewer, GPU -15%, record thread -13%; captures match");
REXCVAR_DEFINE_BOOL(mw12_probe_half_rate, false, "MW12",
                    "MW12 renderer: the reflection probe's six cube faces are rendered every other frame each (half "
                    "of them a frame); the cube keeps a face's previous version meanwhile");
REXCVAR_DEFINE_INT32(mw12_probe_period, 0, "MW12",
                     "MW12 renderer: each reflection probe face is rendered every N frames (N > 1; 0: 2 with "
                     "mw12_probe_half_rate, else every frame): 3 = two faces a frame, 6 = one");
REXCVAR_DEFINE_INT32(mw12_shadow_cascades, 3, "MW12",
                     "MW12 renderer, Switch budget: shadow cascades drawn, near first (3 all; 2 = no far shadows; 1; "
                     "0 = none). A left-out cascade keeps its clears and resolve: it is empty depth, no shadow");
REXCVAR_DEFINE_INT32(mw12_shadow_far_period, 0, "MW12",
                     "MW12 renderer, Switch budget (experimental): the far shadow cascade drawn every N frames (N > 1; "
                     "0 = every frame). Between, its draws, clears and resolve are left out and the atlas keeps the "
                     "old far slice, which the frame's new light matrix samples: far shadows may swim when moving");
// 1200 (was 400): ~4 submissions a frame instead of 9 (~4,800 draws). Each submission is a kickoff IPC to
// nvservices, ~0.5 ms of CPU on the console (216 kickoffs a second, ~111 ms, nir19); the GPU still starts
// well before the frame ends, and waits for GPU results submit at once wherever they are.
REXCVAR_DEFINE_INT32(mw12_submit_draws, 1200, "MW12",
                     "MW12 renderer: submit the command buffer at the first resolve after this many draws, so the GPU "
                     "works while the ring records the rest of the frame (0: only where the stream requires it)");
REXCVAR_DEFINE_BOOL(mw12_verify_bindings, false, "MW12",
                    "MW12 renderer diagnostics (white flashes): every reuse of a remembered texture binding, kept "
                    "vertex/index data or constant block is checked against a fresh lookup / the guest memory / the "
                    "registers; differences are logged ([verify])");
REXCVAR_DEFINE_BOOL(mw12_draw_log, false, "MW12",
                    "MW12 renderer: keep the last 2048 draws' state for the hang and memory export reports "
                    "(diagnostics; 30 register reads a draw)");
REXCVAR_DEFINE_BOOL(mw12_record_thread, true, "MW12",
                    "MW12 renderer: record the Vulkan commands on a thread of their own (the ring thread reads the "
                    "command stream and copies what the draws need out of guest memory)");
REXCVAR_DECLARE(std::string, mw12_capture_frames);
REXCVAR_DECLARE(bool, mw12_gpu_profile_split);
REXCVAR_DECLARE(std::string, mw12_capture_heavy);
REXCVAR_DECLARE(std::string, mw12_capture_vertex_shaders);

namespace mw12::render {

namespace {


}  // namespace

namespace {

// Shared constant block of shader_common.h (uint4 units).
// v[84..115] (past the library's 84): per slot NVK's combined image/sampler handles (x 2D, y 3D, z cube), for the
// NIR translation's fetches by handle.
constexpr uint32_t kSharedUint4Count = 116;  // also the size of Renderer::shared_.shared_copy
constexpr uint32_t kSharedSlotTextures = 0, kSharedSlotInvSize = 32, kSharedMisc = 64,
                   kSharedInputRemap = 67, kSharedLoops = 71, kSharedFetchCodes = 79, kSharedMemExport = 83,
                   kSharedSlotHandles = 84;
// Largest guest memory window a draw's memory export gets (exports beyond it are dropped).
constexpr uint32_t kMaxMemExportWindow = 16 * 1024 * 1024;

// What happened to a draw (diagnostics).
enum : uint32_t {
  kDrawn,
  kDrawResolve,
  kDrawSkipPrimitive,
  kDrawSkipShader,
  kDrawSkipTile,
  kDrawFailed,
  kDrawSkipMode,
  kDrawSkipViz,
  kDrawSkipProbe,
  kDrawSkipShadow,
};
const char* const kDrawReasonNames[] = {"drawn",  "resolve",   "skip-prim", "skip-shader", "skip-tile",
                                        "failed", "skip-mode", "skip-viz",  "skip-probe",  "skip-shadow"};
constexpr uint32_t kDrawReasonCount = 10;
// Direct3D's clear vertex shader (a rectangle in window coordinates, depth in z).
constexpr uint64_t kClearVertexShader = 0x388157F6EB93CFF4ull;
// Its pixel shader: the colour from the vertex shader (the second fetch) passed through.
constexpr uint64_t kClearPixelShader = 0x0101000876A77A2Aull;

// A pause in a spin loop.
inline void CpuRelax() {
#if defined(__aarch64__)
  asm volatile("yield");
#elif defined(__x86_64__) || defined(_M_X64)
  __builtin_ia32_pause();
#endif
}

// Specialization constant bits (shader_common.h).
constexpr uint32_t kSpecAlphaTest = 1u << 1;
constexpr uint32_t kSpecInvTextureSize = 1u << 9;
constexpr uint32_t kSpecAlphaFuncShift = 16;
constexpr uint32_t kSpecFixed16Rt0 = 1u << 24;
constexpr uint32_t kSpecShadowGather = 1u << 10;  // tools/shaders/make_shadow_gather.py

// A memory export stream constant as D3D sets up eA: x the base in dwords with bit 30 set, y the
// first index, z the format, w the element count, y-w carrying 2^23 (shader_common.h mw12MemExport).
// The window it addresses: [base, base + count * element size).
bool StreamConstantWindow(const uint32_t* c, uint32_t& base, uint32_t& bytes) {
  if ((c[0] >> 30) != 1 || (c[1] >> 23) != 0x96 || (c[2] >> 23) != 0x96 || (c[3] >> 23) != 0x96) {
    return false;
  }
  uint32_t element;
  switch ((c[2] >> 8) & 0x3F) {
    case 6: case 7: case 25: case 31: case 36: element = 4; break;
    case 26: case 32: case 37: element = 8; break;
    case 38: element = 16; break;
    default: return false;
  }
  base = c[0] << 2;  // as the shader computes it (bit 30 shifted out)
  bytes = (c[3] & 0x7FFFFF) * element;
  return bytes != 0;
}

// Vertex attribute format for a fetch, or VK_FORMAT_R32_SFLOAT with a decode kind for the packed
// formats the shader unpacks itself (mw12Fetch in shader_common.h).
VkFormat VertexFormat(const ShaderLibrary::VertexFetch& f, uint32_t& decode_kind) {
  decode_kind = 0;
  const auto pick = [&](VkFormat unorm, VkFormat snorm, VkFormat uscaled, VkFormat sscaled) {
    if (f.is_integer) {
      return f.is_signed ? sscaled : uscaled;
    }
    return f.is_signed ? snorm : unorm;
  };
  switch (f.format) {
    case 6:  // k_8_8_8_8
      return pick(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_USCALED,
                  VK_FORMAT_R8G8B8A8_SSCALED);
    case 7:  // k_2_10_10_10
      decode_kind = 3;
      return VK_FORMAT_R32_SFLOAT;
    case 16:  // k_10_11_11
      decode_kind = 1;
      return VK_FORMAT_R32_SFLOAT;
    case 17:  // k_11_11_10
      decode_kind = 2;
      return VK_FORMAT_R32_SFLOAT;
    case 25:  // k_16_16
      return pick(VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_USCALED,
                  VK_FORMAT_R16G16_SSCALED);
    case 26:  // k_16_16_16_16
      return pick(VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM,
                  VK_FORMAT_R16G16B16A16_USCALED, VK_FORMAT_R16G16B16A16_SSCALED);
    case 31:
      return VK_FORMAT_R16G16_SFLOAT;
    case 32:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 36:
      return VK_FORMAT_R32_SFLOAT;
    case 37:
      return VK_FORMAT_R32G32_SFLOAT;
    case 57:
      return VK_FORMAT_R32G32B32_SFLOAT;
    case 38:
      return VK_FORMAT_R32G32B32A32_SFLOAT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

// mw12_verify_bindings: checks and differences per kind of remembered state; true when this difference should be
// logged in detail (the first 40 of a kind). A summary of every kind every 65,536 checks.
enum VerifyKind : uint32_t { kVerifyStaleTexture, kVerifyBinding, kVerifyKeptData, kVerifyConstants, kVerifyKinds };
std::atomic<uint64_t> g_verify_checks[kVerifyKinds], g_verify_differences[kVerifyKinds];
bool VerifyNote(VerifyKind kind, bool differs) {
  static const char* const kNames[kVerifyKinds] = {"texture needing a reload kept", "texture binding",
                                                   "kept vertex/index data", "reused constant block"};
  const uint64_t checks = g_verify_checks[kind].fetch_add(1, std::memory_order_relaxed) + 1;
  const uint64_t differences = g_verify_differences[kind].fetch_add(differs, std::memory_order_relaxed) + differs;
  if ((checks & 0xFFFF) == 0) {
    REXLOG_INFO("[verify] {}: {} differences in {} checks", kNames[kind], differences, checks);
  }
  return differs && differences <= 40;
}

struct HostViewport {
  float x, y, width, height, min_depth, max_depth;
  float ndc_scale[2], ndc_offset[2];
};

// The guest viewport as a host viewport plus the NDC scale and offset the vertex shader applies
// (g_NdcScale / g_NdcOffset), after the SDK's GetHostViewportInfo (no resolution scaling, half-pixel
// offset on, reversed depth allowed, Vulkan's top-left origin).
HostViewport ComputeViewport(const Regs& regs, uint32_t x_max, uint32_t y_max) {
  const auto clip = regs.Get<reg::PA_CL_CLIP_CNTL>();
  const auto vte = regs.Get<reg::PA_CL_VTE_CNTL>();
  const auto mode = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  const auto vtx = regs.Get<reg::PA_SU_VTX_CNTL>();
  const float scale_xy[2] = {
      vte.vport_x_scale_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_XSCALE) : 1.0f,
      vte.vport_y_scale_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_YSCALE) : 1.0f};
  const float scale_z = vte.vport_z_scale_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_ZSCALE) : 1.0f;
  const float offset_base_xy[2] = {
      vte.vport_x_offset_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_XOFFSET) : 0.0f,
      vte.vport_y_offset_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_YOFFSET) : 0.0f};
  const float offset_z = vte.vport_z_offset_ena ? regs.Float(XE_GPU_REG_PA_CL_VPORT_ZOFFSET) : 0.0f;
  // Screen space: the tiles of predicated tiling are drawn at their place in the whole surface, so the
  // window offset that moves a tile into the EDRAM is not applied (geometry given in EDRAM space, with
  // the offset off, is moved back).
  float offset_add_xy[2] = {};
  if (!mode.vtx_window_offset_enable) {
    const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
    offset_add_xy[0] -= float(window.window_x_offset);
    offset_add_xy[1] -= float(window.window_y_offset);
  }
  if (vtx.pix_center == xenos::PixelCenter::kD3DZero) {
    offset_add_xy[0] += 0.5f;
    offset_add_xy[1] += 0.5f;
  }
  const uint32_t xy_max[2] = {std::max(x_max, 1u), std::max(y_max, 1u)};
  // Z: Direct3D's 0..W clip space (the game sets dx_clip_space_def); the depth range from the
  // viewport registers (Vulkan allows min > max). The same with clipping disabled (Direct3D's clears
  // place their depth this way).
  float z_offset = offset_z, z_scale = scale_z;
  if (!clip.dx_clip_space_def) {
    z_offset = offset_z - scale_z;
    z_scale = scale_z * 2.0f;
  }
  HostViewport out{};
  out.min_depth = std::clamp(z_offset, 0.0f, 1.0f);
  out.max_depth = std::clamp(z_offset + z_scale, 0.0f, 1.0f);
  if (clip.clip_disable) {
    // Screen-space draws: a viewport over the whole target, the transform in the vertex shader.
    float offsets[2], extents[2];
    for (uint32_t i = 0; i < 2; ++i) {
      const float extent = float(std::min(8192u, xy_max[i]));
      const float to_ndc = 2.0f / extent;
      out.ndc_scale[i] = scale_xy[i] * to_ndc;
      out.ndc_offset[i] = (offset_base_xy[i] - extent * 0.5f + offset_add_xy[i]) * to_ndc;
      offsets[i] = 0.0f;
      extents[i] = extent;
    }
    out.x = offsets[0];
    out.y = offsets[1];
    out.width = extents[0];
    out.height = extents[1];
    return out;
  }
  float offsets[2], extents[2];
  for (uint32_t i = 0; i < 2; ++i) {
    const float offset_axis = offset_base_xy[i] + offset_add_xy[i];
    const float scale_abs = std::abs(scale_xy[i]);
    const float axis_max = float(xy_max[i]);
    const uint32_t a0 = uint32_t(std::clamp(offset_axis - scale_abs, 0.0f, axis_max));
    const uint32_t a1 = uint32_t(std::clamp(offset_axis + scale_abs, 0.0f, axis_max));
    const uint32_t extent = a1 - a0;
    offsets[i] = float(a0);
    extents[i] = float(extent);
    if (extent) {
      out.ndc_scale[i] = scale_xy[i] * 2.0f / float(extent);
      out.ndc_offset[i] = (offset_axis - (float(a0) + float(extent) * 0.5f)) * 2.0f / float(extent);
    } else {
      out.ndc_scale[i] = 1.0f;
      out.ndc_offset[i] = 0.0f;
    }
  }
  out.x = offsets[0];
  out.y = offsets[1];
  out.width = extents[0];
  out.height = extents[1];
  return out;
}

struct Scissor {
  int32_t x0, y0, x1, y1;
};

Scissor ComputeScissor(const Regs& regs) {
  const auto tl = regs.Get<reg::PA_SC_WINDOW_SCISSOR_TL>();
  const auto br = regs.Get<reg::PA_SC_WINDOW_SCISSOR_BR>();
  int32_t x0 = int32_t(tl.tl_x), y0 = int32_t(tl.tl_y), x1 = int32_t(br.br_x), y1 = int32_t(br.br_y);
  // Screen space (see ComputeViewport): a scissor given in EDRAM space is moved back.
  const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
  if (tl.window_offset_disable) {
    x0 -= window.window_x_offset;
    y0 -= window.window_y_offset;
    x1 -= window.window_x_offset;
    y1 -= window.window_y_offset;
  }
  const auto screen_tl = regs.Get<reg::PA_SC_SCREEN_SCISSOR_TL>();
  const auto screen_br = regs.Get<reg::PA_SC_SCREEN_SCISSOR_BR>();
  x0 = std::max(x0, int32_t(screen_tl.tl_x));
  y0 = std::max(y0, int32_t(screen_tl.tl_y));
  x1 = std::min(x1, int32_t(screen_br.br_x));
  y1 = std::min(y1, int32_t(screen_br.br_y));
  // The tile: the EDRAM surface (pitch wide) starts at the negated window offset on the screen.
  const int32_t tile_x0 = -int32_t(window.window_x_offset), tile_y0 = -int32_t(window.window_y_offset);
  const int32_t pitch = int32_t(std::max<uint32_t>(regs.Get<reg::RB_SURFACE_INFO>().surface_pitch, 1));
  x0 = std::max(x0, std::max(tile_x0, 0));
  y0 = std::max(y0, std::max(tile_y0, 0));
  x1 = std::min(x1, tile_x0 + pitch);
  x1 = std::max(x1, x0);
  y1 = std::max(y1, y0);
  return {x0, y0, x1, y1};
}

}  // namespace


// What BackDraw takes from SetupDraw. Zero-filled before use so it can be compared as bytes (mw12_setup_verify).
struct Renderer::DrawSetup {
  HostViewport vp;  // in samples, against the pass
  Scissor sc;
  reg::RB_DEPTHCONTROL depth_control;
  reg::RB_COLORCONTROL color_control;
  uint32_t color_mask, width, height;  // BeginPassFor's arguments
  uint32_t pitch, sx, tile_x0, window_x_offset;
  bool depth_used;
  PipelineKey key;  // up to the vertex input: the texture parts are added per draw
};

// The last full draw's setup, what it was made from, and the pipeline of the last draw (BackDraw).
struct Renderer::SetupCache {
  HostViewport base_viewport{};
  Scissor base_scissor{};
  bool geometry_valid = false;
  bool valid = false;
  uint64_t generation = 0;
  const void* vs = nullptr;
  const void* vs_loaded = nullptr;
  const void* ps = nullptr;
  const void* ps_loaded = nullptr;
  uint32_t prim = 0, flags = 0, rect_bottom = 0, tiles_merge_count = 0;
  uint64_t edram_sequence = 0, targets_generation = 0, pass_serial = 0;
  uint32_t pass_width = 0, pass_height = 0;
  DrawSetup s{};
  bool pipeline_valid = false;
  gpu::PipelineHandle pipeline{};
  uint64_t counts[kSetupCountCount] = {};
  uint64_t reported[kSetupCountCount] = {};
  uint64_t reported_frame = 0;
};

#if defined(__SWITCH__)
namespace {
// mw12_nir_shaders: "all", or library ids of vertex or pixel shaders whose pipelines are translated into NIR.
struct NirSelection {
  bool all = false;
  std::vector<uint64_t> ids;
  bool any() const { return all || !ids.empty(); }
};
const NirSelection& NirShaders() {
  static const NirSelection selection = [] {
    NirSelection result;
    const std::string value = REXCVAR_GET(mw12_nir_shaders);
    if (value == "all") {
      result.all = true;
      return result;
    }
    size_t i = 0;
    while (i < value.size()) {
      while (i < value.size() && !std::isxdigit(static_cast<unsigned char>(value[i]))) ++i;
      size_t j = i;
      while (j < value.size() && std::isxdigit(static_cast<unsigned char>(value[j]))) ++j;
      if (j > i) result.ids.push_back(std::stoull(value.substr(i, j - i), nullptr, 16));
      i = j;
    }
    return result;
  }();
  return selection;
}
bool NirSelected(const ShaderLibrary::Shader* vertex, const ShaderLibrary::Shader* pixel) {
  const NirSelection& selection = NirShaders();
  if (selection.all) return true;
  for (uint64_t id : selection.ids) {
    if ((vertex && vertex->resource_id == id) || (pixel && pixel->resource_id == id)) return true;
  }
  return false;
}
}  // namespace
#endif

Renderer::Renderer() = default;
Renderer::~Renderer() { Shutdown(); }

bool Renderer::Initialize(rex::ui::vulkan::VulkanProvider* provider, rex::memory::Memory* memory,
                          ShaderLibrary* library) {
  memory_ = memory;
  library_ = library;
#if defined(MW12_DEKO3D)
  (void)provider;  // no Vulkan on deko3d: the provider is not created (gpu_system.cpp)
  vk_.own_storage = REXCVAR_GET(mw12_deko3d_own_storage);
  if (!vk_.Initialize()) {
    REXLOG_ERROR("[mw12r] deko3d device creation failed");
    return false;
  }
  vk_.sync_each = uint32_t(std::max(REXCVAR_GET(mw12_deko3d_sync_each), 0));
  swapchain_ = std::make_unique<gpu::dk::Swapchain>();
  if (!swapchain_->Create(vk_, nwindowGetDefault(), 1280, 720)) {
    REXLOG_ERROR("[mw12r] deko3d swapchain creation failed");
    return false;
  }
  REXLOG_INFO("[mw12r] deko3d: device, queue and a {}x{} swapchain on the default window (no Vulkan)",
              swapchain_->width(), swapchain_->height());
  if (vk_.lost()) {
    // Bring-up: does the GPU start on this process's work once the window is presented to? Two images presented,
    // then the probe's counter watched for 2 s.
    const uint32_t before = vk_.CounterValue();
    for (int i = 0; i < 2; ++i) {
      const int slot = swapchain_->Acquire(vk_);
      swapchain_->Present(vk_, slot);
    }
    uint32_t after = before;
    for (int i = 0; i < 200 && after == before; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      after = vk_.CounterValue();
    }
    REXLOG_INFO("[deko3d] after presenting twice: counter {} -> {} ({})", before, after,
                after != before ? "the GPU ran the probe's work" : "still nothing");
    if (after != before) {
      vk_.Found();
      vk_.ProbeSubmissions(1);  // the context's own commands, now that the GPU runs
    }
  }
#else
  if (!vk_.Initialize(provider)) {
    return false;
  }
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
#endif

  const uint32_t heap_sizes[4] = {TextureCache::kHeap2D, TextureCache::kHeap3D, TextureCache::kHeapCube,
                                  TextureCache::kHeapSamplers};
  bindings_ = std::make_unique<gpu::Bindings>(vk_);
  if (!bindings_->Create(heap_sizes, kConstantBlockBytes, kSharedUint4Count * 16)) {
    REXLOG_ERROR("[mw12r] cannot create the descriptor heaps and layouts");
    return false;
  }
#if !defined(MW12_DEKO3D)
  {
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = sizeof(rect_list_gs);
    module_info.pCode = rect_list_gs;
    if (fn.vkCreateShaderModule(device, &module_info, nullptr, &rect_list_gs_) != VK_SUCCESS) {
      return false;
    }
  }
  pipelines_.Initialize(bindings_.get(), rect_list_gs_);
  if (!edram_.CreateDepthColorPipeline(pipelines_.vk_cache())) {
    return false;
  }
#else
  // deko3d: the shader disk cache (no Vulkan cache, no rect list module: the geometry shader is built by NAK).
  pipelines_.Initialize(bindings_.get(), VK_NULL_HANDLE);
#endif
  textures_ = std::make_unique<TextureCache>();
  if (!textures_->Initialize(vk_, memory_, *bindings_)) {
    return false;
  }
  pipelines_.SetTextureHandles(textures_->handles());
  edram_.Attach(textures_.get(), memory_);
  inputs_.Initialize(memory_, textures_.get());
  texture_bindings_.Initialize(textures_.get());
  textures_->SetGpuImageLookup([this](uint32_t address, bool inside, TextureCache::GpuImage& out) {
    return edram_.LookupResolved(address, inside, out);
  });
  textures_->SetDepthAsColor([this](uint64_t depth_serial, bool convert, TextureCache::GpuImage* out) {
    return edram_.DepthAsColor(depth_serial, convert, out);
  });
  textures_->SetPadEdges([this](uint64_t serial, uint32_t width, uint32_t height, bool record) {
    return edram_.PadEdges(serial, width, height, record);
  });
#if defined(__SWITCH__)
  hook_owner_ = this;
  g_rex_before_exit = []() {
    if (Renderer* self = hook_owner_) {
      const bool idle = self->vk_.HaltForExit(1000000000ull);
#if defined(MW12_DEKO3D)
      if (self->swapchain_) {
        self->swapchain_->Destroy(self->vk_);  // before the process ends: vi must not keep our buffers queued
      }
#endif
      std::fprintf(stderr, "[mw12r] exit: queue halted, GPU %s\n", idle ? "idle" : "still busy after 1 s");
    }
  };
#endif
#if defined(__SWITCH__)
  if (REXCVAR_GET(mw12_deko3d_selftest)) {
    REXLOG_INFO("[deko3d] self-test: {}", RunDekoSelfTest());
    REXLOG_INFO("[deko3d] seam test: {}", RunDekoSeamTest());
  }
#endif
  REXLOG_INFO("[mw12r] renderer ready ({} shaders in the library)", library_->size());
  return true;
}

void Renderer::Shutdown() {
#if defined(__SWITCH__)
  if (hook_owner_ == this) {
    g_rex_before_exit = nullptr;
    hook_owner_ = nullptr;
  }
#endif
  watchdog_stop_.store(true, std::memory_order_relaxed);
  if (record_watchdog_.joinable()) {
    record_watchdog_.join();
  }
  results_.Shutdown();
  if (!vk_.device()) {
    return;
  }
  vk_.DrainSubmits();  // the swap blits run there
  if (swap_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(swap_mutex_);
      swap_stop_ = true;
    }
    swap_cv_.notify_all();
    swap_thread_.join();
  }
  for (SwapCopy& copy : swap_copies_) {
    if (copy.image) {
      gpu::DestroyImageLater(vk_, copy.image, copy.allocation);
    }
    copy = SwapCopy{};
  }
#if !defined(MW12_DEKO3D)
  for (SwapBlit& slot : swap_blits_) {
    if (slot.fence) {
      vk_.fn().vkWaitForFences(vk_.device(), 1, &slot.fence, VK_TRUE, UINT64_MAX);
      vk_.fn().vkDestroyFence(vk_.device(), slot.fence, nullptr);
    }
    if (slot.pool) {
      vk_.fn().vkDestroyCommandPool(vk_.device(), slot.pool, nullptr);
    }
    slot = SwapBlit{};
  }
#endif
  vk_.ReleaseAll();  // what waits for the GPU may still use the texture cache
  inputs_.Release();
#if !defined(MW12_DEKO3D)
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
#endif
  if (textures_) {
    textures_->Shutdown();
    textures_.reset();
  }
  pipelines_.Shutdown();
  edram_.Shutdown();
  profile_pool_.reset();
#if !defined(MW12_DEKO3D)
  if (rect_list_gs_) fn.vkDestroyShaderModule(device, rect_list_gs_, nullptr);
#endif
  if (bindings_) {
    bindings_->Destroy();
  }
#if defined(MW12_DEKO3D)
  if (swapchain_) {
    swapchain_->Destroy(vk_);
    swapchain_.reset();
  }
#endif
  vk_.Shutdown();
  bindings_.reset();  // after the deferred releases (memory export sets go back to its list)
}

void Renderer::OnShaderLoad(uint32_t type, const uint32_t* guest_code, uint32_t dword_count, uint64_t code_hash) {
  ActiveShader& active = type == 0 ? front_vs_ : front_ps_;
  active.code_dwords = dword_count;
  active.code_hash = code_hash;
  auto it = loaded_shaders_.find(code_hash ^ (uint64_t(type) << 63));
  if (it == loaded_shaders_.end()) {
    LoadedShader loaded;
    loaded.shader = library_->Find(type, guest_code, dword_count);
#if defined(__SWITCH__)
    // The SDK's Shader is linked statically only on the Switch (the PC SDK DLL does not export it): PC keeps 0xF.
    if (type == 1) {
      // Once per shader: the colour exports, as the reference backends take them (Shader::writes_color_targets).
      rex::graphics::Shader analysis(rex::graphics::xenos::ShaderType::kPixel, 0, guest_code, dword_count,
                                     std::endian::big);
      rex::string::StringBuffer disassembly;
      analysis.AnalyzeUcode(disassembly);
      loaded.color_targets_written = analysis.writes_color_targets() & 0xF;
    }
#endif
#if defined(__SWITCH__)
    if (NirShaders().any()) {
      loaded.code.assign(guest_code, guest_code + dword_count);
      ShaderLibrary::MicrocodeConstantRange(guest_code, dword_count, loaded.code_constant_first,
                                            loaded.code_constant_end, loaded.gap_begin, loaded.gap_end, loaded.static_skip);
    }
#endif
    if (loaded.shader && type == 0) {
      ShaderLibrary::VertexFetches(*loaded.shader, guest_code, dword_count, loaded.fetches);
      // The vertex input: one binding per fetch constant, one attribute per fetch instruction.
      const auto& fetches = loaded.fetches;
      for (uint32_t k = 0; k < fetches.size() && k < 16; ++k) {
        const ShaderLibrary::VertexFetch& f = fetches[k];
        uint32_t binding = UINT32_MAX;
        for (uint32_t b = 0; b < loaded.binding_count; ++b) {
          if (loaded.binding_constant[b] == f.fetch_constant) {
            binding = b;
          }
        }
        if (binding == UINT32_MAX) {
          binding = loaded.binding_count++;
          loaded.binding_constant[binding] = f.fetch_constant;
          loaded.binding_stride[binding] = f.stride_dwords * 4;
          // Past a vertex's start: the stride, or what attributes beyond it read.
          int64_t reach = f.stride_dwords * 4;
          for (const ShaderLibrary::VertexFetch& g : fetches) {
            if (g.fetch_constant == f.fetch_constant) {
              reach = std::max<int64_t>(reach, int64_t(std::max(g.offset_dwords, 0)) * 4 + 16);
            }
          }
          loaded.binding_reach[binding] = reach;
        }
        uint32_t decode_kind = 0;
        const VkFormat format = VertexFormat(f, decode_kind);
        loaded.attributes[k] = {uint8_t(binding), 0, uint16_t(std::max(f.offset_dwords, 0) * 4),
                                format != VK_FORMAT_UNDEFINED ? format : VK_FORMAT_R32_SFLOAT};
        loaded.fetch_codes[k] = f.dst_swizzle | (decode_kind << 12) | (uint32_t(f.is_signed) << 14) |
                                (uint32_t(!f.is_integer) << 15) | ((uint32_t(f.exp_adjust) & 0x3F) << 16);
      }
      loaded.attribute_count = uint32_t(std::min<size_t>(fetches.size(), 16));
    }
    it = loaded_shaders_.emplace(code_hash ^ (uint64_t(type) << 63), std::move(loaded)).first;
  }
  active.shader = it->second.shader;
  active.loaded = &it->second;
  active.fetches = it->second.fetches;
}


#if defined(MW12_DEKO3D)
namespace {

// Small diagnostic font. Each column stores seven pixels, top to bottom.
constexpr uint8_t kProfilerGlyphs[][5] = {
    {0x3e,0x51,0x49,0x45,0x3e}, {0,0x42,0x7f,0x40,0}, {0x42,0x61,0x51,0x49,0x46},
    {0x21,0x41,0x45,0x4b,0x31}, {0x18,0x14,0x12,0x7f,0x10}, {0x27,0x45,0x45,0x45,0x39},
    {0x3c,0x4a,0x49,0x49,0x30}, {1,0x71,9,5,3}, {0x36,0x49,0x49,0x49,0x36},
    {6,0x49,0x49,0x29,0x1e},
    {0x7e,0x11,0x11,0x11,0x7e}, {0x7f,0x49,0x49,0x49,0x36}, {0x3e,0x41,0x41,0x41,0x22},
    {0x7f,0x41,0x41,0x22,0x1c}, {0x7f,0x49,0x49,0x49,0x41}, {0x7f,9,9,9,1},
    {0x3e,0x41,0x49,0x49,0x7a}, {0x7f,8,8,8,0x7f}, {0,0x41,0x7f,0x41,0},
    {0x20,0x40,0x41,0x3f,1}, {0x7f,8,0x14,0x22,0x41}, {0x7f,0x40,0x40,0x40,0x40},
    {0x7f,2,0xc,2,0x7f}, {0x7f,4,8,0x10,0x7f}, {0x3e,0x41,0x41,0x41,0x3e},
    {0x7f,9,9,9,6}, {0x3e,0x41,0x51,0x21,0x5e}, {0x7f,9,0x19,0x29,0x46},
    {0x46,0x49,0x49,0x49,0x31}, {1,1,0x7f,1,1}, {0x3f,0x40,0x40,0x40,0x3f},
    {0x1f,0x20,0x40,0x20,0x1f}, {0x3f,0x40,0x38,0x40,0x3f}, {0x63,0x14,8,0x14,0x63},
    {7,8,0x70,8,7}, {0x61,0x51,0x49,0x45,0x43},
    {0,0x60,0x60,0,0}, {8,8,8,8,8}, {8,8,0x3e,8,8},
};
constexpr uint32_t kProfilerWidth = 544, kProfilerHeight = 234;
constexpr uint32_t kProfilerMargin = 12;
constexpr const char* kTestProfiles[] = {"CONFIG", "CONTROL", "READBACK", "VERIFY",
                                         "GEOMETRY", "TEXTURE", "PIPELINE"};
constexpr auto kTestDuration = std::chrono::seconds(25);

struct ProfilerPanel {
  PadState pad{};
  bool chord_down = false;
  bool visible = false;
  std::chrono::steady_clock::time_point next_update{};
  std::chrono::steady_clock::time_point test_deadline{};
  flight::TestProfile selected = flight::TestProfile::Config;
  flight::TestProfile candidate = flight::TestProfile::Geometry;
  unsigned test_phase = 0;
  std::array<uint32_t, kProfilerWidth * kProfilerHeight> pixels{};

  ProfilerPanel() { padInitializeDefault(&pad); }

  void Rect(unsigned x, unsigned y, unsigned width, unsigned height, uint32_t color) {
    for (unsigned row = y; row < std::min(y + height, kProfilerHeight); ++row) {
      if (x < kProfilerWidth) {
        std::fill_n(pixels.data() + row * kProfilerWidth + x, std::min(width, kProfilerWidth - x), color);
      }
    }
  }

  void Text(unsigned x, unsigned y, const char* text, uint32_t color = 0xfff0eee9) {
    for (; *text && x + 10 <= kProfilerWidth; ++text, x += 12) {
      const char c = *text;
      const int glyph = c >= '0' && c <= '9' ? c - '0' :
                        c >= 'A' && c <= 'Z' ? 10 + c - 'A' :
                        c == '.' ? 36 : c == '-' ? 37 : c == '+' ? 38 : -1;
      if (glyph < 0) continue;
      for (unsigned column = 0; column < 5; ++column) {
        for (unsigned row = 0; row < 7; ++row) {
          if (kProfilerGlyphs[glyph][column] & (1u << row)) Rect(x + column * 2, y + row * 2, 2, 2, color);
        }
      }
    }
  }

  void Refresh(const flight::OverlayStats& stats) {
    pixels.fill(0xff211912);
    Text(12, 9, "MW12 PROFILER", 0xfffdcd83);
    Text(414, 9, "L3 + R3");
    if (!stats.count) {
      Text(12, 38, "WAITING FOR FRAME DATA");
      return;
    }

    constexpr unsigned top = 36, height = 60, left = 12, stride = 4;
    constexpr float scale_ms = 80.0f, target_ms = 1000.0f / 30.0f;
    const unsigned budget_y = top + height - unsigned(target_ms * height / scale_ms);
    Rect(left, top, 384, height, 0xff332820);
    Rect(left, budget_y, 384, 1, 0xffa08b72);
    float sum = 0.0f, peak = 0.0f;
    const size_t first = (stats.next + stats.frame_ms.size() - stats.count) % stats.frame_ms.size();
    for (size_t i = 0; i < stats.count; ++i) {
      const float ms = stats.frame_ms[(first + i) % stats.frame_ms.size()];
      sum += ms;
      peak = std::max(peak, ms);
      const unsigned bar = std::clamp(unsigned(std::min(ms, scale_ms) * height / scale_ms), 1u, height);
      Rect(left + unsigned(i) * stride, top + height - bar, stride - 1, bar,
           ms > target_ms ? 0xff6474fb : 0xffa9d57f);
    }
    Text(410, 42, "80 MS");
    Text(410, 66, "33 MS");
    char line[52];
    std::snprintf(line, sizeof(line), "FRAME %4.1f MS  FPS %4.1f  PEAK %4.1f",
                  sum / stats.count, sum > 0.0f ? 1000.0f * stats.count / sum : 0.0f, peak);
    Text(12, 106, line);
    std::snprintf(line, sizeof(line), "MAIN CPU %4.1f  JOB WAIT %4.1f", stats.main_cpu, stats.job_wait);
    Text(12, 127, line);
    std::snprintf(line, sizeof(line), "RING CPU %4.1f  RECORD CPU %4.1f", stats.ring_cpu, stats.record_cpu);
    Text(12, 145, line);
    std::snprintf(line, sizeof(line), "GPU BUSY %4.1f  MIXER CPU %4.1f", stats.gpu_busy, stats.mixer_cpu);
    Text(12, 163, line);
    std::snprintf(line, sizeof(line), "FENCE %4.1f  LIMIT %4.1f  SIM %2.0f", stats.fence_wait,
                  stats.limiter, stats.sim_periods);
    Text(12, 181, line);
    Text(12, 200, "DETAIL MS LAST FRAME", 0xffa8a397);
    const auto active = flight::g_test_profile.load(std::memory_order_relaxed);
    if (test_phase) {
      const auto remaining = std::chrono::ceil<std::chrono::seconds>(
          test_deadline - std::chrono::steady_clock::now()).count();
      std::snprintf(line, sizeof(line), "A B %u-2  %s  %lld S", test_phase, kTestProfiles[int(active)],
                    static_cast<long long>(std::max<int64_t>(0, remaining)));
    } else {
      std::snprintf(line, sizeof(line), "PROFILE %s", kTestProfiles[int(active)]);
    }
    Text(12, 218, line, 0xfffdcd83);
  }

  void EndTest() {
    test_phase = 0;
    flight::SetTestProfile(selected);
    flight::DumpTestFlight();
    next_update = {};
  }

  void UpdateTest(uint64_t buttons, uint64_t pressed, std::chrono::steady_clock::time_point now) {
    if (buttons & HidNpadButton_StickL) {
      if (pressed & HidNpadButton_Left) {
        if (test_phase) {
          EndTest();
          return;
        }
        candidate = selected == flight::TestProfile::Readback || selected >= flight::TestProfile::Geometry
                        ? selected : flight::TestProfile::Geometry;
        test_phase = 1;
        test_deadline = now + kTestDuration;
        flight::SetTestProfile(flight::TestProfile::Control);
        next_update = {};
        return;
      }
      if (!test_phase && (pressed & HidNpadButton_Right)) {
        selected = flight::TestProfile((int(selected) + 1) % std::size(kTestProfiles));
        flight::SetTestProfile(selected);
        next_update = {};
      }
    }
    if (test_phase && now >= test_deadline) {
      if (test_phase == 1) {
        test_phase = 2;
        test_deadline = now + kTestDuration;
        flight::SetTestProfile(candidate);
        next_update = {};
      } else {
        EndTest();
      }
    }
  }

  void Draw(DkContext& context, const gpu::dk::Image& image) {
    padUpdate(&pad);
    constexpr uint64_t chord = HidNpadButton_StickL | HidNpadButton_StickR;
    const uint64_t buttons = padGetButtons(&pad);
    const bool down = (buttons & chord) == chord;
    if (down && !chord_down) {
      visible = !visible;
      if (!visible && test_phase) EndTest();
      flight::SetOverlayEnabled(visible);
      next_update = {};
    }
    chord_down = down;
    if (!visible || image.width < kProfilerWidth + kProfilerMargin || image.height < kProfilerHeight + kProfilerMargin)
      return;

    const auto now = std::chrono::steady_clock::now();
    UpdateTest(buttons, padGetButtonsDown(&pad), now);
    if (now >= next_update) {
      flight::OverlayStats stats;
      if (flight::ReadOverlay(stats)) {
        Refresh(stats);
        next_update = now + std::chrono::milliseconds(250);
      }
    }
    DkContext::Upload upload;
    if (!context.Allocate(sizeof(pixels), 256, upload)) return;
    std::memcpy(upload.data, pixels.data(), sizeof(pixels));
    DkImageView view;
    dkImageViewDefaults(&view, &image.image);
    const DkCopyBuf src{upload.buffer + upload.offset, kProfilerWidth * 4, kProfilerHeight};
    const DkImageRect dst{kProfilerMargin, kProfilerMargin, 0, kProfilerWidth, kProfilerHeight, 1};
    const auto cmd = context.command_buffer();
    dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0);
    dkCmdBufCopyBufferToImage(cmd, &src, &view, &dst, 0);
  }
};

}  // namespace

void Renderer::PresentDeko(gpu::ImageHandle source, uint32_t width, uint32_t height) {
  const int slot = swapchain_->Acquire(vk_);
  vk_.BeginFrame();
  gpu::Commands gpu(vk_);
  gpu.BarrierBeforeCopies();
  if (source) {
    const int32_t src[4] = {0, 0, int32_t(width), int32_t(height)};
    const int32_t dst[4] = {0, 0, int32_t(swapchain_->width()), int32_t(swapchain_->height())};
    gpu.BlitImage(source, swapchain_->image(slot), gpu::kColor, src, dst, true);
  } else {
    const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    gpu.InitializeCleared(swapchain_->image(slot), 1, 1, black);
  }
  vk_.SubmitFrame();
  swapchain_->Present(vk_, slot);
}
#endif

// --- The ring thread and the record thread --------------------------------------------------------------------

void Renderer::AttachStream(CommandStream* stream, std::function<void(uint32_t, uint32_t)> interrupt) {
  stream_ = stream;
  interrupt_ = std::move(interrupt);
  // Frame captures read guest memory and the float constants while the draw is recorded: one thread then.
  const bool capturing = !REXCVAR_GET(mw12_capture_frames).empty() || !REXCVAR_GET(mw12_capture_heavy).empty() ||
                         !REXCVAR_GET(mw12_capture_vertex_shaders).empty();
  if (REXCVAR_GET(mw12_record_thread) && !capturing) {
    queue_ = std::make_unique<PacketQueue>(4u << 20);
    back_registers_ = std::make_unique<uint32_t[]>(CommandStream::kRegisterCount);
    sent_registers_ = std::make_unique<uint32_t[]>(CommandStream::kRegisterCount);
    std::memcpy(back_registers_.get(), stream->registers(), CommandStream::kRegisterCount * 4);
    std::memcpy(sent_registers_.get(), stream->registers(), CommandStream::kRegisterCount * 4);
    register_delta_.reserve(2 * CommandStream::kRegisterCount);
    stream->TrackWritten(true);
    // The registers SetupDraw reads (directly, ComputeViewport, ComputeScissor, BeginPassFor's pass signature), and
    // the fetch constants.
    register_class_ = std::make_unique<uint8_t[]>(CommandStream::kRegisterCount);
    setup_register_changes_ = std::make_unique<uint32_t[]>(CommandStream::kRegisterCount);
    uint8_t* cls = register_class_.get();
    std::memset(cls, 0, CommandStream::kRegisterCount);
    const uint32_t setup_registers[] = {
        XE_GPU_REG_RB_MODECONTROL,         XE_GPU_REG_RB_SURFACE_INFO,        XE_GPU_REG_RB_DEPTH_INFO,
        XE_GPU_REG_RB_COLOR_MASK,          XE_GPU_REG_RB_DEPTHCONTROL,        XE_GPU_REG_RB_COLORCONTROL,
        XE_GPU_REG_PA_SC_WINDOW_OFFSET,    XE_GPU_REG_PA_CL_CLIP_CNTL,        XE_GPU_REG_PA_CL_VTE_CNTL,
        XE_GPU_REG_PA_SU_SC_MODE_CNTL,     XE_GPU_REG_PA_SU_VTX_CNTL,         XE_GPU_REG_PA_CL_VPORT_XSCALE,
        XE_GPU_REG_PA_CL_VPORT_XOFFSET,    XE_GPU_REG_PA_CL_VPORT_YSCALE,     XE_GPU_REG_PA_CL_VPORT_YOFFSET,
        XE_GPU_REG_PA_CL_VPORT_ZSCALE,     XE_GPU_REG_PA_CL_VPORT_ZOFFSET,    XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL,
        XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR, XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL, XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR,
        XE_GPU_REG_SQ_PROGRAM_CNTL,        XE_GPU_REG_SQ_CONTEXT_MISC,
    };
    for (const uint32_t index : setup_registers) {
      cls[index] |= kRegisterSetup;
    }
    // Exact dependencies of ComputeViewport and ComputeScissor. This
    // deliberately omits shader, attachment and blend state.
    constexpr uint32_t geometry_registers[] = {
        XE_GPU_REG_PA_CL_CLIP_CNTL, XE_GPU_REG_PA_CL_VTE_CNTL, XE_GPU_REG_PA_SU_SC_MODE_CNTL,
        XE_GPU_REG_PA_SU_VTX_CNTL, XE_GPU_REG_PA_SC_WINDOW_OFFSET, XE_GPU_REG_RB_SURFACE_INFO,
        XE_GPU_REG_PA_CL_VPORT_XSCALE, XE_GPU_REG_PA_CL_VPORT_XOFFSET,
        XE_GPU_REG_PA_CL_VPORT_YSCALE, XE_GPU_REG_PA_CL_VPORT_YOFFSET,
        XE_GPU_REG_PA_CL_VPORT_ZSCALE, XE_GPU_REG_PA_CL_VPORT_ZOFFSET,
        XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL, XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR,
        XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL, XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR,
    };
    for (uint32_t index : geometry_registers) cls[index] |= kRegisterGeometry;
    for (uint32_t i = 0; i < 4; ++i) {
      cls[kColorInfoRegisters[i]] |= kRegisterSetup;
      cls[kBlendControlRegisters[i]] |= kRegisterSetup;
    }
    for (uint32_t i = 0; i < 32 * 6; ++i) {
      cls[0x4800 + i] |= uint8_t(kRegisterFetch | ((i / 6) << kRegisterFetchSlotShift));
    }
    for (uint32_t i = 0; i < 6; ++i) {
      cls[0x4800 + 15 * 6 + i] |= kRegisterSetup;  // the shadow map's filter (kSpecShadowGather)
    }
  }
  setup_cache_ = std::make_unique<SetupCache>();
  REXLOG_INFO("[mw12r] draws recorded on {}", queue_ ? "a thread of their own" : "the ring thread");
  LatchFrameCvars();  // before the first draw (the record thread starts after this)
}

void Renderer::LatchFrameCvars() {
  pipelines_.LatchDrawTemplates(std::clamp(REXCVAR_GET(mw12_record_pipeline_template), 0, 2), frame_);
  const int32_t template_frame = REXCVAR_GET(mw12_record_template_frame);
  record_template_capture_ = template_frame >= 0 && frame_ >= uint64_t(template_frame) &&
                             frame_ - uint64_t(template_frame) < 8;
#if defined(MW12_SHIPPING)
  constexpr bool lean = lean_;
#else
  const bool lean = REXCVAR_GET(mw12_record_lean);
  if (lean != lean_) {
    REXLOG_INFO("[mw12r] record lean {} at frame {}", lean ? "on" : "off", frame_);
    if (!lean) {
      CloseBusySpan();  // the sampled timers take over
    }
  }
#endif
  // Latched in both modes, so a switch to lean starts from this frame's values.
  LeanCvars& c = lean_cvars_;
  c.draw_log = REXCVAR_GET(mw12_draw_log);
  c.shadow_gather = REXCVAR_GET(mw12_shadow_gather);
  c.verify_bindings = REXCVAR_GET(mw12_verify_bindings);
  c.profile_texture_mask_changes = REXCVAR_GET(mw12_profile_texture_mask_changes);
  c.texture_post_spec = REXCVAR_GET(mw12_texture_post_spec);
#if defined(__SWITCH__)  // the cvar is the Switch's only (its one other reader is Switch-only too)
  c.nir_memexport = REXCVAR_GET(mw12_nir_memexport);
#endif
  c.skip_gpu_draws = REXCVAR_GET(mw12_skip_gpu_draws);
  c.depth_clear_attachments = REXCVAR_GET(mw12_depth_clear_attachments);
  c.barrier_tracking = REXCVAR_GET(mw12_barrier_tracking);
  c.barrier_narrow = REXCVAR_GET(mw12_barrier_narrow);
  c.depth_handover = REXCVAR_GET(mw12_depth_handover);
  c.submit_draws = REXCVAR_GET(mw12_submit_draws);
  c.compact_shared = REXCVAR_GET(mw12_compact_shared);
  c.texture_payload_mode = REXCVAR_GET(mw12_shared_texture_payload);
  c.setup_cache = REXCVAR_GET(mw12_setup_cache);
  c.setup_verify = REXCVAR_GET(mw12_setup_verify);
  // The setup cache needs the register deltas (the record thread) and the latched cvars (lean).
  setup_cache_on_ = lean && c.setup_cache && register_class_ != nullptr;
#if !defined(MW12_SHIPPING)
  setup_verify_ = c.setup_verify;
#endif
  ++setup_generation_;  // the setup read this frame's cvars
  ReportSetupCache();
  if (kDrawDiagnostics && c.skip_ps != REXCVAR_GET(mw12_skip_ps)) {
    c.skip_ps = REXCVAR_GET(mw12_skip_ps);
  }
#if !defined(MW12_SHIPPING)
  lean_ = lean;
#endif
  edram_.LatchCvars(lean, c.barrier_tracking, c.barrier_narrow, c.depth_handover);
  if (textures_) {
    textures_->lean = lean;
  }
#if defined(MW12_DEKO3D)
  vk_.lean = lean;
#endif
}

void Renderer::ReportSetupCache() {
  // Every 150 frames, per frame: how draws got their setup, and the setup registers that changed most.
  SetupCache* cache = setup_cache_.get();
  if (!cache || frame_ < cache->reported_frame + 150) {
    return;
  }
  const double frames = double(frame_ - cache->reported_frame);
  cache->reported_frame = frame_;
  if (shared_.texture_payload_hits) {
    REXLOG_INFO("[mw12r] shared texture payload: {} reused, {} verified, {} mismatches",
                shared_.texture_payload_hits, shared_.texture_payload_verified, shared_.texture_payload_mismatches);
    shared_.texture_payload_hits = shared_.texture_payload_verified = shared_.texture_payload_mismatches = 0;
  }
  double per[kSetupCountCount];
  for (uint32_t i = 0; i < kSetupCountCount; ++i) {
    per[i] = double(cache->counts[i] - cache->reported[i]) / frames;
    cache->reported[i] = cache->counts[i];
  }
  if (!setup_cache_on_ && per[kSetupHit] + per[kSetupHitRestart] == 0) {
    return;
  }
  std::string top;
  if (uint32_t* changes = setup_register_changes_.get()) {
    for (uint32_t n = 0; n < 8; ++n) {
      uint32_t best = 0;
      for (uint32_t i = 1; i < CommandStream::kRegisterCount; ++i) {
        if (changes[i] > changes[best]) best = i;
      }
      if (!changes[best]) break;
      top += fmt::format(" {:04X}:{:.0f}", best, double(changes[best]) / frames);
      changes[best] = 0;
    }
    std::memset(changes, 0, CommandStream::kRegisterCount * 4);
  }
  REXLOG_INFO("[mw12r] setup cache per frame: hits {:.0f} (+{:.0f} pass begun again) | misses: registers {:.0f}, "
              "shaders {:.0f}, pass {:.0f}, other {:.0f} | excluded {:.0f} | pipeline reused {:.0f} | texture memo "
              "misses partial {:.0f}, full {:.0f} | verified {:.0f}, differed {:.0f} | setup registers changed:{}",
              per[kSetupHit], per[kSetupHitRestart], per[kSetupMissDirty], per[kSetupMissShader],
              per[kSetupMissPass], per[kSetupMissOther], per[kSetupExcluded], per[kPipelineReused],
              per[kSlotsPartial], per[kSlotsFull], per[kSetupVerified], per[kSetupVerifyBad], top);
  if (per[kDirectGeometryHit] || per[kDirectGeometryBuild]) {
    REXLOG_INFO("[direct] geometry per frame: hits {:.1f}, rebuilt {:.1f}", per[kDirectGeometryHit],
                per[kDirectGeometryBuild]);
  }
}

uint64_t Renderer::record_cpu_ns() const {
#if defined(__SWITCH__)
  return record_cpu_handle_ ? RexSwitchThreadCpuNs(record_cpu_handle_) : 0;
#else
  return 0;
#endif
}

void Renderer::StopBack() {
  if (queue_) {
    queue_->Stop();
  }
}

void Renderer::BackLoop() {
#if defined(__SWITCH__)
  // Heavy compute belongs to the guest threads' band (0x3B, the only one Horizon time-slices): at the host service
  // priority (0x2C) this thread kept the game's audio mixer off its core (audio underruns, crackling; that was with
  // the audio pinned to core 3). In that band it waits behind ~10 game threads: on the console (nir6) 27 ms of CPU
  // a frame took 57 ms, and the GPU idled waiting for its work. mw12_record_priority sets it (A/B).
  const int32_t priority = REXCVAR_GET(mw12_record_priority);
  if (!RexSwitchSetCurrentThreadPriorityOk(priority)) {
    REXLOG_WARN("[mw12r] record thread: priority {:#x} not set", priority);
  } else {
    REXLOG_INFO("[mw12r] record thread priority {:#x}", priority);
    if (priority < 0x3B) {
      record_handle_ = RexSwitchCurrentThreadHandle();
      t_running_since = &record_running_since_ns_;
      record_watchdog_ = std::thread([this, priority]() { RecordWatchdog(priority); });
    }
  }
#endif
  const auto now_ns = []() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
  };
  const auto blocking = [this]() { record_running_since_ns_.store(0, std::memory_order_relaxed); };
  const uint32_t* registers = back_registers_.get();
  uint32_t idle_spins = 0;
  bool traced_busy = false;  // frame timeline: a kRecordWork span is open
  // Above the game threads the idle spin is CPU taken from them (nir29 at 0x3A: record thread 29 -> 37 ms of CPU a
  // frame, no fps gained): it sleeps at once instead.
  const uint32_t idle_spin_limit = record_watchdog_.joinable() ? 0 : 64;
#if defined(__SWITCH__)
  LiveCoreMask live_cores;
  record_cpu_handle_ = RexSwitchCurrentThreadHandle();
  flight::g_record_handle.store(record_cpu_handle_, std::memory_order_relaxed);  // MW12 (mw12_flight)
#endif
  uint64_t flight_busy_since = 0;  // MW12 (mw12_flight): a busy span is open since (ns), while recording
  uint32_t flight_packets = 0;     // packets in it since its time was last counted
  while (!queue_->stopped()) {
#if defined(__SWITCH__)
    // Lean: polled when idle and every 256 packets (the poll reads the clock; the exchange is an atomic RMW).
    if (!lean_ || queue_->Empty() || ++packets_since_poll_ >= 256) {
      packets_since_poll_ = 0;
      live_cores.Poll("record", REXCVAR_GET(mw12_record_cores));
      if (record_set_priority_.load(std::memory_order_relaxed)) {
        if (const int32_t asked = record_set_priority_.exchange(0, std::memory_order_relaxed)) {
          RexSwitchSetCurrentThreadPriorityOk(asked);  // the watchdog had no handle to do it
        }
      }
    }
#endif
    if (!record_running_since_ns_.load(std::memory_order_relaxed)) {
      record_running_since_ns_.store(now_ns(), std::memory_order_relaxed);
    }
    uint64_t next_tail;
    if (const PacketHeader* packet = queue_->Front(next_tail)) {
      if (!flight_busy_since) {
        if (flight::g_on.load(std::memory_order_relaxed)) {
          flight_busy_since = now_ns();
          flight_packets = 0;
        }
      } else if (++flight_packets >= 256) {
        // A queue that does not empty for frames: its busy time is counted as it goes, not in one lump at the idle.
        const uint64_t now = now_ns();
        flight::g_record_busy_ns.fetch_add(now - flight_busy_since, std::memory_order_relaxed);
        flight_busy_since = flight::g_on.load(std::memory_order_relaxed) ? now : 0;
        flight_packets = 0;
      }
      if (!traced_busy && rex::trace::Active()) {
        rex::trace::detail::Record(rex::trace::kRecordWork, 'B', 0, 0);
        traced_busy = true;
      }
      if (lean_) {
        // One clock read per busy span (closed when idle, counted at each swap), none per packet.
        if (!busy_since_) {
          busy_since_ = Ticks();
        }
        NextPacketTimed();
        BackPacket(*packet, registers);
        queue_->Pop(next_tail);
      } else {
        NextPacketTimed();
        const uint64_t start = BackTicks();
        BackPacket(*packet, registers);
        queue_->Pop(next_tail);
        phase_ticks_[kPhaseBackBusy] += BackTicks() - start;
      }
      idle_spins = 0;
      continue;
    }
    // Idle. Results for guest memory are applied as the GPU finishes them; while the stream waits for the game,
    // which may be waiting for them, the GPU is waited for.
    CloseBusySpan();
    if (flight_busy_since) {
      flight::g_record_busy_ns.fetch_add(now_ns() - flight_busy_since, std::memory_order_relaxed);
      flight_busy_since = 0;
    }
    if (traced_busy) {
      rex::trace::detail::Record(rex::trace::kRecordWork, 'E', 0, 0);
      traced_busy = false;
    }
    const bool pending = HasPending() || HasAsyncPending();
    results_.Watch(pending, poll_pending_);
    if (pending && poll_pending_) {
      blocking();
      rex::trace::Span wait(rex::trace::kGpuWait, 1);
      if (!WaitForPending(200'000)) {
        queue_->Wait(std::chrono::microseconds(100));  // waiting for the readback thread
      }
      continue;
    }
    if (pending) {
      ApplyCompleted();
    }
    // A short spin (no system call: sleeping and waking are one each on the console), then sleep.
    if (++idle_spins < idle_spin_limit) {
      for (uint32_t i = 0; i < 64 && queue_->Empty(); ++i) {
        CpuRelax();
      }
      continue;
    }
    blocking();
    rex::trace::Span idle(rex::trace::kRecordIdle);
    queue_->Wait(std::chrono::microseconds(pending ? 1000 : 4000));
  }
}

#if defined(__SWITCH__)
void Renderer::RecordWatchdog(int32_t priority) {
  RexSwitchSetCurrentThreadPriorityOk(0x2C);  // above the record thread, so it runs while that one spins
  const auto set = [this](int32_t to) {
    if (!RexSwitchSetThreadPriority(record_handle_, to)) {
      record_set_priority_.store(to, std::memory_order_relaxed);  // the record thread does it itself
    }
  };
  uint64_t lowered_at = 0;
  uint32_t lowerings = 0;
  struct {
    uint64_t wall, cpu;
  } cpu_window[5] = {};  // the record thread's CPU time, the last 5 samples (50 ms apart)
  uint32_t window_at = 0;
  while (!watchdog_stop_.load(std::memory_order_relaxed)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const uint64_t now = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
    if (lowered_at) {
      // Back up after 3 s: a long pipeline build while loading is not a spin, and a real spin is caught again.
      if (now - lowered_at > 3'000'000'000ull) {
        lowered_at = 0;
        set(priority);
      }
      continue;
    }
    // A spin uses the whole window's CPU. A thread that is behind (the queue never empties) also never reaches its
    // idle wait, but waits for the GPU inside its packets: lowered for that, it fell further behind and was
    // lowered again (console 2026-11-02: at 0x3B for whole benches, 24 fps instead of 26).
    const uint64_t cpu = RexSwitchThreadCpuNs(record_handle_);
    cpu_window[window_at % 5] = {now, cpu};
    ++window_at;
    const auto& oldest = cpu_window[window_at % 5];
    const bool spinning = !cpu ||  // no CPU time from the kernel: as before
                          (oldest.wall && (cpu - oldest.cpu) * 100 >= (now - oldest.wall) * 95);
    const uint64_t since = record_running_since_ns_.load(std::memory_order_relaxed);
    if (since && now > since && now - since > 250'000'000ull && spinning) {
      set(0x3B);
      lowered_at = now;
      if (++lowerings <= 20) {
        REXLOG_WARN("[mw12r] record thread ran {:.0f} ms without blocking above the game threads: 0x3B for 3 s "
                    "({} so far)",
                    double(now - since) / 1e6, lowerings);
      }
    }
  }
}
#else
void Renderer::RecordWatchdog(int32_t) {}
#endif

REXCVAR_DEFINE_BOOL(mw12_direct_inline_registers, false, "MW12",
                   "Combine direct draw and register delta into one record (with direct register queue)");
REXCVAR_DEFINE_BOOL(mw12_direct_register_queue, false, "MW12",
                   "Write register deltas for direct draws into the record queue without staging");

void Renderer::Send(PacketHeader& packet, bool registers, bool wake) {
  if (!queue_) {
    // One thread: recorded at once, with the stream's registers.
    ++front_seq_;
    if (packet.type == kPacketDraw) {
      inputs_.Stamp(front_seq_);
    }
    NextPacketTimed();
    BackPacket(packet, stream_->registers());
    return;
  }
  if (registers) {
    const bool direct = packet.type == kPacketDraw &&
                        reinterpret_cast<const DrawPacket&>(packet).draw.direct_indexed;
    const bool fuse = direct && (REXCVAR_GET(mw12_direct_fuse_queue) ||
                                 (REXCVAR_GET(mw12_direct_register_queue) &&
                                  REXCVAR_GET(mw12_direct_inline_registers)));
    if (SendRegisters(fuse ? &packet : nullptr, wake, direct)) return;
  }
  const uint64_t start = Ticks();
  void* at = queue_->Begin(packet.bytes);
  front_ticks_[kPhaseFrontWait] += Ticks() - start;
  if (!at) {
    return;  // stopping
  }
  std::memcpy(at, &packet, packet.bytes);
  ++front_seq_;
  if (packet.type == kPacketDraw) {
    inputs_.Stamp(front_seq_);
  }
  queue_->End(packet.bytes, wake);
}

bool Renderer::SendRegisters(const PacketHeader* following, bool wake, bool direct) {
  if (!stream_->WrittenCount()) return false;
  const uint64_t start = Ticks();
  uint32_t* sent = sent_registers_.get();
  const uint32_t written = stream_->WrittenCount();
  const uint32_t tail_bytes = following ? following->bytes : 0;
  const bool inline_registers = following && REXCVAR_GET(mw12_direct_inline_registers);
  const uint32_t pair_offset = inline_registers ? tail_bytes : 16;
  auto* out = direct && written && written <= 8192 && REXCVAR_GET(mw12_direct_register_queue)
                  ? static_cast<uint32_t*>(queue_->Begin(16 + written * 8 + tail_bytes, false))
                  : nullptr;
  if (out) {
    uint32_t* pairs = out + pair_offset / 4;
    uint32_t count = 0;
    stream_->TakeWritten([&](uint32_t index, uint32_t value) {
      if (sent[index] != value) {
        sent[index] = value;
        pairs[count * 2] = index;
        pairs[count * 2 + 1] = value;
        ++count;
      }
    });
    if (count) {
      direct_queue_register_words_ += count * 2;
      if (inline_registers) {
        ++direct_inline_register_packets_;
        const uint32_t bytes = pair_offset + count * 8;
        std::memcpy(out, following, tail_bytes);
        out[0] = kPacketDrawWithRegisters;
        out[1] = bytes;
        ++front_seq_;
        inputs_.Stamp(front_seq_);
        queue_->End(bytes, wake);
        front_ticks_[kPhaseRegisters] += Ticks() - start;
        return true;
      }
      const uint32_t bytes = 16 + count * 8;
      out[0] = kPacketRegisters;
      out[1] = bytes;
      out[2] = count;
      out[3] = 0;
      ++front_seq_;
      if (following) {
        std::memcpy(out + bytes / 4, following, tail_bytes);
        ++front_seq_;
        inputs_.Stamp(front_seq_);
      }
      queue_->End(bytes + tail_bytes, following && wake);
    }
    front_ticks_[kPhaseRegisters] += Ticks() - start;
    return count && following;
  }
  register_delta_.clear();
  stream_->TakeWritten([&](uint32_t index, uint32_t value) {
    if (sent[index] != value) {
      sent[index] = value;
      register_delta_.push_back(index);
      register_delta_.push_back(value);
    }
  });
  for (size_t at = 0; at < register_delta_.size();) {
    const uint32_t count = uint32_t(std::min<size_t>((register_delta_.size() - at) / 2, 8192));
    const uint32_t bytes = uint32_t(sizeof(PacketHeader)) + 8 + count * 8;
    const bool append = following && at + size_t(count) * 2 == register_delta_.size();
    const uint32_t publication_bytes = bytes + (append ? following->bytes : 0);
    auto* out = static_cast<uint8_t*>(queue_->Begin(publication_bytes));
    if (!out) {
      return following != nullptr;
    }
    const PacketHeader header{kPacketRegisters, bytes};
    const uint32_t counts[2] = {count, 0};
    std::memcpy(out, &header, sizeof(header));
    std::memcpy(out + 8, counts, 8);
    std::memcpy(out + 16, register_delta_.data() + at, size_t(count) * 8);
    ++front_seq_;
    if (append) {
      // Preserve both inner headers and sequence numbers: the consumer still
      // sees the same two records, with one producer-side publication.
      std::memcpy(out + bytes, following, following->bytes);
      ++front_seq_;
      inputs_.Stamp(front_seq_);
    }
    queue_->End(publication_bytes, append && wake);
    if (append) {
      front_ticks_[kPhaseRegisters] += Ticks() - start;
      return true;
    }
    at += size_t(count) * 2;
  }
  front_ticks_[kPhaseRegisters] += Ticks() - start;
  return false;
}

void Renderer::SendConstants(const uint32_t* registers) {
  if (!queue_) {
    return;  // the record code reads the stream's registers
  }
  SendRegisters();
  const uint32_t bytes = uint32_t(sizeof(PacketHeader)) + 0x900 * 4;
  auto* out = static_cast<uint8_t*>(queue_->Begin(bytes));
  if (!out) {
    return;
  }
  const PacketHeader header{kPacketConstants, bytes};
  std::memcpy(out, &header, sizeof(header));
  std::memcpy(out + 8, registers + 0x4000, 0x900 * 4);
  // The record thread's copy now holds these values: later writes are compared against them.
  std::memcpy(sent_registers_.get() + 0x4000, registers + 0x4000, 0x900 * 4);
  ++front_seq_;
  queue_->End(bytes, false);
}

void Renderer::FrontWaitDone(uint64_t seq) {
  if (vk_.CompletedTag() >= seq) {
    return;
  }
  const uint64_t start = Ticks();
  ++front_stats_.front_block_waits;
  if (!queue_) {
    Flush(true);
  } else {
    // What the GPU needs may still sit in a command buffer being recorded.
    ValuePacket packet{{kPacketIdle, sizeof(ValuePacket)}, 0, 0};
    Send(packet.header, false, true);
    while (vk_.CompletedTag() < seq && !queue_->stopped()) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  front_ticks_[kPhaseFrontWait] += Ticks() - start;
}

void Renderer::FrontSync() { FrontSyncImpl(false); }

void Renderer::FrontSyncImpl(bool light) {
  const uint64_t start = Ticks();
  ++front_stats_.front_syncs;
  if (!queue_) {
    Flush(true);
  } else {
    const uint64_t id = ++sync_sent_;
    ValuePacket packet{{light ? kPacketLightSync : kPacketSync, sizeof(ValuePacket)}, uint32_t(id), uint32_t(id >> 32)};
    Send(packet.header, false, true);
    while (sync_done_.load(std::memory_order_acquire) < id && !queue_->stopped()) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  gpu_writes_.clear();
  front_ticks_[kPhaseFrontWait] += Ticks() - start;
}

bool Renderer::NothingQueuedForGuest() {
  if (applied_seq_.load(std::memory_order_acquire) < deferred_seq_) {
    return false;
  }
  return !GpuWritesOverlap(0, UINT32_MAX);
}

void Renderer::EndPassForUploads() {
  edram_.EndPass(kEndUpload);
}

void Renderer::ForgetCopies() {
  inputs_.Forget();
  draws_since_forget_ = 0;
}

bool Renderer::VerifyInput(bool constants, bool differs) {
  return VerifyNote(constants ? kVerifyConstants : kVerifyKeptData, differs);
}

bool Renderer::GpuWritesOverlap(uint32_t begin, uint32_t length) {
  if (gpu_writes_.empty()) {
    return false;
  }
  const uint64_t applied = applied_seq_.load(std::memory_order_acquire);
  std::erase_if(gpu_writes_, [applied](const GpuWrite& write) { return write.seq <= applied; });
  const uint64_t end = uint64_t(begin) + length;
  for (const GpuWrite& write : gpu_writes_) {
    if (write.begin < end && begin < write.end) {
      return true;
    }
  }
  return false;
}

REXCVAR_DEFINE_BOOL(mw12_direct_batch_queue, false, "MW12",
                   "Publish prepared records together at the end of each direct run");
REXCVAR_DEFINE_INT32(mw12_direct_batch_queue_min_backlog, 0, "MW12",
                     "Visible queue bytes required before batching a direct run (0: always batch)");

void Renderer::OnDirectRun(bool begin) {
  if (!queue_) return;
  if (begin) {
    if (REXCVAR_GET(mw12_direct_batch_queue)) {
      queue_->BeginBatch(uint32_t(std::max(0, REXCVAR_GET(mw12_direct_batch_queue_min_backlog))));
    }
  } else {
    queue_->EndBatch();
  }
}

void Renderer::OnDraw(const uint32_t* registers, const CommandStream::Draw& draw) {
  const Regs regs(registers);
  const uint64_t start = Ticks();
  const auto report_skipped = [&](uint32_t reason) {
    if (!queue_ && (capture_log_ || REXCVAR_GET(mw12_draw_log))) {
      // The draw log and frame captures list the draws left out too (one thread).
      vertex_shader_ = front_vs_;
      pixel_shader_ = front_ps_;
      if (REXCVAR_GET(mw12_draw_log)) {
        RecordDraw(regs, draw, reason);
      }
      if (capture_log_) {
        CaptureDraw(regs, draw, kDrawReasonNames[std::min<uint32_t>(reason, kDrawReasonCount - 1)]);
      }
    }
  };
  bool merged_first_tile = false;
  if (draw.tile >= 0) {
    const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
    const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
    const uint32_t pitch = std::max<uint32_t>(surface.surface_pitch, 1);
    const uint32_t sample_pitch = pitch * (surface.msaa_samples == xenos::MsaaSamples::k4X ? 2 : 1);
    if (window.window_x_offset < 0 && window.window_y_offset == 0) {
      tiles_seen_pitch_ = sample_pitch;
      tiles_seen_count_ = std::max(tiles_seen_count_, uint32_t(-window.window_x_offset) / pitch + 1);
    }
    // In merged tiling the first tile handles the draws for all tiles.
    const bool merging = tiles_merge_pitch_ != 0 && tiles_merge_count_ > 1;
    if (merging && draw.tile > 0) {
      ++front_stats_.skipped_tile;
      front_ticks_[kPhasePrepare] += Ticks() - start;
      report_skipped(kDrawSkipTile);
      return;
    }
    merged_first_tile = merging && sample_pitch == tiles_merge_pitch_ && window.window_x_offset == 0 &&
                        window.window_y_offset == 0;
  }
  DrawPacket packet;
  const uint32_t reason = PrepareDraw(regs, draw, packet, merged_first_tile);
  front_ticks_[kPhasePrepare] += Ticks() - start;
  if (reason != kDrawn && reason != kDrawResolve) {
    report_skipped(reason);
    return;
  }
  // Ceiling test (diagnostic, live): a normal draw is prepared on the ring, then dropped - no record, no GPU work.
  if (reason == kDrawn && REXCVAR_GET(mw12_skip_after_prepare) && !packet.memexport_window[1]) {
    return;
  }
  packet.header = {kPacketDraw, (packet.UsedBytes() + 7) & ~7u};  // the bindings used only
  if (packet.memexport_window[1] || (reason == kDrawn && (front_vs_.shader->memexport ||
                                                          (front_ps_.shader && front_ps_.shader->memexport)))) {
    SendConstants(registers);  // memory export draws (a few a frame) read them in diagnostics
  }
  // The tile culling pass reads 64 float4 light spheres from a rotating CPU
  // buffer. Preserve the version belonging to these draw constants before
  // the producer can recycle it while the record thread is behind.
  if (reason == kDrawn && packet.ps.shader &&
      packet.ps.shader->resource_id == 0x01010008C8348B4Aull) {
    xenos::xe_gpu_texture_fetch_t f;
    std::memcpy(&f, regs.FetchConstant(2 * 6), sizeof(f));
    if (uint32_t(f.type) == 2 && uint32_t(f.format) == 38 &&
        f.dimension == xenos::DataDimension::k2DOrStacked && !f.tiled && !f.stacked &&
        f.size_2d.width == 63 && !f.size_2d.height && !f.packed_mips &&
        f.base_address && f.base_address < 0x20000) {
      LightTablePacket table;
      table.header = {kPacketLightTable, sizeof(table)};
      table.base = uint32_t(f.base_address) << 12;
      table.reserved = 0;
      std::memcpy(table.bytes, memory_->TranslatePhysical(table.base), sizeof(table.bytes));
      Send(table.header, false, false);
    }
  }
  Send(packet.header, true, false);
  if (reason == kDrawResolve &&
      (REXCVAR_GET(mw12_resolve_write_sync) || !REXCVAR_GET(mw12_resolve_readback_sync).empty())) {
    // Diagnostics: a resolve the game reads back lands in guest memory once the GPU is done with it; vertices and
    // indices fetched from there before that would be the previous frame's (mw12_resolve_write_sync).
    const uint32_t pitch = regs[XE_GPU_REG_RB_COPY_DEST_PITCH];
    const uint32_t width = std::max<uint32_t>(pitch & 0x3FFF, 1), height = std::max<uint32_t>((pitch >> 16) & 0x3FFF, 1);
    const uint32_t base = regs[XE_GPU_REG_RB_COPY_DEST_BASE] & 0x1FFFFFFF;
    const uint64_t bytes = uint64_t((width + 31) & ~31u) * ((height + 31) & ~31u) * 16;  // up to 128-bit texels
    if (REXCVAR_GET(mw12_resolve_write_sync)) {
      gpu_writes_.push_back({front_seq_, base, uint32_t(std::min<uint64_t>(uint64_t(base) + bytes, 0x20000000))});
    }
    // Diagnostics (mw12_resolve_readback_sync): the stream waits until the resolve is in guest memory, as the
    // reference renderer's synchronous readback does.
    const std::string& sync = REXCVAR_GET(mw12_resolve_readback_sync);
    const int32_t limit = REXCVAR_GET(mw12_resolve_readback_texels);
    // Pitch can include padding (32x880 for a 16x880 tile table). The actual
    // readback limit is applied to the copy rectangle in EdramTargets.
    // Always honor explicit fences even when the padded extent exceeds it.
    if (!sync.empty() && (sync == "all"
        ? (limit < 0 || uint64_t(width) * height <= uint64_t(limit))
        : sync.find(fmt::format("{:08X}", base)) != std::string::npos)) {
      FrontSync();
    }
  }
  if (packet.memexport_window[1]) {
    gpu_writes_.push_back({front_seq_, packet.memexport_window[0] & 0x1FFFFFFF,
                           (packet.memexport_window[0] & 0x1FFFFFFF) + packet.memexport_window[1]});
    // Diagnostics (mw12_memexport_callback_sync): the next D3D callback after a memory export only once the export
    // is in guest memory. The hardware does not wait like that, and on the console it drained the GPU at a
    // callback every frame (nir7: 9-11 fps); kept to test whether a hang depends on it.
    if (REXCVAR_GET(mw12_memexport_callback_sync)) {
      sync_requested_ = true;
    }
    // The stream goes on only once the export is in guest memory (mw12_memexport_sync), as the reference renderer's
    // synchronous memexport readback: MW12's CPU builds the lighting tile lists from the tile data a pixel shader
    // exports, and it read the previous frame's now and then (the ring's progress taken for the GPU's).
    const std::string& windows = REXCVAR_GET(mw12_memexport_sync_windows);
    if (REXCVAR_GET(mw12_memexport_sync) == 1 &&
        (windows.empty() ||
         windows.find(fmt::format("{:08X}", packet.memexport_window[0] & 0x1FFFFFFF)) != std::string::npos)) {
      FrontSyncImpl((packet.memexport_window[0] & 0x1FFFFFFF) == 0x1E8EC000u &&
                    REXCVAR_GET(mw12_light_fence));
    }
    export_seq_ = front_seq_;
  }
}

Renderer* Renderer::hook_owner_ = nullptr;

void Renderer::OnWordCopy(const uint32_t* registers, const CommandStream::Draw& draw) {
  if (!queue_) {
    WordCopyPacket packet{{kPacketWordCopy, uint32_t(sizeof(WordCopyPacket))}, draw};
    Send(packet.header, true, true);
    return;
  }
  // Executed now: it kicks the game's render jobs, which the stream then waits for (through the record thread it
  // waited for every draw before it to be recorded). What it reads or writes may come from a memory export still
  // in flight: then that is waited for first.
  uint32_t source = 0, source_length = 0, dest = 0, dest_length = 0;
  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  const uint32_t index_bytes = initiator.num_indices * (initiator.index_size == xenos::IndexFormat::kInt32 ? 4 : 2);
  const bool ranges = MemexportWordCopyRanges(registers, source, source_length, dest, dest_length);
  if ((!ranges && !gpu_writes_.empty()) || (ranges && (GpuWritesOverlap(source, source_length) ||
                                                       GpuWritesOverlap(dest, dest_length))) ||
      (draw.index_base && GpuWritesOverlap(draw.index_base & 0x1FFFFFFF, index_bytes))) {
    ++front_stats_.idle_reasons[0];
    FrontSync();
  }
  WordCopy(registers, draw);
}

void Renderer::WordCopy(const uint32_t* registers, const CommandStream::Draw& draw) {
  const uint32_t words = ExecuteMemexportWordCopy(memory_, registers, draw);
  memexport_words_ += words;
  // Written through the physical view, which the write watches do not see: textures there (the game moves streamed
  // texture data with these copies) must reload, or they kept what they read before, often zeros: opaque black
  // squares where distant trees and buildings were.
  uint32_t source = 0, source_length = 0, dest = 0, dest_length = 0;
  if (words && textures_ && MemexportWordCopyRanges(registers, source, source_length, dest, dest_length)) {
    textures_->NotifyWritten(dest, dest_length);
  }
}

void Renderer::OnSwap(rex::ui::Presenter* presenter, uint32_t frontbuffer, uint32_t width, uint32_t height) {
  if (REXCVAR_GET(mw12_swap_sync)) {
    FrontSync();  // diagnostics: the stream at most a frame ahead of the GPU, its results in guest memory
  }
  // The ring thread's frame: predicated tiling and the reflection probe's faces of the next one.
  ++front_frame_;
  if (queue_ && front_frame_ % 150 == 0) {
    if (const uint64_t saved = queue_->TakeSavedPublications()) {
      REXLOG_INFO("[direct] batched queue saved {} publications", saved);
    }
    if (direct_queue_register_words_) {
      REXLOG_INFO("[direct] serialized {} register delta words in place", direct_queue_register_words_);
      direct_queue_register_words_ = 0;
    }
    if (direct_inline_register_packets_) {
      REXLOG_INFO("[direct] combined {} draw and register packets", direct_inline_register_packets_);
      direct_inline_register_packets_ = 0;
    }
  }
  inputs_.SetFrame(front_frame_);
  ForgetCopies();
  if (textures_) {
    textures_->PollHotPages(uint32_t(front_frame_), REXCVAR_GET(mw12_hot_pages));
  }
  tiles_merge_pitch_ = REXCVAR_GET(mw12_merge_tiles) && tiles_seen_count_ > 1 ? tiles_seen_pitch_ : 0;
  tiles_merge_count_ = std::max(tiles_seen_count_, 1u);
  tiles_seen_pitch_ = tiles_seen_count_ = 0;
  probe_position_ = 0;
  probe_after_base_ = false;
  shadow_cascade_ = 0;
  const uint64_t swaps = timeline_ring_count_.load(std::memory_order_relaxed);
  timeline_ring_[swaps % kTimelineSlots].store(Ticks(), std::memory_order_relaxed);
  timeline_ring_count_.store(swaps + 1, std::memory_order_release);
  SwapPacket packet{{kPacketSwap, uint32_t(sizeof(SwapPacket))}, presenter, frontbuffer, width, height, 0};
  Send(packet.header, true, true);
}

void Renderer::OnScratchWrite(uint32_t address_and_endian, uint32_t value) {
  // D3D's callback flags (scratch registers mirrored to memory): on the hardware the command processor writes them
  // when it reaches them; only a callback the stream made wait for GPU results (sync_requested_) has to come after
  // the GPU work before it. A write still queued to the same address keeps the order.
  const uint32_t address = address_and_endian & ~3u;
  uint32_t queued = 0;
  // mw12_memexport_sync 2: a flag after a memory export still in flight is written once the export is in memory (the
  // game reads its lighting tile data after such a fence; written at once, it read the previous frame's).
  const bool export_pending = REXCVAR_GET(mw12_memexport_sync) == 2 &&
                              applied_seq_.load(std::memory_order_acquire) < export_seq_;
  if (queue_ && REXCVAR_GET(mw12_cp_callbacks) && !sync_requested_ && !export_pending &&
      !PendingGuestWord(address, &queued, false)) {
    const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
    std::memcpy(memory_->TranslatePhysical(address), &stored, 4);
    ++front_stats_.cp_callbacks;
    last_scratch_deferred_ = false;
    return;
  }
  OnGuestWrite(address_and_endian, value, false);
  last_scratch_deferred_ = !(queue_ && NothingQueuedForGuest());
  front_stats_.cp_deferred += last_scratch_deferred_ ? 1 : 0;
}

void Renderer::OnInterrupt(uint32_t source, uint32_t cpu) {
  // With its flag written at once (mw12_cp_callbacks), the callback runs now too, as the hardware would.
  if (queue_ && (NothingQueuedForGuest() ||
                 (REXCVAR_GET(mw12_cp_callbacks) && !sync_requested_ && !last_scratch_deferred_))) {
    if (interrupt_) {
      interrupt_(source, cpu);
    }
    return;
  }
  if (TracedAddress()) {
    REXLOG_INFO("[trace] interrupt deferred: applied {} < deferred {}: {}, gpu writes {}, queued writes {}",
                applied_seq_.load(std::memory_order_acquire), deferred_seq_,
                applied_seq_.load(std::memory_order_acquire) < deferred_seq_, gpu_writes_.size(),
                queued_writes_.size());
  }
  ValuePacket packet{{kPacketInterrupt, uint32_t(sizeof(ValuePacket))}, source, cpu};
  Send(packet.header, false, true);
  deferred_seq_ = front_seq_;
  sync_requested_ = false;  // this callback comes after the GPU work it waited for; the next ones need not
}

void Renderer::OnGuestWrite(uint32_t address_and_endian, uint32_t value, bool allow_early) {
  if (Traced(address_and_endian & ~3u, 4)) {
    REXLOG_INFO("[trace] stream write {:08X} = {:08X} ({})", address_and_endian, value,
                queue_ && NothingQueuedForGuest() ? "at once" : "deferred");
  }
  // Early writes (mw12_early_writes): the stream's writes (fences, memory writes) land when the ring reaches them,
  // as the SDK's emulation does, instead of after the GPU work before them; a write still queued to the same address
  // keeps the order. Vertex data and constants are copied when the ring reads them, so a fence that lets the game
  // reuse its buffers early is safe for them; data the GPU writes back (readbacks, memory export) may then be a
  // frame old when the game reads it.
  uint32_t queued = 0;
  if (allow_early && queue_ && early_writes_.load(std::memory_order_relaxed) &&
      !PendingGuestWord(address_and_endian & ~3u, &queued, false)) {
    const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
    std::memcpy(memory_->TranslatePhysical(address_and_endian & ~3u), &stored, 4);
    ++front_stats_.early_writes;
    return;
  }
  if (queue_ && NothingQueuedForGuest()) {
    const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
    std::memcpy(memory_->TranslatePhysical(address_and_endian & ~3u), &stored, 4);
    return;
  }
  ValuePacket packet{{kPacketGuestWrite, uint32_t(sizeof(ValuePacket))}, address_and_endian, value};
  Send(packet.header, false, true);
  deferred_seq_ = front_seq_;
  if (REXCVAR_GET(mw12_wait_pending_writes)) {
    const uint32_t address = address_and_endian & ~3u;
    const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
    for (QueuedWrite& queued : queued_writes_) {
      if (queued.address == address) {
        queued.stored = stored;
        queued.seq = front_seq_;
        return;
      }
    }
    queued_writes_.push_back({address, stored, front_seq_});
  }
}

bool Renderer::PendingGuestWord(uint32_t address, uint32_t* stored, bool wait) {
  if (queued_writes_.empty()) {
    return false;
  }
  // The ones the record thread has applied are in guest memory now.
  const uint64_t applied = applied_seq_.load(std::memory_order_acquire);
  queued_writes_.erase(std::remove_if(queued_writes_.begin(), queued_writes_.end(),
                                      [applied](const QueuedWrite& queued) { return queued.seq <= applied; }),
                       queued_writes_.end());
  for (const QueuedWrite& queued : queued_writes_) {
    if (queued.address == address) {
      *stored = queued.stored;
      // A WAIT_REG_MEM decided by a value the GPU work has yet to write: what follows waits for that work.
      sync_requested_ |= wait;
      return true;
    }
  }
  return false;
}

void Renderer::OnStreamIdle(bool only_if_pending, bool poll) {
  ForgetCopies();
  ValuePacket packet{{kPacketIdle, uint32_t(sizeof(ValuePacket))}, uint32_t(only_if_pending) | (uint32_t(poll) << 1),
                     0};
  Send(packet.header, false, true);
}

REXCVAR_DEFINE_BOOL(mw12_direct_group_fetch_slots, false, "MW12",
                   "Apply complete fetch slots together in inline direct draw packets");

template <bool GroupFetch>
void Renderer::ApplyRegisterDeltas(const uint32_t* pairs, uint32_t count) {
  uint32_t* file = back_registers_.get();
  const uint8_t* cls = register_class_.get();
  uint32_t* changes = setup_register_changes_.get();
  // Only changed values come (SendRegisters): what changed is marked for the setup cache and the texture memo.
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t index = pairs[2 * i];
    const uint8_t c = cls[index];
    if constexpr (GroupFetch) {
      if ((c & 7) == kRegisterFetch && count - i >= 6) {
        const uint32_t slot = c >> kRegisterFetchSlotShift;
        const uint32_t* run = pairs + 2 * i;
        if (index == 0x4800 + slot * 6 && run[2] == index + 1 && run[4] == index + 2 &&
            run[6] == index + 3 && run[8] == index + 4 && run[10] == index + 5) {
          for (uint32_t word = 0; word < 6; ++word) file[index + word] = run[2 * word + 1];
          fetch_dirty_ |= 1u << slot;
          i += 5;
          continue;
        }
      }
    }
    file[index] = pairs[2 * i + 1];
    if (c) {
      if (c & kRegisterSetup) {
        setup_dirty_ = true;
        ++changes[index];
      }
      if (c & kRegisterFetch) {
        fetch_dirty_ |= 1u << (c >> kRegisterFetchSlotShift);
      }
      if (c & kRegisterGeometry) setup_cache_->geometry_valid = false;
    }
  }
}

void Renderer::BackPacket(const PacketHeader& packet, const uint32_t* registers) {
  ++back_seq_;
  vk_.SetTag(back_seq_ - 1);  // a submission in the middle of this record: its work is not all in it
  const Regs regs(registers);
  switch (packet.type) {
    case kPacketRegisters: {
      const auto* words = reinterpret_cast<const uint32_t*>(&packet + 1);
      const uint32_t count = words[0];
      ApplyRegisterDeltas(words + 2, count);
      break;
    }
    case kPacketLightTable: {
      const auto& table = reinterpret_cast<const LightTablePacket&>(packet);
      textures_->SetLightTable(table.base, table.bytes);
      fetch_dirty_ |= 1u << 2;
      setup_dirty_ = true;
      break;
    }
    case kPacketConstants:
      std::memcpy(back_registers_.get() + 0x4000, &packet + 1, 0x900 * 4);
      setup_dirty_ = true;  // the fetch constants are in the block
      fetch_dirty_ = ~0u;
      break;
    case kPacketDrawWithRegisters: {
      const auto& draw = reinterpret_cast<const DrawPacket&>(packet);
      const uint32_t draw_bytes = (draw.UsedBytes() + 7) & ~7u;
      const auto* pairs = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(&packet) + draw_bytes);
      const uint32_t count = (packet.bytes - draw_bytes) / 8;
      if (REXCVAR_GET(mw12_direct_group_fetch_slots)) {
        ApplyRegisterDeltas<true>(pairs, count);
      } else {
        ApplyRegisterDeltas(pairs, count);
      }
      [[fallthrough]];
    }
    case kPacketDraw:
      poll_pending_ = false;
      BackDrawPacket(regs, reinterpret_cast<const DrawPacket&>(packet));
      break;
    case kPacketWordCopy:
      poll_pending_ = false;
      BackWordCopy(regs, reinterpret_cast<const WordCopyPacket&>(packet).draw);
      break;
    case kPacketSwap: {
      const auto& swap = reinterpret_cast<const SwapPacket&>(packet);
      BackSwap(swap.presenter, swap.frontbuffer, swap.width, swap.height);
      break;
    }
    case kPacketInterrupt: {
      // The game's callback may look at results of the work before the interrupt.
      const auto& value = reinterpret_cast<const ValuePacket&>(packet);
      if (HasPending()) {
        ++stats_.idle_reasons[1];
        Flush(true);
      }
      if (interrupt_) {
        interrupt_(value.a, value.b);
      }
      break;
    }
    case kPacketGuestWrite: {
      // Applied once the GPU work recorded before it has written its results to guest memory.
      const auto& value = reinterpret_cast<const ValuePacket&>(packet);
      if (!DeferGuestWrite(value.a, value.b)) {
        const uint32_t stored = xenos::GpuSwap(value.b, xenos::Endian(value.a & 3));
        std::memcpy(memory_->TranslatePhysical(value.a & ~3u), &stored, 4);
      }
      break;
    }
    case kPacketIdle: {
      // The stream waits for the game's CPU or the ring is drained: the GPU starts on what was recorded. Results
      // the game may wait for (or a fence behind them) must not sit in an unsubmitted command buffer.
      const auto& value = reinterpret_cast<const ValuePacket&>(packet);
      const bool only_if_pending = value.a & 1, poll = (value.a & 2) != 0;
      if (poll) {
        stats_.idle_reasons[2] += HasPending();
      }
      if (!only_if_pending || HasPending() || HasAsyncPending()) {
        Flush(false);
      }
      poll_pending_ = poll;
      break;
    }
    case kPacketLightSync:
    case kPacketSync: {
      const auto& value = reinterpret_cast<const ValuePacket&>(packet);
      if (packet.type == kPacketLightSync) {
        // Keep the guest blocked until all preceding writes are visible.
        Flush(false);
        const auto submission = vk_.submitted_frames();
        if (submission && !vk_.WaitSubmission(submission, 30'000'000)) {
          Flush(true);
        } else {
          ApplyCompleted();
          if (!HasAsyncPending() && results_.first_open() <= submission) {
            results_.WaitReadbacks(submission);
            ApplyCompleted();
          }
          if (HasPending() || HasAsyncPending()) Flush(true);
        }
      } else {
        Flush(true);
      }
      sync_done_.store(uint64_t(value.a) | (uint64_t(value.b) << 32), std::memory_order_release);
      break;
    }
    default:
      break;
  }
  if (results_.ordered_empty()) {
    applied_seq_.store(back_seq_, std::memory_order_release);
  }
  vk_.SetTag(back_seq_);
}

void Renderer::BackWordCopy(const Regs& regs, const CommandStream::Draw& draw) {
  // What it copies may come from GPU work still in flight (memory export). It reads its source buffer (and indices)
  // and writes the export stream: only results on their way to those (a memory export, a fence) are waited for.
  // Waiting for the whole GPU every frame cost 14 ms on the console.
  if (HasPending()) {
    uint32_t source = 0, source_length = 0, dest = 0, dest_length = 0;
    reg::VGT_DRAW_INITIATOR initiator;
    initiator.value = draw.initiator;
    const uint32_t index_bytes = initiator.num_indices * (initiator.index_size == xenos::IndexFormat::kInt32 ? 4 : 2);
    if (!MemexportWordCopyRanges(regs.raw(), source, source_length, dest, dest_length) ||
        PendingWrites(source, source_length) || PendingWrites(dest, dest_length) ||
        (draw.index_base && PendingWrites(draw.index_base & 0x1FFFFFFF, index_bytes))) {
      ++stats_.idle_reasons[0];
      Flush(true);
    }
  }
  WordCopy(regs.raw(), draw);
}

void Renderer::BackDrawPacket(const Regs& regs, const DrawPacket& packet) {
  bin_select_ = packet.draw.bin_select;
  const uint64_t start = BackTicks();
  draw_start_ = start;
  const uint32_t reason = BackDraw(regs, packet);
  if (packet.ps.shader && packet.ps.shader->resource_id == 0x01010008C8348B4Aull) textures_->ClearLightTable();
  const uint64_t end = BackTicks();
  phase_ticks_[kPhaseDraw] += end - start;
  if (record_start_) {
    phase_ticks_[kPhaseRecord] += end - record_start_;
    record_start_ = 0;
  }
  if (kDrawDiagnostics && (lean_ ? lean_cvars_.draw_log : REXCVAR_GET(mw12_draw_log))) {
    RecordDraw(regs, packet.draw, reason);
  }
  if (draws_submission_ != vk_.submitted_frames()) {
    draws_submission_ = vk_.submitted_frames();
    draws_in_submission_ = 0;
  }
  if (reason == kDrawn) {
    ++draws_in_submission_;
    ++frame_draws_;
    edram_.CountPassDraw(vk_.crumbs_on(), pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0);
  }
  if (capture_log_) {
    CaptureDraw(regs, packet.draw, kDrawReasonNames[std::min<uint32_t>(reason, kDrawReasonCount - 1)]);
  }
}

Renderer::Stats Renderer::stats() const {
  static_assert(sizeof(Stats) % sizeof(uint64_t) == 0);
  Stats merged;
  const auto* a = reinterpret_cast<const uint64_t*>(&stats_);
  const auto* b = reinterpret_cast<const uint64_t*>(&front_stats_);
  auto* out = reinterpret_cast<uint64_t*>(&merged);
  for (size_t i = 0; i < sizeof(Stats) / sizeof(uint64_t); ++i) {
    out[i] = a[i] + b[i];
  }
  const EdramTargets::Stats& edram = edram_.stats();
  merged.resolves += edram.resolves;
  merged.resolve_swaps += edram.resolve_swaps;
  merged.lazy_swaps += edram.lazy_swaps;
  merged.lazy_returns += edram.lazy_returns;
  merged.handover_skips += edram.handover_skips;
  merged.resolve_readbacks += edram.resolve_readbacks;
  merged.resolve_readbacks_unlisted += edram.resolve_readbacks_unlisted;
  merged.edge_pads += edram.edge_pads;
  merged.resolved_images += edram.resolved_images;
  merged.resolved_current += edram.resolved_current;
  merged.cached_textures += edram.cached_textures;
  merged.cached_gpu_views += edram.cached_gpu_views;
  merged.targets += edram.targets;
  merged.barriers += edram.barriers;
  merged.passes += edram.passes;
  merged.empty_passes += edram.empty_passes;
  for (uint32_t i = 0; i < kEndCount; ++i) merged.pass_ends[i] += edram.pass_ends[i];
  merged.lazy_restores += edram.lazy_restores;
  merged.handover_copies += edram.handover_copies;
  merged.edram_clears += edram.edram_clears;
  const DrawInputs::Stats& in = inputs_.stats();
  merged.vertex_bytes += in.vertex_bytes;
  merged.index_bytes += in.index_bytes;
  merged.vertex_reused += in.vertex_reused;
  merged.kept_hits += in.kept_hits;
  merged.kept_copies += in.kept_copies;
  merged.kept_bytes += in.kept_bytes;
  merged.kept_rewritten += in.kept_rewritten;
  if (textures_) {
    merged.watch_faults = textures_->watch_faults();
    merged.hot_pages = textures_->hot_pages();
    merged.hot_changes = textures_->hot_changes();
    merged.hot_snapshot_loads = textures_->hot_snapshot_loads();
    merged.hot_snapshot_differ = textures_->hot_snapshot_differ();
    const auto probe = textures_->lock_probe();
    for (int i = 0; i < 8; ++i) merged.lock_probe[i] = probe.v[i];
  }
  return merged;
}

void Renderer::RecordDraw(const Regs& regs, const CommandStream::Draw& draw, uint32_t reason) {
  DrawRecord& r = draw_log_[draw_log_position_++ % draw_log_.size()];
  r.frame = frame_;
  r.vs_known = vertex_shader_.shader != nullptr;
  r.ps_known = pixel_shader_.shader != nullptr;
  r.vs = r.vs_known ? vertex_shader_.shader->resource_id : vertex_shader_.code_hash;
  r.ps = r.ps_known ? pixel_shader_.shader->resource_id : pixel_shader_.code_hash;
  r.reason = reason;
  r.initiator = draw.initiator;
  r.surface = regs[XE_GPU_REG_RB_SURFACE_INFO];
  r.color0 = regs[XE_GPU_REG_RB_COLOR_INFO];
  r.depth = regs[XE_GPU_REG_RB_DEPTH_INFO];
  r.mode = regs[XE_GPU_REG_RB_MODECONTROL];
  r.mask = regs[XE_GPU_REG_RB_COLOR_MASK];
  r.depth_control = regs[XE_GPU_REG_RB_DEPTHCONTROL];
  r.scissor_tl = regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL];
  r.scissor_br = regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR];
  r.window_offset = regs[XE_GPU_REG_PA_SC_WINDOW_OFFSET];
  r.point_size = regs[XE_GPU_REG_PA_SU_POINT_SIZE];
  r.stencil_ref_mask = regs[XE_GPU_REG_RB_STENCILREFMASK];
  r.texture0[0] = regs.FetchConstant(0)[1];
  r.texture0[1] = regs.FetchConstant(0)[3];
  r.color_control = regs[XE_GPU_REG_RB_COLORCONTROL];
  r.viewport[0] = regs[XE_GPU_REG_PA_CL_VPORT_XSCALE];
  r.viewport[1] = regs[XE_GPU_REG_PA_CL_VPORT_XOFFSET];
  r.viewport[2] = regs[XE_GPU_REG_PA_CL_VPORT_YSCALE];
  r.viewport[3] = regs[XE_GPU_REG_PA_CL_VPORT_YOFFSET];
  if (reason == kDrawn && (draw.initiator & 0x3F) == 1) {
    ++stats_.point_draws;
  }
}

void Renderer::LogDraws(uint32_t count) {
  // The last `count` draws, leaving out the second tiles of predicated tiling and Direct3D's null points.
  std::vector<const DrawRecord*> records;
  for (uint32_t i = 0; i < draw_log_.size() && records.size() < count; ++i) {
    const DrawRecord& r = draw_log_[(draw_log_position_ + draw_log_.size() - 1 - i) % draw_log_.size()];
    if (!r.initiator || r.reason == kDrawSkipTile || r.vs == 0x58B094F3DDAE1141ull) {
      continue;
    }
    records.push_back(&r);
  }
  for (auto record = records.rbegin(); record != records.rend(); ++record) {
    const DrawRecord& r = **record;
    float vp[4];
    std::memcpy(vp, r.viewport, sizeof(vp));
    REXLOG_INFO("[mw12r]   draw f{} {} vs {}{:016X} ps {}{:016X} prim {} n {} | surface {:08X} c0 {:08X} depth {:08X} "
                "mode {:X} mask {:04X} zc {:08X} sr {:08X} cc {:08X} | vp {:.1f} {:.1f} {:.1f} {:.1f} sc {:08X} {:08X} "
                "wo {:08X} | t0 {:08X} {:08X}",
                r.frame, kDrawReasonNames[std::min<uint32_t>(r.reason, kDrawReasonCount - 1)], r.vs_known ? "" : "?", r.vs,
                r.ps_known ? "" : "?", r.ps, r.initiator & 0x3F, r.initiator >> 16, r.surface, r.color0, r.depth,
                r.mode & 7, r.mask & 0xFFFF, r.depth_control, r.stencil_ref_mask, r.color_control, vp[0], vp[1], vp[2],
                vp[3], r.scissor_tl, r.scissor_br, r.window_offset, r.texture0[0], r.texture0[1]);
  }
}

// MW12's reflection probe: six cube faces rendered every frame, each into the k_16_16_16_16 target at EDRAM
// base 64 (the 256x256 face at pitch 320, then its smaller levels at pitch 160 / 80 / 40), each followed by
// its resolves. The face being drawn is counted from the base level resolves (a face's first draw at pitch 320
// after one starts the next face). --mw12_probe_half_rate leaves out every other face of a frame, its draws
// and resolves: the assembled cube keeps that face's previous version, a frame old.
bool Renderer::SkipProbeFace(const Regs& regs, bool resolve) {
  if (!REXCVAR_GET(mw12_probe_half_rate) && REXCVAR_GET(mw12_probe_period) < 2) {
    return false;
  }
  const auto control = regs.Get<reg::RB_COPY_CONTROL>();
  if (resolve && control.copy_src_select >= 4) {
    return false;  // a depth resolve
  }
  const uint32_t target = resolve ? uint32_t(control.copy_src_select) : 0;
  const auto info = regs.Get<reg::RB_COLOR_INFO>(kColorInfoRegisters[target]);
  const uint32_t base = info.color_base | (uint32_t(info.color_base_bit_11) << 11);
  if (base != 64 || uint32_t(info.color_format) != 5) {
    return false;
  }
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  const bool face_level = surface.surface_pitch == 320 && surface.msaa_samples == xenos::MsaaSamples::k1X;
  if (!resolve && face_level && probe_after_base_) {
    ++probe_position_;
    probe_after_base_ = false;
  }
  const int32_t period = std::max<int32_t>(REXCVAR_GET(mw12_probe_period), 2);
  const bool skip = (probe_position_ + front_frame_) % uint64_t(period) != 0;
  if (resolve && face_level) {
    probe_after_base_ = true;
  }
  return skip;
}

// MW12's cascaded shadow map: three 1024x1024 cascades, near to far, each drawn depth-only at surface pitch 1040
// (no other pass uses it, ref_cap1 f2166) and resolved into its third of a 1024x3072 atlas; the far one has ~2/3 of
// the shadow draws. The cascade is counted from those depth resolves. Rectangle lists (Direct3D's clears) and the
// resolve stay unless the far cascade's frame is left out whole (--mw12_shadow_far_period).
bool Renderer::SkipShadowCascade(const Regs& regs, bool resolve, uint32_t prim) {
  const int32_t cascades = REXCVAR_GET(mw12_shadow_cascades);
  const int32_t far_period = REXCVAR_GET(mw12_shadow_far_period);
  if (cascades >= 3 && far_period < 2) {
    return false;
  }
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  if (surface.surface_pitch != 1040 || surface.msaa_samples != xenos::MsaaSamples::k1X) {
    return false;
  }
  constexpr uint32_t kFarCascade = 2;
  const uint32_t cascade = shadow_cascade_;
  const bool far_frame_out = far_period >= 2 && cascade == kFarCascade && front_frame_ % uint64_t(far_period) != 0;
  if (resolve) {
    if (regs.Get<reg::RB_COPY_CONTROL>().copy_src_select < 4) {
      return false;  // only the depth resolves of the atlas count
    }
    ++shadow_cascade_;
    return far_frame_out;
  }
  if (far_frame_out) {
    return true;
  }
  return int32_t(cascade) >= cascades && cascade <= kFarCascade && prim != 8;
}

uint32_t Renderer::RectListBottom(const Regs& regs, uint32_t prim) const {
  // An auto-indexed rectangle list whose positions skip the viewport transform (VTE: no scale or offset) and come
  // as 32-bit floats from the first vertex fetch: the lowest row its three vertices reach; UINT32_MAX otherwise.
  if (prim != 8 || (regs[XE_GPU_REG_PA_CL_VTE_CNTL] & 0x3F) || front_vs_.fetches.empty()) {
    return UINT32_MAX;
  }
  const ShaderLibrary::VertexFetch& f = front_vs_.fetches[0];
  if ((f.format != 57 && f.format != 37) || f.offset_dwords < 0) {  // 32_32_32_FLOAT, 32_32_FLOAT
    return UINT32_MAX;
  }
  const uint32_t* fc = regs.FetchConstant(f.fetch_constant * 2);
  const uint32_t address = fc[0] & ~3u;
  const auto endian = xenos::Endian(fc[1] & 3);
  const uint32_t bytes = ((fc[1] >> 2) & 0xFFFFFF) * 4;
  const uint32_t stride = f.stride_dwords * 4;
  if (!address || !stride || 2 * stride + uint32_t(f.offset_dwords) * 4 + 8 > bytes) {
    return UINT32_MAX;
  }
  float bottom = 0.0f;
  for (uint32_t i = 0; i < 3; ++i) {
    uint32_t raw;
    std::memcpy(&raw, memory_->TranslatePhysical(address + i * stride + uint32_t(f.offset_dwords) * 4 + 4), 4);
    raw = xenos::GpuSwap(raw, endian);
    float y;
    std::memcpy(&y, &raw, 4);
    if (!(y > -16.0f && y < 16384.0f)) {  // pixel corners at -0.5 (half-pixel offset)
      return UINT32_MAX;
    }
    bottom = std::max(bottom, y);
  }
  const uint32_t rows = std::max<uint32_t>((uint32_t(std::ceil(bottom)) + 15) & ~15u, 16);
  static uint32_t logged = 0;
  if (logged++ < 8) {
    REXLOG_INFO("[mw12r] window-space rectangle on a new target: bottom {} -> {} rows", bottom, rows);
  }
  return rows;
}

uint32_t Renderer::PrepareDraw(const Regs& regs, const CommandStream::Draw& draw, DrawPacket& p,
                               bool merged_first_tile) {
  const auto edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  p.draw = draw;
  p.vs = front_vs_;
  p.ps = front_ps_;
  if (edram_mode == xenos::EdramMode::kCopy) {
    if (SkipShadowCascade(regs, true, 0)) {
      ++front_stats_.skipped_shadow;
      return kDrawSkipShadow;
    }
    if (SkipProbeFace(regs, true)) {
      return kDrawSkipProbe;
    }
    // The rectangle: the three vertices of the resolve draw (fetch constant 0), read now (see Resolve).
    const uint32_t* fc = regs.FetchConstant(0);
    const uint32_t vertex_address = fc[0] & ~3u;
    const auto endian = xenos::Endian(fc[1] & 3);
    for (uint32_t i = 0; i < 6; ++i) {
      uint32_t raw;
      std::memcpy(&raw, memory_->TranslatePhysical(vertex_address + i * 4), 4);
      raw = xenos::GpuSwap(raw, endian);
      std::memcpy(&p.resolve_vertices[i], &raw, 4);
    }
    p.flags |= kDrawIsResolve;
    if (draws_since_forget_ >= 400) {
      ForgetCopies();
    }
    // A resolve of the first tile drawn for all: it copies (and clears) all of them.
    if (merged_first_tile) {
      p.flags |= kDrawMergedFirstTile;
      p.tiles_merge_count = tiles_merge_count_;
    }
    return kDrawResolve;
  }
  if (edram_mode != xenos::EdramMode::kColorDepth && edram_mode != xenos::EdramMode::kDepthOnly) {
    ++front_stats_.skipped_other;
    return kDrawSkipMode;
  }
  // Geometry of a visibility query that kills its pixels after the depth test (kill_pix_post_hi_z): the
  // GPU only counts it for the query and writes nothing (MW12 tests the cars' bounding boxes this way,
  // with a pixel shader that would write black to the G-buffer). The queries report "visible".
  const auto viz_query = regs.Get<reg::PA_SC_VIZ_QUERY>();
  if (viz_query.viz_query_ena && viz_query.kill_pix_post_hi_z) {
    ++front_stats_.skipped_viz;
    return kDrawSkipViz;
  }
  if (edram_mode == xenos::EdramMode::kColorDepth && SkipProbeFace(regs, false)) {
    return kDrawSkipProbe;
  }
  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  const uint32_t prim = uint32_t(initiator.prim_type);
  if (SkipShadowCascade(regs, false, prim)) {
    ++front_stats_.skipped_shadow;
    return kDrawSkipShadow;
  }
  switch (prim) {
    case 1: case 2: case 3: case 4: case 5: case 6: case 8: case 13:
      break;
    default:
      ++front_stats_.skipped_primitive[std::min<uint32_t>(prim, 15)];
      return kDrawSkipPrimitive;
  }
  p.prim = prim;
  if (!front_vs_.shader || (edram_mode == xenos::EdramMode::kColorDepth && !front_ps_.shader)) {
    ++front_stats_.skipped_shader;
    return kDrawSkipShader;
  }
  if (merged_first_tile) {
    p.flags |= kDrawMergedTile;
  }
  p.tiles_merge_count = tiles_merge_count_;
  // What the record thread would read from guest memory: the vertices of a window-space rectangle (the size of a
  // new target it clears) and of Direct3D's clear.
  if (prim == 8 && regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable) {
    p.rect_bottom = RectListBottom(regs, prim);
  }
  if (front_vs_.shader->resource_id == kClearVertexShader && ReadClearCorners(regs, p.clear_corners)) {
    p.flags |= kDrawClearCorners;
    if (ReadClearColor(regs, p.clear_color)) {
      p.flags |= kDrawClearColor;
    }
  }
  const bool vertex_export = front_vs_.shader->memexport;
  const bool pixel_export = edram_mode == xenos::EdramMode::kColorDepth && front_ps_.shader->memexport;
  if (vertex_export || pixel_export) {
    MemExportWindow(regs, vertex_export, pixel_export, p.memexport_window);
  }
  const uint64_t vertices_start = Ticks();
  ++draws_since_forget_;
  if (!front_vs_.loaded || !inputs_.Vertices(regs, draw, *front_vs_.loaded, p)) {
    ++front_stats_.skipped_other;
    return kDrawFailed;
  }
  const uint64_t constants_start = Ticks();
  front_ticks_[kPhaseVertices] += constants_start - vertices_start;
#if defined(__SWITCH__)
  // Pipelines translated into NIR read the literals from the constant registers: their whole window is copied.
  const bool nir_window =
      NirShaders().any() &&
      NirSelected(front_vs_.shader, regs.Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kColorDepth
                                        ? front_ps_.shader
                                        : nullptr);
#else
  const bool nir_window = false;
#endif
  if (!inputs_.Constants(*stream_, regs, draw, front_vs_, front_ps_, nir_window, p)) {
    ++front_stats_.skipped_other;
    return kDrawFailed;
  }
  front_ticks_[kPhaseConstants] += Ticks() - constants_start;
  return kDrawn;
}

bool Renderer::ReadClearCorners(const Regs& regs, float corners[3][3]) const {
  // The clear vertex shader's first fetch reads x, y (screen space) and z (the depth), FMT_32_32_32_FLOAT, from
  // the vertices at VGT_INDX_OFFSET on.
  if (front_vs_.fetches.empty()) {
    return false;
  }
  const ShaderLibrary::VertexFetch& position = front_vs_.fetches[0];
  const uint32_t* fc = regs.FetchConstant(position.fetch_constant * 2);
  const uint32_t address = fc[0] & ~3u;
  const auto endian = xenos::Endian(fc[1] & 3);
  const uint32_t first_vertex = regs[XE_GPU_REG_VGT_INDX_OFFSET];
  for (uint32_t v = 0; v < 3; ++v) {
    for (uint32_t c = 0; c < 3; ++c) {
      const uint32_t dword = (first_vertex + v) * position.stride_dwords +
                             uint32_t(std::max(position.offset_dwords, 0)) + c;
      uint32_t raw;
      std::memcpy(&raw, memory_->TranslatePhysical(address + dword * 4), 4);
      raw = xenos::GpuSwap(raw, endian);
      std::memcpy(&corners[v][c], &raw, 4);
    }
  }
  return true;
}

bool Renderer::ReadClearColor(const Regs& regs, float color[4]) const {
  // The clear vertex shader's second fetch is the colour its pixel shader (76A77A2A) passes through. Only
  // FMT_32_32_32_32_FLOAT read whole is taken (its NumFormat bit means nothing for floats); the draw stays a draw
  // otherwise.
  if (front_vs_.fetches.size() < 2) {
    return false;
  }
  const ShaderLibrary::VertexFetch& fetch = front_vs_.fetches[1];
  if (fetch.format != uint32_t(xenos::VertexFormat::k_32_32_32_32_FLOAT) || fetch.dst_swizzle != 0x688 ||
      fetch.exp_adjust) {
    static bool logged = false;
    if (!logged) {
      logged = true;
      REXLOG_INFO("[mw12r] clear draw colour fetch not taken: format {} swizzle {:03X} integer {} exp {}",
                  fetch.format, fetch.dst_swizzle, fetch.is_integer, fetch.exp_adjust);
    }
    return false;
  }
  const uint32_t* fc = regs.FetchConstant(fetch.fetch_constant * 2);
  const uint32_t address = fc[0] & ~3u;
  const auto endian = xenos::Endian(fc[1] & 3);
  const uint32_t first_vertex = regs[XE_GPU_REG_VGT_INDX_OFFSET];
  for (uint32_t c = 0; c < 4; ++c) {
    const uint32_t dword = first_vertex * fetch.stride_dwords + uint32_t(std::max(fetch.offset_dwords, 0)) + c;
    uint32_t raw;
    std::memcpy(&raw, memory_->TranslatePhysical(address + dword * 4), 4);
    raw = xenos::GpuSwap(raw, endian);
    std::memcpy(&color[c], &raw, 4);
  }
  return true;
}

uint32_t Renderer::SetupDraw(const Regs& regs, const DrawPacket& p, DrawSetup& s) {
  const auto edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  const uint32_t prim = p.prim;
  VkPrimitiveTopology topology;
  switch (prim) {
    case 1: topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;  // 1-pixel points (no shader writes oPts)
    case 2: topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
    case 3: topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; break;
    case 5: topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; break;
    case 6: topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; break;
    default: topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;  // 4; 8 rectangle list (geometry shader); 13
                                                                     // quad list (indices rewritten)
  }
  if (pixel_shader_.code_dwords == 114 && edram_mode == xenos::EdramMode::kColorDepth) {
    if (REXCVAR_GET(mw12_dump_at_memexport) && !dumped_at_memexport_) {
      dumped_at_memexport_ = true;
      DumpImages("mx");
    }
    // The texture-to-memory memexport pixel shader (906A9447127FF7E3, 114 dwords): noted for diagnostics.
    const uint32_t* c = regs.PixelConstants();
    const uint32_t* tf0 = regs.FetchConstant(0);
    Note(1, 0x906A9447, 0x127FF7E3, c[0], c[4], ((tf0[1] >> 12) & 0xFFFFF) << 12);
  }
  // Predicated tiling: every tile is drawn at its place on the screen (ComputeViewport, ComputeScissor).
  const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
  const uint64_t frame_start = BackTicks();
  EnsureFrame();
  phase_ticks_[kPhaseFrameStart] += BackTicks() - frame_start;

  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t pitch = std::max<uint32_t>(surface.surface_pitch, 1);
  const bool merged_tile = (p.flags & kDrawMergedTile) != 0;
  // Render targets are in sample space, as the EDRAM holds them: a 2x MSAA surface is drawn at twice
  // the height, a 4x one at twice the width and height (supersampled). The game also reinterprets
  // surfaces across sample counts (a 1x pass at pitch 160 resolved as 4x at pitch 80 is a 2x2
  // downsample); resolves average the samples.
  const uint32_t sx = surface.msaa_samples == xenos::MsaaSamples::k4X ? 2 : 1;
  const uint32_t sy = surface.msaa_samples != xenos::MsaaSamples::k1X ? 2 : 1;
  // The host viewport is computed against a generous bound; the pass size follows from it.
  HostViewport vp;
  Scissor sc;
  SetupCache& cache = *setup_cache_;
  if (queue_ && p.draw.direct_indexed && REXCVAR_GET(mw12_direct_geometry_cache)) {
    if (!cache.geometry_valid) {
      cache.base_viewport = ComputeViewport(regs, 8192, 8192);
      cache.base_scissor = ComputeScissor(regs);
      cache.geometry_valid = true;
      ++cache.counts[kDirectGeometryBuild];
    } else {
      ++cache.counts[kDirectGeometryHit];
      if (setup_verify_) {
        const HostViewport fresh_viewport = ComputeViewport(regs, 8192, 8192);
        const Scissor fresh_scissor = ComputeScissor(regs);
        if (std::memcmp(&fresh_viewport, &cache.base_viewport, sizeof(fresh_viewport)) ||
            std::memcmp(&fresh_scissor, &cache.base_scissor, sizeof(fresh_scissor))) {
          REXLOG_ERROR("[direct] viewport or scissor cache mismatch");
          cache.base_viewport = fresh_viewport;
          cache.base_scissor = fresh_scissor;
        }
      }
    }
    vp = cache.base_viewport;
    sc = cache.base_scissor;
  } else {
    vp = ComputeViewport(regs, 8192, 8192);
    sc = ComputeScissor(regs);
  }
  if (merged_tile && sc.x1 >= int32_t(pitch)) {
    // The first tile's scissor ends at its right edge: the other tiles' parts are drawn too.
    sc.x1 = int32_t(pitch * p.tiles_merge_count);
  }
  const uint32_t viewport_bottom = uint32_t(vp.y + vp.height);
  const bool clip_disabled = regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable;
  const auto depth_control = regs.Get<reg::RB_DEPTHCONTROL>();
  const bool depth_used = depth_control.z_enable || depth_control.stencil_enable;
  // Direct3D's depth clear draw (z always written): the rectangle it covers from the origin, for the depth
  // hand-over (BeginPassFor; Target::handover).
  edram_.SetDrawClear(0, 0);
  if (depth_used && vertex_shader_.shader && vertex_shader_.shader->resource_id == kClearVertexShader &&
      (p.flags & kDrawClearCorners) && p.index_count == 3 && depth_control.z_enable &&
      depth_control.z_write_enable && depth_control.zfunc == xenos::CompareFunction::kAlways) {
    float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
    for (uint32_t v = 0; v < 3; ++v) {
      const float tx = vp.x + (p.clear_corners[v][0] * vp.ndc_scale[0] + vp.ndc_offset[0] + 1.0f) * 0.5f * vp.width;
      const float ty = vp.y + (p.clear_corners[v][1] * vp.ndc_scale[1] + vp.ndc_offset[1] + 1.0f) * 0.5f * vp.height;
      x0 = std::min(x0, tx);
      x1 = std::max(x1, tx);
      y0 = std::min(y0, ty);
      y1 = std::max(y1, ty);
    }
    // From the first row (as NoteDepthClear, by rows: MW12 clears a cascade with a 1x strip then a 4x rest).
    if (y0 <= 0.5f && sc.y0 <= 0) {
      edram_.SetDrawClear(uint32_t(std::max(std::min(x1, float(sc.x1)), 0.0f)),
                          uint32_t(std::max(std::min(y1, float(sc.y1)), 0.0f)));
    }
  }
  uint32_t color_mask = edram_mode == xenos::EdramMode::kColorDepth ? (regs[XE_GPU_REG_RB_COLOR_MASK] & 0xFFFF) : 0;
  if (color_mask && pixel_shader_.loaded && REXCVAR_GET(mw12_mask_unwritten_rts)) {
    // Targets the pixel shader does not export are left out (draw_util::GetNormalizedColorMask). A shader that exports
    // no colour at all (memory export only) keeps the register's mask, as before.
    uint32_t written_mask = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      if ((pixel_shader_.loaded->color_targets_written >> i) & 1) written_mask |= 0xFu << (i * 4);
    }
    if ((color_mask & written_mask) && (color_mask & ~written_mask)) {
      color_mask &= written_mask;
      ++stats_.rt_unwritten_draws;
    }
  }

  // The pass size (pixels): rows of the surface's pitch. The target already at this base bounds draws
  // that only a scissor limits (Direct3D's clears set 8192 x 8192 and rely on the EDRAM surface).
  Target* existing = nullptr;
  for (uint32_t i = 0; i < 4 && !existing; ++i) {
    if ((color_mask >> (i * 4)) & 0xF) {
      const auto info = regs.Get<reg::RB_COLOR_INFO>(kColorInfoRegisters[i]);
      existing = edram_.FindTarget(false, info.color_base | (uint32_t(info.color_base_bit_11) << 11),
                            uint32_t(info.color_format));
    }
  }
  if (!existing && depth_used) {
    const auto info = regs.Get<reg::RB_DEPTH_INFO>();
    existing = edram_.FindTarget(true, info.depth_base | (uint32_t(info.depth_base_bit_11) << 11),
                          uint32_t(info.depth_format));
  }
  const uint32_t existing_width = existing ? existing->width / sx : 0;
  const uint32_t existing_height = existing ? existing->height / sy : 0;
  // The tile's place on the screen (0 without predicated tiling); the scissor is already within it.
  const uint32_t tile_x0 = uint32_t(std::max(-int32_t(window.window_x_offset), 0));
  const uint32_t tile_y0 = uint32_t(std::max(-int32_t(window.window_y_offset), 0));
  uint32_t width = std::max(tile_x0 + pitch * (merged_tile ? p.tiles_merge_count : 1), existing_width);
  uint32_t height;
  if (!clip_disabled) {
    height = std::min<uint32_t>(viewport_bottom, uint32_t(std::max(sc.y1, 0)));
  } else {
    // The EDRAM's rows at this pitch (2048 tiles of 80x16 samples) when no target bounds it yet.
    const uint32_t tiles_per_row = std::max<uint32_t>((pitch * sx + 79) / 80, 1);
    uint32_t edram_rows = (2048 / tiles_per_row) * 16 / sy;
    if (!existing) {
      // A rectangle given in window coordinates (Direct3D's clears: scissor 8192, the rectangle sized to the
      // surface) reaches no lower than its vertices: a new target is only that tall (the reflection probe's
      // G-buffer was cleared over 4672 rows for 128, 4.6 ms of the console's GPU).
      edram_rows = std::min(edram_rows, p.rect_bottom);
    }
    height = std::min<uint32_t>(uint32_t(std::max(sc.y1, 0)),
                                existing ? std::max(existing_height, tile_y0) : tile_y0 + edram_rows);
  }
  sc.y1 = std::min<int32_t>(sc.y1, int32_t(std::max(height, existing_height)));
  width = std::min(width * sx, 8192u);
  height = std::clamp(height * sy, 1u, 8192u);
  const uint64_t pass_start = BackTicks();
  if (profiling_ && REXCVAR_GET(mw12_gpu_profile_split)) {
    // The profiled frame: a pass ends where the pixel shader changes, so each span is one shader's run of draws (a
    // timestamp after every draw hung the GPU on deko3d).
    const uint64_t ps = pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0;
    if (edram_.pass().active && edram_.pass_draws() && ps != profile_pass_ps_) {
      edram_.EndPass();
    }
    profile_pass_ps_ = ps;
  }
  const bool pass_ok = edram_.BeginPassFor(regs, color_mask, depth_used, width, height);
  phase_ticks_[kPhasePass] += BackTicks() - pass_start;
  if (!pass_ok) {
    ++stats_.skipped_other;
    return kDrawFailed;
  }
  if (window.window_x_offset != 0) {
    for (Target* t : edram_.pass().color) {
      if (t) t->tiled_pitch = pitch * sx;
    }
    if (edram_.pass().depth) edram_.pass().depth->tiled_pitch = pitch * sx;
  }
  if (clip_disabled) {
    vp = ComputeViewport(regs, edram_.pass().width / sx, edram_.pass().height / sy);
  }
  if (sx != 1 || sy != 1) {
    vp.x *= float(sx);
    vp.width *= float(sx);
    vp.y *= float(sy);
    vp.height *= float(sy);
    sc.x0 *= int32_t(sx);
    sc.x1 *= int32_t(sx);
    sc.y0 *= int32_t(sy);
    sc.y1 *= int32_t(sy);
  }

  // Pipeline key.
  const uint64_t key_start = BackTicks();
  PipelineKey key;
  std::memset(&key, 0, sizeof(key));
  key.vertex_shader = vertex_shader_.shader;
  key.pixel_shader = edram_mode == xenos::EdramMode::kColorDepth ? pixel_shader_.shader : nullptr;
  const auto color_control = regs.Get<reg::RB_COLORCONTROL>();
  key.spec_constants = kSpecInvTextureSize;
  // The shadow filters rewritten as gathers (slot 15, the shadow map): exact only with a point-filtered sampler.
  if (key.pixel_shader && pixel_shader_.shader && ((pixel_shader_.shader->texture_slots >> 15) & 1) &&
      (lean_ ? lean_cvars_.shadow_gather : REXCVAR_GET(mw12_shadow_gather))) {
    xenos::xe_gpu_texture_fetch_t shadow;
    std::memcpy(&shadow, regs.FetchConstant(15 * 6), sizeof(shadow));
    if (uint32_t(shadow.mag_filter) == 0 && uint32_t(shadow.min_filter) == 0) {
      key.spec_constants |= kSpecShadowGather;
    }
  }
  if (color_control.alpha_test_enable && key.pixel_shader) {
    key.spec_constants |= kSpecAlphaTest | (uint32_t(color_control.alpha_func) << kSpecAlphaFuncShift);
  } else {
    key.spec_constants |= 7u << kSpecAlphaFuncShift;
  }
  key.topology = uint8_t(topology);
  key.rect_list = prim == 8;
  // Rectangle lists are not depth clipped either: Direct3D's light tiles carry the corner index (0, 1, 2) in
  // Z, and the host's clip cut them into triangles (the D3D12 backend's fix, pipeline_cache).
  key.depth_clamp = clip_disabled || prim == 8;
  const auto mode = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  key.primitive_restart = (p.flags & kDrawPrimitiveRestart) != 0;
  // Only polygons are culled: points, lines and rectangle lists never are (MW12 filters the mip levels of
  // its reflection probe with rectangles while both faces are set to be culled).
  const bool polygonal = (prim >= 4 && prim <= 7) || (prim >= 13 && prim <= 15);
  key.cull_mode = polygonal ? uint8_t((mode.cull_front ? VK_CULL_MODE_FRONT_BIT : 0) |
                                      (mode.cull_back ? VK_CULL_MODE_BACK_BIT : 0))
                            : uint8_t(0);
  // Xenos face: 0 = counter-clockwise front (as D3D's default CW is set by the game explicitly).
  key.front_face_cw = mode.face;
  key.depth_bias = mode.poly_offset_front_enable || mode.poly_offset_back_enable;
  if (edram_.pass().depth) {
    key.depth_test = depth_control.z_enable;
    key.depth_write = depth_control.z_enable && depth_control.z_write_enable;
    key.depth_compare = uint8_t(depth_control.zfunc);
    key.stencil_test = depth_control.stencil_enable;
    key.stencil_front = uint32_t(depth_control.stencilfail) | (uint32_t(depth_control.stencilzpass) << 3) |
                        (uint32_t(depth_control.stencilzfail) << 6) |
                        (uint32_t(depth_control.stencilfunc) << 9);
    key.stencil_back = depth_control.backface_enable
                           ? uint32_t(depth_control.stencilfail_bf) |
                                 (uint32_t(depth_control.stencilzpass_bf) << 3) |
                                 (uint32_t(depth_control.stencilzfail_bf) << 6) |
                                 (uint32_t(depth_control.stencilfunc_bf) << 9)
                           : key.stencil_front;
    key.depth_format = edram_.pass().depth->format;
  }
  for (uint32_t i = 0; i < 4; ++i) {
    if (!edram_.pass().color[i]) {
      continue;
    }
    key.color_count = uint8_t(i + 1);
    key.color_formats[i] = edram_.pass().color[i]->format;
    if (key.pixel_shader && (edram_.pass().color[i]->guest_format == 4 || edram_.pass().color[i]->guest_format == 5)) {
      key.spec_constants |= kSpecFixed16Rt0 << i;  // k_16_16(_16_16): -32...32 kept as snorm / 32
    }
    key.write_masks |= ((color_mask >> (i * 4)) & 0xF) << (i * 4);
    const uint32_t blend = regs[kBlendControlRegisters[i]];
    reg::RB_BLENDCONTROL control;
    control.value = blend;
    const bool trivial = uint32_t(control.color_srcblend) == 1 && uint32_t(control.color_destblend) == 0 &&
                         uint32_t(control.color_comb_fcn) == 0 && uint32_t(control.alpha_srcblend) == 1 &&
                         uint32_t(control.alpha_destblend) == 0 && uint32_t(control.alpha_comb_fcn) == 0;
    key.blend[i] = trivial ? 0 : blend;
  }
  for (uint32_t i = 0; i < key.color_count; ++i) {
    if (!edram_.pass().color[i]) {
      // Holes in the MRT list are not allowed by the pipeline formats: unused slots stay undefined.
      key.color_formats[i] = VK_FORMAT_UNDEFINED;
    }
  }
  // The vertex input: the shader's layout (bindings per fetch constant, the buffers from the ring thread).
  const LoadedShader& layout = *vertex_shader_.loaded;
  static_assert(sizeof(PipelineKey::Attribute) == sizeof(VertexAttribute));
  std::memcpy(key.attributes, layout.attributes, sizeof(VertexAttribute) * layout.attribute_count);
  for (uint32_t b = 0; b < layout.binding_count; ++b) {
    key.strides[b] = uint16_t(layout.binding_stride[b]);
  }
  key.attribute_count = uint8_t(layout.attribute_count);
  key.binding_count = uint8_t(layout.binding_count);

  uint64_t phase_start = BackTicks();
  phase_ticks_[kPhaseKey] += phase_start - key_start;
  phase_ticks_[kPhaseSetup] += phase_start - draw_start_;
  std::memset(&s, 0, sizeof(s));
  s.vp = vp;
  s.sc = sc;
  s.depth_control = depth_control;
  s.color_control = color_control;
  s.color_mask = color_mask;
  s.width = width;
  s.height = height;
  s.pitch = pitch;
  s.sx = sx;
  s.tile_x0 = tile_x0;
  s.window_x_offset = uint32_t(window.window_x_offset);
  s.depth_used = depth_used;
  std::memcpy(&s.key, &key, sizeof(key));
  return kDrawn;
}

uint32_t Renderer::BackDraw(const Regs& regs, const DrawPacket& p) {
  const CommandStream::Draw& draw = p.draw;
  vertex_shader_ = p.vs;
  pixel_shader_ = p.ps;
  if (p.flags & kDrawIsResolve) {
    EnsureFrame();
    const uint64_t start = BackTicks();
    textures_->GpuImagesWritten();
    edram_.Resolve(regs, p);
    ProfileResolve(regs);
    if (vk_.crumbs_on()) {
      char label[120];
      const auto end = fmt::format_to_n(label, sizeof(label) - 1, "resolve {} {}x{} of {}x{} info {:08X} dest {:08X} pitch {:08X}",
                                        edram_.last_resolve_class(), edram_.last_resolve_size() >> 16, edram_.last_resolve_size() & 0xFFFF,
                                        edram_.last_resolve_source() >> 16, edram_.last_resolve_source() & 0xFFFF,
                                        regs[XE_GPU_REG_RB_COPY_DEST_INFO],
                                        regs[XE_GPU_REG_RB_COPY_DEST_BASE], regs[XE_GPU_REG_RB_COPY_DEST_PITCH]);
      edram_.ForgetResolveClass();
      vk_.Crumb(std::string_view(label, end.size < sizeof(label) - 1 ? end.size : sizeof(label) - 1));
    }
    // Between passes: the GPU starts on what was recorded so far instead of waiting for the swap.
    const int32_t submit_draws = lean_ ? lean_cvars_.submit_draws : REXCVAR_GET(mw12_submit_draws);
    if (submit_draws > 0 && draws_in_submission_ >= uint32_t(submit_draws)) {
      Flush(false);
      ++stats_.early_submissions;
    }
    phase_ticks_[kPhaseResolve] += BackTicks() - start;
    return kDrawResolve;
  }
  // The draw's setup (pass size, viewport, scissor, the pipeline key up to the vertex input): the last full draw's is
  // used again (mw12_setup_cache) while none of the registers it reads changed since (register_class_, from the
  // register deltas), the shaders, primitive and flags are the same and its pass is still the one recorded into (or
  // begins again the same). Clear draws and memory export shaders always take the full path.
  EnsureFrame();
  edram_.SetDrawClear(0, 0);  // not a clear (BeginPassFor's depth hand-over reads them)
  SetupCache& cache = *setup_cache_;
  const bool setup_eligible = setup_cache_on_ && !profiling_ && vertex_shader_.shader &&
                              vertex_shader_.shader->resource_id != kClearVertexShader &&
                              !vertex_shader_.shader->memexport &&
                              !(pixel_shader_.shader && pixel_shader_.shader->memexport) &&
                              !(p.flags & kDrawClearCorners);
  bool setup_hit = false;
  if (!setup_eligible) {
    ++cache.counts[kSetupExcluded];
  } else if (!cache.valid || cache.generation != setup_generation_) {
    ++cache.counts[kSetupMissOther];
  } else if (cache.vs != vertex_shader_.shader || cache.vs_loaded != vertex_shader_.loaded ||
             cache.ps != pixel_shader_.shader || cache.ps_loaded != pixel_shader_.loaded || cache.prim != p.prim ||
             cache.flags != p.flags || cache.rect_bottom != p.rect_bottom ||
             cache.tiles_merge_count != p.tiles_merge_count) {
    ++cache.counts[kSetupMissShader];
  } else if (setup_dirty_) {
    ++cache.counts[kSetupMissDirty];
  } else if (cache.edram_sequence != edram_.edram_sequence() || cache.targets_generation != edram_.targets_generation()) {
    ++cache.counts[kSetupMissPass];
  } else if (edram_.pass().active && cache.pass_serial == edram_.pass_serial()) {
    setup_hit = true;
    ++cache.counts[kSetupHit];
  } else {
    // The pass ended (a resolve, an upload, a submission): begun again for the same targets, the setup holds if the
    // new pass has the size the setup was derived with.
    if (!edram_.BeginPassFor(regs, cache.s.color_mask, cache.s.depth_used, cache.s.width, cache.s.height)) {
      ++stats_.skipped_other;
      return kDrawFailed;
    }
    if (edram_.pass().width == cache.pass_width && edram_.pass().height == cache.pass_height) {
      setup_hit = true;
      ++cache.counts[kSetupHitRestart];
    } else {
      ++cache.counts[kSetupMissPass];
    }
  }
  const bool verify_setup = setup_hit && setup_verify_;
  if (setup_hit && !verify_setup) {
    if (cache.s.window_x_offset != 0) {
      for (Target* t : edram_.pass().color) {
        if (t) t->tiled_pitch = cache.s.pitch * cache.s.sx;
      }
      if (edram_.pass().depth) edram_.pass().depth->tiled_pitch = cache.s.pitch * cache.s.sx;
    }
  } else {
    DrawSetup fresh;
    const uint32_t result = SetupDraw(regs, p, verify_setup ? fresh : cache.s);
    if (result != kDrawn) {
      cache.valid = false;
      return result;
    }
    if (verify_setup) {
      ++cache.counts[kSetupVerified];
      if (std::memcmp(&fresh, &cache.s, sizeof(fresh)) != 0) {
        const bool vp_differs = std::memcmp(&fresh.vp, &cache.s.vp, sizeof(fresh.vp)) != 0;
        const bool sc_differs = std::memcmp(&fresh.sc, &cache.s.sc, sizeof(fresh.sc)) != 0;
        const bool key_differs = std::memcmp(&fresh.key, &cache.s.key, sizeof(fresh.key)) != 0;
        if (cache.counts[kSetupVerifyBad]++ < 20) {
          REXLOG_WARN("[verify] setup cache differs: vs {:016X} ps {:016X} viewport {} scissor {} key {} size {}x{} -> "
                      "{}x{} mask {:04X} -> {:04X} pass {}x{}",
                      vertex_shader_.shader->resource_id, pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0,
                      vp_differs, sc_differs, key_differs, cache.s.width, cache.s.height, fresh.width, fresh.height,
                      cache.s.color_mask, fresh.color_mask, edram_.pass().width, edram_.pass().height);
        }
        cache.s = fresh;
        cache.pipeline_valid = false;
      }
    } else {
      cache.pipeline_valid = false;
    }
    // The registers it read are the ones in the file now.
    setup_dirty_ = false;
    cache.valid = setup_eligible;
    cache.generation = setup_generation_;
    cache.vs = vertex_shader_.shader;
    cache.vs_loaded = vertex_shader_.loaded;
    cache.ps = pixel_shader_.shader;
    cache.ps_loaded = pixel_shader_.loaded;
    cache.prim = p.prim;
    cache.flags = p.flags;
    cache.rect_bottom = p.rect_bottom;
    cache.tiles_merge_count = p.tiles_merge_count;
    cache.edram_sequence = edram_.edram_sequence();
    cache.targets_generation = edram_.targets_generation();
    cache.pass_width = edram_.pass().width;
    cache.pass_height = edram_.pass().height;
  }
  cache.pass_serial = edram_.pass_serial();
  const DrawSetup& setup = cache.s;
  const HostViewport& vp = setup.vp;
  const Scissor& sc = setup.sc;
  const reg::RB_DEPTHCONTROL depth_control = setup.depth_control;
  const reg::RB_COLORCONTROL color_control = setup.color_control;
  const uint32_t color_mask = setup.color_mask;
  const bool depth_used = setup.depth_used;
  const uint32_t width = setup.width, height = setup.height;
  const uint32_t pitch = setup.pitch, sx = setup.sx, tile_x0 = setup.tile_x0;
  const LoadedShader& layout = *vertex_shader_.loaded;
  PipelineKey key;
  std::memcpy(&key, &setup.key, sizeof(key));
  uint64_t phase_start = BackTicks();

  // Textures and samplers of the fetch slots the shaders read, before the pipeline (uploads end the pass).
  // The others keep whatever the game left bound: looking them up cost more than the draw.
  const uint32_t used_slots = (vertex_shader_.shader ? vertex_shader_.shader->texture_slots : 0) |
                              (key.pixel_shader && pixel_shader_.shader ? pixel_shader_.shader->texture_slots : 0);
  // A slot whose fetch constant and sources did not change keeps its binding. All the slots of the previous
  // draw are kept as they were when no fetch constant was written since and no cache epoch moved (no resolve, no
  // GPU image created, no watched memory written) and none of them follows image versions.
  // Computed in place in the memo (the bindings of the last draw): no 32-slot copies in and out every draw.
  const TextureBindings::Result bound =
      texture_bindings_.Bind(regs, used_slots, draw.fetch_writes, fetch_dirty_, setup_cache_on_, phase_start,
                             kDrawDiagnostics && lean_ && lean_cvars_.profile_texture_mask_changes);
  TextureCache::Binding* const slots = texture_bindings_.slots();
  const bool same_slots = bound.same_slots;
  const uint32_t lookup_slots = bound.lookup_slots;
  const bool needs_upload = bound.needs_upload;
  if (!same_slots) {
    // Bind has already advanced its memo, but this draw may exit before building a shared block (missing/skip
    // pipeline or pass failure). The next same_slots hit must not reuse the previous draw's texture payload.
    shared_.inputs_valid = false;
    cache.pipeline_valid = false;  // the pipeline's texture parts came from other slots
    ++cache.counts[bound.partial ? kSlotsPartial : kSlotsFull];
  }
  ++stats_.slot_memo[same_slots ? 0 : 1];
  stats_.texture_lookups += bound.lookups;
  for (uint32_t k = 0; k < 4; ++k) {
    stats_.lookup_kinds[k] += bound.lookup_kinds[k];
    phase_ticks_[kPhaseTexGpu + k] += bound.ticks[TextureBindings::kTickGpu + k];
  }
  phase_ticks_[kPhaseTexMemo] += bound.ticks[TextureBindings::kTickMemo];
  phase_ticks_[kPhaseTexCached] += bound.ticks[TextureBindings::kTickCached];
  phase_ticks_[kPhaseTexPrecheck] += bound.ticks[TextureBindings::kTickPrecheck];
  phase_ticks_[kPhaseTexUploadEnd] += bound.ticks[TextureBindings::kTickUploadEnd];
  if (kDrawDiagnostics && (lean_ ? lean_cvars_.verify_bindings : REXCVAR_GET(mw12_verify_bindings))) {
    // The slots that came from a memo (the draw's or the cache's remembered bindings) against a fresh lookup.
    for (uint32_t bits = used_slots & ~lookup_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      const uint32_t* fetch = regs.FetchConstant(slot * 6);
      const bool stale = textures_->NeedsUpload(fetch);
      if (VerifyNote(kVerifyStaleTexture, stale)) {
        REXLOG_WARN("[verify] slot {} kept a texture that needs a reload: fetch {:08X} {:08X} {:08X}, {} memo, "
                    "image {}/{}/{}", slot, fetch[0], fetch[1], fetch[2], same_slots ? "draw" : "cache",
                    slots[slot].image_2d, slots[slot].image_3d, slots[slot].image_cube);
      }
      if (stale) {
        continue;
      }
      const TextureCache::Binding fresh = textures_->Get(fetch);
      const TextureCache::Binding& kept = slots[slot];
      const bool differs = fresh.image_2d != kept.image_2d || fresh.image_3d != kept.image_3d ||
                           fresh.image_cube != kept.image_cube || fresh.sampler != kept.sampler ||
                           fresh.inv_width != kept.inv_width || fresh.inv_height != kept.inv_height ||
                           fresh.uv_scale_x != kept.uv_scale_x || fresh.uv_scale_y != kept.uv_scale_y ||
                           fresh.gpu_image != kept.gpu_image;
      if (VerifyNote(kVerifyBinding, differs)) {
        REXLOG_WARN("[verify] slot {} {} memo binding differs: fetch {:08X} {:08X}, kept {}/{}/{} sampler {:08X} "
                    "size {}x{} gpu {}, fresh {}/{}/{} sampler {:08X} size {}x{} gpu {}",
                    slot, same_slots ? "draw" : "cache", fetch[0], fetch[1], kept.image_2d, kept.image_3d,
                    kept.image_cube, kept.sampler, kept.inv_width ? 1.0f / kept.inv_width : 0.0f,
                    kept.inv_height ? 1.0f / kept.inv_height : 0.0f, kept.gpu_image != VK_NULL_HANDLE,
                    fresh.image_2d, fresh.image_3d, fresh.image_cube, fresh.sampler,
                    fresh.inv_width ? 1.0f / fresh.inv_width : 0.0f, fresh.inv_height ? 1.0f / fresh.inv_height : 0.0f,
                    fresh.gpu_image != VK_NULL_HANDLE);
      }
    }
  }
  const uint64_t after_textures = BackTicks();
  phase_ticks_[kPhaseTextures] += after_textures - phase_start;
  // Barrier tracking: a GPU-produced image this draw samples that was drawn into or copied to since the last full
  // barrier needs one first (it came with the pass start before; a barrier cannot sit inside a pass, so the pass is
  // ended and begun again).
  if (edram_.BarrierTracking()) {
    bool need = false;
    for (uint32_t bits = used_slots; bits && !need; bits &= bits - 1) {
      const gpu::ImageHandle image = slots[uint32_t(__builtin_ctz(bits))].gpu_image;
      need = image && edram_.BarrierBeforeRead(image);
    }
    if (need) {
      edram_.EndPass(kEndBarrier);
      edram_.Barrier();
    }
  }
  uint64_t barrier_ticks = BackTicks() - after_textures;
  if (needs_upload || !edram_.pass().active) {
    const uint64_t pass_start = BackTicks();
    // No barrier here: with no pass active BeginPassFor either fails or ends in EndPass + Barrier, after the
    // uploads just recorded (a second full barrier in a row cost the GPU a drain at every pass start).
    const bool pass_ok = edram_.BeginPassFor(regs, color_mask, depth_used, width, height);
    phase_ticks_[kPhasePass] += BackTicks() - pass_start;
    if (!pass_ok) {
      return kDrawFailed;
    }
  }

  if (edram_.BarrierTracking()) {
    const uint64_t add_start = BackTicks();
    for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
      edram_.NoteRead(slots[uint32_t(__builtin_ctz(bits))].gpu_image);
    }
    barrier_ticks += BackTicks() - add_start;
  }
  phase_ticks_[kPhaseBarriers] += barrier_ticks;

  // A setup hit with the same texture slots: the last draw's pipeline (its key would be the same).
  const bool reuse_pipeline = setup_hit && same_slots && cache.pipeline_valid;
  gpu::PipelineHandle pipeline{};
  if (reuse_pipeline && !setup_verify_) {
    pipeline = cache.pipeline;
    ++cache.counts[kPipelineReused];
  } else {
  // The fetch slots whose sampler word carries conversions (PWL gamma, 2x - 1, exp_adjust): only theirs keep the
  // shaders' conversion code, the others' is folded away when the pipeline is made (g_SpecTexturePost).
  if (lean_ ? lean_cvars_.texture_post_spec : REXCVAR_GET(mw12_texture_post_spec)) {
    for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      if (slots[slot].sampler & 0xFFFF0000u) {
        key.texture_post |= 1u << slot;
      }
    }
  } else {
    key.texture_post = ~0u;
  }
  key.param_gen = UINT32_MAX;
#if defined(__SWITCH__)
  if (NirShaders().any() && NirSelected(vertex_shader_.shader, key.pixel_shader ? pixel_shader_.shader : nullptr) &&
      vertex_shader_.loaded && !vertex_shader_.loaded->code.empty() &&
      ((lean_ ? lean_cvars_.nir_memexport : REXCVAR_GET(mw12_nir_memexport)) ||
       !(vertex_shader_.shader->memexport || (key.pixel_shader && pixel_shader_.shader->memexport))) &&
      (!key.pixel_shader || (pixel_shader_.loaded && !pixel_shader_.loaded->code.empty()))) {
    key.nir_vertex = vertex_shader_.loaded;
    key.nir_pixel = key.pixel_shader ? pixel_shader_.loaded : nullptr;
    for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      key.texture_conversions[slot] = uint16_t(slots[slot].sampler >> 16);
    }
    if (key.pixel_shader && regs.Get<reg::SQ_PROGRAM_CNTL>().param_gen) {
      key.param_gen = regs.Get<reg::SQ_CONTEXT_MISC>().param_gen_pos;
    }
  }
#endif

  phase_start = BackTicks();
  phase_ticks_[kPhaseAfterTextures] += phase_start - after_textures;
  const uint64_t draw_position = (uint64_t(draw.ib_dwords) << 32) | draw.ib_offset;
  pipeline = pipelines_.Get(key, vertex_shader_.loaded->fetch_codes, setup_eligible ? draw_position : 0);
  phase_ticks_[kPhasePipeline] += BackTicks() - phase_start;
  if (reuse_pipeline && pipeline != cache.pipeline && cache.counts[kSetupVerifyBad]++ < 20) {
    REXLOG_WARN("[verify] setup cache: the kept pipeline differs (vs {:016X} ps {:016X})",
                vertex_shader_.shader->resource_id, pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0);
  }
  cache.pipeline = pipeline;
  cache.pipeline_valid = pipeline && cache.valid;
  }
  if (!pipeline) {
    ++stats_.skipped_shader;
    return kDrawSkipShader;
  }
#if !defined(MW12_SHIPPING)
  if (const std::string& skip = lean_ ? lean_cvars_.skip_ps : REXCVAR_GET(mw12_skip_ps);
      !skip.empty() && pixel_shader_.shader &&
      skip.find(fmt::format("{:08X}", uint32_t(pixel_shader_.shader->resource_id))) != std::string::npos) {
    return kDrawSkipShader;
  }
#endif
  phase_start = BackTicks();

  // The shared block (texture slots, viewport, loops...); the vertex and pixel float constants came from the ring
  // thread. The previous draw's is used again without being built when the slots and everything else it holds
  // are the same (most draws).
  gpu::Context::Upload shared_block;
  const bool vertex_export = vertex_shader_.shader->memexport;
  const bool pixel_export = key.pixel_shader && pixel_shader_.shader->memexport;
  SharedInputs inputs;
  std::memset(&inputs, 0, sizeof(inputs));
  inputs.layout = &layout;
  inputs.bools = (regs.BoolConstants()[0] & 0xFFFF) | ((regs.BoolConstants()[4] & 0xFFFF) << 16);
  inputs.alpha_ref = regs[XE_GPU_REG_RB_ALPHA_REF];
  inputs.alpha_func = uint32_t(color_control.alpha_func);
  std::memcpy(inputs.ndc, vp.ndc_scale, 8);
  std::memcpy(inputs.ndc + 2, vp.ndc_offset, 8);
  std::memcpy(inputs.loops, regs.LoopConstants(), sizeof(inputs.loops));
  // Deko NIR reads bindless handles only. Keep the original UBO offsets.
  bool compact = false;
#if defined(MW12_DEKO3D)
  compact = lean_ && lean_cvars_.compact_shared && textures_->handles() &&
            (!kDrawDiagnostics || !lean_cvars_.verify_bindings) && lean_cvars_.texture_payload_mode == 1;
#endif
  const bool covered = shared_.compact == compact &&
                       (!compact || !(used_slots & ~shared_.uploaded_slots));
  const bool shared_reused = covered && same_slots && !vertex_export && !pixel_export && shared_.inputs_valid &&
                             shared_.submission == vk_.submitted_frames() && shared_.shared.buffer &&
                             std::memcmp(&inputs, &shared_.inputs, sizeof(inputs)) == 0;
  if (shared_reused) {
    shared_block = shared_.shared;
  } else {
    uint32_t shared[kSharedUint4Count * 4];
    int32_t texture_payload_mode = lean_ ? lean_cvars_.texture_payload_mode : REXCVAR_GET(mw12_shared_texture_payload);
#if defined(MW12_DEKO3D)
    texture_payload_mode = flight::TestSetting(texture_payload_mode, flight::TestProfile::TextureConstants, 2);
#endif
    // A changed layout, viewport or loop constant does not change texture descriptors or handles. Keep their
    // CPU payload even across submissions; only the GPU upload itself is submission-owned. A previous memexport
    // block is excluded so its export window cannot leak into an ordinary draw.
    const bool reuse_texture_payload = covered && texture_payload_mode && same_slots && shared_.inputs_valid;
    // The texture prefix and bindless handle suffix remain in shared_copy.
    // Build only the dynamic middle. Verification still builds all 116 vectors.
    const bool patch_dynamic = reuse_texture_payload && texture_payload_mode == 1;
    const uint32_t first_word = patch_dynamic ? kSharedMisc * 4 : (compact ? kSharedSlotInvSize * 4 : 0);
    const size_t compare_bytes = patch_dynamic ? (kSharedSlotHandles - kSharedMisc) * 16 : sizeof(shared) - first_word * 4;
    const unsigned spanBytes=used_slots?(32u-__builtin_clz(used_slots))*16:0;
    const bool split = compact && !patch_dynamic && spanBytes < 512;
    const auto init_middle=[&](){
      // All of remap, loops and fetch codes get overwritten. Zero only the holes.
      static_assert(sizeof(layout.fetch_codes)==64);
      std::memset(shared+kSharedMisc*4,0,48);
      std::memset(shared+kSharedMemExport*4,0,16);
    };
    if (compact) {
      if (!patch_dynamic) {
        std::memset(shared + kSharedSlotInvSize * 4, 0, spanBytes);
        std::memset(shared + kSharedSlotHandles * 4, 0, spanBytes);
      }
      init_middle();
    } else {
      std::memset(shared + first_word, 0, compare_bytes);
    }
    if (!patch_dynamic) {
      // The slots the shaders read (the others are never looked at).
      for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
        const uint32_t slot = uint32_t(__builtin_ctz(bits));
        if (!compact) {
        shared[(kSharedSlotTextures + slot) * 4 + 0] = slots[slot].image_2d;
        shared[(kSharedSlotTextures + slot) * 4 + 1] = slots[slot].image_3d;
        shared[(kSharedSlotTextures + slot) * 4 + 2] = slots[slot].image_cube;
        shared[(kSharedSlotTextures + slot) * 4 + 3] = slots[slot].sampler;
        }
        std::memcpy(&shared[(kSharedSlotInvSize + slot) * 4 + 0], &slots[slot].inv_width, 4);
        std::memcpy(&shared[(kSharedSlotInvSize + slot) * 4 + 1], &slots[slot].inv_height, 4);
        std::memcpy(&shared[(kSharedSlotInvSize + slot) * 4 + 2], &slots[slot].uv_scale_x, 4);
        std::memcpy(&shared[(kSharedSlotInvSize + slot) * 4 + 3], &slots[slot].uv_scale_y, 4);
        if (textures_->handles()) {
          shared[(kSharedSlotHandles + slot) * 4 + 0] = textures_->Handle(0, slots[slot].image_2d, slots[slot].sampler);
          shared[(kSharedSlotHandles + slot) * 4 + 1] = textures_->Handle(1, slots[slot].image_3d, slots[slot].sampler);
          shared[(kSharedSlotHandles + slot) * 4 + 2] =
              textures_->Handle(2, slots[slot].image_cube, slots[slot].sampler);
        }
      }
    }
    if (reuse_texture_payload) {
      ++shared_.texture_payload_hits;
      if (texture_payload_mode == 2) {
        ++shared_.texture_payload_verified;
        const bool differs = std::memcmp(shared, shared_.shared_copy, kSharedMisc * 16) != 0 ||
            std::memcmp(shared + kSharedSlotHandles * 4, shared_.shared_copy + kSharedSlotHandles * 4,
                        (kSharedUint4Count - kSharedSlotHandles) * 16) != 0;
        if (differs && ++shared_.texture_payload_mismatches <= 8) {
          REXLOG_WARN("[mw12r] shared texture payload MISMATCH");
        }
      }
    }
    const uint32_t* bools = regs.BoolConstants();
    shared[kSharedMisc * 4 + 0] = (bools[0] & 0xFFFF) | ((bools[4] & 0xFFFF) << 16);
    shared[kSharedMisc * 4 + 1] = 0;  // swapped texcoords: not used by MW12
    // Half-pixel offset: part of the NDC offset.
    const float alpha_ref = regs.Float(XE_GPU_REG_RB_ALPHA_REF);
    std::memcpy(&shared[(kSharedMisc + 1) * 4 + 0], &alpha_ref, 4);
    shared[(kSharedMisc + 1) * 4 + 1] = uint32_t(color_control.alpha_func);
    std::memcpy(&shared[(kSharedMisc + 1) * 4 + 2], vp.ndc_scale, 8);
    std::memcpy(&shared[(kSharedMisc + 2) * 4 + 0], vp.ndc_offset, 8);
    for (uint32_t i = 0; i < 16; ++i) {
      shared[kSharedInputRemap * 4 + i] = 0xFFF;
    }
    std::memcpy(&shared[kSharedLoops * 4], regs.LoopConstants(), 32 * 4);
    std::memcpy(&shared[kSharedFetchCodes * 4], layout.fetch_codes, sizeof(layout.fetch_codes));
    if (vertex_export || pixel_export) {
      edram_.NoteShaderStores();
      BindMemExportWindow(regs, p.memexport_window, vertex_export, pixel_export, &shared[kSharedMemExport * 4]);
    }
    if (covered && shared_.submission == vk_.submitted_frames() && shared_.shared.buffer &&
        (split ? (!std::memcmp(shared_.shared_copy+128,shared+128,spanBytes) &&
                    !std::memcmp(shared_.shared_copy+256,shared+256,320+spanBytes)):
                  !std::memcmp(shared_.shared_copy + first_word,shared + first_word,compare_bytes))) {
      shared_block = shared_.shared;
    } else {
      if (!vk_.Allocate(kSharedUint4Count * 16, 256, shared_block)) {
        return kDrawFailed;
      }
      if(split){
        std::memcpy(shared_.shared_copy+128,shared+128,spanBytes);
        std::memcpy(shared_.shared_copy+256,shared+256,320+spanBytes);
      }else std::memcpy(shared_.shared_copy + first_word, shared + first_word, compare_bytes);
      shared_.compact = compact;
      shared_.uploaded_slots = used_slots;
      if (compact) {
        const auto* src = reinterpret_cast<const uint8_t*>(shared_.shared_copy);
        auto* dst = shared_block.data;
        // Align both writes to cache lines and keep unused gaps outside the read set.
        const uint32_t span = compact ? spanBytes : used_slots ? ((32u - __builtin_clz(used_slots) + 3u) & ~3u) * 16u : 0u;
        if (span) std::memcpy(dst + 512, src + 512, span);
        std::memcpy(dst + 1024, src + 1024, 320 + span);
      } else {
        std::memcpy(shared_block.data, shared_.shared_copy, sizeof(shared));
      }
      shared_.shared = shared_block;
      shared_.submission = vk_.submitted_frames();
    }
    shared_.inputs = inputs;
    shared_.inputs_valid = !vertex_export && !pixel_export;
  }

  record_start_ = BackTicks();
  phase_ticks_[kPhaseShared] += record_start_ - phase_start;
  gpu::Commands gpu(vk_);
#if defined(MW12_DEKO3D)
  if (vk_.sync_each) {
    std::snprintf(vk_.label, sizeof(vk_.label), "draw: vs %016llX ps %016llX",
                  (unsigned long long)vertex_shader_.shader->resource_id,
                  (unsigned long long)(pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0));
  }
#endif
  // State already set in this command buffer is not set again.
  if (recorded_.submission != vk_.submitted_frames()) {
    recorded_ = RecordedState();
    recorded_.submission = vk_.submitted_frames();
  }
  if (recorded_.pipeline != pipeline) {
    gpu.BindGraphicsPipeline(pipeline);
    recorded_.pipeline = pipeline;
  }
  // Set 4: the constant blocks (a stream block of the ring thread) and the shared block (this frame's arena).
  if (!bindings_->BindUniforms(p.constants, p.vs_constants, p.ps_constants, shared_block.buffer,
                               uint32_t(shared_block.offset))) {
    return kDrawFailed;
  }
  const uint32_t bound_count = p.binding_count;
  bool same_bindings = bound_count && recorded_.vertex_count == bound_count;
  for (uint32_t b = 0; b < bound_count && same_bindings; ++b) {
    same_bindings = recorded_.vertex_buffers[b] == p.bindings[b].buffer &&
                    recorded_.vertex_offsets[b] == p.bindings[b].offset;
  }
  if (bound_count && !same_bindings) {
    for (uint32_t b = 0; b < bound_count; ++b) {
      recorded_.vertex_buffers[b] = p.bindings[b].buffer;
      recorded_.vertex_offsets[b] = p.bindings[b].offset;
    }
    gpu.BindVertexBuffers(bound_count, recorded_.vertex_buffers, recorded_.vertex_offsets);
    recorded_.vertex_count = bound_count;
  }
  const uint64_t bound_ticks = BackTicks();
  phase_ticks_[kPhaseBind] += bound_ticks - record_start_;
  VkViewport viewport{vp.x, vp.y, std::max(vp.width, 1.0f), std::max(vp.height, 1.0f), vp.min_depth,
                      vp.max_depth};
  // A handed-over depth target (Target::handover) is drawn into rows pass_y_offset_.. of its band image.
  VkViewport host_viewport = viewport;
  host_viewport.y += float(edram_.pass_y_offset());
  if (!recorded_.viewport_valid || std::memcmp(&recorded_.viewport, &host_viewport, sizeof(host_viewport)) != 0) {
    gpu.SetViewport(host_viewport);
    recorded_.viewport = host_viewport;
    recorded_.viewport_valid = true;
  }
  VkRect2D scissor{{std::min(sc.x0, int32_t(edram_.pass().width)), std::min(sc.y0, int32_t(edram_.pass().height))},
                   {uint32_t(std::clamp(sc.x1, sc.x0, int32_t(edram_.pass().width)) - std::min(sc.x0, int32_t(edram_.pass().width))),
                    uint32_t(std::clamp(sc.y1, sc.y0, int32_t(edram_.pass().height)) - std::min(sc.y0, int32_t(edram_.pass().height)))}};
  VkRect2D host_scissor = scissor;
  host_scissor.offset.y += int32_t(edram_.pass_y_offset());
  if (!recorded_.scissor_valid || std::memcmp(&recorded_.scissor, &host_scissor, sizeof(host_scissor)) != 0) {
    gpu.SetScissor(host_scissor);
    recorded_.scissor = host_scissor;
    recorded_.scissor_valid = true;
  }
  const float blend_constants[4] = {regs.Float(XE_GPU_REG_RB_BLEND_RED), regs.Float(XE_GPU_REG_RB_BLEND_GREEN),
                                    regs.Float(XE_GPU_REG_RB_BLEND_BLUE), regs.Float(XE_GPU_REG_RB_BLEND_ALPHA)};
  if (!recorded_.blend_valid || std::memcmp(recorded_.blend, blend_constants, sizeof(blend_constants)) != 0) {
    gpu.SetBlendConstants(blend_constants);
    std::memcpy(recorded_.blend, blend_constants, sizeof(blend_constants));
    recorded_.blend_valid = true;
  }
  // Xenos polygon offset: scale per slope and offset in depth units (as for D24).
  const float depth_bias[2] = {
      key.depth_bias ? regs.Float(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET) * float(1 << 24) : 0.0f,
      key.depth_bias ? regs.Float(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE) * (1.0f / 16.0f) : 0.0f};
  if (!recorded_.bias_valid || std::memcmp(recorded_.bias, depth_bias, sizeof(depth_bias)) != 0) {
    gpu.SetDepthBias(depth_bias[0], depth_bias[1]);
    std::memcpy(recorded_.bias, depth_bias, sizeof(depth_bias));
    recorded_.bias_valid = true;
  }
  const auto stencil = regs.Get<reg::RB_STENCILREFMASK>();
  const auto stencil_bf = regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
  const auto& back = depth_control.backface_enable ? stencil_bf : stencil;
  const uint32_t stencil_state[6] = {stencil.stencilref,  back.stencilref,          stencil.stencilmask,
                                     back.stencilmask,    stencil.stencilwritemask, back.stencilwritemask};
  if (!recorded_.stencil_valid || std::memcmp(recorded_.stencil, stencil_state, sizeof(stencil_state)) != 0) {
    gpu.SetStencil(stencil_state);
    std::memcpy(recorded_.stencil, stencil_state, sizeof(stencil_state));
    recorded_.stencil_valid = true;
  }
  phase_ticks_[kPhaseState] += BackTicks() - bound_ticks;

  if (record_template_capture_) {
    const auto mix = [](uint64_t& hash, uint64_t value) {
      hash = (hash ^ value) * 1099511628211ull;
    };
    uint64_t targets = 14695981039346656037ull;
    const auto add_target = [&](const Target* target) {
      mix(targets, target != nullptr);
      if (target) {
        mix(targets, target->base);
        mix(targets, target->guest_format);
        mix(targets, target->width);
        mix(targets, target->height);
      }
    };
    for (const auto* target : edram_.pass().color) {
      add_target(target);
    }
    add_target(edram_.pass().depth);
    mix(targets, edram_.pass_y_offset());
    uint64_t textures = 14695981039346656037ull;
    uint64_t bindings = textures;
    mix(textures, used_slots);
    mix(bindings, used_slots);
    for (uint32_t used = used_slots; used; used &= used - 1) {
      const uint32_t slot = std::countr_zero(used);
      const uint32_t* fetch = regs.FetchConstant(slot * 6);
      for (uint32_t word = 0; word < 6; ++word) {
        mix(textures, fetch[word]);
      }
      const auto& binding = slots[slot];
      mix(bindings, binding.image_2d);
      mix(bindings, binding.image_3d);
      mix(bindings, binding.image_cube);
      mix(bindings, binding.sampler);
      mix(bindings, std::bit_cast<uint32_t>(binding.inv_width));
      mix(bindings, std::bit_cast<uint32_t>(binding.inv_height));
      mix(bindings, std::bit_cast<uint32_t>(binding.uv_scale_x));
      mix(bindings, std::bit_cast<uint32_t>(binding.uv_scale_y));
    }
    const uint32_t flags = uint32_t(setup_hit) | (uint32_t(reuse_pipeline) << 1) |
                           (uint32_t(same_slots) << 2) | (uint32_t(shared_reused) << 3) |
                           (uint32_t(needs_upload || vertex_export || pixel_export || !setup_eligible) << 4) |
                           (uint32_t(draw.direct_indexed) << 5);
    REXLOG_INFO("[record-template] {} {} {} {} {} {} {} {:x} {:x} {:x} {:x} {} {} {}",
                frame_, back_seq_, edram_.pass_serial(), draw.ib_address, draw.ib_dwords, draw.ib_offset,
                reinterpret_cast<uintptr_t>(pipeline), targets, textures, bindings, flags, draw.index_base,
                draw.index_size, p.index_count);
    if (p.index_type && !(flags & 16)) {
      const auto buffer_id = [](gpu::BufferHandle buffer) -> uint64_t {
#if defined(MW12_DEKO3D)
        return buffer;
#else
        return reinterpret_cast<uintptr_t>(buffer);
#endif
      };
      uint64_t fixed = 14695981039346656037ull;
      for (float value : {host_viewport.x, host_viewport.y, host_viewport.width, host_viewport.height,
                          host_viewport.minDepth, host_viewport.maxDepth}) {
        mix(fixed, std::bit_cast<uint32_t>(value));
      }
      mix(fixed, uint32_t(host_scissor.offset.x));
      mix(fixed, uint32_t(host_scissor.offset.y));
      mix(fixed, host_scissor.extent.width);
      mix(fixed, host_scissor.extent.height);
      for (float value : blend_constants) mix(fixed, std::bit_cast<uint32_t>(value));
      for (float value : depth_bias) mix(fixed, std::bit_cast<uint32_t>(value));
      for (uint32_t value : stencil_state) mix(fixed, value);

      uint64_t vertices = 14695981039346656037ull;
      mix(vertices, bound_count);
      for (uint32_t b = 0; b < bound_count; ++b) {
        mix(vertices, buffer_id(p.bindings[b].buffer));
        mix(vertices, p.bindings[b].offset);
      }
      REXLOG_INFO("[record-template-inputs] {} {} {} {:x} {:x} {:x} {} {} {:x} {} {:x} {} {} {}",
                  frame_, back_seq_, vk_.submitted_frames(), fixed, vertices,
                  buffer_id(p.constants), p.vs_constants, p.ps_constants, buffer_id(shared_block.buffer),
                  shared_block.offset, buffer_id(p.index_buffer), p.index_offset, p.index_type, p.vertex_offset);
    }
  }

  // Ceiling test (diagnostic, live): everything is recorded but the draw command itself (no GPU work for geometry).
  const bool skip_gpu = kDrawDiagnostics &&
      (lean_ ? lean_cvars_.skip_gpu_draws : REXCVAR_GET(mw12_skip_gpu_draws));
  if (p.index_type) {
    if (!skip_gpu) {
      gpu.DrawIndexed(p.index_buffer, p.index_offset, p.index_type == 2, p.index_count, p.vertex_offset);
    }
  } else {
    const bool clear_shader = vertex_shader_.shader->resource_id == kClearVertexShader;
    // Direct3D's depth clear draw (a rectangle, z always written, stencil always replaced, nothing else bound):
    // a vkCmdClearAttachments of the rectangle it covers, mapped the way the host vertex shader maps it (NDC
    // scale/offset, then the viewport). The draw cost the console ~2.8 ms a frame (36 of them).
    bool cleared = false;
    VkClearRect clear_rect{};
    VkClearValue depth_clear{};
    gpu::Aspects depth_aspects = 0;
    uint32_t color_clears = 0;  // the colour attachments the clear writes (all of each)
    VkClearValue color_clear{};
    // What the clear draw does, if attachment clears can do all of it: depth written everywhere (z always) or left
    // alone, the stencil replaced with all bits or left alone, colour (its pixel shader passes the second fetch
    // through) written whole without blending to plain formats or left alone. The shadow cascades' and the
    // scene's colour clears were draws of ~0.03-0.6 ms each on the console (1.8 ms a frame).
    bool convertible = clear_shader && (p.flags & kDrawClearCorners) && p.index_count == 3 &&
                       (lean_ ? lean_cvars_.depth_clear_attachments : REXCVAR_GET(mw12_depth_clear_attachments)) &&
                       !(key.spec_constants & kSpecAlphaTest);
    if (convertible && edram_.pass().depth) {
      const auto stencil_mask = regs.Get<reg::RB_STENCILREFMASK>();
      if (depth_control.z_enable) {
        convertible &= depth_control.z_write_enable && depth_control.zfunc == xenos::CompareFunction::kAlways;
        depth_aspects |= gpu::kDepth;
      }
      if (depth_control.stencil_enable && stencil_mask.stencilwritemask) {
        convertible &= depth_control.stencilfunc == xenos::CompareFunction::kAlways &&
                       depth_control.stencilzpass == xenos::StencilOp::kReplace &&
                       stencil_mask.stencilwritemask == 0xFF &&
                       (!depth_control.backface_enable ||
                        (depth_control.stencilfunc_bf == xenos::CompareFunction::kAlways &&
                         depth_control.stencilzpass_bf == xenos::StencilOp::kReplace));
        depth_aspects |= gpu::kStencil;
      }
    }
    for (uint32_t i = 0; i < 4 && convertible; ++i) {
      const uint32_t mask = (key.write_masks >> (i * 4)) & 0xF;
      if (!edram_.pass().color[i] || !mask) {
        continue;
      }
      const uint32_t guest = edram_.pass().color[i]->guest_format;
      // Partial masks, blending, gamma (1) and fixed -32...32 (4, 5) targets stay draws.
      convertible &= mask == 0xF && !key.blend[i] && guest != 1 && guest != 4 && guest != 5 &&
                     (p.flags & kDrawClearColor) && pixel_shader_.shader &&
                     pixel_shader_.shader->resource_id == kClearPixelShader;
      color_clears |= 1u << i;
    }
    if (convertible) {
      std::memcpy(color_clear.color.float32, p.clear_color, sizeof(p.clear_color));
      {
        const auto stencil_mask = regs.Get<reg::RB_STENCILREFMASK>();
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        for (uint32_t v = 0; v < 3; ++v) {
          const float tx = viewport.x + (p.clear_corners[v][0] * vp.ndc_scale[0] + vp.ndc_offset[0] + 1.0f) * 0.5f *
                                            viewport.width;
          const float ty = viewport.y + (p.clear_corners[v][1] * vp.ndc_scale[1] + vp.ndc_offset[1] + 1.0f) * 0.5f *
                                            viewport.height;
          x0 = std::min(x0, tx);
          x1 = std::max(x1, tx);
          y0 = std::min(y0, ty);
          y1 = std::max(y1, ty);
        }
        // Pixels whose centres lie inside, within the scissor and the pass.
        const int32_t px0 = std::max(int32_t(std::ceil(x0 - 0.5f)), scissor.offset.x);
        const int32_t py0 = std::max(int32_t(std::ceil(y0 - 0.5f)), scissor.offset.y);
        const int32_t px1 = std::min({int32_t(std::ceil(x1 - 0.5f)), scissor.offset.x + int32_t(scissor.extent.width),
                                      int32_t(edram_.pass().width)});
        const int32_t py1 = std::min({int32_t(std::ceil(y1 - 0.5f)),
                                      scissor.offset.y + int32_t(scissor.extent.height), int32_t(edram_.pass().height)});
        float z = p.clear_corners[0][2];
        z = std::clamp(viewport.minDepth + z * (viewport.maxDepth - viewport.minDepth), 0.0f, 1.0f);
        depth_clear.depthStencil = {z, stencil_mask.stencilref & 0xFFu};
        clear_rect = {{{px0, py0}, {uint32_t(std::max(px1 - px0, 0)), uint32_t(std::max(py1 - py0, 0))}}, 0, 1};
      }
      cleared = true;
      ++stats_.depth_clear_attachments;
    }
    const auto apply_clear = [&](VkClearRect rect) {
      if (!rect.rect.extent.width || !rect.rect.extent.height) {
        return;
      }
      rect.rect.offset.y += int32_t(edram_.pass_y_offset());
      for (uint32_t i = 0; i < 4; ++i) {
        if (color_clears & (1u << i)) {
          gpu.ClearColorAttachment(i, color_clear, rect);
        }
      }
      if (depth_aspects) {
        gpu.ClearDepthStencilAttachment(depth_clear, rect, depth_aspects);
      }
    };
    if (cleared) {
      apply_clear(clear_rect);
    } else if (clear_shader && (p.flags & kDrawClearCorners) && !lean_) {
      // Diagnostics: each kind of clear draw left a draw, once (lean: not looked up).
      static std::unordered_set<uint64_t> logged;
      const uint64_t kind = (uint64_t(regs[XE_GPU_REG_RB_DEPTHCONTROL]) << 32) ^ (uint64_t(key.write_masks) << 8) ^
                            (pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0) ^
                            (uint64_t(p.flags & kDrawClearColor) << 60) ^ (key.blend[0] ? 1u : 0u);
      if (logged.size() < 24 && logged.insert(kind).second) {
        REXLOG_INFO("[mw12r] clear draw kept: depth control {:08X} stencil mask {:08X} write masks {:04X} blend "
                    "{:08X} colour {} ps {:016X} targets {} {} {} {} depth {} {}x{} indices {}",
                    regs[XE_GPU_REG_RB_DEPTHCONTROL], regs[XE_GPU_REG_RB_STENCILREFMASK], key.write_masks,
                    key.blend[0], (p.flags & kDrawClearColor) != 0,
                    pixel_shader_.shader ? pixel_shader_.shader->resource_id : 0,
                    edram_.pass().color[0] ? int32_t(edram_.pass().color[0]->guest_format) : -1,
                    edram_.pass().color[1] ? int32_t(edram_.pass().color[1]->guest_format) : -1,
                    edram_.pass().color[2] ? int32_t(edram_.pass().color[2]->guest_format) : -1,
                    edram_.pass().color[3] ? int32_t(edram_.pass().color[3]->guest_format) : -1, edram_.pass().depth != nullptr,
                    edram_.pass().width, edram_.pass().height, p.index_count);
      }
    }
    if (!cleared && !(skip_gpu && !clear_shader)) {
      gpu.Draw(p.index_count, p.first_vertex);
    }
    // Direct3D's clear draw clears the EDRAM, which every tile of predicated tiling starts from: the
    // clear is repeated at each tile's place (a pitch apart) across the target.
    Target* first = nullptr;
    for (Target* t : edram_.pass().color) {
      if (t && !first) first = t;
    }
    if (!first) first = edram_.pass().depth;
    if (clear_shader && first && first->tiled_pitch == pitch * sx) {
      const int32_t step = int32_t(pitch * sx);
      const int32_t current = int32_t(tile_x0 * sx);
      for (int32_t origin = 0; origin < int32_t(edram_.pass().width); origin += step) {
        const int32_t shift = origin - current;
        if (!shift) {
          continue;
        }
        VkViewport shifted_viewport = host_viewport;
        shifted_viewport.x += float(shift);
        gpu.SetViewport(shifted_viewport);
        VkRect2D shifted_scissor = scissor;
        const int32_t sx0 = std::clamp(scissor.offset.x + shift, 0, int32_t(edram_.pass().width));
        const int32_t sx1 = std::clamp(scissor.offset.x + int32_t(scissor.extent.width) + shift, 0,
                                       int32_t(edram_.pass().width));
        shifted_scissor.offset.x = sx0;
        shifted_scissor.extent.width = uint32_t(std::max(sx1 - sx0, 0));
        if (!shifted_scissor.extent.width) {
          continue;
        }
        if (cleared) {
          VkClearRect shifted_rect = clear_rect;
          const int32_t rx0 = std::max(clear_rect.rect.offset.x + shift, sx0);
          const int32_t rx1 = std::min(clear_rect.rect.offset.x + int32_t(clear_rect.rect.extent.width) + shift, sx1);
          shifted_rect.rect.offset.x = rx0;
          shifted_rect.rect.extent.width = uint32_t(std::max(rx1 - rx0, 0));
          apply_clear(shifted_rect);
          recorded_.viewport_valid = recorded_.scissor_valid = false;  // the shifted viewport was set above
          continue;
        }
        shifted_scissor.offset.y += int32_t(edram_.pass_y_offset());
        gpu.SetScissor(shifted_scissor);
        recorded_.viewport_valid = recorded_.scissor_valid = false;
        gpu.Draw(p.index_count, p.first_vertex);
      }
    }
    if (clear_shader && edram_.pass().depth && (p.flags & kDrawClearCorners)) {
      // A depth clear also clears whatever colour the game keeps in those EDRAM tiles.
      edram_.NoteDepthClear(regs, p.clear_corners);
    }
  }
  // A pass begun again during the draw (uploads, barriers) for the same targets: the setup still holds if its size is
  // the one the setup was derived with.
  if (cache.pass_serial != edram_.pass_serial()) {
    if (edram_.pass().active && edram_.pass().width == cache.pass_width && edram_.pass().height == cache.pass_height) {
      cache.pass_serial = edram_.pass_serial();
    }
  }
  ++stats_.draws;
  return kDrawn;
}

void Renderer::MemExportWindow(const Regs& regs, bool vertex, bool pixel, uint32_t window[2]) {
  // The window: every stream constant of the exporting stages (D3D passes eA in a constant).
  uint32_t begin = UINT32_MAX, end = 0;
  const auto scan = [&](const uint32_t* constants) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t base, bytes;
      if (StreamConstantWindow(constants + i * 4, base, bytes)) {
        begin = std::min(begin, base);
        end = std::max(end, base + bytes);
      }
    }
  };
  if (vertex) {
    scan(regs.VertexConstants());
  }
  if (pixel) {
    scan(regs.PixelConstants());
  }
  uint32_t size = 0;
  if (begin < end) {
    begin &= ~3u;
    size = std::min((end - begin + 3) & ~3u, kMaxMemExportWindow);
    static bool reported = false;
    if (end - begin > kMaxMemExportWindow && !reported) {
      reported = true;
      REXLOG_WARN("[mw12r] memory export window {:08X} of {} bytes clamped to {}", begin, end - begin, size);
    }
  }
  window[0] = size ? begin : 0;
  window[1] = size;
}

bool Renderer::BindMemExportWindow(const Regs& regs, const uint32_t window[2], bool vertex, bool pixel,
                                   uint32_t shared_window[4]) {
  const uint32_t begin = window[0];
  uint32_t size = window[1];
  // Without a window the shader still needs a buffer bound; its stores are then dropped (size 0).
  gpu::Context::Upload buffer;
  if (!vk_.AllocateReadback(std::max<uint32_t>(size, 256), 256, buffer)) {
    size = 0;
    if (!vk_.AllocateReadback(256, 256, buffer)) {
      return false;
    }
  }
  shared_window[0] = size ? begin : 0;
  shared_window[1] = size;
#if defined(MW12_DEKO3D)
  // The shaders store to the window by its GPU address (xenos_nir.cpp MemExport).
  const uint64_t window_gpu = buffer.buffer + buffer.offset;
  shared_window[2] = uint32_t(window_gpu);
  shared_window[3] = uint32_t(window_gpu >> 32);
#endif
  if (!bindings_->BindMemExport(buffer.buffer, buffer.offset, size)) {
    shared_window[0] = shared_window[1] = 0;
    return false;
  }
  if (!size) {
    return false;
  }
  if (!size) {
    return false;
  }
  // The light-list export writes 16 RGBA8 texels per tile, with 32 texels
  // of pitch. Distinguish its actual writes from the untouched padding.
  const uint32_t physical = begin & 0x1FFFFFFF;
  const uint32_t input = regs.FetchConstant(0)[1] & 0x1FFFF000u;
  const bool light_list = pixel && !vertex && physical == 0x1E8EC000u &&
                          input == 0x1E898000u && size == 880u * 128u &&
                          pixel_shader_.shader && pixel_shader_.shader->resource_id == 0x8000000000047398ull;
  // Sparse exports still need a snapshot of the exact bytes supplied to the GPU.
  const uint8_t* guest = memory_->TranslatePhysical(begin & 0x1FFFFFFF);
  // Copy directly into CPU-cached readback memory. Comparison for dense
  // lighting rows uses the destination at completion, not the pre-draw copy.
  std::memcpy(buffer.data, guest, size);
  rex::memory::Memory* memory = memory_;
  const gpu::Context* context = &vk_;
  const auto* result = reinterpret_cast<const uint32_t*>(buffer.data);
  const uint64_t sequence = stats_.memexport_draws;
  const int64_t dump_from = REXCVAR_GET(mw12_dump_memexport_from);
  const bool dump = int64_t(sequence) >= dump_from &&
                    int64_t(sequence) < dump_from + int64_t(REXCVAR_GET(mw12_dump_memexport));
  std::vector<uint32_t> snapshot;
  if (!light_list || dump) {
    snapshot.resize(size / 4);
    std::memcpy(snapshot.data(), buffer.data, size);
  }
  vk_.FlushUpload(buffer, size);
  TextureCache* textures = textures_.get();
  const std::string& never_far = REXCVAR_GET(mw12_tiles_never_far);
  const bool tiles = !never_far.empty() && never_far.find(fmt::format("{:08X}", begin & 0x1FFFFFFF)) != std::string::npos;
  AddPending([memory, context, buffer, result, begin, size, sequence, dump, textures, tiles, light_list,
              snapshot = std::move(snapshot)]() {
    context->InvalidateUpload(buffer, size);
    if (tiles) {
      // mw12_tiles_never_far: "far" tiles become near ones (the word reads the same in either byte order).
      auto* classes = const_cast<uint32_t*>(result);
      for (uint32_t i = 0; i < size / 4; ++i) {
        if ((i & 63) < 40 && classes[i] == 0) {
          classes[i] = 0xFF0000FFu;
        }
      }
    }
    auto* words = memory->TranslatePhysical<uint32_t*>(begin & 0x1FFFFFFF);
    uint32_t changed = 0, nonzero = 0;
    if (light_list) {
      // Only the first cache line of each two-line row belongs to this draw.
      // Compare against live output to preserve ordered A -> B -> A writes.
      for (uint32_t row = 0; row < size / 4; row += 32) {
        if (std::memcmp(words + row, result + row, 64) == 0) continue;
        for (uint32_t i = row; i < row + 16; ++i) {
          if (words[i] != result[i]) {
            words[i] = result[i];
            ++changed;
          }
        }
      }
    } else {
      for (uint32_t i = 0; i < size / 4; ++i) {
        if (result[i] != snapshot[i]) {
          words[i] = result[i];
          ++changed;
        }
      }
    }
    if (sequence < 24) {
      for (uint32_t i = 0; i < size / 4; ++i) nonzero += result[i] != 0;
    }
    if (changed) {
      textures->NotifyWritten(begin & 0x1FFFFFFF, size);
    }
    if (sequence < 24) {
      REXLOG_INFO("[mw12r] memory export {} applied: window {:08X} size {}: {} dwords changed, {} nonzero; first "
                  "{:08X} {:08X} {:08X} {:08X}",
                  sequence, begin, size, changed, nonzero, __builtin_bswap32(result[0]),
                  __builtin_bswap32(result[1]), __builtin_bswap32(result[2]), __builtin_bswap32(result[3]));
    }
    if (dump) {
      const std::string dir = REXCVAR_GET(mw12_dump_dir);
      std::filesystem::create_directories(dir);
      for (int pass = 0; pass < 2; ++pass) {
        const std::string path =
            fmt::format("{}/ours_{:03}_{:08X}_{}_{}.bin", dir, sequence, begin, size, pass ? "post" : "pre");
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
          std::fwrite(pass ? static_cast<const void*>(result) : static_cast<const void*>(snapshot.data()), 1, size, f);
          std::fclose(f);
        }
      }
    }
  }, true, begin & 0x1FFFFFFF, size);
  ++stats_.memexport_draws;
  stats_.memexport_bytes += size;
  static uint32_t logged = 0;
  if (logged < 16) {
    REXLOG_INFO("[mw12r] memory export draw: window {:08X} size {} (vs {} ps {}), texture 0 {:08X}", begin, size,
                vertex, pixel, ((regs.FetchConstant(0)[1] >> 12) & 0xFFFFF) << 12);
  }
  if (logged < 2) {
    REXLOG_INFO("[mw12r] the draws before memory export draw {}:", logged);
    LogDraws(logged ? 40 : 1200);
  }
  ++logged;
  return true;
}

}  // namespace mw12::render
