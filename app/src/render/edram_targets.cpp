// MW12 renderer: the EDRAM model's operations (module EdramTargets, see edram_targets.h).
//
// v1 keeps every render target and resolved image in VK_IMAGE_LAYOUT_GENERAL and separates passes,
// copies and sampling with full memory barriers (tracked: only where a later command depends on earlier work).

#include <algorithm>
#include <cctype>
#include <functional>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/system/xmemory.h>
#include <rex/graphics/pipeline/texture/util.h>

#include "edram_targets.h"
#include "draw_packet.h"
#include "gpu_results.h"
#include "guest_writeback.h"
#include "regs.h"
#include "shaders/depth_to_color_cs.h"
#include "switch_host.h"
#include "trace_addr.h"
#include "texture_cache.h"

REXCVAR_DECLARE(bool, mw12_depth_zcull);
REXCVAR_DECLARE(bool, mw12_barrier_narrow);
REXCVAR_DECLARE(bool, mw12_barrier_tracking);
REXCVAR_DECLARE(bool, mw12_gpu_profile_split);
REXCVAR_DECLARE(bool, mw12_depth_handover);
REXCVAR_DECLARE(bool, mw12_resolve_swap);
REXCVAR_DECLARE(bool, mw12_resolve_lazy_swap);
REXCVAR_DECLARE(bool, mw12_lazy_return);
REXCVAR_DECLARE(bool, mw12_resolve_part_swap);
REXCVAR_DECLARE(bool, mw12_depth_copy_engine);
REXCVAR_DECLARE(int32_t, mw12_resolve_readback_texels);
REXCVAR_DECLARE(bool, mw12_skip_resolve_writeback);
REXCVAR_DECLARE(std::string, mw12_resolve_writeback_list);
REXCVAR_DECLARE(bool, mw12_resolve_writeback_poison);
REXCVAR_DECLARE(bool, mw12_edge_pad_blit);

namespace mw12::render {

namespace {

uint32_t g_diag_resolves = 0;

// mw12_resolve_writeback_list parsed (record thread only; re-parsed when the string changes).
bool WritebackListed(uint32_t base) {
  static std::string text;
  static std::vector<uint32_t> bases;
  const std::string& now = REXCVAR_GET(mw12_resolve_writeback_list);
  if (now.empty()) {
    return true;
  }
  if (now != text) {
    text = now;
    bases.clear();
    // Tokens split by anything that is not a hex digit or 'x'; an optional 0x prefix; at most 8 digits (no throw).
    size_t i = 0;
    while (i < text.size()) {
      const auto token_char = [&](size_t k) {
        return std::isxdigit(static_cast<unsigned char>(text[k])) || text[k] == 'x' || text[k] == 'X';
      };
      while (i < text.size() && !token_char(i)) ++i;
      size_t j = i;
      while (j < text.size() && token_char(j)) ++j;
      std::string token = text.substr(i, j - i);
      if (token.size() > 2 && token[0] == '0' && (token[1] == 'x' || token[1] == 'X')) {
        token.erase(0, 2);
      }
      uint32_t value = 0;
      bool valid = !token.empty() && token.size() <= 8;
      for (char c : token) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) {
          valid = false;
          break;
        }
        value = (value << 4) | uint32_t(std::isdigit(static_cast<unsigned char>(c)) ? c - '0' : (std::tolower(c) - 'a' + 10));
      }
      if (valid) {
        bases.push_back(value & 0x1FFFFFFF);
      } else if (!token.empty()) {
        REXLOG_WARN("[mw12r] resolve writeback list: '{}' is not a hex address, ignored", token);
      }
      i = j;
    }
    REXLOG_INFO("[mw12r] resolve writeback list: {} destinations", bases.size());
  }
  return std::find(bases.begin(), bases.end(), base) != bases.end();
}

// A render target is what an EDRAM base holds in one format (as on the 360, passes of different pitches
// at the same base share it; a 1x pass at pitch 160 and a 4x one at pitch 80 cover the same samples).
// The EDRAM holds k_2_10_10_10_AS_10_10_10_10 and k_2_10_10_10_FLOAT_AS_16_16_16_16 exactly as
// k_2_10_10_10 and k_2_10_10_10_FLOAT (only resolves read them differently): the game draws a pass in
// both (MW12's lighting alternates formats 3 and 12 at one base), so they are one render target.
uint32_t BaseColorFormat(uint32_t format) {
  return format == 10 ? 2 : format == 12 ? 3 : format;
}

uint64_t TargetKey(bool depth, uint32_t base, uint32_t format) {
  if (!depth) {
    format = BaseColorFormat(format);
  }
  return (uint64_t(depth) << 63) | (uint64_t(base & 0xFFF) << 40) | (uint64_t(format & 0xF) << 32);
}

float Float7e3(uint32_t f10) {
  f10 &= 0x3FF;
  const uint32_t mantissa = f10 & 0x7F, exponent = f10 >> 7;
  return exponent ? std::ldexp(1.0f + float(mantissa) / 128.0f, int(exponent) - 3)
                  : std::ldexp(float(mantissa) / 128.0f, -2);
}

float Float20e4(uint32_t f24) {
  f24 &= 0xFFFFFF;
  const uint32_t mantissa = f24 & 0xFFFFF, exponent = f24 >> 20;
  return exponent ? std::ldexp(1.0f + float(mantissa) / 1048576.0f, int(exponent) - 15)
                  : std::ldexp(float(mantissa) / 1048576.0f, -14);
}

VkClearColorValue ClearColor(uint32_t guest_format, uint64_t value) {
  VkClearColorValue color{};
  switch (guest_format) {
    case 0:
    case 1:  // 8_8_8_8
      for (uint32_t j = 0; j < 4; ++j) color.float32[j] = float((value >> (j * 8)) & 0xFF) / 255.0f;
      break;
    case 2:
    case 10:  // 2_10_10_10
      for (uint32_t j = 0; j < 3; ++j) color.float32[j] = float((value >> (j * 10)) & 0x3FF) / 1023.0f;
      color.float32[3] = float((value >> 30) & 3) / 3.0f;
      break;
    case 3:
    case 12:  // 2_10_10_10_FLOAT (7e3)
      for (uint32_t j = 0; j < 3; ++j) color.float32[j] = Float7e3(uint32_t(value >> (j * 10)));
      color.float32[3] = float((value >> 30) & 3) / 3.0f;
      break;
    case 4:
    case 5:  // 16_16(_16_16): signed fixed
      for (uint32_t j = 0; j < 4; ++j)
        color.float32[j] = std::max(float(int16_t((value >> (j * 16)) & 0xFFFF)) / 32767.0f, -1.0f);
      break;
    case 6:
    case 7:  // 16 float
      for (uint32_t j = 0; j < 4; ++j)
        color.float32[j] = rex::xenos_half_to_float(uint16_t((value >> (j * 16)) & 0xFFFF));
      break;
    case 14: {
      const uint32_t bits = uint32_t(value);
      std::memcpy(&color.float32[0], &bits, 4);
    } break;
    case 15: {
      const uint32_t bits[2] = {uint32_t(value), uint32_t(value >> 32)};
      std::memcpy(&color.float32[0], bits, 8);
    } break;
    default:
      break;
  }
  return color;
}

}  // namespace

VkFormat EdramTargets::ColorTargetFormat(uint32_t guest_format) {
  switch (guest_format) {
    case 0:
    case 1:
      return VK_FORMAT_R8G8B8A8_UNORM;
    case 2:
    case 10:
      return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 3:
    case 12:
      return VK_FORMAT_R16G16B16A16_SFLOAT;  // 7e3 floats with more precision
    case 4:
      return VK_FORMAT_R16G16_SNORM;
    case 5:
      return VK_FORMAT_R16G16B16A16_SNORM;
    case 6:
      return VK_FORMAT_R16G16_SFLOAT;
    case 7:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 14:
      return VK_FORMAT_R32_SFLOAT;
    case 15:
      return VK_FORMAT_R32G32_SFLOAT;
    default:
      return VK_FORMAT_R8G8B8A8_UNORM;
  }
}

VkFormat EdramTargets::DepthTargetFormat(uint32_t guest_format) {
  return guest_format == 0 ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
}

Target* EdramTargets::FindTarget(bool depth, uint32_t base, uint32_t guest_format) {
  // Every draw looks its target up: the last answer is kept until a target is created or replaced (generation).
  const uint64_t key = TargetKey(depth, base, guest_format);
  if (key == find_memo_key_ && find_memo_generation_ == targets_generation_) {
    return find_memo_;
  }
  auto it = targets_.find(key);
  find_memo_key_ = key;
  find_memo_generation_ = targets_generation_;
  find_memo_ = it != targets_.end() ? it->second.get() : nullptr;
  return find_memo_;
}

void EdramTargets::DropLazy(Target* target) {
  if (target->lazy) {
    if (target->lazy->lazy_target == target) {
      target->lazy->lazy_target = nullptr;
    }
    target->lazy = nullptr;
  }
}

void EdramTargets::RestoreLazy(Target* target, const char* why) {
  Resolved* resolved = target->lazy;
  if (!resolved) {
    return;
  }
  {
    static uint32_t logged = 0;
    if (frame_ > 1500 && logged++ < 60) {
      REXLOG_INFO("[mw12r] lazy target base {} format {} {}x{} copied back: {}", target->base, target->guest_format,
                  target->width, target->height, why);
    }
  }
  if (resolved->lazy_target == target && resolved->version == target->lazy_version && resolved->image &&
      resolved->width >= target->width && resolved->height >= target->height) {
    end_reason_ = kEndLazy;
    EndPass();
    Barrier();
    gpu::Commands(vk_).CopyImage(resolved->image, target->image, gpu::kColor, 0, 0, 0, 0, target->width,
                                 target->height);
    if (vk_.crumbs_on()) vk_.Crumb("outside: lazy restore copy");
    BarrierAdd(barrier_read_, resolved->image);
    BarrierAdd(barrier_other_written_, target->image);
    ++stats_.lazy_restores;
  }
  DropLazy(target);
}

void EdramTargets::EndHandover(Target* target, bool keep_content) {
  Resolved* band = target->handover;
  if (!band) {
    return;
  }
  if (keep_content && band->image) {
    end_reason_ = kEndOther;
    EndPass();
    Barrier();
    const uint32_t width = std::min(target->width, band->width);
    const uint32_t height = std::min(target->height, band->height - target->handover_y);
    gpu::Commands(vk_).CopyImage(band->image, target->image, gpu::kDepthStencil, 0, int32_t(target->handover_y), 0,
                                 0, width, height);
    if (vk_.crumbs_on()) vk_.Crumb("outside: hand-over band copied back");
    BarrierAdd(barrier_read_, band->image);
    BarrierAdd(barrier_other_written_, target->image);
    ++stats_.handover_copies;
    if (auto guess = handover_guesses_.find(target->handover_key); guess != handover_guesses_.end()) {
      guess->second.failed = true;  // not drawn there next time
    }
  }
  band->handover_target = nullptr;
  target->handover = nullptr;
  target->handover_y = 0;
}

Target* EdramTargets::GetTarget(bool depth, uint32_t base, uint32_t guest_format, uint32_t width,
                                      uint32_t height) {
  if (!depth) {
    guest_format = BaseColorFormat(guest_format);
  }
  const uint64_t key = TargetKey(depth, base, guest_format);
  auto it = targets_.find(key);
  if (it != targets_.end() && it->second->width >= width && it->second->height >= height) {
    it->second->last_frame = frame_;
    it->second->last_use = ++use_counter_;
    return it->second.get();
  }
  // New, or larger than before: (re)created covering both sizes (height rounded up to a tile row),
  // keeping what was drawn.
  uint32_t new_width = width;
  uint32_t new_height = (height + 15) & ~15u;
  std::unique_ptr<Target> previous;
  if (it != targets_.end()) {
    if (pass_.active) {
      end_reason_ = kEndTarget;
    EndPass();
    }
    new_width = std::max(new_width, it->second->width);
    new_height = std::max(new_height, it->second->height);
    RestoreLazy(it->second.get(), "grown");  // its content is copied into the new image below
    EndHandover(it->second.get(), true);
    previous = std::move(it->second);
    targets_.erase(it);
  }
  auto target = std::make_unique<Target>();
  target->depth = depth;
  target->base = base;
  target->guest_format = guest_format;
  target->format = depth ? DepthTargetFormat(guest_format) : ColorTargetFormat(guest_format);
  target->width = new_width;
  target->height = new_height;
  gpu::ImageDesc image_info;
  image_info.format = target->format;
  image_info.width = new_width;
  image_info.height = new_height;
  // Depth targets without TRANSFER_DST: NVK gives only such depth images a ZCULL plane (hierarchical depth
  // culling, nvk_image.c), which every depth-tested pass used to go without.
  const bool zcull = depth && REXCVAR_GET(mw12_depth_zcull);
  image_info.usage = (depth ? gpu::usage::kDepthStencil : gpu::usage::kRender) | gpu::usage::kSampled |
                     gpu::usage::kCopySrc | (zcull ? 0u : gpu::usage::kCopyDst);
  if (!gpu::CreateImage(vk_, image_info, target->image, target->allocation)) {
    REXLOG_ERROR("[mw12r] cannot create a {}x{} render target", new_width, new_height);
    return nullptr;
  }
  gpu::ViewDesc view_info;
  view_info.format = target->format;
  view_info.aspects = depth ? gpu::kDepthStencil : gpu::kColor;
  gpu::CreateView(vk_, target->image, view_info, target->view);
  // GENERAL for its whole life (v1).
  const gpu::Aspects aspects = depth ? gpu::kDepthStencil : gpu::kColor;
  if (pass_.active) {
    end_reason_ = kEndTarget;
    EndPass();
  }
  gpu::Commands(vk_).InitializeImage(target->image, aspects);
  if (previous && zcull) {
    // Nothing can copy into a ZCULL depth image: a grown depth target starts empty (it happens when a larger use
    // of an EDRAM depth base first appears).
    static uint32_t logged = 0;
    if (logged++ < 8) {
      REXLOG_INFO("[mw12r] depth target base {} grown to {}x{}: its content is not carried over (ZCULL image)", base,
                  new_width, new_height);
    }
    gpu::DestroyViewLater(vk_, previous->view);
    gpu::DestroyImageLater(vk_, previous->image, previous->allocation);
    target->merged_width = previous->merged_width;
    previous.reset();
  }
  if (previous) {
    Barrier();
    gpu::Commands(vk_).CopyImage(previous->image, target->image, aspects, 0, 0, 0, 0, previous->width,
                                 previous->height);
    if (vk_.crumbs_on()) vk_.Crumb("outside: target grown copy");
    BarrierAdd(barrier_read_, previous->image);
    BarrierAdd(barrier_other_written_, target->image);
    target->merged_width = previous->merged_width;
    gpu::DestroyViewLater(vk_, previous->view);
    gpu::DestroyImageLater(vk_, previous->image, previous->allocation);
  }
  target->last_frame = frame_;
  target->last_use = ++use_counter_;
  ++stats_.targets;
  ++targets_generation_;
  REXLOG_INFO("[mw12r] target {} base {} format {} -> {}x{} (vk format {})", depth ? "depth" : "color", base,
              guest_format, new_width, new_height, uint32_t(target->format));
  Target* result = target.get();
  targets_.emplace(key, std::move(target));
  return result;
}

void EdramTargets::Barrier(int line) {
  ++stats_.barriers;
  if (!lean_) {  // lean: no map update per barrier (the by-line log stops)
    ++barrier_lines_[line];
    if ((stats_.barriers & 0xFFFF) == 0) {
      std::string lines;
      for (const auto& [l, n] : barrier_lines_) lines += fmt::format(" {}:{}", l, n);
      REXLOG_INFO("[mw12r] full barriers by line:{}", lines);
    }
  }
  gpu::Commands(vk_).PassBarrier(lean_ ? lean_cvars_.barrier_narrow : REXCVAR_GET(mw12_barrier_narrow),
                                 shader_stores_since_barrier_);
  shader_stores_since_barrier_ = false;
  if (vk_.crumbs_on() && !pass_.active) {
    char label[48];
    const auto end = fmt::format_to_n(label, sizeof(label) - 1, "outside: full barrier (line {} why {})", line,
                                      clear_barrier_why_);
    clear_barrier_why_ = 0;
    vk_.Crumb(std::string_view(label, end.size < sizeof(label) - 1 ? end.size : sizeof(label) - 1));
  }
  barrier_rop_written_.clear();
  barrier_other_written_.clear();
  barrier_read_.clear();
  barrier_texture_writes_ = textures_->gpu_writes();
}

bool EdramTargets::BarrierTracking() const {
  return lean_ ? lean_cvars_.barrier_tracking : REXCVAR_GET(mw12_barrier_tracking);
}

bool EdramTargets::BarrierTextureWrites() const { return textures_->gpu_writes() != barrier_texture_writes_; }

void EdramTargets::EndPass() {
  if (!pass_.active) {
    return;
  }
  ++pass_serial_;  // the setup cache's pass (BackDraw)
  ++stats_.pass_ends[end_reason_];
  end_reason_ = kEndOther;
  std::string profile_label;
  if (host_.EdramProfiling() && !host_.EdramProfileEndingPass()) {
    profile_label = "pass";
    for (const Target* t : pass_.color) {
      if (t) profile_label += fmt::format(" c{}/f{}", t->base, t->guest_format);
    }
    if (pass_.depth) profile_label += fmt::format(" z{}", pass_.depth->base);
    profile_label += fmt::format(" {}x{} {} draws", pass_.width, pass_.height, pass_draws_);
    if (REXCVAR_GET(mw12_gpu_profile_split)) {
      profile_label += fmt::format(" ps {:016X}", host_.EdramProfilePassPs());
    }
  }
  gpu::Commands(vk_).EndRendering();
  if (vk_.crumbs_on()) {
    // What the pass drew: its targets, size, draws and first pixel shaders.
    char label[120];
    size_t n = 0;
    const auto put = [&](std::string_view format, auto&&... args) {
      const auto r = fmt::format_to_n(label + n, sizeof(label) - 1 - n, fmt::runtime(format), args...);
      n = std::min(sizeof(label) - 1, n + r.size);
    };
    put("pass");
    for (const Target* t : pass_.color) {
      if (t) put(" c{}/f{}", t->base, t->guest_format);
    }
    if (pass_.depth) put(" z{}", pass_.depth->base);
    put(" {}x{}", pass_.width, pass_.height);
    for (uint32_t i = 0; i < pass_ps_count_; ++i) put(" ps {:016X}", pass_ps_[i]);
    put(" | {} draws", pass_draws_);  // after " | ": not part of the pass profile's key
    vk_.Crumb(std::string_view(label, n));
  }
  pass_ps_count_ = 0;
  ++stats_.passes;
  if (!pass_draws_) ++stats_.empty_passes;
  pass_.active = false;
  // Stamped once the pass has ended (deko3d: the profiler's barrier before a timestamp, inside a pass, hung the GPU).
  if (!profile_label.empty()) {
    host_.EdramStamp(std::move(profile_label));
  }
}

void EdramTargets::ClearTargetRect(Target* target, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                               const VkClearValue& value) {
  x0 = std::clamp<int32_t>(x0, 0, int32_t(target->width));
  x1 = std::clamp<int32_t>(x1, x0, int32_t(target->width));
  y0 = std::clamp<int32_t>(y0, 0, int32_t(target->height));
  y1 = std::clamp<int32_t>(y1, y0, int32_t(target->height));
  if (x1 == x0 || y1 == y0) {
    return;
  }
  const bool whole = x0 == 0 && y0 == 0 && uint32_t(x1) == target->width && uint32_t(y1) == target->height;
  if (target->lazy) {
    if (whole) {
      DropLazy(target);
    } else {
      RestoreLazy(target, "partly cleared");
    }
  }
  EndHandover(target, !whole);
  EndPass(kEndClear);
  if (vk_.crumbs_on()) vk_.Crumb("outside: before a clear's barrier");
  if (!BarrierTracking() || BarrierTextureWrites() || BarrierBeforeAttachment(target->image)) {
    // Which condition asked for it (pass profile label).
    clear_barrier_why_ = !BarrierTracking() ? 0 : BarrierTextureWrites() ? 1 : 2;
    Barrier();
  }
  BarrierAdd(barrier_rop_written_, target->image);
  gpu::Commands gpu(vk_);
  const gpu::ViewHandle color[4] = {target->depth ? VK_NULL_HANDLE : target->view};
  gpu.BeginRendering(color, target->depth ? target->view : VK_NULL_HANDLE, target->width, target->height);
  const VkClearRect rect{{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}}, 0, 1};
  if (target->depth) {
    gpu.ClearDepthStencilAttachment(value, rect);
  } else {
    gpu.ClearColorAttachment(0, value, rect);
  }
  gpu.EndRendering();
}

void EdramTargets::NoteDepthClear(const Regs& regs, const float corners[3][3]) {
  // A full clear writes depth and stencil everywhere (MW12's: z always, stencil always replaced).
  const auto depth_control = regs.Get<reg::RB_DEPTHCONTROL>();
  const auto stencil = regs.Get<reg::RB_STENCILREFMASK>();
  if (!depth_control.z_enable || !depth_control.z_write_enable ||
      depth_control.zfunc != xenos::CompareFunction::kAlways || !depth_control.stencil_enable ||
      depth_control.stencilfunc != xenos::CompareFunction::kAlways ||
      depth_control.stencilzpass != xenos::StencilOp::kReplace || stencil.stencilwritemask != 0xFF) {
    return;
  }
  // The rectangle's corners (ReadClearCorners): x, y (screen space) and z (the depth).
  float y0 = 1e30f, y1 = -1e30f, z = 0.0f;
  for (uint32_t v = 0; v < 3; ++v) {
    y0 = std::min(y0, corners[v][1]);
    y1 = std::max(y1, corners[v][1]);
    z = corners[v][2];
  }
  const uint32_t vte = regs[XE_GPU_REG_PA_CL_VTE_CNTL];
  if (vte & (1u << 4)) {
    z *= regs.Float(XE_GPU_REG_PA_CL_VPORT_ZSCALE);
  }
  if (vte & (1u << 5)) {
    z += regs.Float(XE_GPU_REG_PA_CL_VPORT_ZOFFSET);
  }
  const auto info = regs.Get<reg::RB_DEPTH_INFO>();
  const uint32_t depth24 = info.depth_format == xenos::DepthRenderTargetFormat::kD24S8
                               ? std::min<uint32_t>(uint32_t(double(std::clamp(z, 0.0f, 1.0f)) * 16777215.0 + 0.5),
                                                    0xFFFFFF)
                               : xenos::Float32To20e4(std::clamp(z, 0.0f, 2.0f), true);
  const uint32_t word = (depth24 << 8) | (stencil.stencilref & 0xFF);
  // The EDRAM tiles it covers: whole rows of the surface's pitch (32-bit samples, 80x16 per tile).
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t sx = surface.msaa_samples == xenos::MsaaSamples::k4X ? 2 : 1;
  const uint32_t sy = surface.msaa_samples != xenos::MsaaSamples::k1X ? 2 : 1;
  const uint32_t tiles_per_row = std::max<uint32_t>((uint32_t(surface.surface_pitch) * sx + 79) / 80, 1);
  const int32_t row0 = std::max(int32_t(std::floor(y0 + 0.5f)), 0) * int32_t(sy) / 16;
  const int32_t row1 = (std::max(int32_t(std::floor(y1 + 0.5f)), 0) * int32_t(sy) + 15) / 16;
  if (row1 <= row0) {
    return;
  }
  const uint32_t base = info.depth_base | (uint32_t(info.depth_base_bit_11) << 11);
  const uint32_t first = base + uint32_t(row0) * tiles_per_row;
  const uint32_t end = std::min<uint32_t>(base + uint32_t(row1) * tiles_per_row, 4096);
  edram_clears_.push_back({first, end, word, ++edram_sequence_});
  if (edram_clears_.size() > 256) {
    edram_clears_.pop_front();
  }
  if (host_.EdramCaptureLog()) {
    fmt::print(host_.EdramCaptureLog(),
               "  edram clear: tiles {}-{} word {:08X} (depth {:.6f}, stencil {:02X}; corners {},{},{} {},{},{} "
               "{},{},{}; first vertex {})\n",
               first, end, word, z, stencil.stencilref & 0xFF, corners[0][0], corners[0][1], corners[0][2],
               corners[1][0], corners[1][1], corners[1][2], corners[2][0], corners[2][1], corners[2][2],
               regs[XE_GPU_REG_VGT_INDX_OFFSET]);
  }
}

void EdramTargets::ApplyEdramClears(const Regs& regs, Target* target, std::vector<PendingClear>& out) {
  out.clear();
  if (target->edram_sequence >= edram_sequence_) {
    return;
  }
  const uint64_t seen = target->edram_sequence;
  target->edram_sequence = edram_sequence_;
  // This pass's layout of the target in the EDRAM: rows of the pitch, 80x16 32-bit or 40x16 64-bit
  // samples per tile.
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t sx = surface.msaa_samples == xenos::MsaaSamples::k4X ? 2 : 1;
  const uint32_t pitch_samples = uint32_t(surface.surface_pitch) * sx;
  const uint32_t format = target->guest_format;
  const bool wide = format == 5 || format == 7 || format == 15;
  const uint32_t tiles_per_row = std::max<uint32_t>((pitch_samples * (wide ? 2 : 1) + 79) / 80, 1);
  const uint32_t start = target->base, end = start + tiles_per_row * ((target->height + 15) / 16);
  // Newest first: rows a newer clear already covers are skipped (MW12 clears one EDRAM range up to a dozen times
  // in a row; each used to be a pass and a full GPU barrier of its own).
  // Reused vectors (newlib's malloc takes a global lock: a few allocations a pass showed in every thread's
  // profile on the console).
  std::vector<std::pair<int32_t, int32_t>>& covered = clear_covered_;
  std::vector<std::pair<int32_t, int32_t>>& parts = clear_parts_;
  std::vector<std::pair<int32_t, int32_t>>& left = clear_left_;
  covered.clear();
  for (auto it = edram_clears_.rbegin(); it != edram_clears_.rend(); ++it) {
    const EdramClear& clear = *it;
    if (clear.sequence <= seen) {
      break;  // the list is in sequence order
    }
    const uint32_t from = std::max(clear.first_tile, start), to = std::min(clear.end_tile, end);
    if (from >= to) {
      continue;
    }
    const int32_t y0 = int32_t((from - start) / tiles_per_row) * 16;
    const int32_t y1 = int32_t((to - start + tiles_per_row - 1) / tiles_per_row) * 16;
    VkClearValue value{};
    value.color = ClearColor(format, uint64_t(clear.word) | (uint64_t(clear.word) << 32));
    // The parts of [y0, y1) no newer clear covers.
    parts.assign(1, {y0, y1});
    for (const auto& [c0, c1] : covered) {
      left.clear();
      for (const auto& [p0, p1] : parts) {
        if (c1 <= p0 || c0 >= p1) {
          left.push_back({p0, p1});
          continue;
        }
        if (p0 < c0) left.push_back({p0, c0});
        if (c1 < p1) left.push_back({c1, p1});
      }
      parts.swap(left);
    }
    covered.push_back({y0, y1});
    const int32_t height = int32_t(target->height), width = int32_t(target->width);
    for (const auto& [p0, p1] : parts) {
      const int32_t r0 = std::clamp(p0, 0, height), r1 = std::clamp(p1, r0, height);
      if (r1 == r0) {
        continue;
      }
      // Predicated tiling: every tile of the screen starts from the same EDRAM.
      const bool tiled = target->tiled_pitch == pitch_samples && pitch_samples;
      for (uint32_t origin = 0; origin < (tiled ? target->width : 1u); origin += tiled ? pitch_samples : 1u) {
        const int32_t x0 = std::min(int32_t(origin), width);
        const int32_t x1 = std::clamp(int32_t(origin + pitch_samples), x0, width);
        if (x1 > x0) {
          out.push_back({{{{x0, r0}, {uint32_t(x1 - x0), uint32_t(r1 - r0)}}, 0, 1}, value});
        }
      }
    }
    ++stats_.edram_clears;
    if (host_.EdramCaptureLog()) {
      fmt::print(host_.EdramCaptureLog(), "  edram clear applied: color base {} format {} rows {}-{} word {:08X}\n", target->base,
                 format, y0, y1, clear.word);
    }
  }
}

bool EdramTargets::BeginPassFor(const Regs& regs, uint32_t color_mask, bool depth_used, uint32_t width,
                            uint32_t height) {
  // The same render target registers, size and EDRAM clears as the last call while its pass is active: nothing
  // to look up (two calls a draw).
  EdramTargets::PassSignature signature{};
  for (uint32_t i = 0; i < 4; ++i) {
    signature.color_info[i] = ((color_mask >> (i * 4)) & 0xF) ? regs[kColorInfoRegisters[i]] : 0;
  }
  signature.depth_info = depth_used ? regs[XE_GPU_REG_RB_DEPTH_INFO] | 0x80000000u : 0;
  signature.color_mask = color_mask;
  signature.width = width;
  signature.height = height;
  signature.edram_sequence = edram_sequence_;
  signature.targets_generation = targets_generation_;
  if (pass_.active && std::memcmp(&signature, &pass_signature_, sizeof(signature)) == 0) {
    return true;
  }
  if (pass_.active) {
    const EdramTargets::PassSignature& old = pass_signature_;
    end_reason_ = std::memcmp(signature.color_info, old.color_info, sizeof(old.color_info)) != 0 ? kEndColorTargets
                  : signature.depth_info != old.depth_info                                     ? kEndDepthTarget
                  : signature.width != old.width || signature.height != old.height             ? kEndSize
                  : signature.color_mask != old.color_mask                                     ? kEndMask
                  : signature.edram_sequence != old.edram_sequence                             ? kEndEdram
                  : signature.targets_generation != old.targets_generation                     ? kEndGeneration
                                                                                               : kEndOther;
  }
  const uint64_t targets_start = host_.EdramTicks();
  std::array<Target*, 4> color{};
  for (auto& clears : pass_clears_) {
    clears.clear();
  }
  for (uint32_t i = 0; i < 4; ++i) {
    if (!((color_mask >> (i * 4)) & 0xF)) {
      continue;
    }
    const auto info = regs.Get<reg::RB_COLOR_INFO>(kColorInfoRegisters[i]);
    const uint32_t base = info.color_base | (uint32_t(info.color_base_bit_11) << 11);
    color[i] = GetTarget(false, base, uint32_t(info.color_format), width, height);
    if (!color[i]) {
      return false;
    }
    ApplyEdramClears(regs, color[i], pass_clears_[i]);
    if (color[i]->lazy) {
      // Cleared whole by the pending EDRAM clears (rows 0..height over the full width): nothing to copy back.
      std::vector<std::pair<int32_t, int32_t>>& rows = lazy_rows_;  // reused: no malloc a pass
      rows.clear();
      for (const PendingClear& c : pass_clears_[i]) {
        if (c.rect.rect.offset.x == 0 && c.rect.rect.extent.width >= color[i]->width) {
          rows.push_back({c.rect.rect.offset.y, c.rect.rect.offset.y + int32_t(c.rect.rect.extent.height)});
        }
      }
      std::sort(rows.begin(), rows.end());
      int32_t covered = 0;
      for (const auto& [r0, r1] : rows) {
        if (r0 <= covered) covered = std::max(covered, r1);
      }
      if (covered >= int32_t(color[i]->height)) {
        DropLazy(color[i]);
      } else {
        RestoreLazy(color[i], "drawn into, not cleared whole");
      }
    }

  }
  Target* depth = nullptr;
  if (depth_used) {
    const auto info = regs.Get<reg::RB_DEPTH_INFO>();
    const uint32_t base = info.depth_base | (uint32_t(info.depth_base_bit_11) << 11);
    depth = GetTarget(true, base, uint32_t(info.depth_format), width, height);
    if (!depth) {
      return false;
    }
    // Depth hand-over (Target::handover): depth-only passes whose first draw clears the target whole go straight
    // into the band of the image the matching resolve wrote last frame; anything else gets the content back first.
    bool any_color = false;
    for (Target* t : color) {
      any_color |= t != nullptr;
    }
    if (any_color || !(lean_ ? lean_cvars_.depth_handover : REXCVAR_GET(mw12_depth_handover))) {
      EndHandover(depth, true);
    } else if (draw_clear_bottom_) {
      // A clear from the first row: the content so far is not needed. Further clears of the same cascade (the
      // same resolve number) go on into the band; the next cascade's move on to its band.
      const uint32_t ordinal = depth->frame_resolves_frame == frame_ ? depth->frame_resolves : 0;
      const uint64_t guess_key = (uint64_t(depth->base) << 40) | (uint64_t(depth->guest_format) << 32) | ordinal;
      const auto guess = handover_guesses_.find(guess_key);
      if (depth->handover && depth->handover_key != guess_key) {
        EndHandover(depth, false);
      }
      if (!depth->handover && guess != handover_guesses_.end() && !guess->second.failed &&
          draw_clear_bottom_ >= guess->second.bottom) {
        const HandoverGuess& g = guess->second;
        const auto it = resolved_.find((uint64_t(g.dest) << 32) | uint32_t(g.format));
        Resolved* band = it != resolved_.end() ? it->second.get() : nullptr;
        if (band && band->depth && band->image && band->format == depth->format && !band->lazy_target &&
            !band->handover_target && band->width >= g.right && band->height >= g.band + g.bottom) {
          if (!band->attach_view) {
            gpu::ViewDesc view_info;
            view_info.format = band->format;
            view_info.aspects = gpu::kDepthStencil;
            gpu::CreateView(vk_, band->image, view_info, band->attach_view);
          }
          if (band->attach_view) {
            depth->handover = band;
            depth->handover_y = g.band;
            depth->handover_key = guess->first;
            band->handover_target = depth;
          }
        }
      }
    }
  }
  Resolved* const handover = depth ? depth->handover : nullptr;
  // The EDRAM clears go into the pass (attachment clears) where they lie inside its area; a part outside
  // it (rare) is cleared on its own first.
  const auto clears_inside = [&](uint32_t area_w, uint32_t area_h) {
    for (uint32_t i = 0; i < 4; ++i) {
      for (const PendingClear& c : pass_clears_[i]) {
        if (uint32_t(c.rect.rect.offset.x) + c.rect.rect.extent.width > area_w ||
            uint32_t(c.rect.rect.offset.y) + c.rect.rect.extent.height > area_h) {
          return false;
        }
      }
    }
    return true;
  };
  const auto record_clears = [&]() {
    gpu::Commands gpu(vk_);
    for (uint32_t i = 0; i < 4; ++i) {
      for (const PendingClear& c : pass_clears_[i]) {
        gpu.ClearColorAttachment(i, c.value, c.rect);
      }
      pass_clears_[i].clear();
    }
  };
  const uint64_t end_start = host_.EdramTicks();
  phase_ticks_[kPhasePassTargets] += end_start - targets_start;
  if (pass_.active && pass_.color == color && pass_.depth == depth && pass_handover_ == handover &&
      pass_.width >= width && pass_.height >= height && clears_inside(pass_.width, pass_.height)) {
    record_clears();
    pass_signature_ = signature;
    ++pass_serial_;
    return true;
  }
  EndPass();
  {
    // A barrier only when an attachment was sampled or written outside the render output units since the last one,
    // or the texture cache recorded uploads (they used to rely on this barrier).
    bool need = !BarrierTracking() || BarrierTextureWrites();
    for (Target* t : color) {
      need |= t && BarrierBeforeAttachment(t->image);
    }
    const gpu::ImageHandle depth_image = handover ? handover->image : depth ? depth->image : VK_NULL_HANDLE;
    need |= depth && BarrierBeforeAttachment(depth_image);
    if (need) {
      Barrier();
    }
    for (Target* t : color) {
      if (t) BarrierAdd(barrier_rop_written_, t->image);
    }
    if (depth) BarrierAdd(barrier_rop_written_, depth_image);
  }
  const uint64_t begin_start = host_.EdramTicks();
  phase_ticks_[kPhasePassEnd] += begin_start - end_start;
  // The render area: within every attachment.
  uint32_t area_w = width, area_h = height;
  for (Target* t : color) {
    if (t) {
      area_w = std::min(area_w, t->width);
      area_h = std::min(area_h, t->height);
    }
  }
  if (depth) {
    area_w = std::min(area_w, depth->width);
    area_h = std::min(area_h, depth->height);
  }
  if (handover) {
    // Drawn into its band: the area within that image (the draws are moved down by the band's rows).
    area_w = std::min(area_w, handover->width);
    area_h = std::min(area_h, handover->height - depth->handover_y);
  }
  if (!clears_inside(std::max(area_w, 1u), std::max(area_h, 1u))) {
    for (uint32_t i = 0; i < 4; ++i) {
      for (const PendingClear& c : pass_clears_[i]) {
        const VkRect2D& r = c.rect.rect;
        ClearTargetRect(color[i], r.offset.x, r.offset.y, r.offset.x + int32_t(r.extent.width),
                        r.offset.y + int32_t(r.extent.height), c.value);
      }
      pass_clears_[i].clear();
    }
  }
  gpu::ViewHandle color_views[4];
  for (uint32_t i = 0; i < 4; ++i) {
    color_views[i] = color[i] ? color[i]->view : VK_NULL_HANDLE;
  }
  if (vk_.crumbs_on()) {
    // The GPU work since the last breadcrumb that belongs to no pass (uploads, conversions, barriers): its own span.
    vk_.Crumb("outside passes: before a pass");
  }
  pass_handover_ = handover;
  pass_y_offset_ = handover ? depth->handover_y : 0;
  gpu::Commands(vk_).BeginRendering(color_views,
                                    handover ? handover->attach_view : depth ? depth->view : VK_NULL_HANDLE,
                                    std::max(area_w, 1u), std::max(area_h, 1u) + pass_y_offset_);
  record_clears();
  phase_ticks_[kPhasePassBegin] += host_.EdramTicks() - begin_start;
  pass_.color = color;
  pass_draws_ = 0;
  pass_.depth = depth;
  pass_.width = std::max(area_w, 1u);
  pass_.height = std::max(area_h, 1u);
  pass_.active = true;
  pass_signature_ = signature;
  ++pass_serial_;
  return true;
}

void EdramTargets::ReturnLazyOf(Resolved* resolved) {
  Target* target = resolved ? resolved->lazy_target : nullptr;
  if (!target) {
    return;
  }
  // MW12: the HDR scene target lent to its texture at the end of a frame; early in the next one the game resolves
  // a 512x128 rectangle into that memory, and the whole 1280x704 RGBA16F target was copied back for it (1.3 ms).
  if (!REXCVAR_GET(mw12_lazy_return) || target->lazy != resolved || resolved->version != target->lazy_version ||
      !resolved->image || resolved->width != target->width || resolved->height != target->height ||
      resolved->format != target->format) {
    RestoreLazy(target, "its image written");
    return;
  }
  std::swap(target->image, resolved->image);
  std::swap(target->allocation, resolved->allocation);
  std::swap(target->view, resolved->view);
  textures_->ReleaseGpuImage(resolved->serial);
  padded_.erase(resolved->serial);
  resolved->serial = ++resolved_serial_;
  resolved->written_right = resolved->written_bottom = 0;
  ++targets_generation_;
  DropLazy(target);
  ++stats_.lazy_returns;
}

Resolved* EdramTargets::GetResolved(uint32_t address, VkFormat format, uint32_t right, uint32_t bottom,
                                          bool depth, bool at_origin) {
  const auto destroy = [&](Resolved* old) {
    RestoreLazyOf(old);
    if (old->handover_target) EndHandover(old->handover_target, true);
    gpu::DestroyViewLater(vk_, old->attach_view);
    textures_->ReleaseGpuImage(old->serial);
    ReleaseDepthColor(old->serial);
    gpu::DestroyViewLater(vk_, old->view);
    gpu::DestroyImageLater(vk_, old->image, old->allocation);
  };
  const uint64_t key = (uint64_t(address) << 32) | uint32_t(format);
  // One current image per address (what textures there bind). An image of another format there stays for when
  // that format is resolved there again: MW12 reuses memory within a frame, and recreating the images every frame
  // cost an allocation and a GPU mapping each (and a VMA budget query every 30).
  // The entry itself stays (every path below sets it again): erasing and inserting it at each format switch was a
  // node freed and allocated per resolve, under newlib's malloc lock the game's threads also take.
  if (auto at = resolved_at_.find(address); at != resolved_at_.end() && at->second->key != key) {
    at->second->current = false;
    textures_->GpuImagesChangedAt(address);
  }
  auto it = resolved_.find(key);
  uint32_t width = right, height = bottom;
  std::unique_ptr<Resolved> previous;
  if (it != resolved_.end()) {
    Resolved* existing = it->second.get();
    if (at_origin ? existing->width == width && existing->height == height
                  : existing->width >= width && existing->height >= height) {
      if (!existing->current) {
        existing->current = true;
        resolved_at_[address] = existing;
        textures_->GpuImagesChangedAt(address);
      }
      return existing;
    }
    if (!at_origin) {
      // Growing: the earlier parts are copied into the new image.
      width = std::max(width, existing->width);
      height = std::max(height, existing->height);
      RestoreLazyOf(it->second.get());
      if (it->second->handover_target) EndHandover(it->second->handover_target, true);
      previous = std::move(it->second);
    } else {
      destroy(existing);
    }
    resolved_.erase(it);
    resolved_at_.erase(address);
  }
  textures_->GpuImagesChangedAt(address);  // a new image (or a larger one): bindings of its address change
  auto resolved = std::make_unique<Resolved>();
  resolved->key = key;
  resolved->serial = ++resolved_serial_;
  resolved->format = format;
  resolved->width = width;
  resolved->height = height;
  resolved->depth = depth;
  gpu::ImageDesc image_info;
  image_info.format = format;
  image_info.width = width;
  image_info.height = height;
  // Depth: also an attachment (the shadow cascades drawn straight into their band, Target::handover).
  image_info.usage = gpu::usage::kSampled | gpu::usage::kCopySrc | gpu::usage::kCopyDst |
                     (depth ? gpu::usage::kDepthStencil : gpu::usage::kRender);
  if (!gpu::CreateImage(vk_, image_info, resolved->image, resolved->allocation)) {
    resolved_at_.erase(address);
    return nullptr;
  }
  gpu::ViewDesc view_info;
  view_info.format = format;
  // Textures sample the depth of a resolved depth buffer.
  view_info.aspects = depth ? gpu::kDepth : gpu::kColor;
  gpu::CreateView(vk_, resolved->image, view_info, resolved->view);
  const gpu::Aspects aspects = depth ? gpu::kDepthStencil : gpu::kColor;
  gpu::Commands(vk_).InitializeImage(resolved->image, aspects);
  if (previous) {
    Barrier();
    gpu::Commands(vk_).CopyImage(previous->image, resolved->image, aspects, 0, 0, 0, 0, previous->width,
                                 previous->height);
    if (vk_.crumbs_on()) vk_.Crumb("outside: resolved image grown copy");
    BarrierAdd(barrier_read_, previous->image);
    BarrierAdd(barrier_other_written_, resolved->image);
    resolved->version = previous->version;
    resolved->written_right = previous->written_right;
    resolved->written_bottom = previous->written_bottom;
    destroy(previous.get());
  }
  Resolved* result = resolved.get();
  result->current = true;
  resolved_.emplace(key, std::move(resolved));
  resolved_at_[address] = result;
  stats_.resolved_images = resolved_.size();
  stats_.resolved_current = resolved_at_.size();
  stats_.cached_textures = textures_->texture_count();
  stats_.cached_gpu_views = textures_->gpu_view_count();
  return result;
}

void EdramTargets::Resolve(const Regs& regs, const DrawPacket& packet) {
  const auto control = regs.Get<reg::RB_COPY_CONTROL>();
  const auto window = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
  // The source: the latest target at that EDRAM base and format (any width).
  const bool depth_source = control.copy_src_select >= 4;
  uint32_t base, guest_format;
  if (depth_source) {
    const auto info = regs.Get<reg::RB_DEPTH_INFO>();
    base = info.depth_base | (uint32_t(info.depth_base_bit_11) << 11);
    guest_format = uint32_t(info.depth_format);
  } else {
    const auto info = regs.Get<reg::RB_COLOR_INFO>(kColorInfoRegisters[control.copy_src_select & 3]);
    base = info.color_base | (uint32_t(info.color_base_bit_11) << 11);
    guest_format = BaseColorFormat(uint32_t(info.color_format));
  }
  // The surface as this resolve sees it: sample counts scale pixels to samples (see BackDraw).
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t sx = surface.msaa_samples == xenos::MsaaSamples::k4X ? 2 : 1;
  const uint32_t sy = surface.msaa_samples != xenos::MsaaSamples::k1X ? 2 : 1;
  const uint32_t pitch = surface.surface_pitch;
  // The source: the target last drawn at that EDRAM base and format, preferring the one of this
  // pitch in samples.
  Target* source = nullptr;
  bool source_pitch_match = false;
  for (auto& [key, target] : targets_) {
    if (target->depth != depth_source || target->base != base || target->guest_format != guest_format) {
      continue;
    }
    // (A merged first tile of predicated tiling drew all the tiles: its target is that much wider.)
    const uint32_t tiles = (packet.flags & kDrawMergedFirstTile) ? std::max(packet.tiles_merge_count, 1u) : 1u;
    const bool pitch_match = target->width == pitch * sx * tiles;
    if (!source || (pitch_match && !source_pitch_match) ||
        (pitch_match == source_pitch_match && target->last_use > source->last_use)) {
      source = target.get();
      source_pitch_match = pitch_match;
    }
  }
  EndPass(kEndResolve);
  if (vk_.crumbs_on()) {
    vk_.Crumb("outside passes: before a resolve");
  }
  if (source) {
    RestoreLazy(source, "resolved from");  // a resolve reads it
  }

  // The rectangle: the three vertices of the resolve draw (fetch constant 0, read by the ring thread), with the
  // half-pixel offset, aligned to 8 pixels and clamped to the scissor (the SDK's GetResolveInfo).
  const float* vertices = packet.resolve_vertices;
  const float half = regs.Get<reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero ? 0.5f : 0.0f;
  int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = INT32_MIN, y1 = INT32_MIN;
  for (uint32_t i = 0; i < 3; ++i) {
    const int32_t x = int32_t(std::floor(vertices[i * 2] + half + 0.5f));
    const int32_t y = int32_t(std::floor(vertices[i * 2 + 1] + half + 0.5f));
    x0 = std::min(x0, x);
    y0 = std::min(y0, y);
    x1 = std::max(x1, x);
    y1 = std::max(y1, y);
  }
  // Screen space (as draws): vertices given in EDRAM space (window offset off) are moved back; the
  // scissor (ComputeScissor) keeps the rectangle within the tile.
  if (!regs.Get<reg::PA_SU_SC_MODE_CNTL>().vtx_window_offset_enable) {
    x0 -= window.window_x_offset;
    x1 -= window.window_x_offset;
    y0 -= window.window_y_offset;
    y1 -= window.window_y_offset;
  }
  {
    const auto tl = regs.Get<reg::PA_SC_WINDOW_SCISSOR_TL>();
    const auto br = regs.Get<reg::PA_SC_WINDOW_SCISSOR_BR>();
    int32_t sx0 = int32_t(tl.tl_x), sy0 = int32_t(tl.tl_y), sx1 = int32_t(br.br_x), sy1 = int32_t(br.br_y);
    if (tl.window_offset_disable) {
      sx0 -= window.window_x_offset;
      sx1 -= window.window_x_offset;
      sy0 -= window.window_y_offset;
      sy1 -= window.window_y_offset;
    }
    const int32_t tile_x0 = -int32_t(window.window_x_offset), tile_y0 = -int32_t(window.window_y_offset);
    sx0 = std::max(sx0, tile_x0);
    sy0 = std::max(sy0, tile_y0);
    sx1 = std::min(sx1, tile_x0 + int32_t(pitch));
    x0 = std::clamp(x0, sx0, std::max(sx1, sx0));
    x1 = std::clamp(x1, sx0, std::max(sx1, sx0));
    y0 = std::clamp(y0, sy0, std::max(sy1, sy0));
    y1 = std::clamp(y1, sy0, std::max(sy1, sy0));
  }
  // The first tile of predicated tiling drawn for all of them (--mw12_merge_tiles): its resolve copies (and clears)
  // all of them; the later tiles' are left out.
  if ((packet.flags & kDrawMergedFirstTile) && packet.tiles_merge_count > 1 && x1 >= int32_t(pitch)) {
    x1 = int32_t(pitch * packet.tiles_merge_count);
  }
  x0 = std::max(x0, 0) & ~7;
  y0 = std::max(y0, 0) & ~7;
  x1 = (std::max(x1, x0) + 7) & ~7;
  y1 = (std::max(y1, y0) + 7) & ~7;
  if (source) {
    x1 = std::min<int32_t>(x1, int32_t(source->width / sx));
    y1 = std::min<int32_t>(y1, int32_t(source->height / sy));
  }
  const uint32_t width = uint32_t(std::max(x1 - x0, 0));
  const uint32_t height = uint32_t(std::max(y1 - y0, 0));

  const bool copy = control.copy_command != xenos::CopyCommand::kNull;
  host_.EdramNote(0, (uint32_t(depth_source) << 31) | (base << 8) | guest_format, uint32_t(x0) | (uint32_t(y0) << 16),
       uint32_t(x1) | (uint32_t(y1) << 16), regs[XE_GPU_REG_RB_COPY_DEST_BASE], regs[XE_GPU_REG_RB_COPY_DEST_INFO],
       regs[XE_GPU_REG_RB_COPY_CONTROL], regs[XE_GPU_REG_RB_DEPTH_CLEAR]);
  if (g_diag_resolves++ < 24) {
    REXLOG_INFO("[mw12r] resolve: {} base {} format {} -> source {} | rect {},{}-{},{} | command {} dest {:08X} "
                "pitch {:08X} info {:08X} | clear color {} depth {}",
                depth_source ? "depth" : "color", base, guest_format,
                source ? fmt::format("{}x{}", source->width, source->height) : std::string("NOT FOUND"), x0, y0,
                x1, y1, uint32_t(control.copy_command), regs[XE_GPU_REG_RB_COPY_DEST_BASE],
                regs[XE_GPU_REG_RB_COPY_DEST_PITCH], regs[XE_GPU_REG_RB_COPY_DEST_INFO],
                uint32_t(control.color_clear_enable), uint32_t(control.depth_clear_enable));
  }
  Resolved* written = nullptr;  // diagnostics (frame capture)
  bool lazy_swap = false;
  uint32_t written_dest = 0;
  const std::string source_description =
      !host_.EdramCaptureLog() ? std::string()
      : source      ? fmt::format("{}x{} vk{}", source->width, source->height, uint32_t(source->format))
                    : std::string("NOT FOUND");
  if (copy && source && width && height) {
    // The rectangle keeps its (screen) coordinates in the destination. Direct3D moves the destination
    // address so that the EDRAM origin of a tile of predicated tiling lands at the tile's place in the
    // texture: the texture itself starts that tiled offset earlier.
    uint32_t dest = regs[XE_GPU_REG_RB_COPY_DEST_BASE];
    const int32_t tile_x0 = -int32_t(window.window_x_offset), tile_y0 = -int32_t(window.window_y_offset);
    if (tile_x0 > 0 || tile_y0 > 0) {
      ResolveDestination probe;
      probe.format = uint32_t(regs.Get<reg::RB_COPY_DEST_INFO>().copy_dest_format);
      probe.depth = depth_source;
      const uint32_t element_bytes = std::max<uint32_t>(ResolveElementBytes(probe), 1);
      uint32_t log2_bpp = 0;
      while ((1u << (log2_bpp + 1)) <= element_bytes) ++log2_bpp;
      dest -= uint32_t(rex::graphics::texture_util::GetTiledOffset2D(
          std::max(tile_x0, 0), std::max(tile_y0, 0), regs.Get<reg::RB_COPY_DEST_PITCH>().copy_dest_pitch,
          log2_bpp));
    }
    // Grown, never shrunk: the tiles of predicated tiling resolve into one texture piece by piece, and
    // a smaller texture at the same address samples its part (the coordinates are scaled to it).
    // A band further down an image resolved before: the destination moved on by whole rows of 32x32 tiles and
    // its height shrunk by as much (the shadow atlas: three 1024x1024 cascades, resolved at rows 0, 1024 and
    // 2048 of one 1024x3072 texture). The band goes into that image, at its rows.
    const auto dest_pitch = regs.Get<reg::RB_COPY_DEST_PITCH>();
    int32_t band_rows = 0;
    const int32_t readback_texels = REXCVAR_GET(mw12_resolve_readback_texels);
    if (readback_texels >= 0 && uint64_t(width) * height > uint64_t(readback_texels)) {
      for (auto& [key, parent] : resolved_) {
        const uint32_t base = uint32_t(key >> 32);
        if (base >= dest || !parent->current || parent->depth != depth_source || parent->format != source->format ||
            parent->dest_pitch != dest_pitch.copy_dest_pitch || !parent->dest_bytes) {
          continue;
        }
        const uint32_t tile_row_bytes = 32 * ((parent->dest_pitch + 31) & ~31u) * parent->dest_bytes;
        const uint32_t offset = dest - base;
        if (offset % tile_row_bytes == 0 &&
            parent->dest_height == dest_pitch.copy_dest_height + (offset / tile_row_bytes) * 32) {
          band_rows = int32_t(offset / tile_row_bytes) * 32;
          dest = base;
          break;
        }
      }
    }
    const uint64_t copy_start = host_.EdramTicks();
    // Depth hand-over: a resolve into the band the target was drawn into has nothing to copy; one elsewhere takes
    // the content back into the target first. Where it went is the guess for this resolve of the next frame.
    bool handed_over = false;
    if (source->handover) {
      handed_over = depth_source && sx == 1 && sy == 1 && x0 == 0 && y0 == 0 &&
                    source->handover->key == ((uint64_t(dest) << 32) | uint32_t(source->format)) &&
                    uint32_t(band_rows) == source->handover_y;
      if (!handed_over) {
        EndHandover(source, true);
      }
    }
    if (depth_source) {
      if (source->frame_resolves_frame != frame_) {
        source->frame_resolves_frame = frame_;
        source->frame_resolves = 0;
      }
      const uint32_t ordinal = source->frame_resolves++;
      HandoverGuess& guess =
          handover_guesses_[(uint64_t(source->base) << 40) | (uint64_t(source->guest_format) << 32) | ordinal];
      if (guess.dest != dest || guess.band != uint32_t(band_rows)) {
        guess.failed = false;  // another destination: a new guess
      }
      guess.dest = dest;
      guess.format = source->format;
      guess.band = uint32_t(band_rows);
      guess.right = uint32_t(x1);
      guess.bottom = uint32_t(y1);
    }
    const bool merged = (packet.flags & kDrawMergedFirstTile) != 0;
    const bool readback_small = REXCVAR_GET(mw12_resolve_readback_texels) < 0 ||
                                uint64_t(width) * height <= uint64_t(REXCVAR_GET(mw12_resolve_readback_texels));
    // A resolve from the corner of a larger target that clears it right after (MW12's G-buffer: two of its targets
    // share their EDRAM base with a 16x880 pass, so they are 1280x880, and the resolves take 1280x704): the resolved
    // image is made the target's size (once), then the images trade places as for a whole resolve. The texture
    // samples its part (uv scale, edges padded). Not when the image holds more than this resolve writes.
    bool part_swap = REXCVAR_GET(mw12_resolve_part_swap) && REXCVAR_GET(mw12_resolve_swap) && !depth_source &&
                     sx == 1 && sy == 1 && !band_rows && x0 == 0 && y0 == 0 &&
                     (width < source->width || height < source->height) && control.color_clear_enable &&
                     (merged || source->tiled_pitch != pitch) && !readback_small;
    if (part_swap) {
      const auto existing = resolved_.find((uint64_t(dest) << 32) | uint32_t(source->format));
      part_swap = existing == resolved_.end() || (existing->second->written_right <= uint32_t(x1) &&
                                                  existing->second->written_bottom <= uint32_t(y1));
    }
    Resolved* resolved =
        GetResolved(dest, source->format, part_swap ? source->width : uint32_t(x1),
                    part_swap ? source->height : uint32_t(y1 + band_rows), depth_source, false);
    if (resolved) {
      ReturnLazyOf(resolved);  // its content is about to be replaced
      written = resolved;
      written_dest = dest;
      // The source was drawn into (usually since the last barrier: then it is needed), the destination may be
      // sampled or copied still.
      if (!BarrierTracking() || BarrierTextureWrites() || BarrierBeforeRead(source->image) ||
          BarrierBeforeTransferWrite(resolved->image)) {
        Barrier();
      }
      BarrierAdd(barrier_read_, source->image);
      BarrierAdd(barrier_other_written_, resolved->image);
      // A depth resolve copies the stencil too (copying it only where it is read saved no GPU time on the console,
      // nir55 A/B).
      const gpu::Aspects aspects = depth_source ? gpu::kDepth | gpu::kStencil : gpu::kColor;
      // A colour resolve of the whole target that clears the whole target right after (MW12's G-buffer and
      // scene targets): the images trade places instead of a copy (0.56 ms of GPU a 1280x704 copy on the console):
      // the resolved image takes the rendered one, the target the other, which the clear overwrites anyway.
      const bool whole = REXCVAR_GET(mw12_resolve_swap) && !depth_source && sx == 1 && sy == 1 && !band_rows &&
                         x0 == 0 && y0 == 0 && width == source->width && height == source->height &&
                         resolved->width == width && resolved->height == height &&
                         resolved->format == source->format && !resolved->depth && resolved->view &&
                         !(REXCVAR_GET(mw12_resolve_readback_texels) < 0 ||
                           uint64_t(width) * height <= uint64_t(REXCVAR_GET(mw12_resolve_readback_texels)));
      // Without a clear the target keeps its content in the EDRAM: it is lent to the resolved image (lazy) and
      // copied back only if the target is read before being cleared whole (the HDR scene target is cleared by
      // the next frame's EDRAM clears first: 1.1 ms of copy a frame on the console).
      lazy_swap = whole && !control.color_clear_enable && REXCVAR_GET(mw12_resolve_lazy_swap);
      const bool swap = (whole && lazy_swap) || REXCVAR_GET(mw12_resolve_swap) && !depth_source && sx == 1 && sy == 1 && !band_rows &&
                        x0 == 0 && y0 == 0 && width == source->width && height == source->height &&
                        resolved->width == width && resolved->height == height &&
                        resolved->format == source->format && control.color_clear_enable &&
                        (merged || source->tiled_pitch != pitch) && !resolved->depth && resolved->view &&
                        !(REXCVAR_GET(mw12_resolve_readback_texels) < 0 ||
                          uint64_t(width) * height <= uint64_t(REXCVAR_GET(mw12_resolve_readback_texels))) ||
                        part_swap && resolved->width == source->width &&
                        resolved->height == source->height && resolved->format == source->format &&
                        !resolved->depth && resolved->view;
      // Why this resolve copies (the first condition of a swap it misses), for the GPU pass profile's labels.
      {
        last_resolve_size_ = (width << 16) | height;
        last_resolve_source_ = (source->width << 16) | source->height;
        last_resolve_class_ =
            swap                                                                ? (lazy_swap ? "lazy-swap" : "swap")
            : depth_source                                                      ? "copy-depth"
            : sx != 1 || sy != 1                                                ? "copy-msaa"
            : band_rows                                                         ? "copy-band"
            : x0 != 0 || y0 != 0 || width != source->width || height != source->height ? "copy-part"
            : resolved->width != width || resolved->height != height            ? "copy-dest-size"
            : resolved->format != source->format                                ? "copy-format"
            : readback_small                                                    ? "copy-readback"
            : !control.color_clear_enable                                       ? "copy-noclear"
                                                                                : "copy-other";
      }
      if (swap) {
        std::swap(source->image, resolved->image);
        std::swap(source->allocation, resolved->allocation);
        std::swap(source->view, resolved->view);
        // Views of the old image (texture bindings) go; the image is a new one for the texture cache.
        textures_->ReleaseGpuImage(resolved->serial);
        padded_.erase(resolved->serial);
        resolved->serial = ++resolved_serial_;
        ++targets_generation_;  // passes naming the target's old view are stale
        ++(lazy_swap ? stats_.lazy_swaps : stats_.resolve_swaps);
      } else if (sx == 1 && sy == 1) {
#if defined(__SWITCH__)
        // Depth by the copy engine (mw12_depth_copy_engine): the 3D engine copies depth through a shader writing it.
        const bool depth_engine = depth_source && REXCVAR_GET(mw12_depth_copy_engine) && &nvk_switch_copias &&
                                  nvk_switch_copias.version == 1;
        const int32_t engine_mask = depth_engine ? __atomic_load_n(&nvk_switch_copias.motor, __ATOMIC_RELAXED) : 0;
        if (depth_engine && engine_mask >= 0) {
          __atomic_store_n(&nvk_switch_copias.motor, engine_mask | 4, __ATOMIC_RELAXED);
        }
#endif
        if (handed_over && resolved == source->handover) {
          ++stats_.handover_skips;  // drawn there already
        } else {
          gpu::Commands(vk_).CopyImage(source->image, resolved->image, aspects, x0, y0, x0,
                                       y0 + int32_t(band_rows), width, height);
        }
#if defined(__SWITCH__)
        if (depth_engine && engine_mask >= 0) {
          __atomic_store_n(&nvk_switch_copias.motor, engine_mask, __ATOMIC_RELAXED);
        }
#endif
      } else {
        // Multisampled: the samples of each pixel are a 2x1 / 2x2 block of the target. Averaging
        // resolves filter them (a 2:1 linear blit is the box filter); single-sample ones and depth
        // pick one.
        const auto sample_select = control.copy_sample_select;
        const bool average = !depth_source && (sample_select == xenos::CopySampleSelect::k01 ||
                                               sample_select == xenos::CopySampleSelect::k23 ||
                                               sample_select == xenos::CopySampleSelect::k0123);
        const int32_t src_rect[4] = {x0 * int32_t(sx), y0 * int32_t(sy), x1 * int32_t(sx), y1 * int32_t(sy)};
        const int32_t dst_rect[4] = {x0, y0 + int32_t(band_rows), x1, y1 + int32_t(band_rows)};
        gpu::Commands(vk_).BlitImage(source->image, resolved->image, aspects, src_rect, dst_rect, average);
      }
      ++resolved->version;
      textures_->GpuImageWritten(resolved->serial);
      if (swap) {
        resolved->written_right = uint32_t(x1);
        resolved->written_bottom = uint32_t(y1);
      } else {
        resolved->written_right = std::max(resolved->written_right, uint32_t(x1));
        resolved->written_bottom = std::max(resolved->written_bottom, uint32_t(y1 + band_rows));
      }
      if (lazy_swap) {
        source->lazy = resolved;
        source->lazy_version = resolved->version;
        resolved->lazy_target = source;
      }
      resolved->dest_info = regs[XE_GPU_REG_RB_COPY_DEST_INFO];
      if (!band_rows) {
        resolved->dest_pitch = dest_pitch.copy_dest_pitch;
        resolved->dest_height = dest_pitch.copy_dest_height;
      }
      {
        ResolveDestination layout;
        layout.format = uint32_t(regs.Get<reg::RB_COPY_DEST_INFO>().copy_dest_format);
        layout.depth = depth_source;
        resolved->dest_bytes = ResolveElementBytes(layout);
      }
      const int32_t readback_limit = REXCVAR_GET(mw12_resolve_readback_texels);
      if (readback_limit < 0 || uint64_t(width) * height <= uint64_t(readback_limit)) {
        const uint64_t readback_start = host_.EdramTicks();
        host_.EdramStamp("rcopy (resolve: barrier, copy)");
        if (vk_.crumbs_on()) vk_.Crumb("resolve step: barrier and copy");
        // A 1:1 copy that was not swapped: the source holds the same texels at the same place, and reading it
        // needs no barrier after the copy (both only read the source). Readbacks never swap.
        const bool from_source = !swap && sx == 1 && sy == 1 && !band_rows && REXCVAR_GET(mw12_barrier_tracking);
        ResolveToGuest(regs, *source, from_source ? source->image : resolved->image, dest, x0, y0, width, height);
        host_.EdramStamp("rreadback (resolve: readback copy)");
        if (vk_.crumbs_on()) vk_.Crumb("resolve step: readback copy");
        phase_ticks_[kPhaseResolveReadback] += host_.EdramTicks() - readback_start;
      }
    }
    phase_ticks_[kPhaseResolveCopy] += host_.EdramTicks() - copy_start;
  }
  // Clears of the resolved rectangle after the copy (in samples). They clear the EDRAM, which every
  // tile of predicated tiling starts from: repeated at each tile's place across a tiled target.
  const int32_t clear_x0 = x0 * int32_t(sx), clear_y0 = y0 * int32_t(sy);
  const int32_t clear_x1 = x1 * int32_t(sx), clear_y1 = y1 * int32_t(sy);
  const int32_t tile_origin = -int32_t(window.window_x_offset) * int32_t(sx);
  const auto ClearAtTiles = [&](Target* target, int32_t cx0, int32_t cy0, int32_t cx1, int32_t cy1,
                                const VkClearValue& value) {
    const int32_t step = int32_t(pitch * sx);
    // The first tile drawn for all (--mw12_merge_tiles): its clear must leave the other tiles' parts.
    const bool merged_first_tile = (packet.flags & kDrawMergedFirstTile) != 0;
    if (target->tiled_pitch != uint32_t(step) || step <= 0 || merged_first_tile) {
      ClearTargetRect(target, cx0, cy0, cx1, cy1, value);
      return;
    }
    for (int32_t origin = 0; origin < int32_t(target->width); origin += step) {
      ClearTargetRect(target, cx0 - tile_origin + origin, cy0, cx1 - tile_origin + origin, cy1, value);
    }
  };
  if (control.color_clear_enable && !depth_source && !source && clear_x1 > clear_x0 && clear_y1 > clear_y0) {
    // A clear before anything was drawn there: the EDRAM region exists all the same.
    source = GetTarget(false, base, guest_format, uint32_t(clear_x1), uint32_t(clear_y1));
  }
  if (control.color_clear_enable && !depth_source && source) {
    const uint64_t value =
        uint64_t(regs[XE_GPU_REG_RB_COLOR_CLEAR]) | (uint64_t(regs[XE_GPU_REG_RB_COLOR_CLEAR_LO]) << 32);
    VkClearValue clear{};
    clear.color = ClearColor(source->guest_format, value);
    const uint64_t clear_start = host_.EdramTicks();
    if (host_.EdramProfiling()) {
      host_.EdramStamp(fmt::format("rpre (resolve {} {}x{} of {}x{} dest {:08X}: its copy, before its color clear)",
                               last_resolve_class_, last_resolve_size_ >> 16, last_resolve_size_ & 0xFFFF,
                               last_resolve_source_ >> 16, last_resolve_source_ & 0xFFFF,
                               regs[XE_GPU_REG_RB_COPY_DEST_BASE]));
    }
    ClearAtTiles(source, clear_x0, clear_y0, clear_x1, clear_y1, clear);
    host_.EdramStamp("rclear (resolve: color clear)");
    phase_ticks_[kPhaseResolveClear] += host_.EdramTicks() - clear_start;
  }
  if (control.depth_clear_enable) {
    const auto info = regs.Get<reg::RB_DEPTH_INFO>();
    const uint32_t depth_base = info.depth_base | (uint32_t(info.depth_base_bit_11) << 11);
    Target* depth_target = nullptr;
    bool depth_pitch_match = false;
    for (auto& [key, target] : targets_) {
      if (!target->depth || target->base != depth_base || target->guest_format != uint32_t(info.depth_format)) {
        continue;
      }
      const uint32_t tiles = (packet.flags & kDrawMergedFirstTile) ? std::max(packet.tiles_merge_count, 1u) : 1u;
      const bool pitch_match = target->width == pitch * sx * tiles;
      if (!depth_target || (pitch_match && !depth_pitch_match) ||
          (pitch_match == depth_pitch_match && target->last_use > depth_target->last_use)) {
        depth_target = target.get();
        depth_pitch_match = pitch_match;
      }
    }
    if (!depth_target && clear_x1 > clear_x0 && clear_y1 > clear_y0) {
      depth_target = GetTarget(true, depth_base, uint32_t(info.depth_format), uint32_t(clear_x1), uint32_t(clear_y1));
    }
    if (depth_target) {
      const uint32_t value = regs[XE_GPU_REG_RB_DEPTH_CLEAR];
      VkClearValue clear{};
      clear.depthStencil.stencil = value & 0xFF;
      clear.depthStencil.depth = info.depth_format == xenos::DepthRenderTargetFormat::kD24S8
                                     ? float(value >> 8) / float(0xFFFFFF)
                                     : Float20e4(value >> 8);
      const uint64_t clear_start = host_.EdramTicks();
      host_.EdramStamp("rpre (resolve: before its depth clear)");
      ClearAtTiles(depth_target, clear_x0, clear_y0, clear_x1, clear_y1, clear);
      host_.EdramStamp("rclear (resolve: depth clear)");
      phase_ticks_[kPhaseResolveClear] += host_.EdramTicks() - clear_start;
    }
  }
  // No barrier after it: whatever uses the result barriers first (a draw begins a pass, BeginPassFor; the next
  // resolve's copy and readback, cube assembly, PadEdges, depth as colour, the swap's blit).
  ++stats_.resolves;
  if (host_.EdramCaptureLog()) {
    fmt::print(host_.EdramCaptureLog(),
               "r{} resolve {} base {} format {} msaa {} pitch {} rect {},{}-{},{} source {} | command {} sample {} "
               "dest {:08X} pitch {:08X} info {:08X}{} | clear color {} {:08X} {:08X} depth {} {:08X} | wo {:08X} bins {:X}\n",
               host_.EdramCaptureResolves(), depth_source ? "depth" : "color", base, guest_format,
               uint32_t(surface.msaa_samples), pitch, x0, y0, x1, y1, source_description,
               uint32_t(control.copy_command), uint32_t(control.copy_sample_select),
               regs[XE_GPU_REG_RB_COPY_DEST_BASE], regs[XE_GPU_REG_RB_COPY_DEST_PITCH],
               regs[XE_GPU_REG_RB_COPY_DEST_INFO],
               written && written_dest != regs[XE_GPU_REG_RB_COPY_DEST_BASE]
                   ? fmt::format(" (texture at {:08X})", written_dest)
                   : std::string(),
               uint32_t(control.color_clear_enable), regs[XE_GPU_REG_RB_COLOR_CLEAR],
               regs[XE_GPU_REG_RB_COLOR_CLEAR_LO], uint32_t(control.depth_clear_enable),
               regs[XE_GPU_REG_RB_DEPTH_CLEAR], regs[XE_GPU_REG_PA_SC_WINDOW_OFFSET], host_.EdramBinSelect());
    if (written) {
      host_.EdramCaptureImage(fmt::format("r{:03}_{:08X}", host_.EdramCaptureResolves(), written_dest), written->image, written->format,
                   written->width, written->height, written->depth);
    }
    ++host_.EdramCaptureResolves();
  }
}

void EdramTargets::ResolveToGuest(const Regs& regs, const Target& source, gpu::ImageHandle image, uint32_t dest_base,
                              int32_t x0, int32_t y0, uint32_t width, uint32_t height) {
  if (Traced(dest_base, std::max<uint32_t>(width * height * 16, 4096))) {
    REXLOG_INFO("[trace] resolve readback to {:08X} ({}x{} at {},{})", dest_base, width, height, x0, y0);
  }
  // Selective writeback (cpu-path-plan stage 5): destinations off mw12_resolve_writeback_list are not read back at
  // all (no copy, no guest write, no texture invalidation), or with mw12_resolve_writeback_poison get a constant
  // fill so any consumer of them shows wrong.
  const bool listed = WritebackListed(dest_base & 0x1FFFFFFF);
  const bool poison = !listed && REXCVAR_GET(mw12_resolve_writeback_poison);
  if (!listed && !poison) {
    ++stats_.resolve_readbacks_unlisted;
    return;
  }
  const auto info = regs.Get<reg::RB_COPY_DEST_INFO>();
  if (info.copy_dest_array) {
    static bool reported = false;
    if (!reported) {
      reported = true;
      REXLOG_WARN("[mw12r] resolve to a 3D / array destination {:08X}: not written to guest memory",
                  regs[XE_GPU_REG_RB_COPY_DEST_BASE]);
    }
    return;
  }
  const uint32_t bytes_per_texel = ReadbackBytesPerTexel(source.format);
  if (!bytes_per_texel) {
    return;
  }
  ResolveDestination dest;
  dest.base = dest_base;
  dest.pitch = regs.Get<reg::RB_COPY_DEST_PITCH>().copy_dest_pitch;
  dest.format = uint32_t(info.copy_dest_format);
  dest.endian = uint32_t(info.copy_dest_endian);
  dest.exp_bias = info.copy_dest_exp_bias;
  dest.swap = info.copy_dest_swap;
  dest.depth = source.depth;
  dest.depth_float = source.depth && source.guest_format != 0;
  // Texels, then (depth) the stencil plane.
  const VkDeviceSize texel_bytes = VkDeviceSize(width) * height * bytes_per_texel;
  const VkDeviceSize stencil_offset = (texel_bytes + 255) & ~VkDeviceSize(255);
  const VkDeviceSize total = source.depth ? stencil_offset + VkDeviceSize(width) * height : texel_bytes;
  gpu::Context::Upload buffer;
  if (!vk_.AllocateReadback(total, 256, buffer)) {
    return;
  }
  if (!BarrierTracking() || BarrierTextureWrites() || BarrierBeforeRead(image)) {
    Barrier();
  }
  BarrierAdd(barrier_read_, image);
  gpu::Commands gpu(vk_);
  gpu.CopyImageToBuffer(image, source.depth ? gpu::kDepth : gpu::kColor, x0, y0, width, height, buffer.buffer,
                        buffer.offset);
  if (source.depth) {
    gpu.CopyImageToBuffer(image, gpu::kStencil, x0, y0, width, height, buffer.buffer, buffer.offset + stencil_offset);
  }
  ++stats_.resolve_readbacks;
  static uint32_t logged = 0;
  if (logged++ < 32) {
    REXLOG_INFO("[mw12r] resolve readback: {} {}x{} at {},{} -> {:08X} pitch {} format {} endian {}",
                source.depth ? "depth" : "color", width, height, x0, y0, dest.base, dest.pitch, dest.format,
                dest.endian);
  }
  rex::memory::Memory* memory = memory_;
  const gpu::Context* context = &vk_;
  const VkFormat host_format = source.format;
  const uint8_t* data = buffer.data;
  const bool depth = source.depth;
  TextureCache* textures = textures_;
  AddPending([=]() {
    context->InvalidateUpload(buffer, total);
    if (poison) {
      std::memset(const_cast<uint8_t*>(data), 0xA5, size_t(total));  // the buffer is ours until the pending runs
    }
    if (!REXCVAR_GET(mw12_skip_resolve_writeback)) {
      WriteResolveToGuest(memory, dest, host_format, data, depth ? data + stencil_offset : nullptr, uint32_t(x0),
                          uint32_t(y0), width, height);
    }
    // The tiled destination spans whole 32x32 tiles from the rectangle's first row to its last.
    const uint32_t pitch_aligned = (dest.pitch + 31) & ~31u;
    const uint32_t bytes_per_texel = ResolveElementBytes(dest);
    const uint32_t first_row = uint32_t(y0) & ~31u, last_row = (uint32_t(y0) + height + 31) & ~31u;
    textures->NotifyWritten((dest.base & 0x1FFFFFFF) + first_row * pitch_aligned * bytes_per_texel,
                            (last_row - first_row) * pitch_aligned * bytes_per_texel);
  }, false);
}

Resolved* EdramTargets::ResolvedBySerial(uint64_t serial) {
  // Rebuilt when serials change (every swap resolve, tens a frame): a sorted vector reusing its memory. As an
  // unordered_map it freed and allocated a node per image each time, under newlib's malloc lock (~2-3 % of the
  // record thread on the console in town, with the lock contended by the game's threads).
  if (by_serial_stamp_ != resolved_serial_ || by_serial_size_ != resolved_.size()) {
    resolved_by_serial_.clear();
    for (auto& [key, resolved] : resolved_) {
      resolved_by_serial_.emplace_back(resolved->serial, resolved.get());
    }
    std::sort(resolved_by_serial_.begin(), resolved_by_serial_.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    by_serial_stamp_ = resolved_serial_;
    by_serial_size_ = resolved_.size();
  }
  const auto it = std::lower_bound(resolved_by_serial_.begin(), resolved_by_serial_.end(), serial,
                                   [](const auto& entry, uint64_t value) { return entry.first < value; });
  return it != resolved_by_serial_.end() && it->first == serial ? it->second : nullptr;
}

bool EdramTargets::PadEdges(uint64_t serial, uint32_t width, uint32_t height, bool record) {
  Resolved* image = ResolvedBySerial(serial);
  if (!image || image->depth || !width || !height || width > image->width || height > image->height ||
      (width == image->width && height == image->height)) {
    return false;
  }
  PaddedImage& padded = padded_[serial];
  if (padded.version == image->version && padded.width == width && padded.height == height) {
    return false;
  }
  if (!record) {
    return true;
  }
  RestoreLazyOf(image);
  // Seen on the bloom chain: the game draws a 20x11 downsample, the resolve copies 24x16 (aligned to 8) and the
  // blur that samples it as 20x11 with clamp read the bright EDRAM leftovers in columns 20-23 (Vulkan clamps at the
  // image's edge, not the texture's): a bright haze over the right ~15% of the screen.
  EndPass();
  gpu::Commands gpu(vk_);
  gpu.BarrierBeforeCopies();
  const auto copy = [&](int32_t sx, int32_t sy, int32_t dx, int32_t dy, uint32_t w, uint32_t h) {
    gpu.CopyImage(image->image, image->image, gpu::kColor, sx, sy, dx, dy, w, h);
    gpu.BarrierBetweenCopies();
    if (vk_.crumbs_on()) vk_.Crumb("outside: edge pad copy");
  };
  if (REXCVAR_GET(mw12_edge_pad_blit)) {
    // The last column stretched over the columns past the width, then the last row (corner included) over the
    // rows past the height: two nearest blits and one barrier between them. The doubling copies below took ~7
    // copies and as many barriers an image (console: ~98 a frame, 2.4 ms of GPU).
    const auto stretch = [&](int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1, int32_t dx0, int32_t dy0,
                             int32_t dx1, int32_t dy1) {
      const int32_t src_rect[4] = {sx0, sy0, sx1, sy1};
      const int32_t dst_rect[4] = {dx0, dy0, dx1, dy1};
      gpu.BlitImage(image->image, image->image, gpu::kColor, src_rect, dst_rect, false);
    };
    if (width < image->width) {
      stretch(int32_t(width - 1), 0, int32_t(width), int32_t(height), int32_t(width), 0, int32_t(image->width),
              int32_t(height));
      if (height < image->height) {
        gpu.BarrierBetweenCopies();
      }
    }
    if (height < image->height) {
      stretch(0, int32_t(height - 1), int32_t(image->width), int32_t(height), 0, int32_t(height),
              int32_t(image->width), int32_t(image->height));
    }
    if (vk_.crumbs_on()) vk_.Crumb("outside: edge pad blits");
  } else {
    // Columns past the width: copies of the last one, doubling (the block [width - 1, x) holds the edge texels).
    for (uint32_t x = width; x < image->width;) {
      const uint32_t n = std::min(x - (width - 1), image->width - x);
      copy(int32_t(width - 1), 0, int32_t(x), 0, n, height);
      x += n;
    }
    // Rows past the height, the whole width (the corner included).
    for (uint32_t y = height; y < image->height;) {
      const uint32_t n = std::min(y - (height - 1), image->height - y);
      copy(0, int32_t(height - 1), 0, int32_t(y), image->width, n);
      y += n;
    }
  }
  gpu.BarrierCopiesToShaders();
  padded = {image->version, width, height};
  ++stats_.edge_pads;
  return true;
}

bool EdramTargets::DepthAsColor(uint64_t depth_serial, bool convert, TextureCache::GpuImage* out) {
#if defined(MW12_DEKO3D)
  // deko3d: NVIDIA keeps D24S8 as (depth24 << 8) | stencil, the word Vulkan's compute pass builds, so the depth
  // image itself is sampled through an RGBA8 view (the texture cache makes its views in the format given here): no
  // GPU work. Float depth (D32 + S8, 64-bit texels) has no such alias and is not converted yet. Without this the
  // depth-derived passes (exposure, fog, depth of field) read the dummy texture and the tonemap went red/green.
  Resolved* depth = ResolvedBySerial(depth_serial);
  if (!convert || !depth || !depth->depth || depth->format != VK_FORMAT_D24_UNORM_S8_UINT) {
    return false;
  }
  DepthColor& color = depth_colors_[depth_serial];
  // A new depth image (grown, swapped) gets a new serial: the texture cache's views of the old one go. The image
  // the views were made of is kept in `allocation` (unused on deko3d; `image` stays null: nothing is owned).
  if (!color.serial || color.allocation != static_cast<void*>(depth->image)) {
    if (color.serial) {
      textures_->ReleaseGpuImage(color.serial);
    }
    color.serial = ++resolved_serial_;
    color.allocation = depth->image;
  }
  out->image = depth->image;
  out->format = VK_FORMAT_R8G8B8A8_UNORM;
  out->serial = color.serial;
  out->width = depth->width;
  out->height = depth->height;
  out->depth = false;
  return true;
#else
  Resolved* depth = ResolvedBySerial(depth_serial);
  if (!depth || !depth->depth) {
    return false;
  }
  auto it = depth_colors_.find(depth_serial);
  const bool stale = it == depth_colors_.end() || it->second.version != depth->version;
  if (!convert) {
    return stale;
  }
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  if (it == depth_colors_.end()) {
    DepthColor color;
    gpu::ImageDesc image_info;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.width = depth->width;
    image_info.height = depth->height;
    image_info.usage = gpu::usage::kSampled | gpu::usage::kStorage;
    if (!gpu::CreateImage(vk_, image_info, color.image, color.allocation)) {
      return false;
    }
    gpu::ViewDesc view_info;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    gpu::CreateView(vk_, color.image, view_info, color.storage_view);
    view_info.format = depth->format;
    view_info.aspects = gpu::kStencil;
    gpu::CreateView(vk_, depth->image, view_info, color.stencil_view);
    if (!depth_color_free_sets_.empty()) {
      color.set = depth_color_free_sets_.back();
      depth_color_free_sets_.pop_back();
    } else {
      VkDescriptorSetAllocateInfo allocate_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      allocate_info.descriptorPool = depth_color_pool_;
      allocate_info.descriptorSetCount = 1;
      allocate_info.pSetLayouts = &depth_color_set_layout_;
      fn.vkAllocateDescriptorSets(device, &allocate_info, &color.set);
    }
    if (!color.set || !color.storage_view || !color.stencil_view) {
      gpu::DestroyView(vk_, color.storage_view);
      gpu::DestroyView(vk_, color.stencil_view);
      gpu::DestroyImage(vk_, color.image, color.allocation);
      if (color.set) depth_color_free_sets_.push_back(color.set);
      return false;
    }
    const VkDescriptorImageInfo images[3] = {{VK_NULL_HANDLE, depth->view, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, color.stencil_view, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, color.storage_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = color.set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      writes[i].pImageInfo = &images[i];
    }
    fn.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
    EndPass();
    gpu::Commands(vk_).InitializeImage(color.image, gpu::kColor);
    color.serial = ++resolved_serial_;
    it = depth_colors_.emplace(depth_serial, color).first;
  }
  DepthColor& color = it->second;
  if (stale) {
    EndPass(kEndDepthColor);
    Barrier();
    const VkCommandBuffer cmd = vk_.command_buffer();
    fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, depth_color_pipeline_);
    fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, depth_color_layout_, 0, 1, &color.set, 0,
                               nullptr);
    const uint32_t push[3] = {depth->width, depth->height, depth->format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 1u : 0u};
    fn.vkCmdPushConstants(cmd, depth_color_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
    shader_stores_since_barrier_ = true;
    fn.vkCmdDispatch(cmd, (depth->width + 7) / 8, (depth->height + 7) / 8, 1);
    Barrier();
    if (vk_.crumbs_on()) vk_.Crumb("outside: depth as colour");
    color.version = depth->version;
    static uint32_t logged = 0;
    if (logged++ < 8) {
      REXLOG_INFO("[mw12r] depth {}x{} read as color (depth image {})", depth->width, depth->height, depth_serial);
    }
  }
  out->image = color.image;
  out->format = VK_FORMAT_R8G8B8A8_UNORM;
  out->serial = color.serial;
  out->width = depth->width;
  out->height = depth->height;
  out->depth = false;
  return true;
#endif
}

void EdramTargets::ReleaseDepthColor(uint64_t depth_serial) {
  auto it = depth_colors_.find(depth_serial);
  if (it == depth_colors_.end()) {
    return;
  }
  const DepthColor color = it->second;
  depth_colors_.erase(it);
  textures_->ReleaseGpuImage(color.serial);
  gpu::DestroyViewLater(vk_, color.storage_view);
  gpu::DestroyViewLater(vk_, color.stencil_view);
  if (color.set) vk_.DestroyLater([this, color]() { depth_color_free_sets_.push_back(color.set); });
  gpu::DestroyImageLater(vk_, color.image, color.allocation);
}

bool EdramTargets::CreateDepthColorPipeline(VkPipelineCache cache) {
#if defined(MW12_DEKO3D)
  (void)cache;
#else
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  // Depth read as color: depth, stencil -> RGBA8 words (compute).
  VkDescriptorSetLayoutBinding bindings[3]{};
  const VkDescriptorType types[3] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
  for (uint32_t i = 0; i < 3; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = types[i];
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  set_info.bindingCount = 3;
  set_info.pBindings = bindings;
  if (fn.vkCreateDescriptorSetLayout(device, &set_info, nullptr, &depth_color_set_layout_) != VK_SUCCESS) {
    return false;
  }
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
  VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layout_info.setLayoutCount = 1;
  layout_info.pSetLayouts = &depth_color_set_layout_;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push;
  if (fn.vkCreatePipelineLayout(device, &layout_info, nullptr, &depth_color_layout_) != VK_SUCCESS) {
    return false;
  }
  VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  module_info.codeSize = sizeof(depth_to_color_cs);
  module_info.pCode = depth_to_color_cs;
  VkShaderModule module = VK_NULL_HANDLE;
  if (fn.vkCreateShaderModule(device, &module_info, nullptr, &module) != VK_SUCCESS) {
    return false;
  }
  VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline_info.stage.module = module;
  pipeline_info.stage.pName = "main";
  pipeline_info.layout = depth_color_layout_;
  const VkResult result =
      fn.vkCreateComputePipelines(device, cache, 1, &pipeline_info, nullptr, &depth_color_pipeline_);
  fn.vkDestroyShaderModule(device, module, nullptr);
  if (result != VK_SUCCESS) {
    return false;
  }
  const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 512},
                                         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256}};
  VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool_info.maxSets = 256;
  pool_info.poolSizeCount = 2;
  pool_info.pPoolSizes = sizes;
  if (fn.vkCreateDescriptorPool(device, &pool_info, nullptr, &depth_color_pool_) != VK_SUCCESS) {
    return false;
  }
#endif
  return true;
}

void EdramTargets::Shutdown() {
  for (auto& [key, target] : targets_) {
    gpu::DestroyView(vk_, target->view);
    gpu::DestroyImage(vk_, target->image, target->allocation);
  }
  targets_.clear();
  for (auto& [key, resolved] : resolved_) {
    gpu::DestroyView(vk_, resolved->view);
    gpu::DestroyView(vk_, resolved->attach_view);
    gpu::DestroyImage(vk_, resolved->image, resolved->allocation);
  }
  resolved_.clear();
  resolved_at_.clear();
  for (auto& [serial, color] : depth_colors_) {
    gpu::DestroyView(vk_, color.storage_view);
    gpu::DestroyView(vk_, color.stencil_view);
    gpu::DestroyImage(vk_, color.image, color.allocation);
  }
  depth_colors_.clear();
#if !defined(MW12_DEKO3D)
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  if (depth_color_pipeline_) fn.vkDestroyPipeline(device, depth_color_pipeline_, nullptr);
  if (depth_color_pool_) fn.vkDestroyDescriptorPool(device, depth_color_pool_, nullptr);
  if (depth_color_layout_) fn.vkDestroyPipelineLayout(device, depth_color_layout_, nullptr);
  if (depth_color_set_layout_) fn.vkDestroyDescriptorSetLayout(device, depth_color_set_layout_, nullptr);
#endif
}

bool EdramTargets::LookupResolved(uint32_t address, bool inside, TextureCache::GpuImage& out) const {
  const auto fill = [&](const Resolved& resolved, uint32_t row_offset) {
    out.image = resolved.image;
    out.format = resolved.format;
    out.serial = resolved.serial;
    out.version = resolved.version;
    out.resolve_info = resolved.dest_info;
    out.width = resolved.width;
    out.height = resolved.height;
    out.depth = resolved.depth;
    out.row_offset = row_offset;
  };
  if (auto it = resolved_at_.find(address); it != resolved_at_.end()) {
    fill(*it->second, 0);
    return true;
  }
  if (!inside) {
    return false;
  }
  // An address inside an image, at a whole row of its 32x32 tiles (cube faces resolved one under
  // another into one texture): the images with a base below it, nearest first, up to 32 MB below (no resolved
  // image is that large).
  for (auto it = resolved_at_.lower_bound(address); it != resolved_at_.begin();) {
    --it;
    const uint32_t base = it->first;
    const Resolved* resolved = it->second;
    if (address - base > (32u << 20)) {
      break;
    }
    if (!resolved->current || !resolved->dest_pitch || !resolved->dest_bytes || resolved->depth) {
      continue;
    }
    const uint32_t tile_row_bytes = 32 * ((resolved->dest_pitch + 31) & ~31u) * resolved->dest_bytes;
    const uint32_t offset = address - base;
    if (offset % tile_row_bytes == 0 && (offset / tile_row_bytes) * 32 < resolved->height) {
      fill(*resolved, (offset / tile_row_bytes) * 32);
      return true;
    }
  }
  return false;
}

void EdramTargets::AddPending(std::function<void()> op, bool ordered, uint32_t begin, uint32_t length) {
  results_.Add(std::move(op), ordered, begin, length);
}

}  // namespace mw12::render
