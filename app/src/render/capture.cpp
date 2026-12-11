// MW12 renderer: frame capture for diagnostics (see renderer.h).
//
// --mw12_capture_frames (swap numbers) and --mw12_capture_heavy (counts of frames with 2000+ draws, the
// 3D scene) pick frames; each gets mw12_dump_dir/capture_f<frame>/ with:
//   draws.txt   every draw and resolve of the frame: shaders, render targets, depth/stencil, blend,
//               viewport, scissor and the textures the shaders read;
//   rNNN_*.raw  the image each resolve wrote, right after it (the result of every pass);
//   tex_*.raw   each texture loaded from guest memory that the frame read (base level, every layer);
//   end_*.raw   the render targets drawn in the frame and every resolved image, at the swap.
// tools/render_dump.py turns them into PNG and contact sheets. Every image waits for the GPU: the frame
// takes seconds.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>

#include "renderer.h"

REXCVAR_DEFINE_STRING(mw12_capture_vertex_shaders, "", "MW12",
                      "MW12 renderer: frame capture also writes the vertex data and vertex shader constants of "
                      "draws with these vertex shaders (hex resource ids, any separator)");

REXCVAR_DEFINE_STRING(mw12_capture_frames, "", "MW12",
                      "MW12 renderer: capture these frames (swap numbers, comma-separated) to "
                      "mw12_dump_dir/capture_f<frame>: every draw with its state and textures, the result of "
                      "every resolve, the textures read and the render targets at the swap (render_dump.py)");
REXCVAR_DEFINE_STRING(mw12_capture_heavy, "", "MW12",
                      "MW12 renderer: capture the frame that follows the Nth frame with 2000+ draws (the 3D "
                      "scene), for each N of this comma-separated list (see mw12_capture_frames)");
REXCVAR_DECLARE(std::string, mw12_dump_dir);

namespace mw12::render {

namespace {

constexpr uint64_t kHeavyFrameDraws = 2000;
constexpr uint32_t kMaxCapturedTextures = 1500;

bool ListContains(const std::string& list, uint64_t value) {
  size_t at = 0;
  while (at < list.size()) {
    size_t end = list.find(',', at);
    if (end == std::string::npos) {
      end = list.size();
    }
    const std::string item = list.substr(at, end - at);
    if (!item.empty() && std::strtoull(item.c_str(), nullptr, 10) == value) {
      return true;
    }
    at = end + 1;
  }
  return false;
}

// Texel blocks of a host format as copied to a buffer: block width in texels (1, or 4 for BC) and bytes.
bool FormatBlock(VkFormat format, uint32_t& block, uint32_t& bytes) {
  block = 1;
  switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_S8_UINT:
      bytes = 1;
      return true;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
      bytes = 2;
      return true;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
      bytes = 4;
      return true;
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
      bytes = 8;
      return true;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      bytes = 16;
      return true;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
      block = 4;
      bytes = 8;
      return true;
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
      block = 4;
      bytes = 16;
      return true;
    default:
      return false;
  }
}

}  // namespace

void Renderer::CaptureBegin() {
  // Called at every swap: counts the frames of the 3D scene.
  if (frame_draws_ >= kHeavyFrameDraws) {
    ++heavy_frames_;
  }
  frame_draws_ = 0;
  if (capture_log_) {
    return;
  }
  const std::string frames = REXCVAR_GET(mw12_capture_frames);
  const std::string heavy = REXCVAR_GET(mw12_capture_heavy);
  const bool by_frame = !frames.empty() && ListContains(frames, frame_ + 1);
  const bool by_heavy = !heavy.empty() && heavy_frames_ != heavy_captured_ && ListContains(heavy, heavy_frames_);
  if (!by_frame && !by_heavy) {
    return;
  }
  if (by_heavy) {
    heavy_captured_ = heavy_frames_;
  }
  capture_dir_ = fmt::format("{}/capture_f{}", REXCVAR_GET(mw12_dump_dir), frame_ + 1);
  std::error_code error;
  std::filesystem::create_directories(capture_dir_, error);
  capture_log_ = std::fopen((capture_dir_ + "/draws.txt").c_str(), "w");
  if (!capture_log_) {
    REXLOG_ERROR("[mw12r] capture: cannot write {}", capture_dir_);
    return;
  }
  capture_draws_ = capture_resolves_ = capture_textures_ = 0;
  capture_written_.clear();
  fmt::print(capture_log_,
             "frame {} (after {} frames of {}+ draws)\n"
             "Draws: dN outcome vs ps (? = not in the library: microcode hash) prim count source | edram mode, "
             "surface pitch and MSAA | render targets (base format mask, blend control) | depth target, "
             "RB_DEPTHCONTROL, stencil ref/mask (back) | color control, alpha ref | viewport scale/offset x y z, "
             "VTE, clip control, SC mode | scissor TL BR, window offset | textures slot:address/format/WxH(xD)"
             "/dimension/tiled/swizzle/endian/exp/mips, R = a resolved image at that address, F = written "
             "as tex_NNN\n",
             frame_ + 1, heavy_frames_, kHeavyFrameDraws);
  REXLOG_INFO("[mw12r] capturing frame {} to {}", frame_ + 1, capture_dir_);
}

void Renderer::CaptureDraw(const Regs& regs, const CommandStream::Draw& draw, const char* outcome) {
  if (!capture_log_) {
    return;
  }
  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  const auto mode = regs.Get<reg::RB_MODECONTROL>();
  if (mode.edram_mode == xenos::EdramMode::kCopy) {
    return;  // the resolve logs itself
  }
  const uint32_t index = capture_draws_++;
  std::string line = fmt::format(
      "d{} {} vs {}{:016X} ps {}{:016X} prim {} n {} {}", index, outcome, vertex_shader_.shader ? "" : "?",
      vertex_shader_.shader ? vertex_shader_.shader->resource_id : vertex_shader_.code_hash,
      pixel_shader_.shader ? "" : "?", pixel_shader_.shader ? pixel_shader_.shader->resource_id : pixel_shader_.code_hash,
      uint32_t(initiator.prim_type), uint32_t(initiator.num_indices),
      initiator.source_select == xenos::SourceSelect::kDMA
          ? (initiator.index_size == xenos::IndexFormat::kInt32 ? "idx32" : "idx16")
          : initiator.source_select == xenos::SourceSelect::kAutoIndex ? "auto" : "imm");
  if (initiator.source_select == xenos::SourceSelect::kDMA) {
    line += fmt::format(" @{:08X}", draw.index_base & 0x1FFFFFFF);  // the index buffer in guest memory
  }
  {
    const bool vertex_export = vertex_shader_.shader && vertex_shader_.shader->memexport;
    const bool pixel_export = pixel_shader_.shader && pixel_shader_.shader->memexport;
    if (vertex_export || pixel_export) {
      uint32_t window[2] = {};
      MemExportWindow(regs, vertex_export, pixel_export, window);
      line += fmt::format(" export {:08X}+{}", window[0] & 0x1FFFFFFF, window[1]);  // the memory export's range
    }
  }
  const auto surface = regs.Get<reg::RB_SURFACE_INFO>();
  line += fmt::format(" | mode {} pitch {} msaa {}", uint32_t(mode.edram_mode), uint32_t(surface.surface_pitch),
                      uint32_t(surface.msaa_samples));
  const uint32_t mask = regs[XE_GPU_REG_RB_COLOR_MASK] & 0xFFFF;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t rt_mask = (mask >> (i * 4)) & 0xF;
    if (!rt_mask || mode.edram_mode != xenos::EdramMode::kColorDepth) {
      continue;
    }
    const auto info = regs.Get<reg::RB_COLOR_INFO>(kColorInfoRegisters[i]);
    line += fmt::format(" | rt{} b{} f{} m{:X} exp {} bl {:08X}", i,
                        uint32_t(info.color_base) | (uint32_t(info.color_base_bit_11) << 11),
                        uint32_t(info.color_format), rt_mask, int32_t(info.color_exp_bias),
                        regs[kBlendControlRegisters[i]]);
  }
  const auto depth_control = regs.Get<reg::RB_DEPTHCONTROL>();
  if (depth_control.z_enable || depth_control.stencil_enable) {
    const auto info = regs.Get<reg::RB_DEPTH_INFO>();
    line += fmt::format(" | z b{} f{} zc {:08X} st {:08X}", uint32_t(info.depth_base) | (uint32_t(info.depth_base_bit_11) << 11),
                        uint32_t(info.depth_format), regs[XE_GPU_REG_RB_DEPTHCONTROL],
                        regs[XE_GPU_REG_RB_STENCILREFMASK]);
    if (depth_control.backface_enable) {
      line += fmt::format("/{:08X}", regs[XE_GPU_REG_RB_STENCILREFMASK_BF]);
    }
  } else {
    line += " | z -";
  }
  line += fmt::format(" | cc {:08X} aref {:.3f}", regs[XE_GPU_REG_RB_COLORCONTROL], regs.Float(XE_GPU_REG_RB_ALPHA_REF));
  line += fmt::format(" | vp {:.1f} {:.1f} {:.1f} {:.1f} {:.4f} {:.4f} vte {:08X} clip {:08X} sc {:08X}",
                      regs.Float(XE_GPU_REG_PA_CL_VPORT_XSCALE), regs.Float(XE_GPU_REG_PA_CL_VPORT_XOFFSET),
                      regs.Float(XE_GPU_REG_PA_CL_VPORT_YSCALE), regs.Float(XE_GPU_REG_PA_CL_VPORT_YOFFSET),
                      regs.Float(XE_GPU_REG_PA_CL_VPORT_ZSCALE), regs.Float(XE_GPU_REG_PA_CL_VPORT_ZOFFSET),
                      regs[XE_GPU_REG_PA_CL_VTE_CNTL], regs[XE_GPU_REG_PA_CL_CLIP_CNTL],
                      regs[XE_GPU_REG_PA_SU_SC_MODE_CNTL]);
  line += fmt::format(" | scissor {:08X} {:08X} wo {:08X} bins {:X}", regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL],
                      regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR], regs[XE_GPU_REG_PA_SC_WINDOW_OFFSET], bin_select_);
  if (uint32_t(initiator.prim_type) == 1) {
    line += fmt::format(" pointsize {:08X} minmax {:08X}", regs[XE_GPU_REG_PA_SU_POINT_SIZE],
                        regs[XE_GPU_REG_PA_SU_POINT_MINMAX]);
  }
  if (regs[XE_GPU_REG_PA_SC_VIZ_QUERY]) {
    line += fmt::format(" viz {:03X}", regs[XE_GPU_REG_PA_SC_VIZ_QUERY]);
  }
  // Direct3D's own shaders (executable containers: cube map filtering and the like) are driven by a few
  // constants: the first vertex shader constants.
  if (vertex_shader_.shader && (vertex_shader_.shader->resource_id >> 32) == 0x80000000u) {
    const float* c = reinterpret_cast<const float*>(regs.VertexConstants());
    line += " | vc";
    for (uint32_t i = 0; i < 6 * 4; ++i) {
      line += fmt::format("{}{:g}", i % 4 ? "," : " ", c[i]);
    }
  }
  // And their pixel shaders' (post-processing: DOF, motion blur): the first pixel shader constants.
  if (pixel_shader_.shader && (pixel_shader_.shader->resource_id >> 32) == 0x80000000u) {
    const float* c = reinterpret_cast<const float*>(regs.PixelConstants());
    line += " | pc";
    for (uint32_t i = 0; i < 6 * 4; ++i) {
      line += fmt::format("{}{:g}", i % 4 ? "," : " ", c[i]);
    }
  }
  // Textures the shaders read.
  uint32_t slots = vertex_shader_.shader ? vertex_shader_.shader->texture_slots : 0;
  if (pixel_shader_.shader && mode.edram_mode == xenos::EdramMode::kColorDepth) {
    slots |= pixel_shader_.shader->texture_slots;
  }
  struct ToWrite {
    uint32_t number, address, format;
    TextureCache::LoadedImage image;
  };
  std::vector<ToWrite> to_write;
  for (uint32_t slot = 0; slot < 32; ++slot) {
    if (!((slots >> slot) & 1)) {
      continue;
    }
    const uint32_t* fetch = regs.FetchConstant(slot * 6);
    xenos::xe_gpu_texture_fetch_t f;
    std::memcpy(&f, fetch, sizeof(f));
    if ((fetch[0] & 3) != 2) {
      line += fmt::format(" | t{}:not-a-texture {:08X}", slot, fetch[0]);
      continue;
    }
    const uint32_t address = uint32_t(f.base_address) << 12;
    uint32_t width = 0, height = 0, depth = 1;
    const char* dimension = "2d";
    switch (f.dimension) {
      case xenos::DataDimension::k1D:
        width = f.size_1d.width + 1;
        height = 1;
        dimension = "1d";
        break;
      case xenos::DataDimension::k2DOrStacked:
        width = f.size_2d.width + 1;
        height = f.size_2d.height + 1;
        depth = f.stacked ? f.size_2d.stack_depth + 1 : 1;
        dimension = f.stacked ? "stack" : "2d";
        break;
      case xenos::DataDimension::k3D:
        width = f.size_3d.width + 1;
        height = f.size_3d.height + 1;
        depth = f.size_3d.depth + 1;
        dimension = "3d";
        break;
      case xenos::DataDimension::kCube:
        width = f.size_2d.width + 1;
        height = f.size_2d.height + 1;
        depth = 6;
        dimension = "cube";
        line += fmt::format(" [fetch {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}]", fetch[0], fetch[1], fetch[2],
                            fetch[3], fetch[4], fetch[5]);
        break;
    }
    bool resolved = false;
    for (const auto& [key, image] : edram_.resolved()) {
      if (uint32_t(key >> 32) == address) {
        resolved = true;
      }
    }
    line += fmt::format(" | t{}:{:08X}/{}/{}x{}", slot, address, uint32_t(f.format), width, height);
    if (depth > 1) {
      line += fmt::format("x{}", depth);
    }
    line += fmt::format("/{}{}/s{:03X}/e{}/flt{}{}{}", dimension, f.tiled ? "/tiled" : "", uint32_t(f.swizzle),
                        uint32_t(f.endianness), uint32_t(f.mag_filter), uint32_t(f.min_filter),
                        uint32_t(f.mip_filter));
    if (f.exp_adjust) {
      line += fmt::format("/exp{}", int32_t(f.exp_adjust));
    }
    if (f.mip_max_level || f.mip_min_level) {
      line += fmt::format("/mips{}-{}{}", uint32_t(f.mip_min_level), uint32_t(f.mip_max_level),
                          f.packed_mips ? "p" : "");
    } else if (f.packed_mips) {
      line += "/packed";
    }
    if ((fetch[0] >> 2) & 0xFF) {
      line += fmt::format("/sign{:02X}", (fetch[0] >> 2) & 0xFF);
    }
    if (resolved) {
      line += "/R";
    }
    if (f.mip_address) {
      line += fmt::format("/mip{:08X}", uint32_t(f.mip_address) << 12);
    }
    TextureCache::LoadedImage loaded;
    if (textures_->Describe(fetch, loaded)) {
      const uint64_t handle = uint64_t(loaded.image);
      auto it = capture_written_.find(handle);
      if (it != capture_written_.end()) {
        line += fmt::format("/F{:03}", it->second);
      } else if (capture_textures_ < kMaxCapturedTextures) {
        const uint32_t number = capture_textures_++;
        capture_written_.emplace(handle, number);
        line += fmt::format("/F{:03}", number);
        to_write.push_back({number, address, uint32_t(f.format), loaded});
      }
    }
  }
  if (vertex_shader_.shader) {
    line += fmt::format(" | vfetch {}", vertex_shader_.fetches.size());
    for (const ShaderLibrary::VertexFetch& f : vertex_shader_.fetches) {
      line += fmt::format(" [vf{} @{:08X} off {} stride {} fmt {}]", f.fetch_constant,
                          regs.FetchConstant(f.fetch_constant * 2)[0] & 0x1FFFFFFC, f.offset_dwords * 4,
                          f.stride_dwords * 4, f.format);
    }
  }
  // Vertex data and vertex shader constants of chosen vertex shaders (--mw12_capture_vertex_shaders: hex
  // resource ids), for working out by hand what a draw computes (the sun visibility test and the lens flare).
  {
    const std::string wanted = REXCVAR_GET(mw12_capture_vertex_shaders);
    if (vertex_shader_.shader && !wanted.empty() &&
        wanted.find(fmt::format("{:016X}", vertex_shader_.shader->resource_id)) != std::string::npos) {
      const std::string stem = fmt::format("{}/vtx_d{}", capture_dir_, index);
      if (FILE* file = std::fopen((stem + "_vc.bin").c_str(), "wb")) {
        std::fwrite(regs.VertexConstants(), 4, 256 * 4, file);
        std::fclose(file);
      }
      if (initiator.source_select == xenos::SourceSelect::kDMA) {
        const uint32_t index_bytes =
            std::min<uint32_t>(initiator.num_indices * (initiator.index_size == xenos::IndexFormat::kInt32 ? 4 : 2),
                               1u << 20);
        if (FILE* file = std::fopen(fmt::format("{}_ib_{:08X}.bin", stem, draw.index_base & 0x1FFFFFFF).c_str(),
                                    "wb")) {
          std::fwrite(memory_->TranslatePhysical(draw.index_base & 0x1FFFFFFF), 1, index_bytes, file);
          std::fclose(file);
        }
      }
      std::vector<uint32_t> done;
      for (const ShaderLibrary::VertexFetch& f : vertex_shader_.fetches) {
        if (std::find(done.begin(), done.end(), f.fetch_constant) != done.end()) {
          continue;
        }
        done.push_back(f.fetch_constant);
        const uint32_t* fc = regs.FetchConstant(f.fetch_constant * 2);
        const uint32_t address = fc[0] & ~3u;
        const uint32_t bytes = std::min<uint32_t>(((fc[1] >> 2) & 0xFFFFFF) * 4, 1u << 20);
        if (FILE* file = std::fopen(
                fmt::format("{}_vf{}_{:08X}_e{}.bin", stem, f.fetch_constant, address, fc[1] & 3).c_str(), "wb")) {
          std::fwrite(memory_->TranslatePhysical(address), 1, bytes, file);
          std::fclose(file);
        }
      }
    }
  }
  fmt::print(capture_log_, "{}\n", line);
  for (const ToWrite& t : to_write) {
    CaptureImage(fmt::format("tex_{:03}_{:08X}_f{}", t.number, t.address, t.format), t.image.image,
                 t.image.format, t.image.width, t.image.height, false, t.image.layers, t.image.heap == 1,
                 t.image.levels);
  }
}

void Renderer::CaptureImage(const std::string& name, gpu::ImageHandle image, VkFormat format, uint32_t width,
                            uint32_t height, bool depth, uint32_t layers, bool volume, uint32_t levels) {
#if defined(MW12_DEKO3D)
  // Not on deko3d yet (the frame capture is a PC debugging tool).
  if (capture_log_) {
    fmt::print(capture_log_, "  (image {} not written: no capture on deko3d)\n", name);
  }
#else
  if (!capture_log_ || !image || !width || !height) {
    return;
  }
  struct Part {
    VkImageAspectFlags aspect;
    VkFormat format;
    uint32_t block, bytes;
    const char* suffix;
  };
  std::vector<Part> parts;
  if (depth) {
    parts.push_back({VK_IMAGE_ASPECT_DEPTH_BIT, format, 1, 4, ""});
    parts.push_back({VK_IMAGE_ASPECT_STENCIL_BIT, VK_FORMAT_S8_UINT, 1, 1, "_stencil"});
  } else {
    uint32_t block = 1, bytes = 0;
    if (!FormatBlock(format, block, bytes)) {
      fmt::print(capture_log_, "  (image {} not written: VkFormat {})\n", name, uint32_t(format));
      return;
    }
    parts.push_back({VK_IMAGE_ASPECT_COLOR_BIT, format, block, bytes, ""});
  }
  layers = std::max(layers, 1u);
  EnsureFrame();
  edram_.EndPass();
  edram_.Barrier();
  struct Copy {
    gpu::Context::Upload buffer;
    VkDeviceSize size;
    std::string path;
  };
  std::vector<Copy> copies;
  for (const Part& part : parts) {
    for (uint32_t level = 0; level < std::max(levels, 1u); ++level) {
      const uint32_t level_width = std::max(width >> level, 1u), level_height = std::max(height >> level, 1u);
      const uint32_t level_layers = volume ? std::max(layers >> level, 1u) : layers;
      const VkDeviceSize blocks_w = (level_width + part.block - 1) / part.block;
      const VkDeviceSize blocks_h = (level_height + part.block - 1) / part.block;
      const VkDeviceSize size = blocks_w * blocks_h * part.bytes * level_layers;
      gpu::Context::Upload buffer;
      if (size > gpu::Context::kArenaBlockSize || !vk_.AllocateReadback(size, 256, buffer)) {
        fmt::print(capture_log_, "  (image {} not written: {} bytes)\n", name, uint64_t(size));
        continue;
      }
      VkBufferImageCopy region{};
      region.bufferOffset = buffer.offset;
      region.imageSubresource = {part.aspect, level, 0, volume ? 1u : layers};
      region.imageExtent = {level_width, level_height, volume ? level_layers : 1u};
      vk_.fn().vkCmdCopyImageToBuffer(vk_.command_buffer(), image, VK_IMAGE_LAYOUT_GENERAL, buffer.buffer, 1,
                                      &region);
      copies.push_back({buffer, size,
                        fmt::format("{}/{}{}{}{}_{}x{}_vk{}.raw", capture_dir_, name, part.suffix,
                                    level ? fmt::format("_mip{}", level) : std::string(),
                                    level_layers > 1 ? fmt::format("_L{}", level_layers) : std::string(), level_width,
                                    level_height, uint32_t(part.format))});
    }
  }
  Flush(true);
  for (const Copy& copy : copies) {
    vk_.InvalidateUpload(copy.buffer, copy.size);
    if (std::FILE* f = std::fopen(copy.path.c_str(), "wb")) {
      std::fwrite(copy.buffer.data, 1, size_t(copy.size), f);
      std::fclose(f);
    }
  }
  EnsureFrame();
#endif
}

void Renderer::CaptureEnd(uint32_t frontbuffer, uint32_t width, uint32_t height) {
  if (!capture_log_) {
    return;
  }
  fmt::print(capture_log_, "swap: frontbuffer {:08X} {}x{} | {} draws, {} resolves, {} textures written\n",
             frontbuffer, width, height, capture_draws_, capture_resolves_, capture_textures_);
  std::fflush(capture_log_);
  DumpImages("end", capture_dir_);
  std::fclose(capture_log_);
  capture_log_ = nullptr;
  REXLOG_INFO("[mw12r] captured frame {}: {} draws, {} resolves, {} textures", frame_ + 1, capture_draws_,
              capture_resolves_, capture_textures_);
}

}  // namespace mw12::render
