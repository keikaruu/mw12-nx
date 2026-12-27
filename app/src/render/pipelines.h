// MW12 renderer: graphics pipelines by key (module split 1 of docs/single-decode-plan.md step 6). Compiled on the
// record thread or a worker (mw12_async_pipelines), NIR / NAK for deko3d, the Vulkan pipeline cache kept on disk.
// The renderer asks for a pipeline by key; nothing else of it is visible.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <span>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/gpu.h"
#include "shader_library.h"

namespace mw12::render {

// A vertex attribute as the pipeline key holds it.
struct VertexAttribute {
  uint8_t binding;
  uint8_t pad;
  uint16_t offset;
  VkFormat format;
};

// Every run-time microcode seen, by type and hash: its library shader and vertex fetches (1,200 loads
// a frame, of a few hundred shaders), and for a vertex shader the vertex input they make: a binding per
// fetch constant, an attribute per fetch. Never changed once made (the record thread reads them).
struct LoadedShader {
  const ShaderLibrary::Shader* shader = nullptr;
  std::vector<ShaderLibrary::VertexFetch> fetches;
  uint32_t binding_count = 0, attribute_count = 0;
  uint32_t binding_constant[16] = {};  // fetch constant of each binding
  uint32_t binding_stride[16] = {};    // bytes
  int64_t binding_reach[16] = {};      // bytes a vertex's attributes reach past its start
  VertexAttribute attributes[16] = {};
  uint32_t fetch_codes[16] = {};  // the shared block's per-fetch decode words
  std::vector<uint32_t> code;     // the run-time microcode (guest byte order), kept when mw12_nir_shaders is set
  // The float constants that microcode reads, literals included (the NIR translation reads the literals from the
  // constant registers; the library bakes them in, so its window from the constant table leaves them out).
  uint64_t static_skip = 0;
  uint32_t gap_begin = 0, gap_end = 0;
  uint32_t code_constant_first = 0, code_constant_end = 256;
  // Pixel shaders: the colour targets (bit per RT 0..3) the microcode exports. The EDRAM keeps a target the shader
  // does not export; a host attachment left in the write mask gets undefined values instead (foliage G-buffer
  // shaders export 2 of the 4 bound targets).
  uint32_t color_targets_written = 0xF;
};


// Everything a graphics pipeline depends on. Zero-filled before use so it can be hashed as bytes.
struct ActiveShader {
  const ShaderLibrary::Shader* shader = nullptr;
  const LoadedShader* loaded = nullptr;
  uint32_t code_dwords = 0;
  uint64_t code_hash = 0;  // FNV-1a of the microcode dwords (as the logs name shaders)
  // Decoded from the run-time microcode (in loaded_shaders_, whose nodes are stable).
  std::span<const ShaderLibrary::VertexFetch> fetches;
};

// Everything a graphics pipeline depends on. Zero-filled before use so it can be hashed as bytes.
struct PipelineKey {
  const void* vertex_shader;
  const void* pixel_shader;  // nullptr: depth only
  uint32_t spec_constants;
  uint32_t texture_post;  // g_SpecTexturePost (constant_id 1, right after spec_constants): slots with conversions
  uint8_t topology, primitive_restart, cull_mode, front_face_cw;
  uint8_t depth_test, depth_write, depth_compare, stencil_test;
  uint32_t stencil_front, stencil_back;  // fail | pass << 3 | depth_fail << 6 | compare << 9
  uint8_t color_count, depth_bias, rect_list, depth_clamp;
  VkFormat color_formats[4];
  VkFormat depth_format;
  uint32_t blend[4];       // RB_BLENDCONTROL, 0 = blending off
  uint32_t write_masks;    // 4 bits per attachment
  uint8_t attribute_count, binding_count, pad2, pad3;
  struct Attribute {
    uint8_t binding;
    uint8_t pad;
    uint16_t offset;
    VkFormat format;
  } attributes[16];
  uint16_t strides[16];
  // Pipelines whose shaders are translated into NIR (mw12_nir_shaders; zero otherwise): the run-time microcode of
  // both stages and what the translation fixes as constants.
  const void* nir_vertex;  // LoadedShader
  const void* nir_pixel;   // LoadedShader, or nullptr
  uint16_t texture_conversions[32];  // sampler word bits 16-31 per slot
  uint32_t param_gen;                // pixel register for the position (SQ_CONTEXT_MISC), UINT32_MAX none
};

class PipelineCache {
 public:
  explicit PipelineCache(gpu::Context& context) : vk_(context) {}
  // bindings: the pipeline layout's owner (Vulkan); rect_list_gs: the Vulkan geometry shader of rectangle lists.
  // Reads the pipeline cache file (Vulkan).
  void Initialize(gpu::Bindings* bindings, VkShaderModule rect_list_gs);
  // Shaders translated into NIR sample by handle when the texture cache gives them (Vulkan on the Switch).
  void SetTextureHandles(bool handles) { texture_handles_ = handles; }
  // The pipeline of a key (fetch_codes: the vertex shader's 16 decode words); null while it compiles on the
  // worker or if it failed.
  gpu::PipelineHandle Get(const PipelineKey& key, const uint32_t* fetch_codes, uint64_t draw_position = 0);
  void LatchDrawTemplates(int mode, uint64_t frame);
  // At a swap: the cache file written in the background when pipelines were made and none is pending (2 minutes
  // apart at most once).
  void SaveIfDue();
  // Stops the worker, writes the cache file, releases what was made.
  void Shutdown();
  uint64_t created() const { return created_; }
  VkPipelineCache vk_cache() const { return pipeline_cache_; }

 private:
  struct DrawTemplate {
    uint64_t position = 0;
    uint64_t hash = 0;
    PipelineKey key{};
    gpu::PipelineHandle pipeline{};
  };
  static constexpr size_t kDrawTemplateCount = 2048;
  std::unique_ptr<DrawTemplate[]> draw_templates_;
  int draw_template_mode_ = 0;
  uint64_t draw_template_probes_ = 0, draw_template_hits_ = 0;
  uint64_t draw_template_verified_ = 0, draw_template_mismatches_ = 0;

  gpu::Context& vk_;
  gpu::Bindings* bindings_ = nullptr;
  VkShaderModule rect_list_gs_ = VK_NULL_HANDLE;
  bool texture_handles_ = false;
  uint64_t created_ = 0;
  VkShaderModule ShaderModule(const ShaderLibrary::Shader* shader);
  gpu::PipelineHandle CreatePipeline(const PipelineKey& key, VkShaderModule vertex_module, VkShaderModule pixel_module,
                                     const uint32_t* fetch_codes);
  void PipelineWorker();
  void SavePipelineCache(bool background = false);
  void WritePipelineCache(uint32_t count);
  std::thread pipeline_cache_saver_;
  std::atomic<bool> pipeline_cache_saver_done_{true};
#if defined(MW12_DEKO3D)
  // A deko3d pipeline and its two shaders (gpu::dk::Pipeline points at them); kept until shutdown.
  struct DekoPipeline {
    DkShader shaders[3]{};  // vertex, pixel, geometry (rect lists)
    gpu::dk::Pipeline pipeline;
  };
  std::vector<std::unique_ptr<DekoPipeline>> deko_pipelines_;  // pipeline_mutex_
  gpu::PipelineHandle CreateDekoPipeline(const PipelineKey& key, const gpu::PipelineState& state,
                                         const uint32_t* fetch_codes);
  // Compiled shaders kept between runs (cache_root/mw12_deko_shaders.bin): NAK takes ~150 ms a pipeline on the
  // console, which stalled frames whenever new pipelines appeared (every run, no cache before 2026-11-26).
  struct DiskShader {
    std::vector<uint8_t> control, code;
    uint16_t interpolators_read = 0;
    uint64_t outputs_written = 0;  // NirOutputsWritten (vertex shaders: the rect list geometry shader's input)
  };
  std::mutex disk_mutex_, disk_io_mutex_;
  std::vector<uint64_t> pending_disk_keys_;
  bool defer_disk_ = false;
  std::unordered_map<uint64_t, DiskShader> disk_shaders_;  // disk_mutex_
  FILE* disk_file_ = nullptr;                              // appended to; disk_mutex_
  uint64_t disk_hits_ = 0, disk_misses_ = 0;               // disk_mutex_
  void LoadDiskShaders();
  const DiskShader* FindDiskShader(uint64_t key);
  void StoreDiskShader(uint64_t key, const DiskShader& shader);
#endif
  std::unordered_map<const ShaderLibrary::Shader*, VkShaderModule> modules_;
  std::unordered_map<uint64_t, gpu::PipelineHandle> pipelines_;
  // Record-thread only. A template owns its key until Get replaces it or shutdown clears it.
  const DrawTemplate* last_template_ = nullptr;
  uint64_t last_pipeline_hash_ = 0;  // Get: the last key found compiled, and its pipeline
  gpu::PipelineHandle last_pipeline_{};
  alignas(8) unsigned char last_pipeline_key_[512] = {};  // that pipeline's key
  // Pipelines compiled by the worker thread: queued keys, finished ones (taken by Get).
  struct PipelineJob {
    uint64_t hash;
    std::vector<uint8_t> key;  // the PipelineKey (plain bytes: hashed as such)
    VkShaderModule vertex_module, pixel_module;
    std::array<uint32_t, 16> fetch_codes;
  };
  std::unordered_set<uint64_t> pipelines_pending_;
  std::mutex pipeline_mutex_;
  std::condition_variable pipeline_cv_;
  std::deque<PipelineJob> pipeline_jobs_;
  std::vector<std::pair<uint64_t, gpu::PipelineHandle>> pipelines_done_;
  decltype(pipelines_done_) completed_batch_;  // record thread only
  std::atomic<bool> pipelines_done_ready_{false};  // pipelines_done_ has entries: Get locks only then
  bool pipeline_worker_stop_ = false;
  std::thread pipeline_worker_;
  uint64_t pipelines_unsaved_ = 0;  // compiled since the cache was last written
  std::chrono::steady_clock::time_point pipeline_cache_saved_{};
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
};

}  // namespace mw12::render
