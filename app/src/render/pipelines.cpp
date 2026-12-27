// See pipelines.h. Moved from renderer.cpp (module split 1); the bodies are unchanged but for member names.
#include "pipelines.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/logging.h>

#include "shader_stats.h"
#if defined(__SWITCH__)
#include "nir/deko_shader.h"
#include "nir/xenos_nir.h"
#endif
#if defined(MW12_DEKO3D)
#include "switch_host.h"
#endif

REXCVAR_DECLARE(std::string, cache_root);
REXCVAR_DEFINE_INT32(mw12_road_planar, 0, "MW12", "Road planar reflections: 0 stock, 1 base LOD, 2 highlight guard, 3 diagnostic black");
REXCVAR_DEFINE_BOOL(mw12_defer_shader_writes, false, "MW12", "Save new shader variants at clean shutdown");
REXCVAR_DEFINE_BOOL(mw12_async_pipelines, false, "MW12",
                    "MW12 renderer: compile pipelines on a worker thread; draws that need one are left out until "
                    "it is ready (the console's NVK takes ~150 ms a pipeline)");
#if defined(MW12_DEKO3D)
REXCVAR_DEFINE_BOOL(mw12_shader_worker_core3, false, "MW12",
                    "Switch startup: prefer core 3 for asynchronous shader compilation at system-safe priority, "
                    "keeping its other cores available");
#endif
REXCVAR_DEFINE_BOOL(mw12_fetch_code_spec, true, "MW12",
                    "MW12 renderer: pipelines are specialised on their vertex shader's vertex fetch decode words "
                    "(constants 2-17), so the shaders' run-time fetch decode is compiled out (false: decoded at run time)");
REXCVAR_DEFINE_BOOL(mw12_deko3d_probe, false, "MW12",
                    "MW12 renderer (Switch) diagnostics: every pipeline's shaders also translated for deko3d's ABI "
                    "and compiled by NAK into DKSH programs, counts and errors logged ([deko3d], docs/deko3d-plan.md D0)");
REXCVAR_DEFINE_BOOL(mw12_vs_unread_exports_off, true, "MW12",
                    "MW12 renderer (deko3d): a pipeline's vertex shader exports only the interpolators its pixel "
                    "shader reads (none for depth-only passes); false: all 16, as translated");
REXCVAR_DEFINE_STRING(mw12_pipeline_cache, "", "MW12",
                      "MW12 renderer: file of the Vulkan pipeline cache kept between runs (empty: "
                      "mw12_pipelines.bin in cache_root, or next to the executable)");

namespace mw12::render {

namespace {

std::filesystem::path PipelineCachePath() {
  const std::string configured = REXCVAR_GET(mw12_pipeline_cache);
  if (!configured.empty()) {
    return configured;
  }
  const std::string cache_root = REXCVAR_GET(cache_root);
  return (cache_root.empty() ? rex::filesystem::GetExecutableFolder() : std::filesystem::path(cache_root)) /
         "mw12_pipelines.bin";
}

// FNV-1a over 64-bit words (the tail bytewise): the pipeline key of every draw is hashed, ~200 bytes, which
// bytewise took 5 ms a frame on the console.
uint64_t Fnv(const void* data, size_t size, uint64_t hash = 14695981039346656037ull) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t word;
    std::memcpy(&word, bytes + i, 8);
    hash = (hash ^ word) * 1099511628211ull;
  }
  for (; i < size; ++i) {
    hash = (hash ^ bytes[i]) * 1099511628211ull;
  }
  return hash;
}

}  // namespace

#if defined(MW12_DEKO3D)
namespace {

constexpr char kDiskMagic[8] = {'M', 'W', '1', '2', 'D', 'K', 'S', 'C'};
// Bump when NAK / Mesa is rebuilt without touching deko_shader.cpp or xenos_nir.cpp (their build stamps are checked).
constexpr uint32_t kDiskVersion = 2;
constexpr size_t kDiskStampBytes = 128;

// One record: key, sizes, then the control and code bytes.
struct DiskRecord {
  uint64_t key;
  uint32_t control_bytes, code_bytes;
  uint16_t interpolators_read, reserved;
  uint32_t checksum;  // DiskChecksum of the key and both byte arrays
  uint64_t outputs_written;
};
static_assert(sizeof(DiskRecord) == 32, "DiskRecord");

std::filesystem::path DiskShaderPath() {
  const std::string cache_root = REXCVAR_GET(cache_root);
  return (cache_root.empty() ? rex::filesystem::GetExecutableFolder() : std::filesystem::path(cache_root)) /
         "mw12_deko_shaders.bin";
}

bool AppendDiskBytes(FILE* file, const void* bytes, size_t size) {
  return size == 0 || std::fwrite(bytes, 1, size, file) == size;
}

// Everything TranslateXenosToNir + CompileDekoShader depend on: the stage, the microcode, every NirShaderKey field
// (one by one: the struct has padding). The translator's build is checked through the file header.
static bool RoadPlanar(uint64_t id) { switch(id){
case 0x01010008142d7b90ull: return true;
case 0x01010008209a7a1full: return true;
case 0x010100082250292full: return true;
case 0x010100084843bc7full: return true;
case 0x010100084cb464f8ull: return true;
case 0x0101000861478c6bull: return true;
case 0x0101000864c48decull: return true;
case 0x01010008929c6753ull: return true;
case 0x010100089ce20b15ull: return true;
case 0x01010008ae16dc95ull: return true;
case 0x01010008af2f79d5ull: return true;
case 0x01010008b3856566ull: return true;
case 0x01010008c370664dull: return true;
case 0x01010008cc697691ull: return true;
case 0x01010008cf3e3b1eull: return true;
case 0x01010008dc2cdde6ull: return true;
case 0x01010008ea2f1920ull: return true;
case 0x01010008f03ae4afull: return true;
default: return false;} }
uint64_t DiskShaderKey(uint32_t stage, const std::vector<uint32_t>& code, const NirShaderKey& key) {
  uint64_t h = Fnv(&stage, sizeof(stage));
  if (stage == 1 && key.road_planar) {
    const uint32_t tag = 0x4B520100u | key.road_planar;
    h = Fnv(&tag, sizeof(tag), h);
  }
  h = Fnv(code.data(), code.size() * sizeof(uint32_t), h);
  h = Fnv(key.fetch_codes, sizeof(key.fetch_codes), h);
  h = Fnv(key.texture_conversions, sizeof(key.texture_conversions), h);
  h = Fnv(&key.spec_constants, sizeof(key.spec_constants), h);
  h = Fnv(&key.param_gen_register, sizeof(key.param_gen_register), h);
  const uint8_t flags[2] = {uint8_t(key.texture_handles), uint8_t(key.deko3d)};
  h = Fnv(flags, sizeof(flags), h);
  return Fnv(&key.interpolators_read, sizeof(key.interpolators_read), h);
}

uint32_t DiskChecksum(uint64_t key, const uint8_t* control, size_t control_bytes, const uint8_t* code,
                      size_t code_bytes) {
  const uint64_t h = Fnv(code, code_bytes, Fnv(control, control_bytes, Fnv(&key, sizeof(key))));
  return uint32_t(h ^ (h >> 32));
}

}  // namespace

void PipelineCache::LoadDiskShaders() {
  const std::filesystem::path legacy_path = DiskShaderPath();
  char stamp[kDiskStampBytes] = {};
  std::snprintf(stamp, sizeof(stamp), "%s", DekoShaderBuildStamp());
  const std::filesystem::path path = legacy_path.parent_path() /
      fmt::format("mw12_deko_shaders_v{}_{:016x}.bin", kDiskVersion, Fnv(stamp, sizeof(stamp)));
  std::vector<uint8_t> data;
  auto read = [&](const std::filesystem::path& input) {
    errno = 0;
    std::ifstream file{input, std::ios::binary};
    if (!file) return errno ? errno : EIO;
    data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return file.bad() ? EIO : 0;
  };
  const int primary_error = read(path);
  const bool from_legacy = primary_error == ENOENT;
  const int read_error = from_legacy ? read(legacy_path) : primary_error;
  const size_t header = sizeof(kDiskMagic) + sizeof(kDiskVersion) + kDiskStampBytes;
  const char* reason = read_error == ENOENT ? "missing" : read_error ? "read failed" : nullptr;
  if (!reason && (data.size() < header || std::memcmp(data.data(), kDiskMagic, sizeof(kDiskMagic)))) {
    reason = "invalid header";
  }
  if (!reason) {
    uint32_t version;
    std::memcpy(&version, data.data() + sizeof(kDiskMagic), sizeof(version));
    if (version != kDiskVersion) reason = "different cache version";
    else if (std::memcmp(data.data() + sizeof(kDiskMagic) + sizeof(version), stamp, kDiskStampBytes)) {
      reason = "different translator build";
    }
  }
  const bool valid = reason == nullptr;
  size_t at = header, kept = 0;
  if (valid) {
    // A record cut short (the game killed while writing) ends the file: what came before is kept.
    while (at + sizeof(DiskRecord) <= data.size()) {
      DiskRecord record;
      std::memcpy(&record, data.data() + at, sizeof(record));
      const size_t end = at + sizeof(record) + record.control_bytes + record.code_bytes;
      if (record.control_bytes > (1u << 16) || record.code_bytes > (64u << 20) || end > data.size()) {
        break;
      }
      const uint8_t* bytes = data.data() + at + sizeof(record);
      if (DiskChecksum(record.key, bytes, record.control_bytes, bytes + record.control_bytes, record.code_bytes) !=
          record.checksum) {
        break;  // garbage after a crash: dropped from here on (the file is rewritten below)
      }
      DiskShader& shader = disk_shaders_[record.key];
      shader.control.assign(bytes, bytes + record.control_bytes);
      shader.code.assign(bytes + record.control_bytes, bytes + record.control_bytes + record.code_bytes);
      shader.interpolators_read = record.interpolators_read;
      shader.outputs_written = record.outputs_written;
      at = end;
      ++kept;
    }
  }
  std::error_code error;
  defer_disk_=REXCVAR_GET(mw12_defer_shader_writes);
  if(defer_disk_)pending_disk_keys_.reserve(4096);
  std::filesystem::create_directories(path.parent_path(), error);
  if (valid && !from_legacy && at == data.size()) {
    disk_file_ = std::fopen(path.string().c_str(), "ab");
  } else if (!primary_error || primary_error == ENOENT) {
    // Keep other builds' files, including the legacy file, untouched.
    disk_file_ = std::fopen(path.string().c_str(), "wb");
    if (disk_file_) {
      if (!AppendDiskBytes(disk_file_, kDiskMagic, sizeof(kDiskMagic)) ||
          !AppendDiskBytes(disk_file_, &kDiskVersion, sizeof(kDiskVersion)) ||
          !AppendDiskBytes(disk_file_, stamp, sizeof(stamp)) ||
          (valid && !AppendDiskBytes(disk_file_, data.data() + header, at - header)) ||
          std::fflush(disk_file_) != 0) {
        std::fclose(disk_file_);
        disk_file_ = nullptr;
      }
    }
  }
  REXLOG_INFO("[mw12r] deko3d shader cache {}: {} shaders read ({} KB), {}{}", path.string(), kept,
              valid ? at / 1024 : 0, reason ? reason : at != data.size() ? "recovered intact prefix" :
              from_legacy ? "migrated compatible legacy cache" : "valid", disk_file_ ? "" : ", CANNOT WRITE");
}

// Records are immutable during play. unordered_map rehash preserves pointers,
// and Shutdown joins the compiler before clearing the cache.
const PipelineCache::DiskShader* PipelineCache::FindDiskShader(uint64_t key) {
  std::lock_guard<std::mutex> lock(disk_mutex_);
  const auto it = disk_shaders_.find(key);
  if (it == disk_shaders_.end()) {
    ++disk_misses_;
    return nullptr;
  }
  ++disk_hits_;
  return &it->second;
}

void PipelineCache::StoreDiskShader(uint64_t key, const DiskShader& shader) {
  {
    std::lock_guard<std::mutex> lock(disk_mutex_);
    if (!disk_shaders_.try_emplace(key, shader).second) return;
    if (defer_disk_) {
      pending_disk_keys_.push_back(key);
      return;
    }
  }
  std::lock_guard<std::mutex> io(disk_io_mutex_);
  if (disk_file_) {
    DiskRecord record{key, uint32_t(shader.control.size()), uint32_t(shader.code.size()), shader.interpolators_read,
                      0,
                      DiskChecksum(key, shader.control.data(), shader.control.size(), shader.code.data(),
                                   shader.code.size()),
                      shader.outputs_written};
    if (!AppendDiskBytes(disk_file_, &record, sizeof(record)) ||
        !AppendDiskBytes(disk_file_, shader.control.data(), shader.control.size()) ||
        !AppendDiskBytes(disk_file_, shader.code.data(), shader.code.size()) ||
        std::fflush(disk_file_) != 0) {
      REXLOG_WARN("[mw12r] deko3d shader cache: write failed, keeping new variants in memory only");
      std::fclose(disk_file_);
      disk_file_ = nullptr;
    }
  }
}
#endif

void PipelineCache::Initialize(gpu::Bindings* bindings, VkShaderModule rect_list_gs) {
  bindings_ = bindings;
  rect_list_gs_ = rect_list_gs;
#if defined(MW12_DEKO3D)
  pipelines_.reserve(4096);
  pipelines_pending_.reserve(256);
  deko_pipelines_.reserve(4096);
  pipelines_done_.reserve(64);
  completed_batch_.reserve(64);
  LoadDiskShaders();
#endif
#if !defined(MW12_DEKO3D)
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  {
    // The driver checks the header (vendor, device, cache UUID) and ignores data of another driver.
    std::vector<char> data;
    if (std::ifstream file{PipelineCachePath(), std::ios::binary}) {
      data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
    VkPipelineCacheCreateInfo cache_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    cache_info.initialDataSize = data.size();
    cache_info.pInitialData = data.empty() ? nullptr : data.data();
    if (fn.vkCreatePipelineCache(device, &cache_info, nullptr, &pipeline_cache_) != VK_SUCCESS) {
      cache_info.initialDataSize = 0;
      cache_info.pInitialData = nullptr;
      fn.vkCreatePipelineCache(device, &cache_info, nullptr, &pipeline_cache_);
    }
    REXLOG_INFO("[mw12r] pipeline cache {}: {} KB read", PipelineCachePath().string(), data.size() / 1024);
  }
#endif
}

void PipelineCache::SaveIfDue() {
  if (pipelines_unsaved_ && pipelines_pending_.empty() &&
      std::chrono::steady_clock::now() - pipeline_cache_saved_ > std::chrono::seconds(120)) {
    SavePipelineCache(true);
  }
}

void PipelineCache::Shutdown() {
#if !defined(MW12_DEKO3D)
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
#endif
  if (pipeline_worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(pipeline_mutex_);
      pipeline_worker_stop_ = true;
    }
    pipeline_cv_.notify_all();
    pipeline_worker_.join();
  }
  for (const auto& [hash, pipeline] : pipelines_done_) {
    pipelines_[hash] = pipeline;
  }
  pipelines_done_.clear();
  SavePipelineCache();
  last_template_ = nullptr;
  last_pipeline_ = {};
  last_pipeline_hash_ = 0;
  draw_templates_.reset();
#if defined(MW12_DEKO3D)
  pipelines_.clear();
  modules_.clear();
  {
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    deko_pipelines_.clear();  // the shaders' code stays in DkContext's heap until it shuts down
  }
  {
    std::scoped_lock lock(disk_mutex_,disk_io_mutex_);
    // The worker has joined. No binaries are copied into the queue.
    for(const uint64_t key:pending_disk_keys_){
      if(!disk_file_) break;
      const auto it=disk_shaders_.find(key);
      if(it==disk_shaders_.end())continue;
      const auto& shader=it->second;
    DiskRecord record{key, uint32_t(shader.control.size()), uint32_t(shader.code.size()), shader.interpolators_read,
                      0,
                      DiskChecksum(key, shader.control.data(), shader.control.size(), shader.code.data(),
                                   shader.code.size()),
                      shader.outputs_written};
    if (!AppendDiskBytes(disk_file_, &record, sizeof(record)) ||
        !AppendDiskBytes(disk_file_, shader.control.data(), shader.control.size()) ||
        !AppendDiskBytes(disk_file_, shader.code.data(), shader.code.size())) {
      REXLOG_WARN("[mw12r] deko3d shader cache: write failed, keeping new variants in memory only");
      std::fclose(disk_file_);
      disk_file_ = nullptr;
    }
    }
    pending_disk_keys_.clear();
    if (disk_file_) {
      std::fclose(disk_file_);
      disk_file_ = nullptr;
    }
    disk_shaders_.clear();
  }
#else
  for (auto& [key, pipeline] : pipelines_) {
    fn.vkDestroyPipeline(device, pipeline, nullptr);
  }
  pipelines_.clear();
  for (auto& [shader, module] : modules_) {
    fn.vkDestroyShaderModule(device, module, nullptr);
  }
  modules_.clear();
#endif
#if !defined(MW12_DEKO3D)
  if (pipeline_cache_) fn.vkDestroyPipelineCache(device, pipeline_cache_, nullptr);
  pipeline_cache_ = VK_NULL_HANDLE;
#endif
  if (pipeline_cache_saver_.joinable()) {
    pipeline_cache_saver_.join();
  }
}

VkShaderModule PipelineCache::ShaderModule(const ShaderLibrary::Shader* shader) {
#if defined(MW12_DEKO3D)
  return reinterpret_cast<VkShaderModule>(const_cast<ShaderLibrary::Shader*>(shader));
#else
  if (auto it = modules_.find(shader); it != modules_.end()) {
    return it->second;
  }
  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = shader->spirv.size() * 4;
  info.pCode = shader->spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (vk_.fn().vkCreateShaderModule(vk_.device(), &info, nullptr, &module) != VK_SUCCESS) {
    REXLOG_ERROR("[mw12r] cannot create the shader module of {:016X}", shader->resource_id);
  }
  modules_.emplace(shader, module);
  return module;
#endif
}

void PipelineCache::LatchDrawTemplates(int mode, uint64_t frame) {
  if (mode != draw_template_mode_ || (mode && frame % 150 == 0)) {
    if (draw_template_mode_) {
      REXLOG_INFO("[draw-template] mode {} frame {} probes {} hits {} verified {} mismatches {}",
                  draw_template_mode_, frame, draw_template_probes_, draw_template_hits_,
                  draw_template_verified_, draw_template_mismatches_);
    }
    draw_template_probes_ = draw_template_hits_ = draw_template_verified_ = draw_template_mismatches_ = 0;
  }
  draw_template_mode_ = mode;
  if (mode && !draw_templates_) {
    draw_templates_ = std::make_unique<DrawTemplate[]>(kDrawTemplateCount);
  }
}

gpu::PipelineHandle PipelineCache::Get(const PipelineKey& key, const uint32_t* fetch_codes, uint64_t draw_position) {
  if (pipelines_done_ready_.load(std::memory_order_acquire)) {
    {
      std::lock_guard<std::mutex> lock(pipeline_mutex_);
      completed_batch_.swap(pipelines_done_);
      pipelines_done_ready_.store(false, std::memory_order_relaxed);
    }
    // Hash table growth and node allocation must not block worker publication.
    for (const auto& [hash, pipeline] : completed_batch_) {
      pipelines_[hash] = pipeline;
      pipelines_pending_.erase(hash);
    }
    completed_batch_.clear();
  }
  // Consecutive draws mostly share a pipeline: the last key compared as bytes (vector loads) before any hashing
  // (the FNV chain over the ~340-byte key is ~43 dependent multiplies a draw), then the map.
  static_assert(sizeof(key) <= sizeof(last_pipeline_key_));
  const void* previous = last_template_ ? static_cast<const void*>(&last_template_->key) : last_pipeline_key_;
  if (last_pipeline_ && std::memcmp(&key, previous, sizeof(key)) == 0) {
    return last_pipeline_;
  }
  DrawTemplate* candidate = nullptr;
  gpu::PipelineHandle expected{};
  if (draw_template_mode_ && draw_position) {
    const uint64_t index = (draw_position >> 32) * 0x9E3779B1u + uint32_t(draw_position) +
                           (reinterpret_cast<uintptr_t>(key.vertex_shader) >> 4);
    candidate = &draw_templates_[(index ^ (index >> 16)) & (kDrawTemplateCount - 1)];
    ++draw_template_probes_;
    if (candidate->pipeline && candidate->position == draw_position &&
        std::memcmp(&key, &candidate->key, sizeof(key)) == 0) {
      ++draw_template_hits_;
      if (draw_template_mode_ == 1) {
        last_pipeline_ = candidate->pipeline;
        last_pipeline_hash_ = candidate->hash;
        last_template_ = candidate;
        return last_pipeline_;
      }
      expected = candidate->pipeline;
    }
  }
  const uint64_t hash = Fnv(&key, sizeof(key));
  const auto remember = [&](gpu::PipelineHandle pipeline) {
    if (expected) {
      ++draw_template_verified_;
      if (pipeline != expected) {
        ++draw_template_mismatches_;
        candidate->pipeline = {};
        REXLOG_ERROR("[draw-template] pipeline mismatch at IB position {:016X}", draw_position);
      }
    }
    if (candidate && pipeline) {
      candidate->position = draw_position;
      candidate->hash = hash;
      std::memcpy(&candidate->key, &key, sizeof(key));
      candidate->pipeline = pipeline;
    }
    if (pipeline) {
      // A template hit or fill already has the full key. Only untemplated
      // draws need a private copy. Null/pending results preserve the last hit.
      last_template_ = candidate;
      if (!candidate) std::memcpy(last_pipeline_key_, &key, sizeof(key));
      last_pipeline_ = pipeline;
      last_pipeline_hash_ = hash;
    }
    return pipeline;
  };
  if (hash == last_pipeline_hash_ && last_pipeline_) {
    return remember(last_pipeline_);
  }
  if (auto it = pipelines_.find(hash); it != pipelines_.end()) {

    return remember(it->second);
  }
  if (pipelines_pending_.count(hash)) {
    return remember(VK_NULL_HANDLE);
  }
  // Shader modules are made here (the module map is the ring thread's).
  const VkShaderModule vertex_module = ShaderModule(static_cast<const ShaderLibrary::Shader*>(key.vertex_shader));
  const VkShaderModule pixel_module =
      key.pixel_shader ? ShaderModule(static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)) : VK_NULL_HANDLE;
  if (!vertex_module || (key.pixel_shader && !pixel_module)) {
    pipelines_.emplace(hash, VK_NULL_HANDLE);
    return remember(VK_NULL_HANDLE);
  }
  ++created_;
  ++pipelines_unsaved_;
  // A memory export draw is never left out while its pipeline compiles: the CPU reads what it writes (the render
  // jobs' tile binning walks a list it writes; skipped, the game looped forever on an unwritten list - the console
  // hangs while loading into gameplay, when many pipelines are new). Compiled here, the record thread waits once.
  const bool memexport = static_cast<const ShaderLibrary::Shader*>(key.vertex_shader)->memexport ||
                         (key.pixel_shader && static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->memexport);
  if (REXCVAR_GET(mw12_async_pipelines) && !memexport) {
    // Compiled by the worker: the draws that need it are left out until it is there (a frame or two on the
    // PC; the console's NVK takes ~150 ms a pipeline, which stalled whole frames).
    if (!pipeline_worker_.joinable()) {
      pipeline_worker_ = std::thread([this]() { PipelineWorker(); });
    }
    PipelineJob job{hash, std::vector<uint8_t>(sizeof(key)), vertex_module, pixel_module, {}};
    std::memcpy(job.fetch_codes.data(), fetch_codes, sizeof(job.fetch_codes));
    std::memcpy(job.key.data(), &key, sizeof(key));
    {
      std::lock_guard<std::mutex> lock(pipeline_mutex_);
      pipeline_jobs_.push_back(std::move(job));
    }
    pipeline_cv_.notify_one();
    pipelines_pending_.insert(hash);
    return remember(VK_NULL_HANDLE);
  }
  const gpu::PipelineHandle pipeline =
      CreatePipeline(key, vertex_module, pixel_module, fetch_codes);
  pipelines_.emplace(hash, pipeline);
  return remember(pipeline);
}

void PipelineCache::SavePipelineCache(bool background) {
  if (pipeline_cache_saver_.joinable()) {
    if (background && !pipeline_cache_saver_done_.load(std::memory_order_acquire)) {
      return;  // the last one is still being written
    }
    pipeline_cache_saver_.join();
  }
  if (!pipeline_cache_ || !pipelines_unsaved_) {
    return;
  }
  const uint32_t count = pipelines_unsaved_;
  pipelines_unsaved_ = 0;
  pipeline_cache_saved_ = std::chrono::steady_clock::now();
  if (background) {
    // 26 MB to the SD card took the ring thread ~1 s.
    pipeline_cache_saver_done_.store(false, std::memory_order_release);
    pipeline_cache_saver_ = std::thread([this, count]() {
      WritePipelineCache(count);
      pipeline_cache_saver_done_.store(true, std::memory_order_release);
    });
    return;
  }
  WritePipelineCache(count);
}

void PipelineCache::WritePipelineCache(uint32_t count) {
#if defined(MW12_DEKO3D)
  (void)count;
#else
  size_t size = 0;
  if (vk_.fn().vkGetPipelineCacheData(vk_.device(), pipeline_cache_, &size, nullptr) != VK_SUCCESS || !size) {
    return;
  }
  std::vector<char> data(size);
  if (vk_.fn().vkGetPipelineCacheData(vk_.device(), pipeline_cache_, &size, data.data()) != VK_SUCCESS) {
    return;
  }
  const std::filesystem::path path = PipelineCachePath();
  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  const std::filesystem::path temporary = path.string() + ".tmp";
  {
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file.write(data.data(), std::streamsize(size));
    if (!file) {
      return;
    }
  }
  // Horizon's file system does not rename over an existing file.
  std::filesystem::remove(path, error);
  std::filesystem::rename(temporary, path, error);
  REXLOG_INFO("[mw12r] pipeline cache: {} KB written ({} new pipelines)", size / 1024, count);
#endif
}

void PipelineCache::PipelineWorker() {
#if defined(MW12_DEKO3D)
  if (REXCVAR_GET(mw12_shader_worker_core3)) {
    PreferFourthCore("async shader worker");
  }
#endif
  for (;;) {
    PipelineJob job;
    {
      std::unique_lock<std::mutex> lock(pipeline_mutex_);
      pipeline_cv_.wait(lock, [this]() { return pipeline_worker_stop_ || !pipeline_jobs_.empty(); });
      if (pipeline_worker_stop_) {
        return;
      }
      job = std::move(pipeline_jobs_.front());
      pipeline_jobs_.pop_front();
    }
    PipelineKey key;
    std::memcpy(&key, job.key.data(), sizeof(key));
    const gpu::PipelineHandle pipeline =
        CreatePipeline(key, job.vertex_module, job.pixel_module, job.fetch_codes.data());
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    pipelines_done_.emplace_back(job.hash, pipeline);
    pipelines_done_ready_.store(true, std::memory_order_release);
  }
}

gpu::PipelineHandle PipelineCache::CreatePipeline(const PipelineKey& key, VkShaderModule vertex_module,
                                    VkShaderModule pixel_module, const uint32_t* fetch_codes) {
  gpu::PipelineState state{};
  state.topology = key.topology;
  state.primitive_restart = key.primitive_restart;
  state.cull_mode = key.cull_mode;
  state.front_face_cw = key.front_face_cw;
  state.depth_test = key.depth_test;
  state.depth_write = key.depth_write;
  state.depth_compare = key.depth_compare;
  state.stencil_test = key.stencil_test;
  state.stencil_front = key.stencil_front;
  state.stencil_back = key.stencil_back;
  state.color_count = key.color_count;
  state.depth_bias = key.depth_bias;
  state.depth_clamp = key.depth_clamp;
  std::memcpy(state.color_formats, key.color_formats, sizeof(state.color_formats));
  state.depth_format = key.depth_format;
  std::memcpy(state.blend, key.blend, sizeof(state.blend));
  state.write_masks = key.write_masks;
  state.attribute_count = key.attribute_count;
  state.binding_count = key.binding_count;
  for (uint32_t i = 0; i < key.attribute_count; ++i) {
    state.attributes[i] = {key.attributes[i].binding, key.attributes[i].offset, key.attributes[i].format};
  }
  std::memcpy(state.strides, key.strides, sizeof(state.strides));
#if defined(MW12_DEKO3D)
  (void)vertex_module;
  (void)pixel_module;
  return CreateDekoPipeline(key, state, fetch_codes);
#else
  VkPipelineShaderStageCreateInfo stages[3]{};
  // Constant 0 the feature bits, 1 the fetch slots with conversions, 2-17 the vertex fetch decode words (the
  // vertex shader's: the pixel shader has none and ignores them).
  uint32_t spec_data[18];
  spec_data[0] = key.spec_constants;
  spec_data[1] = key.texture_post;
  const bool fetch_spec = REXCVAR_GET(mw12_fetch_code_spec);
  for (uint32_t k = 0; k < 16; ++k) {
    spec_data[2 + k] = fetch_spec ? fetch_codes[k] : 0xFFFFFFFFu;
  }
  VkSpecializationMapEntry spec_entries[18];
  for (uint32_t i = 0; i < 18; ++i) {
    spec_entries[i] = {i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t)};
  }
  VkSpecializationInfo spec_info{18, spec_entries, sizeof(spec_data), spec_data};
#if defined(__SWITCH__)
  // Shaders translated from the microcode (mw12_nir_shaders): both stages or neither; Mesa clones the NIR.
  NirTranslation nir_vertex, nir_pixel;
  VkPipelineShaderStageNirCreateInfoMESA nir_infos[2]{};
  if (key.nir_vertex) {
    NirShaderKey nir_key;
    std::memcpy(nir_key.fetch_codes, fetch_codes, sizeof(nir_key.fetch_codes));
    std::memcpy(nir_key.texture_conversions, key.texture_conversions, sizeof(nir_key.texture_conversions));
    nir_key.spec_constants = key.spec_constants;
    nir_key.param_gen_register = key.param_gen;
    nir_key.texture_handles = texture_handles_;
    const auto* loaded_vertex = static_cast<const LoadedShader*>(key.nir_vertex);
    nir_vertex = TranslateXenosToNir(0, loaded_vertex->code.data(), uint32_t(loaded_vertex->code.size()), nir_key);
    if (nir_vertex.shader && key.nir_pixel) {
      const auto* loaded_pixel = static_cast<const LoadedShader*>(key.nir_pixel);
      nir_pixel = TranslateXenosToNir(1, loaded_pixel->code.data(), uint32_t(loaded_pixel->code.size()), nir_key);
    }
    const bool ok = nir_vertex.shader && (!key.nir_pixel || nir_pixel.shader);
    if (ok && REXCVAR_GET(mw12_deko3d_probe)) {
      // deko3d D0 (docs/deko3d-plan.md): the same shaders for deko3d's ABI, compiled by NAK into DKSH programs.
      NirShaderKey deko_key = nir_key;
      deko_key.deko3d = true;
      static std::atomic<uint32_t> compiled{0}, failed{0};
      static std::atomic<uint64_t> instrs{0};
      for (uint32_t stage = 0; stage < (key.nir_pixel ? 2u : 1u); ++stage) {
        const auto* loaded = static_cast<const LoadedShader*>(stage ? key.nir_pixel : key.nir_vertex);
        NirTranslation deko = TranslateXenosToNir(stage, loaded->code.data(), uint32_t(loaded->code.size()), deko_key);
        DekoShaderBinary binary;
        std::string error = deko.error;
        if (deko.shader && CompileDekoShader(deko.shader, binary, error)) {
          ++compiled;
          instrs += binary.num_instrs;
        } else if (failed.fetch_add(1) < 20) {
          REXLOG_WARN("[deko3d] {} shader not compiled: {}", stage ? "pixel" : "vertex", error);
        }
        if (deko.shader) {
          FreeNir(deko.shader);
        }
      }
      if ((compiled.load() + failed.load()) % 64 == 0) {
        REXLOG_INFO("[deko3d] probe: {} shaders compiled to DKSH ({} NAK instructions in all), {} failed",
                    compiled.load(), instrs.load(), failed.load());
      }
    }
    static std::mutex log_mutex;
    static std::unordered_set<uint64_t> logged;
    {
      std::lock_guard<std::mutex> lock(log_mutex);
      const uint64_t vs_id = static_cast<const ShaderLibrary::Shader*>(key.vertex_shader)->resource_id;
      const uint64_t ps_id =
          key.pixel_shader ? static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->resource_id : 0;
      if (logged.insert(vs_id * 31 + ps_id).second) {
        REXLOG_INFO("[mw12r] nir: vs {:016X} ps {:016X} {}{}", vs_id, ps_id, ok ? "translated" : "library: ",
                    ok ? "" : (nir_vertex.error.empty() ? nir_pixel.error : nir_vertex.error));
      }
    }
    if (!ok) {
      FreeNir(nir_vertex.shader);
      FreeNir(nir_pixel.shader);
      nir_vertex.shader = nir_pixel.shader = nullptr;
    }
    nir_infos[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA, nullptr, nir_vertex.shader};
    nir_infos[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA, nullptr, nir_pixel.shader};
  }
#endif
  uint32_t stage_count = 0;
  stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[stage_count].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[stage_count].module = vertex_module;
  stages[stage_count].pName = "main";
  stages[stage_count].pSpecializationInfo = &spec_info;
#if defined(__SWITCH__)
  if (nir_vertex.shader) {
    stages[stage_count].module = VK_NULL_HANDLE;
    stages[stage_count].pNext = &nir_infos[0];
    stages[stage_count].pSpecializationInfo = nullptr;
  }
#endif
  ++stage_count;
  if (key.rect_list) {
    stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_count].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    stages[stage_count].module = rect_list_gs_;
    stages[stage_count].pName = "main";
    ++stage_count;
  }
  if (key.pixel_shader) {
    stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_count].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[stage_count].module = pixel_module;
    stages[stage_count].pName = "main";
    stages[stage_count].pSpecializationInfo = &spec_info;
#if defined(__SWITCH__)
    if (nir_pixel.shader) {
      stages[stage_count].module = VK_NULL_HANDLE;
      stages[stage_count].pNext = &nir_infos[1];
      stages[stage_count].pSpecializationInfo = nullptr;
    }
#endif
    ++stage_count;
  }
  // mw12_shader_stats: the driver's statistics of what it compiles (a pipeline found in the cache may have none;
  // the cache is still filled, so a new shader library's first run gives both).
  const int stats_mode = ShaderStatsMode(vk_);
  VkPipeline pipeline = gpu::Device(vk_).CreateGraphicsPipeline(state, stages, stage_count, bindings_->pipeline_layout(),
                                                                pipeline_cache_, ShaderStatsFlags(stats_mode));
  if (!pipeline) {
    REXLOG_ERROR("[mw12r] pipeline creation failed (vs {:016X} ps {:016X})",
                 static_cast<const ShaderLibrary::Shader*>(key.vertex_shader)->resource_id,
                 key.pixel_shader ? static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->resource_id
                                  : 0);
    pipeline = VK_NULL_HANDLE;
  } else if (stats_mode) {
    // The variant: the other specialisation constants (texture conversions, vertex fetch decode words), so that
    // the machine code of each one is kept, not only the first one compiled.
    uint32_t variant = 2166136261u;
    for (uint32_t k = 1; k < 18; ++k) {
      variant = (variant ^ spec_data[k]) * 16777619u;
    }
#if defined(__SWITCH__)
    if (nir_vertex.shader) {
      variant = (variant & 0x00FFFFFFu) | 0x4E000000u;  // 'N': translated into NIR, not the library's SPIR-V
    }
#endif
    WriteShaderStats(vk_, pipeline, static_cast<const ShaderLibrary::Shader*>(key.vertex_shader)->resource_id,
                     key.pixel_shader ? static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->resource_id : 0,
                     key.spec_constants, variant, stats_mode, PipelineCachePath().parent_path() / "shader_stats");
  }
#if defined(__SWITCH__)
  FreeNir(nir_vertex.shader);
  FreeNir(nir_pixel.shader);
#endif
  return pipeline;
#endif
}

#if defined(MW12_DEKO3D)
gpu::PipelineHandle PipelineCache::CreateDekoPipeline(const PipelineKey& key, const gpu::PipelineState& state,
                                                 const uint32_t* fetch_codes) {
  // The microcode translated into NIR for deko3d's ABI (uniform buffers in banks 2-4, textures by handle), compiled
  // by NAK into DKSH programs in the context's shader heap; the fixed-function state baked into a dk::Pipeline.
  static std::atomic<uint32_t> left_out{0};
  const auto skip = [&](const std::string& why) -> gpu::PipelineHandle {
    if (left_out.fetch_add(1) < 32) {
      REXLOG_WARN("[deko3d] pipeline left out (vs {:016X} ps {:016X}): {}",
                  static_cast<const ShaderLibrary::Shader*>(key.vertex_shader)->resource_id,
                  key.pixel_shader ? static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->resource_id : 0,
                  why);
    }
    return nullptr;
  };
  if (!key.nir_vertex) {
    return skip("not translated into NIR (mw12_nir_shaders)");
  }
  NirShaderKey nir_key;
  std::memcpy(nir_key.fetch_codes, fetch_codes, sizeof(nir_key.fetch_codes));
  std::memcpy(nir_key.texture_conversions, key.texture_conversions, sizeof(nir_key.texture_conversions));
  nir_key.spec_constants = key.spec_constants;
  nir_key.param_gen_register = key.param_gen;
  nir_key.texture_handles = true;
  nir_key.deko3d = true;
  auto pipeline = std::make_unique<DekoPipeline>();
  const uint32_t stages = key.nir_pixel ? 2 : 1;
  // The pixel shader first: the vertex shader exports only the interpolators it reads (none without one).
  if (REXCVAR_GET(mw12_vs_unread_exports_off)) {
    nir_key.interpolators_read = 0;
  }
  for (uint32_t step = 0; step < stages; ++step) {
    const uint32_t stage = stages - 1 - step;
    nir_key.road_planar = 0;
    if (stage == 1 && key.pixel_shader &&
        RoadPlanar(static_cast<const ShaderLibrary::Shader*>(key.pixel_shader)->resource_id)) {
      const auto mode = REXCVAR_GET(mw12_road_planar);
      if (mode >= 1 && mode <= 3) nir_key.road_planar = mode;
    }
    const auto* loaded = static_cast<const LoadedShader*>(stage ? key.nir_pixel : key.nir_vertex);
    // From the disk cache, else translated and compiled (and stored).
    const uint64_t disk_key = DiskShaderKey(stage, loaded->code, nir_key);
    const auto* cached_shader = FindDiskShader(disk_key);
    DiskShader fresh_shader;
    if (!cached_shader) {
      NirTranslation nir = TranslateXenosToNir(stage, loaded->code.data(), uint32_t(loaded->code.size()), nir_key);
      if (!nir.shader) {
        return skip(std::string(stage ? "pixel" : "vertex") + " shader not translated: " + nir.error);
      }
      fresh_shader.outputs_written = NirOutputsWritten(nir.shader);
      DekoShaderBinary binary;
      std::string error;
      const bool compiled = CompileDekoShader(nir.shader, binary, error);
      FreeNir(nir.shader);
      if (!compiled) {
        return skip(std::string(stage ? "pixel" : "vertex") + " shader not compiled: " + error);
      }
      fresh_shader.control = std::move(binary.control);
      fresh_shader.code = std::move(binary.code);
      fresh_shader.interpolators_read = binary.interpolators_read;
      StoreDiskShader(disk_key, fresh_shader);
    }
    const auto& shader = cached_shader ? *cached_shader : fresh_shader;
    if (stage == 0 && key.rect_list) {
      // Rectangle lists: a geometry shader for this vertex shader's outputs (cached as stage 2 by those outputs).
      const std::vector<uint32_t> outputs{uint32_t(shader.outputs_written), uint32_t(shader.outputs_written >> 32)};
      const uint64_t gs_key = DiskShaderKey(2, outputs, NirShaderKey{});
      const auto* cached_gs = FindDiskShader(gs_key);
      DiskShader fresh_gs;
      if (!cached_gs) {
        DekoShaderBinary binary;
        std::string gs_error;
        if (!BuildRectListGeometryShader(shader.outputs_written, binary, gs_error)) {
          return skip("rect list geometry shader: " + gs_error);
        }
        fresh_gs.control = std::move(binary.control);
        fresh_gs.code = std::move(binary.code);
        StoreDiskShader(gs_key, fresh_gs);
      }
      const auto& gs = cached_gs ? *cached_gs : fresh_gs;
      if (!vk_.LoadShader(gs.code.data(), uint32_t(gs.code.size()), gs.control.data(), pipeline->shaders[2])) {
        return skip("no shader memory");
      }
    }
    if (!vk_.LoadShader(shader.code.data(), uint32_t(shader.code.size()), shader.control.data(),
                        pipeline->shaders[stage])) {
      return skip("no shader memory");
    }
    if (stage == 1 && REXCVAR_GET(mw12_vs_unread_exports_off)) {
      nir_key.interpolators_read = shader.interpolators_read;
    }
  }
  gpu::dk::Device(vk_).CreateGraphicsPipeline(state, &pipeline->shaders[0],
                                              stages > 1 ? &pipeline->shaders[1] : nullptr, pipeline->pipeline,
                                              key.rect_list ? &pipeline->shaders[2] : nullptr);
  const gpu::PipelineHandle handle = &pipeline->pipeline;
  std::lock_guard<std::mutex> lock(pipeline_mutex_);
  deko_pipelines_.push_back(std::move(pipeline));
  return handle;
}
#endif

}  // namespace mw12::render
