// MW12 renderer: the graphics system. Owns the GPU's MMIO registers, the ring thread that executes
// the game's command stream (command_stream.h), the vblank thread and interrupt delivery, and the host
// presentation objects. Milestone R0: draws are counted, nothing is rendered yet.

#include "gpu_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/kernel/xboxkrnl/video.h>
#include <rex/logging.h>
#include <rex/system/frame_trace.h>
#include <rex/system/function_dispatcher.h>
#include <rex/system/interfaces/graphics.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>
#include <rex/system/xthread.h>
#include <rex/thread.h>
#include <rex/ui/presenter.h>
#include <rex/ui/vulkan/provider.h>
#include <rex/ui/windowed_app_context.h>

#include "command_stream.h"
#include "flight.h"
#include "memexport.h"
#include "switch_host.h"
#include "bench.h"
#include "renderer.h"
#include "shader_library.h"

REXCVAR_DECLARE(int32_t, mw12_tile_replay);
REXCVAR_DECLARE(bool, mw12_lock_probe);
#if defined(__SWITCH__)
// Present only in a build with REXGLUE_SWITCH_MALLOC_COUNT (sdk/src/ui/switch_malloc_count.cpp).
extern "C" int RexMallocCountSnapshot(uint64_t (*out)[4], int max_slots) __attribute__((weak));
#endif
// 2026-11-26: the report (~45 lines from the ring thread) every 5 s was a good share of the log the SD card has to
// take during play; telemetry tools (live_ab.py, capture.py, playtest_collect.py) set it back to 5 live.
#if defined(__SWITCH__)
REXCVAR_DEFINE_INT32(mw12_report_seconds, 30, "MW12",
#else
REXCVAR_DEFINE_INT32(mw12_report_seconds, 5, "MW12",
#endif
                     "MW12 renderer (live): seconds between the [mw12r] renderer reports in the log (5 for "
                     "measurements; 30 by default on the Switch)");
REXCVAR_DEFINE_BOOL(mw12_shader_load_cache, true, "MW12",
                    "Shader loads by address: the same bytes at the same place as the last load reuse its result "
                    "(one memcmp) instead of hashing the microcode twice");
REXCVAR_DEFINE_INT32(mw12_shader_load_diag, 0, "MW12",
                     "Diagnostics, bits: 1 = log shader load counts and ring time per frame, 2 = also work out every "
                     "cached load the old way and count mismatches");
REXCVAR_DEFINE_BOOL(mw12_skip_renderer_draws, false, "MW12",
                    "Diagnostic: normal draws are dropped before the renderer (resolves and word copies still run) - "
                    "the ceiling of a free renderer behind the ring; nothing is drawn");
REXCVAR_DEFINE_BOOL(mw12_renderer, false, "MW12",
                    "Render with the game-specific renderer (docs/mw12-renderer.md) instead of the "
                    "Xenos emulation plugin");
REXCVAR_DEFINE_STRING(mw12_shader_library, "", "MW12",
                      "Shader library of the MW12 renderer (tools/shaders); empty: mw12_shaders.bin next "
                      "to the executable");
REXCVAR_DEFINE_BOOL(mw12_draw, true, "MW12", "MW12 renderer: record draws (false: command stream only)");
REXCVAR_DEFINE_INT32(mw12_nvk_copy_engine, 11, "MW12",
                     "MW12 renderer (Switch, mesa-switch): copies done by the copy engine instead of vk_meta shaders, a "
                     "mask: 1 image to buffer (readbacks), 2 buffer to image (uploads), 4 image to image (resolves), 8 "
                     "buffer to buffer; -1: Mesa's own choice (NVK_COPY_ENGINE). Image to image by shaders: the 3D "
                     "engine copies the 1280x704 resolves and restores faster (console nir53, 2 min: GPU 36.5 vs 38.1 "
                     "ms a frame, 26.8 vs 25.9 fps); the rest by the copy engine (shaders cost the record thread ~30 ms "
                     "a frame when they did all of them, October)");
REXCVAR_DEFINE_INT32(mw12_nvk_copy_engine_ab, 0, "MW12",
                     "MW12 renderer (Switch): N > 0 alternates every N stats reports between all copies by shaders "
                     "and mw12_nvk_copy_engine's mask (all if -1), to compare them in one session");
REXCVAR_DEFINE_INT32(mw12_anisotropy_max, 0, "MW12",
                     "MW12 renderer: the largest anisotropic filtering a sampler gets (0: what the game asks for)");
REXCVAR_DEFINE_INT32(mw12_anisotropy_ab, 0, "MW12",
                     "MW12 renderer: N > 0 alternates every N stats reports between mw12_anisotropy_max and "
                     "mw12_anisotropy_ab_max, to measure the GPU time in one session");
REXCVAR_DEFINE_INT32(mw12_anisotropy_ab_max, 1, "MW12",
                     "MW12 renderer: the other cap mw12_anisotropy_ab uses (MW12 asks for 4x at most: 1 = none)");
REXCVAR_DEFINE_BOOL(mw12_early_writes, false, "MW12",
                    "MW12 renderer: the command stream's writes to guest memory (fences, memory writes) land when "
                    "the ring reaches them, as the SDK's emulation does, not after the GPU work before them (the game "
                    "waits for its frame fence less; GPU results it reads may be a frame old)");
REXCVAR_DEFINE_INT32(mw12_early_writes_ab, 0, "MW12",
                     "MW12 renderer: N > 0 alternates mw12_early_writes off and on every N stats reports");
REXCVAR_DEFINE_INT32(mw12_nvk_copy_engine_ab_alt, 0, "MW12",
                     "MW12 renderer (Switch): the other mask mw12_nvk_copy_engine_ab alternates with (0: all copies "
                     "by shaders)");

REXCVAR_DEFINE_INT32(mw12_ring_cores, 0, "MW12",
                     "Switch: cores the renderer's GPU ring thread may run on (bit mask, 1 = core 0, 8 = core 3; 0: as "
                     "created); applied live");

#if defined(__SWITCH__)
extern "C" uint32_t RexSwitchCurrentThreadHandle();

#endif

#if defined(MW12_PGO_GENERATE)
extern "C" void __gcov_dump(void);
extern "C" void __gcov_reset(void);
#include <cstdio>
#include <sys/stat.h>
// GCC on a Windows host joins the profile directory and the gcda name with a backslash
// ("sdmc:/switch/mw12/pgo\CMakeFiles#...gcda"), which the SD cannot hold in a file name: libgcov's fopen
// (linked with --wrap=fopen in the instrumented build) gets forward slashes.
extern "C" FILE* __real_fopen(const char* path, const char* mode);
extern "C" FILE* __wrap_fopen(const char* path, const char* mode) {
  if (path && std::strstr(path, ".gcda")) {
    std::string fixed(path);
    std::replace(fixed.begin(), fixed.end(), '\\', '/');
    return __real_fopen(fixed.c_str(), mode);
  }
  return __real_fopen(path, mode);
}
#endif

namespace mw12::render {

extern std::atomic<uint64_t> g_swap_count;  // SwapCount()

namespace {

using rex::X_STATUS;
using Clock = std::chrono::steady_clock;

#if defined(__SWITCH__)
// The console profiler's game frame counter (rex_perfil.log "juego N fps" and the FPS overlay); the xenia command
// processor counted it, this renderer did not.
extern "C" void RexSwitchPerfCount(unsigned id);
#endif

// A fast hash of shader microcode (four independent lanes of 64 bits): the key of the microcode seen.
uint64_t FastCodeHash(const uint32_t* code, uint32_t dwords) {
  constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
  uint64_t lanes[4] = {kMul ^ dwords, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
  uint32_t i = 0;
  for (; i + 8 <= dwords; i += 8) {
    for (uint32_t l = 0; l < 4; ++l) {
      uint64_t v;
      std::memcpy(&v, code + i + l * 2, 8);
      lanes[l] = (lanes[l] ^ v) * kMul;
      lanes[l] ^= lanes[l] >> 29;
    }
  }
  uint64_t h = lanes[0] ^ (lanes[1] * 3) ^ (lanes[2] * 5) ^ (lanes[3] * 7);
  for (; i < dwords; ++i) {
    h = (h ^ code[i]) * kMul;
    h ^= h >> 29;
  }
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 33;
  return h;
}

// GPU registers the game reads through MMIO with fixed answers (as the SDK's graphics system).
constexpr uint32_t kRegRbEdramTiming = 0x0F00;
constexpr uint32_t kRegRbBcControl = 0x0F01;
constexpr uint32_t kRegCpRbWptr = 0x01C5;
constexpr uint32_t kRegD1ModeVCounter = 0x194C;
constexpr uint32_t kRegInterruptStatus = 0x1951;
constexpr uint32_t kRegD1ModeViewportSize = 0x1961;

class GpuSystem final : public rex::system::IGraphicsSystem, public CommandStream::Listener {
 public:
  GpuSystem() = default;
  ~GpuSystem() override { Shutdown(); }

  X_STATUS SetupPresentation(rex::ui::WindowedAppContext* app_context) override {
    if (presenter_) {
      return X_STATUS_SUCCESS;
    }
    app_context_ = app_context;
#if defined(MW12_DEKO3D)
    // The renderer draws and presents through deko3d (docs/d2-deko3d-backend.md): no Vulkan device and no presenter
    // (NVK beside deko3d made NVK stall).
    return X_STATUS_SUCCESS;
#endif
    if (!provider_) {
      // The translated shaders need bindless descriptor features the device only enables on request.
      rex::cvar::SetFlagByName("vulkan_native_shader_features", "true");
      provider_ = rex::ui::vulkan::VulkanProvider::Create(true, true);
      if (!provider_) {
        REXLOG_ERROR("[mw12r] cannot create the Vulkan device");
        return X_STATUS_UNSUCCESSFUL;
      }
    }
    auto create = [this]() { presenter_ = provider_->CreatePresenter(); };
    if (app_context_) {
      app_context_->CallInUIThreadSynchronous(create);
    } else {
      create();
    }
    if (!presenter_) {
      REXLOG_ERROR("[mw12r] cannot create the presenter");
      return X_STATUS_UNSUCCESSFUL;
    }
    return X_STATUS_SUCCESS;
  }

  X_STATUS SetupGuestGpu(rex::runtime::FunctionDispatcher* dispatcher,
                         rex::system::KernelState* kernel_state) override {
    dispatcher_ = dispatcher;
    kernel_state_ = kernel_state;
    memory_ = dispatcher->memory();
    stream_ = std::make_unique<CommandStream>(memory_, this);
    if (!memory_->AddVirtualMappedRange(0x7FC80000, 0xFFFF0000, 0x0000FFFF, this, &ReadMmio,
                                        &WriteMmio)) {
      REXLOG_ERROR("[mw12r] cannot map the GPU registers");
      return X_STATUS_UNSUCCESSFUL;
    }
    running_.store(true, std::memory_order_release);
    report_start_ = Clock::now();
    // The renderer before the ring thread: the record thread's copy of the registers starts with the stream's.
#if defined(MW12_DEKO3D)
    const bool have_gpu = true;  // the renderer makes its own deko3d device
#else
    const bool have_gpu = provider_ != nullptr;
#endif
    if (REXCVAR_GET(mw12_draw) && have_gpu) {
      std::filesystem::path library_path = REXCVAR_GET(mw12_shader_library);
      if (library_path.empty()) {
        library_path = rex::filesystem::GetExecutableFolder() / "mw12_shaders.bin";
      }
      if (library_.Load(library_path)) {
        renderer_ = std::make_unique<Renderer>();
        if (!renderer_->Initialize(provider_.get(), memory_, &library_)) {
          REXLOG_ERROR("[mw12r] renderer initialization failed: command stream only");
          renderer_.reset();
        }
      }
    }
    if (renderer_) {
      BenchStart();
      renderer_->AttachStream(stream_.get(), [this](uint32_t source, uint32_t cpu) { Interrupt(source, cpu); });
      renderer_->SetEarlyWrites(REXCVAR_GET(mw12_early_writes));
      if (renderer_->threaded()) {
        // A guest thread of its own: it delivers the stream's interrupts (guest callbacks).
        record_thread_ = rex::system::object_ref<rex::system::XHostThread>(new rex::system::XHostThread(
            kernel_state_, 256 * 1024, 0, [this]() {
              renderer_->BackLoop();
              return 0;
            }));
        record_thread_->set_name("MW12 GPU record");
        record_thread_->Create();
      }
    }
    vblank_thread_ = rex::system::object_ref<rex::system::XHostThread>(new rex::system::XHostThread(
        kernel_state_, 128 * 1024, 0, [this]() { return VblankLoop(); }));
    vblank_thread_->set_name("MW12 GPU vblank");
    vblank_thread_->Create();
    ring_thread_ = rex::system::object_ref<rex::system::XHostThread>(new rex::system::XHostThread(
        kernel_state_, 256 * 1024, 0, [this]() { return RingLoop(); }));
    ring_thread_->set_name("MW12 GPU ring");
    ring_thread_->Create();
    REXLOG_INFO("[mw12r] MW12 renderer ({})", renderer_ ? "drawing" : "command stream only");
    return X_STATUS_SUCCESS;
  }

  bool has_presentation() const override { return presenter_ != nullptr; }
  rex::ui::GraphicsProvider* provider() const override { return provider_.get(); }
  rex::ui::Presenter* presenter() const override { return presenter_.get(); }

  void SetInterruptCallback(uint32_t callback, uint32_t user_data) override {
    interrupt_data_.store(user_data, std::memory_order_release);
    interrupt_callback_.store(callback, std::memory_order_release);
  }

  void InitializeRingBuffer(uint32_t ptr, uint32_t size_log2) override {
    std::lock_guard<std::mutex> lock(ring_mutex_);
    // (1 << (size_log2 + 3)) bytes, as the SDK's CommandProcessor reads it.
    ring_dwords_ = uint32_t(1) << (size_log2 + 1);
    ring_base_ = ptr;
    ring_read_ = 0;
    ++ring_generation_;
  }

  void EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2) override {
    // RB_BLKSZ: log2 of the quadwords read between read pointer updates.
    if (stream_) {
      stream_->SetReadPointerStep((uint32_t(1) << block_size_log2) >> 2);
    }
    read_pointer_address_.store(ptr, std::memory_order_release);
  }

  void Shutdown() override {
    const bool was_running = running_.load();
    if (running_.exchange(false)) {
      if (stream_) {
        stream_->Stop();
      }
      ring_cv_.notify_all();
      if (ring_thread_) {
        ring_thread_->Wait(0, 0, 0, nullptr);
        ring_thread_.reset();
      }
      if (vblank_thread_) {
        vblank_thread_->Wait(0, 0, 0, nullptr);
        vblank_thread_.reset();
      }
      if (record_thread_) {
        renderer_->StopBack();
        record_thread_->Wait(0, 0, 0, nullptr);
        record_thread_.reset();
      }
    }
    (void)was_running;
    if (renderer_) {
      renderer_->Shutdown();
      renderer_.reset();
    }
    if (presenter_) {
      if (app_context_) {
        app_context_->CallInUIThreadSynchronous([this]() { presenter_.reset(); });
      }
      presenter_.reset();
    }
    provider_.reset();
  }

  // --- CommandStream::Listener ---

  void OnDirectRun(bool begin) override {
    if (renderer_) renderer_->OnDirectRun(begin);
  }

  void OnDraw(const CommandStream::Draw& draw) override {
    const uint32_t* regs = stream_->registers();
    draw_history_[draw_history_position_++ % draw_history_.size()] = {
        vertex_shader_hash_, pixel_shader_hash_, draw.initiator, regs[0x2208] /* RB_MODECONTROL */,
        regs[0x2318] /* RB_COPY_CONTROL */, regs[0x2319] /* RB_COPY_DEST_BASE */};
    if (stream_->in_later_tile() && draw.tile > 0) {
      // A later tile's draw (mw12_tile_replay): the renderer leaves it out (it still notes the tile's window offset).
      // With the replay's shader loads skipped the bound shaders are the first tile's: no word copy is run for it.
      later_tile_word_copies_ += vertex_shader_is_word_copy_ ? 1 : 0;
      if (stream_->skipping_tile_replay()) {
        if (renderer_) {
          renderer_->OnDraw(stream_->registers(), draw);
        }
        return;
      }
    }
    if (vertex_shader_is_word_copy_) {
      // Run on the CPU, in stream order with the GPU work (what it copies may come from a memory export).
      if (renderer_) {
        renderer_->OnWordCopy(stream_->registers(), draw);
      } else {
        memexport_words_ += ExecuteMemexportWordCopy(memory_, stream_->registers(), draw);
      }
      return;  // never rasterized
    }
    // Ceiling test (diagnostic, live): normal draws are dropped before the renderer - no draw preparation, no record,
    // no GPU work for them; resolves (copy mode) and word copies still run, so the game's readbacks keep coming.
    if (REXCVAR_GET(mw12_skip_renderer_draws) && (regs[0x2208] & 7) != 6) {
      return;
    }
    if (renderer_) {
      renderer_->OnDraw(stream_->registers(), draw);
    }
  }

  void OnShaderLoad(uint32_t type, uint32_t guest_address, const uint32_t* code,
                    uint32_t dword_count) override {
    // 1,300 loads a frame of a few hundred shaders: the FNV-1a hash the logs name them by (a chain of one
    // multiply per dword) and the word-copy check are worked out once per microcode.
    const int32_t diag = REXCVAR_GET(mw12_shader_load_diag);
    // A load by address (IM_LOAD) of the same place and the same bytes as before is the same microcode: one memcmp
    // of the copy kept for the place (exact against current memory, so nothing about page writes matters). Immediate
    // loads (the code sits in a command buffer, no address) take the full path.
    const bool by_address = guest_address != 0;
    const bool use_places = by_address && REXCVAR_GET(mw12_shader_load_cache);
    const uint64_t place_key = uint64_t(guest_address) | (uint64_t(dword_count) << 32) | (uint64_t(type) << 56);
    const KnownCode* known = nullptr;
    bool first_time = false, fast = false;
    if (use_places) {
      auto place = places_.find(place_key);
      if (place != places_.end() && std::memcmp(place->second.copy.data(), code, size_t(dword_count) * 4) == 0) {
        known = place->second.known;
        fast = true;
      }
    }
    if (!fast || diag & 2) {
      const uint64_t key = FastCodeHash(code, dword_count) ^ (uint64_t(type) << 63);
      auto found = known_code_.find(key);
      first_time = found == known_code_.end();
      if (first_time) {
        KnownCode made;
        made.fnv = 14695981039346656037ull;
        for (uint32_t i = 0; i < dword_count; ++i) {
          made.fnv = (made.fnv ^ __builtin_bswap32(code[i])) * 1099511628211ull;
        }
        made.word_copy = type == 0 && IsMemexportWordCopy(code, dword_count);
        found = known_code_.emplace(key, made).first;
      }
      if (fast) {
        // Verify mode: the old way as well, the same entry must come out.
        if (&found->second != known && ++shader_load_mismatches_ <= 16) {
          REXLOG_WARN("[mw12r] shader load cache MISMATCH at {:08X} ({} dwords, type {}): hash {:016X} vs cached {:016X}",
                      guest_address, dword_count, type, found->second.fnv, known->fnv);
        }
        first_time = false;
      } else {
        known = &found->second;  // unordered_map references stay valid across rehash (nothing is ever erased)
        if (use_places) {
          if (places_.size() >= 4096) {
            places_.clear();  // streaming moves shaders around; start over rather than grow
          }
          Place& place = places_[place_key];
          place.copy.assign(code, code + dword_count);
          place.known = known;
        }
      }
    }
    if (diag & 1) {
      ++shader_load_counts_[by_address ? 0 : 1];
      shader_load_counts_[by_address ? 2 : 3] += fast;
    }
    const uint64_t code_hash = known->fnv;
    (type == 0 ? vertex_shader_hash_ : pixel_shader_hash_) = code_hash;
    if (renderer_) {
      renderer_->OnShaderLoad(type, code, dword_count, code_hash);
    }
    if (type == 0) {
      vertex_shader_is_word_copy_ = known->word_copy;
      // R0 diagnostics: small vertex shaders, once each (the memexport word copy is 27 dwords).
      if (first_time && dword_count <= 40) {
        uint64_t hash = 14695981039346656037ull;
        for (uint32_t i = 0; i < dword_count; ++i) {
          hash = (hash ^ __builtin_bswap32(code[i])) * 1099511628211ull;
        }
        if (small_vertex_shaders_.insert(hash).second) {
          REXLOG_INFO("[mw12r] vertex shader {:08X}: {} dwords, word copy {}, first {:08X} {:08X} {:08X}",
                      guest_address, dword_count, vertex_shader_is_word_copy_,
                      __builtin_bswap32(code[0]), __builtin_bswap32(code[1]),
                      __builtin_bswap32(code[2]));
        }
      }
    }
  }

  void OnSwap(uint32_t frontbuffer, uint32_t width, uint32_t height) override {
    rex::trace::Point(rex::trace::kRingSwap, uint32_t(frames_));
    g_swap_count.fetch_add(1, std::memory_order_relaxed);
#if defined(__SWITCH__)
    RexSwitchPerfCount(0);
#endif
    (void)frontbuffer;
    (void)width;
    (void)height;
    if (renderer_) {
      renderer_->OnSwap(presenter_.get(), frontbuffer, width, height);
      stream_->SetMergedTilePitch(renderer_->merged_tile_pitch());
    }
    ++frames_;
  }

  void OnInterrupt(uint32_t source, uint32_t cpu) override {
    // Delivered once the work before it is done (the game's callback may look at its results).
    if (renderer_) {
      renderer_->OnInterrupt(source, cpu);
    } else {
      Interrupt(source, cpu);
    }
  }

  void OnReadPointer(uint32_t ring_position) override { WriteReadPointer(ring_position); }

  void OnWait() override {
    // The stream waits for the game's CPU: start the GPU on what was recorded. If results for guest memory are
    // pending, the CPU may be waiting for them (or for a fence behind them): the submissions that carry them are
    // waited for, not the whole GPU (the frame's later submissions were 50 ms of it at stock clocks).
    if (renderer_) {
      renderer_->OnStreamIdle(false, true);
    }
  }

  bool OnWaitPoll() override { return renderer_ && renderer_->PollPending(); }

  bool PendingGuestWord(uint32_t address, uint32_t* stored) override {
    return renderer_ && renderer_->PendingGuestWord(address, stored);
  }

  bool DeferGuestWrite(uint32_t address_and_endian, uint32_t value) override {
    if (!renderer_) {
      return false;
    }
    renderer_->OnGuestWrite(address_and_endian, value);
    return true;
  }

  bool DeferScratchWrite(uint32_t address_and_endian, uint32_t value) override {
    if (!renderer_) {
      return false;
    }
    renderer_->OnScratchWrite(address_and_endian, value);
    return true;
  }

  void OnStuckWait() override {
    if (renderer_) {
      renderer_->LogRecent();
    }
    // The draws before a stuck wait: shader hashes (FNV-1a of the microcode dwords), VGT_DRAW_INITIATOR,
    // RB_MODECONTROL, RB_COPY_CONTROL, RB_COPY_DEST_BASE.
    for (uint32_t i = 0; i < draw_history_.size(); ++i) {
      const DrawRecord& d = draw_history_[(draw_history_position_ + i) % draw_history_.size()];
      if (!d.initiator) {
        continue;
      }
      REXLOG_WARN("[mw12r]   draw vs {:016X} ps {:016X} initiator {:08X} mode {:08X} copy {:08X} dest {:08X}",
                  d.vs, d.ps, d.initiator, d.mode, d.copy_control, d.copy_dest);
    }
  }

 private:
  static uint32_t ReadMmio(void* ppc_context, void* context, uint32_t address) {
    (void)ppc_context;
    return static_cast<GpuSystem*>(context)->ReadRegister(address);
  }
  static void WriteMmio(void* ppc_context, void* context, uint32_t address, uint32_t value) {
    (void)ppc_context;
    static_cast<GpuSystem*>(context)->WriteRegister(address, value);
  }

  uint32_t ReadRegister(uint32_t address) {
    const uint32_t index = (address & 0xFFFF) / 4;
    rex::system::X_VIDEO_MODE mode;
    switch (index) {
      case kRegRbEdramTiming:
        return 0x08100748;
      case kRegRbBcControl:
        return 0x0000200E;
      case kRegD1ModeVCounter:
        rex::kernel::xboxkrnl::VdQueryVideoMode(&mode);
        return std::min(uint32_t(mode.display_height), uint32_t(0x0FFF));
      case kRegInterruptStatus:
        return 1;  // vblank
      case kRegD1ModeViewportSize:
        rex::kernel::xboxkrnl::VdQueryVideoMode(&mode);
        return (std::min(uint32_t(mode.display_width), uint32_t(0x0FFF)) << 16) |
               std::min(uint32_t(mode.display_height), uint32_t(0x0FFF));
      default:
        return stream_->ReadRegister(index);
    }
  }

  void WriteRegister(uint32_t address, uint32_t value) {
    const uint32_t index = (address & 0xFFFF) / 4;
    if (index == kRegCpRbWptr) {
      write_pointer_.store(value, std::memory_order_release);
      {
        // An empty critical section so the wake-up is not lost between the ring thread's check and
        // its sleep.
        std::lock_guard<std::mutex> lock(ring_mutex_);
      }
      ring_cv_.notify_one();
      return;
    }
    stream_->WriteRegister(index, value);
  }

  void Interrupt(uint32_t source, uint32_t cpu) {
    const uint32_t callback = interrupt_callback_.load(std::memory_order_acquire);
    auto* thread = rex::system::XThread::GetCurrentThread();
    if (!callback || !thread) {
      return;
    }
    thread->SetActiveCpu(uint8_t(cpu == 0xFFFFFFFF ? 2 : cpu));
    uint64_t args[] = {source, interrupt_data_.load(std::memory_order_acquire)};
    dispatcher_->ExecuteInterrupt(thread->thread_state(), callback, args, 2);
  }

  int VblankLoop() {
    rex::system::X_VIDEO_MODE mode;
    rex::kernel::xboxkrnl::VdQueryVideoMode(&mode);
    // Like the SDK: the display's rate with --vsync, otherwise a vblank every millisecond (the game
    // paces itself; the SDK's default here is --vsync=false).
    const bool vsync = rex::cvar::GetFlagByName("vsync") == "true";
    const auto interval =
        vsync ? std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(
                    1.0 / std::max(1.0, double(float(mode.refresh_rate)))))
              : std::chrono::duration_cast<Clock::duration>(std::chrono::milliseconds(1));
    auto next = Clock::now() + interval;
    while (running_.load(std::memory_order_acquire)) {
      const auto now = Clock::now();
      if (now - next > std::chrono::milliseconds(250)) {
        next = now;  // after a long stall, do not replay hundreds of vblanks
      }
      while (now >= next) {
        stream_->IncrementCounter();
        Interrupt(0, 2);
        next += interval;
      }
      rex::thread::Sleep(std::chrono::milliseconds(1));
    }
    return 0;
  }

  CommandStream::PacketProfile reported_packets_;
  CommandStream::Stats reported_tile_;  // later-tile replay fields at the last report
  uint64_t later_tile_word_copies_ = 0, reported_word_copies_ = 0;
  Clock::time_point last_ring_work_ = Clock::now(), last_ring_stall_report_{};
  uint32_t ring_stall_reports_ = 0;

  int RingLoop() {
    uint32_t generation = 0;
#if defined(__SWITCH__)
    LiveCoreMask live_cores;
    flight::g_ring_handle.store(RexSwitchCurrentThreadHandle(), std::memory_order_relaxed);  // MW12 (mw12_flight)
#endif
    flight::g_running.store(true, std::memory_order_relaxed);
    while (running_.load(std::memory_order_acquire)) {
#if defined(__SWITCH__)
      live_cores.Poll("ring", REXCVAR_GET(mw12_ring_cores));
#endif
      uint32_t base, dwords, read, write;
      // Results for guest memory still on the GPU: look again soon (the record thread does with one).
      const bool pending =
          renderer_ && !renderer_->threaded() && (renderer_->HasPending() || renderer_->HasAsyncPending());
      {
        rex::trace::Span idle(rex::trace::kRingIdle);
        std::unique_lock<std::mutex> lock(ring_mutex_);
        ring_cv_.wait_for(lock, std::chrono::milliseconds(pending ? 1 : 4), [&] {
          return !running_.load(std::memory_order_acquire) || ring_generation_ != generation ||
                 (ring_dwords_ &&
                  (write_pointer_.load(std::memory_order_acquire) & (ring_dwords_ - 1)) != ring_read_);
        });
        generation = ring_generation_;
        base = ring_base_;
        dwords = ring_dwords_;
        read = ring_read_;
        write = write_pointer_.load(std::memory_order_acquire);
      }
      if (pending) {
        renderer_->ApplyCompleted();
      }
      if (!base || !dwords || (write & (dwords - 1)) == read) {
        // The game sends nothing for 3 s (it may wait for a result we never wrote): the stream's state, logged.
        if (base && Clock::now() - last_ring_work_ > std::chrono::seconds(3) && ring_stall_reports_ < 10 &&
            Clock::now() - last_ring_stall_report_ > std::chrono::seconds(3)) {
          ++ring_stall_reports_;
          last_ring_stall_report_ = Clock::now();
          REXLOG_WARN("[mw12r] STALL: ring idle 3 s at read {:X} (write {:X}, {} dwords); last packets{}", read,
                      write, dwords, stream_->RecentPackets());
        }
        continue;
      }
      last_ring_work_ = Clock::now();
      const auto start = Clock::now();
      rex::trace::Begin(rex::trace::kRingWork, read, write);
      const uint32_t new_read = stream_->ExecuteRing(base, dwords, read, write);
      rex::trace::End(rex::trace::kRingWork);
      const Clock::duration ring_took = Clock::now() - start;
      ring_busy_ += ring_took;
      flight::g_ring_busy_ns.fetch_add(  // MW12 (mw12_flight): monotonic (ring_busy_ is reset by the reports)
          uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(ring_took).count()), std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lock(ring_mutex_);
        if (ring_generation_ == generation) {
          ring_read_ = new_read;
        }
      }
      WriteReadPointer(new_read);
      // The ring is drained: results the game may wait for must not sit in an unsubmitted frame.
      if (renderer_) {
        renderer_->OnStreamIdle(true, false);
      }
    }
    return 0;
  }

  void WriteReadPointer(uint32_t ring_position) {
    if (const uint32_t address = read_pointer_address_.load(std::memory_order_acquire)) {
      const uint32_t swapped = __builtin_bswap32(ring_position);
      std::memcpy(memory_->TranslatePhysical(address), &swapped, 4);
    }
  }

  void Report() {
    const auto now = Clock::now();
    if (now - report_start_ < std::chrono::seconds(std::max(REXCVAR_GET(mw12_report_seconds), 1))) {
      return;
    }
#if defined(MW12_PGO_GENERATE)
    // Instrumented build (build_nro.ps1 -Pgo generate): the counters go to the SD every 60 s from the 4th minute
    // (the exit path may never run on Horizon); each dump is merged into the files and the counters reset.
    {
      static const auto pgo_start = now;
      static auto pgo_next = pgo_start + std::chrono::seconds(240);
      if (now >= pgo_next) {
        pgo_next = now + std::chrono::seconds(60);
        const auto dump_start = Clock::now();
        mkdir("sdmc:/switch/mw12/pgo", 0777);  // libgcov does not make it here
        __gcov_dump();
        __gcov_reset();
        REXLOG_INFO("[pgo] profile counters written ({:.1f} s)",
                    std::chrono::duration<double>(Clock::now() - dump_start).count());
      }
    }
#endif
    const CommandStream::Stats& stats = stream_->stats();
    const double seconds = std::chrono::duration<double>(now - report_start_).count();
    const uint64_t frames = std::max<uint64_t>(1, frames_ - reported_.frames);
    REXLOG_INFO(
        "[mw12r] {:.1f} fps | per frame: {} draws, {} resolves, {} packets, {} register writes, {} shader loads, {} "
        "indirect buffers (total {} for other tiles run merged), {} waits ({:.2f} ms), {} memexport words | ring busy {:.2f} ms",
        double(frames_ - reported_.frames) / seconds, (stats.draws - reported_.draws) / frames,
        (stats.resolves - reported_.resolves) / frames, (stats.packets - reported_.packets) / frames,
        (stats.register_writes - reported_.register_writes) / frames,
        (stats.shader_loads - reported_.shader_loads) / frames,
        (stats.indirect_buffers - reported_.indirect_buffers) / frames, stats.merged_tile_buffers,
        (stats.waits - reported_.waits) / frames,
        double(stats.wait_ns - reported_.wait_ns) / 1e6 / double(frames),
        (memexport_words() - reported_.memexport_words) / frames,
        std::chrono::duration<double, std::milli>(ring_busy_).count() / double(frames));
    {
      // Where the ring's time goes, by packet kind (sampled self time; type 3 by opcode).
      const CommandStream::PacketProfile& profile = stream_->packet_profile();
      uint64_t total = 0;
      std::vector<std::pair<uint64_t, uint32_t>> kinds;
      for (uint32_t k = 0; k < CommandStream::kPacketKinds; ++k) {
        const uint64_t ticks = profile.ticks[k] - reported_packets_.ticks[k];
        total += ticks;
        if (profile.count[k] != reported_packets_.count[k]) kinds.push_back({ticks, k});
      }
      std::sort(kinds.begin(), kinds.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string text;
      for (size_t i = 0; i < kinds.size() && i < 12; ++i) {
        const uint32_t k = kinds[i].second;
        const std::string name = k < 3 ? fmt::format("type{}", k) : fmt::format("op{:02X}", k - 3);
        text += fmt::format(" | {} {} ({:.0f} %)", name, (profile.count[k] - reported_packets_.count[k]) / frames,
                            total ? 100.0 * double(kinds[i].first) / double(total) : 0.0);
      }
      REXLOG_INFO("[mw12r] ring packets per frame (share of the sampled ring time){}", text);
      reported_packets_ = profile;
    }
    if (REXCVAR_GET(mw12_shader_load_diag) & 1) {
      // Ring time spent in IM_LOAD / IM_LOAD_IMMEDIATE packets (ticks of RingTicks, calibrated against the clock
      // over the period; per frame, microseconds) and what the place cache served.
      static uint64_t last_ticks[2] = {}, last_counts[4] = {}, last_tick_now = 0;
      static auto last_time = Clock::now();
      const uint64_t tick_now = RingTicks();
      const double ns = std::max(1.0, std::chrono::duration<double, std::nano>(now - last_time).count());
      const double tick_ns = last_tick_now ? double(tick_now - last_tick_now) / ns : 0.0;  // ticks per ns
      const double to_us = tick_ns > 0 ? 1.0 / (tick_ns * 1000.0 * double(frames)) : 0.0;
      const uint64_t* c = shader_load_counts_;
      REXLOG_INFO("[mw12r] shader loads per frame: by address {} ({} from the place cache), immediate {}; ring time in them "
                  "{:.1f} us by address, {:.1f} us immediate; cache {} places, mismatches {} (mw12_shader_load_cache {})",
                  (c[0] - last_counts[0]) / frames, (c[2] - last_counts[2]) / frames, (c[1] - last_counts[1]) / frames,
                  double(stats.shader_load_ticks[0] - last_ticks[0]) * to_us,
                  double(stats.shader_load_ticks[1] - last_ticks[1]) * to_us, places_.size(), shader_load_mismatches_,
                  REXCVAR_GET(mw12_shader_load_cache));
      last_ticks[0] = stats.shader_load_ticks[0];
      last_ticks[1] = stats.shader_load_ticks[1];
      for (int i = 0; i < 4; ++i) last_counts[i] = c[i];
      last_tick_now = tick_now;
      last_time = now;
    }
    {
      const uint64_t constants = stats.constant_writes - reported_.constant_writes;
      const uint64_t runs = std::max<uint64_t>(1, stats.constant_runs - reported_.constant_runs);
      const uint64_t fetch = stats.fetch_writes - reported_.fetch_writes;
      const uint64_t all = stats.register_writes - reported_.register_writes;
      REXLOG_INFO("[mw12r] register writes per frame: ALU constants {} in {} runs ({:.1f} a run), fetch constants {}, "
                  "other state {}",
                  constants / frames, runs / frames, double(constants) / double(runs), fetch / frames,
                  (all - std::min(all, constants + fetch)) / frames);
      reported_.constant_writes = stats.constant_writes;
      reported_.constant_runs = stats.constant_runs;
      reported_.fetch_writes = stats.fetch_writes;
    }
    if (stats.later_tiles != reported_tile_.later_tiles) {
      const CommandStream::Stats& r = reported_tile_;
      REXLOG_INFO("[mw12r] later tiles per frame: {:.2f}, ring {:.3f} ms ({} packets) inside, skipped {} constant "
                  "dwords and {} shader loads, word copies {} | verify: {} exits, {} with constants differing ({} "
                  "dwords), {} with shaders differing (mw12_tile_replay {})",
                  double(stats.later_tiles - r.later_tiles) / double(frames),
                  double(stats.later_tile_ns - r.later_tile_ns) / 1e6 / double(frames),
                  (stats.later_tile_packets - r.later_tile_packets) / frames,
                  (stats.later_tile_constant_dwords - r.later_tile_constant_dwords) / frames,
                  (stats.later_tile_shader_loads - r.later_tile_shader_loads) / frames,
                  later_tile_word_copies_ - reported_word_copies_, stats.replay_verified - r.replay_verified,
                  stats.replay_mismatch_exits - r.replay_mismatch_exits,
                  stats.replay_mismatch_dwords - r.replay_mismatch_dwords,
                  stats.replay_shader_mismatches - r.replay_shader_mismatches, REXCVAR_GET(mw12_tile_replay));
      reported_tile_ = stats;
      reported_word_copies_ = later_tile_word_copies_;
    }
#if defined(__SWITCH__)
    // Set 4 by differences became upstream NVK's dynamic UBO delta (mesa-switch 2026-10-21): always on.
    if (&nvk_switch_dibujo) {
      static int32_t last_state = -2;
      const int32_t state = nvk_switch_dibujo.entorno;
      if (state != last_state) {
        last_state = state;
        REXLOG_INFO("[mw12r] mesa-switch shortcuts: draw path {}", nvk_switch_dibujo.entorno > 0 ? "on" : "off");
      }
    }
    if (&nvk_switch_copias && nvk_switch_copias.version == 1) {
      // The copies of this period (their mask was set at the last report), then the mask of the next one.
      static uint64_t last_engine = 0, last_shaders = 0, reports = 0;
      const uint64_t engine = nvk_switch_copias.por_motor, shaders = nvk_switch_copias.por_shaders;
      REXLOG_INFO("[mw12r] copies by the copy engine (mask {}): {} per frame, by shaders {} per frame",
                  nvk_switch_copias.motor, (engine - last_engine) / frames, (shaders - last_shaders) / frames);
      last_engine = engine;
      last_shaders = shaders;
      const int32_t mask = REXCVAR_GET(mw12_nvk_copy_engine);
      const int32_t ab = REXCVAR_GET(mw12_nvk_copy_engine_ab);
      int32_t next = mask;
      if (ab > 0) {
        next = (++reports / uint64_t(ab)) & 1 ? (mask < 0 ? 15 : mask) : REXCVAR_GET(mw12_nvk_copy_engine_ab_alt);
      }
      __atomic_store_n(&nvk_switch_copias.motor, next, __ATOMIC_RELAXED);
    }
#endif
    if (renderer_) {
      // Anisotropic filtering cap of the next period (A/B: mw12_anisotropy_ab).
      static uint64_t aniso_reports = 0;
      const int32_t aniso_ab = REXCVAR_GET(mw12_anisotropy_ab);
      int32_t aniso_cap = REXCVAR_GET(mw12_anisotropy_max);
      if (aniso_ab > 0 && ((++aniso_reports / uint64_t(aniso_ab)) & 1)) {
        aniso_cap = REXCVAR_GET(mw12_anisotropy_ab_max);
      }
      if (const uint64_t* a = renderer_->anisotropy_requests()) {
        REXLOG_INFO("[mw12r] anisotropy cap of this period {} (next {}); samplers made by requested level: 1x {} "
                    "2x {} 4x {} 8x {} 16x {}",
                    renderer_->anisotropy_cap_request_.load(std::memory_order_relaxed), aniso_cap, a[0] + a[1],
                    a[2], a[3], a[4], a[5]);
      }
      renderer_->RequestAnisotropyCap(uint32_t(std::max(aniso_cap, 0)));
      const Renderer::Stats r = renderer_->stats();
      const ShaderLibrary::Stats l = library_.stats();
      REXLOG_INFO("[mw12r] drawn {} | skipped: tile {} shader {} other {} visibility query {} shadow {} | resolves {} | "
                  "unexported RTs masked {} | pipelines {} targets {} | library: vertex {} found {} unknown, pixel {} found {} unknown | resolved "
                  "images {} (current {}), cached textures {}, gpu views {} | watched page runs {} ({} pages, "
                  "dropped {} times, {} unused textures' watches dropped)",
                  r.draws, r.skipped_tile, r.skipped_shader, r.skipped_other, r.skipped_viz, r.skipped_shadow,
                  r.resolves, r.rt_unwritten_draws, r.pipelines,
                  r.targets, l.vertex_found, l.vertex_unknown, l.pixel_found, l.pixel_unknown, r.resolved_images,
                  r.resolved_current, r.cached_textures, r.cached_gpu_views, r.watch_runs, r.watch_pages,
                  r.watch_drops, r.watch_trimmed);
      REXLOG_INFO("[mw12r] guest memory: resolve readbacks {} (off the writeback list, not read back: {}) | memory export draws {} ({} KB) | deferred "
                  "writes {} | flushes {} | point draws {} | colour clears through depth {} | watch faults {} (hot "
                  "pages {}, changes found {}) | texture loads from hot page copies {} ({} pages differed from "
                  "memory)",
                  r.resolve_readbacks, r.resolve_readbacks_unlisted, r.memexport_draws, r.memexport_bytes / 1024, r.deferred_writes, r.flushes,
                  r.point_draws, r.edram_clears, r.watch_faults, r.hot_pages, r.hot_changes, r.hot_snapshot_loads,
                  r.hot_snapshot_differ);
      {
        // mw12_lock_probe: hot_copy_mutex_ per frame (ticks = 19.2 MHz counter; ms = ticks / 19200).
        static uint64_t last_probe[8] = {};
        if (r.lock_probe[0] || r.lock_probe[4]) {
          uint64_t d[8];
          for (int i = 0; i < 8; ++i) {
            d[i] = r.lock_probe[i] - last_probe[i];
            last_probe[i] = r.lock_probe[i];
          }
          const double f = double(frames ? frames : 1), ms = 19200.0;
          REXLOG_INFO("[mw12r] lock probe per frame: HotSnapshot {:.1f} calls, wait {:.3f} ms, hold {:.3f} ms, hot pages "
                      "scanned {:.0f} | PollHotPages {:.1f} calls, {:.1f} lock takes, lock wait {:.3f} ms, total {:.3f} ms",
                      double(d[0]) / f, double(d[1]) / ms / f, double(d[2]) / ms / f, double(d[3]) / f, double(d[4]) / f,
                      double(d[7]) / f, double(d[5]) / ms / f, double(d[6]) / ms / f);
        }
      }
#if defined(__SWITCH__)
      if (RexMallocCountSnapshot && REXCVAR_GET(mw12_lock_probe)) {
        static uint64_t last_m[48][4] = {};
        uint64_t now_m[48][4];
        const int n = RexMallocCountSnapshot(now_m, 48);
        std::string line;
        for (int i = 0; i < n; ++i) {
          const double m = double(now_m[i][1] - last_m[i][1]) / double(frames ? frames : 1);
          const double fr = double(now_m[i][2] - last_m[i][2]) / double(frames ? frames : 1);
          const double kb = double(now_m[i][3] - last_m[i][3]) / 1024.0 / double(frames ? frames : 1);
          if (m >= 0.5 || fr >= 0.5) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " [h%x malloc %.1f free %.1f %.1fKB]", unsigned(now_m[i][0]), m, fr, kb);
            line += buf;
          }
          for (int k = 0; k < 4; ++k) last_m[i][k] = now_m[i][k];
        }
        REXLOG_INFO("[mw12r] malloc per frame by thread handle:{}", line);
      }
#endif
      REXLOG_INFO("[mw12r] per frame: GPU gaps between frames {:.2f} ms (presenter, its waits), inside frames {:.2f} ms",
                  double(renderer_->gpu_frame_gap_ns() - reported_.gpu_frame_gap_ns) / 1e6 / double(frames),
                  double(renderer_->gpu_inner_gap_ns() - reported_.gpu_inner_gap_ns) / 1e6 / double(frames));
      reported_.gpu_frame_gap_ns = renderer_->gpu_frame_gap_ns();
      reported_.gpu_inner_gap_ns = renderer_->gpu_inner_gap_ns();
      REXLOG_INFO("[mw12r] per frame: GPU busy {:.2f} ms, blocked on the GPU {:.2f} ms (idle waits {}: {:.2f} ms; "
                  "word copy {}, interrupt {}, stream wait {}), "
                  "{} submissions, {} resolve readbacks, {} texture reloads, vertex data {} KB, index data {} KB | kept "
                  "data: {} used, {} copied ({} KB), {} rewritten | early submissions {} | callbacks at the ring {}, after the GPU {}",
                  double(renderer_->gpu_busy_ns() - reported_.gpu_busy_ns) / 1e6 / double(frames),
                  double(renderer_->gpu_wait_ns() - reported_.gpu_wait_ns) / 1e6 / double(frames),
                  double(r.idle_waits - reported_.idle_waits) / double(frames),
                  double(r.idle_wait_ns - reported_.idle_wait_ns) / 1e6 / double(frames),
                  double(r.idle_reasons[0] - reported_.idle_reasons[0]) / double(frames),
                  double(r.idle_reasons[1] - reported_.idle_reasons[1]) / double(frames),
                  double(r.idle_reasons[2] - reported_.idle_reasons[2]) / double(frames),
                  (renderer_->submissions() - reported_.submissions) / frames,
                  (r.resolve_readbacks - reported_.readbacks) / frames,
                  (renderer_->texture_reloads() - reported_.reloads) / frames,
                  (r.vertex_bytes - reported_.vertex_bytes) / frames / 1024,
                  (r.index_bytes - reported_.index_bytes) / frames / 1024,
                  (r.kept_hits - reported_.kept_hits) / frames, (r.kept_copies - reported_.kept_copies) / frames,
                  (r.kept_bytes - reported_.kept_bytes) / frames / 1024,
                  (r.kept_rewritten - reported_.kept_rewritten) / frames,
                  (r.early_submissions - reported_.early_submissions) / frames,
                  (r.cp_callbacks - reported_.cp_callbacks) / frames, (r.cp_deferred - reported_.cp_deferred) / frames);
      reported_.cp_deferred = r.cp_deferred;
      reported_.early_submissions = r.early_submissions;
      reported_.cp_callbacks = r.cp_callbacks;
      // Early writes for the next period (mw12_early_writes, alternating with mw12_early_writes_ab): this period's
      // mode and how many writes landed early per frame.
      {
        static uint64_t reports = 0, last_early = 0;
        REXLOG_INFO("[mw12r] early stream writes {}: {} per frame", renderer_->early_writes() ? "on" : "off",
                    (r.early_writes - last_early) / frames);
        last_early = r.early_writes;
        const int32_t ab = REXCVAR_GET(mw12_early_writes_ab);
        renderer_->SetEarlyWrites(ab > 0 ? ((++reports / uint64_t(ab)) & 1) != 0 : REXCVAR_GET(mw12_early_writes));
      }
      reported_.kept_hits = r.kept_hits;
      reported_.kept_copies = r.kept_copies;
      reported_.kept_bytes = r.kept_bytes;
      reported_.kept_rewritten = r.kept_rewritten;
      reported_.idle_waits = r.idle_waits;
      std::copy(r.idle_reasons, r.idle_reasons + 3, reported_.idle_reasons);
      reported_.idle_wait_ns = r.idle_wait_ns;
      reported_.vertex_bytes = r.vertex_bytes;
      reported_.index_bytes = r.index_bytes;
      reported_.gpu_busy_ns = renderer_->gpu_busy_ns();
      // The ring thread's time in the parts of the draws (time stamp counter, scaled by this period).
      const uint64_t tsc = Renderer::Ticks();
      const uint64_t* phases = renderer_->phase_ticks();
      if (reported_.tsc) {
        const double ticks_per_ms = double(tsc - reported_.tsc) / (seconds * 1e3) * double(frames);
        const auto ms = [&](int i) { return double(phases[i] - reported_.phases[i]) / ticks_per_ms; };
        REXLOG_INFO("[mw12r] {} per frame: draws {:.2f} ms (setup {:.2f}, textures {:.2f}, "
                    "pipelines {:.2f}, shared block {:.2f}, commands {:.2f}: binds {:.2f}, state {:.2f}, indices+draw "
                    "{:.2f}), resolves {:.2f} ms (copy {:.2f}, readback {:.2f}, clears {:.2f}) | setup parts: frame start {:.2f}, pass {:.2f} (targets {:.2f}, end + barrier {:.2f}, begin {:.2f}), pipeline key {:.2f}, after textures {:.2f} (barrier tracking {:.2f}) | texture lookups "
                    "{}, vertex ranges reused {}",
                    renderer_->threaded() ? "record" : "ring", ms(Renderer::kPhaseDraw), ms(Renderer::kPhaseSetup),
                    ms(Renderer::kPhaseTextures), ms(Renderer::kPhasePipeline), ms(Renderer::kPhaseShared),
                    ms(Renderer::kPhaseRecord), ms(Renderer::kPhaseBind), ms(Renderer::kPhaseState),
                    ms(Renderer::kPhaseRecord) - ms(Renderer::kPhaseBind) - ms(Renderer::kPhaseState),
                    ms(Renderer::kPhaseResolve), ms(Renderer::kPhaseResolveCopy) - ms(Renderer::kPhaseResolveReadback),
                    ms(Renderer::kPhaseResolveReadback), ms(Renderer::kPhaseResolveClear),
                    ms(Renderer::kPhaseFrameStart), ms(Renderer::kPhasePass), ms(Renderer::kPhasePassTargets),
                    ms(Renderer::kPhasePassEnd), ms(Renderer::kPhasePassBegin),
                    ms(Renderer::kPhaseKey), ms(Renderer::kPhaseAfterTextures), ms(Renderer::kPhaseBarriers),
                    (r.texture_lookups - reported_.texture_lookups) / frames,
                    (r.vertex_reused - reported_.vertex_reused) / frames);
        reported_.texture_lookups = r.texture_lookups;
        reported_.vertex_reused = r.vertex_reused;
        // The ring thread's part of the draws (vertices and constants above are its too) and the record thread's
        // whole time.
        // Record thread busy: sampled packets (base) or busy spans (lean, whose per-phase numbers above read 0); its
        // CPU time from the kernel in both modes (excludes preemption and blocking).
        const uint64_t record_cpu = renderer_->record_cpu_ns();
        const double record_cpu_ms =
            reported_.record_cpu_ns && record_cpu >= reported_.record_cpu_ns
                ? double(record_cpu - reported_.record_cpu_ns) / 1e6 / double(frames)
                : 0.0;
        reported_.record_cpu_ns = record_cpu;
        REXLOG_INFO("[mw12r] threads per frame: ring thread prepares draws {:.2f} ms (vertices {:.2f}, constants "
                    "{:.2f}; register writes for the record thread {:.2f}, waits {:.2f}: {} for stream blocks, {} for "
                    "GPU results) | record thread busy {:.2f} ms ({}), CPU {:.2f} ms | queue full {}, record thread "
                    "slept {}",
                    ms(Renderer::kPhasePrepare), ms(Renderer::kPhaseVertices), ms(Renderer::kPhaseConstants),
                    ms(Renderer::kPhaseRegisters), ms(Renderer::kPhaseFrontWait),
                    (r.front_block_waits - reported_.front_block_waits) / frames,
                    (r.front_syncs - reported_.front_syncs) / frames, ms(Renderer::kPhaseBackBusy),
                    renderer_->record_lean() ? "lean: busy spans, record phases not timed" : "sampled",
                    record_cpu_ms,
                    (renderer_->queue_full_waits() - reported_.queue_full_waits) / frames,
                    (renderer_->queue_sleeps() - reported_.queue_sleeps) / frames);
        reported_.front_block_waits = r.front_block_waits;
        reported_.front_syncs = r.front_syncs;
        reported_.queue_full_waits = renderer_->queue_full_waits();
        reported_.queue_sleeps = renderer_->queue_sleeps();
        {
          // Where a frame's time goes between the game's swap and the GPU finishing its work.
          const Renderer::Timeline& t = renderer_->timeline();
          const Renderer::Timeline& p = reported_.timeline;
          const double tick_ms = double(tsc - reported_.tsc) / (seconds * 1e3);
          const uint64_t n = t.frames - p.frames;
          if (n && tick_ms > 0) {
            const auto avg = [&](uint64_t now, uint64_t before) { return double(now - before) / tick_ms / double(n); };
            REXLOG_INFO("[mw12r] frame timeline per swap: period {:.1f} ms | ring parsed the swap -> submitted "
                        "{:.1f} ms -> GPU done {:.1f} ms | the game waited at the next swap {:.1f} ms ({} of {} "
                        "swaps)",
                        avg(t.period, p.period), avg(t.ring_to_submit, p.ring_to_submit),
                        avg(t.submit_to_done, p.submit_to_done), avg(t.main_wait, p.main_wait),
                        t.main_waits - p.main_waits, n);
            // Stutter: the longest period, how many frames went over 40/50/70/100 ms, and each frame over 60 ms
            // with its parts (a long period with short ring->submit and GPU times is the game's own CPU; the
            // record thread's busy time is sampled, see kTimedEvery).
            const uint64_t first = std::max(p.frames, t.frames > Renderer::kFrameLogSize
                                                          ? t.frames - Renderer::kFrameLogSize + 1 : uint64_t(0));
            double longest = 0;
            uint32_t over[4] = {};
            uint32_t logged = 0;
            for (uint64_t i = std::max<uint64_t>(first, 1); i < t.frames; ++i) {
              const Renderer::FrameTimes& f = t.log[i % Renderer::kFrameLogSize];
              const double period = double(f.period) / tick_ms;
              longest = std::max(longest, period);
              over[0] += period > 40;
              over[1] += period > 50;
              over[2] += period > 70;
              over[3] += period > 100;
              if (period > 60 && logged < 12) {
                ++logged;
                REXLOG_INFO("[mw12r] long frame {}: period {:.1f} ms | ring->submit {:.1f} ms, GPU {:.1f} ms, "
                            "record thread busy {:.1f} ms, waited {:.1f} ms for the queue lock | {} pipelines made, {} "
                            "textures loaded in {:.1f} ms",
                            i, period, double(f.ring_to_submit) / tick_ms, double(f.submit_to_done) / tick_ms,
                            double(f.record_busy) / tick_ms, double(f.queue_lock_ns) / 1e6, f.pipelines, f.textures,
                            double(f.texture_load_ns) / 1e6);
              }
            }
            REXLOG_INFO("[mw12r] frame periods: longest {:.1f} ms | over 40 ms {}, over 50 ms {}, over 70 ms {}, "
                        "over 100 ms {} (of {})",
                        longest, over[0], over[1], over[2], over[3], n);
          }
          reported_.timeline = t;
        }
        if (const uint64_t* misses = renderer_->texture_misses()) {
          const auto per = [&](uint64_t now, uint64_t before) { return (now - before) / frames; };
          {
            std::string ends;
            for (uint32_t i = 0; i < Renderer::kEndCount; ++i) {
              const uint64_t n = per(r.pass_ends[i], reported_.pass_ends[i]);
              if (n) ends += fmt::format(" | {} {}", Renderer::kPassEndNames[i], n);
            }
            REXLOG_INFO("[mw12r] pass ends per frame by reason{}", ends);
            static uint64_t why_reported[6] = {};
            if (const uint64_t* why = renderer_->needs_upload_why()) {
              REXLOG_INFO("[mw12r] upload checks that said yes, per frame: cube {} | dirty {} | streaming {} | depth as "
                          "colour {} | edge pad {} | not loaded {}",
                          per(why[0], why_reported[0]), per(why[1], why_reported[1]), per(why[2], why_reported[2]),
                          per(why[3], why_reported[3]), per(why[4], why_reported[4]), per(why[5], why_reported[5]));
              std::copy(why, why + 6, why_reported);
            }
            static uint64_t cube_reported[10] = {};
            if (const uint64_t* c = renderer_->cube_checks()) {
              REXLOG_INFO("[mw12r] cube checks per frame: not a cube {}, kept {}, known without GPU faces {} | "
                          "looked at again: new {}, epoch {}, log gap {}, image near a face {}, source written {} | of "
                          "those current {}, pending {}",
                          per(c[9], cube_reported[9]), per(c[0], cube_reported[0]), per(c[8], cube_reported[8]),
                          per(c[1], cube_reported[1]),
                          per(c[2], cube_reported[2]), per(c[3], cube_reported[3]), per(c[4], cube_reported[4]),
                          per(c[5], cube_reported[5]), per(c[6], cube_reported[6]), per(c[7], cube_reported[7]));
              std::copy(c, c + 10, cube_reported);
            }
            std::copy(r.pass_ends, r.pass_ends + Renderer::kEndCount, reported_.pass_ends);
          }
          REXLOG_INFO("[mw12r] texture phase parts: memo check {:.2f} ms (hits {}, misses {}), remembered bindings "
                      "{:.2f} ms, upload check {:.2f} ms", ms(Renderer::kPhaseTexMemo),
                      per(r.slot_memo[0], reported_.slot_memo[0]), per(r.slot_memo[1], reported_.slot_memo[1]),
                      ms(Renderer::kPhaseTexCached), ms(Renderer::kPhaseTexPrecheck));
          std::copy(r.slot_memo, r.slot_memo + 2, reported_.slot_memo);
          REXLOG_INFO("[mw12r] texture lookups by binding: gpu image {} ({:.2f} ms), volatile {} ({:.2f} ms), memory {} "
                      "({:.2f} ms), none {} ({:.2f} ms), pass ended for uploads {:.2f} ms, edge pads {}, full barriers {}, passes {} ({} with no draw), resolve swaps {} (lazy {}, copied back {}, given back {}), depth hand-over {} copies saved / {} copied back, depth clears as clear attachments {} | binding "
                      "cache misses: new fetch {}, gpu images {}, resolves {}, reloads {}, writes {}",
                      per(r.lookup_kinds[0], reported_.lookup_kinds[0]), ms(Renderer::kPhaseTexGpu),
                      per(r.lookup_kinds[1], reported_.lookup_kinds[1]), ms(Renderer::kPhaseTexVolatile),
                      per(r.lookup_kinds[2], reported_.lookup_kinds[2]), ms(Renderer::kPhaseTexMemory),
                      per(r.lookup_kinds[3], reported_.lookup_kinds[3]), ms(Renderer::kPhaseTexNone),
                      ms(Renderer::kPhaseTexUploadEnd), per(r.edge_pads, reported_.edge_pads), per(r.barriers, reported_.barriers), per(r.passes, reported_.passes), per(r.empty_passes, reported_.empty_passes), per(r.resolve_swaps, reported_.resolve_swaps), per(r.lazy_swaps, reported_.lazy_swaps), per(r.lazy_restores, reported_.lazy_restores), per(r.lazy_returns, reported_.lazy_returns), per(r.handover_skips, reported_.handover_skips), per(r.handover_copies, reported_.handover_copies), per(r.depth_clear_attachments, reported_.depth_clear_attachments),
                      per(misses[0], reported_.misses[0]), per(misses[1], reported_.misses[1]),
                      per(misses[2], reported_.misses[2]), per(misses[3], reported_.misses[3]),
                      per(misses[4], reported_.misses[4]));
          std::copy(misses, misses + TextureCache::kMissCount, reported_.misses);
        }
        if (const uint64_t* lp = renderer_->texture_load_phases()) {
          const auto d = [&](int i) { return double(lp[i] - reported_.load_phases[i]) / double(frames); };
          REXLOG_INFO("[mw12r] texture loads per frame: {:.1f} block by block ({:.0f} KB) + {:.1f} by rows | ms: page "
                      "watches {:.2f}, block copies {:.2f}, row copies {:.2f}, image {:.2f}",
                      d(5), d(4) / 1024.0, d(6), d(0) / 1e6, d(1) / 1e6, d(2) / 1e6, d(3) / 1e6);
          std::copy(lp, lp + 7, reported_.load_phases);
        }
        std::copy(r.lookup_kinds, r.lookup_kinds + 4, reported_.lookup_kinds);
        reported_.edge_pads = r.edge_pads;
        reported_.barriers = r.barriers;
        reported_.passes = r.passes;
        reported_.empty_passes = r.empty_passes;
        reported_.resolve_swaps = r.resolve_swaps;
        reported_.lazy_swaps = r.lazy_swaps;
        reported_.lazy_restores = r.lazy_restores;
        reported_.lazy_returns = r.lazy_returns;
        reported_.handover_skips = r.handover_skips;
        reported_.handover_copies = r.handover_copies;
        reported_.depth_clear_attachments = r.depth_clear_attachments;
      }
      reported_.tsc = tsc;
      std::copy(phases, phases + Renderer::kPhaseCount, reported_.phases);
      reported_.readbacks = r.resolve_readbacks;
      reported_.reloads = renderer_->texture_reloads();
      reported_.gpu_wait_ns = renderer_->gpu_wait_ns();
      reported_.submissions = renderer_->submissions();
      std::string primitives;
      for (uint32_t i = 0; i < 16; ++i) {
        if (r.skipped_primitive[i]) {
          primitives += fmt::format(" {}:{}", i, r.skipped_primitive[i]);
        }
      }
      if (!primitives.empty()) {
        REXLOG_INFO("[mw12r] skipped by primitive type:{}", primitives);
      }
    }
    reported_.frames = frames_;
    reported_.draws = stats.draws;
    reported_.resolves = stats.resolves;
    reported_.packets = stats.packets;
    reported_.register_writes = stats.register_writes;
    reported_.shader_loads = stats.shader_loads;
    reported_.indirect_buffers = stats.indirect_buffers;
    reported_.waits = stats.waits;
    reported_.wait_ns = stats.wait_ns;
    // Where the ring waited for the game's CPU threads (WAIT_REG_MEM), the longest first.
    {
      const CommandStream::WaitSite* sites = stream_->wait_sites();
      std::vector<const CommandStream::WaitSite*> order;
      for (size_t i = 0; i < CommandStream::kWaitSites; ++i) {
        if (sites[i].count) {
          order.push_back(&sites[i]);
        }
      }
      std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->ns > b->ns; });
      std::string line;
      for (size_t i = 0; i < order.size() && i < 4; ++i) {
        line += fmt::format(" | {} {:08X} fn {} ref {:08X} mask {:08X}: {} waits {:.1f} ms/frame",
                            (order[i]->info & 0x10) ? "memory" : "register", order[i]->poll, order[i]->info & 7,
                            order[i]->reference, order[i]->mask, order[i]->count,
                            double(order[i]->ns) / 1e6 / double(frames));
      }
      if (!line.empty()) {
        REXLOG_INFO("[mw12r] ring waits{}", line);
      }
      stream_->ClearWaitSites();
    }
    reported_.memexport_words = memexport_words();
    ring_busy_ = {};
    report_start_ = now;
  }

  rex::ui::WindowedAppContext* app_context_ = nullptr;
  std::unique_ptr<rex::ui::vulkan::VulkanProvider> provider_;
  std::unique_ptr<rex::ui::Presenter> presenter_;

  rex::runtime::FunctionDispatcher* dispatcher_ = nullptr;
  rex::system::KernelState* kernel_state_ = nullptr;
  rex::memory::Memory* memory_ = nullptr;
  std::unique_ptr<CommandStream> stream_;
  ShaderLibrary library_;
  std::unique_ptr<Renderer> renderer_;

  std::atomic<bool> running_{false};
  std::atomic<uint32_t> interrupt_callback_{0};
  std::atomic<uint32_t> interrupt_data_{0};
  std::atomic<uint32_t> read_pointer_address_{0};
  std::atomic<uint32_t> write_pointer_{0};

  // Ring state, guarded by ring_mutex_ (the ring thread reads, InitializeRingBuffer resets).
  std::mutex ring_mutex_;
  std::condition_variable ring_cv_;
  uint32_t ring_base_ = 0;
  uint32_t ring_dwords_ = 0;
  uint32_t ring_read_ = 0;
  uint32_t ring_generation_ = 0;

  rex::system::object_ref<rex::system::XHostThread> ring_thread_;
  rex::system::object_ref<rex::system::XHostThread> record_thread_;
  rex::system::object_ref<rex::system::XHostThread> vblank_thread_;

  // Ring thread only.
  uint64_t frames_ = 0;
  Clock::duration ring_busy_{};
  Clock::time_point report_start_;
  struct {
    uint64_t frames = 0, draws = 0, resolves = 0, packets = 0, shader_loads = 0, indirect_buffers = 0,
             waits = 0, wait_ns = 0, memexport_words = 0, gpu_wait_ns = 0, gpu_busy_ns = 0, gpu_frame_gap_ns = 0, gpu_inner_gap_ns = 0, edge_pads = 0, barriers = 0, passes = 0, empty_passes = 0, resolve_swaps = 0, lazy_swaps = 0, lazy_restores = 0, lazy_returns = 0, handover_skips = 0, handover_copies = 0, depth_clear_attachments = 0, submissions = 0,
             readbacks = 0, reloads = 0, vertex_bytes = 0, index_bytes = 0, tsc = 0, texture_lookups = 0,
             vertex_reused = 0, register_writes = 0, idle_waits = 0, idle_wait_ns = 0, kept_hits = 0,
             kept_copies = 0, kept_bytes = 0, kept_rewritten = 0, early_submissions = 0, cp_callbacks = 0, cp_deferred = 0, front_block_waits = 0,
             front_syncs = 0, queue_full_waits = 0, queue_sleeps = 0, constant_writes = 0, constant_runs = 0,
             fetch_writes = 0, record_cpu_ns = 0;
    uint64_t lookup_kinds[4] = {}, misses[TextureCache::kMissCount] = {}, idle_reasons[3] = {}, slot_memo[2] = {}, pass_ends[16] = {};
    uint64_t load_phases[7] = {};
    uint64_t phases[Renderer::kPhaseCount] = {};
    Renderer::Timeline timeline;
  } reported_;
  bool vertex_shader_is_word_copy_ = false;
  uint64_t vertex_shader_hash_ = 0;
  uint64_t pixel_shader_hash_ = 0;
  struct DrawRecord {
    uint64_t vs, ps;
    uint32_t initiator, mode, copy_control, copy_dest;
  };
  std::array<DrawRecord, 24> draw_history_{};
  uint32_t draw_history_position_ = 0;
  std::unordered_set<uint64_t> small_vertex_shaders_;
  struct KnownCode {
    uint64_t fnv = 0;
    bool word_copy = false;
  };
  // Shader loads by address (OnShaderLoad): the microcode last seen at (address, size, type) and what it was worked
  // out to (known_code_ values keep their address).
  struct Place {
    std::vector<uint32_t> copy;
    const KnownCode* known = nullptr;
  };
  std::unordered_map<uint64_t, Place> places_;
  // mw12_shader_load_diag: loads by address, immediate loads, address loads served by the cache, immediate ones (0).
  uint64_t shader_load_counts_[4] = {};
  uint64_t shader_load_mismatches_ = 0;
  std::unordered_map<uint64_t, KnownCode> known_code_;  // by FastCodeHash and type
  uint64_t memexport_words_ = 0;  // without the renderer
  uint64_t memexport_words() const { return memexport_words_ + (renderer_ ? renderer_->memexport_words() : 0); }
};

}  // namespace

static std::atomic<bool> direct_stream_active{false};

bool Enabled() {
  return REXCVAR_GET(mw12_renderer);
}

std::atomic<uint64_t> g_swap_count{0};
uint64_t SwapCount() { return g_swap_count.load(std::memory_order_relaxed); }

std::unique_ptr<rex::system::IGraphicsSystem> CreateGraphicsSystem() {
  auto graphics = std::make_unique<GpuSystem>();
  direct_stream_active.store(true, std::memory_order_release);
  return graphics;
}

}  // namespace mw12::render

#if defined(_WIN32)
extern "C" __declspec(dllexport) bool Mw12DirectStreamActive() {
#else
extern "C" bool Mw12DirectStreamActive() {
#endif
  return mw12::render::direct_stream_active.load(std::memory_order_acquire);
}

// MW12 (2026-11-16, docs/cpu-path-plan.md stage 0): the flight recorder (flight.h), recorded by the ring thread.
REXCVAR_DEFINE_INT32(mw12_flight, 0, "MW12",
                     "Diagnostic (live): 1 = the flight recorder, one row per main game frame in a ring of the last "
                     "4096 (main wall / CPU and its split, sim periods, ring / record busy and CPU, GPU busy, mixer); "
                     "mw12_flight_dump writes it; 2 = also every 1024 frames (render/flight.h)");
REXCVAR_DEFINE_INT32(mw12_flight_dump, 0, "MW12",
                     "Diagnostic (live): set a new value to write the flight recorder's ring to <log dir>/flight.csv "
                     "(tools/switch/capture.py does it)");

#if defined(__SWITCH__)
extern "C" uint64_t RexSwitchThreadCpuNs(uint32_t handle);
extern "C" const char* RexSwitchLogDir(void);
#endif

namespace mw12::render::flight {
std::atomic<bool> g_on{false};
std::atomic<bool> g_running{false};
std::atomic<uint64_t> g_ring_busy_ns{0};
std::atomic<uint64_t> g_record_busy_ns{0};
std::atomic<uint64_t> g_gpu_busy_ns{0};
std::atomic<uint32_t> g_ring_handle{0};
std::atomic<uint32_t> g_record_handle{0};
#if defined(MW12_DEKO3D)
std::atomic<TestProfile> g_test_profile{TestProfile::Config};
#endif

namespace {
constexpr size_t kRows = 4096;
constexpr uint32_t kFlagTrace = 2, kFlagDumpCopy = 4;
std::atomic<int32_t> g_flag{0};
#if defined(MW12_DEKO3D)
std::atomic<bool> g_overlay_enabled{false};
std::atomic<bool> g_overlay_dump{false};
std::mutex g_overlay_mutex;
OverlayStats g_overlay_stats;
#endif

struct Row {
  uint64_t ordinal;
  double t_ms;
  float game_frame, game_cpu;
  float main_own, main_own_cpu, main_preempt, main_limiter, main_limiter_cpu, main_fence, main_fence_cpu,
      main_jobwait, main_jobwait_cpu, main_jobs, main_jobs_in_wait;
  float fences, jobwaits, main_job_runs, sim_periods;
  float ring_busy, ring_cpu, ring_swaps, record_busy, record_cpu, gpu_busy;
  float mixer, mixer_cpu, mixer_runs, worker_jobs, worker_job_runs;
  uint32_t flags;
#if defined(MW12_DEKO3D)
  int32_t test_profile;
#endif
};

// Main thread only (mw12_flight_main_frame), but the dump buffer, which the writer thread takes under its mutex.
std::vector<Row> g_ring;
size_t g_next = 0, g_filled = 0;
uint64_t g_ordinal = 0;
Clock::time_point g_t0{};
uint32_t g_pending_flags = 0;
struct Marks {
  uint64_t ring_busy, ring_cpu, swaps, record_busy, record_cpu, gpu_busy;
} g_marks{};
std::mutex g_dump_mutex;
std::condition_variable g_dump_cv;
std::vector<Row> g_dump;
bool g_dump_asked = false, g_dump_busy = false;
int32_t g_dump_seen = 0;
bool g_dump_seen_init = false;

uint64_t ThreadCpuNs(const std::atomic<uint32_t>& handle) {
#if defined(__SWITCH__)
  const uint32_t h = handle.load(std::memory_order_relaxed);
  return h ? RexSwitchThreadCpuNs(h) : 0;
#else
  (void)handle;
  return 0;
#endif
}

Marks Now() {
  return {g_ring_busy_ns.load(std::memory_order_relaxed), ThreadCpuNs(g_ring_handle), SwapCount(),
          g_record_busy_ns.load(std::memory_order_relaxed), ThreadCpuNs(g_record_handle),
          g_gpu_busy_ns.load(std::memory_order_relaxed)};
}

float Ms(uint64_t ns) { return float(double(ns) / 1e6); }
float Delta(uint64_t now, uint64_t mark) { return now >= mark && mark ? Ms(now - mark) : 0.0f; }
float Sub(uint64_t a, uint64_t b) { return a > b ? Ms(a - b) : 0.0f; }

void WriteDump() {
  std::vector<Row> rows;
  {
    std::lock_guard lock(g_dump_mutex);
    rows.swap(g_dump);
  }
#if defined(__SWITCH__)
  const std::string path = std::string(RexSwitchLogDir()) + "flight.csv";
#else
  const std::string path = "flight.csv";
#endif
  if (FILE* f = std::fopen(path.c_str(), "w")) {
    std::fprintf(f, "# mw12 flight recorder v1 (old renderer): one row per main frame (frame limiter return to "
                    "return); ms unless named; flags 2 frame_trace capture, 4 dump copy; ring / record / gpu columns "
                    "cover the same wall window, not the same guest frame; gpu_busy = submissions whose times came back "
                    "in it (render/flight.h)\n");
    std::fprintf(f, "ordinal,t_ms,game_frame,game_cpu,main_own,main_own_cpu,main_preempt,main_limiter,"
                    "main_limiter_cpu,main_fence,main_fence_cpu,main_jobwait,main_jobwait_cpu,main_jobs,"
                    "main_jobs_in_wait,fences,jobwaits,main_job_runs,sim_periods,ring_busy,ring_cpu,ring_swaps,"
                    "record_busy,record_cpu,gpu_busy,mixer,mixer_cpu,mixer_runs,worker_jobs,worker_job_runs,flags"
#if defined(MW12_DEKO3D)
                    ",test_profile"
#endif
                    "\n");
    for (const Row& r : rows) {
      std::fprintf(f,
                   "%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.0f,%.0f,%.0f,"
                   "%.3f,%.3f,%.0f,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f,%.0f,%u",
                   (unsigned long long)r.ordinal, r.t_ms, r.game_frame, r.game_cpu, r.main_own, r.main_own_cpu,
                   r.main_preempt, r.main_limiter, r.main_limiter_cpu, r.main_fence, r.main_fence_cpu, r.main_jobwait,
                   r.main_jobwait_cpu, r.main_jobs, r.main_jobs_in_wait, r.fences, r.jobwaits, r.main_job_runs,
                   r.sim_periods, r.ring_busy, r.ring_cpu, r.ring_swaps, r.record_busy, r.record_cpu, r.gpu_busy,
                   r.mixer, r.mixer_cpu, r.mixer_runs, r.worker_jobs, r.worker_job_runs, r.flags);
#if defined(MW12_DEKO3D)
      std::fprintf(f, ",%d", r.test_profile);
#endif
      std::fputc('\n', f);
    }
    std::fclose(f);
    REXLOG_INFO("[mw12-flight] wrote {} frames to {}", rows.size(), path);
  } else {
    REXLOG_WARN("[mw12-flight] cannot write {}", path);
  }
  rows.clear();
  std::lock_guard lock(g_dump_mutex);
  g_dump.swap(rows);  // the buffer back, its capacity kept
  g_dump_busy = false;
}

// A new mw12_flight_dump value (the first value seen is only latched), or every 1024 frames with mw12_flight 2 (runs
// with no live cvars, PC): the ring in order to the writer thread.
void MaybeDump() {
  const int32_t asked = REXCVAR_GET(mw12_flight_dump);
  if (!g_dump_seen_init) {
    g_dump_seen = asked;
    g_dump_seen_init = true;
    return;
  }
  const bool periodic = g_on.load(std::memory_order_relaxed) && REXCVAR_GET(mw12_flight) >= 2 && g_filled &&
                        g_ordinal % 1024 == 0;
  bool overlay_dump = false;
#if defined(MW12_DEKO3D)
  overlay_dump = g_overlay_dump.exchange(false, std::memory_order_relaxed) && g_filled;
#endif
  if (asked == g_dump_seen && !periodic && !overlay_dump) {
    return;
  }
  g_dump_seen = asked;
  {
    std::lock_guard lock(g_dump_mutex);
    if (g_dump_busy) {
      REXLOG_WARN("[mw12-flight] a dump is still being written: this request is dropped");
      return;
    }
    g_dump_busy = true;
    g_dump.clear();
    g_dump.reserve(kRows);
    const size_t first = g_filled < kRows ? 0 : g_next;
    for (size_t i = 0; i < g_filled; ++i) {
      g_dump.push_back(g_ring[(first + i) % kRows]);
    }
    g_dump_asked = true;
  }
  static std::thread* writer = nullptr;  // one for the process, never joined
  if (!writer) {
    writer = new std::thread([] {
      for (;;) {
        {
          std::unique_lock lock(g_dump_mutex);
          g_dump_cv.wait(lock, [] { return g_dump_asked; });
          g_dump_asked = false;
        }
        WriteDump();
      }
    });
  }
  g_dump_cv.notify_one();
  g_pending_flags |= kFlagDumpCopy;  // the next row's frame paid the copy
}

void AddRow(const Mw12FlightMain& m, const Marks& now) {
  Row& r = g_ring[g_next];
  r.ordinal = g_ordinal;
  r.t_ms = std::chrono::duration<double, std::milli>(Clock::now() - g_t0).count();
  r.game_frame = Ms(m.wall_ns);
  r.game_cpu = Ms(m.cpu_ns);
  const uint64_t waits = m.limiter_ns + m.fence_ns + m.jobwait_ns;
  const uint64_t waits_cpu = m.limiter_cpu_ns + m.fence_cpu_ns + m.jobwait_cpu_ns;
  r.main_own = Sub(m.wall_ns, waits);
  r.main_own_cpu = Sub(m.cpu_ns, waits_cpu);
  r.main_preempt = r.main_own > r.main_own_cpu && m.cpu_ns ? r.main_own - r.main_own_cpu : 0.0f;
  r.main_limiter = Ms(m.limiter_ns);
  r.main_limiter_cpu = Ms(m.limiter_cpu_ns);
  r.main_fence = Ms(m.fence_ns);
  r.main_fence_cpu = Ms(m.fence_cpu_ns);
  r.main_jobwait = Ms(m.jobwait_ns);
  r.main_jobwait_cpu = Ms(m.jobwait_cpu_ns);
  r.main_jobs = Ms(m.main_jobs_ns);
  r.main_jobs_in_wait = Ms(m.main_jobs_in_wait_ns);
  r.fences = float(m.fences);
  r.jobwaits = float(m.jobwaits);
  r.main_job_runs = float(m.main_jobs);
  r.sim_periods = float(m.sim_periods);
  r.ring_busy = Delta(now.ring_busy, g_marks.ring_busy);
  r.ring_cpu = Delta(now.ring_cpu, g_marks.ring_cpu);
  r.ring_swaps = float(now.swaps - g_marks.swaps);
  r.record_busy = Delta(now.record_busy, g_marks.record_busy);
  r.record_cpu = Delta(now.record_cpu, g_marks.record_cpu);
  r.gpu_busy = Delta(now.gpu_busy, g_marks.gpu_busy);
  r.mixer = Ms(m.mixer_ns);
  r.mixer_cpu = Ms(m.mixer_cpu_ns);
  r.mixer_runs = float(m.mixer_runs);
  r.worker_jobs = Ms(m.worker_jobs_ns);
  r.worker_job_runs = float(m.worker_jobs);
#if defined(MW12_DEKO3D)
  r.test_profile = int32_t(g_test_profile.load(std::memory_order_relaxed));
  if (g_overlay_enabled.load(std::memory_order_relaxed)) {
    std::unique_lock lock(g_overlay_mutex, std::try_to_lock);
    if (lock.owns_lock() && g_overlay_enabled.load(std::memory_order_relaxed)) {
      auto& stats = g_overlay_stats;
      stats.frame_ms[stats.next] = r.game_frame;
      stats.next = (stats.next + 1) % stats.frame_ms.size();
      stats.count = std::min(stats.count + 1, stats.frame_ms.size());
      stats.main_cpu = r.main_own_cpu;
      stats.job_wait = r.main_jobwait;
      stats.fence_wait = r.main_fence;
      stats.limiter = r.main_limiter;
      stats.ring_cpu = r.ring_cpu;
      stats.record_cpu = r.record_cpu;
      stats.gpu_busy = r.gpu_busy;
      stats.mixer_cpu = r.mixer_cpu;
      stats.sim_periods = r.sim_periods;
    }
  }
#endif
  r.flags = g_pending_flags | (rex::trace::Active() ? kFlagTrace : 0u);
  g_pending_flags = 0;
  g_next = (g_next + 1) % kRows;
  g_filled = std::min(g_filled + 1, kRows);
}
}  // namespace
#if defined(MW12_DEKO3D)
void SetTestProfile(TestProfile profile) {
  g_test_profile.store(profile, std::memory_order_relaxed);
  REXLOG_INFO("[mw12-flight] test profile {}", int32_t(profile));
}

void DumpTestFlight() {
  g_overlay_dump.store(true, std::memory_order_relaxed);
}

void SetOverlayEnabled(bool enabled) {
  if (enabled) {
    std::lock_guard lock(g_overlay_mutex);
    g_overlay_stats = {};
  }
  g_overlay_enabled.store(enabled, std::memory_order_relaxed);
  if (!enabled) g_overlay_dump.store(true, std::memory_order_relaxed);
}

bool ReadOverlay(OverlayStats& stats) {
  std::unique_lock lock(g_overlay_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return false;
  stats = g_overlay_stats;
  return true;
}
#endif
}  // namespace mw12::render::flight

extern "C" MW12_FLIGHT_EXPORT const std::atomic<int32_t>* mw12_flight_flag() {
  return &mw12::render::flight::g_flag;
}

extern "C" MW12_FLIGHT_EXPORT void mw12_flight_main_frame(const Mw12FlightMain* frame) {}
