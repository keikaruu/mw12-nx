// MW12 renderer: the EDRAM model (module EdramTargets, docs/single-decode-plan.md step 6): render targets, passes,
// EDRAM clears, lazy images, the depth hand-over, resolves and the barriers between them (edram_targets.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/gpu.h"
#include "texture_cache.h"

namespace rex::memory {
class Memory;
}

namespace mw12::render {

struct Resolved;
class Regs;
struct DrawPacket;
class GpuResults;

// --- Render targets ---
struct Target {
  bool depth = false;
  uint32_t base = 0;        // EDRAM tile
  uint32_t guest_format = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 0, height = 0;
  gpu::ImageHandle image = VK_NULL_HANDLE;
  gpu::Memory allocation = VK_NULL_HANDLE;
  gpu::ViewHandle view = VK_NULL_HANDLE;
  uint64_t last_frame = 0;
  uint64_t last_use = 0;  // use_counter_ when last drawn to
  // Predicated tiling: the width (samples) the first tile's draws covered, wider than the pitch; a
  // resolve of the first tile is widened to it (the second tile's is skipped).
  uint32_t merged_width = 0;
  // Predicated tiling: the tile width (samples) this target was drawn with, tile by tile. The
  // EDRAM-wide operations (clears) apply at every tile's place.
  uint32_t tiled_pitch = 0;
  // The last EDRAM clear (edram_sequence_) this target has seen.
  uint64_t edram_sequence = 0;
  // A resolve gave this target's image away (mw12_resolve_swap without a clear): its content is that
  // resolved image at that version, copied back only if something reads the target before it is cleared whole.
  Resolved* lazy = nullptr;
  uint64_t lazy_version = 0;
  // Depth hand-over (mw12_depth_handover): the target's content is in rows handover_y.. of this resolved depth
  // image, where its draws went since its last whole clear (a shadow cascade drawn into its band of the atlas),
  // not in its own image.
  Resolved* handover = nullptr;
  uint32_t handover_y = 0;
  uint64_t handover_key = 0;  // its guess (handover_guesses_)
  // Its resolves in the frame so far (the key of the hand-over guesses).
  uint32_t frame_resolves = 0;
  uint64_t frame_resolves_frame = 0;
};

// The render targets of the pass being recorded (dynamic rendering).
struct Pass {
  std::array<Target*, 4> color{};
  Target* depth = nullptr;
  uint32_t width = 0, height = 0;
  bool active = false;
};

// Direct3D clears a colour render target with a depth-only rectangle (its internal clear vertex shader)
// whose depth and stencil hold the colour's bits: the EDRAM tiles do not care what they hold. Colour
// and depth are separate images here, so such a clear is remembered by EDRAM tile range and applied
// to the colour targets bound later over those tiles, reinterpreted in their format.
struct EdramClear {
  uint32_t first_tile, end_tile;
  uint32_t word;  // the 32 bits every sample of those tiles holds
  uint64_t sequence;
};

// Applies the clears newer than the target to it, laid out as this pass does (pitch, MSAA).
// The EDRAM clears a target has not seen yet, as rectangles of it: only the newest clear of each row range
// (nothing drew to the target between them: the older ones are overwritten), recorded by the caller.
struct PendingClear {
  VkClearRect rect;
  VkClearValue value;
};

// --- Resolves ---
struct Resolved {
  gpu::ImageHandle image = VK_NULL_HANDLE;
  gpu::Memory allocation = VK_NULL_HANDLE;
  gpu::ViewHandle view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 0, height = 0;
  bool depth = false;
  uint64_t version = 0;
  uint64_t serial = 0;     // names the image for the texture cache's views
  uint32_t dest_info = 0;  // RB_COPY_DEST_INFO of the last resolve into it
  uint64_t key = 0;  // in resolved_: address << 32 | format
  uint32_t dest_pitch = 0, dest_bytes = 0;  // its guest layout: pitch (texels), bytes per texel
  uint32_t dest_height = 0;                 // RB_COPY_DEST_PITCH height of the resolve that made it
  bool current = false;  // the image at its address (resolved_at_); others there keep for their format
  Target* lazy_target = nullptr;  // a target whose content this image holds (Target::lazy)
  uint32_t written_right = 0, written_bottom = 0;  // what resolves wrote since a swap replaced the image whole
  Target* handover_target = nullptr;     // a depth target drawing into it (Target::handover)
  gpu::ViewHandle attach_view = VK_NULL_HANDLE;  // depth: its depth-stencil attachment view (hand-over)
};

// Depth hand-over: where the target's resolve number N of a frame went in the last frame (dest address, format,
// band rows, rectangle). A cascade whose draws start with a whole clear is drawn there straight away.
struct HandoverGuess {
  uint32_t dest = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t band = 0, right = 0, bottom = 0;
  bool failed = false;  // a hand-over on this guess had to copy the band back (the target was used otherwise)
};

// The EDRAM model: render targets by EDRAM base and format, the pass being recorded, EDRAM clears, lazy images, the
// depth hand-over, resolved images (and depth read as colour) and the barriers between them. Record thread only.
class EdramTargets {
 public:
  // What the module asks of the renderer: diagnostics only (GPU profile, frame capture, phase timers, the recent
  // events log). Named apart from the renderer's own methods, which stay non-virtual.
  class Host {
   public:
    // The renderer's BackTicks(): the counter for a timed packet, else 0.
    virtual uint64_t EdramTicks() const = 0;
    // GPU profile (gpu_profile.cpp): ProfileStamp, whether this frame is profiled, whether ProfileStamp is ending
    // the pass itself, the pixel shader of the pass's draws (mw12_gpu_profile_split).
    virtual void EdramStamp(std::string label) = 0;
    virtual bool EdramProfiling() const = 0;
    virtual bool EdramProfileEndingPass() const = 0;
    virtual uint64_t EdramProfilePassPs() const = 0;
    // The frame capture (capture.cpp): its draw log (null when no frame is captured), its resolve index, an image
    // written to its directory; the predicated tiling bins of the resolve (its log line).
    virtual std::FILE* EdramCaptureLog() const = 0;
    virtual uint32_t& EdramCaptureResolves() = 0;
    virtual void EdramCaptureImage(const std::string& name, gpu::ImageHandle image, VkFormat format, uint32_t width,
                                   uint32_t height, bool depth) = 0;
    virtual uint64_t EdramBinSelect() const = 0;
    // The recent events log (Renderer::Note, logged when a wait gets stuck).
    virtual void EdramNote(uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f,
                           uint32_t g) = 0;

   protected:
    ~Host() = default;
  };

  EdramTargets(gpu::Context& vk, GpuResults& results, Host& host) : vk_(vk), results_(results), host_(host) {}
  // Vulkan: the compute pipeline of DepthAsColor (Renderer::Initialize, before the texture cache exists).
  bool CreateDepthColorPipeline(VkPipelineCache cache);
  // Once the texture cache exists (Renderer::Initialize).
  void Attach(TextureCache* textures, rex::memory::Memory* memory) {
    textures_ = textures;
    memory_ = memory;
  }
  // Releases every image and the depth-colour pipeline (Renderer::Shutdown, the GPU idle).
  void Shutdown();
  // The renderer's frame (swaps recorded), set at each swap.
  void SetFrame(uint64_t frame) { frame_ = frame; }
  // mw12_record_lean and the cvars it latches once a frame (Renderer::LatchFrameCvars).
  void LatchCvars(bool lean, bool barrier_tracking, bool barrier_narrow, bool depth_handover) {
    lean_ = lean;
    lean_cvars_.barrier_tracking = barrier_tracking;
    lean_cvars_.barrier_narrow = barrier_narrow;
    lean_cvars_.depth_handover = depth_handover;
  }

  // Why a render pass ended (counted in stats_.pass_ends; set before EndPass, read and reset by it).
  enum PassEnd : uint32_t {
    kEndOther, kEndMask, kEndColorTargets, kEndDepthTarget, kEndSize, kEndEdram, kEndGeneration, kEndUpload,
    kEndBarrier, kEndResolve, kEndClear, kEndLazy, kEndDepthColor, kEndTarget, kEndFlush, kEndCount
  };
  static constexpr const char* kPassEndNames[kEndCount] = {
      "other", "color mask", "color targets", "depth target", "size", "edram", "generation", "upload",
      "barrier", "resolve", "clear", "lazy restore", "depth as colour", "target realloc", "flush"};

  // Counters, merged into Renderer::stats() (same names there).
  struct Stats {
    uint64_t targets = 0, barriers = 0, passes = 0, empty_passes = 0;
    uint64_t pass_ends[16] = {};
    uint64_t lazy_restores = 0, handover_copies = 0;
    uint64_t edram_clears = 0;
    uint64_t resolves = 0, resolve_swaps = 0, lazy_swaps = 0, lazy_returns = 0, handover_skips = 0;
    uint64_t resolve_readbacks = 0, resolve_readbacks_unlisted = 0, edge_pads = 0;
    // Sizes, not counters: resolved images kept (current at their address), the texture cache's textures and views.
    uint64_t resolved_images = 0, resolved_current = 0, cached_textures = 0, cached_gpu_views = 0;
  };
  const Stats& stats() const { return stats_; }
  // Phase timers (host ticks, of the timed packets: Renderer::phase_ticks() scales them like its own).
  enum Phase : uint32_t {
    kPhasePassTargets, kPhasePassEnd, kPhasePassBegin, kPhaseResolveCopy, kPhaseResolveReadback,
    kPhaseResolveClear, kPhaseCount
  };
  const uint64_t* phase_ticks() const { return phase_ticks_; }

  // --- Targets and resolved images ---
  // The render target of an EDRAM base and format, if it exists.
  Target* FindTarget(bool depth, uint32_t base, uint32_t guest_format);
  // Diagnostics (frame capture, dumps, the swap's frontbuffer): every target and resolved image.
  const std::unordered_map<uint64_t, std::unique_ptr<Target>>& targets() const { return targets_; }
  const std::unordered_map<uint64_t, std::unique_ptr<Resolved>>& resolved() const { return resolved_; }
  // TextureCache's GPU image lookup: the resolved image at an address (inside: also an image whose rows of 32x32
  // tiles start there, cube faces resolved one under another).
  bool LookupResolved(uint32_t address, bool inside, TextureCache::GpuImage& out) const;

  // --- Passes (the draws) ---
  // Begins the pass for a draw's render targets (color_mask: RB_COLOR_MASK of the used ones), or keeps the active
  // one when it fits; applies the EDRAM clears its targets have not seen. False: no target could be made.
  bool BeginPassFor(const Regs& regs, uint32_t color_mask, bool depth_used, uint32_t width, uint32_t height);
  // Ends the pass being recorded (if any), counted under end_reason_ (kEndOther unless set by the module).
  void EndPass();
  // The same, counted under `why`.
  void EndPass(PassEnd why) {
    end_reason_ = why;
    EndPass();
  }
  // The pass being recorded, read by every draw (inline: no call per draw). Its targets' tiled_pitch is the draw's.
  const Pass& pass() const { return pass_; }
  uint32_t pass_draws() const { return pass_draws_; }
  uint64_t pass_serial() const { return pass_serial_; }  // passes begun or ended
  // The pass's rows offset: its depth target is handed over (its draws go to rows handover_y.. of the band image).
  uint32_t pass_y_offset() const { return pass_y_offset_; }
  uint64_t edram_sequence() const { return edram_sequence_; }       // EDRAM clears noted so far
  uint64_t targets_generation() const { return targets_generation_; }  // targets created or recreated so far
  // A draw recorded into the pass (its pixel shader: the GPU breadcrumbs' first three of the pass).
  void CountPassDraw(bool crumbs, uint64_t ps) {
    ++pass_draws_;
    if (pass_ps_count_ < 3 && crumbs) {
      bool known = false;
      for (uint32_t i = 0; i < pass_ps_count_; ++i) known |= pass_ps_[i] == ps;
      if (!known) pass_ps_[pass_ps_count_++] = ps;
    }
  }
  // The draw being recorded starts with a depth clear (z always written) covering (0,0)-(right,bottom) of its
  // target, in pixels (0 if not): BeginPassFor may hand the target over.
  void SetDrawClear(uint32_t right, uint32_t bottom) {
    draw_clear_right_ = right;
    draw_clear_bottom_ = bottom;
  }
  // From a depth-writing draw of Direct3D's clear vertex shader (its corners: Renderer::ReadClearCorners).
  void NoteDepthClear(const Regs& regs, const float corners[3][3]);

  // --- Resolves ---
  void Resolve(const Regs& regs, const DrawPacket& packet);
  // What the last resolve did (swap, or why it copied), its rectangle and source (w << 16 | h): GPU breadcrumbs.
  const char* last_resolve_class() const { return last_resolve_class_; }
  uint32_t last_resolve_size() const { return last_resolve_size_; }
  uint32_t last_resolve_source() const { return last_resolve_source_; }
  void ForgetResolveClass() { last_resolve_class_ = "none"; }
  // TextureCache::SetDepthAsColor: a resolved depth image read as RGBA8 colour (Vulkan: converted by a compute pass).
  bool DepthAsColor(uint64_t depth_serial, bool convert, TextureCache::GpuImage* out);
  // TextureCache::PadEdges: the margin of a resolved image past the size the game samples it at gets copies of the
  // last column and row (once per resolve of it and size).
  bool PadEdges(uint64_t serial, uint32_t width, uint32_t height, bool record);
  // --- Depth read as color (shaders/depth_to_color.cs.glsl) ---
  struct DepthColor {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    gpu::Memory allocation = VK_NULL_HANDLE;
    gpu::ViewHandle storage_view = VK_NULL_HANDLE;
    gpu::ViewHandle stencil_view = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint64_t version = UINT64_MAX;  // of the depth image it was built from
    uint64_t serial = 0;            // names the color image for the texture cache
  };
  // Diagnostics (dumps): the colour image of a depth image's serial, if one was made.
  const DepthColor* FindDepthColor(uint64_t depth_serial) const {
    const auto it = depth_colors_.find(depth_serial);
    return it != depth_colors_.end() ? &it->second : nullptr;
  }

  // --- Barriers ---
  // A full memory barrier (v1: passes, copies and sampling are separated by these). line: the caller's, for the
  // by-line log and the GPU breadcrumbs.
  void Barrier(int line = __builtin_LINE());
  bool BarrierTracking() const;
  // The texture cache recorded GPU writes (uploads, cube faces) since the last barrier: any image may be one.
  bool BarrierTextureWrites() const;
  // Before a transfer reads `image` (or a draw samples it) / writes it.
  bool BarrierBeforeRead(gpu::ImageHandle image) const {
    return BarrierHas(barrier_rop_written_, image) || BarrierHas(barrier_other_written_, image);
  }
  bool BarrierBeforeTransferWrite(gpu::ImageHandle image) const {
    return BarrierBeforeRead(image) || BarrierHas(barrier_read_, image);
  }
  // Since the last barrier: `image` was sampled or read by a transfer / written by a transfer.
  void NoteRead(gpu::ImageHandle image) { BarrierAdd(barrier_read_, image); }
  void NoteTransferWrite(gpu::ImageHandle image) { BarrierAdd(barrier_other_written_, image); }
  // Memory export or a compute pass stored from shaders (the next narrow barrier includes shader writes).
  void NoteShaderStores() { shader_stores_since_barrier_ = true; }

 private:
  Target* GetTarget(bool depth, uint32_t base, uint32_t guest_format, uint32_t width, uint32_t height);
  static VkFormat ColorTargetFormat(uint32_t guest_format);
  static VkFormat DepthTargetFormat(uint32_t guest_format);
  // Ends a hand-over: the band copied into the target's own image first if its content is still needed.
  void EndHandover(Target* target, bool keep_content);
  // Target::lazy: the content copied back (RestoreLazy) before the target is read, or forgotten (DropLazy) when
  // it is about to be cleared whole.
  void RestoreLazy(Target* target, const char* why);
  void DropLazy(Target* target);
  // Before a resolved image is written: a target whose content it holds gets it back first.
  void RestoreLazyOf(Resolved* resolved) {
    if (resolved && resolved->lazy_target) RestoreLazy(resolved->lazy_target, "its image written");
  }
  // Before a resolve writes into a resolved image: a target whose content it holds takes that image back (the
  // images trade places again, no copy); the resolved image keeps only what the resolve writes
  // (mw12_lazy_return; otherwise RestoreLazyOf).
  void ReturnLazyOf(Resolved* resolved);
  // Clears a rectangle (in samples) of a render target, as a resolve's clear does in the EDRAM.
  void ClearTargetRect(Target* target, int32_t x0, int32_t y0, int32_t x1, int32_t y1, const VkClearValue& value);
  void ApplyEdramClears(const Regs& regs, Target* target, std::vector<PendingClear>& out);
  // The image a resolve to `address` writes, covering (0, 0)-(right, bottom) of the destination. A
  // resolve that starts at the origin defines the image's size; one at an offset (tiles assembled into
  // one texture) grows it, keeping what earlier resolves wrote. Images of other formats at the same
  // address are dropped: the latest resolve owns the memory.
  Resolved* GetResolved(uint32_t address, VkFormat format, uint32_t right, uint32_t bottom, bool depth,
                        bool at_origin);
  // Reads the resolved rectangle back (from image: the resolved one, or the source when it holds the same texels)
  // and writes it to guest memory in the destination layout.
  void ResolveToGuest(const Regs& regs, const Target& source, gpu::ImageHandle image, uint32_t dest_base,
                      int32_t x0, int32_t y0, uint32_t width, uint32_t height);
  // begin / length: the guest memory (physical) the operation writes; unknown: all of it (GpuResults::Add).
  void AddPending(std::function<void()> op, bool ordered = true, uint32_t begin = 0, uint32_t length = UINT32_MAX);
  // The resolved image of a serial (PadEdges, DepthAsColor: they walked every image). Rebuilt when a serial was
  // handed out or the count changed since (every image made, grown or traded gets a new serial).
  Resolved* ResolvedBySerial(uint64_t serial);
  void ReleaseDepthColor(uint64_t depth_serial);
  static bool BarrierHas(const std::vector<gpu::ImageHandle>& set, gpu::ImageHandle image) {
    for (gpu::ImageHandle i : set) {
      if (i == image) return true;
    }
    return false;
  }
  static void BarrierAdd(std::vector<gpu::ImageHandle>& set, gpu::ImageHandle image) {
    if (image && !BarrierHas(set, image)) set.push_back(image);
  }
  // Before a pass writes `image` as an attachment.
  bool BarrierBeforeAttachment(gpu::ImageHandle image) const {
    return BarrierHas(barrier_read_, image) || BarrierHas(barrier_other_written_, image);
  }

  gpu::Context& vk_;
  GpuResults& results_;
  Host& host_;
  TextureCache* textures_ = nullptr;
  rex::memory::Memory* memory_ = nullptr;
  uint64_t frame_ = 0;
  // Latched with mw12_record_lean (LatchCvars): without lean the cvars are read where they are used.
  bool lean_ = false;
  struct {
    bool barrier_tracking = true, barrier_narrow = true, depth_handover = true;
  } lean_cvars_;
  Stats stats_;
  uint64_t phase_ticks_[kPhaseCount] = {};

  uint64_t pass_serial_ = 0;                             // passes begun or ended
  uint64_t edram_sequence_ = 0;
  std::unordered_map<uint64_t, HandoverGuess> handover_guesses_;
  std::deque<EdramClear> edram_clears_;
  std::vector<PendingClear> pass_clears_[4];  // BeginPassFor: the EDRAM clears of each color attachment
  uint32_t draw_clear_right_ = 0, draw_clear_bottom_ = 0;  // SetDrawClear
  uint32_t pass_y_offset_ = 0;
  Resolved* pass_handover_ = nullptr;
  std::unordered_map<uint64_t, std::unique_ptr<Target>> targets_;
  std::unordered_map<uint64_t, std::unique_ptr<Resolved>> resolved_;
  // The same images by destination address, ordered: an address inside an image is found from its nearest base
  // below (the cube faces' lookup walked every image, ~hundreds, for each face and level).
  std::map<uint32_t, Resolved*> resolved_at_;
  Pass pass_;
  uint32_t pass_draws_ = 0;  // draws in the render pass being recorded
  // The first three distinct pixel shaders of the pass (GPU breadcrumbs, [gpu-slow]).
  uint64_t pass_ps_[3] = {};
  uint32_t pass_ps_count_ = 0;
  PassEnd end_reason_ = kEndOther;
  uint64_t use_counter_ = 0;
  uint64_t resolved_serial_ = 0;
  std::vector<std::pair<uint64_t, Resolved*>> resolved_by_serial_;  // sorted by serial (ResolvedBySerial)
  uint64_t by_serial_stamp_ = ~0ull;
  size_t by_serial_size_ = 0;
  // Barrier tracking (mw12_barrier_tracking): what the GPU did to images since the last full barrier, so that one
  // is recorded only where a later command depends on it (every pass start had one: ~450 a frame, each a drain of
  // the console's GPU). Writes through the render output units (pass attachments) are ordered among themselves;
  // sampling and transfers need the barrier.
  std::vector<gpu::ImageHandle> barrier_rop_written_, barrier_other_written_, barrier_read_;
  uint32_t barrier_texture_writes_ = 0;  // TextureCache::gpu_writes() at the last barrier
  bool shader_stores_since_barrier_ = true;  // memory export or a compute pass since the last barrier (narrow ones)
  std::map<int, uint64_t> barrier_lines_;  // diagnostics: full barriers by the line that asked
  uint32_t clear_barrier_why_ = 0;  // ClearTargetRect's barrier: 0 no tracking, 1 texture writes, 2 the target
  const char* last_resolve_class_ = "none";  // set by Resolve: swap, or why it copied (pass profile labels)
  uint32_t last_resolve_size_ = 0, last_resolve_source_ = 0;  // its rectangle and source target (w << 16 | h)
  uint64_t targets_generation_ = 0;  // render targets created or recreated so far
  // FindTarget's last lookup (key, the generation it was made in, the answer).
  uint64_t find_memo_key_ = ~0ull, find_memo_generation_ = ~0ull;
  Target* find_memo_ = nullptr;
  std::vector<std::pair<int32_t, int32_t>> clear_covered_, clear_parts_, clear_left_;  // ApplyEdramClears
  std::vector<std::pair<int32_t, int32_t>> lazy_rows_;  // BeginPassFor: rows a lazy target's clears cover
  // What BeginPassFor last set up (compared as bytes: zero-filled).
  struct PassSignature {
    uint32_t color_info[4], depth_info, color_mask, width, height, pad;
    uint64_t edram_sequence, targets_generation;
  } pass_signature_{};
  // PadEdges: what each resolved image's margin was last padded for.
  struct PaddedImage {
    uint64_t version = 0;
    uint32_t width = 0, height = 0;
  };
  std::unordered_map<uint64_t, PaddedImage> padded_;
  std::unordered_map<uint64_t, DepthColor> depth_colors_;  // by the depth image's serial
  VkDescriptorSetLayout depth_color_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout depth_color_layout_ = VK_NULL_HANDLE;
  VkPipeline depth_color_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool depth_color_pool_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> depth_color_free_sets_;
};

}  // namespace mw12::render
