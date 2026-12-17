// MW12 renderer: textures and samplers in the bindless descriptor heaps.
//
// Slot 0 of every heap is a dummy (opaque black image, linear clamp sampler); fetch constants that
// cannot be served yet get it.
//
// Textures loaded from guest memory are reloaded when the CPU writes their memory (streaming, video):
// their pages are write-protected through the memory system's physical access callbacks, and a write
// stamps the page (and its 2 MB region) with a new epoch, newer than the texture's load.

#pragma once

#include <array>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gpu/gpu.h"
#include "vk_context.h"

namespace rex::memory {
class Memory;
}

namespace mw12::render {

class TextureCache {
 public:
  static constexpr uint32_t kHeap2D = 16384;
  static constexpr uint32_t kHeap3D = 256;
  static constexpr uint32_t kHeapCube = 1024;
  static constexpr uint32_t kHeapSamplers = 1024;

  struct Binding {
    uint32_t image_2d = 0, image_3d = 0, image_cube = 0, sampler = 0;
    float inv_width = 1.0f, inv_height = 1.0f;  // 1 / the guest texture's size
    float uv_scale_x = 1.0f, uv_scale_y = 1.0f;  // guest texture size / host image size
    gpu::ImageHandle gpu_image = VK_NULL_HANDLE;  // the GPU-produced image sampled (barrier tracking), if any
  };

  // An image produced on the GPU (a resolve) that textures at that address sample directly. The
  // cache makes views of it with each fetch constant's swizzle; serial names the image (handles are
  // reused once destroyed).
  struct GpuImage {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint64_t serial = 0;
    uint64_t version = 0;  // resolves into it so far
    uint32_t width = 0, height = 0;
    bool depth = false;
    uint32_t resolve_info = 0;  // RB_COPY_DEST_INFO of the resolve that wrote it (endian, red/blue swap)
    uint32_t row_offset = 0;    // the address lies this many rows into the image (inside lookups)
  };
  // The GPU image at an address; with `inside`, also one the address lies inside of, at a 32-row tile
  // boundary of its destination layout (faces of a cube resolved one under another).
  using GpuImageLookup = std::function<bool(uint32_t address, bool inside, GpuImage& out)>;
  // A resolved depth buffer fetched with a color format: the color image rebuilt from depth and
  // stencil. convert false: only whether a rebuild is due (it records GPU work, outside passes).
  using DepthAsColor = std::function<bool(uint64_t depth_serial, bool convert, GpuImage* out)>;
  // A GPU image sampled as a smaller guest texture (a resolve rectangle is aligned to 8, the texture is the size
  // the game drew): the texels past width x height get copies of the last column / row, as the guest's clamp would
  // read. record false: only whether that is due (it records copies, outside passes).
  using PadEdges = std::function<bool(uint64_t serial, uint32_t width, uint32_t height, bool record)>;

  bool Initialize(gpu::Context& vk, rex::memory::Memory* memory, gpu::Bindings& bindings);
  void Shutdown();
  // Shaders that sample by handle (the NIR translation, docs/nir-retranslator.md M2): NVK's combined image /
  // sampler word of a binding (image index bits 0-19, sampler index 20-31), read with vkGetDescriptorEXT when the
  // heaps are written. dimension 0 2D, 1 3D, 2 cube.
  bool handles() const { return bindings_ && bindings_->handles(); }
  // GPU writes the cache recorded (texture uploads): the renderer's barrier tracking puts a barrier before the
  // next pass when this moved.
  uint32_t gpu_writes() const { return gpu_writes_; }
  uint32_t Handle(uint32_t dimension, uint32_t image, uint32_t sampler) const {
    return (image_handles_[dimension][image] & 0x000FFFFFu) | (sampler_handles_[sampler & 0xFFFF] & 0xFFF00000u);
  }
  void SetGpuImageLookup(GpuImageLookup lookup) { gpu_images_ = std::move(lookup); }
  void SetDepthAsColor(DepthAsColor depth_as_color) { depth_as_color_ = std::move(depth_as_color); }
  void SetPadEdges(PadEdges pad_edges) { pad_edges_ = std::move(pad_edges); }

  // The descriptor slots for a texture fetch constant (6 dwords). May record uploads into the frame's
  // command buffer: the caller must not be inside a render pass when needs_upload() said so.
  Binding Get(const uint32_t* fetch);
  bool NeedsUpload(const uint32_t* fetch);

  // The binding a fetch constant got last time (in any slot), if nothing it may come from changed since: no
  // guest memory write the cache watches, no GPU image (resolve). Most lookups were materials switching the
  // same few textures in and out of a slot.
  // is_volatile: the binding follows GPU image versions (an assembled cube map, depth rebuilt as colour, padded
  // edges); the caller checks NeedsUpload for it, as resolves within the same epoch may have left it behind.
  bool Cached(const uint32_t* fetch, Binding& out, bool* is_volatile = nullptr) const {
    SlotCache& c = binding_cache_[BindingIndex(fetch)];
    if (is_volatile) {
      *is_volatile = c.volatile_binding;
    }
    if (!c.valid || std::memcmp(c.fetch, fetch, sizeof(c.fetch)) != 0) {
      ++misses_[kMissNew];
      return false;
    }
    if (c.gpu_epoch != gpu_epoch_) {
      // GPU images were created or released since (many times a frame): a texture loaded from memory stays
      // bound unless one of them now takes its place.
      if (!c.texture || !StillMemoryTexture(fetch)) {
        ++misses_[kMissGpuImages];
        return false;
      }
      c.gpu_epoch = gpu_epoch_;
    }
    if (c.volatile_binding && c.resolve_epoch != resolve_epoch_) {
      ++misses_[kMissResolve];
      return false;
    }
    // A texture loaded from memory: until its own pages are written (or it is loaded again); its pages are only
    // looked at when a page holding a texture was written since the last look. Anything else (a GPU image, no
    // texture): until any watched write, as before.
    if (c.gpu_image) {
      out = c.binding;
      return true;
    }
    if (c.texture) {
      // Fast path, without touching the texture (a cache miss each on the console, ~45 % of BackDraw's own time
      // with the page checks): no page holding a texture written since it was last found clean, and not a
      // streaming texture, so it cannot have been reloaded (reloads follow page writes or streaming; eviction
      // clears the entry). Its last use is noted once a frame.
      const uint32_t texture_epoch = texture_write_epoch_.load(std::memory_order_acquire);
      if (!c.streaming && c.texture_epoch == texture_epoch) {
        const uint32_t frame = frame_.load(std::memory_order_relaxed);
        if (c.used_frame != frame) {
          c.used_frame = frame;
          c.texture->last_used = frame;
        }
        out = c.binding;
        return true;
      }
      if (c.texture->streaming && c.texture->load_frame != frame_.load(std::memory_order_relaxed)) {
        ++misses_[kMissReload];
        return false;
      }
      if (c.texture->load_epoch != c.load_epoch ||
          (c.texture_epoch != texture_epoch && Dirty(*c.texture))) {
        ++misses_[kMissReload];
        return false;
      }
      c.texture_epoch = texture_epoch;
      c.texture->last_used = frame_.load(std::memory_order_relaxed);
    } else if (c.write_epoch != write_epoch_.load(std::memory_order_acquire)) {
      ++misses_[kMissWrites];
      return false;
    }
    out = c.binding;
    return true;
  }
  // write_epoch: write_epoch() read before the lookup that made the binding.
  void Remember(const uint32_t* fetch, uint32_t write_epoch, const Binding& binding) {
    SlotCache& c = binding_cache_[BindingIndex(fetch)];
    std::memcpy(c.fetch, fetch, sizeof(c.fetch));
    c.write_epoch = write_epoch;
    c.gpu_epoch = gpu_epoch_;
    c.texture = last_texture_;
    c.gpu_image = last_gpu_image_;
    c.volatile_binding = last_binding_volatile_;
    c.resolve_epoch = resolve_epoch_;
    c.load_epoch = last_texture_ ? last_texture_->load_epoch : 0;
    c.streaming = last_texture_ && last_texture_->streaming;
    c.used_frame = ~0u;
    c.texture_epoch = 0;  // its pages are looked at once
    c.binding = binding;
    c.valid = true;
  }
  uint32_t write_epoch() const { return write_epoch_.load(std::memory_order_acquire); }
  // Counts stamped writes, moved AFTER a write's page epochs are stored (write_epoch moves before them): a value read
  // before checking pages (PagesWritten, AnyHot) that is still current later means nothing was stamped since, so the
  // check would find the same.
  uint32_t stamps_done() const { return stamps_done_.load(std::memory_order_acquire); }
  // Whether any page of [first_page, last_page] is hot: unwatched, its writes seen only once a frame (PollHotPages).
  bool AnyHot(uint32_t first_page, uint32_t last_page) const {
    if (!hot_bits_set_.load(std::memory_order_acquire)) {
      return false;
    }
    for (uint32_t page = first_page; page <= last_page; ++page) {
      if (Hot(page)) {
        return true;
      }
    }
    return false;
  }
  // Whether watched guest memory pages (physical, 4 KB) were written after the write epoch given.
  bool PagesWritten(uint32_t first_page, uint32_t last_page, uint32_t epoch) const;
  // What a binding that does not follow image versions depends on besides its fetch constant, as one value to
  // compare: GPU images created or released, guest memory holding a texture written (writes elsewhere, the
  // game's vertex buffers mostly, do not count: they moved every draw's value before).
  uint64_t binding_epochs() const {
    return (gpu_epoch_ * 0x9E3779B97F4A7C15ull) ^ texture_write_epoch_.load(std::memory_order_acquire);
  }
  // Whether the last Get() made a binding that depends on GPU image versions (an assembled cube map, a depth
  // buffer rebuilt as colour): looked up again every time, not remembered.
  bool last_binding_volatile() const { return last_binding_volatile_; }
  bool last_gpu_image() const { return last_gpu_image_; }
  bool last_memory_texture() const { return last_texture_ != nullptr; }
  // Diagnostics: why Cached() said no (a fetch constant not seen, GPU images created, a resolve for bindings
  // that follow image versions, the texture's memory written, any watched write for the others).
  enum Miss { kMissNew, kMissGpuImages, kMissResolve, kMissReload, kMissWrites, kMissCount };
  const uint64_t* misses() const { return misses_; }
  // A GPU image was created or replaced: the slots' bindings are looked up again.
  void GpuImagesChanged() {
    ++gpu_epoch_;
    ++cube_epoch_;
  }
  // The same, for the image at a guest address: an assembled cube map is checked again only if that address may
  // be one of its faces' (CubeStillValid).
  void GpuImagesChangedAt(uint32_t address) {
    ++gpu_epoch_;
    LogCubeEvent(address, true);
  }
  // A resolve wrote the GPU image with this serial (its version went up).
  void GpuImageWritten(uint64_t serial) { LogCubeEvent(serial, false); }
  // Assembled cube checks (AssembledCubeFor): kept by the event log, or looked at again (48 image lookups) and why,
  // and of those how many found the cube current anyway (the look was wasted) or pending (copies recorded / due).
  enum CubeCheck {
    kCubeCheckKept, kCubeCheckNew, kCubeCheckEpoch, kCubeCheckGap, kCubeCheckAddress, kCubeCheckSerial,
    kCubeCheckCurrent, kCubeCheckPending, kCubeCheckNone, kCubeCheckNotCube, kCubeCheckCount
  };
  uint64_t cube_checks_[kCubeCheckCount] = {};
  // Why NeedsUpload said yes: stale assembled cube, dirty memory texture, streaming due, depth as colour stale,
  // edge padding due, not loaded.
  uint64_t needs_upload_why_[6] = {};
  // mw12_record_lean (set by the renderer at each swap): hash-set diagnostics are left out of Get.
  bool lean = false;
  // The largest anisotropy a sampler gets (0: what the game asks for). A change drops every remembered binding
  // (their sampler slots) and the draws' memo (the epoch).
  void SetAnisotropyCap(uint32_t cap) {
    if (cap == anisotropy_cap_) return;
    anisotropy_cap_ = cap;
    for (size_t i = 0; i < (size_t(1) << kBindingCacheBits); ++i) binding_cache_[i].valid = false;
    ++gpu_epoch_;
  }
  // Samplers made per requested anisotropy (aniso_filter 0..7), for the report.
  const uint64_t* anisotropy_requests() const { return anisotropy_requests_; }
  // A resolve wrote a GPU image: bindings that follow image versions (assembled cube maps, depth rebuilt as
  // colour) are looked up again.
  void GpuImagesWritten() { ++resolve_epoch_; }
  // What bindings that follow GPU image versions depend on: resolves so far, and the frame (streaming textures).
  uint64_t volatile_epoch() const {
    return (resolve_epoch_ << 24) ^ frame_.load(std::memory_order_relaxed);
  }

  // A GPU-produced image is going away (after the frames using it): its views and heap slots too.
  void ReleaseGpuImage(uint64_t serial);
  // The renderer wrote guest memory itself (resolve and memory export results, through the physical
  // mapping, which raises no access callbacks): textures loaded from there reload.
  void NotifyWritten(uint32_t physical_address, uint32_t length) {
    if (length) {
      Stamp(physical_address >> 12, std::min<uint32_t>((physical_address + length - 1) >> 12, kPageCount - 1));
    }
  }

  // Guest memory watched for CPU writes (textures loaded from it, vertex data kept across frames), except the pages
  // the CPU keeps writing (or, on Horizon, where a watched page is unmapped, reading): a fault each time cost more
  // than looking at them (on the console ~650 faults a second, 12% of the main and the job threads, most of it
  // waiting for the memory system's locks). Those hot pages stay unwatched; PollHotPages compares them with a copy.
  void Watch(uint32_t physical, uint32_t length);
  // The ring thread, once a frame: hot pages that changed since the last look are stamped written, as a watched
  // write would have done (a texture there may be a frame late); pages unchanged for long are watched again.
  void PollHotPages(uint32_t frame, bool enabled);
  void SetLightTable(uint32_t base, const uint8_t* bytes) {
    light_table_base_ = base;
    std::memcpy(light_table_, bytes, sizeof(light_table_));
    NotifyWritten(base, sizeof(light_table_));
    ++resolve_epoch_;
  }
  void ClearLightTable() { light_table_base_ = 0; }
  // Advance only in command order. The ring may already be polling a later frame.
  void SetRecordFrame(uint32_t frame) { frame_.store(frame, std::memory_order_relaxed); }
  // Watches dropped (guest physical range), without counting them as faults: the pages read as written.
  void DropWatches(uint32_t physical, uint32_t length);
  // The watches of textures not bound for more than min_age frames dropped, the oldest first, at most max_count
  // of them: they reload (and are watched again) if used again. On Horizon every watched run of pages is a hole in
  // a mapping, from a kernel pool shared with the system; most of them were textures no longer drawn. Returns how
  // many textures were dropped.
  size_t DropOldWatches(uint32_t min_age, size_t max_count);
  // Diagnostics: faults on watched pages so far, hot pages now, hot page changes found so far.
  uint64_t watch_faults() const { return watch_faults_.load(std::memory_order_relaxed); }
  uint64_t hot_pages() const { return hot_count_.load(std::memory_order_relaxed); }
  uint64_t hot_changes() const { return hot_changes_.load(std::memory_order_relaxed); }
  // Diagnostics (mw12_hot_snapshot): texture loads that read hot pages from the poll's copies, and the hot pages
  // whose guest memory differed from that copy at load time (a live read would have taken content the poll never
  // saw: a torn or in-between page, the sky's 32x32 squares).
  uint64_t hot_snapshot_loads() const { return hot_snapshot_loads_.load(std::memory_order_relaxed); }
  uint64_t hot_snapshot_differ() const { return hot_snapshot_differ_.load(std::memory_order_relaxed); }

  // Diagnostics (frame capture): the image a fetch constant's texture was loaded into from guest
  // memory, if it was (GPU-produced images are not described here).
  struct LoadedImage {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    uint32_t layers = 1;  // array layers (cube: 6), or the depth of a volume
    uint32_t heap = 0;    // 0 2D, 1 3D, 2 cube
    uint32_t levels = 1;
  };
  bool Describe(const uint32_t* fetch, LoadedImage& out) const;
  // Textures loaded again because their memory was written since.
  uint64_t reloads() const { return reloads_; }
  uint64_t loaded() const { return loaded_; }
  uint64_t load_ns() const { return load_ns_; }  // spent in Load (exact, for the long-frame report)
  // Load's phases so far (ns): 0 watching its pages, 1 texels copied block by block (tiled / converted), 2 rows
  // copied as stored (linear), 3 the image (creation or reuse, barrier, copy command, view, slot); [4] the bytes
  // read, [5] the textures read block by block, [6] those read by rows.
  const uint64_t* load_phases() const { return load_phases_; }
  size_t texture_count() const { return textures_.size(); }
  size_t gpu_view_count() const { return gpu_views_.size(); }

 private:
  // A texture loaded from guest memory (texture_load.cpp).
  struct Texture {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    gpu::Memory allocation = VK_NULL_HANDLE;
    gpu::ViewHandle view = VK_NULL_HANDLE;
    uint32_t heap = 0;  // 0 2D, 1 3D, 2 cube
    uint32_t slot = 0;  // 0: the dummy (unsupported or failed)
    uint32_t width = 1, height = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t layers = 1;  // array layers (cube: 6), or the depth of a volume
    uint32_t levels = 1;
    uint32_t first_page = 0, last_page = 0;  // guest physical 4 KB pages it was read from
    uint32_t mip_first_page = 1, mip_last_page = 0;  // the mips' pages (none if first > last)
    uint32_t load_epoch = 0;                 // write epoch when it was read
    mutable uint32_t last_used = 0;          // frame_ when last bound (Get, Cached)
    bool watched = false;                    // its pages were watched at load (until DropOldWatches)
    uint32_t load_frame = 0;                 // frame_ when it was (re)loaded
    uint32_t reloads = 0, first_reload_frame = 0;
    // Rewritten by the CPU in most frames (video): dynamic. Its pages are neither watched nor hot (no faults, no
    // hot page copies: a load mixing the poll's copies of some pages with live memory of others showed planes torn
    // into stripes and Y / UV of different frames); it is checked at its first use in every frame against live
    // memory and stops being dynamic after kDynamicStopFrames without a change (reNut's RefreshLinearLocked).
    bool streaming = false;
    uint32_t content_address = 0, content_bytes = 0;  // the base level read (streaming: compared before a reload)
    uint64_t content_hash = 0;   // streaming: ContentHash of the base level as loaded (live memory)
    uint32_t change_frame = 0;   // streaming: frame its content was last seen changed
    uint64_t recent_hashes[4] = {};  // streaming: the hashes of its last loads (diagnostics: an older frame read)
    bool video_plane = false;  // a streaming plane of a video (8-bit, linear): not reloaded while its hash holds
    bool pooled = false;  // its image goes back to image_pool_ when released (loaded images)
    bool zero_load = false;  // diagnostics (mw12_zero_texture_check): its base level was all zero bytes when read
    bool load_failed = false;  // no image for want of memory: loaded again at its next use (not kept empty)
    uint32_t zero_address = 0, zero_bytes = 0;  // the base level's bytes looked at
    uint32_t depth = 1;
    gpu::ImageKind kind = gpu::ImageKind::k2D;
  };
  // Images of released textures, for loads of the same shape (type, flags, format, size, levels, layers): a new
  // image cost an allocation and a GPU address-space bind, an IPC to the driver, ~1 ms a texture on the console
  // while driving. Record thread only (Release's DestroyLater runs there once the GPU is done with the image).
  struct PooledImage {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    gpu::Memory allocation = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
  };
  static uint64_t PoolKey(gpu::ImageKind kind, VkFormat format, uint32_t width, uint32_t height, uint32_t depth,
                          uint32_t levels, uint32_t layers);
  bool TakePooledImage(uint64_t key, gpu::ImageHandle& image, gpu::Memory& allocation);
  void PoolImage(uint64_t key, const PooledImage& pooled);
  std::unordered_map<uint64_t, std::vector<PooledImage>> image_pool_;
  std::vector<uint64_t> image_pool_order_;  // keys as images came in (the oldest dropped first)
  size_t image_pool_first_ = 0;             // image_pool_order_'s first live entry
  VkDeviceSize image_pool_bytes_ = 0;
  uint64_t pool_hits_ = 0, pool_misses_ = 0;
  uint64_t evicted_ = 0;
  bool memory_short_ = false;
  uint32_t pool_off_until_ = 0;  // frame_: released images are destroyed, not pooled, until then (memory short)

 public:
  // Textures loaded from memory and not bound for min_age frames are released (their images to image_pool_, their
  // watches dropped): the cache only grew before, every texture streamed in while driving kept its image for good
  // and the next ones needed new images. Bindings remembered for them are forgotten. Record thread.
  size_t sweep_quarter_ = 0;
  size_t EvictUnused(uint32_t min_age, size_t max_count);
  // Diagnostics (mw12_zero_texture_check): textures read from all-zero memory whose memory holds data now and that
  // are not due a reload (a CPU write the watches / hot pages missed) are logged, each once. Record thread.
  void CheckZeroLoads();
  uint64_t evicted() const { return evicted_; }
  // Memory ran short (an image not created, or too little headroom): the pooled images are destroyed and the
  // textures not bound for min_age frames released. Record thread.
  void RelievePressure(uint32_t min_age);
  // An image could not be created since the last RelievePressure.
  bool memory_short() const { return memory_short_; }

 private:
  std::vector<Texture*> old_textures_;  // DropOldWatches'
  static thread_local bool dropping_watches_;  // the invalidation callbacks below are watches dropped, not faults
  static uint64_t TextureKey(const uint32_t* fetch);
  // Whether Get() would still bind the texture loaded from memory (no GPU image at its address, not a cube).
  bool StillMemoryTexture(const uint32_t* fetch) const;
  static bool IsPlain2D(const uint32_t* fetch);
  static uint64_t ContentHash(const uint8_t* data, uint32_t bytes);
  // A streaming texture's check at its first use in a frame: whether it must be read again (Get).
  enum class StreamingVerdict { kKeep, kReload, kStop };
  StreamingVerdict StreamingCheck(Texture& texture);
  // Streaming textures' pages: kept out of the hot pages (counted per page, as planes may share one).
  static constexpr uint32_t kDynamicStopFrames = 30;
  void SetDynamicPages(const Texture& texture, bool on);
  bool DynamicPage(uint32_t page) const { return dynamic_pages_[page].load(std::memory_order_relaxed) != 0; }
  std::unique_ptr<std::atomic<uint16_t>[]> dynamic_pages_;
  bool StreamingDue(const Texture& texture) const {
    return texture.streaming && texture.load_frame != frame_.load(std::memory_order_relaxed);
  }
  // Whether the CPU wrote the texture's memory since it was loaded.
  bool Dirty(const Texture& texture) const;
  void Release(Texture& texture);
  static std::pair<uint32_t, uint32_t> InvalidationThunk(void* context, uint32_t start, uint32_t length,
                                                         bool exact_range);
  // Pages [first, last] (or the listed ones) written: one new write epoch for them.
  void Stamp(uint32_t first_page, uint32_t last_page);
  void Stamp(const std::vector<uint32_t>& pages);

  // Hot pages (Watch): a page faulting kHotFaults times within kHotWindowFrames becomes hot; one unchanged for
  // kHotExpireFrames is watched again; at most kMaxHotPages are compared (4 KB copies each).
  static constexpr uint32_t kHotFaults = 3, kHotWindowFrames = 60, kHotExpireFrames = 900, kMaxHotPages = 1024;
  bool Hot(uint32_t page) const {
    return (hot_bits_[page >> 6].load(std::memory_order_acquire) >> (page & 63)) & 1;
  }
  // The faulting thread (under the memory system's lock): counts faults of [first, last].
  void CountFaults(uint32_t first_page, uint32_t last_page);
  std::unique_ptr<std::atomic<uint32_t>[]> page_faults_;  // (frame << 8) | faults within the window
  std::unique_ptr<std::atomic<uint64_t>[]> hot_bits_;
  std::atomic<uint32_t> hot_bits_set_{0};
  struct HotPage {
    uint32_t page = 0;
    uint32_t changed_frame = 0;
    std::unique_ptr<uint8_t[]> copy;  // the page as last seen (none until the first poll)
  };
  std::vector<HotPage> hot_;  // the ring thread's (changes to it and to the copies under hot_copy_mutex_)
  std::vector<uint32_t> hot_stamped_;
  std::mutex hot_mutex_;
  // Load (record thread) reads hot_'s copies under it; PollHotPages (ring thread) takes it to change them.
  std::mutex hot_copy_mutex_;
  // Load: the guest pages [first_page, first_page + page_count) put together in `scratch`, the hot ones as the last
  // poll saw them (its copy) instead of as the CPU has them now. Returns nullptr (read guest memory directly) when no
  // page in the range has a copy. A hot page polled unchanged matches the texture exactly: a change seen by a later
  // poll stamps it (reload), and a load can no longer take a page while the CPU rewrites it (the record thread runs up
  // to a frame behind the ring; with mw12_cp_callbacks / mw12_early_writes the CPU is already writing the next frame).
  const uint8_t* HotSnapshot(uint32_t first_page, uint32_t page_count, std::vector<uint8_t>& scratch);
  std::vector<uint8_t> hot_scratch_[2];  // Load's: base, mips
  std::atomic<uint64_t> hot_snapshot_loads_{0}, hot_snapshot_differ_{0};
  // Diagnostics (mw12_lock_probe, default off): hot_copy_mutex_ wait / hold ticks (cntpct, 19.2 MHz on Switch) and
  // call counts of HotSnapshot (record thread) and PollHotPages (ring thread), and the poll's total time.
  std::atomic<bool> lock_probe_{false};
  std::atomic<uint64_t> probe_[8]{};  // 0 snap calls (past the AnyHot gate), 1 snap wait, 2 snap hold, 3 snap hot pages
                                      // scanned, 4 poll calls, 5 poll lock wait (all acquisitions), 6 poll total, 7 poll acquisitions
 public:
  struct LockProbe { uint64_t v[8]; };
  LockProbe lock_probe() const {
    LockProbe p;
    for (int i = 0; i < 8; ++i) p.v[i] = probe_[i].load(std::memory_order_relaxed);
    return p;
  }
 private:
  std::vector<uint32_t> new_hot_;  // found hot since the last poll (hot_mutex_)
  uint32_t light_table_base_ = 0;
  alignas(16) uint8_t light_table_[1024];
  std::atomic<uint32_t> poll_frame_{0};
  std::atomic<uint32_t> frame_{0};
  std::atomic<bool> hot_enabled_{false};  // set by the first poll (mw12_hot_pages)
  std::atomic<uint64_t> watch_faults_{0}, hot_count_{0}, hot_changes_{0};
  static constexpr uint32_t kPageCount = 0x20000000 >> 12;
  static constexpr uint32_t kRegionShift = 9;  // 512 pages = 2 MB
  std::unique_ptr<std::atomic<uint32_t>[]> page_epochs_;
  std::unique_ptr<std::atomic<uint32_t>[]> region_epochs_;
  std::atomic<uint32_t> write_epoch_{1};
  std::atomic<uint32_t> stamps_done_{1};  // see stamps_done()
  // Writes to pages that hold (or held) a texture loaded from memory: a bit per 4 KB page, set at load.
  std::atomic<uint32_t> texture_write_epoch_{1};
  std::unique_ptr<std::atomic<uint64_t>[]> texture_pages_;
  void MarkTexturePages(uint32_t first_page, uint32_t last_page);
  uint64_t gpu_epoch_ = 0;
  uint32_t anisotropy_cap_ = 0;
  uint64_t anisotropy_requests_[8] = {};
  // Streaming textures' checks (StreamingCheck): due, kept (same frame), reloaded, stopped being dynamic; [4] planes
  // made dynamic; [5] loads that read a frame loaded before the last one (the picture went back; not blocked).
  uint64_t stream_stats_[6] = {};
  uint64_t resolve_epoch_ = 0;
  bool last_binding_volatile_ = false;
  const Texture* last_texture_ = nullptr;  // the memory texture the last Get() bound, if any
  bool last_gpu_image_ = false;             // the last Get() bound a resolved image
  mutable uint64_t misses_[kMissCount] = {};
  struct SlotCache {
    uint32_t fetch[6] = {};
    uint32_t write_epoch = 0;
    uint64_t gpu_epoch = 0;
    const Texture* texture = nullptr;  // the texture loaded from memory it binds (nodes are stable)
    uint32_t load_epoch = 0;
    uint32_t texture_epoch = 0;  // texture_write_epoch_ when the texture's pages were last found clean
    bool gpu_image = false;  // a resolved image (only GPU image changes, gpu_epoch, affect it)
    bool volatile_binding = false;  // follows image versions: valid until the next resolve
    bool streaming = false;  // the texture is a streaming one (reloaded every frame it is used): no fast path
    uint32_t used_frame = ~0u;  // frame the texture's last use was noted for
    uint64_t resolve_epoch = 0;
    Binding binding;
    bool valid = false;
  };
  // Direct-mapped by a hash of the fetch constant (a collision only costs a lookup).
  static constexpr uint32_t kBindingCacheBits = 13;
  static uint32_t BindingIndex(const uint32_t* fetch) {
    uint64_t h = 0;
    for (uint32_t i = 0; i < 6; ++i) {
      h = (h ^ fetch[i]) * 0x9E3779B97F4A7C15ull;
    }
    return uint32_t(h >> (64 - kBindingCacheBits));
  }
  std::unique_ptr<SlotCache[]> binding_cache_ = std::make_unique<SlotCache[]>(size_t(1) << kBindingCacheBits);
  void* invalidation_handle_ = nullptr;
  uint64_t reloads_ = 0;
  uint32_t AllocateSlot(uint32_t heap);
  std::vector<uint32_t> free_slots_[3];
  // reuse: the texture being reloaded (same key): its image, view and slot are written again.
  Texture Load(const uint32_t* fetch, const Texture* reuse = nullptr);
  std::unordered_map<uint64_t, Texture> textures_;
  uint32_t next_3d_slot_ = 1, next_cube_slot_ = 1;
  uint64_t loaded_ = 0, unsupported_ = 0, load_ns_ = 0;
  uint64_t load_phases_[7] = {};
  alignas(64) uint8_t staging_row_[65536];  // Load: one row of blocks put together before the upload copy

  bool CreateDummies();
  void WriteImage(uint32_t heap, uint32_t slot, gpu::ViewHandle view);
  void WriteSampler(uint32_t slot, gpu::SamplerHandle sampler);
  uint32_t SamplerSlot(const uint32_t* fetch);

  gpu::Context* vk_ = nullptr;
  rex::memory::Memory* memory_ = nullptr;
  gpu::Bindings* bindings_ = nullptr;  // the texture heaps
  uint32_t gpu_writes_ = 0;
  std::vector<uint32_t> image_handles_[3];  // per heap slot: the driver's descriptor word (2D, 3D, cube)
  std::vector<uint32_t> sampler_handles_;   // per sampler heap slot
  GpuImageLookup gpu_images_;
  DepthAsColor depth_as_color_;
  PadEdges pad_edges_;
  // The guest-visible size of a GPU image sampled with this fetch, when the clamp modes make texels past it
  // matter (smaller than the image on a clamped axis); false otherwise.
  static bool ClampedGuestSize(const uint32_t* fetch, uint32_t image_width, uint32_t image_height, uint32_t& width,
                               uint32_t& height);

  gpu::ImageHandle dummy_images_[3] = {};
  gpu::Memory dummy_allocations_[3] = {};
  gpu::ViewHandle dummy_views_[3] = {};
  std::unordered_map<uint64_t, uint32_t> samplers_;  // sampler key -> slot
  std::vector<gpu::SamplerHandle> sampler_objects_;
  // Views of GPU-produced images: serial -> (swizzle, view, slot).
  struct GpuView {
    uint32_t swizzle;
    gpu::ViewHandle view;
    uint32_t slot;
  };
  std::unordered_map<uint64_t, std::vector<GpuView>> gpu_views_;
  uint32_t GpuImageSlot(const GpuImage& image, uint32_t swizzle);

  // A cube map whose faces and levels all come from GPU images (resolves), assembled from them on the GPU
  // and refreshed when one of them changes: MW12 renders its reflection probes, filters them level by
  // level and reads them back within the frame, while the copies in guest memory lag behind.
  struct AssembledCube {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    gpu::Memory allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t size = 0, levels = 0;
    std::vector<std::pair<uint64_t, uint64_t>> copied;  // (serial, version) per level * 6 + face
    std::vector<GpuView> views;
    uint32_t resolve_info = 0;  // of the faces' resolves
    // Up to date (nothing pending) as of cube_epoch_ and cube_seq_: until one of its source images is written, an
    // image appears where a face may lie, or a global change, nothing to check (CubeStillValid).
    uint64_t checked_cube_epoch = UINT64_MAX, checked_seq = 0;
    std::vector<uint64_t> source_serials;  // the GPU images its faces came from
    uint32_t faces_lo = 0, faces_hi = 0;   // lowest and highest face address
  };
  // Assembled cubes stayed valid only until any resolve or image change (~125 resolves a frame in town), so each was
  // checked again (48 image lookups) at almost every draw: ~14 % of the record thread (console, 2026-11-09). A log of
  // what changed since lets a cube skip the check unless the change concerns it.
  struct CubeEvent {
    uint64_t value = 0;  // an image serial, or a guest address
    bool address = false;
  };
  static constexpr size_t kCubeLogSize = 1024;
  std::array<CubeEvent, kCubeLogSize> cube_log_{};
  uint64_t cube_seq_ = 0;    // events logged so far
  uint64_t cube_epoch_ = 0;  // global changes (no address): every cube is checked again
  void LogCubeEvent(uint64_t value, bool address) {
    cube_log_[cube_seq_ % kCubeLogSize] = {value, address};
    ++cube_seq_;
  }
  // reason (when false): kCubeCheckEpoch / kCubeCheckGap / kCubeCheckAddress / kCubeCheckSerial.
  bool CubeStillValid(AssembledCube& cube, uint32_t* reason);
  // Cube fetches whose faces no GPU image holds (environment maps loaded from memory): ~470 a frame at the gas
  // station each looked up 48 images for nothing (console_logs/desc_ab). Remembered, with the same checks as an
  // assembled cube (an image appearing near a face, a global change), and looked at again only then.
  std::unordered_map<uint64_t, AssembledCube> no_cubes_;
  void MarkCubeChecked(AssembledCube& cube, uint64_t key, const std::vector<GpuImage>& sources);
  std::unordered_map<uint64_t, AssembledCube> cubes_;  // by TextureKey
  // Guest addresses of a cube fetch's faces and levels (level * 6 + face), by TextureKey.
  struct CubePlan {
    bool usable = false;
    uint32_t size = 0, levels = 0;
    std::vector<uint32_t> addresses;
  };
  mutable std::unordered_map<uint64_t, CubePlan> cube_plans_;
  // The GPU images of every face and level of a cube fetch (level * 6 + face), or false.
  bool CubeSources(const uint32_t* fetch, std::vector<GpuImage>& sources, uint32_t& size, uint32_t& levels) const;
  // The assembled cube of a fetch, its pending copies recorded (outside render passes) when `record`.
  AssembledCube* AssembledCubeFor(const uint32_t* fetch, bool record, bool* stale);
  std::vector<GpuImage> cube_sources_;  // AssembledCubeFor's
  uint32_t AssembledCubeSlot(AssembledCube& cube, uint32_t swizzle);
  uint32_t next_2d_slot_ = 1;
  bool dummies_cleared_ = false;
};

}  // namespace mw12::render
