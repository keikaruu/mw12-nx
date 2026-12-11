// MW12 renderer: the frame around the draws: GPU results waited for and applied, submissions, image dumps and the
// swap (see renderer.h). Render targets, passes and resolves are the EDRAM model's (edram_targets.h).

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <rex/system/guest_fence_signal.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/system/xmemory.h>
#include <rex/ui/vulkan/presenter.h>

#include <rex/graphics/pipeline/texture/util.h>

#include "trace_addr.h"
#include "guest_writeback.h"
#include "renderer.h"
#include "texture_cache.h"

REXCVAR_DECLARE(bool, mw12_merge_tiles);
REXCVAR_DEFINE_BOOL(mw12_depth_copy_engine, false, "MW12",
                    "MW12 renderer (Switch): depth resolves copied by the copy engine (the 3D engine's shader copy writes "
                    "depth from a fragment shader)");
#include "switch_host.h"
#include "guest_gpu_probe.h"

REXCVAR_DEFINE_INT32(mw12_guest_gpu_probe, 0, "MW12",
                     "MW12 renderer (Switch, diagnostics): once, at the next swap, map guest memory into the GPU "
                     "through its host aliases and compare a GPU copy (guest_gpu_probe.h): 1 = the 40x22 mask at "
                     "guest 1C124000, else a guest physical address; logged as [probe]");
namespace mw12::render {
REXCVAR_DECLARE(bool, mw12_zero_texture_check);
}  // namespace mw12::render
REXCVAR_DECLARE(bool, mw12_resolve_swap);
REXCVAR_DECLARE(bool, mw12_depth_zcull);
REXCVAR_DECLARE(bool, mw12_resolve_lazy_swap);
REXCVAR_DEFINE_BOOL(mw12_depth_handover, true, "MW12",
                    "MW12 renderer: a depth target whose draws start with a whole clear is drawn straight into the "
                    "band of the depth image its matching resolve went to last frame (the shadow cascades into their "
                    "atlas): that resolve copies nothing");
REXCVAR_DEFINE_BOOL(mw12_lazy_return, true, "MW12",
                    "MW12 renderer: a resolve into an image holding a lazy target's content gives the image back to "
                    "the target (no copy; the image keeps only what the resolve writes); false: the target's content "
                    "is copied back first");
REXCVAR_DEFINE_BOOL(mw12_resolve_part_swap, true, "MW12",
                    "MW12 renderer: a resolve from the corner of a larger colour target that clears it swaps too (the "
                    "resolved image takes the target's size); false: it copies");
REXCVAR_DEFINE_INT32(mw12_dump_swap, 0, "MW12",
                     "MW12 renderer: at this swap, write the frontbuffer and every render target used in "
                     "that frame to mw12_dump_dir (raw, see tools/render_dump.py)");
REXCVAR_DEFINE_STRING(mw12_dump_dir, "E:/NFS_MW12_NX_dump/mw12_dump", "MW12", "Where mw12_dump_swap writes");
REXCVAR_DECLARE(bool, mw12_gpu_profile_split);
REXCVAR_DEFINE_INT32(mw12_memory_reserve_mb, 256, "MW12",
                     "MW12 renderer (deko3d): when the heap has less than this much in one piece (probed every 30 "
                     "frames), the texture cache releases what it did not use for 2 s and pools no images for a while "
                     "(0: off)");
REXCVAR_DEFINE_INT32(mw12_texture_evict_frames, 300, "MW12",
                     "MW12 renderer: textures loaded from memory and not bound for this many frames are released, "
                     "their images reused by later loads (0: kept for good, as before)");
REXCVAR_DEFINE_BOOL(mw12_barrier_narrow, true, "MW12",
                    "MW12 renderer: full barriers name only the writes that happened (render target output, the copy "
                    "engine, and shader stores only after memory export or a compute pass since the last one) and "
                    "the reads that follow. NVK turns MEMORY_WRITE into a shader cache flush + invalidate and "
                    "MEMORY_READ into constant / indirect cache invalidations on top of the wait for idle; its "
                    "image copies run on the copy engine, outside the shader caches");
REXCVAR_DEFINE_BOOL(mw12_barrier_tracking, true, "MW12",
                    "MW12 renderer: full barriers only where a later command depends on earlier GPU work (pass "
                    "starts, sampling, resolves, readbacks, clears); false: one at every pass start, resolve, readback "
                    "and clear as before");
REXCVAR_DEFINE_BOOL(mw12_swap_thread, true, "MW12",
                    "MW12 renderer: the frontbuffer copied at the swap and the presenter's refresh done from that copy "
                    "on a thread of its own once the frame is in the queue (neither the record nor the submit thread "
                    "waits for the presenter); false: mw12_async_swap or the record thread, as before");
REXCVAR_DEFINE_BOOL(mw12_async_swap, false, "MW12",
                    "MW12 renderer: the swap's presenter refresh on the submit thread (the record thread does not wait "
                    "for the queue; a blocked presenter then holds every submission)");
REXCVAR_DEFINE_INT32(mw12_watch_runs_max, 750, "MW12",
                     "MW12 renderer: when the guest memory pages watched for texture writes form more separate runs "
                     "than this, the watches of the textures unused the longest are dropped (they reload if used "
                     "again), and if that is not enough every watch. On Horizon each run is a hole in a mapping, from "
                     "a kernel pool shared with the system: it ran out after minutes of driving at ~940 runs (crash on "
                     "a write, 0xCE01); at 600 the drop of every watch came every 2-5 s (hitches). 0: never; "
                     "negative: drop every watch at every check (a test of the drop). Past it, up to 48 unused "
                     "textures a check (10 frames) stop being watched; every watch is dropped past it plus 15%");
REXCVAR_DEFINE_INT32(mw12_resolve_readback_texels, 16384, "MW12",
                     "MW12 renderer: resolves of up to this many texels are also written to guest memory for "
                     "the game's CPU, once the GPU is done with them (0: none, -1: all; larger ones are only "
                     "sampled by the GPU, as the SDK reads back only resolves of up to 64 KB)");
// cpu-path-plan stage 5 (diagnostic, live): the readback worker's copy of each resolve is not written to guest memory.
// Everything else stays as it is (the copy, the swap decision, the texture invalidation), so the CPU and frame
// difference is the cost of that write alone. The game's CPU reads stale data: a measurement, not a fix.
REXCVAR_DEFINE_BOOL(mw12_skip_resolve_writeback, false, "MW12",
                    "MW12 renderer (diagnostics): resolves are copied and read back as usual, but the copy is not "
                    "written to guest memory (the game's CPU sees stale data)");
// cpu-path-plan stage 5, selective writeback (live): only the destinations the game's CPU (or a texture assembled
// from guest memory) reads need the readback. Empty = every small resolve, as before.
REXCVAR_DEFINE_STRING(mw12_resolve_writeback_list, "", "MW12",
                      "MW12 renderer: physical base addresses (hex, comma or space separated) of the small resolves "
                      "read back to guest memory; the others are not read back at all. Empty: all of them");
REXCVAR_DEFINE_BOOL(mw12_resolve_writeback_poison, false, "MW12",
                    "MW12 renderer (verification of mw12_resolve_writeback_list): destinations off the list are "
                    "written with a constant fill (0xA5 bytes) instead of being left alone, so any reader of them "
                    "shows wrong");

namespace mw12::render {

namespace {

uint32_t g_diag_swaps = 0;

}  // namespace

void Renderer::EnsureFrame() {
  if (!vk_.recording()) {
    // The frame slot about to be reused may hold readback memory whose results the readback thread has not
    // written yet: those blocks are set aside under their submission instead of waiting for the thread (it cost
    // the record thread ~4 ms a frame on the console), and come back to a pool once written.
    vk_.WaitNextSlot();
    ApplyCompleted();
    // The first submission whose readbacks are not written yet (ReadbacksDone is monotonic), without the lock.
    const uint64_t first_open = results_.first_open();
    const auto done = [first_open](uint64_t submission) { return submission < first_open; };
    if (!done(vk_.NextSlotSubmission())) {
      vk_.RetireNextSlotReadback();
    }
    vk_.ReclaimReadback(done);
    vk_.BeginFrame();
    ProfileStamp("idle (between command buffers)");
  }
}

void Renderer::AddPending(std::function<void()> op, bool ordered, uint32_t begin, uint32_t length) {
  results_.Add(std::move(op), ordered, begin, length);
}

bool Renderer::PendingWrites(uint32_t begin, uint32_t length) const {
  return results_.Writes(begin, length);
}

bool Renderer::DeferGuestWrite(uint32_t address_and_endian, uint32_t value) {
  if (!results_.DeferGuestWrite(memory_, address_and_endian, value)) {
    return false;
  }
  ++stats_.deferred_writes;
  return true;
}

void Renderer::TimelineCompleted() {
  const uint64_t completed = vk_.CompletedFrame();
  while (timeline_done_count_ < timeline_submit_count_ &&
         timeline_submission_[timeline_done_count_ % kTimelineSlots] <= completed) {
    const uint64_t n = timeline_done_count_++;
    const uint64_t now = Ticks();
    // The ring thread ran more than kTimelineSlots swaps ahead (a backlog): this swap's stamps (and its
    // predecessor's) were overwritten, its times unknown.
    if (timeline_ring_count_.load(std::memory_order_acquire) > n + kTimelineSlots - 1 ||
        timeline_submit_count_ > n + kTimelineSlots - 1) {
      timeline_.log[n % kFrameLogSize] = FrameTimes{};
      ++timeline_.frames;
      continue;
    }
    const uint64_t ring = timeline_ring_[n % kTimelineSlots].load(std::memory_order_relaxed);
    const uint64_t submit = timeline_submit_[n % kTimelineSlots];
    timeline_.ring_to_submit += submit - ring;
    timeline_.submit_to_done += now - submit;
    FrameTimes& f = timeline_.log[n % kFrameLogSize];
    f = FrameTimes{};
    f.ring_to_submit = submit - ring;
    f.submit_to_done = now - submit;
    if (n > 0) {
      const uint32_t s = n % kTimelineSlots, p = (n - 1) % kTimelineSlots;
      f.period = ring - timeline_ring_[p].load(std::memory_order_relaxed);
      timeline_.period += f.period;
      f.record_busy = timeline_busy_[s] - timeline_busy_[p];
      f.pipelines = uint32_t(timeline_pipelines_[s] - timeline_pipelines_[p]);
      f.textures = uint32_t(timeline_textures_[s] - timeline_textures_[p]);
      f.texture_load_ns = timeline_texture_ns_[s] - timeline_texture_ns_[p];
      f.queue_lock_ns = timeline_queue_lock_ns_[s] - timeline_queue_lock_ns_[p];
    }
    // The game waits at the next swap for this one's work: if the ring parsed that swap already, it has waited
    // since then.
    if (timeline_ring_count_.load(std::memory_order_acquire) > n + 1) {
      const uint64_t next = timeline_ring_[(n + 1) % kTimelineSlots].load(std::memory_order_relaxed);
      if (now > next) {
        timeline_.main_wait += now - next;
        ++timeline_.main_waits;
      }
    }
    ++timeline_.frames;
  }
}

void Renderer::ApplyCompleted() {
  if (timeline_done_count_ < timeline_submit_count_) {
    TimelineCompleted();
  }
  if (results_.Apply()) {
    applied_seq_.store(back_seq_, std::memory_order_release);
  }
}

bool Renderer::WaitForPending(uint64_t timeout_ns) {
  const uint64_t target = results_.next_submission();
  if (target == UINT64_MAX) {
    return false;
  }
  if (target > vk_.submitted_frames()) {
    Flush(false);  // still being recorded
  }
  const bool waited = target > vk_.CompletedFrame();
  if (waited) {
    vk_.WaitSubmission(target, timeout_ns);
  }
  ApplyCompleted();
  return waited;
}

void Renderer::Flush(bool wait) {
  if (vk_.recording()) {
    edram_.EndPass(kEndFlush);
    ProfileStamp("submit (barriers, copies, clears before it)");
    vk_.SubmitFrame();
    ++stats_.flushes;
  }
  if (wait) {
    const uint64_t wait_start = vk_.gpu_wait_ns();
    vk_.WaitIdle();
    ++stats_.idle_waits;
    stats_.idle_wait_ns += vk_.gpu_wait_ns() - wait_start;
    // Everything applied: the readbacks first, then what was ordered after them.
    ApplyCompleted();
    results_.WaitReadbacks(UINT64_MAX);
  }
  ApplyCompleted();
}

void Renderer::DumpImages(const std::string& tag, const std::string& dir_override) {
  EnsureFrame();
  edram_.EndPass();
  edram_.Barrier();
  struct Item {
    std::string name;
    const uint8_t* data;
    gpu::Context::Upload buffer;
    VkDeviceSize size;
  };
  std::vector<Item> items;
  const auto add = [&](const std::string& name, gpu::ImageHandle image, VkFormat format, uint32_t width, uint32_t height,
                       bool depth, bool stencil = false) {
#if defined(MW12_DEKO3D)
    // deko3d copies a float depth-stencil image whole (64-bit texels).
    const uint32_t depth_bytes = format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4;
#else
    const uint32_t depth_bytes = 4;
#endif
    const uint32_t bytes_per_texel = stencil ? 1 : depth ? depth_bytes : ReadbackBytesPerTexel(format);
    // No image: a depth-as-colour entry on deko3d (a view of the depth image itself, dumped with it).
    if (!image || !bytes_per_texel || !width || !height) {
      return;
    }
    const VkDeviceSize size = VkDeviceSize(width) * height * bytes_per_texel;
    gpu::Context::Upload buffer;
    if (!vk_.AllocateReadback(size, 256, buffer)) {
      return;
    }
    gpu::Commands gpu(vk_);
    gpu.CopyImageToBuffer(image, stencil ? gpu::kStencil : depth ? gpu::kDepth : gpu::kColor, 0, 0, width, height,
                          buffer.buffer, buffer.offset);
    items.push_back({fmt::format("{}_{}_{}x{}_vk{}", tag, name, width, height,
                                 stencil ? uint32_t(VK_FORMAT_S8_UINT) : uint32_t(format)),
                     buffer.data, buffer, size});
    if (depth && !stencil) {
      // The stencil plane next to it.
      const std::string stencil_name = name + "_stencil";
      gpu::Context::Upload stencil_buffer;
      const VkDeviceSize stencil_size = VkDeviceSize(width) * height;
      if (vk_.AllocateReadback(stencil_size, 256, stencil_buffer)) {
        gpu.CopyImageToBuffer(image, gpu::kStencil, 0, 0, width, height, stencil_buffer.buffer,
                              stencil_buffer.offset);
        items.push_back({fmt::format("{}_{}_{}x{}_vk{}", tag, stencil_name, width, height,
                                     uint32_t(VK_FORMAT_S8_UINT)),
                         stencil_buffer.data, stencil_buffer, stencil_size});
      }
    }
  };
  for (auto& [key, target] : edram_.targets()) {
    if (target->last_frame == frame_) {
      add(fmt::format("target_{}_b{}_f{}_u{}", target->depth ? "depth" : "color", target->base, target->guest_format,
                      target->last_use),
          target->image, target->format, target->width, target->height, target->depth);
    }
  }
  for (auto& [key, resolved] : edram_.resolved()) {
    add(fmt::format("resolved_{:08X}_s{}{}_i{:08X}", uint32_t(key >> 32), resolved->serial,
                    resolved->depth ? "_depth" : "", resolved->dest_info),
        resolved->image, resolved->format, resolved->width, resolved->height, resolved->depth);
    if (const EdramTargets::DepthColor* color = edram_.FindDepthColor(resolved->serial)) {
      add(fmt::format("depthcolor_{:08X}_s{}", uint32_t(key >> 32), resolved->serial), color->image,
          VK_FORMAT_R8G8B8A8_UNORM, resolved->width, resolved->height, false);
    }
  }
  Flush(true);
  const std::string dir = dir_override.empty() ? REXCVAR_GET(mw12_dump_dir) : dir_override;
  std::filesystem::create_directories(dir);
  for (const Item& item : items) {
    vk_.InvalidateUpload(item.buffer, item.size);
    if (FILE* f = std::fopen(fmt::format("{}/{}.raw", dir, item.name).c_str(), "wb")) {
      std::fwrite(item.data, 1, size_t(item.size), f);
      std::fclose(f);
    }
  }
  REXLOG_INFO("[mw12r] dumped {} images ({}) to {}", items.size(), tag, dir);
}

void Renderer::SwapThreadMain() {
  for (;;) {
    SwapJob job;
    {
      std::unique_lock<std::mutex> lock(swap_mutex_);
      swap_cv_.wait(lock, [this]() { return swap_stop_ || !swap_jobs_.empty(); });
      if (swap_jobs_.empty()) {
        return;
      }
      job = std::move(swap_jobs_.front());
      swap_jobs_.pop_front();
    }
    // The frame's command buffers in the queue first: the blit is submitted behind them (short: the submit
    // thread is at most a few command buffers behind).
    while (vk_.queued_frames() < job.submission) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    job.refresh();
    swap_pending_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

void Renderer::BackSwap(rex::ui::Presenter* presenter, uint32_t frontbuffer, uint32_t width,
                        uint32_t height) {
  // The watched pages (texture cache, kept vertex data): past the limit, the textures unused the longest stop being
  // watched until the runs are 3/4 of it; every watch is dropped if that cannot get them below the limit.
  if (const int32_t evict = REXCVAR_GET(mw12_texture_evict_frames); evict > 0 && ++evict_check_frames_ >= 30) {
    evict_check_frames_ = 0;
    textures_->EvictUnused(uint32_t(evict), 64);
    // Memory: less than the reserve in one piece (the heap is shared with the game's own allocations) and the cache
    // lets go of what the last 2 s did not use. Without it the town ran the heap out after a few minutes and deko3d
    // aborted the process (2026-11-04).
    const uint64_t reserve = uint64_t(std::max(REXCVAR_GET(mw12_memory_reserve_mb), 0)) << 20;
    if (reserve && !vk_.HasHeadroom(reserve)) {
      textures_->RelievePressure(60);
    }
    // Every 10 s: the largest piece the heap has (doubling probes up to 2 GB), for the log.
    if (++headroom_reports_ % 10 == 0) {
      uint64_t free_mb = 0;
      for (uint64_t mb = 16; mb <= 2048 && vk_.HasHeadroom(mb << 20); mb *= 2) {
        free_mb = mb;
      }
      REXLOG_INFO("[mw12r] heap headroom: at least {} MB in one piece; images not created for want of memory: {}",
                  free_mb, vk_.alloc_failures());
    }
  }
  if (textures_->memory_short()) {
    textures_->RelievePressure(30);  // an image could not be created this frame
  }
  if (REXCVAR_GET(mw12_zero_texture_check) && ++zero_check_frames_ >= 60) {
    zero_check_frames_ = 0;
    textures_->CheckZeroLoads();
  }
  if (++watch_check_frames_ >= 10) {
    watch_check_frames_ = 0;
    const int32_t limit = REXCVAR_GET(mw12_watch_runs_max);
    size_t runs = memory_->PhysicalWatchRunsNow();
    stats_.watch_runs = runs;
    if (limit > 0 && runs > size_t(limit)) {
      const size_t before = runs;
      size_t dropped = 0;
      // At most 48 textures a check (each drop is a kernel call per view): a drop of hundreds at once was itself a
      // hitch. Every watch goes only past the limit plus 15%.
      for (uint32_t min_age : {600u, 120u, 30u, 8u}) {
        while (runs > size_t(limit) * 3 / 4 && dropped < 48) {
          const size_t n = textures_->DropOldWatches(min_age, 16);
          if (!n) {
            break;
          }
          dropped += n;
          runs = memory_->PhysicalWatchRunsNow();
        }
      }
      stats_.watch_trimmed += dropped;
      static uint32_t logged = 0;
      if (logged++ < 64) {
        REXLOG_INFO("[mw12r] watched page runs {} past {}: watches of {} unused textures dropped -> {} runs", before,
                    limit, dropped, runs);
      }
    }
    if (++watch_count_checks_ >= 6) {
      watch_count_checks_ = 0;
      size_t pages = 0;
      memory_->PhysicalWatchRuns(&pages);
      stats_.watch_pages = pages;
    }
    if (limit < 0 || (limit > 0 && runs > size_t(limit) * 115 / 100)) {
      const size_t pages = stats_.watch_pages;
      const auto start = std::chrono::steady_clock::now();
      memory_->DropAllPhysicalWatches();
      size_t pages_after = 0;
      const size_t runs_after = memory_->PhysicalWatchRuns(&pages_after);
      ++stats_.watch_drops;
      REXLOG_WARN("[mw12r] watched pages dropped: {} runs ({} pages) -> {} runs ({} pages) in {:.1f} ms", runs,
                  pages, runs_after, pages_after, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
  }
  EnsureFrame();
  edram_.EndPass();
  ProfileStamp("swap (barriers, copies, clears before it)");
  // The frontbuffer is a resolved image: find it by address.
  Resolved* source = nullptr;
  for (auto& [key, resolved] : edram_.resolved()) {
    if (uint32_t(key >> 32) == (frontbuffer & 0x1FFFFFFF) && !resolved->depth && resolved->current) {
      source = resolved.get();
    }
  }
  bool presented = false;
  if (capture_log_) {
    CaptureEnd(frontbuffer, width, height);
    EnsureFrame();
  }
  const int32_t dump_swap = REXCVAR_GET(mw12_dump_swap);
  if (dump_swap > 0 && frame_ + 1 == uint64_t(dump_swap)) {
    DumpImages(fmt::format("swap{}", frame_ + 1));
    EnsureFrame();
  }
  if (g_diag_swaps++ < 12) {
    std::string keys;
    for (auto& [key, resolved] : edram_.resolved()) {
      keys += fmt::format(" {:08X}({}x{})", uint32_t(key >> 32), resolved->width, resolved->height);
    }
    REXLOG_INFO("[mw12r] swap {}: frontbuffer {:08X} {}x{} -> {} | resolved:{}", frame_, frontbuffer, width, height,
                source ? "found" : "NOT FOUND", keys);
  }
  // The frame's work first, then (on the submit thread, after it in the queue) the presenter's refresh with the
  // blit into its image in a command buffer of its own: the presenter submits its paint right after, and the
  // record thread no longer waits for the queue (the presenter holds its lock through vkQueuePresentKHR) at
  // every swap.
  // mw12_swap_thread: the frontbuffer copied for the swap thread, in this frame's command buffer (swap_copies_).
  const bool swap_thread = REXCVAR_GET(mw12_swap_thread) && presenter && source && width && height;
  SwapCopy* copy = nullptr;
  if (swap_thread) {
    if (swap_pending_.load(std::memory_order_acquire) >= 2) {
      if ((swaps_dropped_++ & 63) == 0) {
        REXLOG_INFO("[mw12r] swap thread behind: {} frames not presented so far", swaps_dropped_);
      }
    } else {
      SwapCopy& slot = swap_copies_[swap_copy_index_++ % kSwapCopies];
      if (slot.width != source->width || slot.height != source->height || slot.format != source->format) {
        if (slot.image) {
          gpu::DestroyImageLater(vk_, slot.image, slot.allocation);
        }
        slot = SwapCopy{};
        gpu::ImageDesc info;
        info.format = source->format;
        info.width = source->width;
        info.height = source->height;
        info.usage = gpu::usage::kCopySrc | gpu::usage::kCopyDst;
        if (gpu::CreateImage(vk_, info, slot.image, slot.allocation)) {
          slot.width = source->width;
          slot.height = source->height;
          slot.format = source->format;
          gpu::Commands(vk_).InitializeImage(slot.image, gpu::kColor);
        }
      }
      if (slot.image) {
        if (!edram_.BarrierTracking() || edram_.BarrierTextureWrites() || edram_.BarrierBeforeRead(source->image) ||
            edram_.BarrierBeforeTransferWrite(slot.image)) {
          edram_.Barrier();
        }
        edram_.NoteRead(source->image);
        edram_.NoteTransferWrite(slot.image);
        gpu::Commands(vk_).CopyImage(source->image, slot.image, gpu::kColor, 0, 0, 0, 0, slot.width, slot.height);
        copy = &slot;
      }
    }
  }
  if (vk_.recording()) {
    vk_.SubmitFrame();
  }
#if defined(MW12_DEKO3D)
  (void)presenter;
  (void)copy;
  if (swapchain_ && swapchain_->valid()) {
    if (source && width && height) {
      PresentDeko(source->image, std::min(width, source->width), std::min(height, source->height));
      presented = true;
    } else {
      PresentDeko(nullptr, 0, 0);  // black: the display is kept fed while the game has no frame yet
    }
  }
#else
  if (presenter && source && width && height && (!swap_thread || copy)) {
    const gpu::ImageHandle source_image = copy ? copy->image : source->image;
    const uint32_t source_width = copy ? copy->width : source->width;
    const uint32_t source_height = copy ? copy->height : source->height;
    auto refresh = [this, presenter, source_image, source_width, source_height, width, height]() {
      SwapBlit& slot = swap_blits_[swap_blit_index_++ % kSwapBlits];
      const auto& fn = vk_.fn();
      if (!slot.pool) {
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool_info.queueFamilyIndex = vk_.queue_family();
        VkCommandBufferAllocateInfo allocate_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (fn.vkCreateCommandPool(vk_.device(), &pool_info, nullptr, &slot.pool) != VK_SUCCESS ||
            fn.vkCreateFence(vk_.device(), &fence_info, nullptr, &slot.fence) != VK_SUCCESS) {
          return;
        }
        allocate_info.commandPool = slot.pool;
        allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate_info.commandBufferCount = 1;
        fn.vkAllocateCommandBuffers(vk_.device(), &allocate_info, &slot.command_buffer);
      }
      presenter->RefreshGuestOutput(
          width, height, 1280, 720, [&](rex::ui::Presenter::GuestOutputRefreshContext& context) -> bool {
          auto& vulkan_context =
              static_cast<rex::ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(context);
          // Reset only when this blit is submitted: the presenter may not call back (no active guest output, as
          // on loading screens), and a fence reset but never submitted would be waited for forever 3 swaps
          // later (console nir6: the submit thread stopped, everything with it - hangs while loading).
          fn.vkWaitForFences(vk_.device(), 1, &slot.fence, VK_TRUE, UINT64_MAX);  // 3 blits ago: long done
          fn.vkResetFences(vk_.device(), 1, &slot.fence);
          fn.vkResetCommandPool(vk_.device(), slot.pool, 0);
          const VkCommandBuffer cmd = slot.command_buffer;
          VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
          begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
          fn.vkBeginCommandBuffer(cmd, &begin_info);
          // The frame's writes to the source (submitted before) visible to the blit.
          VkMemoryBarrier source_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
          source_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
          source_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
          fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                  &source_barrier, 0, nullptr, 0, nullptr);
          VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
          barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
          barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
          barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          barrier.image = vulkan_context.image();
          barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          barrier.srcAccessMask = vulkan_context.image_ever_written_previously()
                                      ? rex::ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask
                                      : 0;
          barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          fn.vkCmdPipelineBarrier(cmd,
                                  vulkan_context.image_ever_written_previously()
                                      ? rex::ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask
                                      : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
          VkImageBlit blit{};
          blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          blit.srcOffsets[1] = {int32_t(std::min(width, source_width)), int32_t(std::min(height, source_height)), 1};
          blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
          blit.dstOffsets[1] = {int32_t(width), int32_t(height), 1};
          fn.vkCmdBlitImage(cmd, source_image, VK_IMAGE_LAYOUT_GENERAL, vulkan_context.image(),
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
          barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
          barrier.newLayout = rex::ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout;
          barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          barrier.dstAccessMask = rex::ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask;
          fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  rex::ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask, 0, 0,
                                  nullptr, 0, nullptr, 1, &barrier);
          fn.vkEndCommandBuffer(cmd);
          // In the queue before the presenter's own work (nothing else submits meanwhile: the submit thread is
          // drained or runs this).
          vk_.SubmitExternal(cmd, slot.fence);
          return true;
        });
    };
    if (swap_thread) {
      // After this frame's last command buffer is in the queue, on the swap thread (nothing here waits).
      swap_pending_.fetch_add(1, std::memory_order_acq_rel);
      {
        std::lock_guard<std::mutex> lock(swap_mutex_);
        if (!swap_thread_.joinable()) {
          swap_thread_ = std::thread([this]() { SwapThreadMain(); });
        }
        swap_jobs_.push_back({vk_.submitted_frames(), std::move(refresh)});
      }
      swap_cv_.notify_one();
    } else if (REXCVAR_GET(mw12_async_swap)) {
      // On the submit thread: the record thread goes on, but a presenter that blocks (its paint, the swapchain)
      // holds every submission behind it (console nir6-9: 2 s stalls, hangs while loading).
      vk_.RunOnSubmitThread(std::move(refresh));
    } else {
      // Here, after the frame's submissions are in the queue (as before nir6).
      vk_.DrainSubmits();
      refresh();
    }
    presented = true;
  }
#endif
  vk_.MarkFrameEnd();
  textures_->SetAnisotropyCap(anisotropy_cap_request_.load(std::memory_order_relaxed));
  timeline_submit_[timeline_submit_count_ % kTimelineSlots] = Ticks();
  timeline_submission_[timeline_submit_count_ % kTimelineSlots] = vk_.submitted_frames();
  if (busy_since_) {
    // Lean: the busy span so far is counted at each swap (a queue that never empties still reports).
    const uint64_t now = Ticks();
    busy_span_ticks_ += now - busy_since_;
    busy_since_ = now;
  }
  timeline_busy_[timeline_submit_count_ % kTimelineSlots] =
      phase_ticks_[kPhaseBackBusy] * kTimedEvery + busy_span_ticks_;
  stats_.pipelines = pipelines_.created();
  timeline_pipelines_[timeline_submit_count_ % kTimelineSlots] = stats_.pipelines;
  timeline_textures_[timeline_submit_count_ % kTimelineSlots] = textures_->loaded();
  timeline_texture_ns_[timeline_submit_count_ % kTimelineSlots] = textures_->load_ns();
  timeline_queue_lock_ns_[timeline_submit_count_ % kTimelineSlots] = vk_.queue_lock_ns();
  ++timeline_submit_count_;
  if (g_diag_swaps <= 12) {
    REXLOG_INFO("[mw12r] swap {}: presented {}", frame_, presented);
  }
  ApplyCompleted();
  ++frame_;
  edram_.SetFrame(frame_);
  LatchFrameCvars();
  if (const int32_t probe = REXCVAR_GET(mw12_guest_gpu_probe); probe && !guest_gpu_probe_done_) {
    guest_gpu_probe_done_ = true;
    REXLOG_INFO("[probe] {}", RunGuestGpuProbe(memory_, probe == 1 ? 0x1C124000u : uint32_t(probe)));
  }
  // New pipelines reach the disk cache within 20 s (the console build is rarely shut down cleanly).
  pipelines_.SaveIfDue();
  ProfileFrameEnd();
  ProfileFrameStart();
  CaptureBegin();
}

}  // namespace mw12::render

namespace mw12::render {

void Renderer::LogRecent() {
  LogDraws(48);
  for (uint32_t i = 0; i < recent_.size(); ++i) {
    const RecentEvent& e = recent_[(recent_position_ + i) % recent_.size()];
    if (!e.frame && !e.a) {
      continue;
    }
    if (e.kind == 0) {
      REXLOG_WARN("[mw12r]   frame {} resolve {} base {} format {} rect {},{}-{},{} dest {:08X} info {:08X} control {:08X} "
                  "depth clear {:08X}",
                  e.frame, (e.a >> 31) ? "depth" : "color", (e.a >> 8) & 0xFFF, e.a & 0xFF, e.b & 0xFFFF, e.b >> 16,
                  e.c & 0xFFFF, e.c >> 16, e.d, e.e, e.f, e.g);
    } else {
      REXLOG_WARN("[mw12r]   frame {} memexport pixel shader draw: ps {:016X} c0 {:08X} c1 {:08X} tf0 address {:08X}",
                  e.frame, (uint64_t(e.a) << 32) | e.b, e.c, e.d, e.e);
    }
  }
}

}  // namespace mw12::render
