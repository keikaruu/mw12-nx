// MW12 renderer: deko3d context (docs/d2-deko3d-backend.md) - the console's GPU device, a ring of frames (command
// memory, fence, upload and readback arenas) and deferred destruction. VkContext's interface (what the renderer
// uses of it), so the renderer runs on either (gpu::Context).
//
// Uploads go to CPU-uncached, GPU-cached memory the GPU reads directly (as VkContext's arena); readbacks to
// CPU-cached memory, invalidated before they are read. Submissions are made at once (no submit thread yet: deko3d's
// submission is a few hundred bytes of command list handed to the kernel, no shared queue lock).
#pragma once

#if defined(__SWITCH__)

#include <deko3d.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mw12::render {

class DkContext {
 public:
  static constexpr uint32_t kFrames = 16;
  static constexpr uint64_t kArenaBlockSize = 32 * 1024 * 1024;  // the largest single upload
  static constexpr uint32_t kUploadBlockSize = 8 * 1024 * 1024;
  static constexpr uint32_t kReadbackBlockSize = 2 * 1024 * 1024;
  static constexpr uint32_t kCommandBlockSize = 1024 * 1024;

  struct Upload {
    DkGpuAddr buffer = 0;  // the block's GPU address: buffer + offset is the allocation's
    uint64_t offset = 0;
    uint8_t* data = nullptr;
    DkMemBlock block = nullptr;  // of the whole block (CPU cache maintenance)
  };

  bool Initialize();
  void Shutdown();
  DkDevice device() const { return device_; }
  DkQueue queue() const { return queue_; }

  DkCmdBuf BeginFrame();
  DkCmdBuf command_buffer() const { return cmdbuf_; }
  bool recording() const { return recording_; }
  void SubmitFrame();
  void DrainSubmits() {}
  void RunOnSubmitThread(std::function<void()> fn) { fn(); }
  void SetTag(uint64_t tag) { tag_ = tag; }
  uint64_t CompletedTag() const;  // any thread
  uint64_t submitted_frames() const { return submitted_; }
  uint64_t queued_frames() const { return submitted_shared_.load(std::memory_order_acquire); }
  uint64_t CompletedFrame();
  bool WaitSubmission(uint64_t submission, uint64_t timeout_ns);
  void WaitIdle();
  bool HaltForExit(uint64_t timeout_ns);
  void MarkFrameEnd() {}
  // Breadcrumbs (VkContext's GPU timestamps per pass): not on deko3d yet.
  void Crumb(std::string_view) {}
  bool crumbs_on() const { return false; }
  uint64_t gpu_wait_ns() const { return gpu_wait_ns_; }
  uint64_t gpu_busy_ns() const { return gpu_busy_ns_; }
  uint64_t gpu_frame_gap_ns() const { return gpu_frame_gap_ns_; }
  uint64_t gpu_inner_gap_ns() const { return 0; }
  uint64_t queue_lock_ns() const { return 0; }
  double timestamp_period_ns() const { return 1.0; }

  bool Allocate(uint64_t size, uint64_t alignment, Upload& out);
  bool AllocateReadback(uint64_t size, uint64_t alignment, Upload& out);
  void WaitNextSlot();
  uint64_t NextSlotSubmission() const { return frames_[submitted_ % kFrames].number; }
  void RetireNextSlotReadback();
  void ReclaimReadback(const std::function<bool(uint64_t)>& done);
  bool CreatePersistentBuffer(uint64_t size, Upload& out);
  void DestroyPersistentBuffer(Upload& buffer);
  // CPU writes visible to the GPU (uploads are uncached: nothing to do) / GPU writes visible to the CPU.
  void FlushUpload(const Upload& upload, uint64_t size) const {
    // Uploads are uncached; readback memory (the memory export window, filled by the CPU first) is not.
    if (upload.block) dkMemBlockFlushCpuCache(upload.block, uint32_t(upload.offset), uint32_t(size));
  }
  void InvalidateUpload(const Upload& upload, uint64_t size) const;
  static void InvalidateReadback(const Upload& upload, uint64_t size);

  void DestroyLater(std::function<void()> fn);
  void ReleaseAll();

  // GPU memory. A failed deko3d allocation aborts the process (no error path), so the block's memory is ours: taken
  // from the C heap (nullptr when it does not fit), its CPU cache lines written back and dropped, then handed to
  // deko3d. DestroyMemBlock frees both.
  DkMemBlock CreateMemBlock(uint32_t size, uint32_t flags);
  void DestroyMemBlock(DkMemBlock block);
  // Whether the heap has `bytes` in one piece now (a probe allocation, freed at once).
  static bool HasHeadroom(uint64_t bytes);
  // Blocks not created for want of memory (deko3d's own allocation would have aborted the process).
  uint64_t alloc_failures() const { return alloc_failures_.load(std::memory_order_relaxed); }
  // A compiled program (DKSH code section and control header) into the shader heap: code memory blocks of 4 MB,
  // each program at a 256-byte boundary, the blocks' last 1 KB left free (deko3d's prefetch). Any thread.
  bool LoadShader(const void* code, uint32_t size, const void* control, DkShader& out);

  // Bring-up diagnostics (mw12_deko3d_sync_each): after each of the next `sync_each` commands the work so far is
  // submitted and waited for (2 s); the first that the GPU does not finish is logged with `label` (the draw's
  // shaders) and the queue's error state, then checkpoints stop. Also: frames waited for over 2 s are logged.
  uint32_t sync_each = 0;
  bool own_storage = false;  // mw12_deko3d_own_storage: memory blocks in our heap memory (DkMemBlockMaker::storage)
  char label[96] = {};
  // Lean record mode (mw12_record_lean, set by the renderer at each swap): no out-of-line checkpoint call per command
  // unless sync_each is on, and the index buffer is bound only when it changes (DrawIndexed).
  bool lean = false;
  void Checkpoint(const char* what) {
    if (lean && !sync_each) return;
    CheckpointSlow(what);
  }
  void CheckpointSlow(const char* what);
  void ProbeSubmissions(uint32_t first = 0);
  // Bring-up: the seam's commands of each of the first submissions, logged when it is submitted.
  void Note(const char* what) {
    if (trace_left_) trace_ += what, trace_ += ' ';
  }
  uint32_t trace_left_ = 12;
  std::string trace_;
  bool lost() const { return lost_.load(std::memory_order_relaxed); }
  uint32_t CounterValue() const { return dkVariableRead(&counter_var_); }
  // Bring-up: the GPU came back (the counter moved after all): waits are made again.
  void Found() { lost_.store(false, std::memory_order_relaxed); }
  void WatchdogStatus(const char* where, uint64_t submission);

  // The render state the seam keeps across its calls (gpu::dk::Commands is made per call site): the scissor, which
  // attachment clears change and restore (with the viewport), and the bound pipeline's primitive.
  DkScissor scissor{0, 0, 0, 0};
  DkViewport viewport{0, 0, 1, 1, 0, 1};
  DkPrimitive primitive = DkPrimitive_Triangles;
  bool primitive_restart = false;  // the bound pipeline's
  uint32_t restart_index = 0;      // set in the command buffer (0: not yet)
  // The index buffer bound in the command buffer (GPU address with the offset, 32-bit indices); 0: none known. Reset
  // with every new command buffer (BeginFrame, SubmitFrame) and at every pass begin (BeginRendering).
  DkGpuAddr bound_index = 0;
  bool bound_index_32 = false;

 private:
  struct Block {
    DkMemBlock block = nullptr;
    uint8_t* data = nullptr;
    DkGpuAddr gpu = 0;
    uint32_t size = 0;
  };
  struct Frame {
    DkFence fence{};
    uint64_t number = 0;  // submitted_ when it was submitted
    std::vector<Block> commands;
    size_t command_block = 0;
    std::vector<Block> arena;
    size_t arena_block = 0;
    uint64_t arena_offset = 0;
    std::vector<Block> readback;
    size_t readback_block = 0;
    uint64_t readback_offset = 0;
    std::vector<std::function<void()>> destroy;
  };
  bool NewBlock(Block& block, uint32_t size, uint32_t flags);
  bool Suballocate(std::vector<Block>& blocks, size_t& index, uint64_t& offset, uint32_t block_size, uint32_t flags,
                   uint64_t size, uint64_t alignment, Upload& out, std::vector<Block>* pool = nullptr);
  static void AddCommandMemory(void* user, DkCmdBuf cmdbuf, size_t min_size);
  void WaitFrame(Frame& frame);
  uint64_t CountedCompletion() const;  // from the GPU-written counter

  std::mutex shader_mutex_;
  std::vector<DkMemBlock> shader_blocks_;  // shader_mutex_
  uint32_t shader_offset_ = 0;             // in the last block
  std::mutex storage_mutex_;
  std::unordered_map<DkMemBlock, void*> storage_;  // each block's memory
  // Live memory blocks by kind (0 images, 1 shader code, 2 other: uploads, readbacks, commands, descriptors),
  // logged every 10 s: what grows until deko3d runs out (2026-11-03).
  struct BlockInfo {
    uint32_t kind, size;
  };
  std::unordered_map<DkMemBlock, BlockInfo> blocks_;  // under storage_mutex_
  uint64_t block_bytes_[3] = {}, block_counts_[3] = {};
  std::chrono::steady_clock::time_point block_report_{};
  void TrackBlock(DkMemBlock block, uint32_t flags, uint32_t size);
  DkDevice device_ = nullptr;
  DkQueue queue_ = nullptr;
  DkCmdBuf cmdbuf_ = nullptr;
  Frame frames_[kFrames];
  uint32_t slot_ = 0;
  bool recording_ = false;
  uint64_t submitted_ = 0, completed_ = 0;
  // The GPU writes each submission's number (32 bits) and timestamps (start, end) after its work: completion read
  // without a fence query, from any thread (CompletedTag), and the GPU's busy time.
  DkMemBlock status_ = nullptr;
  volatile uint32_t* counter_ = nullptr;
  DkGpuAddr counter_gpu_ = 0;
  // The completion counter as a deko3d variable: the GPU sets it at the end of each submission (bottom of the
  // pipeline), the CPU reads it (dkVariableRead). Fences are not used to learn completion: on the console their
  // waits never returned for this context (2026-11-03, even for an empty submission) while the queue did work.
  DkVariable counter_var_{};
  // Waits until the counter reaches `number` (polling, short sleeps); false after timeout_ns.
  bool WaitCounter(uint64_t number, uint64_t timeout_ns);
  const uint64_t* frame_times_ = nullptr;  // per slot: start report, end report (16 bytes each: value, time)
  DkGpuAddr frame_times_gpu_ = 0;
  uint64_t prev_end_ns_ = 0;
  uint64_t gpu_wait_ns_ = 0, gpu_busy_ns_ = 0, gpu_frame_gap_ns_ = 0;
  // Readback blocks set aside under their submission (RetireNextSlotReadback) and blocks ready for reuse.
  struct RetiredReadback {
    uint64_t submission;
    std::vector<Block> blocks;
  };
  std::vector<RetiredReadback> retired_readback_;
  std::vector<Block> readback_pool_;
  static constexpr uint32_t kTagSlots = 64;
  struct TagSlot {
    std::atomic<uint64_t> number{0}, tag{0};
  };
  TagSlot tags_[kTagSlots];
  uint64_t tag_ = 0;
  std::atomic<uint64_t> submitted_shared_{0};
  std::atomic<bool> lost_{false};  // the GPU stopped finishing work: nothing is waited for any more
  std::atomic<uint64_t> alloc_failures_{0};
};

}  // namespace mw12::render

#endif  // __SWITCH__
