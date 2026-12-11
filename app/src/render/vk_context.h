// MW12 renderer: Vulkan context - the SDK's device, a ring of frames (command buffer, fence, upload
// arena) and deferred destruction.
//
// The upload arena is host-visible memory the GPU reads directly: vertex and index data, shader
// constants and texture staging go there, valid until the frame's fence signals. Nothing is copied
// into device-local buffers.

#pragma once

#include <atomic>
#include <string_view>
#include <array>
#include <string>
#include <unordered_map>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <rex/thread.h>
#include <rex/ui/vulkan/mem_alloc.h>

namespace rex::ui::vulkan {
class VulkanProvider;
}

namespace mw12::render {

// The record thread's "running since" stamp (Renderer::RecordWatchdog): the GPU waits below mark it as blocked.
// Set only on that thread; nullptr elsewhere.
inline thread_local std::atomic<uint64_t>* t_running_since = nullptr;
inline void MarkBlocking() {
  if (t_running_since) {
    t_running_since->store(0, std::memory_order_relaxed);
  }
}

class VkContext {
 public:
  // Command buffers in flight: the GPU is fed every few hundred draws (about 20 submissions a frame) and the ring
  // runs up to a frame ahead of it.
  static constexpr uint32_t kFrames = 16;
  // The largest single upload (a texture with its mips).
  static constexpr VkDeviceSize kArenaBlockSize = 32 * 1024 * 1024;
  // Upload space per command buffer: blocks of this size, more when one fills up, one of its own for a larger
  // request.
  static constexpr VkDeviceSize kUploadBlockSize = 8 * 1024 * 1024;
  // Readback space per frame slot (resolves of up to 16384 texels, memory export): larger requests get a block of
  // their own size.
  static constexpr VkDeviceSize kReadbackBlockSize = 2 * 1024 * 1024;

  struct Upload {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    uint8_t* data = nullptr;
    VmaAllocation allocation = VK_NULL_HANDLE;  // of the whole block (flush / invalidate)
  };

  bool Initialize(rex::ui::vulkan::VulkanProvider* provider);
  void Shutdown();

  const rex::ui::vulkan::VulkanDevice* vulkan_device() const { return vulkan_device_; }
  const rex::ui::vulkan::VulkanDevice::Functions& fn() const { return *fn_; }
  VkDevice device() const { return device_; }
  VmaAllocator allocator() const { return allocator_; }
  uint32_t queue_family() const { return queue_family_; }

  // Starts recording the next frame: waits until the GPU is done with that slot's previous frame,
  // then releases what was waiting for it.
  VkCommandBuffer BeginFrame();
  VkCommandBuffer command_buffer() const { return frames_[slot_].command_buffer; }
  bool recording() const { return recording_; }
  // Ends and submits the frame being recorded (GPU writes made visible to the host when its fence
  // signals). Optional semaphores for the presenter.
  // Ends and submits the command buffer being recorded. The submission itself (vkQueueSubmit: the queue lock shared
  // with the presenter and a kickoff ioctl, ~0.5 ms on the console) runs on a thread of its own unless semaphores
  // are given or `now` is set (work the presenter submits right after must find it in the queue).
  void SubmitFrame(VkSemaphore wait = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE, bool now = false);
  // Waits until every submission handed to the submit thread is in the queue.
  void DrainSubmits();
  // Runs fn on the submit thread after the submissions handed to it before (inline without that thread). fn
  // submits its own command buffers with SubmitExternal (the swap's presenter refresh: the record thread does
  // not wait for the queue).
  void RunOnSubmitThread(std::function<void()> fn);
  void SubmitExternal(VkCommandBuffer command_buffer, VkFence fence);
  // A number the recording thread attaches to the work recorded so far (the renderer: the last packet of the ring
  // thread fully recorded); each submission carries the value it had when submitted.
  void SetTag(uint64_t tag) { tag_ = tag; }
  // From any thread: the tag of the last submission the GPU has finished (0: none yet).
  uint64_t CompletedTag() const;
  // Frames submitted so far; a frame number is complete once CompletedFrame() >= it.
  uint64_t submitted_frames() const { return submitted_; }
  // Frame command buffers handed to vkQueueSubmit so far (the submit thread lags submitted_frames()); any thread.
  // A GPU breadcrumb after the work recorded so far, named by `label` (copied; truncated to 119 characters).
  void Crumb(std::string_view label);
  bool crumbs_on() const { return crumbs_ != VK_NULL_HANDLE; }
  // DkContext's memory probes (VMA reports its own failures).
  static bool HasHeadroom(uint64_t) { return true; }
  uint64_t alloc_failures() const { return 0; }
  uint64_t queued_frames() const { return queued_frames_.load(std::memory_order_acquire); }
  uint64_t CompletedFrame();
  // Waits up to timeout_ns for one submission to complete; true when it has.
  bool WaitSubmission(uint64_t submission, uint64_t timeout_ns);
  void WaitIdle();
  // Before the process exits (Horizon): the queue is taken for good, so nothing else is submitted or presented, and
  // what was submitted is waited for (up to timeout_ns). Exiting with GPU work in flight left the compositor (vi)
  // with buffers whose fences never signal: vi aborted and the console shut down. True when the GPU finished.
  bool HaltForExit(uint64_t timeout_ns);
  // Time the calling thread spent blocked on GPU fences so far.
  uint64_t gpu_wait_ns() const { return gpu_wait_ns_; }
  // GPU execution time of the command buffers whose slot has been reused so far (timestamps).
  uint64_t gpu_busy_ns() const { return gpu_busy_ns_; }
  // GPU time between command buffers (timestamps): after a frame's last one (the presenter, its waits), and
  // inside frames.
  uint64_t gpu_frame_gap_ns() const { return gpu_frame_gap_ns_; }
  uint64_t gpu_inner_gap_ns() const { return gpu_inner_gap_ns_; }
  // The submission just made ends a guest frame.
  void MarkFrameEnd() {
    if (submitted_) frames_[(submitted_ - 1) % kFrames].frame_end = true;
  }
  double timestamp_period_ns() const { return timestamp_period_ns_; }

  // Upload space in the current frame's arena (host-visible, coherent).
  bool Allocate(VkDeviceSize size, VkDeviceSize alignment, Upload& out);
  // Space the GPU writes and the CPU reads after the frame's fence (host-cached).
  bool AllocateReadback(VkDeviceSize size, VkDeviceSize alignment, Upload& out);
  // Waits until the slot the next BeginFrame reuses is free (its frame complete).
  void WaitNextSlot();
  // The submission whose memory (uploads, readbacks) the next BeginFrame reuses (0: none yet).
  uint64_t NextSlotSubmission() const { return frames_[submitted_ % kFrames].number; }
  // Readback memory outliving its frame slot: the next slot's readback blocks are set aside under its
  // submission (their results not yet written to guest memory) and the slot takes others, so reusing the slot
  // does not wait for the readback thread. ReclaimReadback gives the set-aside blocks whose results are written
  // (done(submission)) back to a pool AllocateReadback takes from before creating a buffer.
  void RetireNextSlotReadback();
  void ReclaimReadback(const std::function<bool(uint64_t)>& done);
  // A buffer of its own (vertex and index data kept across frames): host-visible, written sequentially, mapped.
  bool CreatePersistentBuffer(VkDeviceSize size, Upload& out);
  // CPU writes to an upload visible to the GPU / GPU writes to a readback visible to the CPU (any thread).
  void FlushUpload(const Upload& upload, VkDeviceSize size) const {
    vmaFlushAllocation(allocator_, upload.allocation, upload.offset, size);
  }
  void InvalidateUpload(const Upload& upload, VkDeviceSize size) const {
    vmaInvalidateAllocation(allocator_, upload.allocation, upload.offset, size);
  }
  void DestroyPersistentBuffer(Upload& buffer);

  // Waits for the GPU and runs every pending DestroyLater function (shutdown).
  void ReleaseAll();
  // Runs fn once the GPU is done with everything submitted so far (or recorded in the current frame).
  void DestroyLater(std::function<void()> fn);

  // Images and buffers through VMA.
  bool CreateImage(const VkImageCreateInfo& info, VkImage& image, VmaAllocation& allocation);
  void DestroyImageLater(VkImage image, VmaAllocation allocation);

 private:
  struct ArenaBlock {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint8_t* data = nullptr;
    VkDeviceSize size = 0;
  };
  struct Frame {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint64_t number = 0;  // submitted_ value when it was submitted
    std::vector<ArenaBlock> arena;
    size_t arena_block = 0;
    VkDeviceSize arena_offset = 0;
    std::vector<ArenaBlock> readback;
    size_t readback_block = 0;
    VkDeviceSize readback_offset = 0;
    std::vector<std::function<void()>> destroy;
    bool timed = false;  // its command buffer wrote the two timestamps
    // GPU breadcrumbs (Crumb): timestamps at pass ends and resolves with what each closed.
    uint32_t crumb_count = 0;
    std::vector<std::array<char, 120>> crumb_labels;
    bool frame_end = false;  // the last submission of a guest frame (its swap)
  };

  bool CreateArenaBlock(ArenaBlock& block, bool readback = false, VkDeviceSize size = kArenaBlockSize);
  struct RetiredReadback {
    uint64_t submission;
    std::vector<ArenaBlock> blocks;
  };
  std::vector<RetiredReadback> retired_readback_;
  std::vector<ArenaBlock> readback_pool_;

  const rex::ui::vulkan::VulkanDevice* vulkan_device_ = nullptr;
  const rex::ui::vulkan::VulkanDevice::Functions* fn_ = nullptr;
  VkDevice device_ = VK_NULL_HANDLE;
  VmaAllocator allocator_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  Frame frames_[kFrames];
  uint64_t gpu_wait_ns_ = 0;
  // The number of the last submission the GPU finished, written by the GPU at the end of each command buffer
  // (host-cached memory): CompletedFrame reads it instead of asking each fence (an ioctl apiece on the console,
  // ~8% of the ring thread at stock clocks).
  ArenaBlock completion_;
  PFN_vkCmdUpdateBuffer cmd_update_buffer_ = nullptr;  // not in the SDK's function table
  VkQueryPool timestamps_ = VK_NULL_HANDLE;
  // Breadcrumbs: kCrumbs timestamps per frame slot; a command buffer that took the GPU longer than
  // mw12_gpu_slow_ms has its longest spans logged ([gpu-slow]) when its slot is reused.
  static constexpr uint32_t kCrumbs = 512;
  VkQueryPool crumbs_ = VK_NULL_HANDLE;
  uint32_t slow_lines_ = 0;
  void ReportSlow(const Frame& frame, uint32_t slot, const uint64_t ticks[2]);
  struct PassTotal {
    double ns = 0;
    uint64_t count = 0;
  };
  std::unordered_map<std::string, PassTotal> pass_totals_;
  uint32_t pass_profile_frames_ = 0;
  void ProfilePasses(const Frame& frame, uint32_t slot, const uint64_t ticks[2]);
  double timestamp_period_ns_ = 1.0;
  uint64_t gpu_busy_ns_ = 0;
  uint64_t gpu_frame_gap_ns_ = 0, gpu_inner_gap_ns_ = 0, prev_end_ticks_ = 0;
  bool prev_frame_end_ = false;
  void WaitFence(VkFence fence);
  // Waits for a frame slot's last submission: the GPU-written counter first, the fence only if it is behind.
  void WaitFrame(const Frame& frame);
  // The counter may stand in for a fence: on the console (mesa-switch) a fence is a syncpoint threshold kept on the
  // CPU, so resetting it before the GPU signals it is harmless and each query is an ioctl (~0.5 ms at stock clocks,
  // two per submission). Elsewhere a fence must not be reset while pending: MW12_COUNTER_FENCES=1 forces it on for
  // tests.
  bool counter_for_fences_ = false;
  // The submit thread (SubmitFrame): command buffers and fences in submission order.
  void SubmitLoop();
  void QueueSubmit(const VkSubmitInfo& submit, VkFence fence, const char* who = "renderer: vkQueueSubmit");
  struct QueuedSubmit {
    VkCommandBuffer command_buffer;
    VkFence fence;
    std::function<void()> job;  // RunOnSubmitThread instead of a submission
  };
  std::thread submit_thread_;
  // One producer (the record thread) and one consumer (the submit thread): a ring of atomics, no lock to put an
  // item in (the record thread waited ~7 % of its time for submit_mutex_ on the console, its holder preempted by
  // the game's threads). The mutex is only for the consumer's sleep and for DrainSubmits.
  static constexpr uint32_t kSubmitRing = 64;
  QueuedSubmit submit_ring_[kSubmitRing];
  std::atomic<uint32_t> submit_head_{0}, submit_tail_{0};  // consumer, producer
  std::atomic<bool> submit_sleeping_{false}, submit_busy_{false}, submit_stop_{false};
  std::atomic<uint64_t> queued_frames_{0};
  // Stall diagnostics (CompletedFrame): when the finished number stopped moving, and the submit thread's job start
  // (steady clock ns, 0 while it submits command buffers or sleeps).
  uint64_t stall_completed_ = 0, stall_since_ns_ = 0, stall_logged_ns_ = 0;
  std::atomic<uint64_t> submit_job_start_ns_{0};
  void StallCheck(uint32_t counter_value);
  // The consumer sleeps on an auto-reset event (lock-free Set on the Switch): waking it under submit_mutex_ still
  // cost the record thread ~5.6 % in nir16 (the submit thread preempted inside its short locked sections).
  std::unique_ptr<rex::thread::Event> submit_event_;
  std::mutex submit_mutex_;  // DrainSubmits only
  std::condition_variable submit_done_cv_;
  void PushSubmit(QueuedSubmit item);
  uint32_t slot_ = 0;
  bool recording_ = false;
  uint64_t submitted_ = 0;
  uint64_t completed_ = 0;
  // CompletedTag's view: the tags of the last submissions by number (a slot is checked against its number), the
  // number of submissions and the last completion this thread saw (when the GPU does not write the counter).
  static constexpr uint32_t kTagSlots = 64;
  struct TagSlot {
    std::atomic<uint64_t> number{0}, tag{0};
  };
  TagSlot tags_[kTagSlots];
  uint64_t tag_ = 0;
  std::atomic<uint64_t> submitted_shared_{0}, completed_shared_{0};
  std::atomic<uint64_t> queue_lock_ns_{0};  // waited for the queue's lock in SubmitFrame

 public:
  uint64_t queue_lock_ns() const { return queue_lock_ns_.load(std::memory_order_relaxed); }

 private:
  void NoteCompleted() { completed_shared_.store(completed_, std::memory_order_release); }
};

}  // namespace mw12::render
