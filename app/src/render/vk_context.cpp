// MW12 renderer: Vulkan context (see vk_context.h).

#include "vk_context.h"

#include <cstring>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/provider.h>

REXCVAR_DEFINE_INT32(mw12_gpu_slow_ms, 0, "MW12",
                     "MW12 renderer: a command buffer that keeps the GPU busy longer than this has its longest spans "
                     "between pass ends and resolves logged ([gpu-slow]); 0 = no breadcrumbs");
REXCVAR_DEFINE_BOOL(mw12_gpu_pass_profile, false, "MW12",
                    "MW12 renderer: GPU time of every pass and resolve (breadcrumb spans) summed by kind (targets, "
                    "size, first pixel shaders), the top 15 logged every 250 frames ([gpu-passes])");
REXCVAR_DEFINE_BOOL(mw12_async_submit, true, "MW12",
                    "MW12 renderer: queue submissions on a thread of their own (the record thread does not wait for "
                    "the queue lock or the kickoff)");

namespace mw12::render {

bool VkContext::Initialize(rex::ui::vulkan::VulkanProvider* provider) {
  vulkan_device_ = provider->vulkan_device();
  fn_ = &vulkan_device_->functions();
  device_ = vulkan_device_->device();
  queue_family_ = vulkan_device_->queue_family_graphics_compute();
  allocator_ = rex::ui::vulkan::CreateVmaAllocator(vulkan_device_, false);
  if (!allocator_) {
    REXLOG_ERROR("[mw12r] cannot create the memory allocator");
    return false;
  }
  for (Frame& frame : frames_) {
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue_family_;
    if (fn().vkCreateCommandPool(device_, &pool_info, nullptr, &frame.pool) != VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo allocate_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate_info.commandPool = frame.pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if (fn().vkAllocateCommandBuffers(device_, &allocate_info, &frame.command_buffer) != VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (fn().vkCreateFence(device_, &fence_info, nullptr, &frame.fence) != VK_SUCCESS) {
      return false;
    }
    frame.arena.emplace_back();
    if (!CreateArenaBlock(frame.arena.back(), false, kUploadBlockSize)) {
      return false;
    }
  }
  cmd_update_buffer_ = reinterpret_cast<PFN_vkCmdUpdateBuffer>(
      vulkan_device_->vulkan_instance()->functions().vkGetDeviceProcAddr(device_, "vkCmdUpdateBuffer"));
  if (!cmd_update_buffer_ || !CreateArenaBlock(completion_, true, 256)) {
    completion_ = ArenaBlock();
  } else {
    std::memset(completion_.data, 0, 4);
    vmaFlushAllocation(allocator_, completion_.allocation, 0, 4);
#if defined(__SWITCH__)
    counter_for_fences_ = true;
#else
    const char* force = std::getenv("MW12_COUNTER_FENCES");
    counter_for_fences_ = force && *force == '1';
#endif
  }
  // GPU time of every command buffer: a timestamp at its start and one at its end.
  VkPhysicalDeviceProperties properties{};
  vulkan_device_->vulkan_instance()->functions().vkGetPhysicalDeviceProperties(vulkan_device_->physical_device(),
                                                                               &properties);
  timestamp_period_ns_ = double(properties.limits.timestampPeriod);
#if defined(__SWITCH__)
  // NVK reports 1 ns, but the Tegra X1 GPU timer runs at 384/625 of that (yuzu's GPU ticks): every GPU time read
  // on the console was 1.63x short (a 72.6 ms frame showed as 44.6, its period was 74).
  timestamp_period_ns_ *= 625.0 / 384.0;
#endif
  VkQueryPoolCreateInfo query_info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  query_info.queryCount = 2 * kFrames;
  if (fn().vkCreateQueryPool(device_, &query_info, nullptr, &timestamps_) != VK_SUCCESS) {
    timestamps_ = VK_NULL_HANDLE;
  }
  if (timestamps_ && (REXCVAR_GET(mw12_gpu_slow_ms) > 0 || REXCVAR_GET(mw12_gpu_pass_profile))) {
    query_info.queryCount = kCrumbs * kFrames;
    if (fn().vkCreateQueryPool(device_, &query_info, nullptr, &crumbs_) != VK_SUCCESS) {
      crumbs_ = VK_NULL_HANDLE;
    }
    for (Frame& frame : frames_) {
      frame.crumb_labels.resize(kCrumbs);
    }
  }
  if (REXCVAR_GET(mw12_async_submit)) {
    submit_stop_ = false;
    submit_event_ = rex::thread::Event::CreateAutoResetEvent(false);
    submit_thread_ = std::thread([this]() { SubmitLoop(); });
  }
  REXLOG_INFO("[mw12r] queue submissions on {}; the GPU-written counter {} fence queries",
              submit_thread_.joinable() ? "a thread of their own" : "the record thread",
              counter_for_fences_ ? "replaces" : "does not replace");
  return true;
}

void VkContext::SubmitLoop() {
  for (;;) {
    const uint32_t head = submit_head_.load(std::memory_order_relaxed);
    if (head == submit_tail_.load(std::memory_order_seq_cst)) {
      // Flag up, then look again: a push after the flag sets the event (auto-reset: a Set before the Wait is kept).
      submit_sleeping_.store(true, std::memory_order_seq_cst);
      if (head == submit_tail_.load(std::memory_order_seq_cst) && !submit_stop_.load(std::memory_order_seq_cst)) {
        rex::thread::Wait(submit_event_.get(), false);
      }
      submit_sleeping_.store(false, std::memory_order_seq_cst);
      if (head == submit_tail_.load(std::memory_order_seq_cst) && submit_stop_.load(std::memory_order_seq_cst)) {
        return;  // stopping, nothing left
      }
      continue;
    }
    QueuedSubmit item = std::move(submit_ring_[head % kSubmitRing]);
    submit_ring_[head % kSubmitRing] = QueuedSubmit{};
    submit_busy_.store(true, std::memory_order_seq_cst);
    submit_head_.store(head + 1, std::memory_order_seq_cst);
    if (item.job) {
      submit_job_start_ns_.store(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count()),
                                 std::memory_order_relaxed);
      item.job();
      submit_job_start_ns_.store(0, std::memory_order_relaxed);
    } else {
      VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      submit.commandBufferCount = 1;
      submit.pCommandBuffers = &item.command_buffer;
      QueueSubmit(submit, item.fence);
      queued_frames_.fetch_add(1, std::memory_order_release);
    }
    submit_busy_.store(false, std::memory_order_seq_cst);
    if (submit_head_.load(std::memory_order_relaxed) == submit_tail_.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lock(submit_mutex_);
      submit_done_cv_.notify_all();
    }
  }
}

void VkContext::PushSubmit(QueuedSubmit item) {
  const uint32_t tail = submit_tail_.load(std::memory_order_relaxed);
  while (tail - submit_head_.load(std::memory_order_acquire) >= kSubmitRing) {
    std::this_thread::yield();  // never seen: frame slots bound the submissions in flight
  }
  submit_ring_[tail % kSubmitRing] = std::move(item);
  submit_tail_.store(tail + 1, std::memory_order_seq_cst);
  if (submit_sleeping_.load(std::memory_order_seq_cst)) {
    submit_event_->Set();
  }
}

void VkContext::RunOnSubmitThread(std::function<void()> fn) {
  if (!submit_thread_.joinable()) {
    fn();
    return;
  }
  PushSubmit({VK_NULL_HANDLE, VK_NULL_HANDLE, std::move(fn)});
}

void VkContext::SubmitExternal(VkCommandBuffer command_buffer, VkFence fence) {
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &command_buffer;
  QueueSubmit(submit, fence, "renderer: swap blit (presenter refresh)");
}

void VkContext::DrainSubmits() {
  if (!submit_thread_.joinable()) {
    return;
  }
  const auto drained = [this]() {
    return submit_head_.load(std::memory_order_seq_cst) == submit_tail_.load(std::memory_order_seq_cst) &&
           !submit_busy_.load(std::memory_order_seq_cst);
  };
  if (drained()) {
    return;
  }
  std::unique_lock<std::mutex> lock(submit_mutex_);
  submit_done_cv_.wait(lock, drained);
}

void VkContext::QueueSubmit(const VkSubmitInfo& submit, VkFence fence, const char* who) {
  // The queue's lock is shared with the presenter, which holds it through vkQueuePresentKHR (a compositor IPC that
  // can block): the time waited for it is counted for the long-frame report.
  const auto lock_start = std::chrono::steady_clock::now();
  auto queue = vulkan_device_->AcquireQueue(queue_family_, 0, who);
  queue_lock_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - lock_start).count()),
                           std::memory_order_relaxed);
  if (fn().vkQueueSubmit(queue.queue(), 1, &submit, fence) != VK_SUCCESS) {
    REXLOG_ERROR("[mw12r] queue submission failed");
  }
}

bool VkContext::HaltForExit(uint64_t timeout_ns) {
  if (!device_) {
    return true;
  }
  // Taken for good (the process is about to end), but waited for at most half a second: a present blocked in the
  // compositor could hold it, and the exit must not hang on it (then it goes on without, as before).
  auto& queue = *vulkan_device_->queue_families()[queue_family_].queues[0];
  const auto start = std::chrono::steady_clock::now();
  bool held = false;
  while (!(held = queue.mutex.try_lock()) &&
         std::chrono::steady_clock::now() - start < std::chrono::milliseconds(500)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  (void)held;
  const uint64_t queued = queued_frames();
  while (CompletedFrame() < queued) {
    if (uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                     .count()) > timeout_ns) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

void VkContext::Shutdown() {
  if (!device_) {
    return;
  }
  if (submit_thread_.joinable()) {
    submit_stop_.store(true, std::memory_order_seq_cst);
    submit_event_->Set();
    submit_thread_.join();
  }
  WaitIdle();
  if (completion_.buffer) {
    vmaDestroyBuffer(allocator_, completion_.buffer, completion_.allocation);
    completion_ = ArenaBlock();
  }
  for (Frame& frame : frames_) {
    for (auto& fn_destroy : frame.destroy) {
      fn_destroy();
    }
    frame.destroy.clear();
    for (ArenaBlock& block : frame.arena) {
      vmaDestroyBuffer(allocator_, block.buffer, block.allocation);
    }
    frame.arena.clear();
    for (ArenaBlock& block : frame.readback) {
      vmaDestroyBuffer(allocator_, block.buffer, block.allocation);
    }
    frame.readback.clear();
    for (RetiredReadback& retired : retired_readback_) {
      for (ArenaBlock& block : retired.blocks) {
        vmaDestroyBuffer(allocator_, block.buffer, block.allocation);
      }
    }
    retired_readback_.clear();
    for (ArenaBlock& block : readback_pool_) {
      vmaDestroyBuffer(allocator_, block.buffer, block.allocation);
    }
    readback_pool_.clear();
    if (frame.fence) {
      fn().vkDestroyFence(device_, frame.fence, nullptr);
    }
    if (frame.pool) {
      fn().vkDestroyCommandPool(device_, frame.pool, nullptr);
    }
    frame = Frame();
  }
  if (timestamps_) {
    fn().vkDestroyQueryPool(device_, timestamps_, nullptr);
    timestamps_ = VK_NULL_HANDLE;
  }
  if (crumbs_) {
    fn().vkDestroyQueryPool(device_, crumbs_, nullptr);
    crumbs_ = VK_NULL_HANDLE;
  }
  if (allocator_) {
    vmaDestroyAllocator(allocator_);
    allocator_ = VK_NULL_HANDLE;
  }
  device_ = VK_NULL_HANDLE;
}

bool VkContext::CreateArenaBlock(ArenaBlock& block, bool readback, VkDeviceSize size) {
  VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  buffer_info.size = size;
  block.size = size;
  buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo allocation_info{};
  allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  // Readback blocks are read by the CPU: cached memory (random access) instead of write-combined.
  allocation_info.flags = (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                    : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(allocator_, &buffer_info, &allocation_info, &block.buffer, &block.allocation,
                      &info) != VK_SUCCESS) {
    REXLOG_ERROR("[mw12r] cannot create an upload arena block");
    return false;
  }
  block.data = static_cast<uint8_t*>(info.pMappedData);
  return block.data != nullptr;
}

VkCommandBuffer VkContext::BeginFrame() {
  slot_ = uint32_t(submitted_ % kFrames);
  Frame& frame = frames_[slot_];
  WaitFrame(frame);
  completed_ = std::max(completed_, frame.number);
  NoteCompleted();
  if (frame.timed) {
    uint64_t ticks[2] = {};
    if (fn().vkGetQueryPoolResults(device_, timestamps_, slot_ * 2, 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
        ticks[1] > ticks[0]) {
      gpu_busy_ns_ += uint64_t(double(ticks[1] - ticks[0]) * timestamp_period_ns_);
      if (crumbs_ && frame.crumb_count && REXCVAR_GET(mw12_gpu_slow_ms) > 0 &&
          double(ticks[1] - ticks[0]) * timestamp_period_ns_ > double(REXCVAR_GET(mw12_gpu_slow_ms)) * 1e6) {
        ReportSlow(frame, slot_, ticks);
      }
      if (crumbs_ && frame.crumb_count && REXCVAR_GET(mw12_gpu_pass_profile)) {
        ProfilePasses(frame, slot_, ticks);
      }
      // The GPU's time between this command buffer and the one before (submission order = slot order): after a
      // frame's last one it holds the presenter's work and waits.
      if (prev_end_ticks_ && ticks[0] > prev_end_ticks_) {
        const uint64_t gap = uint64_t(double(ticks[0] - prev_end_ticks_) * timestamp_period_ns_);
        (prev_frame_end_ ? gpu_frame_gap_ns_ : gpu_inner_gap_ns_) += gap;
      }
      prev_end_ticks_ = ticks[1];
    } else {
      prev_end_ticks_ = 0;
    }
    prev_frame_end_ = frame.frame_end;
    frame.timed = false;
  }
  frame.crumb_count = 0;
  frame.frame_end = false;
  for (auto& fn_destroy : frame.destroy) {
    fn_destroy();
  }
  frame.destroy.clear();
  frame.arena_block = 0;
  frame.arena_offset = 0;
  frame.readback_block = 0;
  frame.readback_offset = 0;
  fn().vkResetCommandPool(device_, frame.pool, 0);
  VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  fn().vkBeginCommandBuffer(frame.command_buffer, &begin_info);
  if (timestamps_) {
    fn().vkCmdResetQueryPool(frame.command_buffer, timestamps_, slot_ * 2, 2);
    fn().vkCmdWriteTimestamp(frame.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps_, slot_ * 2);
  }
  if (crumbs_) {
    fn().vkCmdResetQueryPool(frame.command_buffer, crumbs_, slot_ * kCrumbs, kCrumbs);
  }
  recording_ = true;
  return frame.command_buffer;
}

void VkContext::SubmitFrame(VkSemaphore wait, VkSemaphore signal, bool now) {
  if (!recording_) {
    return;
  }
  Frame& frame = frames_[slot_];
  // The end timestamp before the completion number: a slot whose number the CPU has seen has its timestamps.
  if (timestamps_) {
    fn().vkCmdWriteTimestamp(frame.command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps_,
                             slot_ * 2 + 1);
    frame.timed = true;
  }
  // Readbacks: everything written so far becomes visible to the CPU once the fence signals, or once the CPU sees
  // this submission's number, written after it.
  VkMemoryBarrier host_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  host_barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  host_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  fn().vkCmdPipelineBarrier(frame.command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &host_barrier, 0,
                            nullptr, 0, nullptr);
  if (completion_.buffer) {
    const uint32_t number = uint32_t(submitted_ + 1);
    cmd_update_buffer_(frame.command_buffer, completion_.buffer, 0, 4, &number);  // inline (I2M), no shader
    VkMemoryBarrier counter_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    counter_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    counter_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    fn().vkCmdPipelineBarrier(frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                              1, &counter_barrier, 0, nullptr, 0, nullptr);
  }
  fn().vkEndCommandBuffer(frame.command_buffer);
  fn().vkResetFences(device_, 1, &frame.fence);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  if (wait) {
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &wait;
    submit.pWaitDstStageMask = &wait_stage;
  }
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &frame.command_buffer;
  if (signal) {
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &signal;
  }
  {
    // Its tag, before the GPU can finish it.
    TagSlot& slot = tags_[(submitted_ + 1) % kTagSlots];
    slot.number.store(0, std::memory_order_relaxed);
    slot.tag.store(tag_, std::memory_order_relaxed);
    slot.number.store(submitted_ + 1, std::memory_order_release);
    submitted_shared_.store(submitted_ + 1, std::memory_order_release);
  }
  if (submit_thread_.joinable() && !wait && !signal && !now) {
    // In order behind the earlier ones; a wait for its fence before the thread submits it waits for the submission.
    PushSubmit({frame.command_buffer, frame.fence, {}});
  } else {
    DrainSubmits();
    QueueSubmit(submit, frame.fence);
    queued_frames_.fetch_add(1, std::memory_order_release);
  }
  frame.number = ++submitted_;
  recording_ = false;
}

uint64_t VkContext::CompletedTag() const {
  const uint64_t submitted = submitted_shared_.load(std::memory_order_acquire);
  uint64_t done = completed_shared_.load(std::memory_order_acquire);
  if (completion_.data) {
    vmaInvalidateAllocation(allocator_, completion_.allocation, 0, 4);
    const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(completion_.data);
    const uint64_t counted = submitted - uint32_t(uint32_t(submitted) - value);
    if (counted <= submitted) {
      done = std::max(done, counted);
    }
  }
  if (!done) {
    return 0;
  }
  const TagSlot& slot = tags_[done % kTagSlots];
  if (slot.number.load(std::memory_order_acquire) != done) {
    return 0;  // being reused (64 submissions later): nothing to say
  }
  const uint64_t tag = slot.tag.load(std::memory_order_acquire);
  return slot.number.load(std::memory_order_acquire) == done ? tag : 0;
}

uint64_t VkContext::CompletedFrame() {
  if (stall_logged_ns_ && completed_ >= submitted_) {
    StallCheck(0);  // a logged stall that ended: its length
  }
  if (completion_.data && completed_ < submitted_) {
    vmaInvalidateAllocation(allocator_, completion_.allocation, 0, 4);
    const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(completion_.data);
    // 32 bits of the number: the submissions in flight are well within 2^31 of the last one.
    const uint64_t done = submitted_ - uint32_t(uint32_t(submitted_) - value);
    if (done > completed_ && done <= submitted_) {
      completed_ = done;
      NoteCompleted();
    }
    StallCheck(value);
    return completed_;
  }
  // In submission order, up to the first not done (one fence query is an ioctl on the console; there were 16).
  while (completed_ < submitted_) {
    const uint64_t next = completed_ + 1;
    Frame& frame = frames_[(next - 1) % kFrames];
    if (frame.number == next && fn().vkGetFenceStatus(device_, frame.fence) != VK_SUCCESS) {
      break;
    }
    completed_ = next;  // done (or its slot reused since, which waited for it)
  }
  NoteCompleted();
  return completed_;
}

// The GPU stalls of the console (1-7 s with nothing finishing, 2026-10-27): which of three it is. The submit thread
// behind (queued < submitted: a presenter job or starvation holds the command buffers), the counter stale while
// the fence of the next submission has signalled (bookkeeping), or the GPU really not finishing it.
void VkContext::StallCheck(uint32_t counter_value) {
  const uint64_t now = uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
  if (completed_ >= submitted_ || completed_ != stall_completed_ || !stall_since_ns_) {
    if (stall_logged_ns_ && completed_ != stall_completed_) {
      REXLOG_WARN("[mw12r] stall over: submission {} finished after {:.0f} ms", stall_completed_ + 1,
                  double(now - stall_since_ns_) / 1e6);
    }
    stall_completed_ = completed_;
    stall_since_ns_ = now;
    stall_logged_ns_ = 0;
    return;
  }
  if (now - stall_since_ns_ < 300'000'000ull || now - stall_logged_ns_ < 1'000'000'000ull) {
    return;
  }
  stall_logged_ns_ = now;
  const uint64_t next = completed_ + 1;
  const Frame& frame = frames_[(next - 1) % kFrames];
  const VkResult fence = frame.number == next ? fn().vkGetFenceStatus(device_, frame.fence) : VK_ERROR_UNKNOWN;
  const uint64_t job_start = submit_job_start_ns_.load(std::memory_order_relaxed);
  REXLOG_WARN("[mw12r] stall {:.0f} ms: finished {} (counter {}), handed to the submit thread {}, in the queue {} | "
              "submit thread: {} pending, {}{} | fence of {}: {}",
              double(now - stall_since_ns_) / 1e6, completed_, counter_value, submitted_,
              queued_frames_.load(std::memory_order_acquire),
              submit_tail_.load(std::memory_order_relaxed) - submit_head_.load(std::memory_order_relaxed),
              submit_busy_.load(std::memory_order_relaxed) ? "busy" : "idle",
              job_start ? fmt::format(", in a job for {:.0f} ms", double(now - job_start) / 1e6) : std::string(),
              next,
              frame.number != next ? "slot reused" : fence == VK_SUCCESS ? "SIGNALLED" : fence == VK_NOT_READY
                                                                                               ? "not ready"
                                                                                               : "error");
}

void VkContext::Crumb(std::string_view label) {
  if (!crumbs_ || !recording_) {
    return;
  }
  Frame& frame = frames_[slot_];
  if (frame.crumb_count >= kCrumbs) {
    return;
  }
  fn().vkCmdWriteTimestamp(frame.command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, crumbs_,
                           slot_ * kCrumbs + frame.crumb_count);
  auto& text = frame.crumb_labels[frame.crumb_count++];
  const size_t n = std::min(label.size(), text.size() - 1);
  std::memcpy(text.data(), label.data(), n);
  text[n] = 0;
}

// mw12_gpu_pass_profile: each span between breadcrumbs (the work up to a pass end or a resolve) added to its
// label's total; a frame is counted at each swap's frame boundary (frame.frame_end).
void VkContext::ProfilePasses(const Frame& frame, uint32_t slot, const uint64_t ticks[2]) {
  std::vector<uint64_t> crumbs(frame.crumb_count);
  if (fn().vkGetQueryPoolResults(device_, crumbs_, slot * kCrumbs, frame.crumb_count,
                                 crumbs.size() * sizeof(uint64_t), crumbs.data(), sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
    return;
  }
  uint64_t previous = ticks[0];
  for (uint32_t i = 0; i < frame.crumb_count; ++i) {
    const uint64_t t = std::max(crumbs[i], previous);
    std::string_view key(frame.crumb_labels[i].data());
    if (const size_t bar = key.find(" | "); bar != std::string_view::npos) key = key.substr(0, bar);
    PassTotal& total = pass_totals_[std::string(key)];
    total.ns += double(t - previous) * timestamp_period_ns_;
    ++total.count;
    previous = t;
  }
  if (!frame.frame_end || ++pass_profile_frames_ < 250) {
    return;
  }
  std::vector<std::pair<double, const std::string*>> order;
  double all = 0;
  for (const auto& [key, total] : pass_totals_) {
    order.push_back({total.ns, &key});
    all += total.ns;
  }
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  const double frames = double(pass_profile_frames_);
  REXLOG_INFO("[gpu-passes] {:.2f} ms a frame between breadcrumbs over {} frames; the most expensive kinds:",
              all / 1e6 / frames, pass_profile_frames_);
  for (size_t i = 0; i < order.size() && i < 15; ++i) {
    const PassTotal& total = pass_totals_[*order[i].second];
    REXLOG_INFO("[gpu-passes] {:5.2f} ms ({:4.1f} a frame) {}", order[i].first / 1e6 / frames,
                double(total.count) / frames, *order[i].second);
  }
  // The same summed by targets and size (all the G-buffer passes, all the shadow passes, ...), resolves by
  // destination format, and the passes that drew with the renderer's own shaders (ids 0x8000...).
  std::unordered_map<std::string, PassTotal> groups;
  double own = 0;
  for (const auto& [key, total] : pass_totals_) {
    std::string group = key.substr(0, key.find(" ps "));
    if (group.rfind("resolve", 0) == 0) {
      group = group.substr(0, group.find(" dest "));  // by outcome (swap / why it copied) and copy format
    }
    PassTotal& g = groups[group];
    g.ns += total.ns;
    g.count += total.count;
    if (key.find(" ps 8000") != std::string::npos) own += total.ns;
  }
  std::vector<std::pair<double, std::string>> group_order;
  for (const auto& [group, total] : groups) group_order.push_back({total.ns, group});
  std::sort(group_order.begin(), group_order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  REXLOG_INFO("[gpu-passes] by targets and size (passes with the renderer's own shaders: {:.2f} ms a frame):",
              own / 1e6 / frames);
  for (size_t i = 0; i < group_order.size() && i < 20; ++i) {
    REXLOG_INFO("[gpu-passes] {:5.2f} ms ({:5.1f} a frame) {}", group_order[i].first / 1e6 / frames,
                double(groups[group_order[i].second].count) / frames, group_order[i].second);
  }
  pass_totals_.clear();
  pass_profile_frames_ = 0;
}

// A command buffer that kept the GPU busy too long (the multi-second hitches seen on the console): its longest
// spans between breadcrumbs, read now that its slot comes round again (complete, no wait).
void VkContext::ReportSlow(const Frame& frame, uint32_t slot, const uint64_t ticks[2]) {
  if (slow_lines_ >= 200) {
    return;
  }
  std::vector<uint64_t> crumbs(frame.crumb_count);
  if (fn().vkGetQueryPoolResults(device_, crumbs_, slot * kCrumbs, frame.crumb_count,
                                 crumbs.size() * sizeof(uint64_t), crumbs.data(), sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
    return;
  }
  struct Span {
    double ms;
    int index;  // -1: after the last breadcrumb
  };
  std::vector<Span> spans;
  uint64_t previous = ticks[0];
  for (uint32_t i = 0; i < frame.crumb_count; ++i) {
    const uint64_t t = std::max(crumbs[i], previous);
    spans.push_back({double(t - previous) * timestamp_period_ns_ / 1e6, int(i)});
    previous = t;
  }
  spans.push_back({double(ticks[1] > previous ? ticks[1] - previous : 0) * timestamp_period_ns_ / 1e6, -1});
  std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.ms > b.ms; });
  std::string text;
  for (size_t i = 0; i < spans.size() && i < 5; ++i) {
    text += fmt::format(" | {:.1f} ms #{} {}", spans[i].ms, spans[i].index,
                        spans[i].index < 0 ? "after the last breadcrumb"
                                           : frame.crumb_labels[size_t(spans[i].index)].data());
  }
  ++slow_lines_;
  REXLOG_WARN("[gpu-slow] submission {}: {:.1f} ms on the GPU, {} breadcrumbs; longest{}", frame.number,
              double(ticks[1] - ticks[0]) * timestamp_period_ns_ / 1e6, frame.crumb_count, text);
}

bool VkContext::WaitSubmission(uint64_t submission, uint64_t timeout_ns) {
  if (submission <= completed_ || submission > submitted_) {
    return true;
  }
  if (counter_for_fences_ && CompletedFrame() >= submission) {
    return true;
  }
  Frame& frame = frames_[(submission - 1) % kFrames];
  if (frame.number != submission) {
    return true;
  }
  const auto start = std::chrono::steady_clock::now();
  MarkBlocking();
  const VkResult result = fn().vkWaitForFences(device_, 1, &frame.fence, VK_TRUE, timeout_ns);
  gpu_wait_ns_ += uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
  if (result == VK_SUCCESS) {
    completed_ = std::max(completed_, submission);  // one queue: those before are done too
    NoteCompleted();
  }
  return result == VK_SUCCESS;
}

void VkContext::WaitFence(VkFence fence) {
  // With the counter in use the caller has just seen the GPU behind: wait at once (one ioctl, not two).
  if (!counter_for_fences_ && fn().vkGetFenceStatus(device_, fence) == VK_SUCCESS) {
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  MarkBlocking();
  fn().vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
  gpu_wait_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

void VkContext::WaitFrame(const Frame& frame) {
  if (counter_for_fences_ && frame.number && CompletedFrame() >= frame.number) {
    return;
  }
  WaitFence(frame.fence);
}

void VkContext::WaitIdle() {
  for (Frame& frame : frames_) {
    if (frame.fence) {
      WaitFrame(frame);
    }
  }
  completed_ = submitted_;
  NoteCompleted();
}

bool VkContext::Allocate(VkDeviceSize size, VkDeviceSize alignment, Upload& out) {
  if (size > kArenaBlockSize) {
    return false;
  }
  Frame& frame = frames_[slot_];
  VkDeviceSize offset = (frame.arena_offset + alignment - 1) & ~(alignment - 1);
  // The first block from the current one with room; a new one past the last.
  while (frame.arena_block < frame.arena.size() && offset + size > frame.arena[frame.arena_block].size) {
    ++frame.arena_block;
    offset = 0;
  }
  if (frame.arena_block >= frame.arena.size()) {
    frame.arena.emplace_back();
    if (!CreateArenaBlock(frame.arena.back(), false, std::max(kUploadBlockSize, size))) {
      frame.arena.pop_back();
      frame.arena_block = frame.arena.empty() ? 0 : frame.arena.size() - 1;
      return false;
    }
    frame.arena_block = frame.arena.size() - 1;
    offset = 0;
    REXLOG_INFO("[mw12r] upload arena of frame slot {}: {} blocks", slot_, frame.arena.size());
  }
  ArenaBlock& block = frame.arena[frame.arena_block];
  out.buffer = block.buffer;
  out.offset = offset;
  out.data = block.data + offset;
  out.allocation = block.allocation;
  frame.arena_offset = offset + size;
  return true;
}

bool VkContext::AllocateReadback(VkDeviceSize size, VkDeviceSize alignment, Upload& out) {
  if (size > kArenaBlockSize) {
    return false;
  }
  Frame& frame = frames_[slot_];
  VkDeviceSize offset = (frame.readback_offset + alignment - 1) & ~(alignment - 1);
  // The first block from the current one with room; a new one (at least kReadbackBlockSize) past the last.
  while (frame.readback_block < frame.readback.size() &&
         offset + size > frame.readback[frame.readback_block].size) {
    ++frame.readback_block;
    offset = 0;
  }
  if (frame.readback_block >= frame.readback.size()) {
    // A pooled block first (creating one is a buffer, memory and mapping: driver calls on the console).
    for (size_t i = 0; i < readback_pool_.size(); ++i) {
      if (readback_pool_[i].size >= size) {
        frame.readback.push_back(readback_pool_[i]);
        readback_pool_.erase(readback_pool_.begin() + ptrdiff_t(i));
        frame.readback_block = frame.readback.size() - 1;
        ArenaBlock& pooled = frame.readback[frame.readback_block];
        out.buffer = pooled.buffer;
        out.offset = 0;
        out.data = pooled.data;
        out.allocation = pooled.allocation;
        frame.readback_offset = size;
        return true;
      }
    }
    frame.readback.emplace_back();
    if (!CreateArenaBlock(frame.readback.back(), true, std::max(kReadbackBlockSize, size))) {
      frame.readback.pop_back();
      frame.readback_block = frame.readback.empty() ? 0 : frame.readback.size() - 1;
      return false;
    }
    frame.readback_block = frame.readback.size() - 1;
    offset = 0;
  }
  ArenaBlock& block = frame.readback[frame.readback_block];
  out.buffer = block.buffer;
  out.offset = offset;
  out.data = block.data + offset;
  out.allocation = block.allocation;
  frame.readback_offset = offset + size;
  return true;
}

void VkContext::RetireNextSlotReadback() {
  Frame& frame = frames_[uint32_t(submitted_ % kFrames)];
  if (frame.readback.empty()) {
    return;
  }
  retired_readback_.push_back({frame.number, std::move(frame.readback)});
  frame.readback.clear();
  frame.readback_block = 0;
  frame.readback_offset = 0;
}

void VkContext::ReclaimReadback(const std::function<bool(uint64_t)>& done) {
  for (size_t i = 0; i < retired_readback_.size();) {
    if (done(retired_readback_[i].submission)) {
      for (ArenaBlock& block : retired_readback_[i].blocks) {
        readback_pool_.push_back(block);
      }
      retired_readback_.erase(retired_readback_.begin() + ptrdiff_t(i));
    } else {
      ++i;
    }
  }
}

bool VkContext::CreatePersistentBuffer(VkDeviceSize size, Upload& out) {
  ArenaBlock block;
  if (!CreateArenaBlock(block, false, size)) {
    return false;
  }
  out.buffer = block.buffer;
  out.offset = 0;
  out.data = block.data;
  out.allocation = block.allocation;
  return true;
}

void VkContext::DestroyPersistentBuffer(Upload& buffer) {
  if (buffer.buffer) {
    vmaDestroyBuffer(allocator_, buffer.buffer, buffer.allocation);
  }
  buffer = Upload();
}

void VkContext::WaitNextSlot() {
  Frame& frame = frames_[uint32_t(submitted_ % kFrames)];
  if (frame.number) {
    WaitFrame(frame);
    completed_ = std::max(completed_, frame.number);
    NoteCompleted();
  }
}

void VkContext::ReleaseAll() {
  WaitIdle();
  for (Frame& frame : frames_) {
    for (auto& fn_destroy : frame.destroy) {
      fn_destroy();
    }
    frame.destroy.clear();
  }
}

void VkContext::DestroyLater(std::function<void()> fn_destroy) {
  // The current frame slot's list runs when that slot is reused, i.e. after its fence.
  frames_[recording_ ? slot_ : uint32_t((submitted_ + kFrames - 1) % kFrames)].destroy.push_back(
      std::move(fn_destroy));
}

bool VkContext::CreateImage(const VkImageCreateInfo& info, VkImage& image, VmaAllocation& allocation) {
  VmaAllocationCreateInfo allocation_info{};
  allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  return vmaCreateImage(allocator_, &info, &allocation_info, &image, &allocation, nullptr) == VK_SUCCESS;
}

void VkContext::DestroyImageLater(VkImage image, VmaAllocation allocation) {
  VmaAllocator allocator = allocator_;
  DestroyLater([allocator, image, allocation]() { vmaDestroyImage(allocator, image, allocation); });
}

}  // namespace mw12::render
