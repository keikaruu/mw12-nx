// MW12 renderer: deko3d context (dk_context.h).
#if defined(__SWITCH__)

#include "dk_context.h"
#include "flight.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

extern "C" {
#include <switch/arm/cache.h>
}

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/system/frame_trace.h>

REXCVAR_DEFINE_BOOL(mw12_dk_zcull, true, "MW12",
                    "MW12 renderer, deko3d: hierarchical depth culling (ZCULL) on the queue (false: off, to measure "
                    "what it saves)");
REXCVAR_DEFINE_INT32(mw12_dk_image_heap_mb, 32, "MW12",
                     "MW12 renderer, deko3d: sampled images up to a quarter of this share memory blocks of this many "
                     "MB (0: a block per image; ~1100 of them crashed the game in town)");
REXCVAR_DEFINE_INT32(mw12_dk_compression, 1, "MW12",
                     "MW12 renderer, deko3d: hardware compression of render targets, created from then on (0: none, "
                     "1: colour targets, 2: colour and depth - its depth copies came out wrong: cutscenes flickered "
                     "every other frame). The GPU is bound by memory bandwidth (a full-screen "
                     "pass of four fetches ~1.4 ms)");


namespace mw12::render {

namespace {

uint64_t AlignUp(uint64_t value, uint64_t align) { return (value + align - 1) & ~(align - 1); }

uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

void DebugCallback(void*, const char* context, DkResult result, const char* message) {
  REXLOG_ERROR("[deko3d] {}: {} ({})", context ? context : "?", message ? message : "", int(result));
}

// The status block: the completion counter, then per frame slot two 16-byte counter reports (start, end).
constexpr uint32_t kCounterBytes = 64;

}  // namespace

bool DkContext::Initialize() {
  DkDeviceMaker device_maker;
  dkDeviceMakerDefaults(&device_maker);
  device_maker.cbDebug = DebugCallback;
  // The default upper-left origin, depth 0..1. The renderer's clip space is Vulkan's (y = -1 on image row 0): the
  // vertex shaders translated for deko3d negate y (xenos_nir.cpp). A lower-left origin flipped every render target.
  device_ = dkDeviceCreate(&device_maker);
  if (!device_) {
    return false;
  }
  DkQueueMaker queue_maker;
  dkQueueMakerDefaults(&queue_maker, device_);
  queue_maker.flags = DkQueueFlags_Graphics | DkQueueFlags_Compute |
                     (REXCVAR_GET(mw12_dk_zcull) ? DkQueueFlags_EnableZcull : DkQueueFlags_DisableZcull);
  queue_ = dkQueueCreate(&queue_maker);
  DkCmdBufMaker cmd_maker;
  dkCmdBufMakerDefaults(&cmd_maker, device_);
  cmd_maker.userData = this;
  cmd_maker.cbAddMem = AddCommandMemory;
  cmdbuf_ = dkCmdBufCreate(&cmd_maker);
  status_ = CreateMemBlock(kCounterBytes + kFrames * 32, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
  if (!queue_ || !cmdbuf_ || !status_) {
    return false;
  }
  auto* status = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(status_));
  std::memset(status, 0, kCounterBytes + kFrames * 32);
  counter_ = reinterpret_cast<volatile uint32_t*>(status);
  counter_gpu_ = dkMemBlockGetGpuAddr(status_);
  dkVariableInitialize(&counter_var_, status_, 0);
  frame_times_ = reinterpret_cast<const uint64_t*>(status + kCounterBytes);
  frame_times_gpu_ = counter_gpu_ + kCounterBytes;
  ProbeSubmissions();
  return true;
}

void DkContext::Shutdown() {
  if (!device_) {
    return;
  }
  ReleaseAll();
  for (Frame& frame : frames_) {
    for (std::vector<Block>* blocks : {&frame.commands, &frame.arena, &frame.readback}) {
      for (Block& block : *blocks) {
        DestroyMemBlock(block.block);
      }
      blocks->clear();
    }
  }
  for (RetiredReadback& retired : retired_readback_) {
    for (Block& block : retired.blocks) DestroyMemBlock(block.block);
  }
  retired_readback_.clear();
  for (Block& block : readback_pool_) DestroyMemBlock(block.block);
  readback_pool_.clear();
  for (DkMemBlock block : shader_blocks_) DestroyMemBlock(block);
  shader_blocks_.clear();
  DestroyMemBlock(status_);
  status_ = nullptr;
  counter_ = nullptr;
  if (cmdbuf_) dkCmdBufDestroy(cmdbuf_);
  if (queue_) dkQueueDestroy(queue_);
  dkDeviceDestroy(device_);
  cmdbuf_ = nullptr;
  queue_ = nullptr;
  device_ = nullptr;
}

DkMemBlock DkContext::CreateMemBlock(uint32_t size, uint32_t flags) {
  size = uint32_t(AlignUp(size, DK_MEMBLOCK_ALIGNMENT));
  if (!own_storage) {
    // deko3d's own memory (it aborts the process when there is none). Our storage (below) left even an empty
    // submission unfinished on the console (2026-11-02): kept as an option until that is understood.
    // A probe first (banjo-nx): deko3d aborts the process when its own allocation fails; the callers cope with a
    // missing block (the texture cache evicts and tries again). Two crashes in town, 2026-11-04.
    if (!HasHeadroom(uint64_t(size) + (1u << 20))) {  // (a margin for other threads' allocations meanwhile)
      if (alloc_failures_.fetch_add(1, std::memory_order_relaxed) < 32) {
        REXLOG_ERROR("[deko3d] no memory for a {} KB block (flags {:X})", size / 1024, flags);
      }
      return nullptr;
    }
    DkMemBlockMaker maker;
    dkMemBlockMakerDefaults(&maker, device_, size);
    maker.flags = flags;
    DkMemBlock block = dkMemBlockCreate(&maker);
    TrackBlock(block, flags, size);
    return block;
  }
  void* storage = std::aligned_alloc(DK_MEMBLOCK_ALIGNMENT, size);
  if (!storage) {
    REXLOG_ERROR("[deko3d] no memory for a {} KB block", size / 1024);
    return nullptr;
  }
  // The heap may hold dirty cache lines of this memory (its own bookkeeping): written back later, they would land
  // on what the GPU wrote (a 64-byte line of wrong pixels in a readback, console 2026-11-02).
  armDCacheFlush(storage, size);
  DkMemBlockMaker maker;
  dkMemBlockMakerDefaults(&maker, device_, size);
  maker.flags = flags;
  maker.storage = storage;
  DkMemBlock block = dkMemBlockCreate(&maker);
  if (!block) {
    std::free(storage);
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(storage_mutex_);
    storage_[block] = storage;
  }
  TrackBlock(block, flags, size);
  return block;
}

bool DkContext::HasHeadroom(uint64_t bytes) {
  void* probe = std::aligned_alloc(DK_MEMBLOCK_ALIGNMENT, size_t((bytes + DK_MEMBLOCK_ALIGNMENT - 1) &
                                                                 ~uint64_t(DK_MEMBLOCK_ALIGNMENT - 1)));
  if (!probe) {
    return false;
  }
  std::free(probe);
  return true;
}

void DkContext::TrackBlock(DkMemBlock block, uint32_t flags, uint32_t size) {
  if (!block) {
    return;
  }
  const uint32_t kind = (flags & DkMemBlockFlags_Image) ? 0 : (flags & DkMemBlockFlags_Code) ? 1 : 2;
  std::lock_guard<std::mutex> lock(storage_mutex_);
  blocks_[block] = {kind, size};
  block_bytes_[kind] += size;
  ++block_counts_[kind];
  const auto now = std::chrono::steady_clock::now();
  if (now - block_report_ >= std::chrono::seconds(10)) {
    block_report_ = now;
    // Not mallinfo(): it walks the whole heap (25-46 ms on the console, banjo-nx).
    REXLOG_INFO("[deko3d] memory blocks: images {} MB ({}), code {} MB ({}), other {} MB ({})", block_bytes_[0] >> 20,
                block_counts_[0], block_bytes_[1] >> 20, block_counts_[1], block_bytes_[2] >> 20, block_counts_[2]);
  }
}

void DkContext::DestroyMemBlock(DkMemBlock block) {
  if (!block) {
    return;
  }
  dkMemBlockDestroy(block);
  void* storage = nullptr;
  {
    std::lock_guard<std::mutex> lock(storage_mutex_);
    if (auto info = blocks_.find(block); info != blocks_.end()) {
      block_bytes_[info->second.kind] -= info->second.size;
      --block_counts_[info->second.kind];
      blocks_.erase(info);
    }
    auto it = storage_.find(block);
    if (it != storage_.end()) {
      storage = it->second;
      storage_.erase(it);
    }
  }
  std::free(storage);
}

void DkContext::ProbeSubmissions(uint32_t first) {
  // Bring-up: which of the context's own commands the GPU finishes, safest first, seen through the counter variable
  // (each submission sets it to its test number + 1) and, separately, through a fence.
  Block memory;
  if (!NewBlock(memory, 64 * 1024, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)) {
    return;
  }
  const char* names[5] = {"nothing", "timestamp report", "full barrier + L2", "value report", "all of them"};
  for (uint32_t test = first; test < 5; ++test) {
    dkCmdBufClear(cmdbuf_);
    dkCmdBufAddMemory(cmdbuf_, memory.block, test * 8192, 8192);
    if (test == 1 || test == 4) dkCmdBufReportCounter(cmdbuf_, DkCounter_Timestamp, frame_times_gpu_);
    if (test == 2 || test == 4) dkCmdBufBarrier(cmdbuf_, DkBarrier_Full, DkInvalidateFlags_L2Cache);
    if (test == 3 || test == 4) dkCmdBufReportValue(cmdbuf_, 100 + test, counter_gpu_ + 16);
    dkCmdBufSignalVariable(cmdbuf_, &counter_var_, DkVarOp_Set, test + 1, DkPipelinePos_Bottom);
    const DkCmdList list = dkCmdBufFinishList(cmdbuf_);
    DkFence fence{};
    dkQueueSubmitCommands(queue_, list);
    dkQueueSignalFence(queue_, &fence, true);
    dkQueueFlush(queue_);
    uint64_t start = NowNs();
    while (dkVariableRead(&counter_var_) != test + 1 && NowNs() - start < 2000000000ull) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    const uint32_t seen = dkVariableRead(&counter_var_);
    const bool fenced = dkFenceWait(&fence, 100000000ll) == DkResult_Success;
    REXLOG_INFO("[deko3d] probe submission {} ({}): variable {} (expected {}), fence {}, value report {}, queue "
                "error state {}",
                test, names[test], seen, test + 1, fenced ? "signalled" : "NOT signalled", counter_[4],
                dkQueueIsInErrorState(queue_));
    if (seen != test + 1) {
      lost_ = true;
      break;
    }
  }
  dkCmdBufClear(cmdbuf_);
  if (lost_) {
    // A second device as RunDekoSelfTest makes it (default queue, deko3d's own memory, dkQueueWaitIdle is not
    // used: a variable is polled): does any deko3d device run here?
    DkDeviceMaker device_maker;
    dkDeviceMakerDefaults(&device_maker);
    DkDevice device = dkDeviceCreate(&device_maker);
    DkMemBlockMaker block_maker;
    dkMemBlockMakerDefaults(&block_maker, device, 64 * 1024);
    block_maker.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
    DkMemBlock block = dkMemBlockCreate(&block_maker);
    DkVariable variable;
    dkVariableInitialize(&variable, block, 0);
    dkVariableSignal(&variable, DkVarOp_Set, 0);
    DkCmdBufMaker cmd_maker;
    dkCmdBufMakerDefaults(&cmd_maker, device);
    DkCmdBuf cmd = dkCmdBufCreate(&cmd_maker);
    dkCmdBufAddMemory(cmd, block, 4096, 32 * 1024);
    dkCmdBufSignalVariable(cmd, &variable, DkVarOp_Set, 7, DkPipelinePos_Bottom);
    const DkCmdList list = dkCmdBufFinishList(cmd);
    DkQueueMaker queue_maker;
    dkQueueMakerDefaults(&queue_maker, device);
    queue_maker.flags = DkQueueFlags_Graphics;
    DkQueue queue = dkQueueCreate(&queue_maker);
    dkQueueSubmitCommands(queue, list);
    dkQueueFlush(queue);
    const uint64_t start = NowNs();
    while (dkVariableRead(&variable) != 7 && NowNs() - start < 2000000000ull) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    REXLOG_INFO("[deko3d] second device (default queue): variable {} (expected 7)", dkVariableRead(&variable));
    // Left as they are (a queue that never ran may still hold the list): a bring-up probe, once.
  }
  dkVariableSignal(&counter_var_, DkVarOp_Set, 0);
  if (!lost_) {
    DestroyMemBlock(memory.block);  // a hung queue may still read it: kept then
  }
}

void DkContext::CheckpointSlow(const char* what) {
  if (!sync_each || !recording_) {
    return;
  }
  --sync_each;
  const uint64_t number = submitted_ + 1;
  SubmitFrame();
  static uint32_t logged = 0;
  const bool finished = WaitSubmission(number, 2000000000ull);
  if (logged++ < 30) {
    REXLOG_INFO("[deko3d] checkpoint {}: {} ({}) {}", number, what, label, finished ? "finished" : "NOT FINISHED");
  }
  if (!finished) {
    REXLOG_ERROR("[deko3d] GPU did not finish submission {} ending with {} ({}); queue error state {}", number, what,
                 label, dkQueueIsInErrorState(queue_));
    sync_each = 0;
  } else if (sync_each == 0) {
    REXLOG_INFO("[deko3d] checkpoints done: every command finished (last submission {})", number);
  }
  BeginFrame();
}

void DkContext::WatchdogStatus(const char* where, uint64_t submission) {
  static uint32_t logged = 0;
  if (logged++ < 8) {
    REXLOG_ERROR("[deko3d] {}: submission {} not finished after 2 s (counter {}, submitted {}); queue error state {}",
                 where, submission, counter_ ? dkVariableRead(&counter_var_) : 0, submitted_,
                 dkQueueIsInErrorState(queue_));
  }
}

bool DkContext::LoadShader(const void* code, uint32_t size, const void* control, DkShader& out) {
  constexpr uint32_t kShaderBlockSize = 4 * 1024 * 1024;
  if (size + DK_SHADER_CODE_UNUSABLE_SIZE > kShaderBlockSize) {
    return false;
  }
  std::lock_guard<std::mutex> lock(shader_mutex_);
  uint32_t offset = uint32_t(AlignUp(shader_offset_, DK_SHADER_CODE_ALIGNMENT));
  if (shader_blocks_.empty() || offset + size + DK_SHADER_CODE_UNUSABLE_SIZE > kShaderBlockSize) {
    DkMemBlock block = CreateMemBlock(kShaderBlockSize,
                                      DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    if (!block) {
      return false;
    }
    shader_blocks_.push_back(block);
    offset = 0;
  }
  DkMemBlock block = shader_blocks_.back();
  std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block)) + offset, code, size);
  shader_offset_ = offset + size;
  DkShaderMaker maker;
  dkShaderMakerDefaults(&maker, block, offset);
  maker.control = control;
  dkShaderInitialize(&out, &maker);
  return dkShaderIsValid(&out);
}

bool DkContext::NewBlock(Block& block, uint32_t size, uint32_t flags) {
  block.block = CreateMemBlock(size, flags);
  if (!block.block) {
    return false;
  }
  block.data = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block.block));
  block.gpu = dkMemBlockGetGpuAddr(block.block);
  block.size = dkMemBlockGetSize(block.block);
  return true;
}

void DkContext::AddCommandMemory(void* user, DkCmdBuf cmdbuf, size_t min_size) {
  auto* self = static_cast<DkContext*>(user);
  Frame& frame = self->frames_[self->slot_];
  const uint32_t size = uint32_t(AlignUp(std::max<size_t>(min_size, kCommandBlockSize), DK_MEMBLOCK_ALIGNMENT));
  while (frame.command_block < frame.commands.size() && frame.commands[frame.command_block].size < size) {
    ++frame.command_block;  // a block too small for this request is skipped (it is used again next time)
  }
  if (frame.command_block == frame.commands.size()) {
    Block block;
    if (!self->NewBlock(block, size, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)) {
      abort();  // recording cannot go on without command memory
    }
    frame.commands.push_back(block);
  }
  const Block& block = frame.commands[frame.command_block++];
  dkCmdBufAddMemory(cmdbuf, block.block, 0, block.size);
}

uint64_t DkContext::CountedCompletion() const {
  if (!counter_) {
    return 0;
  }
  const uint64_t submitted = submitted_shared_.load(std::memory_order_acquire);
  const uint32_t value = dkVariableRead(&counter_var_);
  // 32 bits of the number: the submissions in flight are well within 2^31 of the last one.
  const uint64_t counted = submitted - uint32_t(uint32_t(submitted) - value);
  return counted <= submitted ? counted : 0;
}

void DkContext::WaitFrame(Frame& frame) {
  if (!frame.number || frame.number <= completed_) {
    return;
  }
  if (CountedCompletion() < frame.number) {
    const uint64_t start = NowNs();
    if (!lost_ && !WaitCounter(frame.number, 2000000000ull)) {
      // A GPU that does not finish (bring-up): logged, then never waited for again, so the game goes on (black)
      // and the debug server keeps working.
      WatchdogStatus("frame slot wait", frame.number);
      lost_ = true;
    }
    gpu_wait_ns_ += NowNs() - start;
  }
  completed_ = std::max(completed_, frame.number);
}

DkCmdBuf DkContext::BeginFrame() {
  if (recording_) {
    return cmdbuf_;
  }
  slot_ = uint32_t(submitted_ % kFrames);
  Frame& frame = frames_[slot_];
  WaitFrame(frame);
  if (frame.number) {
    // The GPU's time for this slot's last submission, and the gap before it.
    const uint64_t* times = frame_times_ + slot_ * 4;
    const uint64_t start = dkTimestampToNs(times[1]), end = dkTimestampToNs(times[3]);
    if (rex::trace::Active()) {
      rex::trace::detail::Record(rex::trace::kGpuTimes, 'B', uint32_t(frame.number), uint32_t(start));
      rex::trace::detail::Record(rex::trace::kGpuTimes, 'E', uint32_t(frame.number), uint32_t(end));
    }
    if (end > start) {
      gpu_busy_ns_ += end - start;
      flight::g_gpu_busy_ns.fetch_add(end - start, std::memory_order_relaxed);  // MW12 (mw12_flight)
      if (prev_end_ns_ && start > prev_end_ns_) {
        gpu_frame_gap_ns_ += start - prev_end_ns_;
      }
      prev_end_ns_ = end;
    }
  }
  for (auto& fn : frame.destroy) {
    fn();
  }
  frame.destroy.clear();
  frame.arena_block = 0;
  frame.arena_offset = 0;
  frame.readback_block = 0;
  frame.readback_offset = 0;
  frame.command_block = 0;
  dkCmdBufClear(cmdbuf_);
  bound_index = 0;  // a new command buffer: nothing bound in it
  AddCommandMemory(this, cmdbuf_, kCommandBlockSize);
  dkCmdBufReportCounter(cmdbuf_, DkCounter_Timestamp, frame_times_gpu_ + slot_ * 32);
  recording_ = true;
  return cmdbuf_;
}

void DkContext::SubmitFrame() {
  if (!recording_) {
    return;
  }
  Frame& frame = frames_[slot_];
  const uint64_t number = submitted_ + 1;
  bound_index = 0;
  if (lost_) {
    dkCmdBufClear(cmdbuf_);
    frame.number = number;
    submitted_ = number;
    submitted_shared_.store(number, std::memory_order_release);
    recording_ = false;
    return;
  }
  // Everything done and written back to memory, then the end time and the number: a submission whose number the
  // CPU sees has its readbacks in memory.
  dkCmdBufBarrier(cmdbuf_, DkBarrier_Full, DkInvalidateFlags_L2Cache);
  dkCmdBufReportCounter(cmdbuf_, DkCounter_Timestamp, frame_times_gpu_ + slot_ * 32 + 16);
  dkCmdBufSignalVariable(cmdbuf_, &counter_var_, DkVarOp_Set, uint32_t(number), DkPipelinePos_Bottom);
  {
    // Its tag, before the GPU can finish it.
    TagSlot& tag_slot = tags_[number % kTagSlots];
    tag_slot.number.store(0, std::memory_order_relaxed);
    tag_slot.tag.store(tag_, std::memory_order_relaxed);
    tag_slot.number.store(number, std::memory_order_release);
  }
  if (trace_left_) {
    --trace_left_;
    REXLOG_INFO("[deko3d] submission {}: {}", number, trace_.empty() ? "(nothing from the seam)" : trace_);
    trace_.clear();
  }
  const DkCmdList list = dkCmdBufFinishList(cmdbuf_);
  dkQueueSubmitCommands(queue_, list);
  dkQueueSignalFence(queue_, &frame.fence, true);
  // Kicked off explicitly: on the console, work submitted with only the fence's flush ran when something was
  // presented and not before (2026-11-03 probe).
  dkQueueFlush(queue_);
  rex::trace::Point(rex::trace::kSubmit, uint32_t(number));
  frame.number = number;
  submitted_ = number;
  submitted_shared_.store(number, std::memory_order_release);
  recording_ = false;
}

bool DkContext::WaitCounter(uint64_t number, uint64_t timeout_ns) {
  if (CountedCompletion() >= number) {
    return true;
  }
  rex::trace::Span span(rex::trace::kGpuWait, 2, uint32_t(number));
  const uint64_t start = NowNs();
  uint32_t spins = 0;
  while (CountedCompletion() < number) {
    if (NowNs() - start > timeout_ns) {
      return false;
    }
    if (++spins < 64) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  return true;
}

uint64_t DkContext::CompletedTag() const {
  const uint64_t done = lost_ ? submitted_shared_.load(std::memory_order_acquire) : CountedCompletion();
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

uint64_t DkContext::CompletedFrame() {
  const uint64_t counted = lost_ ? submitted_ : CountedCompletion();
  if (counted > completed_) {
    completed_ = counted;
  }
  return completed_;
}

bool DkContext::WaitSubmission(uint64_t submission, uint64_t timeout_ns) {
  if (lost_ || submission <= CompletedFrame()) {
    return true;
  }
  if (submission > submitted_) {
    return false;
  }
  Frame& frame = frames_[(submission - 1) % kFrames];
  if (frame.number != submission) {
    return true;  // the slot was reused: long done
  }
  const uint64_t start = NowNs();
  const bool done = WaitCounter(submission, timeout_ns);
  gpu_wait_ns_ += NowNs() - start;
  if (done) {
    completed_ = std::max(completed_, submission);
  }
  return done;
}

void DkContext::WaitIdle() {
  if (queue_ && !lost_) {
    dkQueueWaitIdle(queue_);
    completed_ = submitted_;
  }
}

bool DkContext::HaltForExit(uint64_t timeout_ns) {
  if (!queue_) {
    return true;
  }
  const uint64_t start = NowNs();
  while (CompletedFrame() < submitted_) {
    if (NowNs() - start > timeout_ns) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

bool DkContext::Suballocate(std::vector<Block>& blocks, size_t& index, uint64_t& offset, uint32_t block_size,
                            uint32_t flags, uint64_t size, uint64_t alignment, Upload& out,
                            std::vector<Block>* pool) {
  if (size > kArenaBlockSize) {
    return false;
  }
  alignment = std::max<uint64_t>(alignment, 16);
  while (index < blocks.size()) {
    Block& block = blocks[index];
    const uint64_t at = AlignUp(offset, alignment);
    if (at + size <= block.size) {
      offset = at + size;
      out = {block.gpu, at, block.data + at, block.block};
      return true;
    }
    ++index;
    offset = 0;
  }
  Block block;
  bool found = false;
  if (pool) {
    // A pooled block first (a new one is an allocation and a GPU mapping).
    for (size_t i = 0; i < pool->size(); ++i) {
      if ((*pool)[i].size >= size) {
        block = (*pool)[i];
        pool->erase(pool->begin() + ptrdiff_t(i));
        found = true;
        break;
      }
    }
  }
  if (!found && !NewBlock(block, uint32_t(std::max<uint64_t>(size, block_size)), flags)) {
    return false;
  }
  blocks.push_back(block);
  index = blocks.size() - 1;
  offset = size;
  out = {block.gpu, 0, block.data, block.block};
  return true;
}

bool DkContext::Allocate(uint64_t size, uint64_t alignment, Upload& out) {
  if (!recording_) {
    BeginFrame();
  }
  Frame& frame = frames_[slot_];
  return Suballocate(frame.arena, frame.arena_block, frame.arena_offset, kUploadBlockSize,
                     DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, size, alignment, out);
}

bool DkContext::AllocateReadback(uint64_t size, uint64_t alignment, Upload& out) {
  if (!recording_) {
    BeginFrame();
  }
  Frame& frame = frames_[slot_];
  return Suballocate(frame.readback, frame.readback_block, frame.readback_offset, kReadbackBlockSize,
                     DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached, size, alignment, out, &readback_pool_);
}

void DkContext::InvalidateUpload(const Upload& upload, uint64_t size) const { InvalidateReadback(upload, size); }

void DkContext::InvalidateReadback(const Upload& upload, uint64_t size) {
  if (upload.block) {
    dkMemBlockFlushCpuCache(upload.block, uint32_t(upload.offset), uint32_t(size));
  }
}

void DkContext::WaitNextSlot() { WaitFrame(frames_[uint32_t(submitted_ % kFrames)]); }

void DkContext::RetireNextSlotReadback() {
  Frame& frame = frames_[uint32_t(submitted_ % kFrames)];
  if (frame.readback.empty()) {
    return;
  }
  retired_readback_.push_back({frame.number, std::move(frame.readback)});
  frame.readback.clear();
  frame.readback_block = 0;
  frame.readback_offset = 0;
}

void DkContext::ReclaimReadback(const std::function<bool(uint64_t)>& done) {
  for (size_t i = 0; i < retired_readback_.size();) {
    if (done(retired_readback_[i].submission)) {
      for (Block& block : retired_readback_[i].blocks) {
        readback_pool_.push_back(block);
      }
      retired_readback_.erase(retired_readback_.begin() + ptrdiff_t(i));
    } else {
      ++i;
    }
  }
}

bool DkContext::CreatePersistentBuffer(uint64_t size, Upload& out) {
  Block block;
  if (!NewBlock(block, uint32_t(size), DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)) {
    return false;
  }
  out = {block.gpu, 0, block.data, block.block};
  return true;
}

void DkContext::DestroyPersistentBuffer(Upload& buffer) {
  DestroyMemBlock(buffer.block);
  buffer = Upload();
}

void DkContext::DestroyLater(std::function<void()> fn) {
  // With the frame being recorded, or the last one submitted when none is.
  const uint32_t slot = recording_ ? slot_ : uint32_t((submitted_ + kFrames - 1) % kFrames);
  frames_[slot].destroy.push_back(std::move(fn));
}

void DkContext::ReleaseAll() {
  if (recording_) {
    SubmitFrame();
  }
  WaitIdle();
  for (Frame& frame : frames_) {
    for (auto& fn : frame.destroy) {
      fn();
    }
    frame.destroy.clear();
  }
}

}  // namespace mw12::render

#endif  // __SWITCH__
