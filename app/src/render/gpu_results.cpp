// See gpu_results.h. Moved from targets.cpp (module split 3): AddPending, PendingWrites, DeferGuestWrite, the
// queue part of ApplyCompleted, StallWatch, ReadbackWorker, WaitReadbacks; bodies unchanged but for names.
#include "gpu_results.h"

#include <algorithm>
#include <cstring>

#include <rex/logging.h>
#include <rex/system/guest_fence_signal.h>
#include <rex/system/xmemory.h>
#if defined(__SWITCH__)
#include <rex/thread.h>
#include "switch_host.h"
#include "flight.h"

REXCVAR_DEFINE_BOOL(mw12_readback_worker_core3, false, "MW12",
                    "Switch startup: prefer core 3 for the resolve writeback worker without pinning it");
#endif

#include "regs.h"

namespace mw12::render {

namespace xenos = rex::graphics::xenos;

void GpuResults::Add(std::function<void()> op, bool ordered, uint32_t begin, uint32_t length) {
  const uint64_t submission = vk_.submitted_frames() + 1;  // the frame being recorded
  std::deque<Pending>& queue = ordered ? pending_ : async_pending_;
  if (queue.empty() || queue.back().submission != submission) {
    queue.push_back({submission, {}});
  }
  queue.back().ops.push_back(std::move(op));
  if (ordered) {
    const uint64_t end = length == UINT32_MAX ? UINT32_MAX : std::min<uint64_t>(uint64_t(begin) + length, UINT32_MAX);
    pending_ranges_.push_back({submission, length == UINT32_MAX ? 0 : begin, uint32_t(end)});
  }
}

bool GpuResults::Writes(uint32_t begin, uint32_t length) const {
  if (pending_.empty()) {
    return false;
  }
  const uint64_t end = uint64_t(begin) + length;
  for (const PendingRange& range : pending_ranges_) {
    if (range.begin < end && begin < range.end) {
      return true;
    }
  }
  return false;
}

bool GpuResults::DeferGuestWrite(rex::memory::Memory* memory, uint32_t address_and_endian, uint32_t value) {
  if (pending_.empty()) {
    return false;
  }
  pending_ranges_.push_back({pending_.back().submission, (address_and_endian & ~3u) & 0x1FFFFFFF,
                             ((address_and_endian & ~3u) & 0x1FFFFFFF) + 4});
  pending_.back().ops.push_back([memory, address_and_endian, value]() {
    const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
    std::memcpy(memory->TranslatePhysical(address_and_endian & ~3u), &stored, 4);
  });
  return true;
}

uint64_t GpuResults::next_submission() const {
  uint64_t target = UINT64_MAX;
  if (!pending_.empty()) {
    target = pending_.front().submission;
  }
  if (!async_pending_.empty()) {
    target = std::min(target, async_pending_.front().submission);
  }
  return target;
}

bool GpuResults::Apply() {
  if (pending_.empty()) {
    pending_ranges_.clear();
  }
  if (pending_.empty() && async_pending_.empty()) {
    return false;
  }
  const uint64_t completed = vk_.CompletedFrame();
  // Resolve readbacks: to the readback thread.
  if (!async_pending_.empty() && async_pending_.front().submission <= completed) {
    {
      std::lock_guard<std::mutex> lock(readback_mutex_);
      while (!async_pending_.empty() && async_pending_.front().submission <= completed) {
        readback_queue_.push_back(std::move(async_pending_.front()));
        async_pending_.pop_front();
      }
      ReadbackOpenChanged();
    }
    if (!readback_worker_.joinable()) {
      readback_worker_ = std::thread([this]() { ReadbackWorker(); });
    }
    readback_cv_.notify_one();
  }
  // Ordered results (memory export, fences): once the readbacks of their submission are written, as before.
  while (!pending_.empty() && pending_.front().submission <= completed) {
    // ReadbacksDone without the lock: the worker publishes the first open submission after writing.
    if (pending_.front().submission >= readback_first_open_.load(std::memory_order_acquire)) {
      break;  // applied by a later call (the ring looks again every millisecond while results are pending)
    }
    for (auto& op : pending_.front().ops) {
      op();
    }
    pending_.pop_front();
    rex::system::GuestFenceProgress();
  }
  while (!pending_ranges_.empty() && pending_ranges_.front().submission <= completed &&
         (pending_.empty() || pending_ranges_.front().submission < pending_.front().submission)) {
    pending_ranges_.pop_front();
  }
  return pending_.empty();
}

uint64_t GpuResults::first_open() const {
  // ReadbacksDone is monotonic: what the thread has not taken yet, or what it has not finished.
  const uint64_t first_open = async_pending_.empty() ? UINT64_MAX : async_pending_.front().submission;
  return std::min(first_open, readback_first_open_.load(std::memory_order_acquire));
}

void GpuResults::Watch(bool pending, bool poll) {
  if (!pending) {
    stall_since_ = {};
    return;
  }
  const uint64_t front = !pending_.empty() ? pending_.front().submission
                                           : (!async_pending_.empty() ? async_pending_.front().submission : 0);
  const auto now = std::chrono::steady_clock::now();
  if (stall_since_ == std::chrono::steady_clock::time_point{} || front != stall_front_) {
    stall_since_ = now;
    stall_front_ = front;
    return;
  }
  if (now - stall_since_ < std::chrono::seconds(3) || stall_reports_ >= 10) {
    return;
  }
  ++stall_reports_;
  stall_since_ = now;
  size_t readback_queue = 0;
  uint64_t readback_busy = 0;
  {
    std::lock_guard<std::mutex> lock(readback_mutex_);
    readback_queue = readback_queue_.size();
    readback_busy = readback_busy_;
  }
  REXLOG_WARN("[mw12r] STALL: guest-memory results waiting 3 s: pending {} (front submission {}, {} ops), async "
              "{} (front {}), readback queue {} busy {} | submitted {} completed {} recording {} poll {} | "
              "readback worker {}",
              pending_.size(), pending_.empty() ? 0 : pending_.front().submission,
              pending_.empty() ? 0 : pending_.front().ops.size(), async_pending_.size(),
              async_pending_.empty() ? 0 : async_pending_.front().submission, readback_queue, readback_busy,
              vk_.submitted_frames(), vk_.CompletedFrame(), vk_.recording(), poll, readback_worker_.joinable());
}

void GpuResults::ReadbackWorker() {
#if defined(__SWITCH__)
  rex::thread::set_current_thread_name("MW12 readback");
  const bool configured_core3 = REXCVAR_GET(mw12_readback_worker_core3);
  CorePlacement original;
  bool placement_requested = false, measure_placement = false;
  uint32_t batches = 0, samples_on_core3 = 0;
#endif
  std::unique_lock<std::mutex> lock(readback_mutex_);
  while (true) {
    readback_cv_.wait(lock, [this]() { return readback_stop_ || !readback_queue_.empty(); });
    if (readback_queue_.empty()) {
      break;  // stopping, nothing left
    }
    Pending entry = std::move(readback_queue_.front());
    readback_queue_.pop_front();
    readback_busy_ = entry.submission;
    ReadbackOpenChanged();
    lock.unlock();
#if defined(__SWITCH__)
    bool requested = configured_core3;
#if defined(MW12_DEKO3D)
    requested = flight::TestSetting(requested, flight::TestProfile::Readback);
#endif
    if (requested != placement_requested) {
      placement_requested = requested;
      if (requested) {
        measure_placement = PreferFourthCore("readback worker", &original);
      } else if (measure_placement) {
        RestoreCorePlacement("readback worker", original);
        measure_placement = false;
      }
      batches = samples_on_core3 = 0;
    }
    if (measure_placement && (++batches % 64) == 0) {
      samples_on_core3 += svcGetCurrentProcessorNumber() == 3;
      if ((batches % 1024) == 0) {
        REXLOG_INFO("[cores] readback worker core 3: {}/{} batch-start samples", samples_on_core3, batches / 64);
      }
    }
#endif
    for (auto& op : entry.ops) {
      op();
    }
    lock.lock();
    readback_busy_ = 0;
    ReadbackOpenChanged();
    readback_done_cv_.notify_all();
  }
}

void GpuResults::WaitReadbacks(uint64_t submission) {
  std::unique_lock<std::mutex> lock(readback_mutex_);
  readback_done_cv_.wait(lock, [this, submission]() { return ReadbacksDone(submission); });
}

void GpuResults::Shutdown() {
  if (readback_worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(readback_mutex_);
      readback_stop_ = true;
    }
    readback_cv_.notify_all();
    readback_worker_.join();
  }
}

}  // namespace mw12::render
