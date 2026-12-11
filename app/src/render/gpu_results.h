// MW12 renderer: results of GPU work that land in guest memory (module split 3 of docs/single-decode-plan.md
// step 6). Operations wait for the submission (gpu::Context frame number) that produces their data: ordered ones
// (memory export, fences, guest writes queued behind them) are applied in submission order on the record thread;
// resolve readbacks are converted and written by a thread of their own (12 ms a frame on the ring at stock clocks),
// and an ordered result of a submission waits for that submission's readbacks.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "gpu/gpu.h"

namespace rex::memory {
class Memory;
}

namespace mw12::render {

class GpuResults {
 public:
  explicit GpuResults(gpu::Context& context) : vk_(context) {}
  // An operation for the frame being recorded. ordered: applied in order on the record thread (begin, length: the
  // guest range it writes, for Writes; UINT32_MAX: unknown); else a resolve readback, run by the readback thread.
  void Add(std::function<void()> op, bool ordered, uint32_t begin, uint32_t length);
  // Whether an ordered result still to be applied may write guest memory in [begin, begin + length).
  bool Writes(uint32_t begin, uint32_t length) const;
  // A guest word written by the stream behind ordered results still pending: queued after them (true), else
  // nothing is queued (false: the caller writes it now).
  bool DeferGuestWrite(rex::memory::Memory* memory, uint32_t address_and_endian, uint32_t value);
  bool ordered_empty() const { return pending_.empty(); }
  bool async_empty() const { return async_pending_.empty(); }
  // The earliest submission something waits for (UINT64_MAX: none).
  uint64_t next_submission() const;
  // Applies what the completed submissions allow and hands their readbacks to the readback thread. true when
  // there was work and no ordered result is left (the caller marks every record so far applied).
  bool Apply();
  // The first submission whose readbacks are not written yet (UINT64_MAX: none), without the lock.
  uint64_t first_open() const;
  // Until every readback of submissions up to this one is written.
  void WaitReadbacks(uint64_t submission);
  // Record thread, idle: results that make no progress for 3 s (the game would wait for them forever - the
  // console froze entering the open world with everybody waiting) are logged with the state. poll: the record
  // thread's poll_pending_ (for the log).
  void Watch(bool pending, bool poll);
  // Stops the readback thread once its queue is written.
  void Shutdown();

 private:
  struct Pending {
    uint64_t submission;
    std::vector<std::function<void()>> ops;
  };
  struct PendingRange {
    uint64_t submission;
    uint32_t begin, end;
  };
  gpu::Context& vk_;
  std::deque<Pending> pending_;
  std::deque<PendingRange> pending_ranges_;  // of pending_, in submission order
  std::deque<Pending> async_pending_;        // resolve readbacks: nothing waits for them
  std::thread readback_worker_;
  std::mutex readback_mutex_;
  std::condition_variable readback_cv_, readback_done_cv_;
  std::deque<Pending> readback_queue_;
  uint64_t readback_busy_ = 0;  // submission of the readbacks being written (0: idle)
  bool readback_stop_ = false;
  // The first submission whose readbacks are not written yet (UINT64_MAX: none), set under readback_mutex_ with
  // every change of the queue and of readback_busy_: the record thread reads it without the lock (waiting for it
  // there cost ~10 % of the console record thread, its holder preempted by the game's threads).
  std::atomic<uint64_t> readback_first_open_{UINT64_MAX};
  void ReadbackOpenChanged() {
    uint64_t first = readback_queue_.empty() ? UINT64_MAX : readback_queue_.front().submission;
    if (readback_busy_) first = std::min(first, readback_busy_);
    readback_first_open_.store(first, std::memory_order_release);
  }
  void ReadbackWorker();
  // Whether every queued readback of submissions up to this one is written (caller holds readback_mutex_).
  bool ReadbacksDone(uint64_t submission) const {
    return (readback_queue_.empty() || readback_queue_.front().submission > submission) &&
           (!readback_busy_ || readback_busy_ > submission);
  }
  std::chrono::steady_clock::time_point stall_since_{};
  uint64_t stall_front_ = 0;
  uint32_t stall_reports_ = 0;
};

}  // namespace mw12::render
