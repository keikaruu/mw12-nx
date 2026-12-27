// MW12 renderer: the queue between the ring thread (which reads the command stream and copies what the draws need
// out of guest memory) and the record thread (which records the Vulkan commands).
//
// One producer, one consumer: records of variable size in a ring of bytes, each starting with a PacketHeader. The
// consumer sleeps only after the queue stayed empty for a while, and the producer wakes it only when it sleeps and
// asks for it (a record the consumer must not sit on) or after a batch: on the console each wake-up is a system call.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

namespace mw12::render {

struct PacketHeader {
  uint32_t type;   // 0: wrap (the rest of the ring is unused, the next record is at its start)
  uint32_t bytes;  // the whole record, a multiple of 8
};

class PacketQueue {
 public:
  explicit PacketQueue(uint32_t bytes) : size_(bytes), data_(std::make_unique<uint64_t[]>(bytes / 8)) {}

  // Producer: room for a record of `bytes` (a multiple of 8, at most a quarter of the queue), contiguous. Waits while
  // the queue is full; nullptr once stopped.
  void* Begin(uint32_t bytes, bool wait = true) {
    uint64_t position = producer_head_;
    uint32_t offset = Offset(position);
    uint32_t needed = bytes;
    if (size_ - offset < bytes) {
      needed += size_ - offset;  // a wrap record fills the rest of the ring
    }
    if (position + needed - tail_cache_ > size_) {
      if (!wait && position + needed - (tail_cache_ = tail_.load(std::memory_order_acquire)) > size_) {
        return nullptr;
      }
    }
    if (position + needed - tail_cache_ > size_) {
      Publish(false);  // the consumer must be able to free space held by this batch
      bool waited = false;
      while (position + needed - (tail_cache_ = tail_.load(std::memory_order_acquire)) > size_) {
        if (stopped_.load(std::memory_order_relaxed)) {
          return nullptr;
        }
        if (!waited) {
          waited = true;
          Wake();  // the consumer must be draining it
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        ++full_waits_;
      }
    }
    if (size_ - offset < bytes) {
      auto* wrap = reinterpret_cast<PacketHeader*>(Bytes() + offset);
      wrap->type = 0;
      wrap->bytes = size_ - offset;
      position += size_ - offset;
      pending_wrap_ = size_ - offset;
      offset = 0;
    } else {
      pending_wrap_ = 0;
    }
    return Bytes() + offset;
  }
  // Publishes the record begun last. wake: the consumer must see it soon (it may be sleeping).
  void End(uint32_t bytes, bool wake) {
    producer_head_ += pending_wrap_ + bytes;
    if (batching_) ++batch_records_;
    if (batching_ && protect_batch_latency_ &&
        tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_relaxed)) {
      // The record thread caught up with the visible head mid-run.
      // Let the rest of this run flow directly.
      batching_ = false;
      wake = true;
    }
    if (!batching_ || wake) PublishAdvanced(wake);
  }

  void BeginBatch(uint32_t minimum_backlog = 0) {
    // Let an idle consumer start immediately. Only defer publication when
    // the consumer has a useful amount of already visible work.
    protect_batch_latency_ = minimum_backlog != 0;
    batching_ = !protect_batch_latency_ ||
                producer_head_ - tail_.load(std::memory_order_acquire) >= minimum_backlog;
  }
  void EndBatch() {
    if (!batching_) return;
    batching_ = false;
    Publish(false);
  }
  uint64_t TakeSavedPublications() {
    const uint64_t saved = saved_publications_;
    saved_publications_ = 0;
    return saved;
  }

 private:
  void Publish(bool wake) {
    if (!wake && producer_head_ == head_.load(std::memory_order_relaxed)) return;
    PublishAdvanced(wake);
  }
  // End always advances by at least one header. No need to reload the old head.
  void PublishAdvanced(bool wake) {
    head_.store(producer_head_, std::memory_order_seq_cst);
    if (batch_records_) {
      saved_publications_ += batch_records_ - 1;
      batch_records_ = 0;
    }
    if (sleeping_.load(std::memory_order_seq_cst) && (wake || producer_head_ - woken_head_ >= size_ / 16)) {
      woken_head_ = producer_head_;
      Wake();
    }
  }

 public:
  // Consumer: the next record, or nullptr when empty. Publish next_tail only
  // after the record has been processed.
  const PacketHeader* Front(uint64_t& next_tail) {
    for (;;) {
      const uint64_t tail = tail_.load(std::memory_order_relaxed);
      if (tail == head_cache_ && tail == (head_cache_ = head_.load(std::memory_order_acquire))) {
        return nullptr;
      }
      const auto* header = reinterpret_cast<const PacketHeader*>(Bytes() + Offset(tail));
      next_tail = tail + header->bytes;
      if (header->type) {
        return header;
      }
      Pop(next_tail);
    }
  }
  void Pop(uint64_t next_tail) {
    tail_.store(next_tail, std::memory_order_release);
  }
  bool Empty() const { return tail_.load(std::memory_order_relaxed) == head_.load(std::memory_order_acquire); }
  // Sleeps until a record arrives (or the producer asks), at most `timeout`.
  void Wait(std::chrono::microseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    sleeping_.store(true, std::memory_order_seq_cst);
    if (Empty() && !stopped_.load(std::memory_order_relaxed)) {
      ++sleeps_;
      cv_.wait_for(lock, timeout);
    }
    sleeping_.store(false, std::memory_order_relaxed);
  }

  void Stop() {
    stopped_.store(true, std::memory_order_release);
    Wake();
  }
  bool stopped() const { return stopped_.load(std::memory_order_acquire); }
  uint64_t full_waits() const { return full_waits_; }
  uint64_t sleeps() const { return sleeps_; }

 private:
  uint8_t* Bytes() { return reinterpret_cast<uint8_t*>(data_.get()); }
  void Wake() {
    { std::lock_guard<std::mutex> lock(mutex_); }
    cv_.notify_one();
  }

  // The 4 MiB ring wraps by masking. Keep arbitrary capacities valid for tests.
  uint32_t Offset(uint64_t cursor) const {
    return (size_ & (size_ - 1)) == 0 ? uint32_t(cursor) & (size_ - 1) : uint32_t(cursor % size_);
  }
  const uint32_t size_;
  std::unique_ptr<uint64_t[]> data_;
  alignas(64) std::atomic<uint64_t> head_{0};
  // Keep producer-only updates off the line the consumer polls.
  alignas(64) uint64_t producer_head_ = 0;
  bool batching_ = false;
  bool protect_batch_latency_ = false;
  uint32_t batch_records_ = 0;
  uint64_t saved_publications_ = 0;
  uint64_t tail_cache_ = 0;   // producer's view of tail_
  uint32_t pending_wrap_ = 0;
  uint64_t woken_head_ = 0;
  uint64_t full_waits_ = 0;
  alignas(64) std::atomic<uint64_t> tail_{0};
  uint64_t head_cache_ = 0;   // consumer's view of head_
  uint64_t sleeps_ = 0;
  alignas(64) std::atomic<bool> sleeping_{false};
  std::atomic<bool> stopped_{false};
  std::mutex mutex_;
  std::condition_variable cv_;
};

}  // namespace mw12::render
