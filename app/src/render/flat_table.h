// MW12 renderer: a hash table of 64-bit keys for per-command-buffer reuse.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mw12::render {

// Open addressing, cleared in O(1) by a generation: no allocation once it has grown to a command buffer's needs
// (std::unordered_map allocated a node per entry and freed them all at every clear, slow on the console).
template <typename V>
class FlatTable {
 public:
  void Clear() {
    if (++generation_ == 0) {
      for (Entry& e : entries_) {
        e.generation = 0;
      }
      generation_ = 1;
    }
    count_ = 0;
  }
  // Valid until the next Insert.
  const V* Find(uint64_t key) const {
    if (entries_.empty()) {
      return nullptr;
    }
    for (size_t i = Slot(key);; i = (i + 1) & mask_) {
      const Entry& e = entries_[i];
      if (e.generation != generation_) {
        return nullptr;
      }
      if (e.key == key) {
        return &e.value;
      }
    }
  }
  void Insert(uint64_t key, const V& value) {
    if ((count_ + 1) * 2 > entries_.size()) {
      Grow();
    }
    for (size_t i = Slot(key);; i = (i + 1) & mask_) {
      Entry& e = entries_[i];
      if (e.generation != generation_) {
        e.key = key;
        e.generation = generation_;
        e.value = value;
        ++count_;
        return;
      }
      if (e.key == key) {
        e.value = value;
        return;
      }
    }
  }

 private:
  struct Entry {
    uint64_t key = 0;
    uint32_t generation = 0;
    V value{};
  };
  size_t Slot(uint64_t key) const { return size_t((key * 0x9E3779B97F4A7C15ull) >> 32) & mask_; }
  void Grow() {
    std::vector<Entry> old = std::move(entries_);
    entries_.assign(std::max<size_t>(old.size() * 2, 1024), Entry());
    mask_ = entries_.size() - 1;
    count_ = 0;
    for (const Entry& e : old) {
      if (e.generation == generation_) {
        Insert(e.key, e.value);
      }
    }
  }
  std::vector<Entry> entries_;
  size_t mask_ = 0, count_ = 0;
  uint32_t generation_ = 1;
};

}  // namespace mw12::render
