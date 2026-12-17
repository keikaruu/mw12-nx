#pragma once
#include <bit>
#include <cstdint>

namespace mw12::render {
// One bit represents four registers. An incomplete edge block must be copied.
constexpr uint64_t WholeConstantBlocks(uint32_t first, uint32_t end) {
  const unsigned begin = (first + 3) / 4;
  const unsigned limit = end / 4;
  if (begin >= limit) return 0;
  return (UINT64_MAX << begin) & (UINT64_MAX >> (64 - limit));
}

// omit has already been intersected with WholeConstantBlocks for this window.
template <class Upload>
inline void UploadConstantRanges(uint32_t first, uint32_t end, uint64_t omit, Upload upload) {
  while (omit) {
    const unsigned start = std::countr_zero(omit);
    const unsigned next = start + std::countr_one(omit >> start);
    if (first < start * 4) upload(first, start * 4);
    first = next * 4;
    omit = next == 64 ? 0 : omit & (UINT64_MAX << next);
  }
  if (first < end) upload(first, end);
}
}  // namespace mw12::render
