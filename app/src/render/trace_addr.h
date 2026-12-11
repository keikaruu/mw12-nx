// MW12 renderer diagnostics: MW12_TRACE_ADDR=<physical hex> logs every renderer path that touches that guest
// address (stream writes, memory export word copies, resolve readbacks, ring waits on it).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace mw12::render {

inline uint32_t TracedAddress() {
  static const uint32_t address = [] {
    const char* text = std::getenv("MW12_TRACE_ADDR");
    return text ? uint32_t(std::strtoul(text, nullptr, 16) & 0x1FFFFFFCu) : 0u;
  }();
  return address;
}

// True if [begin, begin + length) (physical) holds the traced address.
inline bool Traced(uint32_t begin, uint32_t length) {
  const uint32_t address = TracedAddress();
  begin &= 0x1FFFFFFFu;
  return address && address >= begin && address - begin < length;
}

}  // namespace mw12::render
