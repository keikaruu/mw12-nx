#pragma once

#include <cstdint>

namespace mw12::render::direct {

// Internal stream record: two dirty-mask words followed by one 16-word
// constant block for each set bit, in high-to-low bit order.
constexpr uint32_t kAluOpcode = 0x7e;
constexpr uint32_t kAluTag = 0xacu;
constexpr uint32_t kAluBankBit = 2;
constexpr uint32_t kIndexedOpcode = 0x7d;
constexpr uint32_t kIndexedTag = 0xacu;
constexpr uint32_t kIndexedFixedWords = 11;  // masks and draw arguments

constexpr uint32_t IndexedHeader(uint32_t payload_words) {
  return 0xc0000000u | ((payload_words - 1) << 16) | (kIndexedOpcode << 8) | kIndexedTag;
}

constexpr uint32_t AluHeader(uint32_t bank, uint32_t payload_words) {
  return 0xc0000000u | ((payload_words - 1) << 16) | (kAluOpcode << 8) |
         kAluTag | (bank ? kAluBankBit : 0u);
}

}  // namespace mw12::render::direct
