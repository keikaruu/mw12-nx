// MW12 renderer: PM4 command stream execution (see command_stream.h).
//
// Packet semantics follow the Xenos command processor as the SDK's emulation documents them
// (sdk/src/graphics/command_processor.cpp); only what the game uses is kept, without the emulation's
// caches behind it.

#include "trace_addr.h"
#include "command_stream.h"
#include "direct_stream.h"

#include <rex/system/frame_trace.h>
#include <rex/system/guest_fence_signal.h>
#include <rex/cvar.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#if defined(__SWITCH__)
#include <cstdio>
#include <initializer_list>
#endif
#if !defined(__aarch64__)
#include <intrin.h>
#endif

#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
REXCVAR_DECLARE(int32_t, mw12_shader_load_diag);
#include <rex/system/xmemory.h>


// On again (2026-10-20): the bulk copy is the per-dword path's equivalent (same values, order, release fence; runs
// split at the ring's end; packets complete before they run), so it cannot be the open-world hang of 2026-10-19 -
// the other suspect (512 MB read cache + mallinfo heap check) stays off.
REXCVAR_DEFINE_BOOL(mw12_merged_tile_buffers, true, "MW12",
                    "MW12 renderer: with merged tiles (mw12_merge_tiles), indirect buffers predicated for another tile "
                    "run in the first tile too, as its draws do (off: they were skipped in every tile, and what they "
                    "drew, parts of the world off the first tile, was missing: sky-coloured holes)");
REXCVAR_DEFINE_INT32(mw12_tile_replay, 0, "MW12",
                     "MW12 renderer, later tiles of merged predicated tiling (their draws are left out): 0 parse them "
                     "fully, 1 verify (parse, and count tile exits whose constant registers or bound shaders differ "
                     "from the state at entry), 2 skip their constant writes and shader loads (live)");
REXCVAR_DEFINE_BOOL(mw12_ring_bulk_constants, true, "MW12",
                    "MW12 renderer: constant register ranges copied in byte-swapped runs");
REXCVAR_DEFINE_BOOL(mw12_ib_fast_type2, false, "MW12",
                    "Handle unsampled indirect type-2 padding without the generic packet decoder")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_bulk_fetch_marks, false, "MW12",
                    "Mark contiguous writes to fetch registers with one bit mask per group")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(mw12_fast_plain_register_ranges, false, "MW12",
                    "Classify ordinary register packets once instead of classifying each register write")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_direct_constant_reuse, 0, "MW12",
                     "Reuse shader constant ranges: 0 off, 1 direct only, 2 all draws for verification")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_direct_consumer_verify_stride, 0, "MW12",
                    "Check inherited registers and direct indexed writes every Nth record (0: off)");
REXCVAR_DEFINE_BOOL(mw12_direct_runs, false, "MW12",
                   "Execute consecutive tagged indexed records together in indirect command buffers");
REXCVAR_DEFINE_BOOL(mw12_direct_ring_only_registers, false, "MW12",
                   "Keep indexed DMA and fetch flush register updates on the ring thread");
#if defined(__SWITCH__)
extern "C" uint32_t RexSwitchCurrentThreadHandle();
extern "C" uint64_t RexSwitchThreadCpuNs(uint32_t handle);

REXCVAR_DEFINE_INT32(mw12_direct_ib_trace_words, 0, "MW12",
                     "Frame trace: collect boundary signatures and inclusive thread CPU for IBs of this length")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(mw12_ib_shape_dump, 0, "MW12",
                     "Capture eight swaps of indirect-buffer packet headers on a new positive value")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
using namespace rex::graphics;

namespace {

#if defined(__SWITCH__)
constexpr uint32_t kIbShapeFrames = 8;
constexpr size_t kIbShapeMaxWords = 2'500'000;
constexpr char kIbShapePath[] = "sdmc:/switch/mw12/logs/ib_shape.bin";

// This state is owned by the command-stream thread.
struct IbShapeCapture {
  std::vector<uint32_t> words;
  int32_t request = 0;
  uint32_t frame = 0;
  uint32_t first_frame = 0;
  uint32_t next_id = 0;
  uint32_t parent = 0;
  uint32_t packet_offset = 0;
  uint32_t dropped = 0;
  bool active = false;

  void Append(std::initializer_list<uint32_t> record) {
    if (words.size() + record.size() <= kIbShapeMaxWords) {
      words.insert(words.end(), record);
    } else {
      ++dropped;
    }
  }

  void Swap() {
    ++frame;
    const int32_t current_request = REXCVAR_GET(mw12_ib_shape_dump);
    const bool requested = current_request > 0 && current_request != request;
    request = current_request;
    if (active && frame == first_frame + kIbShapeFrames) {
      const uint32_t header[] = {0x3242494D, first_frame, kIbShapeFrames, dropped};
      bool wrote = false;
      if (auto* file = std::fopen(kIbShapePath, "wb")) {
        wrote = std::fwrite(header, sizeof(uint32_t), 4, file) == 4 &&
                std::fwrite(words.data(), sizeof(uint32_t), words.size(), file) == words.size();
        wrote = std::fclose(file) == 0 && wrote;
      }
      if (wrote) {
        REXLOG_INFO("[mw12r] IB shape capture: {} words, {} dropped, {}", words.size(), dropped, kIbShapePath);
      } else {
        REXLOG_ERROR("[mw12r] IB shape capture: failed to write {}", kIbShapePath);
      }
      std::vector<uint32_t>().swap(words);
      active = false;
    } else if (!active && !parent && requested) {
      first_frame = frame;
      dropped = 0;
      next_id = 0;
      words.reserve(kIbShapeMaxWords);
      active = true;
    }
  }
};

thread_local IbShapeCapture ib_shape;
#endif

// Constant ranges of SET_CONSTANT / LOAD_ALU_CONSTANT by type.
constexpr uint32_t kConstantBases[] = {
    0x4000,  // ALU (float) constants
    0x4800,  // fetch constants
    0x4900,  // boolean constants
    0x4908,  // loop constants
    0x2000,  // registers
};

uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

}  // namespace

uint32_t CommandStream::Cursor::Read() {
  const uint32_t value = __builtin_bswap32(base[position]);
  position = (position + 1) & mask;
  return value;
}

CommandStream::CommandStream(rex::memory::Memory* memory, Listener* listener)
    : memory_(memory), listener_(listener) {}

void CommandStream::SetRegister(uint32_t index, uint32_t value, bool from_stream) {
  if (index >= kRegisterCount) {
    return;
  }
  if (!from_stream && index >= 0x4000 && index < 0x4800) {
    mmio_alu_writes_.store(true, std::memory_order_release);
  }
  std::atomic_ref<uint32_t>(registers_[index]).store(value, std::memory_order_release);
  ++stats_.register_writes;
  if (track_written_ && from_stream && (index < 0x4000 || index >= 0x4800)) {
    MarkWritten(index);
  }
  if (index >= 0x4000 && index < 0x4800) {
    ++stats_.constant_writes;
    ++stats_.constant_runs;
    const uint32_t bank = index >= 0x4400;
    if (from_stream && alu_reuse_mode_) alu_writes_[bank] |= uint64_t(1) << ((index & 0x3ff) / 16);
    ++constant_writes_[bank];  // ALU constants: vertex c0-c255, then pixel c0-c255
    constant_extent_[bank] = std::max(constant_extent_[bank], ((index & 0x3FF) >> 2) + 1);
    return;
  }
  if (index >= 0x4800 && index < 0x4900) {
    ++stats_.fetch_writes;
    ++fetch_writes_;  // texture and vertex fetch constants
    return;
  }
  if (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) {
    // Scratch registers enabled in SCRATCH_UMSK are mirrored to memory: D3D's fences.
    const uint32_t scratch = index - XE_GPU_REG_SCRATCH_REG0;
    if (registers_[XE_GPU_REG_SCRATCH_UMSK] & (1u << scratch)) {
      const uint32_t address = registers_[XE_GPU_REG_SCRATCH_ADDR] + scratch * 4;
      if (from_stream && Traced(address, 4)) {
        std::string line;
        for (uint32_t i = history_.size() - 12; i < history_.size(); ++i) {
          const HistoryEntry& entry = history_[(history_position_ + i) % history_.size()];
          line += fmt::format(" {:02X}:{:08X}", entry.opcode, entry.first);
        }
        REXLOG_INFO("[trace] scratch {} = {:08X} after packets{}", scratch, value, line);
      }
      if (!from_stream || !listener_->DeferScratchWrite(address | 2 /* 8-in-32 */, value)) {
        const uint32_t swapped = __builtin_bswap32(value);
        std::memcpy(memory_->TranslatePhysical(address), &swapped, 4);
        rex::system::GuestFenceProgress();
      }
    }
  } else if (index == XE_GPU_REG_COHER_STATUS_HOST) {
    // A coherency request: the stream is coherent by construction, the next WAIT_REG_MEM on this
    // register sees it done.
    std::atomic_ref<uint32_t>(registers_[index]).store(value | 0x80000000u, std::memory_order_release);
  }
}

uint32_t CommandStream::ExecuteRing(uint32_t ring_base, uint32_t ring_dwords, uint32_t read,
                                    uint32_t write) {
  Cursor cursor{memory_->TranslatePhysical<const uint32_t*>(ring_base), ring_dwords - 1, read,
                write & (ring_dwords - 1)};
  ring_mask_ = ring_dwords - 1;
  published_ = read;
  while (cursor.Pending() && !stopping_.load(std::memory_order_relaxed)) {
    packet_start_ = cursor.position;
    if (!ExecutePacket(cursor)) {
      break;  // partial packet: the rest comes with the next write pointer update
    }
    if (((cursor.position - published_) & ring_mask_) >= read_pointer_step_) {
      published_ = cursor.position;
      listener_->OnReadPointer(published_);
    }
  }
  return cursor.position;
}

void CommandStream::ExecuteIndirect(uint32_t guest_address, uint32_t dwords) {
  if (!dwords || indirect_depth_ > 4) {
    return;
  }
  ++stats_.indirect_buffers;
  ++indirect_depth_;
  const bool trace_ib = dwords >= 1024 && rex::trace::Active();
#if defined(__SWITCH__)
  const bool capture_boundary =
      trace_ib && dwords == uint32_t(REXCVAR_GET(mw12_direct_ib_trace_words));
  const auto record_boundary = [&](uint8_t phase) {
    const auto signature = [&](uint32_t begin, uint32_t end) {
      uint32_t value = 2166136261u;
      for (uint32_t reg = begin; reg < end; ++reg) {
        value = (value ^ ReadRegister(reg)) * 16777619u;
      }
      return value;
    };
    // Diagnostic signatures only. They cannot authorize reuse of draw state.
    rex::trace::detail::Record(rex::trace::kMark, phase, signature(0x2000, 0x2400),
                               signature(0x4000, 0x4900));
    rex::trace::detail::Record(rex::trace::kMark, phase, replay_shader_[0], replay_shader_[1]);
    rex::trace::detail::Record(rex::trace::kMark, phase, uint32_t(bin_select_), uint32_t(bin_select_ >> 32));
    rex::trace::detail::Record(rex::trace::kMark, phase, uint32_t(bin_mask_), uint32_t(bin_mask_ >> 32));
  };
  uint32_t handle = 0;
  uint64_t cpu_start = 0;
  uint64_t draw_start = 0;
  if (capture_boundary) {
    record_boundary('S');
    handle = RexSwitchCurrentThreadHandle();
    draw_start = stats_.draws;
    if (handle) cpu_start = RexSwitchThreadCpuNs(handle);
  }
#endif
  if (trace_ib) {
    rex::trace::detail::Record(rex::trace::kMark, 'R', guest_address, dwords);
  }
#if defined(__SWITCH__)
  const uint32_t parent = ib_shape.parent;
  const bool captured = ib_shape.active;
  if (captured) {
    const uint32_t id = ++ib_shape.next_id;
    ib_shape.Append({1, ib_shape.frame, id, parent, ib_shape.packet_offset, guest_address, dwords});
    ib_shape.parent = id;
  }
#endif
  // Not a ring: a mask of all ones never wraps.
  Cursor cursor{memory_->TranslatePhysical<const uint32_t*>(guest_address), ~0u, 0, dwords, guest_address};
  bool direct_runs = direct_runs_ && !packet_sampling_;
#if defined(__SWITCH__)
  direct_runs &= !captured;
#endif
  while (cursor.position < dwords && !stopping_.load(std::memory_order_relaxed)) {
    if (direct_runs) {
      ExecuteDirectRun(cursor);
      if (cursor.position >= dwords || stopping_.load(std::memory_order_relaxed)) break;
    }
    if (!ExecutePacket(cursor)) {
      REXLOG_WARN("[mw12r] indirect buffer {:08X}: truncated packet at dword {} of {}",
                  guest_address, cursor.position, dwords);
      break;
    }
  }
#if defined(__SWITCH__)
  if (captured) {
    if (ib_shape.active) {
      ib_shape.Append({3, ib_shape.parent});
    }
    ib_shape.parent = parent;
  }
#endif
  if (trace_ib && rex::trace::Active()) {
    rex::trace::detail::Record(rex::trace::kMark, 'r', guest_address, cursor.position);
  }
#if defined(__SWITCH__)
  if (capture_boundary && rex::trace::Active()) {
    const uint64_t cpu_end = handle ? RexSwitchThreadCpuNs(handle) : 0;
    const uint32_t cpu_us = cpu_start && cpu_end >= cpu_start
                                ? uint32_t((cpu_end - cpu_start) / 1000)
                                : UINT32_MAX;
    rex::trace::detail::Record(rex::trace::kMark, 'C', cpu_us, uint32_t(stats_.draws - draw_start));
    record_boundary('s');
  }
#endif
  --indirect_depth_;
}

namespace {
inline uint64_t PacketTicks() {
#if defined(__aarch64__)
  uint64_t v;
  asm volatile("mrs %0, cntpct_el0" : "=r"(v));  // cntvct_el0 traps on Horizon (nir45 crashed at boot); libnx reads this one
  return v;
#else
  return __rdtsc();
#endif
}
}  // namespace

uint64_t RingTicks() { return PacketTicks(); }

void CommandStream::ExecuteDirectRun(Cursor& cursor) {
  // Stop before the next timed packet, keeping its profile interval and ordinal.
  constexpr uint32_t kFixedHeaderMask = 0xC000FFFFu;
  uint32_t draws = 0;
  while (cursor.Pending() && (packet_sample_counter_ + 1) % kPacketSampleEvery != 0 &&
         !stopping_.load(std::memory_order_relaxed)) {
    const uint32_t header = __builtin_bswap32(cursor.base[cursor.position]);
    if ((header & kFixedHeaderMask) != direct::IndexedHeader(1)) break;
    const uint32_t payload = ((header >> 16) & 0x3FFFu) + 1;
    if (payload < direct::kIndexedFixedWords || cursor.Pending() < payload + 1) break;
    cursor.Skip(1);
    Cursor data = cursor;
    cursor.Skip(payload);
    ++packet_sample_counter_;
    ++packet_profile_.count[3 + direct::kIndexedOpcode];
    ++stats_.packets;
    if (!draws) listener_->OnDirectRun(true);
    ++draws;
    ExecuteDirectIndexed(data, header, payload);
  }
  if (draws) {
    listener_->OnDirectRun(false);
    ++direct_run_count_;
    direct_run_draws_ += draws;
    direct_run_max_ = std::max(direct_run_max_, draws);
  }
}

bool CommandStream::ExecutePacket(Cursor& cursor) {
  const uint32_t header = cursor.Pending() ? __builtin_bswap32(cursor.base[cursor.position]) : 0;
#if defined(__SWITCH__)
  if (ib_shape.active) {
    ib_shape.packet_offset = cursor.position * sizeof(uint32_t);
    if (ib_shape.parent) {
      ib_shape.Append({5, ib_shape.parent, ib_shape.packet_offset, header});
    }
  }
#endif
  const uint32_t kind = header >> 30 == 3 ? 3 + ((header >> 8) & 0x7F) : header >> 30;
  ++packet_profile_.count[kind];
  // Top-level packets are sampled; a sampled one times everything under it (its indirect buffers' packets).
  const bool top = !packet_sampling_;
  if (top && ++packet_sample_counter_ % kPacketSampleEvery != 0) {
    if (kind == 2 && ib_fast_type2_ && indirect_depth_) {
      cursor.Skip(1);
      ++stats_.packets;
      return true;
    }
    if (kind == 3 + direct::kIndexedOpcode && (header & 0xffu) == direct::kIndexedTag) {
      const uint32_t payload = ((header >> 16) & 0x3FFFu) + 1;
      if (payload >= direct::kIndexedFixedWords && cursor.Pending() >= payload + 1) {
        cursor.Skip(1);
        Cursor data = cursor;
        cursor.Skip(payload);
        ++stats_.packets;
        ExecuteDirectIndexed(data, header, payload);
        return true;
      }
    }
    return ExecutePacketInner(cursor);
  }
  packet_sampling_ = true;
  const uint64_t outer_children = packet_child_ticks_;
  packet_child_ticks_ = 0;
  const uint64_t start = PacketTicks();
  const bool done = ExecutePacketInner(cursor);
  const uint64_t elapsed = PacketTicks() - start;
  packet_profile_.ticks[kind] += elapsed > packet_child_ticks_ ? elapsed - packet_child_ticks_ : 0;
  packet_child_ticks_ = outer_children + elapsed;
  if (top) {
    packet_sampling_ = false;
    packet_child_ticks_ = 0;
  }
  return done;
}

bool CommandStream::ExecutePacketInner(Cursor& cursor) {
  const uint32_t header = __builtin_bswap32(cursor.base[cursor.position]);
  uint32_t payload;
  switch (header >> 30) {
    case 0:
      payload = header ? ((header >> 16) & 0x3FFF) + 1 : 0;
      break;
    case 1:
      payload = 2;
      break;
    case 2:
      payload = 0;
      break;
    default:
      payload = ((header >> 16) & 0x3FFF) + 1;
      break;
  }
  if (cursor.Pending() < payload + 1) {
    return false;
  }
  cursor.Skip(1);
  Cursor data = cursor;
  cursor.Skip(payload);
  ++stats_.packets;
  if (!header) {
    return true;
  }
  switch (header >> 30) {
    case 0: {
      // Type 0: payload registers from index, or all into the same one.
      const uint32_t index = header & 0x7FFF;
      if (skip_replay_ && IsConstantRange(index, payload) && !((header >> 15) & 1)) {
        stats_.later_tile_constant_dwords += payload;  // a later tile's replay (UpdateLaterTile)
        break;
      }
      if ((header >> 15) & 1) {
        for (uint32_t i = 0; i < payload; ++i) {
          StreamWriteRegister(index, data.Read());
        }
      } else {
        WriteRegisterRange(index, data, payload);
      }
      break;
    }
    case 1: {
      const uint32_t first = data.Read();
      const uint32_t second = data.Read();
      StreamWriteRegister(header & 0x7FF, first);
      StreamWriteRegister((header >> 11) & 0x7FF, second);
      break;
    }
    case 2:
      break;
    default:
      ExecuteType3(data, header, payload);
      break;
  }
  return true;
}

void CommandStream::CountAluWrites(uint32_t bank, uint32_t first, uint32_t count) {
  const uint32_t end = first + count;
  if (alu_reuse_mode_) alu_writes_[bank] |= AluMask(first / 4, (end + 3) / 4);
  stats_.constant_writes += count;
  ++stats_.constant_runs;
  constant_writes_[bank] += count;
  constant_extent_[bank] = std::max(constant_extent_[bank], (end + 3) / 4);
}

void CommandStream::CountConstantWrites(uint32_t first, uint32_t count) {
  const uint32_t end = first + count;
  for (uint32_t bank = 0; bank < 2; ++bank) {
    const uint32_t low = 0x4000 + bank * 0x400, high = low + 0x400;
    const uint32_t a = std::max(first, low), b = std::min(end, high);
    if (b > a) {
      CountAluWrites(bank, a - low, b - a);
    }
  }
  const uint32_t a = std::max(first, 0x4800u), b = std::min(end, 0x4900u);
  if (b > a) {
    stats_.fetch_writes += b - a;
    fetch_writes_ += b - a;
    if (track_written_) {
      if (bulk_fetch_marks_) {
        MarkWrittenRange(a, b);
      } else {
        for (uint32_t index = a; index < b; ++index) {
          MarkWritten(index);
        }
      }
    }
  }
  stats_.register_writes += count;
}

void CommandStream::MarkWrittenRange(uint32_t first, uint32_t end) {
  for (uint32_t index = first; index < end;) {
    const uint32_t group = index >> 6;
    const uint32_t offset = index & 63;
    const uint32_t length = std::min(end - index, 64 - offset);
    const uint64_t mask = (UINT64_MAX >> (64 - length)) << offset;
    uint64_t additions = mask & ~written_bits_[group];
    written_bits_[group] |= mask;
    if (additions == mask) {
      auto* output = written_.data() + written_count_;
      std::iota(output, output + length, index);
      written_count_ += length;
    } else {
      while (additions) {
        written_[written_count_++] = (group << 6) + uint32_t(__builtin_ctzll(additions));
        additions &= additions - 1;
      }
    }
    index += length;
  }
}

void CommandStream::CopyConstantRange(uint32_t first, Cursor& data, uint32_t count, bool bulk) {
  if (!bulk) {
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t value = data.Read();
      registers_[first + i] = value;
    }
  } else {
    // Copied in runs that do not cross the ring's end (at most two), each a plain byte-swapping loop the compiler
    // turns into vector code (a Read() per dword, with its wrap mask, kept it scalar; the ring thread parses ~250k
    // register writes a frame, most of them constants).
    uint32_t* dst = &registers_[first];
    uint32_t left = count;
    while (left) {
      // Up to the ring's end; a cursor with mask ~0 (indirect buffer) never wraps (and mask + 1 would be 0).
      const uint32_t run = data.mask == ~0u ? left : std::min(left, data.mask - data.position + 1u);
      const uint32_t* src = data.base + data.position;
      for (uint32_t i = 0; i < run; ++i) {
        dst[i] = __builtin_bswap32(src[i]);
      }
      dst += run;
      left -= run;
      data.Skip(run);
    }
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void CommandStream::StorePlainRegister(uint32_t index, uint32_t value, bool forward) {
  std::atomic_ref<uint32_t>(registers_[index]).store(value, std::memory_order_release);
  ++stats_.register_writes;
  if (track_written_) {
    if (forward) MarkWritten(index);
    else ++direct_ring_only_writes_;
  }
}

void CommandStream::StorePlainRegisterRange(uint32_t first, Cursor& data, uint32_t count) {
  const uint32_t end = first + count;
  for (uint32_t index = first; index < end;) {
    const uint32_t left = end - index;
    const uint32_t run = data.mask == ~0u ? left : std::min(left, data.mask - data.position + 1u);
    const uint32_t* source = data.base + data.position;
    for (uint32_t i = 0; i < run; ++i) {
      std::atomic_ref<uint32_t>(registers_[index + i]).store(__builtin_bswap32(source[i]),
                                                          std::memory_order_release);
    }
    data.Skip(run);
    index += run;
  }
  stats_.register_writes += count;
  if (track_written_) MarkWrittenRange(first, end);
}

void CommandStream::WriteRegisterRange(uint32_t first, Cursor& data, uint32_t count) {
  if (IsConstantRange(first, count)) {
    CopyConstantRange(first, data, count, REXCVAR_GET(mw12_ring_bulk_constants));
    CountConstantWrites(first, count);
    return;
  }
  if (fast_plain_register_ranges_ && count && first < kRegisterCount &&
      count <= kRegisterCount - first) {
    const uint32_t end = first + count;
    if ((end <= 0x4000 || first >= 0x4900) &&
        (end <= XE_GPU_REG_SCRATCH_REG0 || first > XE_GPU_REG_SCRATCH_REG7) &&
        (end <= XE_GPU_REG_COHER_STATUS_HOST || first > XE_GPU_REG_COHER_STATUS_HOST)) {
      StorePlainRegisterRange(first, data, count);
      return;
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    StreamWriteRegister(first + i, data.Read());
  }
}

void CommandStream::WriteRegisterRangeFromMemory(uint32_t first, uint32_t guest_address,
                                                 uint32_t count) {
  const auto* source = memory_->TranslatePhysical<const uint32_t*>(guest_address);
  if (IsConstantRange(first, count)) {
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t value = __builtin_bswap32(source[i]);
      registers_[first + i] = value;
    }
    std::atomic_thread_fence(std::memory_order_release);
    CountConstantWrites(first, count);
    return;
  }
  for (uint32_t i = 0; i < count; ++i) {
    StreamWriteRegister(first + i, __builtin_bswap32(source[i]));
  }
}

uint32_t CommandStream::ConstantRangeBase(uint32_t type) const {
  return type < std::size(kConstantBases) ? kConstantBases[type] : UINT32_MAX;
}

bool CommandStream::Compare(uint32_t function, uint32_t value, uint32_t reference) const {
  switch (function & 0x7) {
    case 0:
      return false;
    case 1:
      return value < reference;
    case 2:
      return value <= reference;
    case 3:
      return value == reference;
    case 4:
      return value != reference;
    case 5:
      return value >= reference;
    case 6:
      return value > reference;
    default:
      return true;
  }
}

uint32_t CommandStream::ReadGuest(uint32_t address_and_endian) const {
  uint32_t value;
  std::memcpy(&value, memory_->TranslatePhysical(address_and_endian & ~3u), 4);
  return xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
}

void CommandStream::WriteGuest(uint32_t address_and_endian, uint32_t value) {
  if (listener_->DeferGuestWrite(address_and_endian, value)) {
    return;
  }
  const uint32_t stored = xenos::GpuSwap(value, xenos::Endian(address_and_endian & 3));
  std::memcpy(memory_->TranslatePhysical(address_and_endian & ~3u), &stored, 4);
}

void CommandStream::ExecuteDirectIndexed(Cursor& data, uint32_t header, uint32_t count) {
  const uint32_t packet_offset = data.position - 1;
  const uint64_t vs_high = data.Read();
  const uint64_t vs = (vs_high << 32) | data.Read();
  const uint64_t ps_high = data.Read();
  const uint64_t ps = (ps_high << 32) | data.Read();
  const uint32_t fetch = data.Read();
  const uint32_t state = data.Read();
  if ((state & 0x7ffu) ||
      count != direct::kIndexedFixedWords + 16 * (std::popcount(vs) + std::popcount(ps)) +
                   6 * std::popcount(fetch) + std::popcount(state)) {
    REXLOG_ERROR("[direct] invalid indexed record");
    return;
  }
  rex::trace::Point(rex::trace::kMark, header, data.ib_address);
  constexpr uint32_t checked_ranges[][2] = {{0x2000, 0x2400}, {0x4000, 0x4900}, {0x5000, 0x5003}};
  std::vector<uint32_t> expected;
  uint32_t expected_tail[4];
  if (const int32_t stride = REXCVAR_GET(mw12_direct_consumer_verify_stride); stride > 0) {
    if (++direct_verify_counter_ >= uint32_t(stride)) {
      direct_verify_counter_ = 0;
      expected.resize(0x5003);
      for (const auto& range : checked_ranges) {
        for (uint32_t index = range[0]; index < range[1]; ++index) expected[index] = ReadRegister(index);
      }
      Cursor input = data;
      const auto written_groups = [&](uint64_t mask, uint32_t first, uint32_t width, bool skip) {
        for (uint32_t group = 0; group < 64; ++group) {
          if (!(mask & (UINT64_C(1) << (63 - group)))) continue;
          for (uint32_t word = 0; word < width; ++word) {
            const uint32_t value = input.Read();
            if (!skip) expected[first + group * width + word] = value;
          }
        }
      };
      written_groups(vs, 0x4000, 16, skip_replay_);
      written_groups(ps, 0x4400, 16, skip_replay_);
      written_groups(uint64_t(fetch) << 32, 0x4800, 6, skip_replay_);
      if (fetch) {
        expected[0x5000] = 0;
        expected[0x5001] = 0x00025000;
        expected[0x5002] = 0;
      }
      written_groups(uint64_t(state) << 32, 0x2280, 1, false);
      expected[0x2102] = input.Read();
      for (uint32_t& word : expected_tail) word = input.Read();
    }
  }
  const bool bulk_alu = (vs || ps) && !skip_replay_ && REXCVAR_GET(mw12_ring_bulk_constants);
  const auto apply = [&](uint64_t mask, uint32_t first, uint32_t stride) {
    const bool fetch_registers = first == 0x4800;
    const bool alu_registers = first == 0x4000 || first == 0x4400;
    while (mask) {
      const uint32_t start = std::countl_zero(mask);
      const uint32_t run = std::countl_one(mask << start);
      const uint32_t base = first + stride * start;
      const uint32_t words = stride * run;
      if (skip_replay_ && (alu_registers || fetch_registers)) {
        stats_.later_tile_constant_dwords += words;
        data.Skip(words);
      } else if (alu_registers) {
        CopyConstantRange(base, data, words, bulk_alu);
        CountAluWrites(first == 0x4400, base - first, words);
        stats_.register_writes += words;
      } else {
        // The validated masks cover only the fetch bank and ordinary draw-state registers.
        StorePlainRegisterRange(base, data, words);
        if (fetch_registers) {
          stats_.fetch_writes += words;
          fetch_writes_ += words;
        }
      }
      const uint32_t end = start + run;
      mask &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
    }
  };
  apply(vs, 0x4000, 16);
  apply(ps, 0x4400, 16);
  apply(uint64_t(fetch) << 32, 0x4800, 6);
  if (fetch) {
    StorePlainRegister(XE_GPU_REG_SHADER_CONSTANT_FLUSH_FETCH_0, 0, !direct_drop_ring_only_);
    StorePlainRegister(XE_GPU_REG_SHADER_CONSTANT_FLUSH_FETCH_1, 0x00025000, !direct_drop_ring_only_);
    StorePlainRegister(XE_GPU_REG_SHADER_CONSTANT_FLUSH_FETCH_2, 0, !direct_drop_ring_only_);
  }
  apply(uint64_t(state) << 32, 0x2280, 1);
  StorePlainRegister(XE_GPU_REG_VGT_INDX_OFFSET, data.Read());
  if (!expected.empty()) {
    uint32_t mismatches = 0;
    uint32_t first_mismatch = 0;
    for (const auto& range : checked_ranges) {
      for (uint32_t index = range[0]; index < range[1]; ++index) {
        if (expected[index] != ReadRegister(index)) {
          if (!mismatches) first_mismatch = index;
          ++mismatches;
        }
      }
    }
    REXLOG_INFO("[direct] indexed consumer comparison: {} register differences, first {:04X}, skip replay {}",
                mismatches, first_mismatch, skip_replay_);
  }
  // Apply the same bin predicate used by the original DRAW_INDX.
  bool run = (bin_select_ & bin_mask_) != 0;
  if (!run && InMergedFirstTile()) {
    reg::RB_MODECONTROL mode;
    mode.value = registers_[XE_GPU_REG_RB_MODECONTROL];
    run = mode.edram_mode != xenos::EdramMode::kCopy && (bin_mask_ & 0xFFFFFFFFull) != 0;
  }
  if (run) {
    const uint32_t viz = data.Read();
    ExecuteDraw<true>(data, 3, viz, packet_offset, expected.empty() ? nullptr : expected_tail);
  }
}

void CommandStream::ExecuteType3(Cursor& data, uint32_t header, uint32_t count) {
  const uint32_t opcode = (header >> 8) & 0x7F;
  if (opcode == direct::kIndexedOpcode && (header & 0xff) == direct::kIndexedTag &&
      count >= direct::kIndexedFixedWords) {
    ExecuteDirectIndexed(data, header, count);
    return;
  }
  if (opcode == direct::kAluOpcode && (header & (0xffu ^ direct::kAluBankBit)) == direct::kAluTag &&
      count >= 2) {
    const uint64_t high = data.Read();
    uint64_t mask = (high << 32) | data.Read();
    if (!mask || count != 2u + 16u * std::popcount(mask)) {
      REXLOG_ERROR("[direct] invalid ALU record");
      return;
    }
    rex::trace::Point(rex::trace::kMark, header, data.ib_address);
    if (skip_replay_) {
      stats_.later_tile_constant_dwords += count - 2;
      return;
    }
    const uint32_t bank = (header & direct::kAluBankBit) != 0;
    const uint32_t first = 0x4000 + bank * 0x400;
    const bool bulk_alu = REXCVAR_GET(mw12_ring_bulk_constants);
    while (mask) {
      const uint32_t start = std::countl_zero(mask);
      const uint32_t run = std::countl_one(mask << start);
      CopyConstantRange(first + 16 * start, data, 16 * run, bulk_alu);
      CountAluWrites(bank, 16 * start, 16 * run);
      stats_.register_writes += 16 * run;
      const uint32_t end = start + run;
      mask &= end == 64 ? 0 : (uint64_t(1) << (64 - end)) - 1;
    }
    return;
  }
  history_[history_position_++ % history_.size()] = {
      opcode, count ? __builtin_bswap32(data.base[data.position]) : 0};
  // Predicated packets run only for the selected bins (never a predicated swap). In the first tile of merged
  // predicated tiling the draws of every bin run too (the objects of the other tiles are drawn in the first one),
  // but not the rest: the other tiles' window offsets and resolves are predicated packets as well, and running them
  // left the first tile's resolves at another tile's window offset (an empty rectangle) and repeated them.
  if (header & 1) {
    bool run = opcode != xenos::PM4_XE_SWAP && (bin_select_ & bin_mask_) != 0;
    if (!run && (opcode == xenos::PM4_DRAW_INDX || opcode == xenos::PM4_DRAW_INDX_2) && InMergedFirstTile()) {
      reg::RB_MODECONTROL mode;
      mode.value = registers_[XE_GPU_REG_RB_MODECONTROL];
      run = mode.edram_mode != xenos::EdramMode::kCopy && (bin_mask_ & 0xFFFFFFFFull) != 0;
    }
    // A buffer of commands for another tile only: its draws are needed in the merged first tile as well (the later
    // tiles' replays are left out), or nothing draws them.
    if (!run && (opcode == xenos::PM4_INDIRECT_BUFFER || opcode == xenos::PM4_INDIRECT_BUFFER_PFD) &&
        InMergedFirstTile() && (bin_mask_ & 0xFFFFFFFFull) != 0 && REXCVAR_GET(mw12_merged_tile_buffers)) {
      run = true;
      ++stats_.merged_tile_buffers;
    }
    if (!run) {
      return;
    }
  }
  switch (opcode) {
    case xenos::PM4_NOP:
    case xenos::PM4_ME_INIT:
    case xenos::PM4_INVALIDATE_STATE:
    case xenos::PM4_CONTEXT_UPDATE:
    case xenos::PM4_WAIT_FOR_IDLE:
      break;
    case xenos::PM4_INTERRUPT: {
      const uint32_t cpu_mask = data.Read();
      for (uint32_t cpu = 0; cpu < 6; ++cpu) {
        if (cpu_mask & (1u << cpu)) {
          listener_->OnInterrupt(1, cpu);
        }
      }
      break;
    }
    case xenos::PM4_XE_SWAP: {
      data.Read();  // 'SWAP'
      const uint32_t frontbuffer = data.Read();
      const uint32_t width = data.Read();
      const uint32_t height = data.Read();
      listener_->OnSwap(frontbuffer, width, height);
      const uint32_t swap = counter_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (direct_run_count_ && swap % 150 == 0) {
        REXLOG_INFO("[direct] indexed runs: {} records in {} runs, longest {}", direct_run_draws_,
                    direct_run_count_, direct_run_max_);
        direct_run_count_ = direct_run_draws_ = 0;
        direct_run_max_ = 0;
      }
      ib_fast_type2_ = REXCVAR_GET(mw12_ib_fast_type2);
      bulk_fetch_marks_ = REXCVAR_GET(mw12_bulk_fetch_marks);
      fast_plain_register_ranges_ = REXCVAR_GET(mw12_fast_plain_register_ranges);
      direct_runs_ = REXCVAR_GET(mw12_direct_runs);
      direct_drop_ring_only_ = REXCVAR_GET(mw12_direct_ring_only_registers);
      if (direct_ring_only_writes_ && swap % 150 == 0) {
        REXLOG_INFO("[direct] omitted {} ring-only dirty marks", direct_ring_only_writes_);
        direct_ring_only_writes_ = 0;
      }
      const int32_t alu_mode = std::clamp(REXCVAR_GET(mw12_direct_constant_reuse), 0, 2);
      if (alu_mode && !alu_reuse_mode_) alu_writes_[0] = alu_writes_[1] = UINT64_MAX;
      if (alu_mode != alu_reuse_mode_) {
        REXLOG_INFO("[direct] constant reuse mode {} (MMIO ALU writes: {})", alu_mode, HasMmioAluWrites());
      }
      alu_reuse_mode_ = alu_mode;
#if defined(__SWITCH__)
      ib_shape.Swap();
#endif
      break;
    }
    case xenos::PM4_INDIRECT_BUFFER:
    case xenos::PM4_INDIRECT_BUFFER_PFD: {
      const uint32_t address = data.Read() & 0x1FFFFFFF;
      const uint32_t dwords = data.Read() & 0xFFFFF;
      ExecuteIndirect(address, dwords);
      break;
    }
    case xenos::PM4_WAIT_REG_MEM:
      WaitRegMem(data);
      break;
    case xenos::PM4_REG_RMW: {
      const uint32_t info = data.Read();
      const uint32_t and_mask = data.Read();
      const uint32_t or_mask = data.Read();
      uint32_t value = ReadRegister(info & 0x1FFF);
      value &= (info >> 31) & 1 ? ReadRegister(and_mask & 0x1FFF) : and_mask;
      value |= (info >> 30) & 1 ? ReadRegister(or_mask & 0x1FFF) : or_mask;
      StreamWriteRegister(info & 0x1FFF, value);
      break;
    }
    case xenos::PM4_REG_TO_MEM: {
      const uint32_t index = data.Read();
      const uint32_t address = data.Read();
      WriteGuest(address, ReadRegister(index));
      break;
    }
    case xenos::PM4_MEM_WRITE: {
      uint32_t address = data.Read();
      for (uint32_t i = 1; i < count; ++i, address += 4) {
        WriteGuest(address, data.Read());
      }
      break;
    }
    case xenos::PM4_COND_WRITE: {
      const uint32_t info = data.Read();
      const uint32_t poll = data.Read();
      const uint32_t reference = data.Read();
      const uint32_t mask = data.Read();
      const uint32_t target = data.Read();
      const uint32_t value = data.Read();
      const uint32_t current = info & 0x10 ? ReadGuest(poll) : ReadRegister(poll);
      if (Compare(info, current & mask, reference)) {
        if (info & 0x100) {
          WriteGuest(target, value);
        } else {
          StreamWriteRegister(target, value);
        }
      }
      break;
    }
    case xenos::PM4_EVENT_WRITE: {
      StreamWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, data.Read() & 0x3F);
      break;
    }
    case xenos::PM4_EVENT_WRITE_SHD: {
      // A fence: the value (or the vblank counter) is written once everything before it is done.
      const uint32_t initiator = data.Read();
      const uint32_t address = data.Read();
      const uint32_t value = data.Read();
      StreamWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
      WriteGuest(address, (initiator >> 31) & 1 ? counter_.load(std::memory_order_relaxed) : value);
      break;
    }
    case xenos::PM4_EVENT_WRITE_EXT: {
      // Screen extents of the previous draws: report the whole screen.
      const uint32_t initiator = data.Read();
      const uint32_t address = data.Read() & ~3u;
      StreamWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
      const uint16_t extents[] = {0, uint16_t(8192 >> 3), 0, uint16_t(8192 >> 3), 0, 1};
      auto* target = memory_->TranslatePhysical<uint16_t*>(address);
      for (size_t i = 0; i < std::size(extents); ++i) {
        target[i] = __builtin_bswap16(extents[i]);
      }
      break;
    }
    case xenos::PM4_EVENT_WRITE_ZPD:
      StreamWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, data.Read() & 0x3F);
      FakeOcclusionQuery();
      break;
    case xenos::PM4_DRAW_INDX: {
      const uint32_t viz = data.Read();
      ExecuteDraw(data, count - 1, viz, data.position - 2);
      break;
    }
    case xenos::PM4_DRAW_INDX_2:
      ExecuteDraw(data, count, 0, data.position - 1);
      break;
    case xenos::PM4_SET_CONSTANT: {
      const uint32_t offset_type = data.Read();
      const uint32_t base = ConstantRangeBase((offset_type >> 16) & 0xFF);
      if (base != UINT32_MAX) {
        if (skip_replay_ && IsConstantRange(base + (offset_type & 0x7FF), count - 1)) {
          stats_.later_tile_constant_dwords += count - 1;
          break;
        }
        WriteRegisterRange(base + (offset_type & 0x7FF), data, count - 1);
      }
      break;
    }
    case xenos::PM4_SET_CONSTANT2:
    case xenos::PM4_SET_SHADER_CONSTANTS: {
      const uint32_t offset_type = data.Read();
      if (skip_replay_ && IsConstantRange(offset_type & 0xFFFF, count - 1)) {
        stats_.later_tile_constant_dwords += count - 1;
        break;
      }
      WriteRegisterRange(offset_type & 0xFFFF, data, count - 1);
      break;
    }
    case xenos::PM4_LOAD_ALU_CONSTANT: {
      const uint32_t address = data.Read() & 0x3FFFFFFF;
      const uint32_t offset_type = data.Read();
      const uint32_t dwords = data.Read() & 0xFFF;
      const uint32_t base = ConstantRangeBase((offset_type >> 16) & 0xFF);
      if (base != UINT32_MAX) {
        if (skip_replay_ && IsConstantRange(base + (offset_type & 0x7FF), dwords)) {
          stats_.later_tile_constant_dwords += dwords;
          break;
        }
        WriteRegisterRangeFromMemory(base + (offset_type & 0x7FF), address, dwords);
      }
      break;
    }
    case xenos::PM4_IM_LOAD: {
      const uint32_t address_type = data.Read();
      const uint32_t start_size = data.Read();
      const uint32_t address = address_type & ~3u;
      if (skip_replay_) {
        ++stats_.later_tile_shader_loads;
        break;
      }
      const bool timed = REXCVAR_GET(mw12_shader_load_diag) & 1;
      const uint64_t t0 = timed ? PacketTicks() : 0;
      if (REXCVAR_GET(mw12_tile_replay) == 1) {  // the key is read by the replay verify only
        replay_shader_[(address_type & 3) != 0] =
            ReplayShaderKey(memory_->TranslatePhysical<const uint32_t*>(address), start_size & 0xFFFF, address);
      }
      ++stats_.shader_loads;
      listener_->OnShaderLoad(address_type & 3, address,
                              memory_->TranslatePhysical<const uint32_t*>(address),
                              start_size & 0xFFFF);
      if (timed) {
        stats_.shader_load_ticks[0] += PacketTicks() - t0;
      }
      break;
    }
    case xenos::PM4_IM_LOAD_IMMEDIATE: {
      const uint32_t type = data.Read();
      const uint32_t start_size = data.Read();
      const uint32_t dwords = start_size & 0xFFFF;
      if (skip_replay_) {
        ++stats_.later_tile_shader_loads;
        break;
      }
      if (dwords <= count - 2) {
        const bool timed = REXCVAR_GET(mw12_shader_load_diag) & 1;
        const uint64_t t0 = timed ? PacketTicks() : 0;
        const bool whole = data.mask == ~0u || data.position + dwords <= data.mask + 1;
        if (whole && REXCVAR_GET(mw12_tile_replay) == 1) {  // the key is read by the replay verify only
          replay_shader_[(type & 3) != 0] = ReplayShaderKey(data.base + data.position, dwords, 1);
        }
        ++stats_.shader_loads;
        // The immediate code sits in the packet itself (never across the ring's end in practice;
        // a wrapped one is skipped rather than read past the ring).
        if (whole) {
          listener_->OnShaderLoad(type & 3, 0, data.base + data.position, dwords);
        }
        if (timed) {
          stats_.shader_load_ticks[1] += PacketTicks() - t0;
        }
      }
      break;
    }
    case xenos::PM4_VIZ_QUERY: {
      // Visibility queries report "visible".
      const uint32_t info = data.Read();
      const uint32_t id = info & 0x3F;
      if (info & 0x100) {
        const uint32_t reg = id < 32 ? XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_0
                                     : XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_1;
        StreamWriteRegister(reg, ReadRegister(reg) | (1u << (id & 31)));
      }
      break;
    }
    case xenos::PM4_SET_BIN_MASK_LO:
      bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | data.Read();
      break;
    case xenos::PM4_SET_BIN_MASK_HI:
      bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (uint64_t(data.Read()) << 32);
      break;
    case xenos::PM4_SET_BIN_SELECT_LO:
      bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | data.Read();
      UpdateLaterTile();
      break;
    case xenos::PM4_SET_BIN_SELECT_HI:
      bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (uint64_t(data.Read()) << 32);
      UpdateLaterTile();
      break;
    case xenos::PM4_SET_BIN_MASK: {
      const uint64_t high = data.Read();
      bin_mask_ = (high << 32) | data.Read();
      break;
    }
    case xenos::PM4_SET_BIN_SELECT: {
      const uint64_t high = data.Read();
      bin_select_ = (high << 32) | data.Read();
      UpdateLaterTile();
      break;
    }
    default: {
      static std::atomic<uint32_t> reported{0};
      if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
        REXLOG_WARN("[mw12r] unhandled PM4 opcode {:02X} ({} dwords)", opcode, count);
      }
      break;
    }
  }
}

uint32_t CommandStream::ReplayShaderKey(const uint32_t* code, uint32_t dwords, uint32_t seed) {
  // The whole microcode hashed (FNV-1a over raw dwords): verify mode only needs "the same shader bound or not";
  // the key is worked out only when the load happens, a few hundred dwords at most.
  uint32_t hash = 2166136261u ^ seed ^ (dwords << 16);
  for (uint32_t i = 0; i < dwords; ++i) {
    hash = (hash ^ code[i]) * 16777619u;
  }
  return hash;
}

void CommandStream::UpdateLaterTile() {
  const bool later = merged_tile_pitch_ != 0 && !Untiled(bin_select_) && !Untiled(last_draw_bins_) &&
                     bin_select_ != first_tile_bins_;
  if (later != later_tile_) {
    constexpr uint32_t kFirst = 0x4000, kCount = 0x900;  // ALU and fetch constants (IsConstantRange)
    if (later) {
      const int32_t mode = REXCVAR_GET(mw12_tile_replay);
      ++stats_.later_tiles;
      later_tile_start_ = std::chrono::steady_clock::now();
      later_tile_wait_ns_ = stats_.wait_ns;
      later_tile_packets_start_ = stats_.packets;
      skip_replay_ = mode == 2;
      replay_verify_ = mode == 1;
      if (replay_verify_) {
        replay_snapshot_.assign(registers_.begin() + kFirst, registers_.begin() + kFirst + kCount);
        replay_shader_at_entry_[0] = replay_shader_[0];
        replay_shader_at_entry_[1] = replay_shader_[1];
      }
    } else {
      const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - later_tile_start_).count());
      const uint64_t waited = stats_.wait_ns - later_tile_wait_ns_;
      stats_.later_tile_ns += ns > waited ? ns - waited : 0;
      stats_.later_tile_packets += stats_.packets - later_tile_packets_start_;
      if (replay_verify_) {
        ++stats_.replay_verified;
        uint32_t differ = 0, first_differ = 0;
        for (uint32_t i = 0; i < kCount; ++i) {
          if (registers_[kFirst + i] != replay_snapshot_[i]) {
            first_differ = differ ? first_differ : kFirst + i;
            ++differ;
          }
        }
        const bool shaders = replay_shader_[0] != replay_shader_at_entry_[0] ||
                             replay_shader_[1] != replay_shader_at_entry_[1];
        if (differ) {
          ++stats_.replay_mismatch_exits;
          stats_.replay_mismatch_dwords += differ;
        }
        if (shaders) {
          ++stats_.replay_shader_mismatches;
        }
        static std::atomic<uint32_t> reported{0};
        if ((differ || shaders) && reported.fetch_add(1, std::memory_order_relaxed) < 16) {
          REXLOG_WARN("[mw12r] tile replay verify: {} constant dwords differ after the later tile (first {:04X}: "
                      "{:08X} at entry, {:08X} after), shaders vs {:08X} ps {:08X} at entry, vs {:08X} ps {:08X} after",
                      differ, first_differ, differ ? replay_snapshot_[first_differ - kFirst] : 0,
                      differ ? registers_[first_differ] : 0, replay_shader_at_entry_[0], replay_shader_at_entry_[1],
                      replay_shader_[0], replay_shader_[1]);
        }
      }
      skip_replay_ = replay_verify_ = false;
    }
    later_tile_ = later;
  }
}

bool CommandStream::InMergedFirstTile() const {
  if (!merged_tile_pitch_ || Untiled(bin_select_)) {
    return false;
  }
  // The first tile of a segment: its bin select, or a tiled one right after untiled draws (a new segment).
  return Untiled(last_draw_bins_) || bin_select_ == first_tile_bins_;
}

template <bool DirectIndexed>
void CommandStream::ExecuteDraw(Cursor& data, uint32_t count, uint32_t viz_condition, uint32_t packet_offset,
                                const uint32_t* expected_tail) {
  if (!count) {
    return;
  }
  Draw draw{};
  draw.direct_indexed = DirectIndexed;
  const auto write = [&](uint32_t index, uint32_t value) {
    if constexpr (DirectIndexed) {
      // The record thread consumes these values from Draw; MMIO and PM4
      // continue to see the canonical ring registers.
      StorePlainRegister(index, value, !direct_drop_ring_only_);
    } else {
      StreamWriteRegister(index, value);
    }
  };
  draw.viz_condition = viz_condition;
  if (data.mask == ~0u) {
    draw.ib_address = data.ib_address;
    draw.ib_dwords = data.end;
    draw.ib_offset = packet_offset;
  }
  draw.bin_select = bin_select_;
  if (Untiled(bin_select_)) {
    draw.tile = -1;
  } else {
    if (Untiled(last_draw_bins_)) {
      first_tile_bins_ = bin_select_;
    }
    draw.tile = bin_select_ == first_tile_bins_ ? 0 : 1;
  }
  last_draw_bins_ = bin_select_;
  draw.constant_writes[0] = constant_writes_[0];
  draw.constant_writes[1] = constant_writes_[1];
  draw.fetch_writes = fetch_writes_;
  draw.constant_extent[0] = constant_extent_[0];
  draw.constant_extent[1] = constant_extent_[1];
  draw.initiator = data.Read();
  write(XE_GPU_REG_VGT_DRAW_INITIATOR, draw.initiator);
  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  if (initiator.source_select == xenos::SourceSelect::kDMA && count >= 3) {
    draw.index_base = data.Read();
    draw.index_size = data.Read();
    write(XE_GPU_REG_VGT_DMA_BASE, draw.index_base);
    write(XE_GPU_REG_VGT_DMA_SIZE, draw.index_size);
  } else if (initiator.source_select != xenos::SourceSelect::kAutoIndex) {
    return;  // immediate indices: not used by the game
  }
  if constexpr (DirectIndexed) {
    if (expected_tail) {
      const bool match = initiator.source_select == xenos::SourceSelect::kDMA &&
                         draw.viz_condition == expected_tail[0] && draw.initiator == expected_tail[1] &&
                         draw.index_base == expected_tail[2] && draw.index_size == expected_tail[3] &&
                         ReadRegister(XE_GPU_REG_VGT_DRAW_INITIATOR) == expected_tail[1] &&
                         ReadRegister(XE_GPU_REG_VGT_DMA_BASE) == expected_tail[2] &&
                         ReadRegister(XE_GPU_REG_VGT_DMA_SIZE) == expected_tail[3];
      REXLOG_INFO("[direct] indexed draw dispatch comparison: {}", match ? "match" : "mismatch");
    }
  }
  reg::RB_MODECONTROL mode;
  mode.value = registers_[XE_GPU_REG_RB_MODECONTROL];
  if (mode.edram_mode == xenos::EdramMode::kCopy) {
    ++stats_.resolves;
  } else {
    ++stats_.draws;
  }
  listener_->OnDraw(draw);
}

void CommandStream::WaitRegMem(Cursor& data) {
  const uint32_t info = data.Read();
  const uint32_t poll = data.Read();
  const uint32_t reference = data.Read();
  const uint32_t mask = data.Read();
  const uint32_t wait = data.Read();
  const bool memory = (info & 0x10) != 0;
  auto current = [&]() {
    if (memory) {
      // A write of this stream still queued behind GPU work (a fence or flag the stream itself sets): on the
      // hardware the command processor waits for the pipeline to drain and the write to land; here the GPU
      // executes in submission order anyway, so the value it will write decides, and the ring goes on instead of
      // waiting for the record thread and the GPU to finish everything before it (two drains a frame).
      uint32_t stored;
      if (listener_->PendingGuestWord(poll & ~3u, &stored)) {
        return xenos::GpuSwap(stored, xenos::Endian(poll & 3));
      }
      return ReadGuest(poll);
    }
    if (poll == XE_GPU_REG_COHER_STATUS_HOST) {
      // Every coherency request is done at once (see WriteRegister).
      std::atomic_ref<uint32_t>(registers_[poll]).store(0, std::memory_order_release);
    }
    return ReadRegister(poll);
  };
  if (memory && TracedAddress()) {
    uint32_t pending = 0;
    const bool queued = listener_->PendingGuestWord(poll & ~3u, &pending);
    REXLOG_INFO("[trace] wait {:08X} fn {} ref {:08X}: value {:08X}{}", poll, info & 7, reference, current(),
                queued ? " (a queued write)" : "");
  }
  if (Compare(info, current() & mask, reference)) {
    return;
  }
  ++stats_.waits;
  rex::trace::Begin(rex::trace::kRingWaitMem, poll, reference);
  const uint64_t start = NowNs();
  const bool traced = memory && Traced(poll & ~3u, 4);
  if (traced) {
    REXLOG_INFO("[trace] ring waits on {:08X} fn {} ref {:08X}: value {:08X}", poll, info & 7, reference, current());
  }
  // Everything before this ring packet (the wait, or the indirect buffer holding it) is consumed: the
  // game may need to see that to produce the value awaited.
  if (packet_start_ != published_) {
    published_ = packet_start_;
    listener_->OnReadPointer(published_);
  }
  listener_->OnWait();
  uint64_t spins = 0;
  bool reported = false;
  while (!stopping_.load(std::memory_order_relaxed) && !Compare(info, current() & mask, reference)) {
    if (!reported && NowNs() - start > 3'000'000'000ull) {
      reported = true;
      REXLOG_WARN("[mw12r] WAIT_REG_MEM stuck >3 s: {} {:08X} function {} reference {:08X} mask {:08X} "
                  "value {:08X}",
                  memory ? "memory" : "register", poll, info & 7, reference, mask, current());
      std::string line;
      for (uint32_t i = 0; i < history_.size(); ++i) {
        const HistoryEntry& entry = history_[(history_position_ + i) % history_.size()];
        line += fmt::format(" {:02X}:{:08X}", entry.opcode, entry.first);
        if (i % 8 == 7) {
          REXLOG_WARN("[mw12r]   last packets:{}", line);
          line.clear();
        }
      }
      listener_->OnStuckWait();
    }
    // The value comes from the game's CPU threads, which may be waiting for GPU results: those are waited for
    // and applied as they complete; otherwise yield, and sleep once it takes longer.
    if (listener_->OnWaitPoll()) {
      continue;
    }
    if (++spins < 64) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(wait >= 0x100 ? 200 : 50));
    }
  }
  rex::trace::End(rex::trace::kRingWaitMem);
  const uint64_t waited = NowNs() - start;
  stats_.wait_ns += waited;
  if (traced) {
    REXLOG_INFO("[trace] ring wait on {:08X} done after {:.2f} ms: value {:08X}", poll, waited / 1e6, current());
  }
  WaitSite* site = nullptr;
  WaitSite* least = &wait_sites_[0];
  for (WaitSite& candidate : wait_sites_) {
    if (candidate.count && candidate.poll == poll && candidate.info == info) {
      site = &candidate;
      break;
    }
    if (candidate.ns < least->ns) {
      least = &candidate;
    }
  }
  if (!site) {
    site = least;
    *site = {poll, info, 0, 0, 0, 0};
  }
  site->reference = reference;
  site->mask = mask;
  ++site->count;
  site->ns += waited;
}

void CommandStream::FakeOcclusionQuery() {
  // The game's occlusion queries: D3D marks the end of a query with 0xFFFFFEED (stored big-endian)
  // and waits for the marks to be replaced by sample counts. Report a fixed number of samples, as the
  // SDK's emulation does (query_occlusion_fake_sample_count = 1000).
  struct SampleCounts {
    uint32_t total_a, total_b, zfail_a, zfail_b, zpass_a, zpass_b, stencil_fail_a, stencil_fail_b;
  };
  const uint32_t address = registers_[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR];
  if (!address) {
    return;
  }
  auto* counts = memory_->TranslatePhysical<SampleCounts*>(address);
  constexpr uint32_t kFinished = 0xEDFEFFFF;  // 0xFFFFFEED as D3D stores it
  const bool end = counts->zpass_a == kFinished || counts->zpass_b == kFinished ||
                   counts->zfail_a == kFinished || counts->zfail_b == kFinished;
  std::memset(counts, 0, sizeof(*counts));
  if (end) {
    counts->zpass_a = 1000;
    counts->total_a = 1000;
  }
}

}  // namespace mw12::render
