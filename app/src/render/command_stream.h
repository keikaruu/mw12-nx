// MW12 renderer: executes the game's PM4 command stream (docs/mw12-renderer.md).
//
// The game's Direct3D writes register values and type-3 packets into a ring in guest memory; the GPU
// (here: this class, on the ring thread) reads them in order. Register state lives in one flat array
// indexed like the hardware registers. Everything that is not drawing (waits, fences, event writes,
// constants, shader loads) is executed here; draws, resolves and swaps go to a Listener.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <fmt/format.h>

namespace rex::memory {
class Memory;
}

namespace mw12::render {

// The ring's cheap clock (TSC on x86, the counter on Horizon): diagnostics only.
uint64_t RingTicks();

class CommandStream {
 public:
  // The last type-3 packets (opcode:first payload dword), oldest first, for stall reports.
  std::string RecentPackets() const {
    std::string line;
    for (uint32_t i = 0; i < history_.size(); ++i) {
      const HistoryEntry& entry = history_[(history_position_ + i) % history_.size()];
      line += fmt::format(" {:02X}:{:08X}", entry.opcode, entry.first);
    }
    return line;
  }
  // Register file size: the Xenos registers end at 0x5003 (loop constants); a little headroom.
  static constexpr uint32_t kRegisterCount = 0x5100;

  struct Draw {
    uint32_t initiator;      // VGT_DRAW_INITIATOR
    uint32_t index_base;     // guest physical address of the indices, 0 for auto-indexed draws
    uint32_t index_size;     // VGT_DMA_SIZE (count of words and endianness), 0 for auto-indexed draws
    uint32_t viz_condition;  // the viz query token of PM4_DRAW_INDX, 0 otherwise
    uint64_t bin_select;     // the bins (tiles of predicated tiling) selected; all ones outside tiling
    // The tile of predicated tiling it belongs to, told by its bin select: -1 outside tiling, 0 the first tile of a
    // segment (the first bin select after untiled commands), 1 a later one. Segments interleave (A tile 0, A tile
    // 1, B tile 0...), and a tile's commands may have window offset 0 (point draws), so the window offset cannot
    // tell them.
    int32_t tile;
    uint32_t constant_writes[2];  // writes to the vertex / pixel float constants so far (changed since a draw?)
    uint32_t fetch_writes;        // writes to the fetch constants so far
    uint32_t constant_extent[2];  // vertex / pixel float constants (float4) up to the highest ever written
    uint32_t ib_address, ib_dwords, ib_offset;  // source of this packet (dwords); zero length for the ring
    bool direct_indexed;
  };

  class Listener {
   public:
    virtual ~Listener() = default;
    // A draw. The register file holds its state (render targets, shaders, constants...); a draw with
    // RB_MODECONTROL in copy mode is a resolve.
    virtual void OnDraw(const Draw& draw) = 0;
    virtual void OnDirectRun(bool begin) { (void)begin; }
    // A shader was loaded into the sequencer: type 0 vertex, 1 pixel; microcode in host memory (guest
    // byte order) and its size in dwords.
    virtual void OnShaderLoad(uint32_t type, uint32_t guest_address, const uint32_t* code,
                              uint32_t dword_count) = 0;
    virtual void OnSwap(uint32_t frontbuffer, uint32_t width, uint32_t height) = 0;
    // An interrupt to deliver to the game's callback (source 1 = command stream).
    virtual void OnInterrupt(uint32_t source, uint32_t cpu) = 0;
    // Called before the stream waits for something the game's CPU threads must produce (a
    // WAIT_REG_MEM that is not satisfied right away): work recorded so far should be submitted.
    virtual void OnWait() {}
    // In the wait loop: true when the listener waited itself (for GPU results), instead of the loop's sleep.
    virtual bool OnWaitPoll() { return false; }
    // A wait has not been satisfied for seconds (diagnostics).
    virtual void OnStuckWait() {}
    // The ring has been consumed up to this dword index: written back to the game (CP_RB_RPTR).
    virtual void OnReadPointer(uint32_t ring_position) { (void)ring_position; }
    // A write of the stream to guest memory that the game's CPU sees (fences, scratch registers). True
    // if the listener takes it, to apply once GPU work recorded before it has written its results to
    // guest memory (so a fence never signals before the data it guards).
    virtual bool DeferGuestWrite(uint32_t address_and_endian, uint32_t value) {
      (void)address_and_endian;
      (void)value;
      return false;
    }
    // The same for a scratch register mirrored to memory (D3D's callback flags): the command processor writes those
    // when it reaches them, not after the GPU work before them.
    virtual bool DeferScratchWrite(uint32_t address_and_endian, uint32_t value) {
      return DeferGuestWrite(address_and_endian, value);
    }
    // The word a deferred write of this stream will store at a guest address (physical, 4-aligned), if one is
    // still queued: a WAIT_REG_MEM on it is decided by that value instead of waiting for the GPU to drain.
    virtual bool PendingGuestWord(uint32_t address, uint32_t* stored) {
      (void)address;
      (void)stored;
      return false;
    }
  };

  CommandStream(rex::memory::Memory* memory, Listener* listener);

  // Executes complete packets of the primary ring between read and write (dword indices; the ring has
  // ring_dwords dwords, a power of two). Returns the new read index: a packet that is not complete yet
  // is left for the next call.
  uint32_t ExecuteRing(uint32_t ring_base, uint32_t ring_dwords, uint32_t read, uint32_t write);

  uint32_t ReadRegister(uint32_t index) const {
    return index < kRegisterCount
               ? std::atomic_ref<const uint32_t>(registers_[index]).load(std::memory_order_acquire)
               : 0;
  }
  // From the MMIO handler (another thread).
  void WriteRegister(uint32_t index, uint32_t value) { SetRegister(index, value, false); }
  const uint32_t* registers() const { return registers_.data(); }

  // How often the read pointer is published while executing (dwords; the game's RB_BLKSZ).
  void SetReadPointerStep(uint32_t dwords) { read_pointer_step_ = dwords < 0x20 ? 0x20 : dwords; }

  // Incremented on every vblank (EVENT_WRITE_SHD may write it to memory).
  void IncrementCounter() { counter_.fetch_add(1, std::memory_order_relaxed); }
  void Stop() { stopping_.store(true, std::memory_order_release); }

  struct Stats {
    uint64_t packets = 0;
    uint64_t draws = 0;
    uint64_t resolves = 0;
    uint64_t waits = 0;
    uint64_t wait_ns = 0;
    uint64_t shader_loads = 0;
    uint64_t indirect_buffers = 0;
    uint64_t merged_tile_buffers = 0;  // predicated for another tile, run in the merged first tile
    uint64_t register_writes = 0;
    // Of them: ALU constants (and the runs they came in), fetch constants; the rest is other state.
    uint64_t constant_writes = 0, constant_runs = 0, fetch_writes = 0;
    // Later tiles of merged predicated tiling (mw12_tile_replay): how many were entered, the ring's own time inside
    // them (waits left out), and what the skip left out (constant dwords, shader loads). Verify mode (1): exits
    // whose constant registers / bound shaders differ from the state at entry (what the skip would have kept).
    uint64_t later_tiles = 0, later_tile_ns = 0, later_tile_packets = 0;
    uint64_t later_tile_constant_dwords = 0, later_tile_shader_loads = 0;
    uint64_t shader_load_ticks[2] = {};  // mw12_shader_load_diag: RingTicks in IM_LOAD, in IM_LOAD_IMMEDIATE
    uint64_t replay_verified = 0, replay_mismatch_exits = 0, replay_mismatch_dwords = 0, replay_shader_mismatches = 0;
  };
  const Stats& stats() const { return stats_; }
  // WAIT_REG_MEM by what it polls (a memory address or a register, and the compare function): there the ring waits
  // for the game's CPU threads. The ones with the most time are kept; the reporter reads and clears them (ring thread).
  struct WaitSite {
    uint32_t poll = 0, info = 0, reference = 0, mask = 0;
    uint64_t count = 0, ns = 0;
  };
  static constexpr size_t kWaitSites = 16;
  const WaitSite* wait_sites() const { return wait_sites_; }
  void ClearWaitSites() {
    for (WaitSite& site : wait_sites_) {
      site = {};
    }
  }

  // Registers the stream wrote since the last TakeWritten, once each, for a consumer that keeps a copy of the
  // register file (the renderer's record thread): fn(index, value). The float constants are left out (the renderer
  // copies the ones a draw reads itself).
  void TrackWritten(bool enable) { track_written_ = enable; }
  // Four float4 constants per bit. Returns all stream writes since the last
  // observation; MMIO ALU writes force the existing whole-bank check.
  static constexpr uint64_t AluMask(uint32_t first, uint32_t end) {
    if (first >= end) return 0;
    const uint32_t first_block = first / 4;
    const uint32_t last_block = (end - 1) / 4;
    return (UINT64_MAX >> (63 - last_block)) & (UINT64_MAX << first_block);
  }
  uint64_t TakeAluWrites(uint32_t bank) {
    const uint64_t mask = alu_writes_[bank];
    alu_writes_[bank] = 0;
    return mask;
  }
  bool HasMmioAluWrites() const { return mmio_alu_writes_.load(std::memory_order_acquire); }
  int32_t AluReuseMode() const { return alu_reuse_mode_; }
  uint32_t WrittenCount() const { return written_count_; }
  template <typename F>
  void TakeWritten(F&& fn) {
    for (uint32_t i = 0; i < written_count_; ++i) {
      const uint32_t index = written_[i];
      // Drain the entire list on the producer thread. The callback only
      // consumes deltas, so no outstanding bit in this word must survive.
      written_bits_[index >> 6] = 0;
      fn(index, registers_[index]);
    }
    written_count_ = 0;
  }

  // Predicated tiling drawn as one pass (the renderer's --mw12_merge_tiles): while a tile at this surface pitch
  // with window offset 0 is selected, predicated packets of every bin run (the objects of the other tiles
  // are drawn in the first one). 0: off.
  void SetMergedTilePitch(uint32_t pitch) {
    merged_tile_pitch_ = pitch;
    UpdateLaterTile();
  }
  // In a later tile of merged predicated tiling, whose draws the renderer leaves out (Draw::tile > 0 while merging).
  bool in_later_tile() const { return later_tile_; }
  // ... and its constant writes and shader loads are not parsed (mw12_tile_replay 2): the bound shaders are the
  // first tile's, so a listener must not act on them for this tile's draws.
  bool skipping_tile_replay() const { return skip_replay_; }

 private:
  // A cursor over a buffer of big-endian dwords in guest memory (the ring wraps, indirect buffers do
  // not: their mask is all ones).
  struct Cursor {
    const uint32_t* base;
    uint32_t mask;
    uint32_t position;
    uint32_t end;
    uint32_t ib_address = 0;
    uint32_t Pending() const { return (end - position) & mask; }
    uint32_t Read();
    void Skip(uint32_t dwords) { position = (position + dwords) & mask; }
  };

  // A register write; from_stream: by a packet of the stream (its memory writes may be deferred).
  void SetRegister(uint32_t index, uint32_t value, bool from_stream);
  void StreamWriteRegister(uint32_t index, uint32_t value) { SetRegister(index, value, true); }
  // Executes one packet if it is complete; false leaves the cursor where it was.
  bool ExecutePacket(Cursor& cursor);
  void ExecuteDirectRun(Cursor& cursor);
  bool ExecutePacketInner(Cursor& cursor, uint32_t header);

 public:
  // Ring time by packet kind (type 0, 1, 2, then type 3 by opcode): packets and sampled self time. One top-level
  // packet in kPacketSampleEvery is timed with everything it runs (indirect buffers); scaled at the report.
  static constexpr uint32_t kPacketKinds = 3 + 128;
  static constexpr uint32_t kPacketSampleEvery = 16;
  struct PacketProfile {
    uint64_t count[kPacketKinds] = {};
    uint64_t ticks[kPacketKinds] = {};
  };
  const PacketProfile& packet_profile() const { return packet_profile_; }

 private:
  PacketProfile packet_profile_;
  uint32_t packet_sample_counter_ = 0;
  bool packet_sampling_ = false;
  uint64_t packet_child_ticks_ = 0;
  void ExecuteType3(Cursor& data, uint32_t header, uint32_t count);
  void ExecuteDirectIndexed(Cursor& data, uint32_t header, uint32_t count);
  void ExecuteIndirect(uint32_t guest_address, uint32_t dwords);
  void WriteRegisterRange(uint32_t first, Cursor& data, uint32_t count);
  void CopyConstantRange(uint32_t first, Cursor& data, uint32_t count, bool bulk);
  void StorePlainRegisterRange(uint32_t first, Cursor& data, uint32_t count);
  void StorePlainRegister(uint32_t index, uint32_t value, bool forward = true);
  void WriteRegisterRangeFromMemory(uint32_t first, uint32_t guest_address, uint32_t count);
  uint32_t ConstantRangeBase(uint32_t type) const;
  bool Compare(uint32_t function, uint32_t value, uint32_t reference) const;
  uint32_t ReadGuest(uint32_t address_and_endian) const;
  void WriteGuest(uint32_t address_and_endian, uint32_t value);
  template <bool DirectIndexed = false>
  void ExecuteDraw(Cursor& data, uint32_t count, uint32_t viz_condition, uint32_t packet_offset,
                   const uint32_t* expected_tail = nullptr);
  void WaitRegMem(Cursor& data);
  bool InMergedFirstTile() const;
  void FakeOcclusionQuery();

  rex::memory::Memory* memory_;
  Listener* listener_;
  std::array<uint32_t, kRegisterCount> registers_{};
  uint64_t bin_mask_ = ~uint64_t(0);
  uint64_t bin_select_ = ~uint64_t(0);
  // Outside predicated tiling every bin is selected: Direct3D sets the low word to all ones (the high one is 0).
  static bool Untiled(uint64_t bins) { return (bins & 0xFFFFFFFFull) == 0xFFFFFFFFull; }
  // The bin select of the first tile of the current tiled segment, and the one of the last draw (see Draw::tile).
  uint64_t first_tile_bins_ = 0, last_draw_bins_ = ~uint64_t(0);
  // Later-tile replay (mw12_tile_replay): the second and later tiles replay the first one's commands with another
  // window offset and bin select; with the merged first tile drawing everything, their constant writes and shader
  // loads only rebuild the state the first tile left. Re-evaluated when the bin select or the merged pitch changes
  // (a draw never changes it: see ExecuteDraw).
  void UpdateLaterTile();
  bool later_tile_ = false, skip_replay_ = false, replay_verify_ = false;
  std::chrono::steady_clock::time_point later_tile_start_{};
  uint64_t later_tile_wait_ns_ = 0, later_tile_packets_start_ = 0;
  // The last loaded shader by type (ReplayShaderKey: a hash of the microcode, its size and address).
  static uint32_t ReplayShaderKey(const uint32_t* code, uint32_t dwords, uint32_t seed);
  uint32_t replay_shader_[2] = {}, replay_shader_at_entry_[2] = {};
  std::vector<uint32_t> replay_snapshot_;  // verify: constant registers 0x4000..0x48FF at entry
  WaitSite wait_sites_[kWaitSites];
  uint32_t merged_tile_pitch_ = 0;
  uint32_t constant_writes_[2] = {};
  uint64_t alu_writes_[2] = {};
  int32_t alu_reuse_mode_ = 0;
  std::atomic<bool> mmio_alu_writes_{false};
  uint32_t fetch_writes_ = 0;
  uint32_t constant_extent_[2] = {};
  // Shader and fetch constants (most of the stream's register writes): stored without the per-register checks.
  static bool IsConstantRange(uint32_t first, uint32_t count) {
    return first >= 0x4000 && count <= 0x900 && first + count <= 0x4900;
  }
  void CountConstantWrites(uint32_t first, uint32_t count);
  void CountAluWrites(uint32_t bank, uint32_t first, uint32_t count);
  void MarkWrittenRange(uint32_t first, uint32_t end);
  void MarkWritten(uint32_t index) {
    uint64_t& word = written_bits_[index >> 6];
    const uint64_t bit = uint64_t(1) << (index & 63);
    if (!(word & bit)) {
      word |= bit;
      written_[written_count_++] = index;
    }
  }
  bool track_written_ = false;
  std::array<uint64_t, (kRegisterCount + 63) / 64> written_bits_{};
  std::array<uint32_t, kRegisterCount> written_{};
  uint32_t written_count_ = 0;
  uint32_t direct_verify_counter_ = 0;
  bool direct_runs_ = false;
  bool direct_drop_ring_only_ = false;
  uint64_t direct_ring_only_writes_ = 0;
  uint64_t direct_run_count_ = 0, direct_run_draws_ = 0;
  uint32_t direct_run_max_ = 0;
  std::atomic<uint32_t> counter_{0};
  std::atomic<bool> stopping_{false};
  uint32_t indirect_depth_ = 0;
  bool ib_fast_type2_ = false;
  bool bulk_fetch_marks_ = false;
  bool fast_plain_register_ranges_ = false;
  // Read pointer publication: the start of the ring packet being executed, the last position written
  // back, and the step. The game watches the read pointer to know how far the GPU got (ring space,
  // and the CPU side of GPU waits): it is published as packets are consumed, and before the stream
  // blocks, as the hardware's command processor does.
  uint32_t ring_mask_ = 0;
  uint32_t packet_start_ = 0;
  uint32_t published_ = 0;
  uint32_t read_pointer_step_ = 0x100;
  Stats stats_;
  // The last type-3 packets (opcode and first payload dword), logged when a wait gets stuck.
  struct HistoryEntry {
    uint32_t opcode;
    uint32_t first;
  };
  std::array<HistoryEntry, 48> history_{};
  uint32_t history_position_ = 0;
};

}  // namespace mw12::render
