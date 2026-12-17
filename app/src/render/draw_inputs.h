// MW12 renderer: the guest data a draw reads, copied for the GPU on the ring thread (module split 2 of
// docs/single-decode-plan.md step 6). Vertex and index ranges (kept across frames while their pages are not written,
// else copied into stream blocks), the shaders' float constant windows, the blocks' reuse once the GPU is done.
#pragma once
#include <cstring>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "command_stream.h"
#include "draw_packet.h"
#include "flat_table.h"
#include "gpu/gpu.h"
#include "pipelines.h"
#include "regs.h"

namespace rex::memory {
class Memory;
}

namespace mw12::render {

class TextureCache;

// The bytes of a stage's float constant block (256 registers of 16 bytes).
inline constexpr uint32_t kConstantBlockBytes = 256 * 16;

// A guest memory range a queued record writes on the GPU (memory export), until record seq is applied.
struct GpuWrite {
  uint64_t seq;
  uint32_t begin, end;
};

// What the inputs need from the renderer around them: the ring / record synchronisation and the verify mode.
class DrawInputsHost {
 public:
  // Until the GPU has finished every record up to seq (a stream block to reuse).
  virtual void FrontWaitDone(uint64_t seq) = 0;
  // Until everything queued is done on the GPU (data a memory export draw is still writing).
  virtual void FrontSync() = 0;
  // Whether queued GPU writes (memory export) may still land in [begin, begin + length) of guest memory.
  virtual bool GpuWritesOverlap(uint32_t begin, uint32_t length) = 0;
  // mw12_verify_bindings: a kept copy (constants: a constant block) differs from guest memory; true: log it.
  virtual bool VerifyInput(bool constants, bool differs) = 0;

 protected:
  ~DrawInputsHost() = default;
};

class DrawInputs {
 public:
  struct Stats {
    uint64_t vertex_bytes = 0, index_bytes = 0;  // copied from guest memory for draws
    uint64_t vertex_reused = 0;                  // vertex ranges already uploaded in the stream block
    uint64_t kept_hits = 0, kept_copies = 0, kept_bytes = 0, kept_rewritten = 0;  // data kept across frames
  };
  // gpu_writes: the renderer's list behind GpuWritesOverlap (ring thread), looked at first so that a draw makes no
  // call into the host while it is empty (nearly always).
  DrawInputs(gpu::Context& context, DrawInputsHost& host, const std::vector<GpuWrite>& gpu_writes)
      : vk_(context), host_(host), gpu_writes_(gpu_writes) {}
  void Initialize(rex::memory::Memory* memory, TextureCache* textures) {
    memory_ = memory;
    textures_ = textures;
  }
  // Swaps the ring thread has seen (data rewritten in recent frames stays in the stream blocks).
  void SetFrame(uint64_t frame);
  // The draw's vertex buffers and indices (layout: the vertex shader's input), into p.
  bool Vertices(const Regs& regs, const CommandStream::Draw& draw, const LoadedShader& layout, DrawPacket& p);
  // The float constant windows the shaders read (nir_window: NIR pipelines read the whole microcode range), into p.
  bool Constants(CommandStream& stream, const Regs& regs, const CommandStream::Draw& draw, const ActiveShader& front_vs_,
                 const ActiveShader& front_ps_, bool nir_window, DrawPacket& p);
  // The copies made since the stream block changed are not used again (the game may rewrite their source).
  void Forget() {
    ++geometry_epoch_;
    uploads_.ranges.Clear();
    uploads_.index_ranges.Clear();
    uploads_.indices.Clear();
  }
  // The record just queued (number seq) used the blocks touched since the last stamp.
  void Stamp(uint64_t seq);
  // At shutdown, after the GPU is idle.
  void Release();
  const Stats& stats() const { return stats_; }

 private:
  gpu::Context& vk_;
  DrawInputsHost& host_;
  const std::vector<GpuWrite>& gpu_writes_;
  rex::memory::Memory* memory_ = nullptr;
  TextureCache* textures_ = nullptr;
  uint64_t front_frame_ = 0;
  Stats stats_;
  // Whole geometry preparation, shared by draws with the same effective inputs (even across shaders).
  // Entries never outlive the upload reuse interval or recycling of any stream/cache block.
  struct PreparedGeometry {
    uint64_t epoch = 0;
    uint32_t write_token = 0;
    uint32_t key_words = 0;
    uint32_t key[7 + 16 * 4] = {};
    uint32_t stream_mask = 0, cache_mask = 0;
    uint32_t restart = 0, binding_count = 0, index_type = 0, index_count = 0;
    int32_t vertex_offset = 0;
    uint32_t first_vertex = 0;
    gpu::BufferHandle index_buffer{};
    VkDeviceSize index_offset = 0;
    DrawPacket::Binding bindings[16]{};
    void Store(const DrawPacket& p);
    void Apply(DrawPacket& p) const;
    bool Matches(const DrawPacket& p) const;
  };
  static constexpr uint32_t kPreparedGeometrySlots = 1024;
  std::vector<PreparedGeometry> prepared_geometry_;
  uint64_t geometry_epoch_ = 1;
  uint64_t geometry_lookups_ = 0, geometry_hits_ = 0, geometry_verified_ = 0, geometry_mismatches_ = 0;
  bool PrepareVertices(const Regs& regs, const CommandStream::Draw& draw, const LoadedShader& layout, DrawPacket& p);
  // Stream blocks: vertex and index copies and constant blocks, written in order, a block reused once the GPU has
  // finished every record that used it (last_seq, tags of VkContext submissions).
  struct StreamBlock {
    gpu::Context::Upload buffer;
    uint64_t last_seq = 0;
  };
  static constexpr VkDeviceSize kStreamBlockBytes = 16ull << 20;
  static constexpr uint32_t kMaxStreamBlocks = 16;
  std::vector<StreamBlock> stream_blocks_;
  uint32_t stream_block_ = 0;
  VkDeviceSize stream_used_ = 0;
  uint64_t stream_generation_ = 0;  // block switches so far
  // lead: the data starts this many bytes past out.offset (aligned); the bytes before it are never written and
  // may lie in space in use (a constant block whose window starts at c200 is bound 3200 bytes before it).
  bool StreamAllocate(VkDeviceSize size, VkDeviceSize alignment, gpu::Context::Upload& out, VkDeviceSize lead = 0);
  // Blocks (bit per block) the record being prepared uses: stamped with its number when it is queued.
  uint32_t touched_stream_ = 0, touched_cache_ = 0;
  // Vertex and index data kept across frames (--mw12_vertex_cache): copied once into persistent buffers, used
  // while the guest pages it came from are not written (watched, as textures). Data the game keeps rewriting is
  // left to the stream blocks.
  struct CachedData {
    gpu::Context::Upload upload;
    uint32_t size = 0, block = 0, epoch = 0, first_page = 0, last_page = 0, rewrites = 0;
    uint32_t ok_token = 0;  // TextureCache::stamps_done() read before the pages were last found clean and not hot
    uint64_t generation = 0, rewrite_frame = 0;
    bool scanned = false;  // index data: first_index / last_index known
    int64_t first_index = 0, last_index = 0;
  };
  struct CacheBlock {
    gpu::Context::Upload buffer;
    VkDeviceSize used = 0;
    uint64_t generation = 0, last_seq = 0;
    // The guest ranges watched for the data kept in it (physical address, length): their watches are dropped when
    // the block is reused (on Horizon a watch left behind is a hole in a mapping, from a limited kernel pool).
    std::vector<std::pair<uint32_t, uint32_t>> watched;
  };
  void DropCacheBlockWatches(CacheBlock& block);
  static constexpr uint32_t kCacheBlocks = 3;
  static constexpr VkDeviceSize kCacheBlockBytes = 32ull << 20;
  std::vector<CacheBlock> cache_blocks_;
  uint32_t cache_block_ = 0;
  uint64_t cache_recycle_failed_ = UINT64_MAX;  // CompletedTag() when the oldest block was still in use
  std::vector<uint8_t> verify_scratch_;  // mw12_verify_bindings: guest data swapped for the comparison
  // Kept vertex / index ranges by key: open addressing (linear probing) in a fixed table, no allocation and no node
  // chasing per lookup (the std::unordered_map was ~3.4 % of the console's ring thread, a few lookups a draw).
  // Entries do not move: a pointer stays valid until Trim clears the table, called only at the start of a draw's
  // preparation (more than half full: as the map was cleared past 200k entries).
  class FlatCache {
   public:
    static constexpr uint32_t kSlots = 1u << 16;
    FlatCache() : keys_(kSlots, kEmpty), values_(kSlots) {}
    CachedData& Get(uint64_t key, bool& inserted) {
      for (uint32_t i = uint32_t((key * 0x9E3779B97F4A7C15ull) >> 48);; i = (i + 1) & (kSlots - 1)) {
        if (keys_[i] == key) {
          inserted = false;
          return values_[i];
        }
        if (keys_[i] == kEmpty) {
          keys_[i] = key;
          values_[i] = CachedData();
          ++count_;
          inserted = true;
          return values_[i];
        }
      }
    }
    // The entry of a key, or null (never inserts).
    CachedData* Peek(uint64_t key) {
      for (uint32_t i = uint32_t((key * 0x9E3779B97F4A7C15ull) >> 48);; i = (i + 1) & (kSlots - 1)) {
        if (keys_[i] == key) {
          return &values_[i];
        }
        if (keys_[i] == kEmpty) {
          return nullptr;
        }
      }
    }
    void Trim() {
      if (count_ >= kSlots / 2) {
        std::fill(keys_.begin(), keys_.end(), kEmpty);
        count_ = 0;
      }
    }

   private:
    static constexpr uint64_t kEmpty = ~0ull;
    std::vector<uint64_t> keys_;
    std::vector<CachedData> values_;
    uint32_t count_ = 0;
  };
  FlatCache vertex_cache_, index_cache_;
  // mw12_kept_check_diag: calls of CachedGuestData, served by the token (stamps_done), kept data found by the page
  // checks, ticks spent in it (RingTicks), verify mismatches (token said valid, the checks say not) and those that a
  // write racing with the check explains.
  struct CheckDiag {
    uint64_t calls = 0, token_hits = 0, check_hits = 0, ticks = 0, mismatches = 0, raced = 0, last_log_ns = 0;
    uint64_t last_calls = 0, last_token = 0, last_check = 0, last_ticks = 0, last_frame = 0;
  } check_diag_;
  void LogCheckDiag();
  CachedData* CachedGuestData(FlatCache& cache, uint64_t key, uint32_t address,
                              uint32_t size, uint32_t endian);
  bool AllocateCached(uint32_t size, uint32_t& block, VkDeviceSize& offset);
  // Vertex ranges and index data copied since the stream block changed (generation), and kept data used.
  struct RangeUpload {
    gpu::Context::Upload upload;
    int32_t cache_block = -1;  // kept data: its cache block; -1: the current stream block
  };
  struct {
    uint64_t generation = UINT64_MAX;
    FlatTable<RangeUpload> ranges;
    FlatTable<std::pair<int64_t, int64_t>> index_ranges;  // first / last index of index data
    FlatTable<gpu::Context::Upload> indices;
  } uploads_;
  // The constant blocks last copied (reused while the registers stay unwritten and they cover what the shader
  // reads): ring thread.
  struct {
    uint64_t generation = UINT64_MAX;  // stream_generation_ of the blocks
    uint32_t offsets[2] = {};
    uint32_t first[2] = {}, end[2] = {};  // the registers copied
    uint32_t writes[2] = {};
    uint64_t dirty[2] = {};
    bool original_values[2] = {};
    uint32_t light_loop = 0;
    uint64_t skipped[2]{};
    uint32_t gap_lo[2]{},gap_hi[2]{};
    bool sparse_light = false;
    uint64_t range_hits = 0;
    uint64_t range_candidates = 0;
    uint64_t range_mmio_blocked = 0;
  } constants_;
  struct TileLightCache {
    struct Entry {
      uint64_t generation = UINT64_MAX;
      uint32_t loop = 0, offset = 0;
      uint32_t values[16*4], hdr[4], literals[12];
    };
    Entry entries[64]{};
    Entry* lookup(uint64_t generation, uint32_t loop, const uint32_t* src,
                  uint32_t start, uint32_t count, bool& hit) {
      hit = false;
      if (!count || count > 16 || start + count > 208) return nullptr;
      const uint32_t* v = src + start*4;
      uint32_t h = (v[0] ^ (v[1]*0x9e3779b1u) ^ v[2] ^ v[count*4-1] ^ loop);
      Entry& e = entries[((h ^ (h>>16))*0x85ebca6bu)>>26];
      hit = e.generation == generation && e.loop == loop &&
          !std::memcmp(e.values,v,count*16) && !std::memcmp(e.hdr,src+208*4,16) &&
          !std::memcmp(e.literals,src+249*4,48);
      return &e;
    }
    void remember(Entry& e,uint64_t generation,uint32_t loop,const uint32_t* src,
                  uint32_t start,uint32_t count,uint32_t offset) {
      e.generation=generation; e.loop=loop; e.offset=offset;
      std::memcpy(e.values,src+start*4,count*16);
      std::memcpy(e.hdr,src+208*4,16);
      std::memcpy(e.literals,src+249*4,48);
    }
  } tile_light_cache_;


};

}  // namespace mw12::render
