// See draw_inputs.h. Moved from renderer.cpp (module split 2); the bodies are unchanged but for member names and the
// host calls (FrontWaitDone, FrontSync, GpuWritesOverlap, VerifyInput).
#include "draw_inputs.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/system/xmemory.h>

#include "texture_cache.h"
#include "flight.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

REXCVAR_DECLARE(bool, mw12_verify_bindings);
REXCVAR_DEFINE_INT32(mw12_prepared_geometry, 0, "MW12",
                     "Reuse complete vertex/index preparation within an upload reuse interval: 0 off, 1 on, "
                     "2 compare hits with ordinary preparation; invalidated by guest write stamps and buffer recycling");
REXCVAR_DEFINE_INT32(mw12_kept_watch_block, 65536, "MW12",
                     "MW12 renderer: vertex and index data kept across frames is watched in aligned blocks of this "
                     "many bytes (a power of two): neighbouring ranges share one run of watched pages (Horizon: fewer "
                     "holes in mappings from a limited kernel pool), at the cost of more false invalidations. PC "
                     "gameplay: ~540 watched runs with 4 KB, ~410 with 64 KB (textures alone ~314)");
REXCVAR_DEFINE_BOOL(mw12_vertex_cache, true, "MW12",
                    "MW12 renderer: vertex and index data of static meshes kept across frames (copied again only "
                    "after the game writes its memory)");
REXCVAR_DEFINE_BOOL(mw12_kept_check_cache, true, "MW12",
                    "MW12 renderer: kept vertex / index data found clean is used again while no guest write has been "
                    "stamped since (one counter compare) instead of checking its pages every use");
REXCVAR_DEFINE_INT32(mw12_kept_check_diag, 0, "MW12",
                     "Diagnostics, bits: 1 = log kept data check counts and time per frame, 2 = also run the page "
                     "checks on every use served by the counter and count disagreements");
REXCVAR_DEFINE_BOOL(mw12_constant_gaps, false, "MW12", "Skip unused static constant gaps");
REXCVAR_DEFINE_BOOL(mw12_tile_light_cache, false, "MW12", "Reuse exact light tile constants in the current stream block");
REXCVAR_DEFINE_BOOL(mw12_light_constants, false, "MW12",
                    "Copy only the point light records addressed by the current i16 loop");
REXCVAR_DEFINE_BOOL(mw12_constant_ranges, true, "MW12",
                    "MW12 renderer: copy only the float constants each shader reads (its microcode's constant "
                    "operands) instead of all 256 of each stage");
REXCVAR_DEFINE_STRING(mw12_zero_ps_constants, "", "MW12",
                      "MW12 renderer diagnostics: pixel shader float constants read as zero, \"<shader resource id "
                      "hex>:<register>\" comma-separated (e.g. 8000000000050A80:1)");

namespace mw12::render {

namespace xenos = rex::graphics::xenos;
using namespace rex::graphics;

namespace {

// Copies guest data swapping every dword (or 16-bit word) as the fetch constant's endianness says.
// The 32-bit swaps of the Xenos endian modes (1 8-in-16, 2 8-in-32, 3 16-in-32).
template <uint32_t kEndian>
inline uint32_t SwapWord(uint32_t v) {
  if constexpr (kEndian == 1) {
    return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
  } else if constexpr (kEndian == 2) {
    return __builtin_bswap32(v);
  } else if constexpr (kEndian == 3) {
    return (v << 16) | (v >> 16);
  } else {
    return v;
  }
}

template <uint32_t kEndian>
void CopySwappedWords(uint8_t* dst, const uint8_t* src, size_t words) {
  size_t i = 0;
#if defined(__aarch64__)
  // 64 bytes a step: the upload memory is write-combined, written in whole vectors.
  for (; i + 16 <= words; i += 16) {
    uint8x16x4_t v = vld1q_u8_x4(src + i * 4);
    for (uint8x16_t& part : v.val) {
      if constexpr (kEndian == 1) {
        part = vrev16q_u8(part);
      } else if constexpr (kEndian == 2) {
        part = vrev32q_u8(part);
      } else {
        part = vreinterpretq_u8_u16(vrev32q_u16(vreinterpretq_u16_u8(part)));
      }
    }
    vst1q_u8_x4(dst + i * 4, v);
  }
#endif
  for (; i < words; ++i) {
    uint32_t v;
    std::memcpy(&v, src + i * 4, 4);
    v = SwapWord<kEndian>(v);
    std::memcpy(dst + i * 4, &v, 4);
  }
}

void CopySwapped(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t endian) {
  const size_t words = bytes / 4;
  switch (endian & 3) {
    case 1:
      CopySwappedWords<1>(dst, src, words);
      break;
    case 2:
      CopySwappedWords<2>(dst, src, words);
      break;
    case 3:
      CopySwappedWords<3>(dst, src, words);
      break;
    default:
      std::memcpy(dst, src, words * 4);
      break;
  }
}

// The lowest and highest index of index data (restart: the all-ones index left out), written without branches
// so that the loops vectorize.
template <uint32_t kEndian>
void IndexRange32(const uint32_t* source, uint32_t count, bool restart, uint32_t& low, uint32_t& high) {
  uint32_t lo = UINT32_MAX, hi = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t index = SwapWord<kEndian>(source[i]);
    lo = std::min(lo, index);  // the restart index never lowers it
    hi = std::max(hi, restart && index == UINT32_MAX ? 0u : index);
  }
  low = lo;
  high = hi;
}

template <bool kSwap>
void IndexRange16(const uint16_t* source, uint32_t count, bool restart, uint32_t& low, uint32_t& high) {
  uint16_t lo = UINT16_MAX, hi = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t index = kSwap ? uint16_t((source[i] >> 8) | (source[i] << 8)) : source[i];
    lo = std::min(lo, index);
    hi = std::max(hi, restart && index == UINT16_MAX ? uint16_t(0) : index);
  }
  low = lo;
  high = hi;
}

}  // namespace

void DrawInputs::SetFrame(uint64_t frame) {
  front_frame_ = frame;
  if (frame % 150 == 0 && geometry_lookups_) {
    REXLOG_INFO("[mw12r] prepared geometry: {} hits / {} lookups, {} verified, {} mismatches",
                geometry_hits_, geometry_lookups_, geometry_verified_, geometry_mismatches_);
    geometry_lookups_ = geometry_hits_ = geometry_verified_ = geometry_mismatches_ = 0;
  }
  if (frame % 150 == 0 && constants_.range_hits) {
    REXLOG_INFO("[direct] constant uploads reused across disjoint writes: {}", constants_.range_hits);
    constants_.range_hits = 0;
  }
  if (frame % 150 == 0 && (constants_.range_candidates || constants_.range_mmio_blocked)) {
    REXLOG_INFO("[direct] constant reuse: {} covered ranges with bank writes, {} draws blocked by MMIO",
                constants_.range_candidates, constants_.range_mmio_blocked);
    constants_.range_candidates = 0;
    constants_.range_mmio_blocked = 0;
  }
}

void DrawInputs::Release() {
  ++geometry_epoch_;
  prepared_geometry_.clear();
  for (CacheBlock& block : cache_blocks_) {
    vk_.DestroyPersistentBuffer(block.buffer);
  }
  cache_blocks_.clear();
  for (StreamBlock& block : stream_blocks_) {
    vk_.DestroyPersistentBuffer(block.buffer);
  }
  stream_blocks_.clear();
}

void DrawInputs::Stamp(uint64_t seq) {
  for (uint32_t mask = touched_stream_; mask; mask &= mask - 1) {
    stream_blocks_[std::countr_zero(mask)].last_seq = seq;
  }
  for (uint32_t mask = touched_cache_; mask; mask &= mask - 1) {
    cache_blocks_[std::countr_zero(mask)].last_seq = seq;
  }
  touched_stream_ = touched_cache_ = 0;
}

bool DrawInputs::StreamAllocate(VkDeviceSize size, VkDeviceSize alignment, gpu::Context::Upload& out, VkDeviceSize lead) {
  // Room is left past every allocation for the range of a constant block bound at it.
  const VkDeviceSize capacity = kStreamBlockBytes - kConstantBlockBytes;
  if (size + lead > capacity) {
    return false;
  }
  const auto place = [&](VkDeviceSize used) {
    return (std::max(used, lead) - lead + alignment - 1) & ~(alignment - 1);
  };
  VkDeviceSize offset = place(stream_used_);
  if (stream_blocks_.empty() || offset + lead + size > capacity) {
    // The next block once the GPU is done with it, or a new one; never one the record being prepared uses.
    const uint32_t count = uint32_t(stream_blocks_.size());
    const uint32_t next = count ? (stream_block_ + 1) % count : 0;
    const bool next_free = count && !((touched_stream_ >> next) & 1);
    uint32_t chosen;
    if (next_free && vk_.CompletedTag() >= stream_blocks_[next].last_seq) {
      chosen = next;
    } else if (count < kMaxStreamBlocks) {
      StreamBlock block;
      if (!vk_.CreatePersistentBuffer(kStreamBlockBytes, block.buffer)) {
        return false;
      }
      stream_blocks_.push_back(block);
      chosen = count;
      REXLOG_INFO("[mw12r] stream blocks for vertex, index and constant data: {} of {} MB", count + 1,
                  kStreamBlockBytes >> 20);
    } else if (next_free) {
      host_.FrontWaitDone(stream_blocks_[next].last_seq);
      chosen = next;
    } else {
      return false;
    }
    stream_block_ = chosen;
    stream_used_ = 0;
    offset = place(0);
    ++stream_generation_;
    ++geometry_epoch_;
    uploads_.ranges.Clear();
    uploads_.index_ranges.Clear();
    uploads_.indices.Clear();
    uploads_.generation = stream_generation_;
  }
  const StreamBlock& block = stream_blocks_[stream_block_];
  out = block.buffer;
  out.offset = offset;
  out.data = block.buffer.data + offset;
  stream_used_ = offset + lead + size;
  touched_stream_ |= 1u << stream_block_;
  return true;
}

bool DrawInputs::AllocateCached(uint32_t size, uint32_t& block, VkDeviceSize& offset) {
  const VkDeviceSize aligned = (VkDeviceSize(size) + 255) & ~VkDeviceSize(255);
  for (uint32_t tries = 0; tries < 2; ++tries) {
    if (cache_block_ < cache_blocks_.size() && cache_blocks_[cache_block_].used + aligned <= kCacheBlockBytes) {
      CacheBlock& b = cache_blocks_[cache_block_];
      block = cache_block_;
      offset = b.used;
      b.used += aligned;
      return true;
    }
    // The next block: a new one, or the oldest once the GPU is done with it (what it held is dropped).
    const uint32_t next = cache_blocks_.empty() ? 0 : (cache_block_ + 1) % kCacheBlocks;
    if (next >= cache_blocks_.size()) {
      CacheBlock b;
      if (!vk_.CreatePersistentBuffer(kCacheBlockBytes, b.buffer)) {
        return false;
      }
      cache_blocks_.push_back(b);
      REXLOG_INFO("[mw12r] vertex and index data kept across frames: {} blocks of {} MB", cache_blocks_.size(),
                  kCacheBlockBytes >> 20);
    } else {
      const uint64_t done = vk_.CompletedTag();
      if (cache_recycle_failed_ == done) {
        return false;  // asked already since the GPU last finished something
      }
      CacheBlock& b = cache_blocks_[next];
      if (((touched_cache_ >> next) & 1) || b.last_seq > done) {
        cache_recycle_failed_ = done;
        return false;
      }
      DropCacheBlockWatches(b);
      ++b.generation;
      ++geometry_epoch_;
      b.used = 0;
      uploads_.ranges.Clear();  // vertex ranges found in it
    }
    cache_block_ = next;
  }
  return false;
}

void DrawInputs::DropCacheBlockWatches(CacheBlock& block) {
  if (block.watched.empty()) {
    return;
  }
  // Overlapping and adjacent ranges together: one drop each (each takes the memory system's lock).
  std::sort(block.watched.begin(), block.watched.end());
  uint32_t begin = block.watched[0].first, end = begin + block.watched[0].second;
  for (size_t i = 1; i <= block.watched.size(); ++i) {
    if (i < block.watched.size() && block.watched[i].first <= ((end + 4095) & ~4095u)) {
      end = std::max(end, block.watched[i].first + block.watched[i].second);
      continue;
    }
    textures_->DropWatches(begin, end - begin);
    if (i < block.watched.size()) {
      begin = block.watched[i].first;
      end = begin + block.watched[i].second;
    }
  }
  block.watched.clear();
}

void DrawInputs::LogCheckDiag() {
  CheckDiag& d = check_diag_;
  const uint64_t frames = std::max<uint64_t>(1, front_frame_ - d.last_frame);
  const double ticks_per_us = [&] {
    static uint64_t t0 = RingTicks();
    static auto c0 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
    return us > 1000.0 ? double(RingTicks() - t0) / us : 0.0;
  }();
  REXLOG_INFO("[mw12r] kept data checks per frame: {} calls, {} by token, {} by page checks, {:.1f} us in them; verify "
              "mismatches {} (raced {}); mw12_kept_check_cache {}",
              (d.calls - d.last_calls) / frames, (d.token_hits - d.last_token) / frames,
              (d.check_hits - d.last_check) / frames,
              ticks_per_us > 0 ? double(d.ticks - d.last_ticks) / ticks_per_us / double(frames) : 0.0, d.mismatches,
              d.raced, REXCVAR_GET(mw12_kept_check_cache));
  d.last_calls = d.calls;
  d.last_token = d.token_hits;
  d.last_check = d.check_hits;
  d.last_ticks = d.ticks;
  d.last_frame = front_frame_;
}

DrawInputs::CachedData* DrawInputs::CachedGuestData(FlatCache& cache, uint64_t key, uint32_t address, uint32_t size,
                                                uint32_t endian) {
  if (!size || size > kCacheBlockBytes / 16) {
    return nullptr;
  }
  const int32_t diag = REXCVAR_GET(mw12_kept_check_diag);
  const uint64_t tick_start = diag & 1 ? RingTicks() : 0;
  struct DiagTimer {  // time spent in this call, whichever way it returns
    DrawInputs& self;
    uint64_t start;
    ~DiagTimer() {
      if (start) {
        self.check_diag_.ticks += RingTicks() - start;
        if (++self.check_diag_.calls % 100000 == 0) {
          self.LogCheckDiag();
        }
      }
    }
  } timer{*this, tick_start};
  // The token before any check: nothing stamped (written, or turned hot) since the data was last found clean and not
  // hot means the checks below would find the same, so the one compare stands for AnyHot and PagesWritten.
  const uint32_t token = textures_->stamps_done();
  if (REXCVAR_GET(mw12_kept_check_cache)) {
    CachedData* known = cache.Peek(key);
    if (known && known->size == size && known->ok_token == token &&
        cache_blocks_[known->block].generation == known->generation) {
      if (diag & 2) {
        // Verify: the page checks as well; they must agree (a write stamped meanwhile explains a difference).
        const bool stale = textures_->AnyHot((address & 0x1FFFFFFF) >> 12, ((address & 0x1FFFFFFF) + size - 1) >> 12) ||
                           textures_->PagesWritten(known->first_page, known->last_page, known->epoch);
        if (stale) {
          if (textures_->stamps_done() != token) {
            ++check_diag_.raced;
          } else if (++check_diag_.mismatches <= 16) {
            REXLOG_WARN("[mw12r] kept data token MISMATCH at {:08X} ({} bytes): the page checks say hot or written",
                        address, size);
          }
        }
      }
      ++check_diag_.token_hits;
      touched_cache_ |= 1u << known->block;
      ++stats_.kept_hits;
      if (REXCVAR_GET(mw12_verify_bindings)) {
        verify_scratch_.resize(size);
        CopySwapped(verify_scratch_.data(), memory_->TranslatePhysical(address), size, endian);
        const bool differs = std::memcmp(verify_scratch_.data(), known->upload.data, size & ~3u) != 0;
        if (host_.VerifyInput(false, differs)) {
          REXLOG_WARN("[verify] kept data {:08X} ({} bytes, endian {}) differs from guest memory (token path): block {} "
                      "generation {}", address, size, endian, known->block, known->generation);
        }
      }
      return known;
    }
  }
  // Hot pages are not watched: their writes are seen once a frame (PollHotPages), so a copy kept from one would be
  // used stale until then (mw12_verify_bindings: kept data differing from guest memory). Copied every draw instead.
  if (textures_->AnyHot((address & 0x1FFFFFFF) >> 12, ((address & 0x1FFFFFFF) + size - 1) >> 12)) {
    ++stats_.kept_rewritten;
    return nullptr;
  }
  bool inserted = false;
  CachedData& data = cache.Get(key, inserted);
  if (!inserted && data.size == size && cache_blocks_[data.block].generation == data.generation) {
    if (!textures_->PagesWritten(data.first_page, data.last_page, data.epoch)) {
      data.ok_token = token;
      ++check_diag_.check_hits;
      touched_cache_ |= 1u << data.block;
      ++stats_.kept_hits;
      if (REXCVAR_GET(mw12_verify_bindings)) {
        verify_scratch_.resize(size);
        CopySwapped(verify_scratch_.data(), memory_->TranslatePhysical(address), size, endian);
        const bool differs = std::memcmp(verify_scratch_.data(), data.upload.data, size & ~3u) != 0;
        if (host_.VerifyInput(false, differs)) {
          uint32_t at = 0;
          while (at + 4 <= size && std::memcmp(verify_scratch_.data() + at, data.upload.data + at, 4) == 0) at += 4;
          REXLOG_WARN("[verify] kept data {:08X} ({} bytes, endian {}) differs from guest memory at +{}: block {} "
                      "generation {}, copied at write epoch {} (now {})",
                      address, size, endian, at, data.block, data.generation, data.epoch, textures_->write_epoch());
        }
      }
      return &data;
    }
    // Written since: data rewritten again and again stays with the stream block copies for a while.
    data.rewrites = front_frame_ - data.rewrite_frame < 120 ? data.rewrites + 1 : 1;
    data.rewrite_frame = front_frame_;
  }
  if (data.rewrites >= 2 && front_frame_ - data.rewrite_frame < 120) {
    ++stats_.kept_rewritten;
    return nullptr;
  }
  uint32_t block = 0;
  VkDeviceSize offset = 0;
  if (!AllocateCached(size, block, offset)) {
    data.size = 0;
    return nullptr;
  }
  const uint32_t physical = address & 0x1FFFFFFF;
  CacheBlock& b = cache_blocks_[block];
  data.upload = b.buffer;
  data.upload.offset = offset;
  data.upload.data = b.buffer.data + offset;
  data.size = size;
  data.block = block;
  data.generation = b.generation;
  data.first_page = physical >> 12;
  data.last_page = (physical + size - 1) >> 12;
  data.scanned = false;
  data.ok_token = token;
  // The epoch before the pages are watched and read: a write during the copy makes it stale.
  data.epoch = textures_->write_epoch();
  // Watched in aligned blocks (mw12_kept_watch_block): neighbouring ranges share one run of watched pages.
  const uint32_t granule = std::max<uint32_t>(uint32_t(REXCVAR_GET(mw12_kept_watch_block)), 4096);
  const uint32_t watch_begin = physical & ~(granule - 1);
  const uint32_t watch_end = uint32_t(std::min<uint64_t>((uint64_t(physical) + size + granule - 1) & ~uint64_t(granule - 1),
                                                         0x20000000));
  textures_->Watch(watch_begin, watch_end - watch_begin);
  b.watched.emplace_back(watch_begin, watch_end - watch_begin);
  CopySwapped(data.upload.data, memory_->TranslatePhysical(address), size, endian);
  touched_cache_ |= 1u << block;
  ++stats_.kept_copies;
  stats_.kept_bytes += size;
  return &data;
}

void DrawInputs::PreparedGeometry::Store(const DrawPacket& p) {
  restart = p.flags & kDrawPrimitiveRestart;
  binding_count = p.binding_count;
  index_type = p.index_type;
  index_count = p.index_count;
  vertex_offset = p.vertex_offset;
  first_vertex = p.first_vertex;
  index_buffer = p.index_buffer;
  index_offset = p.index_offset;
  std::memcpy(bindings, p.bindings, binding_count * sizeof(bindings[0]));
}

void DrawInputs::PreparedGeometry::Apply(DrawPacket& p) const {
  p.flags = (p.flags & ~kDrawPrimitiveRestart) | restart;
  p.binding_count = binding_count;
  p.index_type = index_type;
  p.index_count = index_count;
  p.vertex_offset = vertex_offset;
  p.first_vertex = first_vertex;
  p.index_buffer = index_buffer;
  p.index_offset = index_offset;
  std::memcpy(p.bindings, bindings, binding_count * sizeof(bindings[0]));
}

bool DrawInputs::PreparedGeometry::Matches(const DrawPacket& p) const {
  if (restart != (p.flags & kDrawPrimitiveRestart) || binding_count != p.binding_count ||
      index_type != p.index_type || index_count != p.index_count || vertex_offset != p.vertex_offset ||
      first_vertex != p.first_vertex || index_buffer != p.index_buffer || index_offset != p.index_offset) {
    return false;
  }
  for (uint32_t i = 0; i < binding_count; ++i) {
    if (bindings[i].buffer != p.bindings[i].buffer || bindings[i].offset != p.bindings[i].offset) return false;
  }
  return true;
}

bool DrawInputs::Vertices(const Regs& regs, const CommandStream::Draw& draw, const LoadedShader& layout,
                          DrawPacket& p) {
  int32_t mode = REXCVAR_GET(mw12_prepared_geometry);
#if defined(MW12_DEKO3D)
  mode = flight::TestSetting(mode, flight::TestProfile::Geometry, 2);
#endif
  // Quads read their indices afresh. Pending GPU writes must take the ordinary overlap/sync path.
  // Binding verification also keeps its original guest-byte comparisons on every draw.
  if (!mode || p.prim == 13 || !gpu_writes_.empty() || REXCVAR_GET(mw12_verify_bindings) ||
      layout.binding_count > 16) {
    ++geometry_epoch_;
    return PrepareVertices(regs, draw, layout, p);
  }
  if (prepared_geometry_.empty()) prepared_geometry_.resize(kPreparedGeometrySlots);
  const uint64_t epoch = geometry_epoch_;
  const uint32_t token = textures_->stamps_done();
  uint32_t key[7 + 16 * 4];
  key[0] = p.prim;
  key[1] = draw.initiator;
  key[2] = draw.index_base;
  key[3] = draw.index_size;
  key[4] = regs[XE_GPU_REG_VGT_INDX_OFFSET];
  key[5] = regs.Get<reg::PA_SU_SC_MODE_CNTL>().multi_prim_ib_ena;
  key[6] = layout.binding_count;
  for (uint32_t b = 0; b < layout.binding_count; ++b) {
    const uint32_t* fc = regs.FetchConstant(layout.binding_constant[b] * 2);
    key[7 + b * 4] = fc[0];
    key[8 + b * 4] = fc[1];
    key[9 + b * 4] = layout.binding_stride[b];
    key[10 + b * 4] = layout.binding_reach[b];
  }
  const uint32_t words = 7 + layout.binding_count * 4;
  // Independent lanes for the fetch descriptors. The full key remains authoritative.
  uint64_t x = uint64_t(key[0]) << 32 | key[1];
  uint64_t y = uint64_t(key[2]) << 32 | key[3];
  constexpr uint64_t mix = 0x9e3779b185ebca87ULL;
  x = (x ^ key[4]) * mix;
  y = (y ^ key[5]) * mix;
  for (uint32_t j=7; j<words; j+=4) {
    x = (x ^ (uint64_t(key[j]) << 32 | key[j+1])) * mix;
    y = (y ^ (uint64_t(key[j+2]) << 32 | key[j+3])) * mix;
  }
  uint64_t hash = x ^ ((y << 23) | (y >> 41)) ^ key[6];
  hash = (hash ^ (hash >> 31)) * mix;
  static_assert(kPreparedGeometrySlots == 1024);
  auto& primary = prepared_geometry_[hash >> 54];
  auto& alt = prepared_geometry_[(hash >> 54) ^ 513u];
  const auto valid = [&](const PreparedGeometry& e){return e.epoch==epoch && e.write_token==token;};
  const auto match = [&](const PreparedGeometry& e){return valid(e) && e.key_words==words &&
      std::memcmp(e.key,key,words*sizeof(uint32_t))==0;};
  const bool hit = match(primary);
  const bool second = !hit && match(alt);
  PreparedGeometry& kept = (second || (!hit && valid(primary) && !valid(alt))) ? alt : primary;
  ++geometry_lookups_;
  if (hit || second) {
    ++geometry_hits_;
    // Re-stamp every referenced allocation for THIS draw, before constants can recycle a block.
    touched_stream_ |= kept.stream_mask;
    touched_cache_ |= kept.cache_mask;
    if (mode == 2) {
      const bool ok = PrepareVertices(regs, draw, layout, p);
      ++geometry_verified_;
      if (!ok || !kept.Matches(p)) {
        if (++geometry_mismatches_ <= 8) REXLOG_WARN("[mw12r] prepared geometry MISMATCH");
        kept.epoch = 0;
      }
      return ok;
    }
    kept.Apply(p);
    return true;
  }
  const bool ok = PrepareVertices(regs, draw, layout, p);
  // An allocation, sync or observed write during preparation invalidates the candidate as well.
  if (ok && epoch == geometry_epoch_ && token == textures_->stamps_done()) {
    kept.Store(p);
    kept.key_words = words;
    std::memcpy(kept.key, key, words * sizeof(uint32_t));
    kept.stream_mask = touched_stream_;
    kept.cache_mask = touched_cache_;
    kept.write_token = token;
    kept.epoch = epoch;
  }
  return ok;
}

bool DrawInputs::PrepareVertices(const Regs& regs, const CommandStream::Draw& draw, const LoadedShader& layout,
                                 DrawPacket& p) {
  // Before any lookup of this draw: entries handed out below stay put until the next draw.
  vertex_cache_.Trim();
  index_cache_.Trim();
  reg::VGT_DRAW_INITIATOR initiator;
  initiator.value = draw.initiator;
  const uint32_t prim = p.prim;
  const auto mode = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  const bool strip_or_fan = prim == 3 || prim == 5 || prim == 6;
  const bool restart = strip_or_fan && mode.multi_prim_ib_ena && draw.index_base;
  if (restart) {
    p.flags |= kDrawPrimitiveRestart;
  }
  // The vertices the draw reads, from its indices: only those are copied out of the vertex buffers (whole
  // buffers were 440 MB a frame). The vertex buffers start at first_vertex, the draw is shifted back by it.
  const int32_t vertex_offset = int32_t(regs[XE_GPU_REG_VGT_INDX_OFFSET]);
  int64_t first_index = 0, last_index = int64_t(initiator.num_indices) - 1;
  if (uploads_.generation != stream_generation_) {
    uploads_.ranges.Clear();
    uploads_.index_ranges.Clear();
    uploads_.indices.Clear();
    uploads_.generation = stream_generation_;
  }
  const bool index32 = initiator.index_size == xenos::IndexFormat::kInt32;
  const uint32_t index_bytes = initiator.num_indices * (index32 ? 4 : 2);
  const uint32_t index_endian = draw.index_size >> 30;
  const uint64_t index_key = (uint64_t(draw.index_base) << 32) ^ (uint64_t(initiator.num_indices) << 3) ^
                             (uint64_t(index_endian) << 1) ^ uint64_t(restart) ^ (uint64_t(index32) << 63);
  const bool dma_indices = initiator.source_select == xenos::SourceSelect::kDMA && initiator.num_indices;
  if (dma_indices && !gpu_writes_.empty() && host_.GpuWritesOverlap(draw.index_base & 0x1FFFFFFF, index_bytes)) {
    host_.FrontSync();  // indices the GPU is still writing (memory export)
  }
  const bool keep_data = REXCVAR_GET(mw12_vertex_cache);
  CachedData* kept_indices = nullptr;
  if (dma_indices && keep_data && prim != 13) {
    kept_indices = CachedGuestData(index_cache_, index_key, draw.index_base & ~(index32 ? 3u : 1u),
                                   (index_bytes + 3) & ~3u, index_endian);
  }
  if (kept_indices && kept_indices->scanned) {
    first_index = kept_indices->first_index;
    last_index = kept_indices->last_index;
  } else if (const auto* range = dma_indices ? uploads_.index_ranges.Find(index_key) : nullptr) {
    // The same indices scanned before (shadow cascades, G-buffer, probe faces).
    first_index = range->first;
    last_index = range->second;
  } else if (dma_indices) {
    const auto endian = xenos::Endian(index_endian);
    uint32_t low = UINT32_MAX, high = 0;
    const uint32_t count = initiator.num_indices;
    if (index32) {
      const auto* source = reinterpret_cast<const uint32_t*>(memory_->TranslatePhysical(draw.index_base & ~3u));
      switch (uint32_t(endian) & 3) {
        case 1: IndexRange32<1>(source, count, restart, low, high); break;
        case 2: IndexRange32<2>(source, count, restart, low, high); break;
        case 3: IndexRange32<3>(source, count, restart, low, high); break;
        default: IndexRange32<0>(source, count, restart, low, high); break;
      }
    } else {
      // The order of the two indices of a 32-bit word does not matter here, only the bytes of each.
      const bool byte_swap = endian == xenos::Endian::k8in16 || endian == xenos::Endian::k8in32;
      const auto* source = reinterpret_cast<const uint16_t*>(memory_->TranslatePhysical(draw.index_base & ~1u));
      if (byte_swap) {
        IndexRange16<true>(source, count, restart, low, high);
      } else {
        IndexRange16<false>(source, count, restart, low, high);
      }
    }
    first_index = low <= high ? low : 0;
    last_index = low <= high ? high : 0;
    uploads_.index_ranges.Insert(index_key, std::make_pair(first_index, last_index));
  }
  if (kept_indices && !kept_indices->scanned) {
    kept_indices->first_index = first_index;
    kept_indices->last_index = last_index;
    kept_indices->scanned = true;
  }
  const int64_t first_vertex = std::max<int64_t>(first_index + vertex_offset, 0);
  const int64_t last_vertex = std::max<int64_t>(last_index + vertex_offset, first_vertex);

  // Vertex buffers: one binding per fetch constant of the shader's vertex input.
  p.binding_count = layout.binding_count;
  for (uint32_t b = 0; b < layout.binding_count; ++b) {
    const uint32_t* fc = regs.FetchConstant(layout.binding_constant[b] * 2);
    const uint32_t address = fc[0] & ~3u;
    const uint32_t endian = fc[1] & 3;
    const uint32_t bytes = ((fc[1] >> 2) & 0xFFFFFF) * 4;
    if (!bytes || bytes > 64 * 1024 * 1024) {
      return false;
    }
    // The vertices' range of the buffer, and past the last one what attributes beyond the stride read.
    const uint32_t stride = layout.binding_stride[b];
    uint32_t begin = 0, end = bytes;
    if (stride) {
      begin = uint32_t(std::min<int64_t>(first_vertex * stride, bytes));
      end = uint32_t(std::clamp<int64_t>(last_vertex * stride + layout.binding_reach[b], begin, bytes));
    }
    if (!gpu_writes_.empty() && host_.GpuWritesOverlap((address + begin) & 0x1FFFFFFF, end - begin)) {
      host_.FrontSync();  // vertices the GPU is still writing (memory export)
    }
    // The same range drawn again (a mesh in the shadow cascades, the G-buffer, the reflection probe faces) uses the
    // copy already made: guest memory a draw reads is not rewritten before the stream gets past it.
    const uint64_t range_key = (uint64_t(address + begin) << 32) ^ (uint64_t(end - begin) << 2) ^ endian;
    gpu::Context::Upload upload;
    CachedData* kept = nullptr;
    if (const RangeUpload* known = uploads_.ranges.Find(range_key)) {
      upload = known->upload;
      if (known->cache_block >= 0) {
        touched_cache_ |= 1u << known->cache_block;
      } else {
        touched_stream_ |= 1u << stream_block_;
      }
      ++stats_.vertex_reused;
    } else if (keep_data && end > begin &&
               (kept = CachedGuestData(vertex_cache_, range_key, address + begin, end - begin, endian))) {
      upload = kept->upload;
      uploads_.ranges.Insert(range_key, RangeUpload{upload, int32_t(kept->block)});
    } else {
      if (!StreamAllocate(std::max(end - begin, 16u), 16, upload)) {
        return false;
      }
      CopySwapped(upload.data, memory_->TranslatePhysical(address + begin), end - begin, endian);
      stats_.vertex_bytes += end - begin;
      uploads_.ranges.Insert(range_key, RangeUpload{upload, -1});
    }
    p.bindings[b] = {upload.buffer, upload.offset};
  }

  // Indices: the draw is shifted back by first_vertex (the vertex buffers start there).
  const uint32_t count = initiator.num_indices;
  p.vertex_offset = int32_t(int64_t(vertex_offset) - first_vertex);
  if (prim == 13) {
    // Quads: two triangles each.
    const uint32_t quads = count / 4;
    gpu::Context::Upload indices;
    if (!quads || !StreamAllocate(quads * 6 * 4, 16, indices)) {
      return false;
    }
    uint32_t source[4];
    const bool indexed = initiator.source_select == xenos::SourceSelect::kDMA;
    const auto endian = xenos::Endian(index_endian);
    auto* out = reinterpret_cast<uint32_t*>(indices.data);
    for (uint32_t q = 0; q < quads; ++q) {
      for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t i = q * 4 + k;
        if (!indexed) {
          source[k] = i;
        } else if (index32) {
          uint32_t raw;
          std::memcpy(&raw, memory_->TranslatePhysical(draw.index_base + i * 4), 4);
          source[k] = xenos::GpuSwap(raw, endian);
        } else {
          uint16_t raw;
          std::memcpy(&raw, memory_->TranslatePhysical(draw.index_base + i * 2), 2);
          source[k] = xenos::GpuSwap(raw, endian);
        }
      }
      const uint32_t order[6] = {0, 1, 2, 0, 2, 3};
      for (uint32_t k = 0; k < 6; ++k) {
        out[q * 6 + k] = source[order[k]];
      }
    }
    p.index_buffer = indices.buffer;
    p.index_offset = indices.offset;
    p.index_type = 2;
    p.index_count = quads * 6;
  } else if (initiator.source_select == xenos::SourceSelect::kDMA) {
    gpu::Context::Upload indices;
    const gpu::Context::Upload* known = kept_indices ? &kept_indices->upload : uploads_.indices.Find(index_key);
    if (known) {
      indices = *known;
      if (!kept_indices) {
        touched_stream_ |= 1u << stream_block_;
      }
    } else {
      if (!index_bytes || !StreamAllocate((index_bytes + 3) & ~3u, 16, indices)) {
        return false;
      }
      const uint8_t* source = memory_->TranslatePhysical(draw.index_base & ~(index32 ? 3u : 1u));
      // 16-bit indices: 8-in-16 swaps every index; the other modes act on index pairs. An odd count reads the two
      // bytes after the last index (guest memory, mapped): the extra index is never drawn.
      CopySwapped(indices.data, source, index32 ? index_bytes : (index_bytes + 3) & ~3u, index_endian);
      stats_.index_bytes += index_bytes;
      uploads_.indices.Insert(index_key, indices);
    }
    p.index_buffer = indices.buffer;
    p.index_offset = indices.offset;
    p.index_type = index32 ? 2 : 1;
    p.index_count = count;
  } else {
    p.index_type = 0;
    p.index_count = count;
    p.first_vertex = uint32_t(std::max<int64_t>(std::max(vertex_offset, 0) - first_vertex, 0));
  }
  return true;
}

// These two shaders use c[al], c[al+1], HDR at c208 and literals c249..251.
// Keep the original GPU offsets. Unknown loop layouts take the full copy.
static bool LightWindow(uint64_t id, uint32_t loop, uint32_t first, uint32_t end,
                        uint32_t& start, uint32_t& count) {
  if (id != 0x0101000811D0C555ull && id != 0x0101000848DE5DD7ull) return false;
  start = (loop >> 8) & 255;
  count = (loop & 255) * 2;
  return first == 0 && end >= 252 && end <= 256 && count && start + count <= 208 &&
         ((loop >> 16) & 255) == 2;
}

static void CopyLightWindow(uint8_t* dst, const uint32_t* src, uint32_t start, uint32_t count) {
  std::memcpy(dst + start * 16, src + start * 4, count * 16);
  std::memcpy(dst + 208 * 16, src + 208 * 4, 16);
  std::memcpy(dst + 249 * 16, src + 249 * 4, 48);
}

bool DrawInputs::Constants(CommandStream& stream, const Regs& regs, const CommandStream::Draw& draw,
                           const ActiveShader& front_vs_,
                           const ActiveShader& front_ps_, bool nir_window, DrawPacket& p) {
  // The vertex and pixel float constants the shaders read (Shader::constant_first..end, the window sits anywhere in
  // the 256 registers: at c200 for many), up to the highest the game ever set (registers never written are not
  // read). They are copied at their place in a block bound at an offset of its own. A block copied for an earlier
  // draw is used again while no constant register was written since and it holds this draw's window.
  const bool pixel = regs.Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kColorDepth;
  const bool ranges = REXCVAR_GET(mw12_constant_ranges);
  uint64_t omit[2]{};
  uint32_t lo[2]{},hi[2]{};
  uint32_t first[2] = {}, end[2] = {};
  for (uint32_t i = 0; i < 2; ++i) {
    const ShaderLibrary::Shader* shader = i ? (pixel ? front_ps_.shader : nullptr) : front_vs_.shader;
    if (!shader) {
      continue;
    }
    first[i] = ranges ? shader->constant_first : 0;
    uint32_t shader_end = ranges ? shader->constant_end : 256u;
#if defined(__SWITCH__)
    // Pipelines translated into NIR read the literals from the registers too: the microcode's whole range.
    if (ranges && nir_window) {
      const LoadedShader* loaded = i ? front_ps_.loaded : front_vs_.loaded;
      if (loaded && !loaded->code.empty()) {
        first[i] = std::min(first[i], loaded->code_constant_first);
        shader_end = std::max(shader_end, loaded->code_constant_end);
        if(loaded->gap_end && loaded->gap_end<=draw.constant_extent[i] &&
           REXCVAR_GET(mw12_constant_gaps) && !REXCVAR_GET(mw12_verify_bindings)){
          lo[i]=loaded->gap_begin; hi[i]=loaded->gap_end;
          omit[i]=loaded->static_skip & (UINT64_MAX >> (64-std::min(draw.constant_extent[i]/4,64u)));
        }
      }
    }
#endif
    end[i] = std::min(shader_end, draw.constant_extent[i]);
    if (end[i] <= first[i]) {
      first[i] = end[i] = 0;
    }
  }
  const uint32_t* sources[2] = {regs.VertexConstants(), regs.PixelConstants()};
  const int32_t reuse_mode = stream.AluReuseMode();
  if (reuse_mode) {
    for (uint32_t i = 0; i < 2; ++i) constants_.dirty[i] |= stream.TakeAluWrites(i);
  }
  const bool direct_reuse = (reuse_mode == 2 || (reuse_mode == 1 && draw.direct_indexed)) &&
                            !stream.HasMmioAluWrites();
  if (reuse_mode == 2 && !direct_reuse) ++constants_.range_mmio_blocked;
  // Diagnostics (mw12_zero_ps_constants="<shader id hex>:<register>,..."): a pixel shader's float constant read
  // as zero, to see which term of an effect makes a difference.
  int32_t zero_register = -1;
  if (const std::string& zero = REXCVAR_GET(mw12_zero_ps_constants); !zero.empty() && front_ps_.shader) {
    const std::string id = fmt::format("{:X}", front_ps_.shader->resource_id);
    for (size_t at = 0; (at = zero.find(id + ":", at)) != std::string::npos; at += id.size()) {
      if (at == 0 || zero[at - 1] == ',') {
        zero_register = std::atoi(zero.c_str() + at + id.size() + 1);
        break;
      }
    }
  }
  uint32_t light_start = 0, light_count = 0;
  const uint32_t light_loop = regs.LoopConstants()[16];
  const bool light = pixel && front_ps_.shader && ranges && nir_window &&
      LightWindow(front_ps_.shader->resource_id, light_loop, first[1], end[1], light_start, light_count) &&
      zero_register < 0 && reuse_mode!=2 && !REXCVAR_GET(mw12_verify_bindings) && REXCVAR_GET(mw12_light_constants);
  if (stream_blocks_.empty()) {
    gpu::Context::Upload block;
    if (!StreamAllocate(256, 256, block)) {
      return false;
    }
  }
  for (uint32_t attempt = 0; attempt < 2; ++attempt) {
    const uint64_t generation = stream_generation_;
    const bool same_block = constants_.generation == generation;
    bool moved = false;
    for (uint32_t i = 0; i < 2 && !moved; ++i) {
      if (end[i] == first[i]) {
        if (!same_block) {
          // Nothing read: any offset of this block.
          constants_.offsets[i] = 0;
          constants_.first[i] = constants_.end[i] = 0;
          constants_.writes[i] = draw.constant_writes[i] - 1;
          constants_.original_values[i] = false;
        }
        continue;
      }
      const bool bank_unchanged = constants_.writes[i] == draw.constant_writes[i];
      const bool covers_range = same_block &&
          (!(constants_.skipped[i] & ~omit[i] & CommandStream::AluMask(first[i],end[i]))) && constants_.first[i] <= first[i] && constants_.end[i] >= end[i] &&
          (i == 0 || !constants_.sparse_light || (light && constants_.light_loop == light_loop));
      if (reuse_mode == 2 && direct_reuse && covers_range && !bank_unchanged &&
          constants_.original_values[i] && !(i == 1 && zero_register >= 0)) {
        ++constants_.range_candidates;
      }
      bool range_unchanged = false;
      if (!bank_unchanged && covers_range && direct_reuse && constants_.original_values[i]){
        uint64_t required=CommandStream::AluMask(first[i],end[i]);
        required &= ~omit[i];
        range_unchanged = !(constants_.dirty[i] & required);
      }
      if (covers_range && !(i == 1 && zero_register >= 0) && (bank_unchanged || range_unchanged)) {
        if (!bank_unchanged) ++constants_.range_hits;
        if (REXCVAR_GET(mw12_verify_bindings)) {
          const uint8_t* kept = stream_blocks_[stream_block_].buffer.data + constants_.offsets[i] + first[i] * 16;
          const bool differs =
              std::memcmp(kept, sources[i] + first[i] * 4, size_t(end[i] - first[i]) * 16) != 0;
          if (host_.VerifyInput(true, differs)) {
            REXLOG_WARN("[verify] reused {} constant block differs from the registers (c{}-c{}, writes {})",
                        i ? "pixel" : "vertex", first[i], end[i], draw.constant_writes[i]);
          }
        }
        continue;
      }
      gpu::Context::Upload block;
      TileLightCache::Entry* tile = nullptr;
      if (i == 1 && light && REXCVAR_GET(mw12_tile_light_cache)) {
        bool hit;
        tile = tile_light_cache_.lookup(generation,light_loop,sources[i],light_start,light_count,hit);
        if (hit) {
          constants_.skipped[i]=0;
          constants_.gap_lo[i]=constants_.gap_hi[i]=0;
          constants_.sparse_light=true;
          constants_.light_loop=light_loop;
          constants_.offsets[i]=tile->offset;
          constants_.first[i]=first[i]; constants_.end[i]=end[i];
          constants_.writes[i]=draw.constant_writes[i];
          constants_.dirty[i]=0; constants_.original_values[i]=true;
          continue;
        }
      }
      if (!StreamAllocate((end[i] - first[i]) * 16, 256, block, first[i] * 16)) {
        return false;
      }
      if (stream_generation_ != generation) {
        moved = true;  // a new stream block: what was kept is in the previous one
        break;
      }
      if (i == 1) {
        constants_.sparse_light = light;
        constants_.light_loop = light_loop;
      }
      if (i == 1 && light) {
        omit[i]=0;lo[i]=hi[i]=0;
        CopyLightWindow(block.data, sources[i], light_start, light_count);
        if(tile) tile_light_cache_.remember(*tile,generation,light_loop,sources[i],light_start,light_count,uint32_t(block.offset));
      } else {
        auto upload = [&](uint32_t begin,uint32_t limit){
        // The stream is CPU-uncached. Never overlap tail stores or read back the destination.
        auto* dst = block.data + begin * 16;
        const auto* src = reinterpret_cast<const uint8_t*>(sources[i] + begin * 4);
        size_t bytes = size_t(limit - begin) * 16;
        while (bytes >= 128) {
          __builtin_memcpy(dst, src, 64);
          __builtin_memcpy(dst+64, src+64, 64);
          dst+=128; src+=128; bytes-=128;
        }
        if (bytes & 64) { __builtin_memcpy(dst,src,64); dst+=64; src+=64; }
        if (bytes & 32) { __builtin_memcpy(dst,src,32); dst+=32; src+=32; }
        if (bytes & 16) __builtin_memcpy(dst,src,16);
        };
        if(omit[i]){
          uint32_t pos=first[i];
          for(uint64_t m=omit[i];m;){
            unsigned j=__builtin_ctzll(m);
            uint64_t tail=m>>j;
            unsigned n=tail==UINT64_MAX?64:__builtin_ctzll(~tail);
            upload(pos,j*4);pos=(j+n)*4;
            m=pos>=256?0:m&(UINT64_MAX << (pos/4));
          }
          upload(pos,end[i]);
        }
        else upload(first[i],end[i]);
      }
      if (i == 1 && zero_register >= int32_t(first[i]) && zero_register < int32_t(end[i])) {
        std::memset(block.data + zero_register * 16, 0, 16);
      }
      constants_.skipped[i]=omit[i];
      constants_.gap_lo[i]=lo[i]; constants_.gap_hi[i]=hi[i];
      constants_.offsets[i] = uint32_t(block.offset);
      constants_.first[i] = first[i];
      constants_.end[i] = end[i];
      constants_.writes[i] = (i == 1 && zero_register >= 0) ? ~0u : draw.constant_writes[i];
      constants_.dirty[i] = 0;
      constants_.original_values[i] = !(i == 1 && zero_register >= 0);
    }
    if (moved) {
      constants_.generation = UINT64_MAX;
      continue;
    }
    constants_.generation = generation;
    touched_stream_ |= 1u << stream_block_;
    p.constants = stream_blocks_[stream_block_].buffer.buffer;
    p.vs_constants = constants_.offsets[0];
    p.ps_constants = constants_.offsets[1];
    return true;
  }
  return false;
}


}  // namespace mw12::render
