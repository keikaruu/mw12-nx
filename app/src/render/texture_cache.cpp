// MW12 renderer: textures and samplers (see texture_cache.h).
//
// v1: images produced on the GPU (resolves) are sampled directly by address; textures loaded from guest
// memory (untiling and format conversion) come next, until then they get the dummy image.

#include "texture_cache.h"

#include "gpu/gpu.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_set>

#include <rex/cvar.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/system/xmemory.h>

REXCVAR_DEFINE_BOOL(mw12_cube_none_cache, true, "MW12",
                    "MW12 renderer: cube fetches without GPU-produced faces are remembered until an image appears near "
                    "a face (false: their 48 image lookups at every check, as before; an A/B)");
REXCVAR_DEFINE_BOOL(mw12_cube_current_no_upload, true, "MW12",
                    "MW12 renderer: a current assembled cube (reflection probe faces) needs no upload, so a draw "
                    "sampling it does not end the render pass (false: every such draw looks the cube up again)");
REXCVAR_DEFINE_BOOL(mw12_lock_probe, false, "MW12",
                    "MW12 diagnostics: wait/hold ticks and call counts of hot_copy_mutex_ in HotSnapshot (record) and "
                    "PollHotPages (ring), logged as [mw12r] lock probe");

namespace mw12::render {

REXCVAR_DECLARE(bool, mw12_zero_texture_check);

namespace xenos = rex::graphics::xenos;
namespace texture_util = rex::graphics::texture_util;

namespace {

// The conversions of a texture fetch the shader applies after sampling (MW12_SAMPLER in
// shader_common.h): bits 16-21 exp_adjust, 22-25 PWL gamma and 26-29 bias (2x - 1) per result
// component - the signs belong to the data components, mapped through the fetch swizzle.
uint32_t SamplerConversions(const uint32_t* fetch, int32_t extra_exp = 0) {
  xenos::xe_gpu_texture_fetch_t f;
  std::memcpy(&f, fetch, sizeof(f));
  const uint32_t signs = (fetch[0] >> 2) & 0xFF;
  const uint32_t swizzle = uint32_t(f.swizzle);
  uint32_t gamma = 0, biased = 0;
  for (uint32_t c = 0; c < 4; ++c) {
    const uint32_t select = (swizzle >> (c * 3)) & 7;
    if (select < 4) {
      const uint32_t sign = (signs >> (select * 2)) & 3;
      if (sign == uint32_t(xenos::TextureSign::kGamma)) {
        gamma |= 1u << c;
      } else if (sign == uint32_t(xenos::TextureSign::kUnsignedBiased)) {
        biased |= 1u << c;
      }
    }
  }
  const int32_t exp_adjust = std::clamp<int32_t>(int32_t(f.exp_adjust) + extra_exp, -32, 31);
  return ((uint32_t(exp_adjust) & 0x3F) << 16) | (gamma << 22) | (biased << 26);
}

// Position k of a 32-bit word's bytes after an endian swap (8-in-16, 8-in-32, 16-in-32).
uint32_t SwappedByte(uint32_t endian, uint32_t k) {
  switch (endian) {
    case 1: return k ^ 1;
    case 2:
    case 4:
    case 5: return 3 - k;
    case 3: return k ^ 2;
    default: return k;
  }
}

// 32-bit words of four 8-bit components: the resolve stored them with its endianness (and maybe red /
// blue swapped), the fetch reads them with its own. The host image holds the render target's components;
// the view picks the component each fetched byte came from.
uint32_t ComposeResolvedSwizzle(const xenos::xe_gpu_texture_fetch_t& f, uint32_t swizzle, VkFormat image_format,
                                uint32_t resolve_info) {
  const uint32_t fetch_format = uint32_t(f.format);
  if ((fetch_format != 6 && fetch_format != 14 && fetch_format != 50) || image_format != VK_FORMAT_R8G8B8A8_UNORM) {
    return swizzle;
  }
  const uint32_t resolve_endian = resolve_info & 7;
  const bool resolve_swap = (resolve_info >> 24) & 1;
  uint32_t composed = 0;
  for (uint32_t c = 0; c < 4; ++c) {
    uint32_t select = (swizzle >> (c * 3)) & 7;
    if (select < 4) {
      select = SwappedByte(resolve_endian, SwappedByte(uint32_t(f.endianness), select));
      if (resolve_swap && (select == 0 || select == 2)) {
        select ^= 2;
      }
    }
    composed |= select << (c * 3);
  }
  return composed;
}

// A resolve scales by 2^copy_dest_exp_bias on the way to memory; the host image holds the render target's
// values, a k_16_16(_16_16) render target's (fixed point, -32...32) as value / 32 in a snorm image.
int32_t ResolveBias(VkFormat image_format, uint32_t resolve_info) {
  int32_t bias = int32_t(resolve_info << 10) >> 26;
  if (image_format == VK_FORMAT_R16G16_SNORM || image_format == VK_FORMAT_R16G16B16A16_SNORM) {
    bias += 5;
  }
  return bias;
}

}  // namespace

bool TextureCache::Initialize(gpu::Context& vk, rex::memory::Memory* memory, gpu::Bindings& bindings) {
  vk_ = &vk;
  memory_ = memory;
  bindings_ = &bindings;
  page_epochs_ = std::make_unique<std::atomic<uint32_t>[]>(kPageCount);
  region_epochs_ = std::make_unique<std::atomic<uint32_t>[]>(kPageCount >> kRegionShift);
  texture_pages_ = std::make_unique<std::atomic<uint64_t>[]>(kPageCount / 64);
  page_faults_ = std::make_unique<std::atomic<uint32_t>[]>(kPageCount);
  hot_bits_ = std::make_unique<std::atomic<uint64_t>[]>(kPageCount / 64);
  dynamic_pages_ = std::make_unique<std::atomic<uint16_t>[]>(kPageCount);
  invalidation_handle_ = memory_->RegisterPhysicalMemoryInvalidationCallback(InvalidationThunk, this);
  if (handles()) {
    image_handles_[0].assign(kHeap2D, 0);
    image_handles_[1].assign(kHeap3D, 0);
    image_handles_[2].assign(kHeapCube, 0);
    sampler_handles_.assign(kHeapSamplers, 0);
  }
  REXLOG_INFO("[mw12r] texture handles for shaders: {}", handles() ? "yes" : "no");
  return CreateDummies();
}

std::pair<uint32_t, uint32_t> TextureCache::InvalidationThunk(void* context, uint32_t start, uint32_t length,
                                                              bool exact_range) {
  (void)exact_range;
  // On the CPU thread that wrote (under the memory system's lock): counts and stamps.
  auto* cache = static_cast<TextureCache*>(context);
  if (length) {
    const uint32_t first = (start & 0x1FFFFFFF) >> 12;
    const uint32_t last = std::min<uint32_t>(((start & 0x1FFFFFFF) + length - 1) >> 12, kPageCount - 1);
    // A fault is one page; whole heaps come when every watch is dropped, and ranges when some are.
    if (last - first < 16 && !dropping_watches_) {
      cache->CountFaults(first, last);
    }
    cache->Stamp(first, last);
  }
  // Only the pages written stop being watched (the textures there reload and watch them again).
  return {start, length};
}

void TextureCache::Stamp(uint32_t first_page, uint32_t last_page) {
  const uint32_t epoch = write_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  bool texture = false;
  for (uint32_t page = first_page; page <= last_page; ++page) {
    page_epochs_[page].store(epoch, std::memory_order_release);
    region_epochs_[page >> kRegionShift].store(epoch, std::memory_order_release);
    texture |= (texture_pages_[page >> 6].load(std::memory_order_relaxed) >> (page & 63)) & 1;
  }
  if (texture) {
    texture_write_epoch_.fetch_add(1, std::memory_order_acq_rel);
  }
  stamps_done_.fetch_add(1, std::memory_order_acq_rel);
}

void TextureCache::Stamp(const std::vector<uint32_t>& pages) {
  const uint32_t epoch = write_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  bool texture = false;
  for (uint32_t page : pages) {
    page_epochs_[page].store(epoch, std::memory_order_release);
    region_epochs_[page >> kRegionShift].store(epoch, std::memory_order_release);
    texture |= (texture_pages_[page >> 6].load(std::memory_order_relaxed) >> (page & 63)) & 1;
  }
  if (texture) {
    texture_write_epoch_.fetch_add(1, std::memory_order_acq_rel);
  }
  stamps_done_.fetch_add(1, std::memory_order_acq_rel);
}

void TextureCache::CountFaults(uint32_t first_page, uint32_t last_page) {
  watch_faults_.fetch_add(1, std::memory_order_relaxed);
  const uint32_t frame = poll_frame_.load(std::memory_order_relaxed) & 0xFFFFFF;
  for (uint32_t page = first_page; page <= last_page; ++page) {
    const uint32_t record = page_faults_[page].load(std::memory_order_relaxed);
    const uint32_t count =
        ((frame - (record >> 8)) & 0xFFFFFF) <= kHotWindowFrames ? std::min<uint32_t>((record & 0xFF) + 1, 255) : 1;
    page_faults_[page].store((frame << 8) | count, std::memory_order_relaxed);
    const uint64_t bit = uint64_t(1) << (page & 63);
    if (count >= kHotFaults && hot_enabled_ && !Hot(page) && !DynamicPage(page)) {
      // Set before the caller stamps the page: a texture load that sees the stamp does not watch it again.
      hot_bits_set_.fetch_add(1, std::memory_order_acq_rel);
      if (hot_bits_[page >> 6].fetch_or(bit, std::memory_order_acq_rel) & bit) {
        hot_bits_set_.fetch_sub(1, std::memory_order_relaxed);
        continue;
      }
      std::lock_guard<std::mutex> lock(hot_mutex_);
      new_hot_.push_back(page);
    }
  }
}

void TextureCache::Watch(uint32_t physical, uint32_t length) {
  if (!length) {
    return;
  }
  if (!hot_bits_set_.load(std::memory_order_acquire)) {
    memory_->EnablePhysicalMemoryAccessCallbacks(physical, length, true, false);
    return;
  }
  // The runs of pages that are not hot.
  const uint32_t end = physical + length;
  const uint32_t first = physical >> 12, last = std::min<uint32_t>((end - 1) >> 12, kPageCount - 1);
  uint32_t run = first;
  for (uint32_t page = first; page <= last + 1; ++page) {
    if (page <= last && !Hot(page)) {
      continue;
    }
    if (page > run) {
      const uint32_t begin = std::max(physical, run << 12);
      const uint32_t stop = std::min(end, page << 12);
      memory_->EnablePhysicalMemoryAccessCallbacks(begin, stop - begin, true, false);
    }
    run = page + 1;
  }
}

thread_local bool TextureCache::dropping_watches_ = false;

void TextureCache::DropWatches(uint32_t physical, uint32_t length) {
  dropping_watches_ = true;
  memory_->DropPhysicalWatches(physical, length);
  dropping_watches_ = false;
}

size_t TextureCache::DropOldWatches(uint32_t min_age, size_t max_count) {
  const uint32_t frame = frame_.load(std::memory_order_relaxed);
  old_textures_.clear();
  for (auto& [key, texture] : textures_) {
    if (texture.watched && frame - texture.last_used > min_age) {
      old_textures_.push_back(&texture);
    }
  }
  const size_t count = std::min(max_count, old_textures_.size());
  std::partial_sort(old_textures_.begin(), old_textures_.begin() + count, old_textures_.end(),
                    [](const Texture* a, const Texture* b) { return a->last_used < b->last_used; });
  for (size_t i = 0; i < count; ++i) {
    Texture& texture = *old_textures_[i];
    DropWatches(texture.first_page << 12, (texture.last_page - texture.first_page + 1) << 12);
    if (texture.mip_first_page <= texture.mip_last_page) {
      DropWatches(texture.mip_first_page << 12, (texture.mip_last_page - texture.mip_first_page + 1) << 12);
    }
    texture.watched = false;
  }
  return count;
}

void TextureCache::RelievePressure(uint32_t min_age) {
  size_t pooled = 0;
  for (auto& [key, images] : image_pool_) {
    for (const PooledImage& image : images) {
      gpu::DestroyImageLater(*vk_, image.image, image.allocation);
      ++pooled;
    }
  }
  image_pool_.clear();
  image_pool_order_.clear();
  image_pool_first_ = 0;
  const VkDeviceSize pooled_bytes = image_pool_bytes_;
  image_pool_bytes_ = 0;
  // The images of the textures released now come back to the pool once the GPU is done with them (DestroyLater):
  // no pooling for a while, they are destroyed instead.
  pool_off_until_ = frame_.load(std::memory_order_relaxed) + 600;
  const size_t evicted = EvictUnused(min_age, SIZE_MAX);
  static uint32_t logged = 0;
  if (logged++ < 20 || logged % 30 == 0) {
    REXLOG_WARN("[mw12r] memory short ({} times): {} pooled images ({} MB) destroyed, {} textures unused for {} "
                "frames released",
                logged, pooled, pooled_bytes >> 20, evicted, min_age);
  }
  memory_short_ = false;
}

size_t TextureCache::EvictUnused(uint32_t min_age, size_t max_count) {
  const uint32_t frame = frame_.load(std::memory_order_relaxed);
  using Candidate=std::pair<uint32_t,uint64_t>;
  Candidate local[16];
  std::vector<Candidate> pressure;
  const bool incremental=max_count==16;
  size_t count=0;
  if(incremental){
    const size_t n=textures_.bucket_count(), part=sweep_quarter_;
    sweep_quarter_=(part+1)%4;
    for(size_t bucket=n*part/4;bucket<n*(part+1)/4;++bucket){
      for(auto it=textures_.begin(bucket);it!=textures_.end(bucket);++it){
        const Texture& tex=it->second;
        if(!tex.image || frame-tex.last_used<=min_age)continue;
        Candidate entry{tex.last_used,it->first};
        if(count==16){
          if(!(entry<local[0]))continue;
          std::pop_heap(local,local+count);--count;
        }
        local[count++]=entry;
        std::push_heap(local,local+count);
      }
    }
    std::sort_heap(local,local+count);
  }else{
    for(const auto& [key,texture]:textures_)
      if(texture.image && frame-texture.last_used>min_age)pressure.emplace_back(texture.last_used,key);
    count=std::min(max_count,pressure.size());
    std::partial_sort(pressure.begin(),pressure.begin()+count,pressure.end());
  }
  if(!count)return 0;
  const Candidate* old=incremental?local:pressure.data();
  std::unordered_set<const Texture*> gone;
  const Texture* released[16]{};
  uint64_t filter=0;
  auto bit=[](const Texture* p){return uint64_t(1)<<((reinterpret_cast<uintptr_t>(p)>>4)&63);};
  auto removed=[&](const Texture* p){
    if(!incremental)return gone.count(p)!=0;
    return (filter&bit(p)) && std::find(released,released+count,p)!=released+count;
  };
  for (size_t i = 0; i < count; ++i) {
    auto it = textures_.find(old[i].second);
    Texture& texture = it->second;
    if (texture.watched) {
      DropWatches(texture.first_page << 12, (texture.last_page - texture.first_page + 1) << 12);
      if (texture.mip_first_page <= texture.mip_last_page) {
        DropWatches(texture.mip_first_page << 12, (texture.mip_last_page - texture.mip_first_page + 1) << 12);
      }
    }
    if (texture.streaming) {
      SetDynamicPages(texture, false);
    }
    if(incremental){released[i]=&texture;filter|=bit(&texture);}else gone.insert(&texture);
    Release(texture);
    textures_.erase(it);
  }
  // Remembered bindings of these textures go; the draws' memo follows gpu_epoch_.
  for (size_t i = 0; i < (size_t(1) << kBindingCacheBits); ++i) {
    if (binding_cache_[i].valid && removed(binding_cache_[i].texture)) binding_cache_[i].valid = false;
  }
  if (removed(last_texture_)) last_texture_ = nullptr;
  old_textures_.clear();
  ++gpu_epoch_;
  evicted_ += count;
  return count;
}

void TextureCache::CheckZeroLoads() {
  uint64_t zero = 0, filled = 0;
  for (auto& [key, texture] : textures_) {
    if (!texture.zero_load || !texture.slot) {
      continue;
    }
    ++zero;
    const uint8_t* memory = memory_->TranslatePhysical(texture.zero_address);
    if (std::all_of(memory, memory + texture.zero_bytes, [](uint8_t b) { return b == 0; })) {
      continue;
    }
    ++filled;
    texture.zero_load = false;  // logged once
    const bool dirty = Dirty(texture);
    bool hot = false;
    for (uint32_t page = texture.first_page; page <= texture.last_page; ++page) {
      hot |= Hot(page);
    }
    REXLOG_INFO("[zero-tex] {:08X} bytes {} pages {} {}x{} vk {} levels {} loaded frame {} now {}: memory written since, {} "
                "(watched {}, streaming {}, hot pages {}, last used {})",
                texture.zero_address, texture.zero_bytes, texture.last_page - texture.first_page + 1, texture.width, texture.height,
                uint32_t(texture.format), texture.levels, texture.load_frame, frame_.load(std::memory_order_relaxed),
                dirty ? "reload due" : "MISSED (no reload due)", texture.watched, texture.streaming, hot,
                texture.last_used);
  }
  static uint32_t calls = 0;
  if ((++calls & 15) == 1) {
    REXLOG_INFO("[zero-tex] textures still read as zero: {} (filled since: {})", zero, filled);
  }
}

namespace {
inline uint64_t ProbeTicks() {
#if defined(__aarch64__)
  uint64_t value;
  asm volatile("mrs %0, cntpct_el0" : "=r"(value));
  return value;
#else
  return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}
}  // namespace

void TextureCache::PollHotPages(uint32_t frame, bool enabled) {
  poll_frame_.store(frame, std::memory_order_relaxed);
  if (!enabled) {
    return;
  }
  hot_enabled_ = true;
  const bool probe = REXCVAR_GET(mw12_lock_probe);
  lock_probe_.store(probe, std::memory_order_relaxed);
  const uint64_t poll_start = probe ? ProbeTicks() : 0;
  // Counts the wait of one hot_copy_mutex_ acquisition below (probe on only).
  auto lock_copy = [&]() {
    if (!probe) {
      return std::unique_lock<std::mutex>(hot_copy_mutex_);
    }
    const uint64_t t0 = ProbeTicks();
    std::unique_lock<std::mutex> l(hot_copy_mutex_);
    probe_[5].fetch_add(ProbeTicks() - t0, std::memory_order_relaxed);
    probe_[7].fetch_add(1, std::memory_order_relaxed);
    return l;
  };
  struct PollEnd {
    TextureCache* self;
    uint64_t start;
    ~PollEnd() {
      if (start) {
        self->probe_[4].fetch_add(1, std::memory_order_relaxed);
        self->probe_[6].fetch_add(ProbeTicks() - start, std::memory_order_relaxed);
      }
    }
  } poll_end{this, poll_start};
  {
    std::lock_guard<std::mutex> lock(hot_mutex_);
    auto copy_lock = lock_copy();
    for (uint32_t page : new_hot_) {
      HotPage hot;
      hot.page = page;
      hot.changed_frame = frame;
      hot_.push_back(std::move(hot));
    }
    new_hot_.clear();
  }
  if (hot_.empty()) {
    return;
  }
  hot_stamped_.clear();
  uint64_t changes = 0;
  for (size_t i = 0; i < hot_.size();) {
    HotPage& hot = hot_[i];
    const uint8_t* memory = memory_->TranslatePhysical(hot.page << 12);
    // A streaming texture's page (made dynamic after it became hot): its texture reads live memory once a frame.
    bool drop = DynamicPage(hot.page);
    // The copies are what texture loads read for hot pages (HotSnapshot): written under hot_copy_mutex_, and stamped
    // after (below), so a load that read a copy before it changed reloads. The compare reads this thread's own copy.
    if (drop) {
    } else if (!hot.copy) {
      // Found hot after a write: as written once more (a texture loaded meanwhile may hold the page from before).
      if (i >= kMaxHotPages) {
        drop = true;
      } else {
        auto copy = std::make_unique<uint8_t[]>(4096);
        std::memcpy(copy.get(), memory, 4096);
        auto copy_lock = lock_copy();
        hot.copy = std::move(copy);
        hot_stamped_.push_back(hot.page);
      }
    } else if (std::memcmp(hot.copy.get(), memory, 4096) != 0) {
      {
        auto copy_lock = lock_copy();
        std::memcpy(hot.copy.get(), memory, 4096);
      }
      hot.changed_frame = frame;
      hot_stamped_.push_back(hot.page);
      ++changes;
    } else if (frame - hot.changed_frame > kHotExpireFrames) {
      drop = true;
    }
    if (drop) {
      // Watched again: cleared before the stamp, so a texture load that sees the stamp watches the page, and the
      // ones that read it before reload.
      hot_bits_[hot.page >> 6].fetch_and(~(uint64_t(1) << (hot.page & 63)), std::memory_order_acq_rel);
      hot_bits_set_.fetch_sub(1, std::memory_order_relaxed);
      hot_stamped_.push_back(hot.page);
      auto copy_lock = lock_copy();
      hot_[i] = std::move(hot_.back());
      hot_.pop_back();
      continue;
    }
    ++i;
  }
  if (!hot_stamped_.empty()) {
    Stamp(hot_stamped_);
  }
  hot_count_.store(hot_.size(), std::memory_order_relaxed);
  hot_changes_.fetch_add(changes, std::memory_order_relaxed);
}

const uint8_t* TextureCache::HotSnapshot(uint32_t first_page, uint32_t page_count, std::vector<uint8_t>& scratch) {
  if (!page_count || !hot_bits_set_.load(std::memory_order_acquire)) {
    return nullptr;
  }
  page_count = std::min(page_count, kPageCount - std::min(first_page, kPageCount));
  if (!page_count || !AnyHot(first_page, first_page + page_count - 1)) {
    return nullptr;
  }
  const bool probe = lock_probe_.load(std::memory_order_relaxed);
  const uint64_t t0 = probe ? ProbeTicks() : 0;
  std::lock_guard<std::mutex> copy_lock(hot_copy_mutex_);
  struct SnapEnd {
    TextureCache* self;
    uint64_t t0, t1;
    size_t scanned;
    ~SnapEnd() {
      if (t0) {
        self->probe_[0].fetch_add(1, std::memory_order_relaxed);
        self->probe_[1].fetch_add(t1 - t0, std::memory_order_relaxed);
        self->probe_[2].fetch_add(ProbeTicks() - t1, std::memory_order_relaxed);
        self->probe_[3].fetch_add(scanned, std::memory_order_relaxed);
      }
    }
  } snap_end{this, t0, probe ? ProbeTicks() : 0, hot_.size()};
  bool any = false;
  for (const HotPage& hot : hot_) {
    if (hot.copy && hot.page - first_page < page_count) {
      any = true;
      break;
    }
  }
  if (!any) {
    return nullptr;  // hot, but not polled yet: its first poll stamps it (the texture reloads)
  }
  scratch.resize(size_t(page_count) << 12);
  std::memcpy(scratch.data(), memory_->TranslatePhysical(first_page << 12), scratch.size());
  uint64_t differ = 0;
  for (const HotPage& hot : hot_) {
    if (!hot.copy || hot.page - first_page >= page_count) {
      continue;
    }
    uint8_t* page = scratch.data() + (size_t(hot.page - first_page) << 12);
    if (std::memcmp(page, hot.copy.get(), 4096) != 0) {
      ++differ;
      std::memcpy(page, hot.copy.get(), 4096);
    }
  }
  hot_snapshot_loads_.fetch_add(1, std::memory_order_relaxed);
  hot_snapshot_differ_.fetch_add(differ, std::memory_order_relaxed);
  return scratch.data();
}

void TextureCache::MarkTexturePages(uint32_t first_page, uint32_t last_page) {
  for (uint32_t page = first_page; page <= last_page && page < kPageCount; ++page) {
    texture_pages_[page >> 6].fetch_or(uint64_t(1) << (page & 63), std::memory_order_relaxed);
  }
}

bool TextureCache::PagesWritten(uint32_t first_page, uint32_t last_page, uint32_t epoch) const {
  for (uint32_t region = first_page >> kRegionShift; first_page <= last_page && region <= last_page >> kRegionShift;
       ++region) {
    if (region_epochs_[region].load(std::memory_order_acquire) <= epoch) {
      continue;
    }
    const uint32_t first = std::max(first_page, region << kRegionShift);
    const uint32_t last = std::min(last_page, ((region + 1) << kRegionShift) - 1);
    for (uint32_t page = first; page <= last; ++page) {
      if (page_epochs_[page].load(std::memory_order_acquire) > epoch) {
        return true;
      }
    }
  }
  return false;
}

bool TextureCache::StillMemoryTexture(const uint32_t* fetch) const {
  if (((fetch[5] >> 9) & 3) == uint32_t(xenos::DataDimension::kCube)) {
    return false;  // may be assembled from GPU images now
  }
  if (!IsPlain2D(fetch) || !gpu_images_) {
    return true;
  }
  GpuImage image;
  const uint32_t address = ((fetch[1] >> 12) & 0xFFFFF) << 12;
  return !gpu_images_(address, false, image) || !image.image;
}

uint64_t TextureCache::ContentHash(const uint8_t* data, uint32_t bytes) {
  // 512 words spread over the base level (a video frame differs almost everywhere from the next).
  constexpr uint32_t kWords = 512;
  uint64_t hash = 0xCBF29CE484222325ull ^ bytes;
  if (bytes < kWords * 8) {
    for (uint32_t i = 0; i < bytes; ++i) hash = (hash ^ data[i]) * 0x100000001B3ull;
    return hash;
  }
  for (uint32_t i = 0; i < kWords; ++i) {
    uint64_t word;
    std::memcpy(&word, data + (bytes / kWords) * i, 8);
    hash = (hash ^ word) * 0x100000001B3ull;
  }
  return hash;
}

TextureCache::StreamingVerdict TextureCache::StreamingCheck(Texture& texture) {
  // Live memory against the bytes loaded last (both live: no hot page copies are involved any more).
  const uint32_t frame = frame_.load(std::memory_order_relaxed);
  const uint64_t hash = texture.content_bytes
                            ? ContentHash(memory_->TranslatePhysical(texture.content_address), texture.content_bytes)
                            : ~texture.content_hash;
  const bool changed = hash != texture.content_hash;
  if (changed) {
    texture.change_frame = frame;
  }
  StreamingVerdict verdict;
  if (frame - texture.change_frame >= kDynamicStopFrames) {
    verdict = StreamingVerdict::kStop;  // not written for a while: watched again (Load)
    ++stream_stats_[3];
  } else if (texture.video_plane && !changed) {
    verdict = StreamingVerdict::kKeep;  // the frame shown (the videos run at 30 fps, the game at 60)
    ++stream_stats_[1];
  } else {
    verdict = StreamingVerdict::kReload;
    ++stream_stats_[2];
  }
  if ((++stream_stats_[0] & 255) == 0) {
    REXLOG_INFO("[mw12r] video planes due: {} | same frame kept {} | reloaded {} | stopped being dynamic {} | made "
                "dynamic {} | an older frame read {}",
                stream_stats_[0], stream_stats_[1], stream_stats_[2], stream_stats_[3], stream_stats_[4],
                stream_stats_[5]);
  }
  return verdict;
}

void TextureCache::SetDynamicPages(const Texture& texture, bool on) {
  const auto mark = [&](uint32_t first, uint32_t last) {
    for (uint32_t page = first; page <= last && page < kPageCount; ++page) {
      if (on) {
        dynamic_pages_[page].fetch_add(1, std::memory_order_relaxed);
      } else if (dynamic_pages_[page].load(std::memory_order_relaxed)) {
        dynamic_pages_[page].fetch_sub(1, std::memory_order_relaxed);
      }
    }
  };
  mark(texture.first_page, texture.last_page);
  mark(texture.mip_first_page, texture.mip_last_page);
}

bool TextureCache::Dirty(const Texture& texture) const {
  if (!texture.slot) {
    return false;
  }
  return PagesWritten(texture.first_page, texture.last_page, texture.load_epoch) ||
         PagesWritten(texture.mip_first_page, texture.mip_last_page, texture.load_epoch);
}

void TextureCache::Release(Texture& texture) {
  if (!texture.image) {
    return;
  }
  gpu::DestroyViewLater(*vk_, texture.view);
  const uint32_t heap = texture.heap, slot = texture.slot;
  if (slot) {
    vk_->DestroyLater([this, heap, slot]() { free_slots_[heap].push_back(slot); });
  }
  if (texture.pooled) {
    const uint64_t key = PoolKey(texture.kind, texture.format, texture.width, texture.height, texture.depth,
                                 texture.levels, texture.kind == gpu::ImageKind::k3D ? 1 : texture.layers);
    const PooledImage pooled{texture.image, texture.allocation, gpu::MemorySize(*vk_, texture.allocation)};
    vk_->DestroyLater([this, key, pooled]() { PoolImage(key, pooled); });
  } else {
    gpu::DestroyImageLater(*vk_, texture.image, texture.allocation);
  }
  texture = Texture();
}

uint64_t TextureCache::PoolKey(gpu::ImageKind kind, VkFormat format, uint32_t width, uint32_t height,
                               uint32_t depth, uint32_t levels, uint32_t layers) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (const uint64_t v : {uint64_t(kind), uint64_t(uint32_t(format)), uint64_t(width),
                           uint64_t(height), uint64_t(depth), uint64_t(levels), uint64_t(layers)}) {
    h = (h ^ v) * 0x100000001B3ull;
    h ^= h >> 29;
  }
  return h;
}

bool TextureCache::TakePooledImage(uint64_t key, gpu::ImageHandle& image, gpu::Memory& allocation) {
  if (((pool_hits_ + pool_misses_ + 1) & 1023) == 0) {
    REXLOG_INFO("[mw12r] texture image pool: {} hits, {} misses, {:.1f} MB kept | {} unused textures released, {} "
                "loaded now",
                pool_hits_, pool_misses_, double(image_pool_bytes_) / (1024.0 * 1024.0), evicted_, textures_.size());
  }
  auto it = image_pool_.find(key);
  if (it == image_pool_.end() || it->second.empty()) {
    ++pool_misses_;
    return false;
  }
  const PooledImage pooled = it->second.back();
  it->second.pop_back();
  image_pool_bytes_ -= pooled.bytes;
  image = pooled.image;
  allocation = pooled.allocation;
  ++pool_hits_;
  return true;
}

void TextureCache::PoolImage(uint64_t key, const PooledImage& pooled) {
  constexpr VkDeviceSize kPoolBytes = VkDeviceSize(96) << 20;
  if (!vk_ || pooled.bytes > kPoolBytes / 4 || frame_.load(std::memory_order_relaxed) < pool_off_until_) {
    if (vk_) gpu::DestroyImage(*vk_, pooled.image, pooled.allocation);
    return;
  }
  image_pool_[key].push_back(pooled);
  image_pool_order_.push_back(key);
  image_pool_bytes_ += pooled.bytes;
  // Over the cap: images of the oldest keys go (an order entry whose image was taken since drops nothing).
  while (image_pool_bytes_ > kPoolBytes && image_pool_first_ < image_pool_order_.size()) {
    auto it = image_pool_.find(image_pool_order_[image_pool_first_++]);
    if (it != image_pool_.end() && !it->second.empty()) {
      const PooledImage old = it->second.front();
      it->second.erase(it->second.begin());
      image_pool_bytes_ -= old.bytes;
      gpu::DestroyImage(*vk_, old.image, old.allocation);
    }
  }
  if (image_pool_first_ > 4096 && image_pool_first_ * 2 > image_pool_order_.size()) {
    image_pool_order_.erase(image_pool_order_.begin(), image_pool_order_.begin() + ptrdiff_t(image_pool_first_));
    image_pool_first_ = 0;
  }
}

uint32_t TextureCache::AllocateSlot(uint32_t heap) {
  if (!free_slots_[heap].empty()) {
    const uint32_t slot = free_slots_[heap].back();
    free_slots_[heap].pop_back();
    return slot;
  }
  uint32_t& next = heap == 1 ? next_3d_slot_ : heap == 2 ? next_cube_slot_ : next_2d_slot_;
  const uint32_t size = heap == 1 ? kHeap3D : heap == 2 ? kHeapCube : kHeap2D;
  return next < size ? next++ : 0;
}

void TextureCache::Shutdown() {
  if (!vk_) {
    return;
  }
  for (auto& [key, images] : image_pool_) {
    for (const PooledImage& pooled : images) gpu::DestroyImage(*vk_, pooled.image, pooled.allocation);
  }
  image_pool_.clear();
  image_pool_bytes_ = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    gpu::DestroyView(*vk_, dummy_views_[i]);
    gpu::DestroyImage(*vk_, dummy_images_[i], dummy_allocations_[i]);
  }
  for (gpu::SamplerHandle sampler : sampler_objects_) {
    gpu::DestroySampler(*vk_, sampler);
  }
  sampler_objects_.clear();
  for (auto& [serial, views] : gpu_views_) {
    for (const GpuView& view : views) {
      gpu::DestroyView(*vk_, view.view);
    }
  }
  gpu_views_.clear();
  for (auto& [key, texture] : textures_) {
    gpu::DestroyView(*vk_, texture.view);
    gpu::DestroyImage(*vk_, texture.image, texture.allocation);
  }
  textures_.clear();
  for (auto& [key, cube] : cubes_) {
    for (const GpuView& view : cube.views) {
      gpu::DestroyView(*vk_, view.view);
    }
    gpu::DestroyImage(*vk_, cube.image, cube.allocation);
  }
  cubes_.clear();
  no_cubes_.clear();
  if (invalidation_handle_) {
    memory_->UnregisterPhysicalMemoryInvalidationCallback(invalidation_handle_);
    invalidation_handle_ = nullptr;
  }
  vk_ = nullptr;
}

bool TextureCache::CreateDummies() {
  const gpu::ImageKind kinds[3] = {gpu::ImageKind::k2D, gpu::ImageKind::k3D, gpu::ImageKind::kCube};
  const gpu::ViewKind view_kinds[3] = {gpu::ViewKind::k2D, gpu::ViewKind::k3D, gpu::ViewKind::kCube};
  for (uint32_t i = 0; i < 3; ++i) {
    gpu::ImageDesc desc;
    desc.kind = kinds[i];
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    desc.usage = gpu::usage::kSampled | gpu::usage::kCopyDst;
    if (!gpu::CreateImage(*vk_, desc, dummy_images_[i], dummy_allocations_[i])) {
      return false;
    }
    gpu::ViewDesc view;
    view.kind = view_kinds[i];
    view.format = VK_FORMAT_R8G8B8A8_UNORM;
    if (!gpu::CreateView(*vk_, dummy_images_[i], view, dummy_views_[i])) {
      return false;
    }
    WriteImage(i, 0, dummy_views_[i]);
  }
  // Sampler slot 0: linear, clamp.
  const uint32_t default_fetch[6] = {0x00000000 | (2u << 10) | (2u << 13) | (2u << 16), 0,
                                     0, (1u << 19) | (1u << 21), 0, 0};
  SamplerSlot(default_fetch);
  return true;
}

void TextureCache::WriteImage(uint32_t heap, uint32_t slot, gpu::ViewHandle view) {
  const uint32_t word = bindings_->WriteImage(heap, slot, view);
  if (heap < 3 && slot < image_handles_[heap].size()) {
    image_handles_[heap][slot] = word;
  }
}

void TextureCache::WriteSampler(uint32_t slot, gpu::SamplerHandle sampler) {
  const uint32_t word = bindings_->WriteSampler(slot, sampler);
  if (slot < sampler_handles_.size()) {
    sampler_handles_[slot] = word;
  }
}

uint32_t TextureCache::SamplerSlot(const uint32_t* fetch) {
  xenos::xe_gpu_texture_fetch_t f;
  std::memcpy(&f, fetch, sizeof(f));
  const uint32_t clamp = (fetch[0] >> 10) & 0x1FF;
  const uint32_t filters = (fetch[3] >> 19) & 0x3FF;  // mag, min, mip, aniso
  const uint32_t lod = (fetch[4] >> 2) & 0xF;        // mip_min_level (bits 2-5)
  const uint32_t lod_bias = (fetch[4] >> 12) & 0x3FF;  // signed, 5 fractional bits
  const uint64_t key = clamp | (uint64_t(filters) << 9) | (uint64_t(uint32_t(f.border_color)) << 19) |
                       (uint64_t(lod) << 21) | (uint64_t(lod_bias) << 25) | (uint64_t(anisotropy_cap_) << 40);
  if (auto it = samplers_.find(key); it != samplers_.end()) {
    return it->second;
  }
  const auto address_mode = [](uint32_t mode) {
    switch (mode) {
      case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
      case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
      case 2:
      case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      case 3:
      case 5: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
      default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    }
  };
  gpu::SamplerDesc info;
  info.mag_linear = uint32_t(f.mag_filter) != 0;
  info.min_linear = uint32_t(f.min_filter) != 0;
  info.mip_linear = uint32_t(f.mip_filter) == 1;
  info.address[0] = address_mode(uint32_t(f.clamp_x));
  info.address[1] = address_mode(uint32_t(f.clamp_y));
  info.address[2] = address_mode(uint32_t(f.clamp_z));
  info.min_lod = float(lod);
  info.max_lod = uint32_t(f.mip_filter) == 2 ? 0.0f : VK_LOD_CLAMP_NONE;
  info.lod_bias = float(int32_t(lod_bias << 22) >> 22) / 32.0f;
  const uint32_t aniso = uint32_t(f.aniso_filter);
  ++anisotropy_requests_[aniso & 7];
  if (aniso >= 2 && aniso <= 5) {
    info.max_anisotropy = float(1u << (aniso - 1));
    if (anisotropy_cap_) {
      info.max_anisotropy = std::min(info.max_anisotropy, float(anisotropy_cap_));
    }
  }
  info.border = uint32_t(f.border_color) == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                                                   : uint32_t(f.border_color) == 0 ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
                                                                                   : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  gpu::SamplerHandle sampler = VK_NULL_HANDLE;
  if (sampler_objects_.size() >= kHeapSamplers ||
      !gpu::CreateSampler(*vk_, info, sampler)) {
    return 0;
  }
  const uint32_t slot = uint32_t(sampler_objects_.size());
  sampler_objects_.push_back(sampler);
  WriteSampler(slot, sampler);
  samplers_.emplace(key, slot);
  return slot;
}

uint32_t TextureCache::GpuImageSlot(const GpuImage& image, uint32_t swizzle) {
  std::vector<GpuView>& views = gpu_views_[image.serial];
  for (const GpuView& view : views) {
    if (view.swizzle == swizzle) {
      return view.slot;
    }
  }
  gpu::ViewDesc view_info;
  view_info.format = image.format;
  view_info.SetSwizzle(swizzle);
  // A resolved depth buffer is sampled as its depth.
  view_info.aspects = image.depth ? gpu::kDepth : gpu::kColor;
  gpu::ViewHandle view = VK_NULL_HANDLE;
  if (!gpu::CreateView(*vk_, image.image, view_info, view)) {
    return 0;
  }
  const uint32_t slot = AllocateSlot(0);
  if (!slot) {
    gpu::DestroyView(*vk_, view);
    return 0;
  }
  WriteImage(0, slot, view);
  views.push_back({swizzle, view, slot});
  return slot;
}

uint32_t TextureCache::AssembledCubeSlot(AssembledCube& cube, uint32_t swizzle) {
  for (const GpuView& view : cube.views) {
    if (view.swizzle == swizzle) {
      return view.slot;
    }
  }
  gpu::ViewDesc view_info;
  view_info.kind = gpu::ViewKind::kCube;
  view_info.format = cube.format;
  view_info.SetSwizzle(swizzle);
  view_info.levels = cube.levels;
  gpu::ViewHandle view = VK_NULL_HANDLE;
  if (!gpu::CreateView(*vk_, cube.image, view_info, view)) {
    return 0;
  }
  const uint32_t slot = AllocateSlot(2);
  if (!slot) {
    gpu::DestroyView(*vk_, view);
    return 0;
  }
  WriteImage(2, slot, view);
  cube.views.push_back({swizzle, view, slot});
  return slot;
}

void TextureCache::ReleaseGpuImage(uint64_t serial) {
  // An assembled cube that copied from this image is checked again (its faces now map to another image), whether
  // or not the image ever had views of its own.
  LogCubeEvent(serial, false);
  auto it = gpu_views_.find(serial);
  if (it == gpu_views_.end()) {
    return;
  }
  ++gpu_epoch_;  // cached bindings may name its views
  for (const GpuView& view : it->second) {
    // Frames already recorded may still sample through the slot: it is reused only after them.
    gpu::DestroyViewLater(*vk_, view.view);
    const uint32_t slot = view.slot;
    vk_->DestroyLater([this, slot]() { free_slots_[0].push_back(slot); });
  }
  gpu_views_.erase(it);
}

bool TextureCache::CubeSources(const uint32_t* fetch, std::vector<GpuImage>& sources, uint32_t& size,
                               uint32_t& levels) const {
  if (((fetch[5] >> 9) & 3) != uint32_t(xenos::DataDimension::kCube) || !gpu_images_) {
    return false;
  }
  // The guest addresses of every face and level, from the fetch constant alone: worked out once per fetch.
  const uint64_t key = TextureKey(fetch);
  auto plan = cube_plans_.find(key);
  if (plan == cube_plans_.end()) {
    CubePlan made;
    xenos::xe_gpu_texture_fetch_t f;
    std::memcpy(&f, fetch, sizeof(f));
    uint32_t width_minus_1 = 0, height_minus_1 = 0, depth_minus_1 = 0, base_page = 0, mip_page = 0, mip_min = 0,
             mip_max = 0;
    texture_util::GetSubresourcesFromFetchConstant(f, &width_minus_1, &height_minus_1, &depth_minus_1, &base_page,
                                                   &mip_page, &mip_min, &mip_max);
    if (base_page && width_minus_1 == height_minus_1) {
      made.size = width_minus_1 + 1;
      made.levels = mip_page ? mip_max + 1 : 1;
      const auto layout = texture_util::GetGuestTextureLayout(f.dimension, f.pitch, made.size, made.size, 6, f.tiled,
                                                              xenos::TextureFormat(f.format), f.packed_mips, true,
                                                              made.levels - 1);
      made.usable = true;
      for (uint32_t level = 0; level < made.levels && made.usable; ++level) {
        if (f.packed_mips && level >= layout.packed_level) {
          made.usable = false;  // faces packed into a mip tail: not assembled
          break;
        }
        for (uint32_t face = 0; face < 6; ++face) {
          made.addresses.push_back(
              level == 0 ? (base_page << 12) + face * layout.base.array_slice_stride_bytes
                         : (mip_page << 12) + layout.mip_offsets_bytes[level] +
                               face * layout.mips[level].array_slice_stride_bytes);
        }
      }
    }
    plan = cube_plans_.emplace(key, std::move(made)).first;
  }
  if (!plan->second.usable) {
    return false;
  }
  size = plan->second.size;
  levels = plan->second.levels;
  // Every face and level the GPU produced in the cube's format; the others (no image, or the memory reused by
  // an image of another format, as MW12 does with face 0 at the end of the frame) keep what the assembled cube
  // last got for them.
  sources.assign(plan->second.addresses.size(), GpuImage());
  std::pair<uint32_t, uint32_t> formats[4] = {};  // (format, count): a cube's sources have one or two formats
  for (size_t i = 0; i < sources.size(); ++i) {
    const uint32_t level_size = std::max(size >> (i / 6), 1u);
    GpuImage& image = sources[i];
    if (!gpu_images_(plan->second.addresses[i], true, image) || !image.image || image.depth ||
        image.width < level_size || image.height < image.row_offset + level_size) {
      image = GpuImage();
      continue;
    }
    for (auto& [format, count] : formats) {
      if (!count || format == uint32_t(image.format)) {
        format = uint32_t(image.format);
        ++count;
        break;
      }
    }
  }
  uint32_t format = 0, count = 0;
  for (const auto& [f_format, n] : formats) {
    if (n > count) {
      format = f_format;
      count = n;
    }
  }
  if (!count) {
    return false;
  }
  for (GpuImage& image : sources) {
    if (image.image && uint32_t(image.format) != format) {
      image = GpuImage();
    }
  }
  return true;
}

bool TextureCache::CubeStillValid(AssembledCube& cube, uint32_t* reason) {
  if (cube.checked_cube_epoch != cube_epoch_) {
    *reason = kCubeCheckEpoch;
    return false;
  }
  if (cube.checked_seq == cube_seq_) {
    return true;
  }
  if (cube_seq_ - cube.checked_seq > kCubeLogSize) {
    *reason = kCubeCheckGap;
    return false;  // the log moved on past what this cube saw
  }
  // An image appearing at most this far below a face may hold it (faces resolved one under another).
  constexpr uint32_t kFaceReach = 32u << 20;
  for (uint64_t seq = cube.checked_seq; seq < cube_seq_; ++seq) {
    const CubeEvent& event = cube_log_[seq % kCubeLogSize];
    if (event.address) {
      const uint32_t address = uint32_t(event.value);
      if (address <= cube.faces_hi && uint64_t(address) + kFaceReach > cube.faces_lo) {
        *reason = kCubeCheckAddress;
        return false;
      }
    } else if (std::find(cube.source_serials.begin(), cube.source_serials.end(), event.value) !=
               cube.source_serials.end()) {
      *reason = kCubeCheckSerial;
      return false;
    }
  }
  cube.checked_seq = cube_seq_;
  return true;
}

void TextureCache::MarkCubeChecked(AssembledCube& cube, uint64_t key, const std::vector<GpuImage>& sources) {
  cube.checked_cube_epoch = cube_epoch_;
  cube.checked_seq = cube_seq_;
  cube.source_serials.clear();
  for (const GpuImage& image : sources) {
    if (image.image && std::find(cube.source_serials.begin(), cube.source_serials.end(), image.serial) ==
                           cube.source_serials.end()) {
      cube.source_serials.push_back(image.serial);
    }
  }
  cube.faces_lo = UINT32_MAX;
  cube.faces_hi = 0;
  if (auto plan = cube_plans_.find(key); plan != cube_plans_.end()) {
    for (const uint32_t address : plan->second.addresses) {
      cube.faces_lo = std::min(cube.faces_lo, address);
      cube.faces_hi = std::max(cube.faces_hi, address);
    }
  }
}

TextureCache::AssembledCube* TextureCache::AssembledCubeFor(const uint32_t* fetch, bool record, bool* stale) {
  // Brought up to date with nothing written or created since that concerns it: its sources are as they were
  // (CubeSources and the 48 lookups cost ~8 us on the console, twice a draw for every cube a shader samples).
  // NeedsUpload asks for every texture fetch: anything but a cube is answered by its dimension alone (34b7fe5 put
  // plain fetches into no_cubes_, an event-log walk each where one compare did).
  if (((fetch[5] >> 9) & 3) != uint32_t(xenos::DataDimension::kCube)) {
    ++cube_checks_[kCubeCheckNotCube];
    return nullptr;
  }
  uint32_t reason = kCubeCheckNew;
  if (auto known = cubes_.find(TextureKey(fetch)); known != cubes_.end() && known->second.image) {
    if (CubeStillValid(known->second, &reason)) {
      ++cube_checks_[kCubeCheckKept];
      if (stale) {
        *stale = false;
      }
      return &known->second;
    }
  }
  if (auto none = no_cubes_.find(TextureKey(fetch)); none != no_cubes_.end() && REXCVAR_GET(mw12_cube_none_cache)) {
    uint32_t none_reason = kCubeCheckNew;
    if (CubeStillValid(none->second, &none_reason)) {
      ++cube_checks_[kCubeCheckNone];
      if (stale) {
        *stale = false;
      }
      return nullptr;
    }
  }
  ++cube_checks_[reason];
  // Reused: a vector allocated per call took the allocator's lock on the record thread (contended on Horizon).
  std::vector<GpuImage>& sources = cube_sources_;
  sources.clear();
  uint32_t size = 0, levels = 0;
  if (!CubeSources(fetch, sources, size, levels)) {
    const uint64_t none_key = TextureKey(fetch);
    MarkCubeChecked(no_cubes_[none_key], none_key, sources);  // no source images: no serials to watch
    return nullptr;
  }
  no_cubes_.erase(TextureKey(fetch));
  const GpuImage* first = nullptr;
  for (const GpuImage& image : sources) {
    if (image.image && !first) {
      first = &image;
    }
  }
  const uint64_t key = TextureKey(fetch);
  AssembledCube& cube = cubes_[key];
  if (cube.image && (cube.format != first->format || cube.size != size || cube.levels != levels)) {
    for (const GpuView& view : cube.views) {
      gpu::DestroyViewLater(*vk_, view.view);
      const uint32_t slot = view.slot;
      vk_->DestroyLater([this, slot]() { free_slots_[2].push_back(slot); });
    }
    gpu::DestroyImageLater(*vk_, cube.image, cube.allocation);
    cube = AssembledCube();
  }
  bool pending = !cube.image;
  for (size_t i = 0; i < sources.size() && !pending; ++i) {
    pending = sources[i].image && cube.copied[i] != std::make_pair(sources[i].serial, sources[i].version);
  }
  if (stale) {
    *stale = pending;
  }
  ++cube_checks_[pending ? kCubeCheckPending : kCubeCheckCurrent];
  if (!pending && cube.image) {
    MarkCubeChecked(cube, key, sources);
  }
  if (!record || !pending) {
    return cube.image ? &cube : nullptr;
  }
  if (!cube.image) {
    gpu::ImageDesc image_info;
    image_info.kind = gpu::ImageKind::kCube;
    image_info.format = first->format;
    image_info.width = image_info.height = size;
    image_info.levels = levels;
    image_info.usage = gpu::usage::kSampled | gpu::usage::kCopyDst;
    if (!gpu::CreateImage(*vk_, image_info, cube.image, cube.allocation)) {
      cubes_.erase(key);
      return nullptr;
    }
    // Faces and levels no GPU image has produced yet read as zero.
    const float zero[4] = {};
    gpu::Commands(*vk_).InitializeCleared(cube.image, levels, 6, zero);
    cube.format = first->format;
    cube.size = size;
    cube.levels = levels;
    cube.copied.assign(sources.size(), {0, 0});
  }
  cube.resolve_info = first->resolve_info;
  // The sources were written by earlier passes and copies.
  gpu::Commands commands(*vk_);
  commands.BarrierBeforeCopies();
  for (uint32_t level = 0; level < levels; ++level) {
    const uint32_t level_size = std::max(size >> level, 1u);
    for (uint32_t face = 0; face < 6; ++face) {
      const size_t i = size_t(level) * 6 + face;
      const GpuImage& source = sources[i];
      if (!source.image || cube.copied[i] == std::make_pair(source.serial, source.version)) {
        continue;
      }
      commands.CopyImageToLayer(source.image, source.row_offset, cube.image, level, face, level_size, level_size);
      cube.copied[i] = {source.serial, source.version};
    }
  }
  if (vk_->crumbs_on()) vk_->Crumb("outside: cube assembly");
  commands.BarrierCopiesToShaders();
  if (stale) {
    *stale = false;
  }
  MarkCubeChecked(cube, key, sources);
  return &cube;
}

bool TextureCache::IsPlain2D(const uint32_t* fetch) {
  // Resolved images serve plain 2D fetches. Cube maps, arrays and volumes assembled from several
  // resolves (reflection probe faces) come from guest memory, where resolves of up to
  // --mw12_resolve_readback_texels are written back (and reload the texture through its watch).
  xenos::xe_gpu_texture_fetch_t f;
  std::memcpy(&f, fetch, sizeof(f));
  return f.dimension == xenos::DataDimension::k2DOrStacked && !f.stacked;
}

bool TextureCache::Describe(const uint32_t* fetch, LoadedImage& out) const {
  if ((fetch[0] & 3) != 2) {
    return false;
  }
  const auto it = textures_.find(TextureKey(fetch));
  if (it == textures_.end() || !it->second.image) {
    return false;
  }
  const Texture& texture = it->second;
  out = {texture.image, texture.format, texture.width, texture.height, texture.layers, texture.heap, texture.levels};
  return true;
}

bool TextureCache::NeedsUpload(const uint32_t* fetch) {
  if (!dummies_cleared_) {
    return true;
  }
  if ((fetch[0] & 3) != 2) {
    return false;
  }
  {
    // An assembled cube (reflection probe faces): only a stale one needs work. A current one used to fall through
    // to "not loaded" (it is neither a memory texture nor a plain 2D GPU image), so every draw sampling one of the
    // ~4 probe cubes ended the render pass (PC: ~450 pass ends a frame of ~570).
    bool stale = false;
    if (AssembledCubeFor(fetch, false, &stale)) {
      needs_upload_why_[0] += stale;
      if (stale || !REXCVAR_GET(mw12_cube_current_no_upload)) {
        return true;
      }
      return false;
    }
  }
  if (auto it = textures_.find(TextureKey(fetch)); it != textures_.end()) {
    if (Dirty(it->second)) {
      ++needs_upload_why_[1];
      return true;
    }
    if (StreamingDue(it->second)) {
      ++needs_upload_why_[2];
      return true;
    }
    return false;
  }
  GpuImage image;
  const uint32_t address = ((fetch[1] >> 12) & 0xFFFFF) << 12;
  if (IsPlain2D(fetch) && gpu_images_ && gpu_images_(address, false, image) && image.image) {
    const uint32_t format = fetch[1] & 0x3F;
    if (image.depth) {
      const bool stale =
          format != 22 && format != 23 && depth_as_color_ && depth_as_color_(image.serial, false, nullptr);
      needs_upload_why_[3] += stale;
      return stale;
    }
    uint32_t width, height;
    const bool pad = pad_edges_ && !image.row_offset &&
                     ClampedGuestSize(fetch, image.width, image.height, width, height) &&
                     pad_edges_(image.serial, width, height, false);
    needs_upload_why_[4] += pad;
    return pad;
  }
  ++needs_upload_why_[5];  // not loaded yet
  return true;
}

bool TextureCache::ClampedGuestSize(const uint32_t* fetch, uint32_t image_width, uint32_t image_height,
                                    uint32_t& width, uint32_t& height) {
  xenos::xe_gpu_texture_fetch_t f;
  std::memcpy(&f, fetch, sizeof(f));
  if (f.dimension != xenos::DataDimension::k2DOrStacked) {
    return false;
  }
  // Clamp to edge (2, 4) and mirror once then clamp (3, 5) read the edge texel past the texture.
  const auto clamped = [](uint32_t mode) { return mode >= 2 && mode <= 5; };
  width = image_width;
  height = image_height;
  if (clamped(uint32_t(f.clamp_x)) && f.size_2d.width + 1 < image_width) {
    width = f.size_2d.width + 1;
  }
  if (clamped(uint32_t(f.clamp_y)) && f.size_2d.height + 1 < image_height) {
    height = f.size_2d.height + 1;
  }
  return width < image_width || height < image_height;
}

TextureCache::Binding TextureCache::Get(const uint32_t* fetch) {
  Binding binding;
  if (!dummies_cleared_) {
    // First use: the dummies get their content (opaque black) outside any render pass.
    const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    for (uint32_t i = 0; i < 3; ++i) {
      gpu::Commands(*vk_).InitializeCleared(dummy_images_[i], 1, i == 2 ? 6u : 1u, black);
    }
    dummies_cleared_ = true;
  }
  last_binding_volatile_ = false;
  last_texture_ = nullptr;
  last_gpu_image_ = false;
  if ((fetch[0] & 3) != 2) {
    return binding;  // not a texture fetch constant
  }
  binding.sampler = SamplerSlot(fetch) | SamplerConversions(fetch);
  const uint32_t address = ((fetch[1] >> 12) & 0xFFFFF) << 12;
  GpuImage image;
  if (IsPlain2D(fetch) && gpu_images_ && gpu_images_(address, false, image) && image.image) {
    xenos::xe_gpu_texture_fetch_t f;
    std::memcpy(&f, fetch, sizeof(f));
    uint32_t swizzle = uint32_t(f.swizzle);
    if (image.depth) {
      const uint32_t format = uint32_t(f.format);
      if (format == 22 || format == 23) {
        // k_24_8 / k_24_8_FLOAT: every component is the depth (as the SDK's RRRR host swizzle).
        for (uint32_t c = 0; c < 4; ++c) {
          if (((swizzle >> (c * 3)) & 7) < 4) {
            swizzle &= ~(7u << (c * 3));
          }
        }
      } else {
        // Fetched with a color format: the words the resolve wrote, rebuilt from depth and stencil.
        GpuImage converted;
        last_binding_volatile_ = true;
        if (!depth_as_color_ || !depth_as_color_(image.serial, true, &converted)) {
          return binding;
        }
        const uint32_t width = image.width, height = image.height, resolve_info = image.resolve_info;
        image = converted;
        image.width = width;
        image.height = height;
        image.resolve_info = resolve_info & ~(1u << 24);  // a depth resolve does not swap red and blue
      }
    }
    // 32-bit words of four 8-bit components: the resolve stored them with its endianness (and maybe
    // red / blue swapped), the fetch reads them with its own. The host image holds the render
    // target's components; the view picks the component each fetched byte came from.
    swizzle = ComposeResolvedSwizzle(f, swizzle, image.format, image.resolve_info);
    binding.image_2d = GpuImageSlot(image, swizzle);
    binding.gpu_image = image.image;
    last_gpu_image_ = true;
    if (!lean) {
      // Diagnostics: each distinct binding of a GPU-produced image, once (mw12_record_lean: not looked up).
      static std::unordered_set<uint64_t> logged;
      const uint64_t key = (image.serial << 32) ^ (uint64_t(fetch[1]) << 8) ^ fetch[3] ^ (uint64_t(swizzle) << 40);
      if (logged.size() < 400 && logged.insert(key).second) {
        REXLOG_INFO("[mw12r] gpu texture {:08X} serial {} {}: fetch format {} endian {} swizzle {:03X} -> {:03X} | "
                    "resolve info {:08X} | guest {}x{} image {}x{} vk {}",
                    address, image.serial, image.depth ? "depth" : "color", uint32_t(f.format),
                    uint32_t(f.endianness), uint32_t(f.swizzle), swizzle, image.resolve_info,
                    f.size_2d.width + 1, f.size_2d.height + 1, image.width, image.height, uint32_t(image.format));
      }
    }
    // A resolve scales by 2^copy_dest_exp_bias on the way to memory; the host image holds the render
    // target's values.
    if (!image.depth) {
      const int32_t resolve_bias = ResolveBias(image.format, image.resolve_info);
      if (resolve_bias) {
        binding.sampler = (binding.sampler & 0xFFFFu) | SamplerConversions(fetch, resolve_bias);
      }
    }
    // The texture the game samples may be smaller or larger than the resolved image (the resolve
    // rectangle is aligned to 8 pixels, a render target's height to its tiles): coordinates are
    // normalized to the guest texture, scaled to the image in the shader.
    uint32_t guest_width = image.width, guest_height = image.height;
    if (f.dimension == xenos::DataDimension::k2DOrStacked) {
      guest_width = f.size_2d.width + 1;
      guest_height = f.size_2d.height + 1;
    }
    uint32_t pad_width, pad_height;
    if (!image.depth && !image.row_offset && pad_edges_ &&
        ClampedGuestSize(fetch, image.width, image.height, pad_width, pad_height)) {
      pad_edges_(image.serial, pad_width, pad_height, true);
      last_binding_volatile_ = true;  // looked at again after the next resolve
    }
    binding.inv_width = 1.0f / float(std::max(guest_width, 1u));
    binding.inv_height = 1.0f / float(std::max(guest_height, 1u));
    binding.uv_scale_x = float(guest_width) / float(std::max(image.width, 1u));
    binding.uv_scale_y = float(guest_height) / float(std::max(image.height, 1u));
    return binding;
  }
  if (AssembledCube* cube = AssembledCubeFor(fetch, true, nullptr)) {
    last_binding_volatile_ = true;
    xenos::xe_gpu_texture_fetch_t f;
    std::memcpy(&f, fetch, sizeof(f));
    const uint32_t swizzle = ComposeResolvedSwizzle(f, uint32_t(f.swizzle), cube->format, cube->resolve_info);
    binding.image_cube = AssembledCubeSlot(*cube, swizzle);
    const int32_t resolve_bias = ResolveBias(cube->format, cube->resolve_info);
    if (resolve_bias) {
      binding.sampler = (binding.sampler & 0xFFFFu) | SamplerConversions(fetch, resolve_bias);
    }
    binding.inv_width = binding.inv_height = 1.0f / float(std::max(cube->size, 1u));
    return binding;
  }
  const uint64_t key = TextureKey(fetch);
  auto it = textures_.find(key);
  if (it == textures_.end()) {
    const auto start = std::chrono::steady_clock::now();
    it = textures_.emplace(key, Load(fetch)).first;
    load_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
  } else if (it->second.streaming ? StreamingDue(it->second) : (Dirty(it->second) || it->second.load_failed)) {
    // The CPU rewrote it, or it had no memory before: load it again. A streaming one (unwatched) is looked at once a
    // frame: kept while its memory holds the frame shown, watched again once it stopped changing.
    Texture& old = it->second;
    const StreamingVerdict verdict = old.streaming ? StreamingCheck(old) : StreamingVerdict::kReload;
    if (verdict == StreamingVerdict::kKeep) {
      old.load_frame = frame_.load(std::memory_order_relaxed);
    } else {
      if (old.streaming) {
        SetDynamicPages(old, false);
        if (verdict == StreamingVerdict::kStop) {
          old.streaming = false;  // Load watches it again and counts its reloads afresh
          old.video_plane = false;
          old.reloads = 0;
          old.first_reload_frame = 0;
        }
      }
      const auto start = std::chrono::steady_clock::now();
      Texture reloaded = Load(fetch, &old);
      load_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
      if (reloaded.image != old.image) {
        Release(old);
      }
      old = reloaded;
      if (old.streaming) {
        SetDynamicPages(old, true);
      }
      if ((++reloads_ & 255) == 1) {
        REXLOG_INFO("[mw12r] textures reloaded after CPU writes: {}", reloads_);
      }
    }
  }
  it->second.last_used = frame_.load(std::memory_order_relaxed);
  const Texture& texture = it->second;
  last_texture_ = &texture;
  last_binding_volatile_ |= texture.streaming;  // the draws' binding memo must not keep it past the frame
  switch (texture.heap) {
    case 0: binding.image_2d = texture.slot; break;
    case 1: binding.image_3d = texture.slot; break;
    case 2: binding.image_cube = texture.slot; break;
  }
  binding.inv_width = 1.0f / float(std::max(texture.width, 1u));
  binding.inv_height = 1.0f / float(std::max(texture.height, 1u));
  return binding;
}

}  // namespace mw12::render
