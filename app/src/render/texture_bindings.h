// MW12 renderer: the texture bindings of a draw's fetch slots on the record thread (module split 4 of
// docs/single-decode-plan.md step 6). The previous draw's bindings are kept as a memo: a draw with the same fetch
// constants and no cache epoch moved takes them as they are; else only the slots that changed (exact with the setup
// cache's register deltas) are looked up, through the texture cache's remembered bindings first.
#pragma once

#include <cstdint>

#include "regs.h"
#include "texture_cache.h"

namespace mw12::render {

class TextureBindings {
 public:
  // What the bindings need from the record thread around them.
  class Host {
   public:
    // Before lookups that record texture uploads: no render pass may be open.
    virtual void EndPassForUploads() = 0;
    // The record thread's phase clock (0 in lean mode).
    virtual uint64_t SlotTicks() const = 0;

   protected:
    ~Host() = default;
  };
  // Time spent per part (the renderer's kPhaseTex* phases): the memo check, the remembered bindings, the upload
  // check, the pass ended for uploads, then lookups by the kind they bound (GPU image, volatile, memory, none).
  enum Tick { kTickMemo, kTickCached, kTickPrecheck, kTickUploadEnd, kTickGpu, kTickVolatile, kTickMemory, kTickNone, kTickCount };
  struct Result {
    bool same_slots = false;    // the previous draw's bindings, all of them
    bool partial = false;       // a memo miss caused only by fetch constants written (only those slots looked at)
    bool needs_upload = false;  // a lookup recorded uploads (the pass was ended for them)
    uint32_t lookup_slots = 0;  // slots looked up in the texture cache
    uint32_t lookups = 0;
    uint32_t lookup_kinds[4] = {};
    uint64_t ticks[kTickCount] = {};
  };
  explicit TextureBindings(Host& host) : host_(host) {}
  void Initialize(TextureCache* textures) { textures_ = textures; }
  // The bindings of used_slots for this draw (slots()). fetch_writes: the draw's fetch constant write count;
  // fetch_dirty: the slots whose fetch constants the register deltas changed (cleared); exact_fetches: fetch_dirty
  // is exact (the setup cache is on); phase_start: the clock at the start of the texture phase.
  Result Bind(const Regs& regs, uint32_t used_slots, uint32_t fetch_writes, uint32_t& fetch_dirty, bool exact_fetches,
              uint64_t phase_start, bool profile_mask_changes);
  // The bindings by slot, as the last Bind left them.
  TextureCache::Binding* slots() { return memo_.slots; }

 private:
  Host& host_;
  TextureCache* textures_ = nullptr;
  struct MaskProfile {
    uint32_t draws = 0, changes = 0, slots = 0, clean = 0, sampled = 0, cached = 0;
    uint64_t nanoseconds = 0;
  } mask_profile_;
  // The texture slots of the previous draw.
  struct {
    bool valid = false;
    uint32_t fetch_writes = 0, used_slots = 0;
    // Slots whose binding follows GPU image versions: checked with NeedsUpload at a reuse after a resolve or a new
    // frame (TextureCache::volatile_epoch differs from the one stored; the epochs above stay as they were).
    uint32_t volatile_slots = 0;
    uint64_t volatile_epoch = ~0ull;
    uint64_t epochs = 0;
    TextureCache::Binding slots[32];
    uint32_t fetch[32][6] = {};  // the used slots' fetch constants
  } memo_;
};

}  // namespace mw12::render
