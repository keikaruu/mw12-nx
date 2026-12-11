// See texture_bindings.h. Moved from Renderer::BackDraw (module split 4): the body is unchanged but for names; the
// setup cache's counters, the renderer's statistics and phase timers are updated by the caller from the result.
#include "texture_bindings.h"

#include <chrono>
#include <cstring>

#include <rex/logging.h>

namespace mw12::render {

TextureBindings::Result TextureBindings::Bind(const Regs& regs, uint32_t used_slots, uint32_t fetch_writes,
                                       uint32_t& fetch_dirty, bool exact_fetches, uint64_t phase_start,
                                       bool profile_mask_changes) {
  Result r;
  TextureCache::Binding* const slots = memo_.slots;
  uint32_t lookup_slots = 0;
  const uint64_t epochs = textures_->binding_epochs();
  // The game writes the fetch constants of every draw again, mostly with the values they had: compared.
  const auto same_fetches = [&]() {
    for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      if (std::memcmp(memo_.fetch[slot], regs.FetchConstant(slot * 6), sizeof(memo_.fetch[slot])) != 0) {
        return false;
      }
    }
    return true;
  };
  // Bindings that follow GPU image versions (an assembled cube map of probe faces, depth rebuilt as colour) stay
  // only while they need nothing brought up to date: a resolve into a face moves no epoch above, and draws kept
  // the cube without its new face (mw12_verify_bindings: 8.5 % of memo hits, the white flashes' first suspect).
  // Their images change only in resolves (and streaming textures once a frame): while neither happened since the
  // memo was checked, nothing is looked up (the per-hit lookups doubled the texture phase, nir25).
  const auto volatile_current = [&](uint32_t mask) {
    if (!mask) {
      return true;
    }
    const uint64_t volatile_epoch = textures_->volatile_epoch();
    if (memo_.volatile_epoch == volatile_epoch) {
      return true;
    }
    for (uint32_t bits = mask; bits; bits &= bits - 1) {
      if (textures_->NeedsUpload(regs.FetchConstant(uint32_t(__builtin_ctz(bits)) * 6))) {
        return false;
      }
    }
    memo_.volatile_epoch = volatile_epoch;
    return true;
  };
  // With the setup cache the register deltas tell exactly which fetch constants changed (fetch_dirty): a memo miss
  // that only they caused looks up only those slots; the others keep their remembered bindings.
  const bool memo_base = memo_.valid && memo_.epochs == epochs && memo_.used_slots == used_slots;
  const bool memo_fetches = exact_fetches ? !(fetch_dirty & used_slots)
                                          : memo_.fetch_writes == fetch_writes || same_fetches();
  const bool partial = exact_fetches && memo_base && !memo_fetches &&
                       volatile_current(memo_.volatile_slots & used_slots);
  const bool same_slots = memo_base && memo_fetches && volatile_current(memo_.volatile_slots & used_slots);
  const uint32_t recheck_slots = partial ? fetch_dirty & used_slots : used_slots;
  uint32_t sampled_slots = 0;
  if (profile_mask_changes) {
    ++mask_profile_.draws;
    if (memo_.valid && memo_.used_slots != used_slots) {
      ++mask_profile_.changes;
      mask_profile_.slots += __builtin_popcount(used_slots);
      if (exact_fetches && memo_.epochs == epochs) {
        const uint32_t clean = used_slots & memo_.used_slots & ~fetch_dirty & ~memo_.volatile_slots;
        mask_profile_.clean += __builtin_popcount(clean);
        if ((mask_profile_.changes & 31u) == 0) {
          sampled_slots = clean;
        }
      }
    }
  }
  fetch_dirty = 0;  // the memo now stands for the fetch constants in the file (single entry: see above)
  uint32_t volatile_slots = partial ? memo_.volatile_slots & used_slots & ~recheck_slots : 0;
  const uint64_t memo_checked = host_.SlotTicks();
  r.ticks[kTickMemo] += memo_checked - phase_start;
  if (same_slots) {
    memo_.fetch_writes = fetch_writes;
  } else {
    memo_.valid = false;  // being rewritten
    for (uint32_t bits = recheck_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      const uint32_t* fetch = regs.FetchConstant(slot * 6);
      bool is_volatile = false;
      bool cached;
      if (profile_mask_changes && (sampled_slots & (1u << slot))) {
        const auto start = std::chrono::steady_clock::now();
        cached = textures_->Cached(fetch, slots[slot], &is_volatile);
        mask_profile_.nanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        ++mask_profile_.sampled;
        mask_profile_.cached += cached && !is_volatile;
      } else {
        cached = textures_->Cached(fetch, slots[slot], &is_volatile);
      }
      if (!cached || (is_volatile && textures_->NeedsUpload(fetch))) {
        lookup_slots |= 1u << slot;
      } else if (is_volatile) {
        volatile_slots |= 1u << slot;
      }
    }
  }
  bool needs_upload = false;
  bool any_volatile = false;
  const uint64_t slots_checked = host_.SlotTicks();
  r.ticks[kTickCached] += slots_checked - memo_checked;
  for (uint32_t bits = lookup_slots; bits && !needs_upload; bits &= bits - 1) {
    needs_upload = textures_->NeedsUpload(regs.FetchConstant(uint32_t(__builtin_ctz(bits)) * 6));
  }
  r.ticks[kTickPrecheck] += host_.SlotTicks() - slots_checked;
  if (needs_upload) {
    const uint64_t end_start = host_.SlotTicks();
    host_.EndPassForUploads();
    r.ticks[kTickUploadEnd] += host_.SlotTicks() - end_start;
  }
  for (uint32_t bits = lookup_slots; bits; bits &= bits - 1) {
    {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      const uint32_t* fetch = regs.FetchConstant(slot * 6);
      const uint32_t write_epoch = textures_->write_epoch();
      const uint64_t get_start = host_.SlotTicks();
      slots[slot] = textures_->Get(fetch);
      ++r.lookups;
      // Bindings that follow image versions (assembled cube maps, depth rebuilt as colour) are remembered until
      // the next resolve.
      textures_->Remember(fetch, write_epoch, slots[slot]);
      any_volatile |= textures_->last_binding_volatile();
      if (textures_->last_binding_volatile()) {
        volatile_slots |= 1u << slot;
      }
      const uint32_t kind = textures_->last_binding_volatile() ? 1
                            : textures_->last_gpu_image()      ? 0
                            : textures_->last_memory_texture() ? 2
                                                               : 3;
      ++r.lookup_kinds[kind];
      r.ticks[kTickGpu + kind] += host_.SlotTicks() - get_start;
    }
  }
  if (!same_slots) {
    // Volatile slots no longer void the memo: they are checked at each reuse (volatile_current).
    (void)any_volatile;
    memo_.valid = true;
    memo_.volatile_slots = volatile_slots;
    // A binding still behind after its lookup (a cube whose faces are not there yet gets a stand-in) is checked
    // at every reuse, as before (volatile_current stores the epoch once all of them are current).
    memo_.volatile_epoch = ~0ull;
    (void)volatile_current(volatile_slots & used_slots);
    memo_.fetch_writes = fetch_writes;
    memo_.epochs = textures_->binding_epochs();
    memo_.used_slots = used_slots;
    for (uint32_t bits = used_slots; bits; bits &= bits - 1) {
      const uint32_t slot = uint32_t(__builtin_ctz(bits));
      std::memcpy(memo_.fetch[slot], regs.FetchConstant(slot * 6), sizeof(memo_.fetch[slot]));
    }
  }
  r.same_slots = same_slots;
  r.partial = partial;
  r.lookup_slots = lookup_slots;
  r.needs_upload = needs_upload;
  if (profile_mask_changes && mask_profile_.draws == 65536) {
    REXLOG_INFO("[tex-mask] draws {} changes {} slots {} clean {} sampled {} cached_nonvolatile {} cached_ns {}",
                mask_profile_.draws, mask_profile_.changes, mask_profile_.slots, mask_profile_.clean,
                mask_profile_.sampled, mask_profile_.cached, mask_profile_.nanoseconds);
    mask_profile_ = {};
  }
  return r;
}

}  // namespace mw12::render
