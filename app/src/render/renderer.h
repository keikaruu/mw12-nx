// MW12 renderer: draws, render targets, resolves and presentation with Vulkan (docs/mw12-renderer.md).
//
// Called on the ring thread by the graphics system for every draw, shader load and swap of the
// command stream. Render targets are plain images keyed by EDRAM base, format and width (passes that
// reuse the same EDRAM tiles draw into the same image, as on the 360); resolves copy into images keyed
// by the destination address, which textures then sample directly. Both are the EDRAM model's
// (EdramTargets, edram_targets.h).

#pragma once

#include <array>
#include <atomic>
#include <span>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/gpu.h"
#include "command_stream.h"
#include "packet_queue.h"
#include "regs.h"
#include "draw_inputs.h"
#include "draw_packet.h"
#include "edram_targets.h"
#include "gpu_results.h"
#include "texture_bindings.h"
#include "pipelines.h"
#include "shader_library.h"
#include "flat_table.h"
#include "texture_cache.h"
#include "vk_context.h"

namespace rex::memory {
class Memory;
}
namespace rex::ui {
class Presenter;
}
namespace rex::ui::vulkan {
class VulkanProvider;
}

namespace mw12::render {


class Renderer : private DrawInputsHost, private TextureBindings::Host, private EdramTargets::Host {
 public:
  Renderer();
  ~Renderer();

  bool Initialize(rex::ui::vulkan::VulkanProvider* provider, rex::memory::Memory* memory,
                  ShaderLibrary* library);
  void Shutdown();

  // Two threads (--mw12_record_thread): the ring thread reads the command stream (the On* calls below) and copies
  // what each draw needs out of guest memory and the registers into a draw record; the record thread (BackLoop)
  // records the Vulkan commands, with a copy of the register file kept up to date from the stream's register
  // writes. Everything the game's CPU sees of the GPU (fences, interrupts, results in guest memory) comes from the
  // record thread, in stream order. Without it, the ring thread records each draw itself.
  // Called once, before the stream runs.
  void AttachStream(CommandStream* stream, std::function<void(uint32_t source, uint32_t cpu)> interrupt);
  bool threaded() const { return queue_ != nullptr; }
  // The record thread's loop, until StopBack.
  void BackLoop();
  void StopBack();

  // --- Ring thread ---
  // IM_LOAD: the active vertex or pixel shader changes.
  // code_hash: FNV-1a of the microcode dwords (big-endian words as the GPU reads them).
  void OnShaderLoad(uint32_t type, const uint32_t* guest_code, uint32_t dword_count, uint64_t code_hash);
  // A draw (or a resolve: RB_MODECONTROL in copy mode).
  void OnDraw(const uint32_t* registers, const CommandStream::Draw& draw);
  // A draw of Direct3D's word-copy vertex shader: executed on the CPU (memexport.h), in stream order.
  void OnWordCopy(const uint32_t* registers, const CommandStream::Draw& draw);
  // XE_SWAP: present the frontbuffer (a resolved image) and submit the frame.
  void OnSwap(rex::ui::Presenter* presenter, uint32_t frontbuffer, uint32_t width, uint32_t height);
  // An interrupt of the stream (PM4_INTERRUPT): delivered once the work before it is done.
  void OnInterrupt(uint32_t source, uint32_t cpu);
  // A write of the stream to guest memory (fences, scratch registers).
  // allow_early: may land at once with mw12_early_writes (not a callback flag that waits for GPU work).
  void OnGuestWrite(uint32_t address_and_endian, uint32_t value, bool allow_early = true);
  // A memory export word copy run on the CPU (ExecuteMemexportWordCopy), its destination stamped written for the
  // texture cache. Ring or record thread.
  void WordCopy(const uint32_t* registers, const CommandStream::Draw& draw);
  // mw12_early_writes, set for each stats period (it may alternate, mw12_early_writes_ab).
  void SetEarlyWrites(bool early) { early_writes_.store(early, std::memory_order_relaxed); }
  bool early_writes() const { return early_writes_.load(std::memory_order_relaxed); }
  // Ring thread: the word a queued (not yet applied) guest write will store at this physical address.
  // wait: asked by a WAIT_REG_MEM (a queued value then makes the next callback wait for the GPU work before it).
  bool PendingGuestWord(uint32_t address, uint32_t* stored, bool wait = true);
  // A scratch register mirrored to memory (D3D's callback flags): see mw12_cp_callbacks.
  void OnScratchWrite(uint32_t address_and_endian, uint32_t value);
  // The stream waits for the game's CPU (poll: the CPU may be waiting for GPU results, which are then waited for and
  // applied as they come), or the ring is drained (only_if_pending: submit only if results are on their way).
  void OnStreamIdle(bool only_if_pending, bool poll);
  // Without the record thread: the stream's wait loop waits for pending GPU results itself.
  bool PollPending() { return !threaded() && WaitForPending(200'000); }
  uint64_t memexport_words() const { return memexport_words_; }

  // GPU results for guest memory are applied once the GPU has finished. Memory export windows are
  // ordered: CPU-visible writes of the stream that come after them (fences) wait for them. Resolves the
  // CPU may read are not (as the SDK's small resolve readback: a frame late, no GPU sync).
  // True if the write was queued behind pending results (it is then applied by ApplyCompleted).
  bool DeferGuestWrite(uint32_t address_and_endian, uint32_t value);
  bool HasPending() const { return !results_.ordered_empty(); }
  // While the stream waits for the game: waits up to timeout_ns for the oldest submission with results on their way
  // to guest memory and applies what completed. False when there was nothing to wait for.
  bool WaitForPending(uint64_t timeout_ns);
  // Whether an ordered pending operation writes guest memory in [begin, begin + length) (physical).
  bool PendingWrites(uint32_t begin, uint32_t length) const;
  bool HasAsyncPending() const { return !results_.async_empty(); }
  // Applies the results of the submissions the GPU has finished.
  void ApplyCompleted();
  // Submits the work recorded so far; with wait, also waits for the GPU and applies everything.
  void Flush(bool wait);
  void OnDirectRun(bool begin);

  // Diagnostics: the last resolves and memexport pixel shader draws, logged when a wait gets stuck.
  void LogRecent();
  // Diagnostics: writes every render target used in this frame and every resolved image to
  // mw12_dump_dir (or `dir`; raw, tools/render_dump.py), waiting for the GPU.
  void DumpImages(const std::string& tag, const std::string& dir = std::string());

  struct Stats {
    uint64_t draws = 0, skipped_tile = 0, skipped_shader = 0, skipped_other = 0, resolves = 0,
             pipelines = 0, targets = 0;
    uint64_t resolve_readbacks = 0, resolve_readbacks_unlisted = 0, memexport_draws = 0, memexport_bytes = 0, deferred_writes = 0,
             flushes = 0, point_draws = 0, skipped_viz = 0, edram_clears = 0, skipped_shadow = 0,
             rt_unwritten_draws = 0;  // draws whose write mask lost targets the pixel shader does not export
    uint64_t skipped_primitive[16] = {};  // by Xenos primitive type
    uint64_t vertex_bytes = 0, index_bytes = 0;  // copied from guest memory for draws
    uint64_t texture_lookups = 0;                // slots whose binding was looked up (not remembered)
    uint64_t vertex_reused = 0;                  // vertex ranges already uploaded in the command buffer
    uint64_t edge_pads = 0;
    uint64_t barriers = 0;
    uint64_t passes = 0, empty_passes = 0;  // render passes, those that drew nothing
    uint64_t depth_clear_attachments = 0;
    uint64_t resolve_swaps = 0;
    uint64_t handover_skips = 0, handover_copies = 0;  // depth hand-over: resolves with nothing to copy; bands copied back
    uint64_t lazy_swaps = 0, lazy_restores = 0, lazy_returns = 0;  // resolves without a clear done by a swap; contents copied back; images given back (ReturnLazyOf)  // resolves done by trading the target's and the resolved image  // Direct3D depth clear draws done as vkCmdClearAttachments  // full memory barriers (Barrier())  // margins of resolved images filled with their edge (PadEdges)
    uint64_t lookup_kinds[4] = {};  // texture lookups that bound: a GPU image, a volatile one, memory, nothing
    uint64_t slot_memo[2] = {};     // draws whose texture slots were the last draw's (hit) or not (miss)
    uint64_t pass_ends[16] = {};    // why passes ended (PassEnd)
    uint64_t idle_waits = 0, idle_wait_ns = 0;  // Flush(true): the ring waited for the whole GPU
    uint64_t kept_hits = 0, kept_copies = 0, kept_bytes = 0, kept_rewritten = 0;  // CachedGuestData
    uint64_t cp_callbacks = 0;  // scratch flags written when the ring reached them (mw12_cp_callbacks)
    uint64_t cp_deferred = 0;   // scratch flags held back until the GPU work before them is done
    uint64_t early_writes = 0;  // stream writes that landed when the ring reached them (mw12_early_writes)
    uint64_t early_submissions = 0;  // mw12_submit_draws
    uint64_t idle_reasons[3] = {};   // Flush(true) before a memexport word copy, an interrupt; stream waits with
                                     // results pending
    uint64_t front_syncs = 0;        // the ring thread waited for GPU results a draw reads
    uint64_t front_block_waits = 0;  // the ring thread waited for the GPU to free a stream block
    // Sizes (record thread, not counters): resolved images kept (current at their address), textures and GPU image
    // views in the texture cache. They tell what grows over a session.
    uint64_t resolved_images = 0, resolved_current = 0, cached_textures = 0, cached_gpu_views = 0;
    // Guest pages watched for writes: separate runs (Horizon: holes in mappings, a fixed kernel pool), pages, and
    // how many times they were all dropped (mw12_watch_runs_max).
    uint64_t watch_runs = 0, watch_pages = 0, watch_drops = 0;
    uint64_t watch_trimmed = 0;  // textures whose watches were dropped to stay under mw12_watch_runs_max
    // CPU faults on watched pages, hot pages compared once a frame instead, changes found in them (TextureCache).
    uint64_t watch_faults = 0, hot_pages = 0, hot_changes = 0;
    // Texture loads that read hot pages from the poll's copies, and hot pages that differed from guest memory then
    // (TextureCache::HotSnapshot, mw12_hot_snapshot).
    uint64_t hot_snapshot_loads = 0, hot_snapshot_differ = 0;
    uint64_t lock_probe[8] = {};  // TextureCache::lock_probe (mw12_lock_probe)
  };
  const uint64_t* texture_misses() const { return textures_ ? textures_->misses() : nullptr; }
  // Both threads' counters.
  Stats stats() const;
  uint64_t queue_full_waits() const { return queue_ ? queue_->full_waits() : 0; }
  uint64_t queue_sleeps() const { return queue_ ? queue_->sleeps() : 0; }
  // Time the ring thread spent blocked on the GPU, and command buffers submitted so far.
  uint64_t gpu_wait_ns() const { return vk_.gpu_wait_ns(); }
  uint64_t gpu_busy_ns() const { return vk_.gpu_busy_ns(); }
  uint64_t heavy_frames() const { return heavy_frames_; }  // frames with 2000+ draws so far (bench.cpp)
  uint64_t gpu_frame_gap_ns() const { return vk_.gpu_frame_gap_ns(); }
  uint64_t gpu_inner_gap_ns() const { return vk_.gpu_inner_gap_ns(); }
  // Frame timeline by swaps (Ticks, summed over the swaps whose GPU work completed): ring thread parsed the swap ->
  // record thread submitted it -> its work done on the GPU (seen); the game waits at swap N+1 for swap N's work
  // (D3D runs one frame ahead), so a completion after the ring saw the next swap is time the game waited.
  // One completed frame (in Ticks), for the long-frame report: what happened in the frames that stuttered.
  struct FrameTimes {
    uint64_t period = 0, ring_to_submit = 0, submit_to_done = 0, record_busy = 0;
    uint32_t pipelines = 0, textures = 0;  // made / loaded since the previous swap
    uint64_t texture_load_ns = 0;          // and the time the loads took
    uint64_t queue_lock_ns = 0;            // waited for the queue's lock (shared with the presenter)
  };
  static constexpr uint32_t kFrameLogSize = 512;
  struct Timeline {
    uint64_t frames = 0, period = 0, ring_to_submit = 0, submit_to_done = 0, main_wait = 0, main_waits = 0;
    FrameTimes log[kFrameLogSize];  // frame n at n % kFrameLogSize
  };
  const Timeline& timeline() const { return timeline_; }
  // The anisotropy cap (TextureCache::SetAnisotropyCap) asked from the stats thread, applied at the next swap.
  void RequestAnisotropyCap(uint32_t cap) { anisotropy_cap_request_.store(cap, std::memory_order_relaxed); }
  std::atomic<uint32_t> anisotropy_cap_request_{0};
  const uint64_t* anisotropy_requests() const { return textures_ ? textures_->anisotropy_requests() : nullptr; }
  uint64_t texture_reloads() const { return textures_ ? textures_->reloads() : 0; }
  const uint64_t* texture_load_phases() const { return textures_ ? textures_->load_phases() : nullptr; }
  // A cheap clock for the phase timers: the time stamp counter (x86) or the physical counter (ARM).
  static uint64_t Ticks() {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
    uint64_t value;
    asm volatile("mrs %0, cntpct_el0" : "=r"(value));  // the one Horizon lets user code read (libnx armGetSystemTick)
    return value;
#else
    return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
  }
  // Ticks spent in each part of the draws and in resolves: vertices, constants, prepare, register deltas and front
  // waits by the ring thread, the rest by the record thread.
  enum Phase {
    kPhaseDraw, kPhaseVertices, kPhaseTextures, kPhasePipeline, kPhaseConstants, kPhaseRecord, kPhaseResolve,
    kPhaseSetup, kPhaseBind, kPhaseState, kPhasePass, kPhaseKey, kPhaseFrameStart, kPhaseResolveCopy,
    kPhaseResolveReadback, kPhaseResolveClear, kPhasePrepare, kPhaseRegisters, kPhaseFrontWait, kPhaseBackBusy,
    kPhaseShared,
    // Inside kPhaseTextures: lookups by the kind they bound (as lookup_kinds), and the pass ended for uploads.
    kPhaseTexGpu, kPhaseTexVolatile, kPhaseTexMemory, kPhaseTexNone, kPhaseTexUploadEnd,
    // Inside kPhasePass (full BeginPassFor calls): targets and EDRAM clears, ending the previous pass with its
    // barrier, beginning the new one with its clears.
    kPhasePassTargets, kPhasePassEnd, kPhasePassBegin,
    // Between the texture and the pipeline phases (barrier tracking, a pass begun after uploads, the NIR key part),
    // and the barrier tracking inside it.
    kPhaseAfterTextures, kPhaseBarriers,
    // Inside kPhaseTextures: the check of the last draw's bindings (memo), the per-slot remembered bindings of a
    // memo miss (Cached), and the upload check before lookups.
    kPhaseTexMemo, kPhaseTexCached, kPhaseTexPrecheck,
    kPhaseCount
  };
  // The record thread's phases are timed for one packet in kTimedEvery (BackTicks): scaled back here.
  const uint64_t* phase_ticks() const {
    for (uint32_t i = 0; i < kPhaseCount; ++i) {
      merged_ticks_[i] = phase_ticks_[i] * kTimedEvery + front_ticks_[i];
    }
    merged_ticks_[kPhaseBackBusy] += busy_span_ticks_;  // lean mode's busy spans (not sampled)
    const uint64_t* edram = edram_.phase_ticks();
    merged_ticks_[kPhasePassTargets] += edram[EdramTargets::kPhasePassTargets] * kTimedEvery;
    merged_ticks_[kPhasePassEnd] += edram[EdramTargets::kPhasePassEnd] * kTimedEvery;
    merged_ticks_[kPhasePassBegin] += edram[EdramTargets::kPhasePassBegin] * kTimedEvery;
    merged_ticks_[kPhaseResolveCopy] += edram[EdramTargets::kPhaseResolveCopy] * kTimedEvery;
    merged_ticks_[kPhaseResolveReadback] += edram[EdramTargets::kPhaseResolveReadback] * kTimedEvery;
    merged_ticks_[kPhaseResolveClear] += edram[EdramTargets::kPhaseResolveClear] * kTimedEvery;
    return merged_ticks_;
  }
  uint64_t submissions() const { return vk_.submitted_frames(); }

 private:
  // Diagnostics: every draw with its state and outcome, logged before the first memory export draws
  // and when a wait gets stuck.
  struct DrawRecord {
    uint64_t frame = 0, vs = 0, ps = 0;
    bool vs_known = false, ps_known = false;
    uint32_t reason = 0, initiator = 0, surface = 0, color0 = 0, depth = 0, mode = 0, mask = 0,
             depth_control = 0, scissor_tl = 0, scissor_br = 0, window_offset = 0, point_size = 0,
             stencil_ref_mask = 0, texture0[2] = {}, color_control = 0;
    uint32_t viewport[4] = {};  // x scale, x offset, y scale, y offset (float bits)
  };
  void RecordDraw(const Regs& regs, const CommandStream::Draw& draw, uint32_t reason);
  void LogDraws(uint32_t count);
  std::array<DrawRecord, 2048> draw_log_{};
  uint32_t draw_log_position_ = 0;

  // --- Shaders ---
  std::unordered_map<uint64_t, LoadedShader> loaded_shaders_;  // ring thread

  // --- Records from the ring thread to the record thread ---
  // Ring thread: queues a record (or records it at once without the record thread). registers: the register
  // writes since the last record go first.
  void Send(PacketHeader& packet, bool registers, bool wake);
  bool SendRegisters(const PacketHeader* following = nullptr, bool wake = false, bool direct = false);
  template <bool GroupFetch = false>
  void ApplyRegisterDeltas(const uint32_t* pairs, uint32_t count);
  void SendConstants(const uint32_t* registers);
  // Ring thread: waits until the GPU has finished every record up to `seq` (stream block reuse).
  void FrontWaitDone(uint64_t seq) override;
  // Ring thread: waits until the record thread has done everything queued, the GPU too, and applied the results.
  void FrontSync() override;
  void FrontSyncImpl(bool light);
  // Record thread: one record.
  void BackPacket(const PacketHeader& packet, const uint32_t* registers);
  void BackDrawPacket(const Regs& regs, const DrawPacket& packet);
  void BackWordCopy(const Regs& regs, const CommandStream::Draw& draw);
  void BackSwap(rex::ui::Presenter* presenter, uint32_t frontbuffer, uint32_t width, uint32_t height);
  // A draw: the ring thread's part (returns kDrawn, kDrawResolve or why it is left out; kDraw* in renderer.cpp),
  // and the record thread's.
  uint32_t PrepareDraw(const Regs& regs, const CommandStream::Draw& draw, DrawPacket& packet,
                       bool merged_first_tile);
  uint32_t BackDraw(const Regs& regs, const DrawPacket& packet);
  // Stage 3 of the record thread (mw12_setup_cache): what a draw derives from the registers before its textures
  // (DrawSetup: pass size, viewport, scissor, the pipeline key up to the vertex input), made by SetupDraw and kept in
  // setup_cache_ for the next draws while nothing it was made from changed.
  struct DrawSetup;
  struct SetupCache;
  uint32_t SetupDraw(const Regs& regs, const DrawPacket& packet, DrawSetup& setup);
  std::unique_ptr<SetupCache> setup_cache_;
  bool record_template_capture_ = false;
  enum SetupCount : uint32_t {
    kSetupHit,
    kSetupHitRestart,   // the pass was begun again for the same targets and size
    kSetupMissDirty,    // a register the setup reads changed
    kSetupMissShader,   // other shaders, primitive, flags
    kSetupMissPass,     // EDRAM clears, new targets, a pass of another size
    kSetupMissOther,    // the first draw, a frame's cvars
    kSetupExcluded,     // clears, memory export, profiling, mw12_setup_cache off
    kSetupVerified,     // hits recomputed (mw12_setup_verify)
    kSetupVerifyBad,    // ... that differed
    kPipelineReused,    // the last draw's pipeline taken without its key (setup hit, same texture slots)
    kSlotsPartial,      // texture memo misses where only the slots whose fetch constant changed were looked at
    kSlotsFull,         // ... where all the used slots were
    kDirectGeometryHit,
    kDirectGeometryBuild,
    kSetupCountCount,
  };
  // Per register: read by the setup (kRegisterSetup), a fetch constant (kRegisterFetch). From the register deltas the
  // record thread applies: setup_dirty_ (a setup register changed since the setup was made) and fetch_dirty_ (the
  // slots whose fetch constant changed since the texture memo was checked). Exact only with the record thread.
  static constexpr uint8_t kRegisterSetup = 1, kRegisterFetch = 2, kRegisterGeometry = 4;
  static constexpr uint32_t kRegisterFetchSlotShift = 3;
  std::unique_ptr<uint8_t[]> register_class_;
  bool setup_dirty_ = true;
  uint32_t fetch_dirty_ = ~0u;
  std::unique_ptr<uint32_t[]> setup_register_changes_;  // per register, for the report (top registers)
  bool setup_cache_on_ = false;   // latched once a frame
  uint64_t setup_generation_ = 0;                        // a frame's latched cvars
  void ReportSetupCache();
  // The corners of Direct3D's clear rectangle (its vertex shader's first fetch), for NoteDepthClear.
  bool ReadClearCorners(const Regs& regs, float corners[3][3]) const;
  bool ReadClearColor(const Regs& regs, float color[4]) const;

  CommandStream* stream_ = nullptr;
  std::unique_ptr<PacketQueue> queue_;
  std::function<void(uint32_t, uint32_t)> interrupt_;
  // Records queued so far (ring thread) and done (record thread); the same count without the record thread.
  uint64_t front_seq_ = 0, back_seq_ = 0;
  std::atomic<uint64_t> sync_done_{0};  // the last kPacketSync done
  uint64_t sync_sent_ = 0;
  bool poll_pending_ = false;  // record thread: the stream waits; GPU results are waited for while idle
  std::unique_ptr<uint32_t[]> back_registers_;  // the record thread's register file
  std::unique_ptr<uint32_t[]> sent_registers_;  // what the ring thread sent of it
  std::vector<uint32_t> register_delta_;
  // Guest memory GPU work queued by the ring thread will write (memory export, word copies), until the record
  // thread has applied the results of everything up to `seq`: a draw that reads it waits (FrontSync).
  std::vector<GpuWrite> gpu_writes_;
  static Renderer* hook_owner_;  // the before-exit hook's (Horizon)
  std::atomic<uint64_t> applied_seq_{0};  // record thread: every ordered result of records up to it applied
  bool GpuWritesOverlap(uint32_t begin, uint32_t length) override;
  bool VerifyInput(bool constants, bool differs) override;  // mw12_verify_bindings
  void EndPassForUploads() override;  // TextureBindings: texture uploads are recorded outside a render pass
  uint64_t SlotTicks() const override { return BackTicks(); }
  // Ring thread: whether nothing the GPU or the record thread will still write to guest memory is queued ahead (no
  // memory export results, no deferred guest write): the stream's own writes (fences) and interrupts then take
  // effect at once, as the GPU reading the stream was this thread (the game waits on them: through the record
  // thread they cost 9 more stream waits a frame, 75 ms on the console).
  bool NothingQueuedForGuest();
  uint64_t deferred_seq_ = 0;  // the last guest write or interrupt queued for the record thread
  // Ring thread (mw12_cp_callbacks): a WAIT_REG_MEM was decided by a value queued behind GPU work since the last
  // deferred interrupt, so the next callback handshake waits for that work; the last scratch write was queued.
  bool sync_requested_ = false;
  std::atomic<bool> early_writes_{false};
  bool last_scratch_deferred_ = false;
  uint64_t export_seq_ = 0;  // the stream position of the last memory export (mw12_memexport_sync 2)
  // Ring thread: guest writes queued for the record thread and not known applied yet (address, stored word, the
  // packet sequence that carries it), for PendingGuestWord.
  struct QueuedWrite {
    uint32_t address, stored;
    uint64_t seq;
  };
  std::vector<QueuedWrite> queued_writes_;
  // Ring thread: the copies of vertex and index data (uploads_) are forgotten where the game's CPU may rewrite what
  // they came from: the stream waits for it, the ring is drained, a swap; and every few hundred draws.
  void ForgetCopies();
  uint32_t draws_since_forget_ = 0;
  uint64_t front_ticks_[kPhaseCount] = {};
  mutable uint64_t merged_ticks_[kPhaseCount] = {};
  Stats front_stats_;  // the ring thread's counters
  uint64_t memexport_words_ = 0;
  // Ring thread: the active shaders.
  ActiveShader front_vs_, front_ps_;
  uint64_t front_frame_ = 0;  // swaps the ring thread has seen
  uint64_t direct_queue_register_words_ = 0;
  uint64_t direct_inline_register_packets_ = 0;
  // The shared block last uploaded: record thread. inputs: what it was built from besides the texture slots.
  struct SharedInputs {
    const void* layout;
    uint32_t bools, alpha_ref, alpha_func, pad;
    float ndc[4];
    uint32_t loops[32];
  };
  struct {
    uint64_t submission = UINT64_MAX;
    gpu::Context::Upload shared;
    uint32_t shared_copy[116 * 4] = {};  // kSharedUint4Count (renderer.cpp checks)
    SharedInputs inputs{};
    bool inputs_valid = false;
    uint32_t uploaded_slots = 0;
    bool compact = false;
    uint64_t texture_payload_hits = 0, texture_payload_verified = 0, texture_payload_mismatches = 0;
  } shared_;
  // Graphics state set in the command buffer being recorded (submission: which one).
  struct RecordedState {
    uint64_t submission = UINT64_MAX;
    gpu::PipelineHandle pipeline{};
    bool viewport_valid = false, scissor_valid = false, blend_valid = false,
         bias_valid = false, stencil_valid = false;
    VkViewport viewport{};
    VkRect2D scissor{};
    float blend[4] = {}, bias[2] = {};
    uint32_t stencil[6] = {};
    uint32_t vertex_count = 0;
    gpu::BufferHandle vertex_buffers[16] = {};
    VkDeviceSize vertex_offsets[16] = {};
  } recorded_;

  // The lowest row (rounded up to 16) a window-space rectangle list reaches, or UINT32_MAX (see BackDraw).
  uint32_t RectListBottom(const Regs& regs, uint32_t prim) const;

  // --- Memory export ---
  // Binds set 5 for a draw whose shaders export to memory: the window of guest memory the stream
  // constants address, copied to a readback buffer; the changed words go back after the draw.
  // Writes the window (base, size) to shared[0..1]. False: no window (the shader's exports are dropped).
  bool BindMemExportWindow(const Regs& regs, const uint32_t window[2], bool vertex, bool pixel,
                           uint32_t shared_window[4]);
  // The window of guest memory a memory export draw's stream constants address (begin, bytes; bytes 0: none).
  static void MemExportWindow(const Regs& regs, bool vertex, bool pixel, uint32_t window[2]);
  // begin / length: the guest memory (physical) the operation writes; unknown: all of it.
  void AddPending(std::function<void()> op, bool ordered = true, uint32_t begin = 0, uint32_t length = UINT32_MAX);

#if defined(MW12_DEKO3D)
  // Presentation (D3): the final image blitted into the swapchain's next image, then presented.
  std::unique_ptr<gpu::dk::Swapchain> swapchain_;
  void PresentDeko(gpu::ImageHandle source, uint32_t width, uint32_t height);
#endif

  // --- Frame capture (capture.cpp; --mw12_capture_frames, --mw12_capture_heavy) ---
  // At a swap: whether the next frame is captured (opens its directory and draw log).
  void CaptureBegin();
  // Every draw of a captured frame with its state and the textures its shaders read (each texture loaded
  // from memory is written once).
  void CaptureDraw(const Regs& regs, const CommandStream::Draw& draw, const char* outcome);
  // At the swap ending a captured frame: the render targets and resolved images, then the log closes.
  void CaptureEnd(uint32_t frontbuffer, uint32_t width, uint32_t height);
  // Writes an image (base level; all layers) to the capture directory, waiting for the GPU.
  void CaptureImage(const std::string& name, gpu::ImageHandle image, VkFormat format, uint32_t width, uint32_t height,
                    bool depth, uint32_t layers = 1, bool volume = false, uint32_t levels = 1);
  std::FILE* capture_log_ = nullptr;
  std::string capture_dir_;
  uint32_t capture_draws_ = 0, capture_resolves_ = 0, capture_textures_ = 0;
  std::unordered_map<uint64_t, uint32_t> capture_written_;  // texture image handle -> index
  uint64_t frame_draws_ = 0;        // draws of the frame being recorded
  uint64_t heavy_frames_ = 0;       // frames with 2000+ draws so far (the 3D scene)
  uint64_t heavy_captured_ = 0;     // heavy_frames_ at the last capture it triggered

  // --- Frame ---
  void EnsureFrame();

  gpu::Context vk_;  // the GPU backend's context (VkContext or DkContext)
  rex::memory::Memory* memory_ = nullptr;
  bool guest_gpu_probe_done_ = false;  // mw12_guest_gpu_probe ran (once a run)
  ShaderLibrary* library_ = nullptr;
  std::unique_ptr<TextureCache> textures_;

  std::unique_ptr<gpu::Bindings> bindings_;  // texture heaps, constant blocks, memory export window
  VkShaderModule rect_list_gs_ = VK_NULL_HANDLE;

  ActiveShader vertex_shader_, pixel_shader_;
  DrawInputs inputs_{vk_, *this, gpu_writes_};  // vertex, index and constant data of the draws, copied for the GPU
  TextureBindings texture_bindings_{*this};  // the draws' texture bindings (record thread)
  GpuResults results_{vk_};  // guest memory results waiting for their submission (ordered, readbacks)
  PipelineCache pipelines_{vk_};
  EdramTargets edram_{vk_, results_, *this};  // the EDRAM model: targets, passes, clears, resolves, barriers
  // EdramTargets::Host (diagnostics).
  uint64_t EdramTicks() const override { return BackTicks(); }
  void EdramStamp(std::string label) override { ProfileStamp(std::move(label)); }
  bool EdramProfiling() const override { return profiling_; }
  bool EdramProfileEndingPass() const override { return profile_ending_pass_; }
  uint64_t EdramProfilePassPs() const override { return profile_pass_ps_; }
  std::FILE* EdramCaptureLog() const override { return capture_log_; }
  uint32_t& EdramCaptureResolves() override { return capture_resolves_; }
  void EdramCaptureImage(const std::string& name, gpu::ImageHandle image, VkFormat format, uint32_t width,
                         uint32_t height, bool depth) override {
    CaptureImage(name, image, format, width, height, depth);
  }
  uint64_t EdramBinSelect() const override { return bin_select_; }
  void EdramNote(uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f,
                 uint32_t g) override {
    Note(kind, a, b, c, d, e, f, g);
  }

  uint64_t frame_ = 0;
  uint32_t merge_width_ = 0;  // set while a first-tile draw of predicated tiling begins its pass
  bool dumped_at_memexport_ = false;
  // The swap's blit into the presenter's image, recorded and submitted on the submit thread (BackSwap).
  static constexpr uint32_t kSwapBlits = 3;
  struct SwapBlit {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
  };
  SwapBlit swap_blits_[kSwapBlits];
  uint32_t swap_blit_index_ = 0;  // the thread that refreshes (record, submit or swap thread)
  // mw12_swap_thread: at the swap the frontbuffer is copied into one of these, in the frame's own command buffer,
  // and the presenter's refresh blits from that copy on a thread of its own once the frame is in the queue. The
  // record thread no longer drains the submit thread at every swap (12.6 % of its time on the console, nir17), and
  // a presenter that blocks holds nothing but the presentation. With two refreshes still waiting, a frame is not
  // presented (counted) instead of anything waiting.
  struct SwapCopy {
    gpu::ImageHandle image = VK_NULL_HANDLE;
    gpu::Memory allocation = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
  };
  static constexpr uint32_t kSwapCopies = 3;
  SwapCopy swap_copies_[kSwapCopies];
  uint32_t swap_copy_index_ = 0;
  struct SwapJob {
    uint64_t submission = 0;  // the frame's last command buffer: refreshed once it is in the queue
    std::function<void()> refresh;
  };
  std::thread swap_thread_;
  // Record thread above the game threads (mw12_record_priority < 0x3B): a watchdog lowers it back to 0x3B when it
  // runs for 250 ms without blocking (a spin at that priority would starve the game: nir9 froze the console).
  std::atomic<uint64_t> record_running_since_ns_{0};  // 0 while it blocks
  std::atomic<bool> watchdog_stop_{false};
  std::atomic<int32_t> record_set_priority_{0};  // a priority the record thread sets itself (no handle), 0: none
  uint32_t record_handle_ = 0;
  std::thread record_watchdog_;
  void RecordWatchdog(int32_t priority);
  std::mutex swap_mutex_;
  std::condition_variable swap_cv_;
  std::deque<SwapJob> swap_jobs_;
  bool swap_stop_ = false;
  std::atomic<uint32_t> swap_pending_{0};
  uint64_t swaps_dropped_ = 0;
  void SwapThreadMain();
  uint64_t phase_ticks_[kPhaseCount] = {};
  uint64_t record_start_ = 0;  // the draw being recorded: when its commands began
  uint64_t draw_start_ = 0;
  uint32_t watch_check_frames_ = 0;  // record thread: frames since the watched pages were counted
  uint32_t zero_check_frames_ = 0;   // record thread: frames since CheckZeroLoads (mw12_zero_texture_check)
  uint32_t evict_check_frames_ = 0;  // record thread: frames since unused textures were last released
  uint32_t watch_count_checks_ = 0;  // checks since the watched pages were counted (a walk of them)
  // The record thread's phase timers read the counter for one packet in kTimedEvery: an MRS of cntpct_el0 costs
  // tens of cycles on the A57, and there were ~20 a draw (5 % of the record thread on the console).
  static constexpr uint32_t kTimedEvery = 8;
  static constexpr uint32_t kTimelineSlots = 16;
  std::atomic<uint64_t> timeline_ring_[kTimelineSlots] = {};  // ring thread: when swap N was parsed
  std::atomic<uint64_t> timeline_ring_count_{0};
  uint64_t timeline_submit_[kTimelineSlots] = {};      // record thread: when swap N was submitted
  uint64_t timeline_submission_[kTimelineSlots] = {};  // and the submission that holds its work
  uint64_t timeline_submit_count_ = 0, timeline_done_count_ = 0;
  // Counters at each swap's submission (record busy ticks, pipelines made, textures loaded): their differences
  // say what each frame did.
  uint64_t timeline_busy_[kTimelineSlots] = {}, timeline_pipelines_[kTimelineSlots] = {},
           timeline_textures_[kTimelineSlots] = {}, timeline_texture_ns_[kTimelineSlots] = {},
           timeline_queue_lock_ns_[kTimelineSlots] = {};
  Timeline timeline_;
  void TimelineCompleted();
  bool timed_ = true;
  uint32_t timed_count_ = 0;
  // Lean record mode (mw12_record_lean): no packet is timed, so every BackTicks() pair reads 0.
  void NextPacketTimed() { timed_ = !lean_ && ++timed_count_ % kTimedEvery == 0; }
  uint64_t BackTicks() const { return timed_ ? Ticks() : 0; }    // and when BackDraw began
  // mw12_record_lean, latched on the record thread at each swap (and at AttachStream): the record thread's per-packet
  // and per-draw diagnostics are left out (phase timers, cvar reads per draw, hash-set diagnostics, the index buffer
  // bound again for every draw). The cvars the draws read are latched with it, once a frame.
#if defined(MW12_SHIPPING)
  static constexpr bool kDrawDiagnostics = false;
  static constexpr bool lean_ = true;
  static constexpr bool setup_verify_ = false;
#else
  static constexpr bool kDrawDiagnostics = true;
  bool lean_ = false;
  bool setup_verify_ = false;
#endif
  struct LeanCvars {
    bool profile_texture_mask_changes = false;
    bool draw_log = false, shadow_gather = true, verify_bindings = false, texture_post_spec = true,
         nir_memexport = true, skip_gpu_draws = false, depth_clear_attachments = true, barrier_tracking = true,
         barrier_narrow = true, depth_handover = true, setup_cache = false, setup_verify = false;
    bool compact_shared = false;
    int32_t submit_draws = 0, texture_payload_mode = 0;
    std::string skip_ps;
  } lean_cvars_;
  void LatchFrameCvars();
  // Lean: the record thread's busy time measured per busy span (from the first packet after idle to the next idle or
  // swap) instead of per sampled packet; in Ticks, not scaled by kTimedEvery.
  uint64_t busy_since_ = 0;
  uint64_t busy_span_ticks_ = 0;
  void CloseBusySpan() {
    if (busy_since_) {
      busy_span_ticks_ += Ticks() - busy_since_;
      busy_since_ = 0;
    }
  }
  uint32_t record_cpu_handle_ = 0;  // the record thread's handle (Switch), for its CPU time
  uint64_t packets_since_poll_ = 0;  // lean: packets since the core mask and the asked priority were last polled
 public:
  bool record_lean() const { return lean_; }
  // The record thread's CPU time so far (Switch: the kernel's thread tick count; 0 elsewhere). A system call: called
  // by the stats thread every report, never per packet.
  uint64_t record_cpu_ns() const;

 private:
  // GPU profile of one frame (gpu_profile.cpp).
  void ProfileStamp(std::string label);
  void ProfileResolve(const Regs& regs);
  void ProfileFrameStart();
  void ProfileFrameEnd();
  std::unique_ptr<gpu::TimestampPool> profile_pool_;  // the profiled frame's timestamps (gpu_profile.cpp)
  bool profiling_ = false;
  uint32_t headroom_reports_ = 0;  // BackSwap's eviction checks (every 30 frames), for the heap headroom log
  bool profile_ending_pass_ = false;  // ProfileStamp ends a pass: that pass gets no timestamp of its own
  uint64_t profile_pass_ps_ = 0;      // mw12_gpu_profile_split: the pixel shader of the pass's draws
  std::vector<std::string> profile_labels_;
 public:
  const uint64_t* needs_upload_why() const { return textures_ ? textures_->needs_upload_why_ : nullptr; }
  const uint64_t* cube_checks() const { return textures_ ? textures_->cube_checks_ : nullptr; }
  // Why a render pass ended (EdramTargets::PassEnd; stats().pass_ends).
  using enum EdramTargets::PassEnd;
  static constexpr const auto& kPassEndNames = EdramTargets::kPassEndNames;

 private:
  uint32_t draws_in_submission_ = 0;  // draws recorded into the command buffer of submission draws_submission_
  uint64_t draws_submission_ = UINT64_MAX;
  // Predicated tiling (--mw12_merge_tiles): the tiles seen in this frame (pitch, count), and the ones of the
  // previous frame that this frame draws as one pass.
  uint32_t tiles_seen_pitch_ = 0, tiles_seen_count_ = 0;  // ring thread
  uint32_t tiles_merge_pitch_ = 0, tiles_merge_count_ = 1;  // ring thread
  uint64_t bin_select_ = ~uint64_t(0);  // of the draw or resolve being executed
 public:
  uint32_t merged_tile_pitch() const { return tiles_merge_pitch_; }

 private:
  // The reflection probe face being drawn (--mw12_probe_half_rate).
  bool SkipProbeFace(const Regs& regs, bool resolve);
  uint32_t probe_position_ = 0;
  bool probe_after_base_ = false;
  // The shadow cascade being drawn (--mw12_shadow_cascades, --mw12_shadow_far_period).
  bool SkipShadowCascade(const Regs& regs, bool resolve, uint32_t prim);
  uint32_t shadow_cascade_ = 0;  // depth resolves of the shadow atlas so far this frame
  struct RecentEvent {
    uint64_t frame;
    uint32_t kind;  // 0 resolve, 1 memexport pixel shader draw
    uint32_t a, b, c, d, e, f, g;
  };
  std::array<RecentEvent, 48> recent_{};
  uint32_t recent_position_ = 0;
  void Note(uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f = 0,
            uint32_t g = 0) {
    recent_[recent_position_++ % recent_.size()] = {frame_, kind, a, b, c, d, e, f, g};
  }
  Stats stats_;
};

}  // namespace mw12::render
