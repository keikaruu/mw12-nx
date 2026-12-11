// MW12 renderer: GPU profile of one frame (--mw12_gpu_profile=N profiles the frame after swap N).
//
// A timestamp is written at the end of every render pass, resolve and command buffer of the frame; the
// GPU time between two consecutive timestamps is named after the later one (the pass that ended, the
// resolve, or the GPU idle between command buffers). The log gets the most expensive ones and the sum
// of each kind.

#include "gpu/gpu.h"
#include "renderer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>

#include <rex/cvar.h>
#include <rex/logging.h>

REXCVAR_DEFINE_INT32(mw12_gpu_profile, 0, "MW12",
                     "MW12 renderer: GPU time of every render pass and resolve of the frame after this swap, "
                     "written to the log (0: off; -N: the frame after the N-th frame of the 3D scene)");
REXCVAR_DEFINE_BOOL(mw12_gpu_profile_split, false, "MW12",
                    "MW12 renderer: in a profiled frame, a render pass ends where the pixel shader changes, and the "
                    "GPU time is also summed by pixel shader (exact on deko3d)");
REXCVAR_DEFINE_INT32(mw12_gpu_profile_every, 0, "MW12",
                     "MW12 renderer: profile one frame of the 3D scene every this many seconds, as mw12_gpu_profile "
                     "(0: off). deko3d: every timestamp waits for all earlier GPU work, so the spans are exact and "
                     "that frame is slower");

namespace mw12::render {

namespace {
constexpr uint32_t kProfileQueries = 16384;
}

void Renderer::ProfileStamp(std::string label) {
  if (!profiling_ || !vk_.recording() || profile_labels_.size() >= kProfileQueries) {
    return;
  }
#if defined(MW12_DEKO3D)
  // The timestamp once everything before it finished: a timestamp is written when the pipe reaches it, while the
  // work before it may still run, which gave a heavy pass's time to the cheap one after it (2026-11-03).
  // Outside passes only: a barrier inside one hung the GPU (console, 2026-11-04). A draw's timestamp ends its pass
  // (quietly: the draw's span is the one that counts); the next draw begins it again.
  if (edram_.pass().active) {
    profile_ending_pass_ = true;
    edram_.EndPass();
    profile_ending_pass_ = false;
  }
  gpu::Commands(vk_).ProfileBarrier();
  profile_pool_->Write(uint32_t(profile_labels_.size()));
#else
  profile_pool_->Write(uint32_t(profile_labels_.size()));
  // The profiled frame only: nothing after the stamp starts before it, so each span is its own work (without the
  // renderer's barriers between passes and resolves, spans overlapped and blurred the per-draw times).
  // (Outside passes only: a pipeline barrier inside dynamic rendering is not allowed.)
  if (!edram_.pass().active) {
    gpu::Commands(vk_).FullBarrier();
  }
#endif
  profile_labels_.push_back(std::move(label));
}

void Renderer::ProfileResolve(const Regs& regs) {
  if (profiling_) {
    ProfileStamp(fmt::format("resolve dest {:08X} pitch {:08X} info {:08X} (and what came before it)",
                             regs[XE_GPU_REG_RB_COPY_DEST_BASE], regs[XE_GPU_REG_RB_COPY_DEST_PITCH],
                             regs[XE_GPU_REG_RB_COPY_DEST_INFO]));
  }
}

void Renderer::ProfileFrameStart() {
  const int32_t frame = REXCVAR_GET(mw12_gpu_profile);
  // Negative: the frame after the -N-th frame of the 3D scene (2000+ draws; frame_draws_ is the last frame's).
  const bool by_swap = frame > 0 && frame_ == uint64_t(frame);
  const bool by_scene = frame < 0 && frame_draws_ >= 2000 && heavy_frames_ + 1 == uint64_t(-int64_t(frame));
  // Periodic (mw12_gpu_profile_every): a frame after one of the 3D scene, every N seconds.
  bool by_period = false;
  if (const int32_t every = REXCVAR_GET(mw12_gpu_profile_every); every > 0 && frame_draws_ >= 2000) {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last >= std::chrono::seconds(every)) {
      last = now;
      by_period = true;
    }
  }
  if (!by_swap && !by_scene && !by_period) {
    return;
  }
  if (!profile_pool_) {
    profile_pool_ = std::make_unique<gpu::TimestampPool>(vk_);
  }
  if (!profile_pool_->Create(kProfileQueries)) {
    return;
  }
  EnsureFrame();
  profile_pool_->Reset();
  profiling_ = true;
  profile_labels_.clear();
  ProfileStamp("frame start");
}

void Renderer::ProfileFrameEnd() {
  if (!profiling_) {
    return;
  }
  profiling_ = false;
  Flush(true);
  const uint32_t count = uint32_t(profile_labels_.size());
  std::vector<uint64_t> ticks(count);
  if (count < 2 || !profile_pool_->Read(count, ticks.data())) {
    REXLOG_WARN("[mw12r] gpu profile: no results");
    return;
  }
  const double ns_per_tick = vk_.timestamp_period_ns();
  struct Span {
    double ms;
    uint32_t index;
  };
  std::vector<Span> spans;
  std::map<std::string, std::pair<double, uint32_t>> kinds;
  double total = 0.0;
  for (uint32_t i = 1; i < count; ++i) {
    const double ms = ticks[i] > ticks[i - 1] ? double(ticks[i] - ticks[i - 1]) * ns_per_tick / 1e6 : 0.0;
    spans.push_back({ms, i});
    total += ms;
    const std::string& label = profile_labels_[i];
    auto& kind = kinds[label.substr(0, label.find(' '))];
    kind.first += ms;
    ++kind.second;
  }
  REXLOG_INFO("[mw12r] gpu profile of frame {}: {:.2f} ms from the first timestamp to the last, {} spans", frame_,
              total, spans.size());
  for (const auto& [kind, sum] : kinds) {
    REXLOG_INFO("[mw12r] gpu profile: {:<8} {:7.2f} ms ({:4.1f}%) in {}", kind, sum.first,
                total > 0.0 ? sum.first * 100.0 / total : 0.0, sum.second);
  }
  // By pixel shader (mw12_gpu_profile_split): the time of each pixel shader and pass size, the sum of its passes.
  struct ShaderTime {
    double ms = 0.0;
    uint32_t draws = 0;
  };
  std::map<std::string, ShaderTime> shaders;
  for (const Span& span : spans) {
    const std::string& label = profile_labels_[span.index];
    if (const size_t tail = label.find(" draws ps "); label.rfind("pass ", 0) == 0 && tail != std::string::npos) {
      // mw12_gpu_profile_split: "pass <targets> WxH N draws ps X" -> by pixel shader and pass size.
      const size_t count_start = label.rfind(' ', tail - 1) + 1;
      const size_t size_start = label.rfind(' ', count_start - 2) + 1;
      auto& shader = shaders["ps " + label.substr(tail + 10) + " " +
                             label.substr(size_start, count_start - 1 - size_start)];
      shader.ms += span.ms;
      shader.draws += uint32_t(std::strtoul(label.c_str() + count_start, nullptr, 10));
    }
  }
  if (!shaders.empty()) {
    std::vector<std::pair<std::string, ShaderTime>> sorted(shaders.begin(), shaders.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    for (size_t i = 0; i < sorted.size() && i < 40; ++i) {
      REXLOG_INFO("[mw12r] gpu profile by shader: {:7.3f} ms ({:4.1f}%)  {:4} draws  {:7.1f} us each  {}",
                  sorted[i].second.ms, total > 0.0 ? sorted[i].second.ms * 100.0 / total : 0.0,
                  sorted[i].second.draws, sorted[i].second.ms * 1000.0 / sorted[i].second.draws, sorted[i].first);
    }
  }
  std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.ms > b.ms; });
  for (size_t i = 0; i < spans.size() && i < 40; ++i) {
    REXLOG_INFO("[mw12r] gpu profile: {:6.3f} ms  #{:<4} {}", spans[i].ms, spans[i].index,
                profile_labels_[spans[i].index]);
  }
}

}  // namespace mw12::render
