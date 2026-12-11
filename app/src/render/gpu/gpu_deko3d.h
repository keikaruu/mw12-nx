// MW12 renderer: the GPU seam's deko3d implementation (docs/d2-deko3d-backend.md). The same calls as gpu::vk with
// deko3d's objects: images are gpu::dk::Image (image, layout and its memory), buffers are GPU addresses, pipelines
// are baked state replayed as commands (deko3d has no pipeline objects).
#pragma once

#if defined(__SWITCH__)

#include <deko3d.h>

#include <cstdint>
#include <vector>

#include <rex/system/frame_trace.h>

#include "../dk_context.h"
#include "gpu_types.h"

namespace mw12::render::gpu::dk {

// An image with its memory (one block of its own for now; the image pool comes with D2b).
struct ImageHeap;
struct Image {
  DkImage image{};
  DkImageLayout layout{};
  DkMemBlock block = nullptr;  // its own memory block, or none: a range of a shared heap (heap, offset)
  ImageHeap* heap = nullptr;
  uint32_t offset = 0, bytes = 0;
  DkImageFormat format = DkImageFormat_None;
  uint32_t width = 0, height = 0, depth = 1, levels = 1, layers = 1;
  bool depth_stencil = false;
};
// Creates a 2D image (levels, layers) of `format`. usage: DkImageFlags (render, 2D engine, ...).
bool CreateImage(DkContext& dk, DkImageFormat format, uint32_t width, uint32_t height, uint32_t levels,
                 uint32_t layers, uint32_t usage, Image& out);
void DestroyImageLater(DkContext& dk, Image& image);

// The seam's resources (gpu::vk's shape): images and views are objects of ours, handles are pointers to them; there
// is no separate memory handle (each image owns its block).
struct View {
  DkImageView view{};
  Image* image = nullptr;
};
struct Sampler {
  DkSampler sampler{};
};
DkImageFormat ImageFormat(VkFormat format);  // DkImageFormat_None: not supported
bool CreateImage(DkContext& dk, const ImageDesc& desc, Image*& image, void*& memory);
void DestroyImage(DkContext& dk, Image* image, void* memory);
void DestroyImageLater(DkContext& dk, Image* image, void* memory);
uint64_t MemorySize(DkContext& dk, void* memory);
bool CreateView(DkContext& dk, Image* image, const ViewDesc& desc, View*& view);
void DestroyView(DkContext& dk, View* view);
void DestroyViewLater(DkContext& dk, View* view);
bool CreateSampler(DkContext& dk, const SamplerDesc& desc, Sampler*& sampler);
void DestroySampler(DkContext& dk, Sampler* sampler);

// A draw's state baked from gpu::PipelineState, with its shaders.
struct Pipeline {
  const DkShader* vertex = nullptr;
  const DkShader* fragment = nullptr;  // nullptr: depth only
  const DkShader* geometry = nullptr;  // rect lists
  DkPrimitive primitive = DkPrimitive_Triangles;
  bool primitive_restart = false;
  DkRasterizerState rasterizer{};
  DkColorState color{};
  DkColorWriteState color_write{};
  DkBlendState blend[4]{};
  // The blend states as 3D engine methods (7 words a target), bound with dkCmdBufReplayCmds: deko3d 0.5.0's
  // dkCmdBufBindBlendStates writes the destination colour factor into FuncAlphaDst (banjo-nx).
  uint32_t blend_words[4 * 7]{};
  uint32_t color_count = 0;
  DkDepthStencilState depth_stencil{};
  DkVtxAttribState attributes[16]{};
  DkVtxBufferState buffers[16]{};
  uint32_t attribute_count = 0, buffer_count = 0;
  mutable std::vector<uint32_t> fixed_commands;  // populated by the recording thread on first use
  mutable bool fixed_capture_attempted = false;
};

// The console's presentation (D3): a dkSwapchain on the default window, its images render targets and blit
// destinations. Destroyed before the process exits (a swapchain left with buffers queued made vi abort and the
// console power off, docs/console-shutdowns).
class Swapchain {
 public:
  static constexpr uint32_t kImages = 3;
  bool Create(DkContext& dk, void* native_window, uint32_t width, uint32_t height);
  void Destroy(DkContext& dk);
  bool valid() const { return swapchain_ != nullptr; }
  // Waits for a free image (the display's pace) and has the queue wait for it before what comes next.
  int Acquire(DkContext& dk) {
    rex::trace::Span span(rex::trace::kGpuWait, 3);  // waits for a free swapchain image
    return dkQueueAcquireImage(dk.queue(), swapchain_);
  }
  void Present(DkContext& dk, int slot) {
    rex::trace::Point(rex::trace::kPresent, uint32_t(slot));
    dkQueuePresentImage(dk.queue(), swapchain_, slot);
  }
  Image* image(int slot) { return &images_[slot]; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }

 private:
  DkSwapchain swapchain_ = nullptr;
  Image images_[kImages];
  uint32_t width_ = 0, height_ = 0;
};

class Device {
 public:
  explicit Device(DkContext& dk) : dk_(dk) {}
  // Vertex attributes in formats with no deko3d attribute type are left out (false: some were).
  bool CreateGraphicsPipeline(const PipelineState& state, const DkShader* vertex, const DkShader* fragment,
                              Pipeline& out, const DkShader* geometry = nullptr);

 private:
  DkContext& dk_;
};

// Uniform and storage buffers by address: constant buffer N of the shaders is uniform buffer N (bank c[N+2]).
class Bindings {
 public:
  explicit Bindings(DkContext& dk) : dk_(dk) {}
  // heap_sizes: 2D, 3D and cube image descriptors, samplers (gpu::vk's heaps, here one image array and one sampler
  // array: a texture handle is image index | sampler index << 20, as dkMakeTextureHandle makes it).
  bool Create(const uint32_t heap_sizes[4], uint32_t constant_block_bytes, uint32_t shared_block_bytes);
  void Destroy();
  bool handles() const { return true; }
  uint32_t WriteImage(uint32_t heap, uint32_t slot, View* view);
  uint32_t WriteSampler(uint32_t slot, Sampler* sampler);
  bool BindUniforms(DkGpuAddr constants, uint32_t vertex_offset, uint32_t pixel_offset, DkGpuAddr shared,
                    uint32_t shared_offset);
  bool BindMemExport(DkGpuAddr buffer, uint64_t offset, uint64_t size);

 private:
  DkContext& dk_;
  uint32_t constant_block_bytes_ = 0, shared_block_bytes_ = 0;
  // The descriptor arrays (CPU-written, GPU-read) and where each image heap starts in the image array.
  DkMemBlock descriptors_ = nullptr;
  DkImageDescriptor* images_ = nullptr;
  DkSamplerDescriptor* samplers_ = nullptr;
  DkGpuAddr images_gpu_ = 0, samplers_gpu_ = 0;
  uint32_t image_count_ = 0, sampler_count_ = 0, heap_base_[3] = {};
  uint64_t bound_submission_ = UINT64_MAX;  // the command buffer that has the arrays bound
  uint64_t uniform_submission_ = UINT64_MAX;
  DkGpuAddr uniform_addresses_[3] = {};
  bool uniform_deltas_ = false;
  bool written_ = false;                    // descriptors written since the last invalidation
};

// GPU timestamps: 16-byte reports (value, timestamp) into a readback block.
class TimestampPool {
 public:
  explicit TimestampPool(DkContext& dk) : dk_(dk) {}
  ~TimestampPool();
  bool Create(uint32_t count);
  bool valid() const { return block_ != nullptr; }
  void Reset() {}
  void Write(uint32_t index);
  bool Read(uint32_t count, uint64_t* ticks);  // in ns (period_ns() is 1)
  double period_ns() const { return 1.0; }

 private:
  DkContext& dk_;
  DkMemBlock block_ = nullptr;
  uint32_t count_ = 0;
  uint64_t submission_ = 0;  // the frame the last Write went into
};

class Commands {
 public:
  explicit Commands(DkContext& dk) : dk_(dk), cmd_(dk.command_buffer()) {}

  void FullBarrier();
  // The profiler's: all earlier work finished before what follows starts (no cache invalidation; allowed while
  // rendering).
  void ProfileBarrier();
  void BarrierBeforeCopies();
  void BarrierCopiesToShaders();
  void BarrierBetweenCopies();
  void PassBarrier(bool narrow, bool shader_stores);

  void PrepareImageForUpload(Image* image, uint32_t levels, uint32_t layers, bool keep_content) {}
  void CopyBufferToImage(DkGpuAddr buffer, Image* image, const BufferImageLevel* levels, uint32_t count);
  void InitializeCleared(Image* image, uint32_t levels, uint32_t layers, const float rgba[4]);
  void InitializeImage(Image* image, Aspects aspects) {}
  void CopyImageToLayer(Image* src, uint32_t src_y, Image* dst, uint32_t dst_level, uint32_t dst_layer,
                        uint32_t width, uint32_t height);
  void CopyImage(Image* src, Image* dst, Aspects aspects, int32_t src_x, int32_t src_y, int32_t dst_x, int32_t dst_y,
                 uint32_t width, uint32_t height);
  void BlitImage(Image* src, Image* dst, Aspects aspects, const int32_t src_rect[4], const int32_t dst_rect[4],
                 bool linear);
  void CopyImageToBuffer(Image* image, Aspects aspect, int32_t x, int32_t y, uint32_t width, uint32_t height,
                         DkGpuAddr buffer, uint64_t offset);

  void BeginRendering(View* const color[4], View* depth_stencil, uint32_t width, uint32_t height);
  void EndRendering() {}
  void ClearColorAttachment(uint32_t index, const ClearValue& value, const Rect& rect);
  void ClearDepthStencilAttachment(const ClearValue& value, const Rect& rect, Aspects aspects = kDepthStencil);

  void SetViewport(const Viewport& viewport);
  void SetViewport(const VkViewport& v) { SetViewport(Viewport{v.x, v.y, v.width, v.height, v.minDepth, v.maxDepth}); }
  void SetScissor(const VkRect2D& r) { SetScissor(Rect{r.offset.x, r.offset.y, r.extent.width, r.extent.height}); }
  void ClearColorAttachment(uint32_t index, const VkClearValue& value, const VkClearRect& rect) {
    ClearColorAttachment(index, reinterpret_cast<const ClearValue&>(value), RectOf(rect));
  }
  void ClearDepthStencilAttachment(const VkClearValue& value, const VkClearRect& rect,
                                   Aspects aspects = kDepthStencil) {
    ClearDepthStencilAttachment(reinterpret_cast<const ClearValue&>(value), RectOf(rect), aspects);
  }
  void BindVertexBuffers(uint32_t count, const DkGpuAddr* buffers, const VkDeviceSize* offsets) {
    uint32_t sizes[16];
    for (uint32_t i = 0; i < count && i < 16; ++i) sizes[i] = 64u << 20;
    BindVertexBuffers(count, buffers, reinterpret_cast<const uint64_t*>(offsets), sizes);
  }
  void SetScissor(const Rect& scissor);
  void SetBlendConstants(const float rgba[4]);
  void SetDepthBias(float constant, float slope);
  void SetStencil(const uint32_t front_back[6]);
  // sizes: bytes readable from each address.
  void BindVertexBuffers(uint32_t count, const DkGpuAddr* buffers, const uint64_t* offsets, const uint32_t* sizes);
  void DrawIndexed(DkGpuAddr index_buffer, uint64_t index_offset, bool index_32bit, uint32_t index_count,
                   int32_t vertex_offset);
  void Draw(uint32_t vertex_count, uint32_t first_vertex);
  void BindGraphicsPipeline(const Pipeline* pipeline);

 private:
  void ClearRect(const Rect& rect);  // the scissor and viewport for a clear
  void RestoreAfterClear();
  static Rect RectOf(const VkClearRect& r) {
    return Rect{r.rect.offset.x, r.rect.offset.y, r.rect.extent.width, r.rect.extent.height};
  }
  DkContext& dk_;
  DkCmdBuf cmd_;
};

}  // namespace mw12::render::gpu::dk

#endif  // __SWITCH__
