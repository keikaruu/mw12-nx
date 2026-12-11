// MW12 renderer: the GPU seam's Vulkan implementation (docs/d1-gpu-seam.md): NVK on the console, the PC's driver.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "../vk_context.h"
#include "gpu_types.h"

namespace mw12::render::gpu::vk {

// GPU timestamps of one profiled frame (gpu_profile.cpp).
class TimestampPool {
 public:
  explicit TimestampPool(VkContext& vk) : vk_(vk) {}
  ~TimestampPool();
  bool Create(uint32_t count);
  bool valid() const { return pool_ != VK_NULL_HANDLE; }
  void Reset();                    // recorded: every query of the pool
  void Write(uint32_t index);      // recorded: after the work before it
  bool Read(uint32_t count, uint64_t* ticks);  // waits for the results
  double period_ns() const { return vk_.timestamp_period_ns(); }

 private:
  VkContext& vk_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  uint32_t count_ = 0;
};

// Resources (D2b): images through VMA, views, samplers. Destroy* now (shutdown), *Later after the GPU is done with
// what is submitted or being recorded.
bool CreateImage(VkContext& vk, const ImageDesc& desc, VkImage& image, VmaAllocation& memory);
void DestroyImage(VkContext& vk, VkImage image, VmaAllocation memory);
void DestroyImageLater(VkContext& vk, VkImage image, VmaAllocation memory);
uint64_t MemorySize(VkContext& vk, VmaAllocation memory);
bool CreateView(VkContext& vk, VkImage image, const ViewDesc& desc, VkImageView& view);
void DestroyView(VkContext& vk, VkImageView view);
void DestroyViewLater(VkContext& vk, VkImageView view);
bool CreateSampler(VkContext& vk, const SamplerDesc& desc, VkSampler& sampler);
void DestroySampler(VkContext& vk, VkSampler sampler);

// Objects (pipelines so far). Thread-safe where the driver's creation is (the pipeline worker uses it).
class Device {
 public:
  explicit Device(VkContext& vk) : vk_(vk) {}
  // The shader stages are the backend's own (SPIR-V modules or NIR, specialisation): made by the renderer's shader
  // path. VK_NULL_HANDLE if the driver refused.
  VkPipeline CreateGraphicsPipeline(const PipelineState& state, const VkPipelineShaderStageCreateInfo* stages,
                                    uint32_t stage_count, VkPipelineLayout layout, VkPipelineCache cache,
                                    VkPipelineCreateFlags flags);

 private:
  VkContext& vk_;
};

// What the shaders read besides vertices: the bindless texture heaps (2D, 3D and cube images, samplers; written by
// the texture cache), the three constant blocks (vertex, pixel, shared) and the memory export window. Draws on the
// record thread only.
class Bindings {
 public:
  explicit Bindings(VkContext& vk) : vk_(vk) {}
  // heap_sizes: descriptors in each heap; the constant and shared block sizes in bytes.
  bool Create(const uint32_t heap_sizes[4], uint32_t constant_block_bytes, uint32_t shared_block_bytes);
  // Before the device goes (the object itself stays until the deferred releases have run).
  void Destroy();
  VkPipelineLayout pipeline_layout() const { return pipeline_layout_; }
  // The texture heaps (2D, 3D, cube images; samplers). The returned words are the driver's descriptor handles the
  // shaders combine (image | sampler << 20; 0 when the driver gives none: handles() false).
  bool handles() const { return get_descriptor_ != nullptr; }
  uint32_t WriteImage(uint32_t heap, uint32_t slot, VkImageView view);
  uint32_t WriteSampler(uint32_t slot, VkSampler sampler);
  // Recorded before a draw: the vertex and pixel constant blocks at offsets in `constants`, the shared block at an
  // offset in `shared` (the heaps are bound with them, once a command buffer). false: out of descriptor sets.
  bool BindUniforms(VkBuffer constants, uint32_t vertex_offset, uint32_t pixel_offset, VkBuffer shared,
                    uint32_t shared_offset);
  // Recorded before a memory export draw: the guest memory window it writes (size 0: none).
  bool BindMemExport(VkBuffer buffer, uint64_t offset, uint64_t size);

 private:
  VkContext& vk_;
  uint32_t constant_block_bytes_ = 0, shared_block_bytes_ = 0;
  VkDescriptorSetLayout heap_layouts_[4] = {};
  VkDescriptorSetLayout uniform_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout memexport_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool heap_pool_ = VK_NULL_HANDLE, uniform_pool_ = VK_NULL_HANDLE, memexport_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet heap_sets_[4] = {};
  PFN_vkGetDescriptorEXT get_descriptor_ = nullptr;
  // Uniform sets by the buffers of the constant blocks and of the shared block.
  struct UniformSet {
    VkBuffer constants = VK_NULL_HANDLE, shared = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
  };
  std::unordered_map<uint64_t, UniformSet> uniform_sets_;
  UniformSet last_uniform_set_;
  std::vector<VkDescriptorSet> memexport_free_sets_;
  // What the command buffer being recorded has bound (submission: which one).
  uint64_t bound_submission_ = UINT64_MAX;
  VkDescriptorSet bound_uniform_set_ = VK_NULL_HANDLE;
  uint32_t bound_offsets_[3] = {};
};

// Commands recorded into the frame being built.
class Commands {
 public:
  explicit Commands(VkContext& vk) : vk_(vk) {}

  // Everything written before is visible to everything after (the profiler's spans; outside render passes).
  void FullBarrier();
  // The profiler's barrier before a timestamp: none here (Vulkan allows no barrier inside dynamic rendering).
  void ProfileBarrier() {}
  // An image about to be written by copies: from nothing (new) or after its earlier reads and writes (reloaded).
  void PrepareImageForUpload(VkImage image, uint32_t levels, uint32_t layers, bool keep_content);
  void CopyBufferToImage(VkBuffer buffer, VkImage image, const BufferImageLevel* levels, uint32_t count);
  // A new colour image's first content: every level and layer cleared to rgba.
  void InitializeCleared(VkImage image, uint32_t levels, uint32_t layers, const float rgba[4]);
  // Copies that read what earlier passes and copies wrote, and their results read by shaders after.
  void BarrierBeforeCopies();
  void BarrierCopiesToShaders();
  // One square region from layer 0 / level 0 of src (at row src_y) to a level and layer of dst.
  void CopyImageToLayer(VkImage src, uint32_t src_y, VkImage dst, uint32_t dst_level, uint32_t dst_layer,
                        uint32_t width, uint32_t height);

  // Render targets (targets.cpp). A new image's first use: its content is undefined, every later access waits.
  void InitializeImage(VkImage image, Aspects aspects);
  // The renderer's barrier between passes and copies: everything written before visible to everything after.
  // narrow: only render target output and copies are waited for (plus shader stores when there were some).
  void PassBarrier(bool narrow, bool shader_stores);
  // Level 0 / layer 0 rectangles of single-level images.
  void CopyImage(VkImage src, VkImage dst, Aspects aspects, int32_t src_x, int32_t src_y, int32_t dst_x,
                 int32_t dst_y, uint32_t width, uint32_t height);
  // Scaled copy of [src_x0, src_x1) x [src_y0, src_y1) to [dst_x0, dst_x1) x [dst_y0, dst_y1).
  void BlitImage(VkImage src, VkImage dst, Aspects aspects, const int32_t src_rect[4], const int32_t dst_rect[4],
                 bool linear);
  // Tightly packed rows of one aspect into a host-visible buffer.
  void CopyImageToBuffer(VkImage image, Aspects aspect, int32_t x, int32_t y, uint32_t width, uint32_t height,
                         VkBuffer buffer, uint64_t offset);
  // A render pass over up to 4 colour targets and a depth-stencil one (null views: unused), content kept.
  void BeginRendering(const VkImageView color[4], VkImageView depth_stencil, uint32_t width, uint32_t height);
  void EndRendering();
  // Inside a pass: a rectangle of a colour attachment, or of the depth-stencil one.
  void ClearColorAttachment(uint32_t index, const VkClearValue& value, const VkClearRect& rect);
  void ClearDepthStencilAttachment(const VkClearValue& value, const VkClearRect& rect,
                                   Aspects aspects = kDepthStencil);
  // Copies after copies of the same image (edge padding).
  void BarrierBetweenCopies();

  // Draws (inside a pass). Dynamic state, set when it changed (the renderer remembers what is set).
  void SetViewport(const VkViewport& viewport);
  void SetScissor(const VkRect2D& scissor);
  void SetBlendConstants(const float rgba[4]);
  void SetDepthBias(float constant, float slope);
  // Front and back: reference, compare mask, write mask.
  void SetStencil(const uint32_t front_back[6]);
  void BindVertexBuffers(uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets);
  void DrawIndexed(VkBuffer index_buffer, uint64_t index_offset, bool index_32bit, uint32_t index_count,
                   int32_t vertex_offset);
  void Draw(uint32_t vertex_count, uint32_t first_vertex);
  void BindGraphicsPipeline(VkPipeline pipeline);

 private:
  VkContext& vk_;
};

}  // namespace mw12::render::gpu::vk
