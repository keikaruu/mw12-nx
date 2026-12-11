// MW12 renderer: the GPU seam's Vulkan implementation (docs/d1-gpu-seam.md).
#include "gpu_vulkan.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <iterator>

#include <rex/graphics/xenos.h>

#include "../regs.h"

namespace mw12::render::gpu::vk {

namespace {

// A Vulkan handle's bits (pointers on 64-bit platforms).
template <typename T>
uint64_t HandleBits(T handle) {
  if constexpr (std::is_pointer_v<T>) {
    return uint64_t(reinterpret_cast<uintptr_t>(handle));
  } else {
    return uint64_t(handle);
  }
}

VkBlendFactor BlendFactor(uint32_t xenos_factor) {
  switch (xenos_factor) {
    case 0: return VK_BLEND_FACTOR_ZERO;
    case 1: return VK_BLEND_FACTOR_ONE;
    case 4: return VK_BLEND_FACTOR_SRC_COLOR;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 6: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 7: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 8: return VK_BLEND_FACTOR_DST_COLOR;
    case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 10: return VK_BLEND_FACTOR_DST_ALPHA;
    case 11: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 12: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 13: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 14: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 15: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case 16: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    default: return VK_BLEND_FACTOR_ONE;
  }
}

VkBlendOp BlendOp(uint32_t xenos_op) {
  switch (xenos_op) {
    case 1: return VK_BLEND_OP_SUBTRACT;
    case 2: return VK_BLEND_OP_MIN;
    case 3: return VK_BLEND_OP_MAX;
    case 4: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default: return VK_BLEND_OP_ADD;
  }
}

}  // namespace

VkPipeline Device::CreateGraphicsPipeline(const PipelineState& key, const VkPipelineShaderStageCreateInfo* stages,
                                          uint32_t stage_count, VkPipelineLayout layout, VkPipelineCache cache,
                                          VkPipelineCreateFlags flags) {
  VkVertexInputBindingDescription bindings[16];
  VkVertexInputAttributeDescription attributes[16];
  for (uint32_t i = 0; i < key.binding_count; ++i) {
    bindings[i] = {i, key.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
  }
  for (uint32_t i = 0; i < key.attribute_count; ++i) {
    attributes[i] = {i, key.attributes[i].binding, key.attributes[i].format, key.attributes[i].offset};
  }
  VkPipelineVertexInputStateCreateInfo vertex_input{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vertex_input.vertexBindingDescriptionCount = key.binding_count;
  vertex_input.pVertexBindingDescriptions = bindings;
  vertex_input.vertexAttributeDescriptionCount = key.attribute_count;
  vertex_input.pVertexAttributeDescriptions = attributes;

  VkPipelineInputAssemblyStateCreateInfo input_assembly{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  input_assembly.topology = VkPrimitiveTopology(key.topology);
  input_assembly.primitiveRestartEnable = key.primitive_restart;

  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;

  VkPipelineRasterizationStateCreateInfo raster{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = key.cull_mode;
  raster.frontFace = key.front_face_cw ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.depthBiasEnable = key.depth_bias;
  // With clipping disabled the Xenos does not clip against the near and far planes either.
  raster.depthClampEnable = key.depth_clamp;
  raster.lineWidth = 1.0f;

  VkPipelineMultisampleStateCreateInfo multisample{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  const auto stencil_state = [](uint32_t packed) {
    VkStencilOpState s{};
    s.failOp = VkStencilOp(packed & 7);
    s.passOp = VkStencilOp((packed >> 3) & 7);
    s.depthFailOp = VkStencilOp((packed >> 6) & 7);
    s.compareOp = VkCompareOp((packed >> 9) & 7);
    s.compareMask = 0xFF;
    s.writeMask = 0xFF;
    return s;
  };
  VkPipelineDepthStencilStateCreateInfo depth_stencil{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  depth_stencil.depthTestEnable = key.depth_test;
  depth_stencil.depthWriteEnable = key.depth_write;
  depth_stencil.depthCompareOp = VkCompareOp(key.depth_compare);
  depth_stencil.stencilTestEnable = key.stencil_test;
  depth_stencil.front = stencil_state(key.stencil_front);
  depth_stencil.back = stencil_state(key.stencil_back);

  VkPipelineColorBlendAttachmentState blend[4]{};
  for (uint32_t i = 0; i < key.color_count; ++i) {
    const uint32_t b = key.blend[i];
    blend[i].colorWriteMask = (key.write_masks >> (i * 4)) & 0xF;
    if (b) {
      reg::RB_BLENDCONTROL control;
      control.value = b;
      blend[i].blendEnable = VK_TRUE;
      blend[i].srcColorBlendFactor = BlendFactor(uint32_t(control.color_srcblend));
      blend[i].dstColorBlendFactor = BlendFactor(uint32_t(control.color_destblend));
      blend[i].colorBlendOp = BlendOp(uint32_t(control.color_comb_fcn));
      blend[i].srcAlphaBlendFactor = BlendFactor(uint32_t(control.alpha_srcblend));
      blend[i].dstAlphaBlendFactor = BlendFactor(uint32_t(control.alpha_destblend));
      blend[i].alphaBlendOp = BlendOp(uint32_t(control.alpha_comb_fcn));
    }
  }
  VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  color_blend.attachmentCount = key.color_count;
  color_blend.pAttachments = blend;

  const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_DEPTH_BIAS,        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
      VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
      VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = uint32_t(std::size(dynamic_states));
  dynamic.pDynamicStates = dynamic_states;

  VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rendering.colorAttachmentCount = key.color_count;
  rendering.pColorAttachmentFormats = key.color_formats;
  rendering.depthAttachmentFormat = key.depth_format;
  rendering.stencilAttachmentFormat = key.depth_format;

  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.pNext = &rendering;
  info.flags = flags;
  info.stageCount = stage_count;
  info.pStages = stages;
  info.pVertexInputState = &vertex_input;
  info.pInputAssemblyState = &input_assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &multisample;
  info.pDepthStencilState = &depth_stencil;
  info.pColorBlendState = &color_blend;
  info.pDynamicState = &dynamic;
  info.layout = layout;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (vk_.fn().vkCreateGraphicsPipelines(vk_.device(), cache, 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return pipeline;
}

TimestampPool::~TimestampPool() {
  if (pool_) {
    vk_.fn().vkDestroyQueryPool(vk_.device(), pool_, nullptr);
  }
}

bool TimestampPool::Create(uint32_t count) {
  if (pool_) {
    return true;
  }
  VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  info.queryCount = count;
  if (vk_.fn().vkCreateQueryPool(vk_.device(), &info, nullptr, &pool_) != VK_SUCCESS) {
    pool_ = VK_NULL_HANDLE;
    return false;
  }
  count_ = count;
  return true;
}

void TimestampPool::Reset() { vk_.fn().vkCmdResetQueryPool(vk_.command_buffer(), pool_, 0, count_); }

void TimestampPool::Write(uint32_t index) {
  vk_.fn().vkCmdWriteTimestamp(vk_.command_buffer(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, index);
}

bool TimestampPool::Read(uint32_t count, uint64_t* ticks) {
  return vk_.fn().vkGetQueryPoolResults(vk_.device(), pool_, 0, count, count * sizeof(uint64_t), ticks,
                                        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
         VK_SUCCESS;
}

bool CreateImage(VkContext& vk, const ImageDesc& desc, VkImage& image, VmaAllocation& memory) {
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = desc.kind == ImageKind::k3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
  info.flags = desc.kind == ImageKind::kCube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
  info.format = desc.format;
  info.extent = {desc.width, desc.height, desc.depth};
  info.mipLevels = desc.levels;
  info.arrayLayers = desc.kind == ImageKind::kCube ? 6 : desc.layers;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = ((desc.usage & usage::kSampled) ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
               ((desc.usage & usage::kRender) ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0) |
               ((desc.usage & usage::kDepthStencil) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0) |
               ((desc.usage & usage::kCopySrc) ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0) |
               ((desc.usage & usage::kCopyDst) ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0) |
               ((desc.usage & usage::kStorage) ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  return vk.CreateImage(info, image, memory);
}

void DestroyImage(VkContext& vk, VkImage image, VmaAllocation memory) {
  if (image) vmaDestroyImage(vk.allocator(), image, memory);
}

void DestroyImageLater(VkContext& vk, VkImage image, VmaAllocation memory) { vk.DestroyImageLater(image, memory); }

uint64_t MemorySize(VkContext& vk, VmaAllocation memory) {
  VmaAllocationInfo info{};
  vmaGetAllocationInfo(vk.allocator(), memory, &info);
  return info.size;
}

bool CreateView(VkContext& vk, VkImage image, const ViewDesc& desc, VkImageView& view) {
  static constexpr VkComponentSwizzle kSwizzles[6] = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                                                      VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
                                                      VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE};
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  info.image = image;
  info.viewType = desc.kind == ViewKind::k3D     ? VK_IMAGE_VIEW_TYPE_3D
                  : desc.kind == ViewKind::kCube ? VK_IMAGE_VIEW_TYPE_CUBE
                                                 : VK_IMAGE_VIEW_TYPE_2D;
  info.format = desc.format;
  info.components = {kSwizzles[desc.swizzle[0]], kSwizzles[desc.swizzle[1]], kSwizzles[desc.swizzle[2]],
                     kSwizzles[desc.swizzle[3]]};
  info.subresourceRange = {VkImageAspectFlags(desc.aspects), 0, desc.levels, 0,
                           desc.kind == ViewKind::kCube ? 6u : desc.layers};
  if (vk.fn().vkCreateImageView(vk.device(), &info, nullptr, &view) != VK_SUCCESS) {
    view = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

void DestroyView(VkContext& vk, VkImageView view) {
  if (view) vk.fn().vkDestroyImageView(vk.device(), view, nullptr);
}

void DestroyViewLater(VkContext& vk, VkImageView view) {
  if (view) vk.DestroyLater([&vk, view]() { vk.fn().vkDestroyImageView(vk.device(), view, nullptr); });
}

bool CreateSampler(VkContext& vk, const SamplerDesc& desc, VkSampler& sampler) {
  VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  info.magFilter = desc.mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  info.minFilter = desc.min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  info.mipmapMode = desc.mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  info.addressModeU = desc.address[0];
  info.addressModeV = desc.address[1];
  info.addressModeW = desc.address[2];
  info.minLod = desc.min_lod;
  info.maxLod = desc.max_lod;
  info.mipLodBias = desc.lod_bias;
  info.anisotropyEnable = desc.max_anisotropy > 1.0f;
  info.maxAnisotropy = desc.max_anisotropy;
  info.borderColor = desc.border;
  if (vk.fn().vkCreateSampler(vk.device(), &info, nullptr, &sampler) != VK_SUCCESS) {
    sampler = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

void DestroySampler(VkContext& vk, VkSampler sampler) {
  if (sampler) vk.fn().vkDestroySampler(vk.device(), sampler, nullptr);
}

uint32_t Bindings::WriteImage(uint32_t heap, uint32_t slot, VkImageView view) {
  VkDescriptorImageInfo image_info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = heap_sets_[heap];
  write.dstBinding = 0;
  write.dstArrayElement = slot;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  write.pImageInfo = &image_info;
  vk_.fn().vkUpdateDescriptorSets(vk_.device(), 1, &write, 0, nullptr);
  uint32_t word = 0;
  if (get_descriptor_) {
    VkDescriptorGetInfoEXT info{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    info.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    info.data.pSampledImage = &image_info;
    get_descriptor_(vk_.device(), &info, sizeof(word), &word);
  }
  return word;
}

uint32_t Bindings::WriteSampler(uint32_t slot, VkSampler sampler) {
  VkDescriptorImageInfo image_info{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = heap_sets_[3];
  write.dstBinding = 0;
  write.dstArrayElement = slot;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
  write.pImageInfo = &image_info;
  vk_.fn().vkUpdateDescriptorSets(vk_.device(), 1, &write, 0, nullptr);
  uint32_t word = 0;
  if (get_descriptor_) {
    VkDescriptorGetInfoEXT info{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    info.type = VK_DESCRIPTOR_TYPE_SAMPLER;
    info.data.pSampler = &sampler;
    get_descriptor_(vk_.device(), &info, sizeof(word), &word);
  }
  return word;
}

void Bindings::Destroy() {
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  if (!device) {
    return;
  }
  if (uniform_pool_) fn.vkDestroyDescriptorPool(device, uniform_pool_, nullptr);
  if (memexport_pool_) fn.vkDestroyDescriptorPool(device, memexport_pool_, nullptr);
  if (memexport_layout_) fn.vkDestroyDescriptorSetLayout(device, memexport_layout_, nullptr);
  if (heap_pool_) fn.vkDestroyDescriptorPool(device, heap_pool_, nullptr);
  if (pipeline_layout_) fn.vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
  if (uniform_layout_) fn.vkDestroyDescriptorSetLayout(device, uniform_layout_, nullptr);
  for (VkDescriptorSetLayout& layout : heap_layouts_) {
    if (layout) fn.vkDestroyDescriptorSetLayout(device, layout, nullptr);
    layout = VK_NULL_HANDLE;
  }
  uniform_pool_ = memexport_pool_ = heap_pool_ = VK_NULL_HANDLE;
  memexport_layout_ = uniform_layout_ = VK_NULL_HANDLE;
  pipeline_layout_ = VK_NULL_HANDLE;
  uniform_sets_.clear();
  last_uniform_set_ = {};
  memexport_free_sets_.clear();
}

bool Bindings::Create(const uint32_t heap_sizes[4], uint32_t constant_block_bytes, uint32_t shared_block_bytes) {
  constant_block_bytes_ = constant_block_bytes;
  shared_block_bytes_ = shared_block_bytes;
#if defined(__SWITCH__)
  // NVK's descriptor words (4 bytes, image index | sampler index): other drivers' descriptors are larger and their
  // shaders do not sample by handle.
  if (vk_.vulkan_device()->extensions().ext_EXT_descriptor_buffer) {
    get_descriptor_ = reinterpret_cast<PFN_vkGetDescriptorEXT>(
        vk_.vulkan_device()->vulkan_instance()->functions().vkGetDeviceProcAddr(vk_.device(), "vkGetDescriptorEXT"));
  }
#endif
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  // Sets 0-3: bindless heaps (Texture2D, Texture3D, TextureCube, samplers), partially bound and
  // updated after bind (textures appear while a frame is recording).
  const VkDescriptorType heap_types[4] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER};
  for (uint32_t i = 0; i < 4; ++i) {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = heap_types[i];
    binding.descriptorCount = heap_sizes[i];
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorBindingFlags flags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flags_info.bindingCount = 1;
    flags_info.pBindingFlags = &flags;
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.pNext = &flags_info;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;
    if (fn.vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &heap_layouts_[i]) != VK_SUCCESS) {
      return false;
    }
  }
  // Set 4: the vertex, pixel and shared constant blocks as dynamic uniform buffers.
  {
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 3;
    layout_info.pBindings = bindings;
    if (fn.vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &uniform_layout_) != VK_SUCCESS) {
      return false;
    }
  }
  // Set 5: the guest memory window of memory export (one storage buffer, per draw).
  {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;
    if (fn.vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &memexport_layout_) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1024;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &size;
    if (fn.vkCreateDescriptorPool(device, &pool_info, nullptr, &memexport_pool_) != VK_SUCCESS) {
      return false;
    }
  }
  {
    const VkDescriptorSetLayout layouts[6] = {heap_layouts_[0], heap_layouts_[1], heap_layouts_[2],
                                              heap_layouts_[3], uniform_layout_,  memexport_layout_};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 6;
    layout_info.pSetLayouts = layouts;
    if (fn.vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout_) != VK_SUCCESS) {
      return false;
    }
  }
  {
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, heap_sizes[0] + heap_sizes[1] + heap_sizes[2]},
                                     {VK_DESCRIPTOR_TYPE_SAMPLER, heap_sizes[3]}};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pool_info.maxSets = 4;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = sizes;
    if (fn.vkCreateDescriptorPool(device, &pool_info, nullptr, &heap_pool_) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorSetAllocateInfo allocate_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate_info.descriptorPool = heap_pool_;
    allocate_info.descriptorSetCount = 4;
    allocate_info.pSetLayouts = heap_layouts_;
    if (fn.vkAllocateDescriptorSets(device, &allocate_info, heap_sets_) != VK_SUCCESS) {
      return false;
    }
  }
  {
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 3 * 2048};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 2048;  // a set per stream block and arena block pair
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &size;
    if (fn.vkCreateDescriptorPool(device, &pool_info, nullptr, &uniform_pool_) != VK_SUCCESS) {
      return false;
    }
  }
  return true;
}

bool Bindings::BindUniforms(VkBuffer constants, uint32_t vertex_offset, uint32_t pixel_offset, VkBuffer shared,
                            uint32_t shared_offset) {
  const auto& fn = vk_.fn();
  if (!last_uniform_set_.set || last_uniform_set_.constants != constants || last_uniform_set_.shared != shared) {
    const uint64_t key = HandleBits(constants) * 0x9E3779B97F4A7C15ull ^ HandleBits(shared);
    auto it = uniform_sets_.find(key);
    if (it == uniform_sets_.end() || it->second.constants != constants || it->second.shared != shared) {
      VkDescriptorSetAllocateInfo allocate_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      allocate_info.descriptorPool = uniform_pool_;
      allocate_info.descriptorSetCount = 1;
      allocate_info.pSetLayouts = &uniform_layout_;
      VkDescriptorSet set = VK_NULL_HANDLE;
      if (fn.vkAllocateDescriptorSets(vk_.device(), &allocate_info, &set) != VK_SUCCESS) {
        return false;
      }
      const VkDescriptorBufferInfo buffer_infos[3] = {{constants, 0, constant_block_bytes_},
                                                      {constants, 0, constant_block_bytes_},
                                                      {shared, 0, shared_block_bytes_}};
      VkWriteDescriptorSet writes[3]{};
      for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        writes[i].pBufferInfo = &buffer_infos[i];
      }
      fn.vkUpdateDescriptorSets(vk_.device(), 3, writes, 0, nullptr);
      it = uniform_sets_.insert_or_assign(key, UniformSet{constants, shared, set}).first;
    }
    last_uniform_set_ = it->second;
  }
  const VkDescriptorSet uniform_set = last_uniform_set_.set;
  const bool heaps_bound = bound_submission_ == vk_.submitted_frames();
  const uint32_t offsets[3] = {vertex_offset, pixel_offset, shared_offset};
  // The heaps (sets 0-3) stay bound; the constants (set 4) move when a block was uploaded.
  if (heaps_bound && bound_uniform_set_ == uniform_set && std::memcmp(bound_offsets_, offsets, sizeof(offsets)) == 0) {
    return true;
  }
  const VkDescriptorSet sets[5] = {heap_sets_[0], heap_sets_[1], heap_sets_[2], heap_sets_[3], uniform_set};
  const uint32_t first_set = heaps_bound ? 4 : 0;
  fn.vkCmdBindDescriptorSets(vk_.command_buffer(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, first_set,
                             5 - first_set, sets + first_set, 3, offsets);
  bound_submission_ = vk_.submitted_frames();
  bound_uniform_set_ = uniform_set;
  std::memcpy(bound_offsets_, offsets, sizeof(offsets));
  return true;
}

bool Bindings::BindMemExport(VkBuffer buffer, uint64_t offset, uint64_t size) {
  const auto& fn = vk_.fn();
  const VkDevice device = vk_.device();
  // A set no draw in flight uses (returned to the list once the GPU is done with its frame).
  VkDescriptorSet set = VK_NULL_HANDLE;
  if (!memexport_free_sets_.empty()) {
    set = memexport_free_sets_.back();
    memexport_free_sets_.pop_back();
  } else {
    VkDescriptorSetAllocateInfo allocate_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate_info.descriptorPool = memexport_pool_;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &memexport_layout_;
    if (fn.vkAllocateDescriptorSets(device, &allocate_info, &set) != VK_SUCCESS) {
      return false;
    }
  }
  vk_.DestroyLater([this, set]() { memexport_free_sets_.push_back(set); });
  VkDescriptorBufferInfo buffer_info{buffer, offset, std::max<VkDeviceSize>(size, 256)};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = set;
  write.dstBinding = 0;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = &buffer_info;
  fn.vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
  fn.vkCmdBindDescriptorSets(vk_.command_buffer(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 5, 1, &set, 0,
                             nullptr);
  return true;
}

void Commands::FullBarrier() {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Commands::PrepareImageForUpload(VkImage image, uint32_t levels, uint32_t layers, bool keep_content) {
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout = keep_content ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
  barrier.srcAccessMask = keep_content ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT : 0;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(),
                                keep_content ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void Commands::CopyBufferToImage(VkBuffer buffer, VkImage image, const BufferImageLevel* levels, uint32_t count) {
  VkBufferImageCopy regions[rex::graphics::xenos::kTextureMaxMips]{};
  for (uint32_t i = 0; i < count; ++i) {
    const BufferImageLevel& l = levels[i];
    regions[i].bufferOffset = l.buffer_offset;
    regions[i].bufferRowLength = l.row_texels;
    regions[i].bufferImageHeight = l.rows;
    regions[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l.level, 0, l.layers};
    regions[i].imageExtent = {l.width, l.height, l.depth};
  }
  vk_.fn().vkCmdCopyBufferToImage(vk_.command_buffer(), buffer, image, VK_IMAGE_LAYOUT_GENERAL, count, regions);
}

void Commands::InitializeCleared(VkImage image, uint32_t levels, uint32_t layers, const float rgba[4]) {
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  const auto& fn = vk_.fn();
  const VkCommandBuffer cmd = vk_.command_buffer();
  fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                          nullptr, 1, &barrier);
  VkClearColorValue color;
  std::memcpy(color.float32, rgba, sizeof(color.float32));
  fn.vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &barrier.subresourceRange);
}

void Commands::BarrierBeforeCopies() {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Commands::BarrierCopiesToShaders() {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Commands::CopyImageToLayer(VkImage src, uint32_t src_y, VkImage dst, uint32_t dst_level, uint32_t dst_layer,
                                uint32_t width, uint32_t height) {
  VkImageCopy region{};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.srcOffset = {0, int32_t(src_y), 0};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_level, dst_layer, 1};
  region.extent = {width, height, 1};
  vk_.fn().vkCmdCopyImage(vk_.command_buffer(), src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                          &region);
}

void Commands::InitializeImage(VkImage image, Aspects aspects) {
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {VkImageAspectFlags(aspects), 0, 1, 0, 1};
  barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void Commands::PassBarrier(bool narrow, bool shader_stores) {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  VkPipelineStageFlags src_stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  if (narrow) {
    // Render target output and the copy engine always (the wait for idle covers both); shader stores only when
    // there were some. The reads: sampling, attachments, copies, vertex and index fetch.
    src_stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if (shader_stores) {
      src_stages |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      barrier.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                            VK_ACCESS_INDEX_READ_BIT;
  }
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), src_stages, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                &barrier, 0, nullptr, 0, nullptr);
}

void Commands::CopyImage(VkImage src, VkImage dst, Aspects aspects, int32_t src_x, int32_t src_y, int32_t dst_x,
                         int32_t dst_y, uint32_t width, uint32_t height) {
  VkImageCopy region{};
  region.srcSubresource = {VkImageAspectFlags(aspects), 0, 0, 1};
  region.dstSubresource = region.srcSubresource;
  region.srcOffset = {src_x, src_y, 0};
  region.dstOffset = {dst_x, dst_y, 0};
  region.extent = {width, height, 1};
  vk_.fn().vkCmdCopyImage(vk_.command_buffer(), src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                          &region);
}

void Commands::BlitImage(VkImage src, VkImage dst, Aspects aspects, const int32_t src_rect[4],
                         const int32_t dst_rect[4], bool linear) {
  VkImageBlit blit{};
  blit.srcSubresource = {VkImageAspectFlags(aspects), 0, 0, 1};
  blit.dstSubresource = blit.srcSubresource;
  blit.srcOffsets[0] = {src_rect[0], src_rect[1], 0};
  blit.srcOffsets[1] = {src_rect[2], src_rect[3], 1};
  blit.dstOffsets[0] = {dst_rect[0], dst_rect[1], 0};
  blit.dstOffsets[1] = {dst_rect[2], dst_rect[3], 1};
  vk_.fn().vkCmdBlitImage(vk_.command_buffer(), src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                          linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
}

void Commands::CopyImageToBuffer(VkImage image, Aspects aspect, int32_t x, int32_t y, uint32_t width,
                                 uint32_t height, VkBuffer buffer, uint64_t offset) {
  VkBufferImageCopy region{};
  region.bufferOffset = offset;
  region.imageSubresource = {VkImageAspectFlags(aspect), 0, 0, 1};
  region.imageOffset = {x, y, 0};
  region.imageExtent = {width, height, 1};
  vk_.fn().vkCmdCopyImageToBuffer(vk_.command_buffer(), image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &region);
}

void Commands::BeginRendering(const VkImageView color[4], VkImageView depth_stencil, uint32_t width,
                              uint32_t height) {
  VkRenderingAttachmentInfo color_attachments[4]{};
  uint32_t color_count = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    color_attachments[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    if (color[i]) {
      color_attachments[i].imageView = color[i];
      color_attachments[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      color_attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      color_attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      color_count = i + 1;
    }
  }
  VkRenderingAttachmentInfo depth_attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  if (depth_stencil) {
    depth_attachment.imageView = depth_stencil;
    depth_attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  }
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.renderArea = {{0, 0}, {width, height}};
  rendering.layerCount = 1;
  rendering.colorAttachmentCount = color_count;
  rendering.pColorAttachments = color_attachments;
  rendering.pDepthAttachment = depth_stencil ? &depth_attachment : nullptr;
  rendering.pStencilAttachment = depth_stencil ? &depth_attachment : nullptr;
  vk_.fn().vkCmdBeginRendering(vk_.command_buffer(), &rendering);
}

void Commands::EndRendering() { vk_.fn().vkCmdEndRendering(vk_.command_buffer()); }

void Commands::ClearColorAttachment(uint32_t index, const VkClearValue& value, const VkClearRect& rect) {
  VkClearAttachment attachment{};
  attachment.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  attachment.colorAttachment = index;
  attachment.clearValue = value;
  vk_.fn().vkCmdClearAttachments(vk_.command_buffer(), 1, &attachment, 1, &rect);
}

void Commands::ClearDepthStencilAttachment(const VkClearValue& value, const VkClearRect& rect, Aspects aspects) {
  VkClearAttachment attachment{};
  attachment.aspectMask = aspects;  // the bits match VkImageAspectFlags
  attachment.clearValue = value;
  vk_.fn().vkCmdClearAttachments(vk_.command_buffer(), 1, &attachment, 1, &rect);
}

void Commands::BarrierBetweenCopies() {
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vk_.fn().vkCmdPipelineBarrier(vk_.command_buffer(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void Commands::SetViewport(const VkViewport& viewport) {
  vk_.fn().vkCmdSetViewport(vk_.command_buffer(), 0, 1, &viewport);
}

void Commands::SetScissor(const VkRect2D& scissor) { vk_.fn().vkCmdSetScissor(vk_.command_buffer(), 0, 1, &scissor); }

void Commands::SetBlendConstants(const float rgba[4]) { vk_.fn().vkCmdSetBlendConstants(vk_.command_buffer(), rgba); }

void Commands::SetDepthBias(float constant, float slope) {
  vk_.fn().vkCmdSetDepthBias(vk_.command_buffer(), constant, 0.0f, slope);
}

void Commands::SetStencil(const uint32_t s[6]) {
  const auto& fn = vk_.fn();
  const VkCommandBuffer cmd = vk_.command_buffer();
  fn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, s[0]);
  fn.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, s[1]);
  fn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, s[2]);
  fn.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, s[3]);
  fn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, s[4]);
  fn.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, s[5]);
}

void Commands::BindVertexBuffers(uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets) {
  vk_.fn().vkCmdBindVertexBuffers(vk_.command_buffer(), 0, count, buffers, offsets);
}

void Commands::DrawIndexed(VkBuffer index_buffer, uint64_t index_offset, bool index_32bit, uint32_t index_count,
                           int32_t vertex_offset) {
  const auto& fn = vk_.fn();
  const VkCommandBuffer cmd = vk_.command_buffer();
  fn.vkCmdBindIndexBuffer(cmd, index_buffer, index_offset, index_32bit ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
  fn.vkCmdDrawIndexed(cmd, index_count, 1, 0, vertex_offset, 0);
}

void Commands::Draw(uint32_t vertex_count, uint32_t first_vertex) {
  vk_.fn().vkCmdDraw(vk_.command_buffer(), vertex_count, 1, first_vertex, 0);
}

void Commands::BindGraphicsPipeline(VkPipeline pipeline) {
  vk_.fn().vkCmdBindPipeline(vk_.command_buffer(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
}

}  // namespace mw12::render::gpu::vk
