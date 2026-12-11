// MW12 renderer: the GPU seam (docs/d1-gpu-seam.md). What the renderer asks of the GPU, independent of the API under
// it: Vulkan (gpu::vk: the PC's driver, NVK on the console) or deko3d (gpu::dk, docs/d2-deko3d-backend.md). The
// renderer names gpu::Commands and friends; which backend they are is chosen at build time: MW12_DEKO3D (console).
#pragma once

#include "gpu_types.h"

#if defined(MW12_DEKO3D)
#include "gpu_deko3d.h"
#else
#include "gpu_vulkan.h"
#endif

namespace mw12::render::gpu {

#if defined(MW12_DEKO3D)
namespace backend = dk;
using Context = DkContext;
using ImageHandle = dk::Image*;
using Memory = void*;
using ViewHandle = dk::View*;
using SamplerHandle = dk::Sampler*;
using BufferHandle = DkGpuAddr;  // a block's GPU address (Upload::buffer)
using PipelineHandle = const dk::Pipeline*;
#else
namespace backend = vk;
using Context = VkContext;
using ImageHandle = VkImage;
using Memory = VmaAllocation;
using ViewHandle = VkImageView;
using SamplerHandle = VkSampler;
using BufferHandle = VkBuffer;
using PipelineHandle = VkPipeline;
#endif
using backend::CreateImage;
using backend::CreateSampler;
using backend::CreateView;
using backend::DestroyImage;
using backend::DestroyImageLater;
using backend::DestroySampler;
using backend::DestroyView;
using backend::DestroyViewLater;
using backend::MemorySize;
using TimestampPool = backend::TimestampPool;
using Device = backend::Device;
using Bindings = backend::Bindings;
using Commands = backend::Commands;

}  // namespace mw12::render::gpu
