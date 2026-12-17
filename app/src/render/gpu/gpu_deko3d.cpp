// MW12 renderer: the GPU seam's deko3d implementation (gpu_deko3d.h).
#if defined(__SWITCH__)

#include "gpu_deko3d.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "../regs.h"
#include "../flight.h"

#include <rex/cvar.h>

REXCVAR_DECLARE(int32_t, mw12_dk_compression);
REXCVAR_DECLARE(int32_t, mw12_dk_image_heap_mb);
REXCVAR_DEFINE_BOOL(mw12_dk_uniform_deltas, false, "MW12",
                   "Only record the changed range of graphics uniform buffer bindings");
REXCVAR_DEFINE_BOOL(mw12_dk_baked_pipeline, false, "MW12",
                   "Capture fixed deko3d pipeline state once on first enabled bind");

namespace mw12::render::gpu::dk {

namespace {

uint32_t AlignUp(uint32_t value, uint32_t align) { return (value + align - 1) & ~(align - 1); }

}  // namespace

// Sampled images (the texture cache's) share large memory blocks: one block each made ~1100 blocks while driving
// through town, and dkMemBlockCreate then failed (DkResult_Fail from the kernel's mapping, with 2 GB of heap free)
// and deko3d aborted the process (2026-11-04). First fit over each heap's free ranges, neighbours merged when freed.
struct ImageHeap {
  DkMemBlock block = nullptr;
  uint32_t size = 0, used = 0;
  std::map<uint32_t, uint32_t> free;  // offset -> size
};

namespace {

std::mutex g_heap_mutex;
std::vector<std::unique_ptr<ImageHeap>> g_heaps;

bool HeapAllocate(DkContext& dk, uint32_t size, uint32_t alignment, uint32_t heap_bytes, ImageHeap*& heap,
                  uint32_t& offset) {
  std::lock_guard<std::mutex> lock(g_heap_mutex);
  for (int pass = 0; pass < 2; ++pass) {
    for (auto& candidate : g_heaps) {
      for (auto it = candidate->free.begin(); it != candidate->free.end(); ++it) {
        const uint32_t start = AlignUp(it->first, alignment);
        if (start - it->first + size > it->second) {
          continue;
        }
        const uint32_t range_start = it->first, range_size = it->second;
        candidate->free.erase(it);
        if (start > range_start) {
          candidate->free[range_start] = start - range_start;
        }
        if (start + size < range_start + range_size) {
          candidate->free[start + size] = range_start + range_size - (start + size);
        }
        candidate->used += size;
        heap = candidate.get();
        offset = start;
        return true;
      }
    }
    if (pass == 0) {
      auto fresh = std::make_unique<ImageHeap>();
      fresh->block = dk.CreateMemBlock(heap_bytes, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
      if (!fresh->block) {
        return false;
      }
      fresh->size = heap_bytes;
      fresh->free[0] = heap_bytes;
      g_heaps.push_back(std::move(fresh));
    }
  }
  return false;
}

void HeapFree(DkContext& dk, ImageHeap* heap, uint32_t offset, uint32_t size) {
  std::lock_guard<std::mutex> lock(g_heap_mutex);
  auto next = heap->free.lower_bound(offset);
  if (next != heap->free.end() && next->first == offset + size) {
    size += next->second;
    next = heap->free.erase(next);
  }
  if (next != heap->free.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == offset) {
      offset = prev->first;
      size += prev->second;
      heap->free.erase(prev);
    }
  }
  heap->free[offset] = size;
  heap->used -= std::min(heap->used, size);
  // An empty heap goes back, unless it is the only empty one (kept for the next loads).
  if (!heap->used) {
    size_t empty = 0;
    for (const auto& h : g_heaps) empty += h->used == 0;
    if (empty > 1) {
      dk.DestroyMemBlock(heap->block);
      g_heaps.erase(std::find_if(g_heaps.begin(), g_heaps.end(), [&](const auto& h) { return h.get() == heap; }));
    }
  }
}

void ReleaseImageMemory(DkContext& dk, Image* image) {
  if (image->heap) {
    HeapFree(dk, image->heap, image->offset, image->bytes);
  } else {
    dk.DestroyMemBlock(image->block);
  }
}

// The seam's enumerations hold Vulkan's values; deko3d's compare and stencil operations are those plus one.
DkCompareOp CompareOp(uint32_t vk) { return DkCompareOp(vk + 1); }
DkStencilOp StencilOp(uint32_t vk) { return DkStencilOp(vk + 1); }

DkPrimitive Primitive(uint32_t vk_topology) {
  switch (vk_topology) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return DkPrimitive_Points;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return DkPrimitive_Lines;
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return DkPrimitive_LineStrip;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return DkPrimitive_TriangleStrip;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return DkPrimitive_TriangleFan;
    default: return DkPrimitive_Triangles;
  }
}

// Xenos blend factors (RB_BLENDCONTROL), as BlendFactor in gpu_vulkan.cpp.
DkBlendFactor BlendFactor(uint32_t xenos_factor) {
  switch (xenos_factor) {
    case 0: return DkBlendFactor_Zero;
    case 1: return DkBlendFactor_One;
    case 4: return DkBlendFactor_SrcColor;
    case 5: return DkBlendFactor_InvSrcColor;
    case 6: return DkBlendFactor_SrcAlpha;
    case 7: return DkBlendFactor_InvSrcAlpha;
    case 8: return DkBlendFactor_DstColor;
    case 9: return DkBlendFactor_InvDstColor;
    case 10: return DkBlendFactor_DstAlpha;
    case 11: return DkBlendFactor_InvDstAlpha;
    case 12: return DkBlendFactor_ConstColor;
    case 13: return DkBlendFactor_InvConstColor;
    case 14: return DkBlendFactor_ConstAlpha;
    case 15: return DkBlendFactor_InvConstAlpha;
    case 16: return DkBlendFactor_SrcAlphaSaturate;
    default: return DkBlendFactor_One;
  }
}

DkBlendOp BlendOp(uint32_t xenos_op) {
  switch (xenos_op) {
    case 1: return DkBlendOp_Sub;
    case 2: return DkBlendOp_Min;
    case 3: return DkBlendOp_Max;
    case 4: return DkBlendOp_RevSub;
    default: return DkBlendOp_Add;
  }
}

// The vertex attribute formats the renderer makes (VertexFormat in renderer.cpp).
bool AttributeFormat(VkFormat format, DkVtxAttribSize& size, DkVtxAttribType& type) {
  switch (format) {
    case VK_FORMAT_R32_SFLOAT: size = DkVtxAttribSize_1x32; type = DkVtxAttribType_Float; return true;
    case VK_FORMAT_R32G32_SFLOAT: size = DkVtxAttribSize_2x32; type = DkVtxAttribType_Float; return true;
    case VK_FORMAT_R32G32B32_SFLOAT: size = DkVtxAttribSize_3x32; type = DkVtxAttribType_Float; return true;
    case VK_FORMAT_R32G32B32A32_SFLOAT: size = DkVtxAttribSize_4x32; type = DkVtxAttribType_Float; return true;
    case VK_FORMAT_R8G8B8A8_UNORM: size = DkVtxAttribSize_4x8; type = DkVtxAttribType_Unorm; return true;
    case VK_FORMAT_R8G8B8A8_SNORM: size = DkVtxAttribSize_4x8; type = DkVtxAttribType_Snorm; return true;
    case VK_FORMAT_R8G8B8A8_USCALED: size = DkVtxAttribSize_4x8; type = DkVtxAttribType_Uscaled; return true;
    case VK_FORMAT_R8G8B8A8_SSCALED: size = DkVtxAttribSize_4x8; type = DkVtxAttribType_Sscaled; return true;
    case VK_FORMAT_R16G16_UNORM: size = DkVtxAttribSize_2x16; type = DkVtxAttribType_Unorm; return true;
    case VK_FORMAT_R16G16_SNORM: size = DkVtxAttribSize_2x16; type = DkVtxAttribType_Snorm; return true;
    case VK_FORMAT_R16G16_USCALED: size = DkVtxAttribSize_2x16; type = DkVtxAttribType_Uscaled; return true;
    case VK_FORMAT_R16G16_SSCALED: size = DkVtxAttribSize_2x16; type = DkVtxAttribType_Sscaled; return true;
    case VK_FORMAT_R16G16_SFLOAT: size = DkVtxAttribSize_2x16; type = DkVtxAttribType_Float; return true;
    case VK_FORMAT_R16G16B16A16_UNORM: size = DkVtxAttribSize_4x16; type = DkVtxAttribType_Unorm; return true;
    case VK_FORMAT_R16G16B16A16_SNORM: size = DkVtxAttribSize_4x16; type = DkVtxAttribType_Snorm; return true;
    case VK_FORMAT_R16G16B16A16_USCALED: size = DkVtxAttribSize_4x16; type = DkVtxAttribType_Uscaled; return true;
    case VK_FORMAT_R16G16B16A16_SSCALED: size = DkVtxAttribSize_4x16; type = DkVtxAttribType_Sscaled; return true;
    case VK_FORMAT_R16G16B16A16_SFLOAT: size = DkVtxAttribSize_4x16; type = DkVtxAttribType_Float; return true;
    default: return false;
  }
}

// Block width (texels) and bytes per block of the formats images are made in.
void BlockOf(DkImageFormat format, uint32_t& block, uint32_t& bytes) {
  block = 1;
  switch (format) {
    case DkImageFormat_R8_Unorm:
    case DkImageFormat_R8_Snorm:
    case DkImageFormat_S8: bytes = 1; break;
    case DkImageFormat_RG8_Unorm:
    case DkImageFormat_RG8_Snorm:
    case DkImageFormat_R16_Unorm:
    case DkImageFormat_R16_Snorm:
    case DkImageFormat_R16_Float:
    case DkImageFormat_RGB565_Unorm: bytes = 2; break;
    case DkImageFormat_RGBA16_Unorm:
    case DkImageFormat_RGBA16_Snorm:
    case DkImageFormat_RGBA16_Float:
    case DkImageFormat_RG32_Float:
    case DkImageFormat_ZF32_X24S8: bytes = 8; break;
    case DkImageFormat_RGBA32_Float: bytes = 16; break;
    case DkImageFormat_RGBA_BC1:
    case DkImageFormat_R_BC4_Unorm:
    case DkImageFormat_R_BC4_Snorm: block = 4; bytes = 8; break;
    case DkImageFormat_RGBA_BC2:
    case DkImageFormat_RGBA_BC3:
    case DkImageFormat_RG_BC5_Unorm:
    case DkImageFormat_RG_BC5_Snorm: block = 4; bytes = 16; break;
    default: bytes = 4; break;  // RGBA8, RG16, R32, RGB10A2, Z24S8
  }
}

// A view of level 0 / layer 0 (or the given ones) of an image, depth or stencil for a depth-stencil image.
DkImageView ViewOf(const Image* image, Aspects aspect = kColor, uint32_t level = 0, uint32_t layer = 0) {
  DkImageView view;
  dkImageViewDefaults(&view, &image->image);
  view.mipLevelOffset = uint8_t(level);
  view.mipLevelCount = 1;
  view.layerOffset = uint16_t(layer);
  view.layerCount = 1;
  if (aspect == kStencil) {
    view.dsSource = DkDsSource_Stencil;
  }
  return view;
}

}  // namespace

DkImageFormat ImageFormat(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM: return DkImageFormat_RGBA8_Unorm;
    case VK_FORMAT_R8G8B8A8_SNORM: return DkImageFormat_RGBA8_Snorm;
    case VK_FORMAT_R8_UNORM: return DkImageFormat_R8_Unorm;
    case VK_FORMAT_R8_SNORM: return DkImageFormat_R8_Snorm;
    case VK_FORMAT_R8G8_UNORM: return DkImageFormat_RG8_Unorm;
    case VK_FORMAT_R8G8_SNORM: return DkImageFormat_RG8_Snorm;
    case VK_FORMAT_R16_UNORM: return DkImageFormat_R16_Unorm;
    case VK_FORMAT_R16_SNORM: return DkImageFormat_R16_Snorm;
    case VK_FORMAT_R16_SFLOAT: return DkImageFormat_R16_Float;
    case VK_FORMAT_R16G16_UNORM: return DkImageFormat_RG16_Unorm;
    case VK_FORMAT_R16G16_SNORM: return DkImageFormat_RG16_Snorm;
    case VK_FORMAT_R16G16_SFLOAT: return DkImageFormat_RG16_Float;
    case VK_FORMAT_R16G16B16A16_UNORM: return DkImageFormat_RGBA16_Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM: return DkImageFormat_RGBA16_Snorm;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return DkImageFormat_RGBA16_Float;
    case VK_FORMAT_R32_SFLOAT: return DkImageFormat_R32_Float;
    case VK_FORMAT_R32G32_SFLOAT: return DkImageFormat_RG32_Float;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return DkImageFormat_RGBA32_Float;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return DkImageFormat_RGB10A2_Unorm;
    // Vulkan's B5G6R5_UNORM_PACK16 has red in the top bits; deko3d's RGB565 to be checked against a texture (D2d).
    case VK_FORMAT_B5G6R5_UNORM_PACK16: return DkImageFormat_RGB565_Unorm;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return DkImageFormat_RGBA_BC1;
    case VK_FORMAT_BC2_UNORM_BLOCK: return DkImageFormat_RGBA_BC2;
    case VK_FORMAT_BC3_UNORM_BLOCK: return DkImageFormat_RGBA_BC3;
    case VK_FORMAT_BC4_UNORM_BLOCK: return DkImageFormat_R_BC4_Unorm;
    case VK_FORMAT_BC4_SNORM_BLOCK: return DkImageFormat_R_BC4_Snorm;
    case VK_FORMAT_BC5_UNORM_BLOCK: return DkImageFormat_RG_BC5_Unorm;
    case VK_FORMAT_BC5_SNORM_BLOCK: return DkImageFormat_RG_BC5_Snorm;
    case VK_FORMAT_D24_UNORM_S8_UINT: return DkImageFormat_Z24S8;
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return DkImageFormat_ZF32_X24S8;
    case VK_FORMAT_S8_UINT: return DkImageFormat_S8;
    default: return DkImageFormat_None;
  }
}

bool CreateImage(DkContext& dk, const ImageDesc& desc, Image*& image, void*& memory) {
  memory = nullptr;
  image = nullptr;
  const DkImageFormat format = ImageFormat(desc.format);
  if (format == DkImageFormat_None) {
    return false;
  }
  DkImageLayoutMaker maker;
  dkImageLayoutMakerDefaults(&maker, dk.device());
  maker.format = format;
  maker.dimensions[0] = desc.width;
  maker.dimensions[1] = desc.height;
  maker.mipLevels = desc.levels;
  switch (desc.kind) {
    case ImageKind::k3D:
      maker.type = DkImageType_3D;
      maker.dimensions[2] = desc.depth;
      break;
    case ImageKind::kCube:
      maker.type = DkImageType_Cubemap;
      break;
    default:
      maker.type = desc.layers > 1 ? DkImageType_2DArray : DkImageType_2D;
      maker.dimensions[2] = desc.layers > 1 ? desc.layers : 0;
      break;
  }
  maker.flags = DkImageFlags_Usage2DEngine;  // copies and blits
  if (desc.usage & (usage::kRender | usage::kDepthStencil)) {
    maker.flags |= DkImageFlags_UsageRender;
    const int32_t compression = REXCVAR_GET(mw12_dk_compression);
    if ((compression >= 1 && (desc.usage & usage::kRender)) ||
        (compression >= 2 && (desc.usage & usage::kDepthStencil))) {
      maker.flags |= DkImageFlags_HwCompression;
    }
  }
  if (desc.usage & usage::kStorage) {
    maker.flags |= DkImageFlags_UsageLoadStore;
  }
  // The tile height chosen here, not by deko3d 0.5.0: its own choice overran some images, whose uploads then landed
  // where sampling did not look (images 6-8 rows high per banjo-nx; here also UI textures: the loading screen's logo
  // and the Origin dialog's buttons came out in 16-texel stripes of garbage). The smallest power of two of GOBs (8
  // rows of blocks) that covers the image, at most 16.
  {
    uint32_t block = 1, bytes = 4;
    BlockOf(format, block, bytes);
    const uint32_t block_rows = (desc.height + block - 1) / block;
    const uint32_t gobs = (block_rows + 7) / 8;
    uint32_t tile = 0;
    while ((1u << tile) < gobs && tile < uint32_t(DkTileSize_SixteenGobs)) {
      ++tile;
    }
    maker.flags |= DkImageFlags_CustomTileSize;
    maker.tileSize = DkTileSize(tile);
  }
  auto object = std::make_unique<Image>();
  dkImageLayoutInitialize(&object->layout, &maker);
  const uint32_t alignment = std::max<uint32_t>(dkImageLayoutGetAlignment(&object->layout), DK_MEMBLOCK_ALIGNMENT);
  const uint32_t size = AlignUp(uint32_t(dkImageLayoutGetSize(&object->layout)), alignment);
  object->bytes = size;
  const uint32_t heap_bytes = uint32_t(std::max(REXCVAR_GET(mw12_dk_image_heap_mb), 0)) << 20;
  if (heap_bytes && !(desc.usage & (usage::kRender | usage::kDepthStencil | usage::kStorage)) &&
      size <= heap_bytes / 4 && HeapAllocate(dk, size, alignment, heap_bytes, object->heap, object->offset)) {
    dkImageInitialize(&object->image, &object->layout, object->heap->block, object->offset);
  } else {
    object->heap = nullptr;
    object->block = dk.CreateMemBlock(size, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
    if (!object->block) {
      return false;
    }
    dkImageInitialize(&object->image, &object->layout, object->block, 0);
  }
  object->format = format;
  object->width = desc.width;
  object->height = desc.height;
  object->depth = desc.kind == ImageKind::k3D ? desc.depth : 1;
  object->levels = desc.levels;
  object->layers = desc.kind == ImageKind::kCube ? 6 : desc.layers;
  object->depth_stencil = format == DkImageFormat_Z24S8 || format == DkImageFormat_ZF32_X24S8;
  memory = object.get();  // for MemorySize (Image::bytes)
  image = object.release();
  return true;
}

void DestroyImage(DkContext& dk, Image* image, void*) {
  if (image) {
    ReleaseImageMemory(dk, image);
    delete image;
  }
}

void DestroyImageLater(DkContext& dk, Image* image, void*) {
  if (image) {
    dk.DestroyLater([&dk, image]() {
      ReleaseImageMemory(dk, image);
      delete image;
    });
  }
}

// The texture cache's image pool is bounded by these sizes: 0 let it grow until deko3d ran out of memory and aborted
// (2-3 minutes into free roam on the console, 2026-11-03).
uint64_t MemorySize(DkContext&, void* memory) {
  return memory ? static_cast<const Image*>(memory)->bytes : 0;
}

bool CreateView(DkContext& dk, Image* image, const ViewDesc& desc, View*& view) {
  static constexpr DkImageSwizzle kSwizzles[6] = {DkImageSwizzle_Red,  DkImageSwizzle_Green, DkImageSwizzle_Blue,
                                                  DkImageSwizzle_Alpha, DkImageSwizzle_Zero, DkImageSwizzle_One};
  view = nullptr;
  if (!image) {
    return false;
  }
  auto object = std::make_unique<View>();
  object->image = image;
  DkImageView& v = object->view;
  dkImageViewDefaults(&v, &image->image);
  const DkImageFormat format = ImageFormat(desc.format);
  if (format != DkImageFormat_None && format != image->format) {
    v.format = format;
  }
  v.type = desc.kind == ViewKind::k3D     ? DkImageType_3D
           : desc.kind == ViewKind::kCube ? DkImageType_Cubemap
                                          : DkImageType_2D;
  v.mipLevelOffset = 0;
  v.mipLevelCount = uint8_t(desc.levels);
  if (desc.aspects == kStencil) {
    v.dsSource = DkDsSource_Stencil;
  }
  // banjo-nx: deko3d samples depth as (D, D, D, 1); Direct3D's depth textures read (D, 0, 0, 1), which the
  // swizzle gives (the shaders read .r).
  for (uint32_t c = 0; c < 4; ++c) {
    v.swizzle[c] = kSwizzles[desc.swizzle[c] < 6 ? desc.swizzle[c] : 5];
  }
  view = object.release();
  return true;
}

void DestroyView(DkContext&, View* view) { delete view; }

void DestroyViewLater(DkContext& dk, View* view) {
  if (view) dk.DestroyLater([view]() { delete view; });
}

bool CreateSampler(DkContext&, const SamplerDesc& desc, Sampler*& sampler) {
  const auto wrap = [](VkSamplerAddressMode mode) {
    switch (mode) {
      case VK_SAMPLER_ADDRESS_MODE_REPEAT: return DkWrapMode_Repeat;
      case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: return DkWrapMode_MirroredRepeat;
      case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return DkWrapMode_MirrorClampToEdge;
      case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: return DkWrapMode_ClampToBorder;
      default: return DkWrapMode_ClampToEdge;
    }
  };
  auto object = std::make_unique<Sampler>();
  DkSampler& s = object->sampler;
  dkSamplerDefaults(&s);
  s.magFilter = desc.mag_linear ? DkFilter_Linear : DkFilter_Nearest;
  s.minFilter = desc.min_linear ? DkFilter_Linear : DkFilter_Nearest;
  s.mipFilter = desc.mip_linear ? DkMipFilter_Linear : DkMipFilter_Nearest;
  for (uint32_t i = 0; i < 3; ++i) {
    s.wrapMode[i] = wrap(desc.address[i]);
  }
  s.lodClampMin = desc.min_lod;
  s.lodClampMax = desc.max_lod > 1000.0f ? 1000.0f : desc.max_lod;
  s.lodBias = desc.lod_bias;
  s.maxAnisotropy = desc.max_anisotropy;
  const float border = desc.border == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ? 1.0f : 0.0f;
  const float border_alpha = desc.border == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK ? 0.0f : 1.0f;
  for (uint32_t c = 0; c < 3; ++c) {
    s.borderColor[c].value_f = border;
  }
  s.borderColor[3].value_f = border_alpha;
  sampler = object.release();
  return true;
}

void DestroySampler(DkContext&, Sampler* sampler) { delete sampler; }

bool CreateImage(DkContext& dk, DkImageFormat format, uint32_t width, uint32_t height, uint32_t levels,
                 uint32_t layers, uint32_t usage, Image& out) {
  DkImageLayoutMaker maker;
  dkImageLayoutMakerDefaults(&maker, dk.device());
  maker.type = layers > 1 ? DkImageType_2DArray : DkImageType_2D;
  maker.flags = usage;
  maker.format = format;
  maker.dimensions[0] = width;
  maker.dimensions[1] = height;
  maker.dimensions[2] = layers;
  maker.mipLevels = levels;
  dkImageLayoutInitialize(&out.layout, &maker);
  const uint32_t alignment = std::max<uint32_t>(dkImageLayoutGetAlignment(&out.layout), DK_MEMBLOCK_ALIGNMENT);
  const uint32_t size = AlignUp(uint32_t(dkImageLayoutGetSize(&out.layout)), alignment);
  out.block = dk.CreateMemBlock(size, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
  if (!out.block) {
    return false;
  }
  dkImageInitialize(&out.image, &out.layout, out.block, 0);
  out.format = format;
  out.width = width;
  out.height = height;
  out.levels = levels;
  out.layers = layers;
  out.depth_stencil = format == DkImageFormat_Z24S8 || format == DkImageFormat_ZF32_X24S8;
  return true;
}

void DestroyImageLater(DkContext& dk, Image& image) {
  if (DkMemBlock block = image.block) {
    dk.DestroyLater([&dk, block]() { dk.DestroyMemBlock(block); });
  }
  image.block = nullptr;
}

bool Swapchain::Create(DkContext& dk, void* native_window, uint32_t width, uint32_t height) {
  const DkImage* images[kImages];
  for (uint32_t i = 0; i < kImages; ++i) {
    if (!CreateImage(dk, DkImageFormat_RGBA8_Unorm, width, height, 1, 1,
                     DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine, images_[i])) {
      return false;
    }
    images[i] = &images_[i].image;
  }
  DkSwapchainMaker maker;
  dkSwapchainMakerDefaults(&maker, dk.device(), native_window, images, kImages);
  swapchain_ = dkSwapchainCreate(&maker);
  width_ = width;
  height_ = height;
  return swapchain_ != nullptr;
}

void Swapchain::Destroy(DkContext& dk) {
  if (swapchain_) {
    dk.WaitIdle();
    dkSwapchainDestroy(swapchain_);
    swapchain_ = nullptr;
  }
  for (Image& image : images_) {
    dk.DestroyMemBlock(image.block);
    image = Image();
  }
}

static void BindFixedPipeline(DkCmdBuf cmd, const Pipeline& pipeline) {
  const DkShader* shaders[3];
  uint32_t count = 0;
  shaders[count++] = pipeline.vertex;
  if (pipeline.geometry) shaders[count++] = pipeline.geometry;
  if (pipeline.fragment) shaders[count++] = pipeline.fragment;
  dkCmdBufBindShaders(cmd, DkStageFlag_GraphicsMask, shaders, count);
  dkCmdBufBindRasterizerState(cmd, &pipeline.rasterizer);
  dkCmdBufBindColorState(cmd, &pipeline.color);
  dkCmdBufBindColorWriteState(cmd, &pipeline.color_write);
  dkCmdBufReplayCmds(cmd, pipeline.blend_words, 4 * 7);
  dkCmdBufBindDepthStencilState(cmd, &pipeline.depth_stencil);
  dkCmdBufBindVtxAttribState(cmd, pipeline.attributes, pipeline.attribute_count);
  dkCmdBufBindVtxBufferState(cmd, pipeline.buffers, pipeline.buffer_count);
}

bool Device::CreateGraphicsPipeline(const PipelineState& state, const DkShader* vertex, const DkShader* fragment,
                                    Pipeline& out, const DkShader* geometry) {
  out = Pipeline();
  out.vertex = vertex;
  out.fragment = fragment;
  out.geometry = geometry;
  out.primitive = Primitive(state.topology);
  out.primitive_restart = state.primitive_restart;
  dkRasterizerStateDefaults(&out.rasterizer);
  out.rasterizer.cullMode = DkFace(state.cull_mode & 3);  // VkCullModeFlags: front 1, back 2, both 3, as DkFace
  out.rasterizer.frontFace = state.front_face_cw ? DkFrontFace_CW : DkFrontFace_CCW;
  out.rasterizer.depthClampEnable = state.depth_clamp;
  out.rasterizer.depthBiasEnableMask = state.depth_bias ? 7u : 0u;  // points, lines, fill
  dkColorStateDefaults(&out.color);
  dkColorWriteStateDefaults(&out.color_write);
  out.color_count = state.color_count;
  for (uint32_t i = 0; i < 4; ++i) {
    const bool target = i < state.color_count && state.color_formats[i] != VK_FORMAT_UNDEFINED;
    dkColorWriteStateSetMask(&out.color_write, i, target ? (state.write_masks >> (i * 4)) & 0xF : 0);
    dkBlendStateDefaults(&out.blend[i]);
    if (i < state.color_count && state.blend[i]) {
      reg::RB_BLENDCONTROL control;
      control.value = state.blend[i];
      dkColorStateSetBlendEnable(&out.color, i, true);
      dkBlendStateSetOps(&out.blend[i], BlendOp(uint32_t(control.color_comb_fcn)),
                         BlendOp(uint32_t(control.alpha_comb_fcn)));
      dkBlendStateSetFactors(&out.blend[i], BlendFactor(uint32_t(control.color_srcblend)),
                             BlendFactor(uint32_t(control.color_destblend)),
                             BlendFactor(uint32_t(control.alpha_srcblend)),
                             BlendFactor(uint32_t(control.alpha_destblend)));
    }
  }
  // IndependentBlend[i] at method 0x780 + 8 i: EquationRgb, FuncRgbSrc, FuncRgbDst, EquationAlpha, FuncAlphaSrc,
  // FuncAlphaDst (engine_3d.def); factors as deko3d encodes them (D3D11 values, GL ones with 0xC000 for constants).
  const auto factor = [](DkBlendFactor f) { return (uint32_t(f) & 0x1F) | ((uint32_t(f) & 0x20) ? 0xC000u : 0u); };
  for (uint32_t i = 0; i < 4; ++i) {
    const DkBlendState& b = out.blend[i];
    uint32_t* w = &out.blend_words[i * 7];
    w[0] = (1u << 29) | (6u << 16) | (0u << 13) | (0x781u + 8 * i);  // increasing, 6 words, subchannel 3D
    w[1] = uint32_t(b.colorBlendOp);
    w[2] = factor(b.srcColorBlendFactor);
    w[3] = factor(b.dstColorBlendFactor);
    w[4] = uint32_t(b.alphaBlendOp);
    w[5] = factor(b.srcAlphaBlendFactor);
    w[6] = factor(b.dstAlphaBlendFactor);
  }
  dkDepthStencilStateDefaults(&out.depth_stencil);
  DkDepthStencilState& ds = out.depth_stencil;
  ds.depthTestEnable = state.depth_test;
  ds.depthWriteEnable = state.depth_write;
  ds.depthCompareOp = CompareOp(state.depth_compare);
  ds.stencilTestEnable = state.stencil_test;
  const auto stencil = [](uint32_t packed, DkStencilOp& fail, DkStencilOp& pass, DkStencilOp& depth_fail,
                          DkCompareOp& compare) {
    fail = StencilOp(packed & 7);
    pass = StencilOp((packed >> 3) & 7);
    depth_fail = StencilOp((packed >> 6) & 7);
    compare = CompareOp((packed >> 9) & 7);
  };
  DkStencilOp f, p, d;
  DkCompareOp c;
  stencil(state.stencil_front, f, p, d, c);
  ds.stencilFrontFailOp = f;
  ds.stencilFrontPassOp = p;
  ds.stencilFrontDepthFailOp = d;
  ds.stencilFrontCompareOp = c;
  stencil(state.stencil_back, f, p, d, c);
  ds.stencilBackFailOp = f;
  ds.stencilBackPassOp = p;
  ds.stencilBackDepthFailOp = d;
  ds.stencilBackCompareOp = c;
  bool all = true;
  for (uint32_t i = 0; i < state.attribute_count; ++i) {
    DkVtxAttribSize size;
    DkVtxAttribType type;
    DkVtxAttribState& a = out.attributes[out.attribute_count];
    a = DkVtxAttribState{};
    if (!AttributeFormat(state.attributes[i].format, size, type)) {
      all = false;
      a.isFixed = 1;  // a constant zero in its place keeps the attribute numbering
      a.size = DkVtxAttribSize_1x32;
      a.type = DkVtxAttribType_Float;
    } else {
      a.bufferId = state.attributes[i].binding;
      a.offset = state.attributes[i].offset;
      a.size = size;
      a.type = type;
    }
    ++out.attribute_count;
  }
  out.buffer_count = state.binding_count;
  for (uint32_t i = 0; i < state.binding_count; ++i) {
    out.buffers[i] = {state.strides[i], 0};
  }
  return all;
}

bool Bindings::Create(const uint32_t heap_sizes[4], uint32_t constant_block_bytes, uint32_t shared_block_bytes) {
  uniform_submission_ = UINT64_MAX;
  constant_block_bytes_ = constant_block_bytes;
  shared_block_bytes_ = shared_block_bytes;
  heap_base_[0] = 0;
  heap_base_[1] = heap_sizes[0];
  heap_base_[2] = heap_sizes[0] + heap_sizes[1];
  image_count_ = heap_base_[2] + heap_sizes[2];
  sampler_count_ = heap_sizes[3];
  const uint32_t image_bytes = AlignUp(image_count_ * uint32_t(sizeof(DkImageDescriptor)), DK_IMAGE_DESCRIPTOR_ALIGNMENT);
  const uint32_t bytes = image_bytes + sampler_count_ * uint32_t(sizeof(DkSamplerDescriptor));
  descriptors_ = dk_.CreateMemBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
  if (!descriptors_) {
    return false;
  }
  auto* cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(descriptors_));
  std::memset(cpu, 0, bytes);
  images_ = reinterpret_cast<DkImageDescriptor*>(cpu);
  samplers_ = reinterpret_cast<DkSamplerDescriptor*>(cpu + image_bytes);
  images_gpu_ = dkMemBlockGetGpuAddr(descriptors_);
  samplers_gpu_ = images_gpu_ + image_bytes;
  return true;
}

void Bindings::Destroy() {
  if (descriptors_) {
    dk_.DestroyMemBlock(descriptors_);
    descriptors_ = nullptr;
  }
}

uint32_t Bindings::WriteImage(uint32_t heap, uint32_t slot, View* view) {
  const uint32_t index = heap_base_[heap < 3 ? heap : 0] + slot;
  if (!view || index >= image_count_) {
    return 0;
  }
  dkImageDescriptorInitialize(&images_[index], &view->view, false, false);
  written_ = true;
  return index;  // dkMakeImageHandle(index)
}

uint32_t Bindings::WriteSampler(uint32_t slot, Sampler* sampler) {
  if (!sampler || slot >= sampler_count_) {
    return 0;
  }
  dkSamplerDescriptorInitialize(&samplers_[slot], &sampler->sampler);
  written_ = true;
  return slot << 20;  // dkMakeSamplerHandle(slot)
}

bool Bindings::BindUniforms(DkGpuAddr constants, uint32_t vertex_offset, uint32_t pixel_offset, DkGpuAddr shared,
                            uint32_t shared_offset) {
  dk_.Note("BindUniforms");
  const DkBufExtents buffers[3] = {{constants + vertex_offset, constant_block_bytes_},
                                   {constants + pixel_offset, constant_block_bytes_},
                                   {shared + shared_offset, shared_block_bytes_}};
  const DkCmdBuf cmd = dk_.command_buffer();
  // The descriptor arrays: bound once a command buffer; written descriptors invalidate the GPU's copies (the
  // texture cache writes them while frames are recorded, as with NVK's update-after-bind heaps).
  if (descriptors_ && bound_submission_ != dk_.submitted_frames()) {
    dkCmdBufBindImageDescriptorSet(cmd, images_gpu_, image_count_);
    dkCmdBufBindSamplerDescriptorSet(cmd, samplers_gpu_, sampler_count_);
    bound_submission_ = dk_.submitted_frames();
  }
  if (written_) {
    dkCmdBufBarrier(cmd, DkBarrier_None, DkInvalidateFlags_Descriptors);
    written_ = false;
  }
  const uint64_t submission = dk_.submitted_frames();
  const bool same_submission = uniform_submission_ == submission;
  if (!same_submission) {
    uniform_submission_ = submission;
    uniform_deltas_ = REXCVAR_GET(mw12_dk_uniform_deltas);
  }
  uint32_t first = 0;
  uint32_t end = 3;
  if (uniform_deltas_) {
    if (same_submission) {
      // Keep one contiguous range per stage even when only the middle slot is unchanged.
      while (first < end && uniform_addresses_[first] == buffers[first].addr) ++first;
      while (first < end && uniform_addresses_[end - 1] == buffers[end - 1].addr) --end;
    }
    for (uint32_t i = first; i < end; ++i) uniform_addresses_[i] = buffers[i].addr;
  }
  if (first != end) {
    dkCmdBufBindUniformBuffers(cmd, DkStage_Vertex, first, buffers + first, end - first);
    dkCmdBufBindUniformBuffers(cmd, DkStage_Fragment, first, buffers + first, end - first);
  }
  return true;
}

bool Bindings::BindMemExport(DkGpuAddr buffer, uint64_t offset, uint64_t size) {
  const DkCmdBuf cmd = dk_.command_buffer();
  const uint32_t bytes = uint32_t(std::max<uint64_t>(size, 256));
  dkCmdBufBindStorageBuffer(cmd, DkStage_Vertex, 0, buffer + offset, bytes);
  dkCmdBufBindStorageBuffer(cmd, DkStage_Fragment, 0, buffer + offset, bytes);
  return true;
}

TimestampPool::~TimestampPool() {
  if (block_) {
    dk_.DestroyMemBlock(block_);
  }
}

bool TimestampPool::Create(uint32_t count) {
  if (block_) {
    return true;
  }
  block_ = dk_.CreateMemBlock(count * 16, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached);
  count_ = count;
  return block_ != nullptr;
}

void TimestampPool::Write(uint32_t index) {
  dkCmdBufReportCounter(dk_.command_buffer(), DkCounter_Timestamp, dkMemBlockGetGpuAddr(block_) + index * 16);
  submission_ = dk_.submitted_frames() + 1;
}

bool TimestampPool::Read(uint32_t count, uint64_t* ticks) {
  if (!dk_.WaitSubmission(submission_, UINT64_MAX)) {
    return false;
  }
  dkMemBlockFlushCpuCache(block_, 0, count * 16);
  const auto* reports = static_cast<const uint64_t*>(dkMemBlockGetCpuAddr(block_));
  for (uint32_t i = 0; i < count; ++i) {
    ticks[i] = dkTimestampToNs(reports[i * 2 + 1]);
  }
  return true;
}

void Commands::FullBarrier() {
  dk_.Note("FullBarrier");
  dkCmdBufBarrier(cmd_, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_Shader | DkInvalidateFlags_L2Cache);
}

void Commands::ProfileBarrier() { dkCmdBufBarrier(cmd_, DkBarrier_Full, 0); }

void Commands::BarrierBeforeCopies() { dkCmdBufBarrier(cmd_, DkBarrier_Fragments, 0); }

void Commands::BarrierCopiesToShaders() { dkCmdBufBarrier(cmd_, DkBarrier_Primitives, DkInvalidateFlags_Image); }

void Commands::BarrierBetweenCopies() { dkCmdBufBarrier(cmd_, DkBarrier_Primitives, 0); }

void Commands::PassBarrier(bool narrow, bool shader_stores) {
  dk_.Note("PassBarrier");
  // Render target output and copies are finished by the wait for primitives; what they wrote is read through the
  // texture cache (invalidated), shader stores also through the L2 (memory export, compute).
  uint32_t invalidate = DkInvalidateFlags_Image;
  if (!narrow || shader_stores) {
    invalidate |= DkInvalidateFlags_Shader | DkInvalidateFlags_L2Cache;
  }
  dkCmdBufBarrier(cmd_, DkBarrier_Primitives, invalidate);
}

void Commands::CopyBufferToImage(DkGpuAddr buffer, Image* image, const BufferImageLevel* levels, uint32_t count) {
  dk_.Note("CopyBufferToImage");
  for (uint32_t i = 0; i < count; ++i) {
    const BufferImageLevel& l = levels[i];
    // The whole level: its layers (or slices) as the rectangle's depth, one after another in the buffer. The
    // buffer's rows are whole blocks (row_texels may exceed the width): their length in bytes is given (0, tightly
    // packed, sheared padded textures: broken text). The layer height in texel rows.
    uint32_t block = 1, bytes = 4;
    BlockOf(image->format, block, bytes);
    const uint32_t row_bytes = (l.row_texels / block) * bytes;
    const uint64_t slice_bytes = uint64_t(row_bytes) * ((l.rows + block - 1) / block);
    // One copy per slice (3D) or layer: the copy of a whole volume in one go is not trusted (deko3d 0.5.0; the
    // tonemap's colour cube read garbage, 2026-11-03).
    for (uint32_t z = 0; z < std::max(l.depth, l.layers); ++z) {
      const bool volume = l.depth > 1;
      DkImageView view = ViewOf(image, kColor, l.level, volume ? 0 : z);
      const DkImageRect rect = {0, 0, volume ? z : 0, l.width, l.height, 1};
      const DkCopyBuf src = {buffer + l.buffer_offset + z * slice_bytes, row_bytes, l.rows};
      dkCmdBufCopyBufferToImage(cmd_, &src, &view, &rect, 0);
    }
  dk_.Checkpoint("CopyBufferToImage");
  }
}

void Commands::InitializeCleared(Image* image, uint32_t levels, uint32_t layers, const float rgba[4]) {
  dk_.Note("InitializeCleared");
  // A render target view of each level and layer, cleared (the image needs DkImageFlags_UsageRender).
  for (uint32_t level = 0; level < levels; ++level) {
    for (uint32_t layer = 0; layer < layers; ++layer) {
      DkImageView view = ViewOf(image, kColor, level, layer);
      const DkImageView* targets[] = {&view};
      dkCmdBufBindRenderTargets(cmd_, targets, 1, nullptr);
      ClearRect(Rect{0, 0, std::max(image->width >> level, 1u), std::max(image->height >> level, 1u)});
      dkCmdBufClearColorFloat(cmd_, 0, DkColorMask_RGBA, rgba[0], rgba[1], rgba[2], rgba[3]);
      dk_.Checkpoint("InitializeCleared");
    }
  }
  RestoreAfterClear();
}

void Commands::CopyImageToLayer(Image* src, uint32_t src_y, Image* dst, uint32_t dst_level, uint32_t dst_layer,
                                uint32_t width, uint32_t height) {
  dk_.Note("CopyImageToLayer");
  DkImageView src_view = ViewOf(src);
  DkImageView dst_view = ViewOf(dst, kColor, dst_level, dst_layer);
  const DkImageRect src_rect = {0, src_y, 0, width, height, 1};
  const DkImageRect dst_rect = {0, 0, 0, width, height, 1};
  dkCmdBufCopyImage(cmd_, &src_view, &src_rect, &dst_view, &dst_rect, 0);
}

void Commands::CopyImage(Image* src, Image* dst, Aspects aspects, int32_t src_x, int32_t src_y, int32_t dst_x,
                         int32_t dst_y, uint32_t width, uint32_t height) {
  dk_.Note("CopyImage");
  // Depth and stencil are one image in deko3d: a depth-stencil copy copies both (the depth view does).
  DkImageView src_view = ViewOf(src, aspects == kStencil ? kStencil : kColor);
  DkImageView dst_view = ViewOf(dst, aspects == kStencil ? kStencil : kColor);
  const DkImageRect src_rect = {uint32_t(src_x), uint32_t(src_y), 0, width, height, 1};
  const DkImageRect dst_rect = {uint32_t(dst_x), uint32_t(dst_y), 0, width, height, 1};
  dkCmdBufCopyImage(cmd_, &src_view, &src_rect, &dst_view, &dst_rect, 0);
  dk_.Checkpoint("CopyImage");
}

void Commands::BlitImage(Image* src, Image* dst, Aspects aspects, const int32_t s[4], const int32_t d[4],
                         bool linear) {
  dk_.Note("BlitImage");
  DkImageView src_view = ViewOf(src);
  DkImageView dst_view = ViewOf(dst);
  const DkImageRect src_rect = {uint32_t(s[0]), uint32_t(s[1]), 0, uint32_t(s[2] - s[0]), uint32_t(s[3] - s[1]), 1};
  const DkImageRect dst_rect = {uint32_t(d[0]), uint32_t(d[1]), 0, uint32_t(d[2] - d[0]), uint32_t(d[3] - d[1]), 1};
  dkCmdBufBlitImage(cmd_, &src_view, &src_rect, &dst_view, &dst_rect,
                    linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest, 0);
  dk_.Checkpoint("BlitImage");
}

void Commands::CopyImageToBuffer(Image* image, Aspects aspect, int32_t x, int32_t y, uint32_t width, uint32_t height,
                                 DkGpuAddr buffer, uint64_t offset) {
  dk_.Note("CopyImageToBuffer");
  DkImageView view = ViewOf(image, aspect);
  const DkImageRect rect = {uint32_t(x), uint32_t(y), 0, width, height, 1};
  const DkCopyBuf dst = {buffer + offset, 0, 0};
  dkCmdBufCopyImageToBuffer(cmd_, &view, &rect, &dst, 0);
  dk_.Checkpoint("CopyImageToBuffer");
}

void Commands::BeginRendering(View* const color[4], View* depth_stencil, uint32_t width, uint32_t height) {
  dk_.Note("BeginRendering");
  dk_.bound_index = 0;  // the index buffer is bound again in a new pass (DrawIndexed)
  const DkImageView* targets[4] = {};
  uint32_t count = 0;
  const DkImageView* filler = nullptr;
  for (uint32_t i = 0; i < 4; ++i) {
    if (color[i]) {
      targets[i] = &color[i]->view;
      count = i + 1;
      if (!filler) filler = targets[i];
    }
  }
  // deko3d takes no gaps (a null target is dereferenced: the crash entering gameplay, 2026-11-03): an unused slot
  // below the last target gets another target's view, and the pipelines write nothing to slots without a format.
  for (uint32_t i = 0; i < count; ++i) {
    if (!targets[i]) targets[i] = filler;
  }
  dkCmdBufBindRenderTargets(cmd_, targets, count, depth_stencil ? &depth_stencil->view : nullptr);
}

void Commands::ClearRect(const Rect& rect) {
  dk_.Note("ClearRect");
  const DkScissor scissor = {uint32_t(rect.x), uint32_t(rect.y), rect.width, rect.height};
  dkCmdBufSetScissors(cmd_, 0, &scissor, 1);
  // The 3D engine's clears are clipped by the viewport too (Vulkan's are not): one over the rectangle. Without it a
  // clear after a predicated tiling draw covered only that tile (the loading screen's quarters, 2026-11-03).
  const DkViewport viewport = {float(rect.x), float(rect.y), float(rect.width), float(rect.height), 0.0f, 1.0f};
  dkCmdBufSetViewports(cmd_, 0, &viewport, 1);
}

void Commands::RestoreAfterClear() {
  dkCmdBufSetScissors(cmd_, 0, &dk_.scissor, 1);
  dkCmdBufSetViewports(cmd_, 0, &dk_.viewport, 1);
}

void Commands::ClearColorAttachment(uint32_t index, const ClearValue& value, const Rect& rect) {
  dk_.Note("ClearColorAttachment");
  ClearRect(rect);
  dkCmdBufClearColorFloat(cmd_, index, DkColorMask_RGBA, value.color[0], value.color[1], value.color[2],
                          value.color[3]);
  RestoreAfterClear();
  dk_.Checkpoint("ClearColorAttachment");
}

void Commands::ClearDepthStencilAttachment(const ClearValue& value, const Rect& rect, Aspects aspects) {
  dk_.Note("ClearDepthStencilAttachment");
  ClearRect(rect);
  dkCmdBufClearDepthStencil(cmd_, (aspects & kDepth) != 0, value.depth_stencil.depth, (aspects & kStencil) ? 0xFF : 0,
                            uint8_t(value.depth_stencil.stencil));
  RestoreAfterClear();
  dk_.Checkpoint("ClearDepthStencilAttachment");
}

void Commands::SetViewport(const Viewport& v) {
  dk_.Note("SetViewport");
  dk_.viewport = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
  dkCmdBufSetViewports(cmd_, 0, &dk_.viewport, 1);
}

void Commands::SetScissor(const Rect& rect) {
  dk_.Note("SetScissor");
  dk_.scissor = {uint32_t(rect.x), uint32_t(rect.y), rect.width, rect.height};
  dkCmdBufSetScissors(cmd_, 0, &dk_.scissor, 1);
}

void Commands::SetBlendConstants(const float rgba[4]) {
  dk_.Note("SetBlendConstants");
  dkCmdBufSetBlendConst(cmd_, rgba[0], rgba[1], rgba[2], rgba[3]);
}

void Commands::SetDepthBias(float constant, float slope) { dkCmdBufSetDepthBias(cmd_, constant, 0.0f, slope); }

void Commands::SetStencil(const uint32_t s[6]) {
  dk_.Note("SetStencil");
  // s: front and back reference, compare mask, write mask. deko3d: (face, write mask, reference, compare mask).
  dkCmdBufSetStencil(cmd_, DkFace_Front, uint8_t(s[4]), uint8_t(s[0]), uint8_t(s[2]));
  dkCmdBufSetStencil(cmd_, DkFace_Back, uint8_t(s[5]), uint8_t(s[1]), uint8_t(s[3]));
}

void Commands::BindVertexBuffers(uint32_t count, const DkGpuAddr* buffers, const uint64_t* offsets,
                                 const uint32_t* sizes) {
  dk_.Note("BindVertexBuffers");
  DkBufExtents extents[16];
  for (uint32_t i = 0; i < count && i < 16; ++i) {
    extents[i] = {buffers[i] + offsets[i], sizes[i]};
  }
  dkCmdBufBindVtxBuffers(cmd_, 0, extents, std::min(count, 16u));
}

void Commands::DrawIndexed(DkGpuAddr index_buffer, uint64_t index_offset, bool index_32bit, uint32_t index_count,
                           int32_t vertex_offset) {
  dk_.Note("DrawIndexed");
  // Lean: bound again only when the address or the index type changed in this command buffer and pass. The
  // tracking is kept in both modes, so switching to lean starts from what is really bound.
  const DkGpuAddr index_address = index_buffer + index_offset;
  if (!dk_.lean || dk_.bound_index != index_address || dk_.bound_index_32 != index_32bit || !index_address) {
    dkCmdBufBindIdxBuffer(cmd_, index_32bit ? DkIdxFormat_Uint32 : DkIdxFormat_Uint16, index_address);
    dk_.bound_index = index_address;
    dk_.bound_index_32 = index_32bit;
  }
  // The restart index is all ones of the index type (Vulkan's rule; deko3d takes it as a value): 0xFFFF for 16-bit
  // indices (text strips came out as stray triangles with 0xFFFFFFFF).
  const uint32_t restart = index_32bit ? 0xFFFFFFFFu : 0xFFFFu;
  if (dk_.primitive_restart && dk_.restart_index != restart) {
    dkCmdBufSetPrimitiveRestart(cmd_, true, restart);
    dk_.restart_index = restart;
  }
  dkCmdBufDrawIndexed(cmd_, dk_.primitive, index_count, 1, 0, vertex_offset, 0);
  dk_.Checkpoint("DrawIndexed");
}

void Commands::Draw(uint32_t vertex_count, uint32_t first_vertex) {
  dk_.Note("Draw");
  dkCmdBufDraw(cmd_, dk_.primitive, vertex_count, 1, first_vertex, 0);
  dk_.Checkpoint("Draw");
}

void Commands::BindGraphicsPipeline(const Pipeline* p) {
  dk_.Note("BindGraphicsPipeline");
  bool baked = REXCVAR_GET(mw12_dk_baked_pipeline);
#if defined(MW12_DEKO3D)
  baked = flight::TestSetting(baked, flight::TestProfile::BakedPipeline);
#endif
  if (baked && !p->fixed_capture_attempted) {
    p->fixed_capture_attempted = true;
    DkCmdBufMaker maker;
    dkCmdBufMakerDefaults(&maker, dk_.device());
    if (DkCmdBuf capture = dkCmdBufCreate(&maker)) {
      uint32_t words[512];
      dkCmdBufBeginCaptureCmds(capture, words, std::size(words));
      BindFixedPipeline(capture, *p);
      const uint32_t count = dkCmdBufEndCaptureCmds(capture);
      dkCmdBufDestroy(capture);
      p->fixed_commands.assign(words, words + count);
    }
  }
  if (baked && !p->fixed_commands.empty()) {
    dkCmdBufReplayCmds(cmd_, p->fixed_commands.data(), uint32_t(p->fixed_commands.size()));
  } else {
    BindFixedPipeline(cmd_, *p);
  }
  dk_.primitive = p->primitive;
  dk_.primitive_restart = p->primitive_restart;
  if (!p->primitive_restart && dk_.restart_index) {
    dkCmdBufSetPrimitiveRestart(cmd_, false, 0);
    dk_.restart_index = 0;
  }
}

}  // namespace mw12::render::gpu::dk

#endif  // __SWITCH__
