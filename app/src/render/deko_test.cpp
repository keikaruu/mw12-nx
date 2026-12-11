// MW12 renderer, deko3d backend D0 (docs/deko3d-plan.md): a self-test on the console, beside NVK. Two shaders built
// from NIR by our NAK path (nir/deko_shader.cpp) are run by a deko3d device of our own: a triangle over a 64x64
// RGBA8 target coloured from uniform buffer 0, copied to a buffer and checked. It proves the DKSH wrapping, the
// constant bank ABI and deko3d working in the same process as NVK.
#if defined(__SWITCH__)

#include "deko_test.h"

#include <deko3d.h>

#include <cstring>

#include <fmt/format.h>

#include "nir/deko_shader.h"
#include "dk_context.h"
#include "gpu/gpu_deko3d.h"

namespace mw12::render {

namespace {

uint32_t AlignUp(uint32_t value, uint32_t align) { return (value + align - 1) & ~(align - 1); }

}  // namespace

std::string RunDekoSelfTest() {
  DekoShaderBinary vertex_bin, fragment_bin;
  std::string error;
  if (!BuildDekoTestShaders(vertex_bin, fragment_bin, error)) {
    return "shaders: " + error;
  }

  DkDeviceMaker device_maker;
  dkDeviceMakerDefaults(&device_maker);
  DkDevice device = dkDeviceCreate(&device_maker);
  if (!device) {
    return "dkDeviceCreate failed";
  }

  // Code: both shaders' code sections, each at a 0x100 boundary, with the block's last 0x400 bytes left free.
  const uint32_t vertex_offset = 0;
  const uint32_t fragment_offset = AlignUp(uint32_t(vertex_bin.code.size()), DK_SHADER_CODE_ALIGNMENT);
  const uint32_t code_size = AlignUp(fragment_offset + uint32_t(fragment_bin.code.size()) + DK_SHADER_CODE_UNUSABLE_SIZE,
                                     DK_MEMBLOCK_ALIGNMENT);
  DkMemBlockMaker code_maker;
  dkMemBlockMakerDefaults(&code_maker, device, code_size);
  code_maker.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code;
  DkMemBlock code_block = dkMemBlockCreate(&code_maker);
  auto* code_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_block));
  std::memcpy(code_cpu + vertex_offset, vertex_bin.code.data(), vertex_bin.code.size());
  std::memcpy(code_cpu + fragment_offset, fragment_bin.code.data(), fragment_bin.code.size());

  DkShader shaders[2];
  DkShaderMaker shader_maker;
  dkShaderMakerDefaults(&shader_maker, code_block, vertex_offset);
  shader_maker.control = vertex_bin.control.data();
  dkShaderInitialize(&shaders[0], &shader_maker);
  dkShaderMakerDefaults(&shader_maker, code_block, fragment_offset);
  shader_maker.control = fragment_bin.control.data();
  dkShaderInitialize(&shaders[1], &shader_maker);

  // Target: 64x64 RGBA8 render target.
  constexpr uint32_t kSize = 64;
  DkImageLayoutMaker layout_maker;
  dkImageLayoutMakerDefaults(&layout_maker, device);
  layout_maker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
  layout_maker.format = DkImageFormat_RGBA8_Unorm;
  layout_maker.dimensions[0] = kSize;
  layout_maker.dimensions[1] = kSize;
  DkImageLayout layout;
  dkImageLayoutInitialize(&layout, &layout_maker);
  const uint32_t image_size =
      AlignUp(uint32_t(dkImageLayoutGetSize(&layout)), std::max<uint32_t>(dkImageLayoutGetAlignment(&layout), DK_MEMBLOCK_ALIGNMENT));
  DkMemBlockMaker image_maker;
  dkMemBlockMakerDefaults(&image_maker, device, image_size);
  image_maker.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image;
  DkMemBlock image_block = dkMemBlockCreate(&image_maker);
  DkImage image;
  dkImageInitialize(&image, &layout, image_block, 0);
  DkImageView view;
  dkImageViewDefaults(&view, &image);

  // Data: the uniform buffer (colour) at 0, the read-back pixels at 0x1000, the command memory at 0x10000.
  constexpr uint32_t kDataSize = 0x20000, kReadback = 0x1000, kCommands = 0x10000;
  DkMemBlockMaker data_maker;
  dkMemBlockMakerDefaults(&data_maker, device, kDataSize);
  data_maker.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
  DkMemBlock data_block = dkMemBlockCreate(&data_maker);
  auto* data_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(data_block));
  const DkGpuAddr data_gpu = dkMemBlockGetGpuAddr(data_block);
  const float color[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  std::memset(data_cpu, 0, kCommands);
  std::memcpy(data_cpu, color, sizeof(color));

  DkCmdBufMaker cmd_maker;
  dkCmdBufMakerDefaults(&cmd_maker, device);
  DkCmdBuf cmd = dkCmdBufCreate(&cmd_maker);
  dkCmdBufAddMemory(cmd, data_block, kCommands, kDataSize - kCommands);

  const DkImageView* targets[] = {&view};
  dkCmdBufBindRenderTargets(cmd, targets, 1, nullptr);
  const float clear[4] = {1.0f, 0.0f, 1.0f, 1.0f};
  dkCmdBufClearColor(cmd, 0, DkColorMask_RGBA, clear);
  DkViewport viewport = {0.0f, 0.0f, float(kSize), float(kSize), 0.0f, 1.0f};
  dkCmdBufSetViewports(cmd, 0, &viewport, 1);
  DkScissor scissor = {0, 0, kSize, kSize};
  dkCmdBufSetScissors(cmd, 0, &scissor, 1);
  DkRasterizerState rasterizer;
  dkRasterizerStateDefaults(&rasterizer);
  rasterizer.cullMode = DkFace_None;
  dkCmdBufBindRasterizerState(cmd, &rasterizer);
  DkColorState color_state;
  dkColorStateDefaults(&color_state);
  dkCmdBufBindColorState(cmd, &color_state);
  DkColorWriteState color_write;
  dkColorWriteStateDefaults(&color_write);
  dkCmdBufBindColorWriteState(cmd, &color_write);
  const DkShader* bound[] = {&shaders[0], &shaders[1]};
  dkCmdBufBindShaders(cmd, DkStageFlag_GraphicsMask, bound, 2);
  dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, data_gpu, 0x100);
  dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
  dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
  DkImageRect rect = {0, 0, 0, kSize, kSize, 1};
  DkCopyBuf dst = {data_gpu + kReadback, 0, 0};
  dkCmdBufCopyImageToBuffer(cmd, &view, &rect, &dst, 0);
  dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
  DkCmdList list = dkCmdBufFinishList(cmd);

  DkQueueMaker queue_maker;
  dkQueueMakerDefaults(&queue_maker, device);
  queue_maker.flags = DkQueueFlags_Graphics;
  DkQueue queue = dkQueueCreate(&queue_maker);
  dkQueueSubmitCommands(queue, list);
  dkQueueWaitIdle(queue);

  // RGBA8: (0.25, 0.5, 0.75, 1) -> 64 128 191 255 (+-1); the clear colour (magenta) would mean the draw did nothing.
  uint32_t good = 0, cleared = 0;
  const uint8_t* pixels = data_cpu + kReadback;
  for (uint32_t i = 0; i < kSize * kSize; ++i) {
    const uint8_t* p = pixels + i * 4;
    auto near = [](int a, int b) { return a - b <= 1 && b - a <= 1; };
    good += near(p[0], 64) && near(p[1], 128) && near(p[2], 191) && p[3] == 255;
    cleared += p[0] == 255 && p[1] == 0 && p[2] == 255;
  }
  const std::string result =
      fmt::format("{} of {} pixels right, {} still the clear colour; first pixel {} {} {} {}; vertex shader {} "
                  "instructions {} registers, fragment {} instructions {} registers",
                  good, kSize * kSize, cleared, pixels[0], pixels[1], pixels[2], pixels[3], vertex_bin.num_instrs,
                  vertex_bin.num_gprs, fragment_bin.num_instrs, fragment_bin.num_gprs);

  dkQueueDestroy(queue);
  dkCmdBufDestroy(cmd);
  dkMemBlockDestroy(data_block);
  dkMemBlockDestroy(image_block);
  dkMemBlockDestroy(code_block);
  dkDeviceDestroy(device);
  return result;
}

std::string RunDekoSeamTest() {
  DekoShaderBinary vertex_bin, fragment_bin;
  std::string error;
  if (!BuildDekoTestShaders(vertex_bin, fragment_bin, error)) {
    return "shaders: " + error;
  }
  DkContext dk;
  if (!dk.Initialize()) {
    return "DkContext::Initialize failed";
  }
  std::string result;
  {
    // Shader code (as RunDekoSelfTest).
    const uint32_t fragment_offset = AlignUp(uint32_t(vertex_bin.code.size()), DK_SHADER_CODE_ALIGNMENT);
    const uint32_t code_size = fragment_offset + uint32_t(fragment_bin.code.size()) + DK_SHADER_CODE_UNUSABLE_SIZE;
    DkMemBlock code_block =
        dk.CreateMemBlock(code_size, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    auto* code_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(code_block));
    std::memcpy(code_cpu, vertex_bin.code.data(), vertex_bin.code.size());
    std::memcpy(code_cpu + fragment_offset, fragment_bin.code.data(), fragment_bin.code.size());
    DkShader shaders[2];
    DkShaderMaker shader_maker;
    dkShaderMakerDefaults(&shader_maker, code_block, 0);
    shader_maker.control = vertex_bin.control.data();
    dkShaderInitialize(&shaders[0], &shader_maker);
    dkShaderMakerDefaults(&shader_maker, code_block, fragment_offset);
    shader_maker.control = fragment_bin.control.data();
    dkShaderInitialize(&shaders[1], &shader_maker);

    constexpr uint32_t kSize = 64;
    gpu::dk::Image image;
    if (!gpu::dk::CreateImage(dk, DkImageFormat_RGBA8_Unorm, kSize, kSize, 1, 1,
                              DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine, image)) {
      dk.Shutdown();
      return "image creation failed";
    }
    gpu::PipelineState state{};
    state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    state.color_count = 1;
    state.write_masks = 0xF;
    state.depth_compare = VK_COMPARE_OP_ALWAYS;
    gpu::dk::Pipeline pipeline;
    gpu::dk::Device(dk).CreateGraphicsPipeline(state, &shaders[0], &shaders[1], pipeline);
    gpu::dk::Bindings bindings(dk);
    const uint32_t heap_sizes[4] = {16, 1, 1, 16};
    bindings.Create(heap_sizes, 256, 256);
    gpu::dk::View view;
    view.image = &image;
    dkImageViewDefaults(&view.view, &image.image);
    gpu::dk::TimestampPool timestamps(dk);
    timestamps.Create(4);

    // Two frames, each its own colour: frame f's pixels must come out in its colour.
    const float colors[2][4] = {{0.25f, 0.5f, 0.75f, 1.0f}, {0.75f, 0.25f, 0.5f, 1.0f}};
    const uint8_t expected[2][4] = {{64, 128, 191, 255}, {191, 64, 128, 255}};
    DkContext::Upload readbacks[2];
    for (uint32_t f = 0; f < 2; ++f) {
      dk.BeginFrame();
      gpu::dk::Commands commands(dk);
      timestamps.Write(f * 2);
      DkContext::Upload constants;
      dk.Allocate(256, 256, constants);
      std::memcpy(constants.data, colors[f], sizeof(colors[f]));
      gpu::dk::View* targets[4] = {&view, nullptr, nullptr, nullptr};
      commands.BeginRendering(targets, nullptr, kSize, kSize);
      commands.SetViewport(gpu::Viewport{0.0f, 0.0f, float(kSize), float(kSize), 0.0f, 1.0f});
      commands.SetScissor(gpu::Rect{0, 0, kSize, kSize});
      gpu::ClearValue magenta;
      magenta.color[0] = 1.0f;
      magenta.color[1] = 0.0f;
      magenta.color[2] = 1.0f;
      magenta.color[3] = 1.0f;
      commands.ClearColorAttachment(0, magenta, {0, 0, kSize, kSize});
      commands.BindGraphicsPipeline(&pipeline);
      bindings.BindUniforms(constants.buffer + constants.offset, 0, 0, constants.buffer + constants.offset, 0);
      commands.Draw(3, 0);
      commands.EndRendering();
      commands.PassBarrier(false, false);
      dk.AllocateReadback(kSize * kSize * 4, 256, readbacks[f]);
      commands.CopyImageToBuffer(&image, gpu::kColor, 0, 0, kSize, kSize, readbacks[f].buffer, readbacks[f].offset);
      commands.FullBarrier();
      timestamps.Write(f * 2 + 1);
      dk.SubmitFrame();
    }
    dk.WaitIdle();
    for (uint32_t f = 0; f < 2; ++f) {
      DkContext::InvalidateReadback(readbacks[f], kSize * kSize * 4);
      uint32_t good = 0, cleared = 0;
      const uint8_t* pixels = readbacks[f].data;
      for (uint32_t i = 0; i < kSize * kSize; ++i) {
        const uint8_t* p = pixels + i * 4;
        auto near = [](int a, int b) { return a - b <= 1 && b - a <= 1; };
        good += near(p[0], expected[f][0]) && near(p[1], expected[f][1]) && near(p[2], expected[f][2]) &&
                p[3] == 255;
        cleared += p[0] == 255 && p[1] == 0 && p[2] == 255;
      }
      result += fmt::format("frame {}: {} of {} pixels right, {} the clear colour, first {} {} {} {}; ", f, good,
                            kSize * kSize, cleared, pixels[0], pixels[1], pixels[2], pixels[3]);
    }
    uint64_t ns[4] = {};
    if (timestamps.Read(4, ns)) {
      result += fmt::format("GPU time {} us and {} us; ", (ns[1] - ns[0]) / 1000, (ns[3] - ns[2]) / 1000);
    } else {
      result += "timestamps not read; ";
    }
    result += fmt::format("{} frames submitted, {} complete", dk.submitted_frames(), dk.CompletedFrame());
    bindings.Destroy();
    gpu::dk::DestroyImageLater(dk, image);
    dk.DestroyLater([&dk, code_block]() { dk.DestroyMemBlock(code_block); });
  }
  dk.Shutdown();
  return result;
}

}  // namespace mw12::render

#endif  // __SWITCH__
