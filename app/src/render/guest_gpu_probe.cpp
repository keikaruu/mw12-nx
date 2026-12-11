// See guest_gpu_probe.h. Why each step:
// - nvMapCreate first: it asks the GPU driver to take the pages without deko3d.
// - The probe's deko3d device has a debug callback of its own: an error is text in the result, not deko3d's fatal
//   break (2026-11-19 run guest_probe1: dkMemBlockCreate over the window view raised DkResult_Fail with no callback,
//   and the game died, after nvMapCreate had accepted the same 64 KB).
// - Every step is also written to stderr and flushed (rex_stderr.log survives a crash; the game log may not).
// - The guest memory core (sdk/src/core/guest_memory_switch.h) backs each 2 MB chunk with heap memory turned into a
//   code alias (the shadow, always RW) and mirrors that alias into the window views with svcMapProcessMemory. Which
//   of these memory states deko3d accepts is the open question; plain heap memory is the control (the renderer's
//   mw12_deko3d_own_storage puts blocks there).
// - The game's memory is CPU-cached: before the GPU reads it, the CPU's dirty lines must be cleaned to memory
//   (dkMemBlockFlushCpuCache). Its cost per size decides whether per-draw flushes are affordable.
#include "guest_gpu_probe.h"

#if defined(__SWITCH__) && defined(MW12_DEKO3D)

#include <deko3d.h>

#include <malloc.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fmt/format.h>
#include <rex/system/xmemory.h>

extern "C" {
#include <switch/nvidia/map.h>
#include <switch/result.h>
}

extern "C" void* RexGmShadowFor(uint64_t window_address);

namespace mw12::render {

namespace {

uint64_t NowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

void Step(const std::string& text) {
  std::fprintf(stderr, "[probe] %s\n", text.c_str());
  std::fflush(stderr);
}

// deko3d's errors on the probe's device, kept until read.
std::string g_errors;
void ProbeDebug(void*, const char* context, DkResult result, const char* message) {
  g_errors += fmt::format(" [deko3d {}: {} ({})]", context ? context : "?", message ? message : "", int(result));
  Step(fmt::format("deko3d error {}: {} ({})", context ? context : "?", message ? message : "", int(result)));
}
std::string TakeErrors() {
  std::string e;
  e.swap(g_errors);
  return e;
}

// The driver's answer for `size` bytes at `va` (0 = accepted; the mapping is closed again).
uint32_t TryNvMap(void* va, uint32_t size) {
  NvMap map;
  const Result rc = nvMapCreate(&map, va, size, 0x1000, NvKind_Pitch, true);
  if (R_SUCCEEDED(rc)) {
    nvMapClose(&map);
  }
  return rc;
}

// A deko3d block over `size` bytes at `va`; a GPU copy of it into a block of its own, compared with what the CPU
// reads there; flush timings. One piece of text.
std::string CopyAndCompare(DkDevice device, void* va, uint32_t size, bool cpu_cached, bool write_back) {
  DkMemBlockMaker maker;
  dkMemBlockMakerDefaults(&maker, device, size);
  maker.flags = (cpu_cached ? DkMemBlockFlags_CpuCached : DkMemBlockFlags_CpuUncached) | DkMemBlockFlags_GpuCached;
  maker.storage = va;
  Step(fmt::format("block over {:016X}, {} KB, cpu {}", reinterpret_cast<uintptr_t>(va), size >> 10,
                   cpu_cached ? "cached" : "uncached"));
  DkMemBlock guest = dkMemBlockCreate(&maker);
  if (!guest) {
    return fmt::format("block ({}) refused{}", cpu_cached ? "cached" : "uncached", TakeErrors());
  }
  constexpr uint32_t kCommands = 0x10000;
  dkMemBlockMakerDefaults(&maker, device, size + kCommands);
  maker.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
  DkMemBlock own = dkMemBlockCreate(&maker);
  if (!own) {
    dkMemBlockDestroy(guest);
    return "own block refused" + TakeErrors();
  }
  auto* own_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(own));
  // A fill no guest data matches by chance (run 2 filled 0xCD, which the guest's free memory holds too): a word
  // still equal to it after the copy was not copied.
  for (uint32_t i = 0; i < size; i += 4) {
    const uint32_t fill = (i * 0x9E3779B1u) ^ 0x5EED1234u;
    std::memcpy(own_cpu + i, &fill, 4);
  }

  // Flush cost: the whole block, then 4 KB (a typical vertex range); the best of four.
  uint64_t flush_all = ~0ull, flush_4k = ~0ull;
  for (int i = 0; i < 4; ++i) {
    uint64_t t0 = NowNs();
    dkMemBlockFlushCpuCache(guest, 0, size);
    flush_all = std::min(flush_all, NowNs() - t0);
    t0 = NowNs();
    dkMemBlockFlushCpuCache(guest, 0, 0x1000);
    flush_4k = std::min(flush_4k, NowNs() - t0);
  }
  Step("block made, copying");

  DkCmdBufMaker cmd_maker;
  dkCmdBufMakerDefaults(&cmd_maker, device);
  DkCmdBuf cmd = dkCmdBufCreate(&cmd_maker);
  dkCmdBufAddMemory(cmd, own, size, kCommands);
  dkCmdBufCopyBuffer(cmd, dkMemBlockGetGpuAddr(guest), dkMemBlockGetGpuAddr(own), size);
  dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
  DkCmdList list = dkCmdBufFinishList(cmd);
  DkQueueMaker queue_maker;
  dkQueueMakerDefaults(&queue_maker, device);
  queue_maker.flags = DkQueueFlags_Graphics;
  DkQueue queue = dkQueueCreate(&queue_maker);
  std::string result;
  if (!queue) {
    result = "queue refused" + TakeErrors();
  } else {
    dkMemBlockFlushCpuCache(guest, 0, size);  // what the CPU wrote last reaches memory before the copy
    const uint64_t t0 = NowNs();
    dkQueueSubmitCommands(queue, list);
    dkQueueWaitIdle(queue);
    const uint64_t gpu_ns = NowNs() - t0;
    // The game keeps running: a word that differs may have been written after the flush.
    const auto* guest_cpu = static_cast<const uint8_t*>(va);
    uint32_t differ = 0, first_differ = 0;
    for (uint32_t i = 0; i < size; i += 4) {
      if (std::memcmp(guest_cpu + i, own_cpu + i, 4) != 0) {
        first_differ = differ ? first_differ : i;
        ++differ;
      }
    }
    uint32_t first_word = 0, still_fill = 0;
    std::memcpy(&first_word, own_cpu, 4);
    for (uint32_t i = 0; i < size; i += 4) {
      uint32_t word;
      std::memcpy(&word, own_cpu + i, 4);
      still_fill += word == ((i * 0x9E3779B1u) ^ 0x5EED1234u);
    }
    result = fmt::format("GPU copy {} KB in {:.3f} ms: {} of {} words differ (first at +{:X}), {} still the fill, "
                         "first word {:08X}; flush {} KB {:.1f} us, 4 KB {:.2f} us",
                         size >> 10, gpu_ns / 1e6, differ, size / 4, first_differ, still_fill, first_word,
                         size >> 10, flush_all / 1e3, flush_4k / 1e3);
    if (write_back) {
      // GPU write into guest memory: the first 4 KB copied back where they came from (the same bytes, unless the
      // game wrote them meanwhile), after a word of our own was put there by the GPU and seen by the CPU.
      const uint32_t marker = 0xC0FFEE00u ^ uint32_t(NowNs());
      std::memcpy(own_cpu + size - 4, &marker, 4);  // own block is CPU-uncached: the GPU sees it as is
      uint32_t original = 0;
      std::memcpy(&original, guest_cpu, 4);
      dkCmdBufClear(cmd);
      dkCmdBufAddMemory(cmd, own, size, kCommands);
      dkCmdBufCopyBuffer(cmd, dkMemBlockGetGpuAddr(own) + size - 4, dkMemBlockGetGpuAddr(guest), 4);
      dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
      dkQueueSubmitCommands(queue, dkCmdBufFinishList(cmd));
      dkQueueWaitIdle(queue);
      dkMemBlockFlushCpuCache(guest, 0, 0x1000);  // clean + invalidate: the CPU reads what the GPU wrote
      uint32_t seen = 0;
      std::memcpy(&seen, guest_cpu, 4);
      // Put the original word back by the CPU (the rest of the 4 KB was never changed).
      std::memcpy(const_cast<uint8_t*>(guest_cpu), &original, 4);
      dkMemBlockFlushCpuCache(guest, 0, 0x1000);
      result += fmt::format("; GPU write seen by the CPU: {} ({:08X} written, {:08X} read)",
                            seen == marker ? "yes" : "NO", marker, seen);
    }
    result += TakeErrors();
    dkQueueDestroy(queue);
  }
  dkCmdBufDestroy(cmd);
  dkMemBlockDestroy(own);
  dkMemBlockDestroy(guest);
  Step(result);
  return result;
}

// nvmap, then a CPU-cached block (an uncached one would change the attributes of the game's own pages).
std::string TryAlias(DkDevice device, const char* name, void* va, uint32_t size, bool write_back) {
  if (!va) {
    return fmt::format(" | {} {} KB: no address", name, size >> 10);
  }
  Step(fmt::format("{} {} KB at {:016X}: nvmap", name, size >> 10, reinterpret_cast<uintptr_t>(va)));
  const uint32_t rc = TryNvMap(va, size);
  std::string out = fmt::format(" | {} {} KB at {:016X}: nvmap {:X}", name, size >> 10,
                                reinterpret_cast<uintptr_t>(va), rc);
  if (rc == 0) {
    out += "; " + CopyAndCompare(device, va, size, true, write_back);
  }
  return out;
}

uint8_t* Down(uint8_t* p, uintptr_t a) {
  return p ? reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(p) & ~(a - 1)) : nullptr;
}

}  // namespace

std::string RunGuestGpuProbe(rex::memory::Memory* memory, uint32_t address) {
  std::string out = fmt::format("guest {:08X}:", address);
  Step(out + " start");
  nvMapInit();  // reference-counted: libnx's nvmap stays open for deko3d

  DkDeviceMaker device_maker;
  dkDeviceMakerDefaults(&device_maker);
  device_maker.cbDebug = ProbeDebug;
  DkDevice device = dkDeviceCreate(&device_maker);
  if (!device) {
    nvMapExit();
    return out + " dkDeviceCreate failed" + TakeErrors();
  }

  // Control: plain heap memory (what the renderer's own-storage blocks use).
  void* heap = memalign(0x10000, 0x10000);
  if (heap) {
    std::memset(heap, 0x5A, 0x10000);
    out += TryAlias(device, "heap", heap, 0x10000, true);
  }

  auto* window = memory->TranslatePhysical<uint8_t*>(address);
  auto* window_2m = memory->TranslatePhysical<uint8_t*>(address & ~0x1FFFFFu);
  auto* shadow = static_cast<uint8_t*>(RexGmShadowFor(reinterpret_cast<uint64_t>(window)));
  auto* shadow_2m = static_cast<uint8_t*>(RexGmShadowFor(reinterpret_cast<uint64_t>(window_2m)));
  // The shadow first: it is always mapped (the window maps pages on first access and unmaps watched ones).
  // The window view itself is not tried: deko3d breaks on it (run 2, RaiseError past the debug callback).
  out += TryAlias(device, "shadow", Down(shadow, 0x10000), 0x10000, true);
  out += TryAlias(device, "shadow", shadow_2m, 0x200000, false);

  dkDeviceDestroy(device);
  if (heap) {
    free(heap);
  }
  nvMapExit();
  Step(out);
  return out;
}

}  // namespace mw12::render

#else

namespace mw12::render {
std::string RunGuestGpuProbe(rex::memory::Memory*, uint32_t) { return "Switch deko3d build only"; }
}  // namespace mw12::render

#endif
