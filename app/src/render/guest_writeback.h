// MW12 renderer: GPU results written back into guest memory, as the Xenos does it.
//
// A resolve on the 360 always lands in memory (tiled, in the destination format); the game's CPU reads
// some of them (exposure, the light tile mask, visibility). Here the resolved region is read back from
// the host image and written to guest memory in the guest's layout once the GPU has finished.

#pragma once

#include <cstdint>

#include <rex/ui/vulkan/mem_alloc.h>

namespace rex::memory {
class Memory;
}

namespace mw12::render {

struct ResolveDestination {
  uint32_t base = 0;            // RB_COPY_DEST_BASE
  uint32_t pitch = 0;           // texels (RB_COPY_DEST_PITCH)
  uint32_t format = 0;          // xenos::ColorFormat
  uint32_t endian = 0;          // xenos::Endian128
  int32_t exp_bias = 0;
  bool swap = false;            // red/blue swap
  bool depth = false;           // source is a depth buffer (k_24_8 / k_24_8_FLOAT destination)
  bool depth_float = false;     // D24FS8 (20e4 depth)
};

// Writes the rectangle (x0, y0, width, height) of the readback (host texels, tightly packed rows; for
// depth: 32-bit depth then 8-bit stencil planes) into guest memory. False if the destination format is
// not handled (logged once per format).
bool WriteResolveToGuest(rex::memory::Memory* memory, const ResolveDestination& dest, VkFormat host_format,
                         const uint8_t* texels, const uint8_t* stencil, uint32_t x0, uint32_t y0,
                         uint32_t width, uint32_t height);

// Bytes per texel of a host image format in a readback (0: not handled).
uint32_t ReadbackBytesPerTexel(VkFormat host_format);

// Bytes per element of a resolve destination (0: format not handled).
uint32_t ResolveElementBytes(const ResolveDestination& dest);

}  // namespace mw12::render
