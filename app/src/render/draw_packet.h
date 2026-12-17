// MW12 renderer: the records the ring thread queues for the record thread (packet_queue.h carries them).
#pragma once

#include <cstdint>

#include "command_stream.h"
#include "gpu/gpu.h"
#include "packet_queue.h"
#include "pipelines.h"

namespace rex::ui {
class Presenter;
}

namespace mw12::render {

struct LightTablePacket {
  PacketHeader header;
  uint32_t base, reserved;
  alignas(8) uint8_t bytes[64 * 16];
};

enum PacketType : uint32_t {
  kPacketRegisters = 1,  // register writes: count, then (index, value) pairs
  kPacketConstants,      // the float, fetch and other constants (0x4000-0x48FF) for a draw that reads them all
  kPacketDraw,           // a draw or a resolve (DrawPacket)
  kPacketWordCopy,
  kPacketSwap,
  kPacketInterrupt,
  kPacketGuestWrite,
  kPacketIdle,  // the stream waits or the ring is drained (OnStreamIdle)
  kPacketSync,  // the ring thread waits until everything before is done on the GPU and applied
  kPacketLightTable,
  kPacketLightSync,
  kPacketDrawWithRegisters,  // DrawPacket followed by (index, value) pairs
};
// DrawPacket::flags
enum : uint32_t {
  kDrawIsResolve = 1u << 0,
  kDrawMergedTile = 1u << 1,       // the first tile of merged predicated tiling (drawn over all of them)
  kDrawMergedFirstTile = 1u << 2,  // a resolve of that tile
  kDrawPrimitiveRestart = 1u << 3,
  kDrawClearCorners = 1u << 4,     // clear_corners holds Direct3D's clear rectangle
  kDrawClearColor = 1u << 5,       // clear_color holds its colour (the second fetch, 32_32_32_32_FLOAT)
};
// Everything a draw takes from guest memory and from the ring thread's state: its vertex, index and constant
// data are copied into the ring thread's stream blocks; the registers are the record thread's copy.
struct DrawPacket {
  PacketHeader header;
  CommandStream::Draw draw;
  ActiveShader vs, ps;
  uint32_t prim = 0;  // Xenos primitive type
  uint32_t flags = 0;
  uint32_t tiles_merge_count = 1;
  uint32_t rect_bottom = UINT32_MAX;  // RectListBottom of a new target
  float clear_corners[3][3] = {};     // x, y, z of the clear rectangle's vertices
  float clear_color[4] = {};          // the colour its pixel shader outputs (kDrawClearColor)
  float resolve_vertices[6] = {};     // the resolve rectangle's vertices (x, y)
  uint32_t memexport_window[2] = {};  // guest base, bytes of a memory export draw's window
  uint32_t binding_count = 0;
  uint32_t index_type = 0;  // 0: none (vkCmdDraw), 1: 16-bit, 2: 32-bit indices
  uint32_t index_count = 0;
  int32_t vertex_offset = 0;
  uint32_t first_vertex = 0;
  uint32_t vs_constants = 0, ps_constants = 0;  // offsets in `constants`
  gpu::BufferHandle constants{};
  gpu::BufferHandle index_buffer{};
  VkDeviceSize index_offset = 0;
  // Last: the queue carries only the binding_count used (a packet was ~520 bytes, half of them these two
  // arrays of 16, copied in and out for each of ~2800 draws a frame).
  struct Binding {
    gpu::BufferHandle buffer;
    VkDeviceSize offset;
  } bindings[16];
  // The bytes of the packet up to its last used binding.
  uint32_t UsedBytes() const {
    return uint32_t(reinterpret_cast<const uint8_t*>(&bindings[binding_count]) -
                    reinterpret_cast<const uint8_t*>(this));
  }
};
struct WordCopyPacket {
  PacketHeader header;
  CommandStream::Draw draw;
};
struct SwapPacket {
  PacketHeader header;
  rex::ui::Presenter* presenter;
  uint32_t frontbuffer, width, height, pad;
};
struct ValuePacket {  // interrupts (source, cpu), guest writes (address and endian, value), idle (flags)
  PacketHeader header;
  uint32_t a, b;
};

}  // namespace mw12::render
