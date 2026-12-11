// MW12 renderer: the game's GPU-to-CPU signal, executed on the CPU.
//
// The game kicks its render jobs from the GPU: a vertex shader of the D3D library (in the executable)
// copies one dword from a vertex buffer into a memexport stream when the GPU reaches that point of the
// command stream; job threads poll that memory, and the command stream later waits (WAIT_REG_MEM) for
// what those jobs write back. Executed here, the copy happens the moment the draw is read, without a
// GPU round trip.

#pragma once

#include <cstdint>

#include "command_stream.h"

namespace mw12::render {

// True if this vertex shader microcode (as IM_LOAD reads it: guest byte order) is the word-copy shader.
bool IsMemexportWordCopy(const uint32_t* guest_code, uint32_t dword_count);
// The guest memory (physical) the word copy reads (its source buffer) and writes (the export stream): false when
// the draw would not run.
bool MemexportWordCopyRanges(const uint32_t* registers, uint32_t& source, uint32_t& source_length, uint32_t& dest,
                             uint32_t& dest_length);

// Executes a draw of the word-copy shader with the current register state. Returns the number of dwords
// written.
uint32_t ExecuteMemexportWordCopy(rex::memory::Memory* memory, const uint32_t* registers,
                                  const CommandStream::Draw& draw);

}  // namespace mw12::render
