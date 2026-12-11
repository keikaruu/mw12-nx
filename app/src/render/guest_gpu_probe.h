// MW12 renderer (Switch, deko3d): can the GPU read guest memory where it lies, without a CPU copy? A one-off probe
// for the single-decode plan (docs/single-decode-plan.md), started by the live cvar mw12_guest_gpu_probe.
#pragma once

#include <cstdint>
#include <string>

namespace rex::memory {
class Memory;
}

namespace mw12::render {

// Maps 64 KB (and 2 MB) of committed guest memory at guest physical `address` into the GPU through each host alias of
// it (the window view the game uses, the chunk's shadow alias), copies it on the GPU into a block of its own and
// compares, and times the CPU cache flush the GPU reads would need. The result as text for the log. Runs on the
// calling thread with a deko3d device of its own; touches nothing of the renderer's.
std::string RunGuestGpuProbe(rex::memory::Memory* memory, uint32_t address);

}  // namespace mw12::render
