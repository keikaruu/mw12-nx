// MW12 renderer: in-game A/B benchmark (--mw12_bench). See bench.cpp.
#pragma once

#include <cstdint>

namespace mw12::render {

// Starts the benchmark if mw12_bench names a plan: on the console the profiler drives its periods (10 s report
// periods), elsewhere a thread of its own.
void BenchStart();
// Every swap (ring thread): frame times and the GPU time for the running phase; the 3D scene starts the plan.
void BenchOnSwap(uint64_t heavy_frames, uint64_t gpu_busy_ns);

}  // namespace mw12::render
