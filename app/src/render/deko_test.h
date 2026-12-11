// MW12 renderer, deko3d backend D0: the self-test (deko_test.cpp, Horizon only).
#pragma once

#include <string>

namespace mw12::render {

// Draws a triangle through a deko3d device of its own with shaders from our NAK path and checks the pixels; the
// result as text for the log.
std::string RunDekoSelfTest();

// D2a (docs/d2-deko3d-backend.md): the same draw through DkContext and the seam's deko3d implementation (gpu::dk):
// two frames (different colours, so arenas and fences of two slots), a clear, a pipeline, uniforms, a readback and
// GPU timestamps; the result as text.
std::string RunDekoSeamTest();

}  // namespace mw12::render
