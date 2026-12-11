// MW12 renderer: the app's own graphics system (docs/mw12-renderer.md).

#pragma once

#include <memory>

namespace rex::system {
class IGraphicsSystem;
}

namespace mw12::render {

// True with --mw12_renderer: the game's GPU commands go to this app's renderer instead of the SDK's
// Xenos emulation plugin.
bool Enabled();

std::unique_ptr<rex::system::IGraphicsSystem> CreateGraphicsSystem();

// Guest frames (swaps the ring thread has parsed) so far: the debug overlay's FPS (L+R+Up on the Switch). The
// system overlays' counters see nothing of this renderer (it presents through libnx's NWindow, not NVN).
uint64_t SwapCount();

}  // namespace mw12::render
