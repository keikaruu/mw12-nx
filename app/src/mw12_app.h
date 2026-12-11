// mw12 - ReXGlue Recompiled Project
//
// Customize your app by overriding virtual hooks from rex::ReXApp.

#pragma once

#include <chrono>

#include <rex/rex_app.h>

#include "cache_device.h"
#include "crash_trace.h"
#include "image_dump.h"
#include "kthread_clock.h"
#include "render/gpu_system.h"

class Mw12App : public rex::ReXApp {
 public:
  using rex::ReXApp::ReXApp;

  static std::unique_ptr<rex::ui::WindowedApp> Create(
      rex::ui::WindowedAppContext& ctx) {
    return std::unique_ptr<Mw12App>(new Mw12App(ctx, "mw12",
        PPCImageConfig));
  }

  // Override virtual hooks for customization:
  // void OnPostInitLogging() override {}
  void OnPreSetup(rex::RuntimeConfig& config) override {
    // --mw12_renderer: the game-specific renderer instead of the Xenos emulation plugin.
    if (mw12::render::Enabled()) {
      config.graphics = mw12::render::CreateGraphicsSystem();
    }
  }
  // void OnLoadXexImage(std::string& xex_image) override {}
  // void OnPostLoadXexImage() override {}
  void OnPostSetup() override {
    StartImageDumpIfRequested(runtime());
    InstallCrashTraceIfRequested(runtime());
    MountCacheDevice(runtime());
    StartStackSamplerIfRequested(runtime());
    StartWatchIfRequested(runtime());
    StartKThreadClock(runtime());
    // The debug overlay's guest FPS (L+R+Up on the Switch, F3 on the PC): the renderer's swaps, over half seconds.
    if (mw12::render::Enabled()) {
      SetGuestFrameStats([]() {
        static auto last_time = std::chrono::steady_clock::now();
        static uint64_t last_count = mw12::render::SwapCount();
        static rex::ui::FrameStats stats;
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last_time).count();
        const uint64_t count = mw12::render::SwapCount();
        if (seconds >= 0.5) {
          const double frames = double(count - last_count);
          stats.fps = frames / seconds;
          stats.frame_time_ms = frames > 0 ? seconds * 1000.0 / frames : 0.0;
          last_time = now;
          last_count = count;
        }
        stats.frame_count = count;
        return stats;
      });
    }
  }
  // void OnCreateDialogs(rex::ui::ImGuiDrawer* drawer) override {}
  // std::unique_ptr<rex::ui::ImGuiDialog> CreateAchievementsOverlay() override;
  // std::unique_ptr<rex::ui::AchievementNotificationDialog>
  // CreateAchievementNotificationDialog() override;
  // void OnConfigurePaths(rex::PathConfig& paths) override {}
};
