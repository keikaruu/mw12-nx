#include "cache_device.h"

#include <filesystem>
#include <memory>

#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/vfs.h>
#include <rex/logging.h>
#include <rex/runtime.h>

void MountCacheDevice(rex::Runtime* runtime) {
  if (!runtime || !runtime->file_system()) return;

  // <user data root>/guest_cache: next to saves, outside the game folder.
  const std::filesystem::path host_dir = runtime->user_data_root() / "guest_cache";
  std::error_code ec;
  std::filesystem::create_directories(host_dir, ec);
  if (ec) {
    REXLOG_ERROR("cache device: cannot create {}: {}", host_dir.string(), ec.message());
    return;
  }

  auto device = std::make_unique<rex::filesystem::HostPathDevice>("\\Device\\cache1", host_dir,
                                                                  /*read_only=*/false);
  if (!device->Initialize() || !runtime->file_system()->RegisterDevice(std::move(device))) {
    REXLOG_ERROR("cache device: failed to register \\Device\\cache1 -> {}", host_dir.string());
    return;
  }
  REXLOG_INFO("cache device: \\Device\\cache1 -> {}", host_dir.string());
}
