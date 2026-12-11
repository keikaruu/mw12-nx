// MW12 renderer: shader statistics and machine code from the driver (see shader_stats.h).

#include "shader_stats.h"

#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>

#include "vk_context.h"

REXCVAR_DEFINE_INT32(mw12_shader_stats, 0, "MW12",
                     "MW12 renderer: 1 = every new pipeline is compiled without the pipeline cache and the driver's "
                     "statistics of its shaders (instructions, static cycles, registers, warps per SM, spills) go to "
                     "shader_stats/shader_stats.txt next to the pipeline cache; 2 = also each shader's machine code "
                     "once. Needs vulkan_pipeline_executable_info = true");

namespace mw12::render {

namespace {

struct Functions {
  PFN_vkGetPipelineExecutablePropertiesKHR properties = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR statistics = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR representations = nullptr;
};

const Functions& Load(const VkContext& vk) {
  static Functions functions;
  static std::once_flag once;
  std::call_once(once, [&] {
    const auto get = vk.vulkan_device()->vulkan_instance()->functions().vkGetDeviceProcAddr;
    functions.properties = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        get(vk.device(), "vkGetPipelineExecutablePropertiesKHR"));
    functions.statistics = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        get(vk.device(), "vkGetPipelineExecutableStatisticsKHR"));
    functions.representations = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        get(vk.device(), "vkGetPipelineExecutableInternalRepresentationsKHR"));
  });
  return functions;
}

std::string Value(const VkPipelineExecutableStatisticKHR& s) {
  switch (s.format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
      return s.value.b32 ? "yes" : "no";
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
      return fmt::format("{}", s.value.i64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
      return fmt::format("{}", s.value.u64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
      return fmt::format("{:g}", s.value.f64);
    default:
      return "?";
  }
}

std::string Stage(VkShaderStageFlags stages) {
  if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) return "fs";
  if (stages & VK_SHADER_STAGE_GEOMETRY_BIT) return "gs";
  if (stages & VK_SHADER_STAGE_VERTEX_BIT) return "vs";
  return fmt::format("stage{:X}", stages);
}

}  // namespace

int ShaderStatsMode(const VkContext& vk) {
  const int mode = REXCVAR_GET(mw12_shader_stats);
  if (mode <= 0) {
    return 0;
  }
  if (!vk.vulkan_device()->extensions().ext_KHR_pipeline_executable_properties || !Load(vk).properties ||
      !Load(vk).statistics) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      REXLOG_WARN("[mw12r] mw12_shader_stats: the device has no pipelineExecutableInfo (set "
                  "vulkan_pipeline_executable_info = true)");
    }
    return 0;
  }
  return mode;
}

VkPipelineCreateFlags ShaderStatsFlags(int mode) {
  VkPipelineCreateFlags flags = 0;
  if (mode >= 1) flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  if (mode >= 2) flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  return flags;
}

void WriteShaderStats(const VkContext& vk, VkPipeline pipeline, uint64_t vertex_hash, uint64_t pixel_hash,
                      uint32_t spec_constants, uint32_t variant, int mode, const std::filesystem::path& folder) {
  const Functions& f = Load(vk);
  const VkDevice device = vk.device();
  VkPipelineInfoKHR pipeline_info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  pipeline_info.pipeline = pipeline;
  uint32_t count = 0;
  if (f.properties(device, &pipeline_info, &count, nullptr) != VK_SUCCESS || !count) {
    return;
  }
  std::vector<VkPipelineExecutablePropertiesKHR> executables(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  if (f.properties(device, &pipeline_info, &count, executables.data()) != VK_SUCCESS) {
    return;
  }

  static std::mutex mutex;
  static std::set<std::tuple<std::string, uint64_t, uint32_t, uint32_t>> written;
  static bool folder_made = false;
  std::lock_guard lock(mutex);
  std::error_code error;
  if (!folder_made) {
    folder_made = true;
    std::filesystem::create_directories(folder, error);
  }
  std::ofstream lines(folder / "shader_stats.txt", std::ios::app);
  for (uint32_t i = 0; i < count; ++i) {
    const std::string stage = Stage(executables[i].stages);
    const uint64_t hash = stage == "fs" ? pixel_hash : stage == "vs" ? vertex_hash : 0;
    VkPipelineExecutableInfoKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    executable.pipeline = pipeline;
    executable.executableIndex = i;
    std::string line = fmt::format("{} {:016X} spec {:08X} variant {:08X} vs {:016X} ps {:016X} subgroup {}", stage,
                                   hash, spec_constants, variant, vertex_hash, pixel_hash,
                                   executables[i].subgroupSize);
    uint32_t stat_count = 0;
    if (f.statistics(device, &executable, &stat_count, nullptr) == VK_SUCCESS && stat_count) {
      std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count,
                                                          {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
      if (f.statistics(device, &executable, &stat_count, stats.data()) == VK_SUCCESS) {
        for (uint32_t s = 0; s < stat_count; ++s) {
          line += fmt::format(" | {}={}", stats[s].name, Value(stats[s]));
        }
      }
    }
    lines << line << '\n';

    if (mode < 2 || !f.representations || !written.emplace(stage, hash, spec_constants, variant).second) {
      continue;
    }
    uint32_t ir_count = 0;
    if (f.representations(device, &executable, &ir_count, nullptr) != VK_SUCCESS || !ir_count) {
      continue;
    }
    std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
        ir_count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
    if (f.representations(device, &executable, &ir_count, irs.data()) != VK_SUCCESS) {
      continue;
    }
    std::vector<std::vector<char>> texts(ir_count);
    for (uint32_t r = 0; r < ir_count; ++r) {
      texts[r].resize(irs[r].dataSize + 1);
      irs[r].pData = texts[r].data();
    }
    const VkResult result = f.representations(device, &executable, &ir_count, irs.data());
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      continue;
    }
    std::ofstream code(folder / fmt::format("{}_{:016X}_{:08X}_{:08X}.txt", stage, hash, spec_constants, variant));
    code << line << '\n';
    for (uint32_t r = 0; r < ir_count; ++r) {
      code << "==== " << irs[r].name << " (" << irs[r].description << ")\n";
      if (irs[r].isText) {
        code.write(texts[r].data(), std::streamsize(std::strlen(texts[r].data())));
        code << '\n';
      } else {
        code << "(binary, " << irs[r].dataSize << " bytes)\n";
      }
    }
  }
}

}  // namespace mw12::render
