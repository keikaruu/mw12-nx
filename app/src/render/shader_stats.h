// MW12 renderer: the driver's statistics and machine code of each pipeline's shaders
// (VK_KHR_pipeline_executable_properties), to optimise the shaders for the console's GPU (NAK on Maxwell).
#pragma once

#include <cstdint>
#include <filesystem>

#include <rex/ui/vulkan/api.h>

namespace mw12::render {

class VkContext;

// 0: off; 1: statistics; 2: statistics and each shader's machine code (mw12_shader_stats, when the device has
// pipelineExecutableInfo: vulkan_pipeline_executable_info).
int ShaderStatsMode(const VkContext& vk);

// The VkPipelineCreateFlags a pipeline needs for that mode.
VkPipelineCreateFlags ShaderStatsFlags(int mode);

// One line per executable (shader stage) in <folder>/shader_stats.txt and, with mode 2, the machine code of each
// (stage, shader, specialisation, variant) once in <folder>/<stage>_<hash>_<spec>_<variant>.txt; the variant is a
// hash of the other specialisation constants. Thread-safe.
void WriteShaderStats(const VkContext& vk, VkPipeline pipeline, uint64_t vertex_hash, uint64_t pixel_hash,
                      uint32_t spec_constants, uint32_t variant, int mode, const std::filesystem::path& folder);

}  // namespace mw12::render
