// Translates the game's shader containers (tools/shaders/extract_mw12.py) to HLSL with XenosRecomp.
//
//   mw12_hlsl <container folder> <output folder> <shader_common.h>
//
// MW12 (2012) uses the container layout XenosRecomp expects (signature 0x102A11xx), so the containers go
// to the translator as they are. dxc.exe compiles the HLSL to SPIR-V afterwards (tools/shaders/build_library.sh).

#include "XenosRecomp/shader_recompiler.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> ReadAll(const std::filesystem::path& path) {
  std::vector<uint8_t> data;
  FILE* f = std::fopen(path.string().c_str(), "rb");
  if (!f) {
    return data;
  }
  std::fseek(f, 0, SEEK_END);
  const long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size > 0) {
    data.resize(size_t(size));
    if (std::fread(data.data(), 1, data.size(), f) != data.size()) {
      data.clear();
    }
  }
  std::fclose(f);
  return data;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 4) {
    std::printf("usage: mw12_hlsl <container folder> <output folder> <shader_common.h>\n");
    return 1;
  }
  const std::filesystem::path input = argv[1];
  const std::filesystem::path output = argv[2];
  const std::vector<uint8_t> common = ReadAll(argv[3]);
  if (common.empty()) {
    std::printf("cannot read %s\n", argv[3]);
    return 1;
  }
  const std::string_view include(reinterpret_cast<const char*>(common.data()), common.size());
  std::filesystem::create_directories(output);

  size_t total = 0, ok = 0, failed = 0;
  for (const auto& entry : std::filesystem::directory_iterator(input)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".bin") {
      continue;
    }
    ++total;
    const std::string name = entry.path().filename().string();
    const std::vector<uint8_t> data = ReadAll(entry.path());
    uint32_t flags = 0;
    if (data.size() >= 4) {
      std::memcpy(&flags, data.data(), 4);
      flags = __builtin_bswap32(flags);
    }
    if ((flags & 0xFFFFFF00u) != 0x102A1100u) {
      std::printf("  %s: unknown signature 0x%08X\n", name.c_str(), flags);
      ++failed;
      continue;
    }
    ShaderRecompiler recompiler;
    try {
      recompiler.recompile(data.data(), include);
    } catch (const std::exception& error) {
      std::printf("  %s: rejected: %s\n", name.c_str(), error.what());
      ++failed;
      continue;
    }
    if (recompiler.out.empty()) {
      std::printf("  %s: no output\n", name.c_str());
      ++failed;
      continue;
    }
    if (!recompiler.vertexFetchAddresses.empty()) {
      // <name>.vfetch: the vertex fetch instruction addresses, one per line (see shader_recompiler.h).
      std::filesystem::path list = output / entry.path().filename();
      list.replace_extension(".vfetch");
      if (FILE* f = std::fopen(list.string().c_str(), "wb")) {
        for (uint32_t address : recompiler.vertexFetchAddresses) {
          std::fprintf(f, "%u\n", address);
        }
        std::fclose(f);
      }
    }
    std::filesystem::path target = output / entry.path().filename();
    target.replace_extension(".hlsl");
    FILE* f = std::fopen(target.string().c_str(), "wb");
    if (f && std::fwrite(recompiler.out.data(), 1, recompiler.out.size(), f) == recompiler.out.size() &&
        std::fclose(f) == 0) {
      ++ok;
    } else {
      if (f) {
        std::fclose(f);
      }
      std::printf("  %s: cannot write %s\n", name.c_str(), target.string().c_str());
      ++failed;
    }
  }
  std::printf("%zu shaders: %zu translated, %zu failed\n", total, ok, failed);
  return total && ok == total ? 0 : 2;
} catch (const std::exception& error) {
  std::fprintf(stderr, "error: %s\n", error.what());
  return 1;
}
