// MW12 renderer: the offline shader library (tools/shaders, mw12_shaders.bin) and the identification of
// the microcode the game loads into the GPU.
//
// A pixel shader is found by its microcode. A vertex shader is found by its microcode with the words of
// its vertex fetch instructions ignored: D3D rewrites those (format, offset, swizzle) for the vertex
// declaration when it binds the shader. The translated vertex shaders read one input per fetch
// instruction; VertexFetches() decodes the fetches the game actually runs, which set up those inputs.

#pragma once

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace mw12::render {

class ShaderLibrary {
 public:
  struct Shader {
    uint32_t type = 0;  // 0 vertex, 1 pixel
    uint64_t resource_id = 0;
    std::vector<uint32_t> code;            // microcode dwords (values)
    std::vector<uint32_t> vertex_fetches;  // instruction addresses (3-dword units)
    std::vector<uint32_t> spirv;
    bool memexport = false;  // writes guest memory (eA/eM): uses descriptor set 5
    uint32_t texture_slots = 0;  // texture fetch constants (bit per slot 0..31) its microcode reads
    // The float constants it reads: [constant_first, constant_end) (the constant table's declarations, arrays
    // addressed relatively included, and every register the microcode names).
    uint32_t constant_first = 0, constant_end = 256;
  };

  // One vertex fetch instruction as the GPU runs it.
  struct VertexFetch {
    uint32_t fetch_constant;  // 0..95: registers 0x4800 + 2 * index
    uint32_t format;          // xenos::VertexFormat
    uint32_t stride_dwords;
    int32_t offset_dwords;
    uint32_t dst_swizzle;     // 12 bits
    bool is_signed;
    bool is_integer;          // NumFormat=integer (not normalized)
    int32_t exp_adjust;
  };

  bool Load(const std::filesystem::path& path);
  bool loaded() const { return !shaders_.empty(); }
  size_t size() const { return shaders_.size(); }

  // The library shader for microcode loaded by IM_LOAD (guest byte order), or nullptr. Thread-safe;
  // results are cached by the microcode's hash.
  const Shader* Find(uint32_t type, const uint32_t* guest_code, uint32_t dword_count);

  // The vertex fetches of a vertex shader's run-time microcode (guest byte order), in the order of the
  // library shader's inputs.
  // The float constants a run-time microcode (guest byte order) reads, literals included: [first, end), the whole
  // 256 when one is addressed relatively.
  static void MicrocodeConstantRange(const uint32_t* guest_code, uint32_t dword_count, uint32_t& first,
                                     uint32_t& end, uint32_t& gap_begin, uint32_t& gap_end, uint64_t& skip);
  static void VertexFetches(const Shader& shader, const uint32_t* guest_code, uint32_t dword_count,
                            std::vector<VertexFetch>& out);

  struct Stats {
    uint64_t vertex_found = 0, vertex_unknown = 0, pixel_found = 0, pixel_unknown = 0;
  };
  Stats stats() const;

 private:
  std::vector<Shader> shaders_;
  std::unordered_map<uint64_t, std::vector<uint32_t>> pixel_by_hash_;
  std::unordered_map<uint32_t, std::vector<uint32_t>> vertex_by_size_;
  std::unordered_map<uint64_t, uint32_t> internal_by_hash_;  // run-time microcode hash -> index
  mutable std::mutex mutex_;
  std::unordered_map<uint64_t, int32_t> found_;  // run-time code hash (with the type) -> index or -1
  Stats stats_;
};

}  // namespace mw12::render
