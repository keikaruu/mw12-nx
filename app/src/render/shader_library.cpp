// MW12 renderer: the offline shader library (see shader_library.h).

#include "shader_library.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <rex/logging.h>

namespace mw12::render {

namespace {

uint64_t HashWords(const uint32_t* words, uint32_t count, uint64_t seed) {
  uint64_t hash = 14695981039346656037ull ^ seed;
  for (uint32_t i = 0; i < count; ++i) {
    hash = (hash ^ words[i]) * 1099511628211ull;
  }
  return hash;
}

template <typename T>
bool Read(const std::vector<uint8_t>& data, size_t& at, T& value) {
  if (at + sizeof(T) > data.size()) {
    return false;
  }
  std::memcpy(&value, data.data() + at, sizeof(T));
  at += sizeof(T);
  return true;
}

// Whether a SPIR-V module declares a resource in descriptor set `set` (OpDecorate DescriptorSet).
bool SpirvUsesSet(const std::vector<uint32_t>& spirv, uint32_t set) {
  for (size_t at = 5; at < spirv.size();) {
    const uint32_t word_count = spirv[at] >> 16, opcode = spirv[at] & 0xFFFF;
    if (!word_count) {
      break;
    }
    if (opcode == 71 /* OpDecorate */ && word_count >= 4 && at + 3 < spirv.size() &&
        spirv[at + 2] == 34 /* DescriptorSet */ && spirv[at + 3] == set) {
      return true;
    }
    at += word_count;
  }
  return false;
}

// The texture fetch constants a shader's microcode reads (bit per slot): the texture fetch instructions
// of its exec clauses. Control flow instructions are 48 bits, packed two per 3 dwords, and end where the
// first clause's instructions begin.
uint32_t TextureSlots(const std::vector<uint32_t>& code) {
  uint32_t slots = 0;
  size_t cf_end = code.size();
  for (size_t i = 0; i + 2 < code.size() && i < cf_end; i += 3) {
    const uint64_t pair[2] = {code[i] | (uint64_t(code[i + 1] & 0xFFFF) << 32),
                              (code[i + 1] >> 16) | (uint64_t(code[i + 2]) << 16)};
    for (const uint64_t cf : pair) {
      const uint32_t opcode = uint32_t(cf >> 44) & 0xF;
      // exec, exec_end, cond_exec(_end), cond_exec_pred(_end), cond_exec_pred_clean(_end)
      if (!((opcode >= 1 && opcode <= 6) || opcode == 13 || opcode == 14)) {
        continue;
      }
      const uint32_t address = uint32_t(cf) & 0xFFF;
      const uint32_t count = uint32_t(cf >> 12) & 7;
      uint32_t sequence = uint32_t(cf >> 16) & 0xFFF;
      cf_end = std::min<size_t>(cf_end, size_t(address) * 3);
      for (uint32_t k = 0; k < count; ++k, sequence >>= 2) {
        const size_t at = size_t(address + k) * 3;
        if (!(sequence & 1) || at >= code.size()) {
          continue;  // ALU
        }
        // Fetch: texture fetch (1) and the texture queries (16-19) name a fetch constant.
        const uint32_t fetch_opcode = code[at] & 0x1F;
        if (fetch_opcode == 1 || (fetch_opcode >= 16 && fetch_opcode <= 19)) {
          slots |= 1u << ((code[at] >> 20) & 0x1F);
        }
      }
    }
  }
  return slots;
}

// The float constant registers a shader's microcode names in the constant operands of its ALU instructions,
// [first, end), and whether one is addressed through a0 / aL (then the array it indexes, in the constant table,
// bounds what it reads). The translated shader reads exactly these (XenosRecomp names each register an
// instruction reads).
void ConstantRange(const std::vector<uint32_t>& code, uint32_t& first, uint32_t& end, bool& relative_any, bool* occupied = nullptr) {
  // Operands each vector opcode reads (the SDK's kAluVectorOpcodeInfos).
  static constexpr uint8_t kVectorOperands[32] = {2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 3, 3, 3, 3, 2,
                                                  2, 3, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0};
  first = 256;
  end = 0;
  relative_any = false;
  size_t cf_end = code.size();
  for (size_t i = 0; i + 2 < code.size() && i < cf_end; i += 3) {
    const uint64_t pair[2] = {code[i] | (uint64_t(code[i + 1] & 0xFFFF) << 32),
                              (code[i + 1] >> 16) | (uint64_t(code[i + 2]) << 16)};
    for (const uint64_t cf : pair) {
      const uint32_t opcode = uint32_t(cf >> 44) & 0xF;
      if (!((opcode >= 1 && opcode <= 6) || opcode == 13 || opcode == 14)) {
        continue;
      }
      const uint32_t address = uint32_t(cf) & 0xFFF;
      const uint32_t count = uint32_t(cf >> 12) & 7;
      uint32_t sequence = uint32_t(cf >> 16) & 0xFFF;
      cf_end = std::min<size_t>(cf_end, size_t(address) * 3);
      for (uint32_t k = 0; k < count; ++k, sequence >>= 2) {
        const size_t at = size_t(address + k) * 3;
        if ((sequence & 1) || at + 2 >= code.size()) {
          continue;  // fetch
        }
        // ALU (the SDK's ucode.h AluInstruction): word 1 bits 30-31 the constants' relative addressing, word 2
        // the operand registers (src1 16-23, src2 8-15, src3 0-7), the vector opcode (24-28) and whether each
        // operand is a temporary (src1 31, src2 30, src3 29); word 0 bits 26-31 the scalar opcode.
        const uint32_t w0 = code[at], w1 = code[at + 1], w2 = code[at + 2];
        const bool relative = (w1 >> 30) != 0;
        if (occupied) {
          if (relative) std::fill_n(occupied,256,true);
          for(unsigned j=0;j<3;++j) if (!(w2 & (1u<<(31-j))))
            occupied[(w2>>(16-8*j))&255]=true;
        }
        const auto use = [&](uint32_t reg) {
          if(occupied) occupied[reg]=true;
          first = std::min(first, reg);
          end = std::max(end, reg + 1);
          relative_any |= relative;
        };
        const uint32_t vector_operands = kVectorOperands[(w2 >> 24) & 0x1F];
        for (uint32_t operand = 0; operand < vector_operands; ++operand) {
          if (!((w2 >> (31 - operand)) & 1)) {
            use((w2 >> (16 - 8 * operand)) & 0xFF);
          }
        }
        const uint32_t scalar = w0 >> 26;
        if (scalar >= 42 && scalar <= 47) {
          use(w2 & 0xFF);  // mulsc / addsc / subsc: a constant and a temporary
        } else if (scalar != 33 && scalar != 41 && scalar < 50 && !((w2 >> 29) & 1)) {
          use(w2 & 0xFF);
        }
      }
    }
  }
  if (end <= first) {
    first = end = 0;
  }
}

}  // namespace

bool ShaderLibrary::Load(const std::filesystem::path& path) {
  std::vector<uint8_t> data;
  if (FILE* f = std::fopen(path.string().c_str(), "rb")) {
    std::fseek(f, 0, SEEK_END);
    data.resize(size_t(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    const bool ok = std::fread(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    if (!ok) {
      data.clear();
    }
  }
  if (data.size() < 16 || std::memcmp(data.data(), "MW12SHDR", 8) != 0) {
    REXLOG_ERROR("[mw12r] shader library {}: missing or not a library", path.string());
    return false;
  }
  size_t at = 8;
  uint32_t version = 0, count = 0;
  Read(data, at, version);
  Read(data, at, count);
  if (version != 1 && version != 2) {
    REXLOG_ERROR("[mw12r] shader library {}: version {}", path.string(), version);
    return false;
  }
  shaders_.resize(count);
  uint32_t memexport_count = 0, internal_count = 0, relative_count = 0;
  uint64_t extent_sum = 0;
  for (uint32_t i = 0; i < count; ++i) {
    Shader& shader = shaders_[i];
    uint32_t code_dwords = 0, fetch_count = 0, spirv_bytes = 0, window = 0xFFFFFFFF;
    if (!Read(data, at, shader.type) || !Read(data, at, shader.resource_id) ||
        !Read(data, at, code_dwords) || !Read(data, at, fetch_count) || !Read(data, at, spirv_bytes) ||
        (version >= 2 && !Read(data, at, window)) ||
        at + size_t(code_dwords) * 4 + size_t(fetch_count) * 4 + spirv_bytes > data.size()) {
      REXLOG_ERROR("[mw12r] shader library {}: truncated at shader {}", path.string(), i);
      shaders_.clear();
      return false;
    }
    shader.code.resize(code_dwords);
    std::memcpy(shader.code.data(), data.data() + at, size_t(code_dwords) * 4);
    at += size_t(code_dwords) * 4;
    shader.vertex_fetches.resize(fetch_count);
    std::memcpy(shader.vertex_fetches.data(), data.data() + at, size_t(fetch_count) * 4);
    at += size_t(fetch_count) * 4;
    shader.spirv.resize(spirv_bytes / 4);
    std::memcpy(shader.spirv.data(), data.data() + at, spirv_bytes);
    at += (spirv_bytes + 3) & ~size_t(3);
    shader.memexport = SpirvUsesSet(shader.spirv, 5);
    shader.texture_slots = TextureSlots(shader.code);
    // The float constants it reads: the registers its constant table declares (packed by
    // tools/shaders/pack_library.py), arrays addressed relatively included. Registers the microcode names outside
    // them are the shader's literals (c252-c255 mostly), which the translation keeps in the shader. Without the
    // table: the microcode's registers, all of them with relative addressing.
    uint32_t first = 0, end = 0;
    if (window != 0xFFFFFFFF) {
      first = window & 0xFFFF;
      end = std::max(window >> 16, first);
    } else {
      bool relative = false;
      ConstantRange(shader.code, first, end, relative);
      if (relative || shader.code.empty()) {
        first = 0;
        end = 256;
      }
    }
    shader.constant_first = first;
    shader.constant_end = std::min(end, 256u);
    memexport_count += shader.memexport;
    extent_sum += shader.constant_end - shader.constant_first;
    relative_count += shader.constant_end - shader.constant_first >= 256;
    if (shader.type & 0x200) {
      // Direct3D's internal shaders: matched by the hash of their run-time microcode.
      shader.type &= 1;
      internal_by_hash_[shader.resource_id] = i;
      ++internal_count;
    } else if (shader.type == 1) {
      pixel_by_hash_[HashWords(shader.code.data(), code_dwords, 1)].push_back(i);
    } else {
      vertex_by_size_[code_dwords].push_back(i);
    }
  }
  REXLOG_INFO("[mw12r] shader library {}: {} shaders ({} Direct3D internal), {} with memory export; float constants "
              "read: {} registers on average, {} shaders read all of them",
              path.string(), count, internal_count, memexport_count, count ? extent_sum / count : 0, relative_count);
  return true;
}

const ShaderLibrary::Shader* ShaderLibrary::Find(uint32_t type, const uint32_t* guest_code,
                                                 uint32_t dword_count) {
  std::vector<uint32_t> code(dword_count);
  for (uint32_t i = 0; i < dword_count; ++i) {
    code[i] = __builtin_bswap32(guest_code[i]);
  }
  const uint64_t hash = HashWords(code.data(), dword_count, type);
  std::lock_guard<std::mutex> lock(mutex_);
  if (auto it = found_.find(hash); it != found_.end()) {
    return it->second >= 0 ? &shaders_[it->second] : nullptr;
  }
  int32_t result = -1;
  if (auto it = internal_by_hash_.find(hash); it != internal_by_hash_.end() && shaders_[it->second].type == type) {
    result = int32_t(it->second);
  } else if (type == 1) {
    if (auto it = pixel_by_hash_.find(HashWords(code.data(), dword_count, 1)); it != pixel_by_hash_.end()) {
      for (uint32_t index : it->second) {
        if (shaders_[index].code == code) {
          result = int32_t(index);
          break;
        }
      }
    }
  } else if (auto it = vertex_by_size_.find(dword_count); it != vertex_by_size_.end()) {
    // Every word outside the candidate's vertex fetches must match. Candidates that differ only in
    // their fetches translate to the same shader (the fetches come from the run-time instructions).
    for (uint32_t index : it->second) {
      const Shader& shader = shaders_[index];
      std::vector<bool> fetch_word(dword_count, false);
      for (uint32_t address : shader.vertex_fetches) {
        for (uint32_t k = 0; k < 3 && address * 3 + k < dword_count; ++k) {
          fetch_word[address * 3 + k] = true;
        }
      }
      bool match = true;
      for (uint32_t i = 0; i < dword_count && match; ++i) {
        match = fetch_word[i] || shader.code[i] == code[i];
      }
      if (match) {
        result = int32_t(index);
        break;
      }
    }
  }
  found_.emplace(hash, result);
  if (type == 1) {
    ++(result >= 0 ? stats_.pixel_found : stats_.pixel_unknown);
  } else {
    ++(result >= 0 ? stats_.vertex_found : stats_.vertex_unknown);
  }
  if (result < 0) {
    REXLOG_WARN("[mw12r] {} shader not in the library: {} dwords, hash {:016X}",
                type == 1 ? "pixel" : "vertex", dword_count, hash);
  }
  return result >= 0 ? &shaders_[result] : nullptr;
}

void ShaderLibrary::MicrocodeConstantRange(const uint32_t* guest_code, uint32_t dword_count, uint32_t& first,
                                           uint32_t& end, uint32_t& gap_begin, uint32_t& gap_end, uint64_t& skip) {
  std::vector<uint32_t> code(dword_count);
  for (uint32_t i = 0; i < dword_count; ++i) {
    code[i] = __builtin_bswap32(guest_code[i]);
  }
  bool relative = false;
  first = end = 0;
  bool occupied[256]{};
  ConstantRange(code, first, end, relative, occupied);
  skip=0;
  if(!relative && first<end && end<=256 && code.size()%3==0){
    // Retain the three largest interior holes, each >=128 bytes.
    uint32_t widths[3]{};uint64_t masks[3]{};
    for(uint32_t pos=first;pos<end;){
      if(occupied[pos]){++pos;continue;}
      uint32_t lo=pos;
      while(pos<end && !occupied[pos])++pos;
      lo=(lo+3)/4;uint32_t hi=pos/4;
      if(hi<lo+2)continue;
      unsigned j=0;for(unsigned k=1;k<3;k++)if(widths[k]<widths[j])j=k;
      if(hi-lo>widths[j]){widths[j]=hi-lo;masks[j]=(UINT64_MAX<<lo)&(UINT64_MAX>>(64-hi));}
    }
    skip=masks[0]|masks[1]|masks[2];
  }
  gap_begin=gap_end=0;
  if (!relative && first < end && end <= 256 && code.size()%3==0) {
    for(uint32_t pos=first;pos<end;){
      if(occupied[pos]){++pos;continue;}
      uint32_t lo=pos;
      while(pos<end && !occupied[pos])++pos;
      lo=(lo+3u)&~3u;
      uint32_t hi=pos&~3u;
      if(hi>=lo+32 && hi-lo>gap_end-gap_begin){gap_begin=lo;gap_end=hi;}
    }
  }
  if (relative || code.empty()) {
    first = 0;
    end = 256;
  }
  end = std::min(end, 256u);
}

void ShaderLibrary::VertexFetches(const Shader& shader, const uint32_t* guest_code,
                                  uint32_t dword_count, std::vector<VertexFetch>& out) {
  out.clear();
  uint32_t full_constant = 0, full_stride = 0;
  for (uint32_t address : shader.vertex_fetches) {
    if (address * 3 + 2 >= dword_count) {
      break;
    }
    const uint32_t w0 = __builtin_bswap32(guest_code[address * 3]);
    const uint32_t w1 = __builtin_bswap32(guest_code[address * 3 + 1]);
    const uint32_t w2 = __builtin_bswap32(guest_code[address * 3 + 2]);
    VertexFetch fetch;
    const bool mini = (w1 >> 30) & 1;
    if (!mini) {
      // const_index * 3 + const_index_sel: the vertex fetch constant (3 per texture fetch slot).
      full_constant = ((w0 >> 20) & 0x1F) * 3 + ((w0 >> 25) & 0x3);
      full_stride = w2 & 0xFF;
    }
    // A mini fetch reads the same buffer as the full fetch before it, with its own offset and format.
    fetch.fetch_constant = full_constant;
    fetch.stride_dwords = full_stride;
    fetch.offset_dwords = int32_t(w2 << 1) >> 9;  // bits 8-30, signed
    // Word 1 as the SDK's ucode.h has it: 0-11 destination swizzle, 12 signed (fomat_comp_all), 13
    // integer (num_format_all), 14 signed fraction mode, 16-21 format, 24-29 exp_adjust, 30 mini fetch.
    fetch.dst_swizzle = w1 & 0xFFF;
    fetch.is_integer = (w1 >> 13) & 1;
    fetch.is_signed = (w1 >> 12) & 1;
    fetch.format = (w1 >> 16) & 0x3F;
    fetch.exp_adjust = int32_t(w1 << 2) >> 26;  // bits 24-29, signed
    out.push_back(fetch);
  }
}

ShaderLibrary::Stats ShaderLibrary::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

}  // namespace mw12::render
