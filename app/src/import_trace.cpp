#include "import_trace.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

struct Config {
  bool enabled = false;
  FILE* out = nullptr;
  std::vector<std::string> prefixes;  // empty = default set
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
};

Config& Cfg() {
  static Config c = [] {
    Config cfg;
    // MW12_TRACE_IMPORTS="<file>[;Prefix,Prefix,...]"
    const char* spec = std::getenv("MW12_TRACE_IMPORTS");
    if (spec && *spec) {
      std::string s(spec);
      std::string path = s;
      std::string pre;
      if (auto sc = s.find(';'); sc != std::string::npos) {
        path = s.substr(0, sc);
        pre = s.substr(sc + 1);
      }
      cfg.out = std::fopen(path.c_str(), "w");
      cfg.enabled = cfg.out != nullptr;
      size_t p = 0;
      while (p < pre.size()) {
        size_t e = pre.find(',', p);
        if (e == std::string::npos) e = pre.size();
        if (e > p) cfg.prefixes.push_back(pre.substr(p, e - p));
        p = e + 1;
      }
      if (cfg.prefixes.empty()) {
        // Everything except the very chatty synchronisation / memory / audio calls.
        cfg.prefixes = {"Net", "XNet", "XOnline", "XHttp", "XAuth", "Xam", "Xe", "Xex",
                        "XGI",  "XMsg", "Io",      "Ex",    "Ob",    "XMP"};
      }
    }
    return cfg;
  }();
  return c;
}

bool Wanted(const char* name) {
  for (const auto& p : Cfg().prefixes) {
    if (std::strncmp(name, p.c_str(), p.size()) == 0) return true;
  }
  return false;
}

std::mutex g_mutex;
std::unordered_map<std::string, uint64_t> g_counts;
std::unordered_map<uint32_t, std::string> g_handle_names;

uint8_t* Guest(uint32_t addr) {
  return addr ? rex::system::kernel_state()->memory()->TranslateVirtual<uint8_t*>(addr) : nullptr;
}
uint32_t Be32(uint32_t addr) {
  uint8_t* p = Guest(addr);
  return p ? (uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]) : 0;
}
uint16_t Be16(uint32_t addr) {
  uint8_t* p = Guest(addr);
  return p ? uint16_t(p[0] << 8 | p[1]) : 0;
}

// X_OBJECT_ATTRIBUTES { u32 root_directory; u32 name (X_ANSI_STRING*); u32 attributes; }
// X_ANSI_STRING       { u16 length; u16 max_length; u32 buffer; }
std::string ObjectName(uint32_t attrs) {
  if (!attrs) return "<null>";
  const uint32_t root = Be32(attrs);
  const uint32_t str = Be32(attrs + 4);
  std::string name;
  if (str) {
    const uint16_t len = Be16(str);
    const uint32_t buf = Be32(str + 4);
    if (uint8_t* p = Guest(buf)) name.assign(reinterpret_cast<char*>(p), len);
  }
  if (root) {
    auto it = g_handle_names.find(root);
    name = (it != g_handle_names.end() ? it->second : "<h" + std::to_string(root) + ">") + "\\" + name;
  }
  return name;
}

thread_local uint32_t t_handle_out = 0;
thread_local std::string t_open_name;

// Always-logged file calls (no prefix filter, no rate limit). Returns true if handled.
bool TraceFile(const char* name, PPCContext& ctx, bool after, FILE* out, double t) {
  const bool open = !std::strcmp(name, "NtCreateFile") || !std::strcmp(name, "NtOpenFile");
  const bool read = !std::strcmp(name, "NtReadFile");
  if (!open && !read) return false;
  if (open) {
    if (!after) {
      t_handle_out = ctx.r3.u32;
      t_open_name = ObjectName(ctx.r5.u32);
    } else {
      const uint32_t h = ctx.r3.u32 == 0 ? Be32(t_handle_out) : 0;
      if (h) g_handle_names[h] = t_open_name;
      std::fprintf(out, "[%9.3f] OPEN %-60s -> %08X h=%08X\n", t, t_open_name.c_str(), ctx.r3.u32,
                   h);
    }
  } else if (!after) {
    // NtReadFile(handle, event, apc, apc_ctx, iosb, buffer, length, byte_offset*)
    auto it = g_handle_names.find(ctx.r3.u32);
    const uint32_t off_ptr = ctx.r10.u32;
    const uint64_t off = off_ptr ? (uint64_t(Be32(off_ptr)) << 32 | Be32(off_ptr + 4)) : ~0ull;
    std::fprintf(out, "[%9.3f] READ %-60s off=%llX len=%X evt=%X apc=%X", t,
                 it != g_handle_names.end() ? it->second.c_str() : "?",
                 static_cast<unsigned long long>(off), ctx.r9.u32, ctx.r4.u32, ctx.r5.u32);
  } else {
    std::fprintf(out, " -> %08X\n", ctx.r3.u32);
  }
  std::fflush(out);
  return true;
}

}  // namespace

PPCFunc* Mw12ResolveImport(const char* name) {
#ifdef _WIN32
  for (const char* mod : {"rexruntime.dll", "rexruntimed.dll", "rexruntimerd.dll"}) {
    if (HMODULE h = GetModuleHandleA(mod)) {
      if (auto* f = reinterpret_cast<PPCFunc*>(GetProcAddress(h, name))) return f;
    }
  }
#endif
  std::fprintf(stderr, "[mw12] import trace: cannot resolve %s\n", name);
  std::abort();
}

void Mw12TraceCall(const char* name, PPCContext& ctx, bool after) {
  Config& c = Cfg();
  if (!c.enabled) return;
  if (name[0] == 'N' && name[1] == 't') {
    std::lock_guard<std::mutex> lock(g_mutex);
    const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - c.t0).count();
    if (TraceFile(name, ctx, after, c.out, t)) return;
  }
  if (!Wanted(name)) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  uint64_t& n = g_counts[name];
  if (!after) ++n;
  // Every 5 s: one line with the running call counts of all traced functions.
  static double next_summary = 5.0;
  if (const double now =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - c.t0).count();
      now >= next_summary) {
    next_summary = now + 5.0;
    std::fprintf(c.out, "[%9.3f] COUNTS", now);
    for (const auto& [fn, cnt] : g_counts) {
      std::fprintf(c.out, " %s=%llu", fn.c_str(), static_cast<unsigned long long>(cnt));
    }
    std::fprintf(c.out, "\n");
  }
  // First 25 calls of each function, then every 1000th.
  if (n > 25 && n % 1000 != 0) return;
  const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - c.t0).count();
  if (!after) {
    std::fprintf(c.out, "[%9.3f] #%-6llu %s(r3=%08X r4=%08X r5=%08X r6=%08X)\n", t,
                 static_cast<unsigned long long>(n), name, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32,
                 ctx.r6.u32);
  } else {
    std::fprintf(c.out, "[%9.3f]         %s -> r3=%08X\n", t, name, ctx.r3.u32);
  }
  std::fflush(c.out);
}
