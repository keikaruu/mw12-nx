#include "crash_trace.h"
#include "keep_thread.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <thread>
#include <unordered_map>
#include <vector>

#include <rex/runtime.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dbghelp.h>
#include <tlhelp32.h>
#include <timeapi.h>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "winmm.lib")

namespace {

const uint8_t* g_membase = nullptr;
volatile LONG g_reports = 0;

void PrintStack(FILE* out, const char* title, uint32_t guest_addr, bool is_write) {
  HANDLE proc = GetCurrentProcess();
  static bool sym_ready = false;
  if (!sym_ready) {
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
    SymInitialize(proc, nullptr, TRUE);
    sym_ready = true;
  }
  void* frames[48];
  const USHORT n = CaptureStackBackTrace(1, 48, frames, nullptr);
  std::fprintf(out, "\n=== %s: %s guest 0x%08X ===\n", title, is_write ? "write" : "read", guest_addr);
  alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 256];
  for (USHORT i = 0; i < n; ++i) {
    auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 255;
    DWORD64 disp = 0;
    if (SymFromAddr(proc, reinterpret_cast<DWORD64>(frames[i]), &disp, sym)) {
      std::fprintf(out, "  #%02u %s+0x%llX\n", i, sym->Name, static_cast<unsigned long long>(disp));
    } else {
      std::fprintf(out, "  #%02u %p\n", i, frames[i]);
    }
  }
  std::fflush(out);
}

LONG CALLBACK Handler(PEXCEPTION_POINTERS info) {
  if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
      info->ExceptionRecord->NumberParameters < 2) {
    return EXCEPTION_CONTINUE_SEARCH;
  }
  const auto addr = static_cast<uintptr_t>(info->ExceptionRecord->ExceptionInformation[1]);
  const auto base = reinterpret_cast<uintptr_t>(g_membase);
  // The guest's virtual heaps below the MMIO range (0x00000000-0x7EFFFFFF): faults there are never handled by the
  // runtime (its watches and MMIO are in the physical views and at 0x7FC00000).
  if (!g_membase || addr < base || addr >= base + 0x7F000000) return EXCEPTION_CONTINUE_SEARCH;
  if (InterlockedIncrement(&g_reports) > 5) return EXCEPTION_CONTINUE_SEARCH;
  const bool is_write = info->ExceptionRecord->ExceptionInformation[0] == 1;
  const char* path = std::getenv("MW12_CRASH_TRACE");
  FILE* f = path && *path ? std::fopen(path, "a") : stderr;
  PrintStack(f ? f : stderr, addr < base + 0x10000 ? "guest null-page access" : "guest access violation",
             static_cast<uint32_t>(addr - base), is_write);
  if (f && f != stderr) std::fclose(f);
  return EXCEPTION_CONTINUE_SEARCH;
}

}  // namespace

void InstallCrashTraceIfRequested(rex::Runtime* runtime) {
  if (!std::getenv("MW12_CRASH_TRACE") || !runtime) return;
  g_membase = runtime->virtual_membase();
  AddVectoredExceptionHandler(1, Handler);
}

// ---- Stack sampler: MW12_SAMPLE_STACKS=<file>[,delay_s[,interval_s[,count]]] -------------
// Periodically suspends every thread of the process, walks its stack and writes the
// threads that are executing recompiled guest code (frames named sub_XXXXXXXX).
namespace {

void SampleOnce(FILE* out, int round) {
  HANDLE proc = GetCurrentProcess();
  const DWORD self = GetCurrentThreadId();
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snap == INVALID_HANDLE_VALUE) return;
  THREADENTRY32 te{sizeof(te)};
  std::fprintf(out, "\n######## sample %d ########\n", round);
  for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
    if (te.th32OwnerProcessID != GetCurrentProcessId() || te.th32ThreadID == self) continue;
    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                           FALSE, te.th32ThreadID);
    if (!th) continue;
    std::string text;
    bool guest = false;
    if (SuspendThread(th) != static_cast<DWORD>(-1)) {
      CONTEXT ctx{};
      ctx.ContextFlags = CONTEXT_FULL;
      if (GetThreadContext(th, &ctx)) {
        STACKFRAME64 sf{};
        sf.AddrPC = {ctx.Rip, 0, AddrModeFlat};
        sf.AddrFrame = {ctx.Rbp, 0, AddrModeFlat};
        sf.AddrStack = {ctx.Rsp, 0, AddrModeFlat};
        alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 256];
        for (int i = 0; i < 40; ++i) {
          if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, th, &sf, &ctx, nullptr,
                           SymFunctionTableAccess64, SymGetModuleBase64, nullptr)) {
            break;
          }
          auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
          sym->SizeOfStruct = sizeof(SYMBOL_INFO);
          sym->MaxNameLen = 255;
          DWORD64 disp = 0;
          char line[300];
          if (SymFromAddr(proc, sf.AddrPC.Offset, &disp, sym)) {
            if (std::strncmp(sym->Name, "__imp__sub_", 11) == 0 ||
                std::strncmp(sym->Name, "sub_", 4) == 0) {
              guest = true;
            }
            // Source line in the generated C++ (needs line tables, e.g. RelWithDebInfo).
            IMAGEHLP_LINE64 li{};
            li.SizeOfStruct = sizeof(li);
            DWORD line_disp = 0;
            if (SymGetLineFromAddr64(proc, sf.AddrPC.Offset, &line_disp, &li)) {
              const char* base_name = std::strrchr(li.FileName, '\\');
              std::snprintf(line, sizeof(line), "  %s+0x%llX @%s:%lu\n", sym->Name,
                            static_cast<unsigned long long>(disp),
                            base_name ? base_name + 1 : li.FileName,
                            static_cast<unsigned long>(li.LineNumber));
            } else {
              std::snprintf(line, sizeof(line), "  %s+0x%llX\n", sym->Name,
                            static_cast<unsigned long long>(disp));
            }
          } else {
            std::snprintf(line, sizeof(line), "  %p\n", reinterpret_cast<void*>(sf.AddrPC.Offset));
          }
          text += line;
        }
      }
      ResumeThread(th);
    }
    CloseHandle(th);
    // MW12_SAMPLE_FILTER=<substring>: keep only stacks containing it (e.g. a guest function).
    static const char* filter = std::getenv("MW12_SAMPLE_FILTER");
    if (filter && *filter && text.find(filter) == std::string::npos) continue;
    // MW12_SAMPLE_ALL=1: also host-only threads (GPU command processor, audio, ...).
    static const bool sample_all = std::getenv("MW12_SAMPLE_ALL") != nullptr;
    if (guest || (sample_all && !text.empty())) {
      std::string name;
      if (HANDLE nt = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID)) {
        PWSTR desc = nullptr;
        if (SUCCEEDED(GetThreadDescription(nt, &desc)) && desc) {
          for (const wchar_t* c = desc; *c; ++c) name += (*c < 128) ? char(*c) : '?';
          LocalFree(desc);
        }
        CloseHandle(nt);
      }
      std::fprintf(out, "--- thread %lu %s\n%s", te.th32ThreadID, name.c_str(), text.c_str());
    }
  }
  CloseHandle(snap);
  std::fflush(out);
}

const uint8_t* g_sampler_membase = nullptr;

void SamplerThread(std::string path, int delay_s, int interval_s, int count) {
  if (delay_s < 0) {
    // Triggered mode: start when the file "<path>.go" appears (created by tools/play.ps1).
    const std::string trigger = path + ".go";
    while (GetFileAttributesA(trigger.c_str()) == INVALID_FILE_ATTRIBUTES) Sleep(200);
    // MW12_DUMP_VA=<hex addr>[,<hex len>]: also dump guest memory at that moment.
    if (const char* spec = std::getenv("MW12_DUMP_VA"); spec && *spec && g_sampler_membase) {
      char* end = nullptr;
      const uint32_t va = static_cast<uint32_t>(std::strtoul(spec, &end, 16));
      const uint32_t len =
          *end == ',' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 16)) : 0x100;
      if (FILE* d = std::fopen((path + ".dump").c_str(), "w")) {
        for (uint32_t o = 0; o < len; o += 16) {
          uint32_t w[4];
          std::memcpy(w, g_sampler_membase + va + o, 16);
          std::fprintf(d, "%08X: %08X %08X %08X %08X\n", va + o, _byteswap_ulong(w[0]),
                       _byteswap_ulong(w[1]), _byteswap_ulong(w[2]), _byteswap_ulong(w[3]));
        }
        std::fclose(d);
      }
    }
  } else {
    Sleep(static_cast<DWORD>(delay_s) * 1000);
  }
  SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
  SymInitialize(GetCurrentProcess(), nullptr, TRUE);
  FILE* out = std::fopen(path.c_str(), "w");
  if (!out) return;
  // interval <= 20 is read as seconds, larger values as milliseconds (e.g. 100 = 10 Hz).
  const DWORD interval_ms = interval_s <= 20 ? static_cast<DWORD>(interval_s) * 1000
                                             : static_cast<DWORD>(interval_s);
  for (int i = 1; i <= count; ++i) {
    SampleOnce(out, i);
    Sleep(interval_ms);
  }
  std::fclose(out);
}

// ---- Data watchpoint: MW12_WATCH=<file>,<guest hex addr> ----------------------------------
// A hardware write breakpoint (DR0, 4 bytes) on every thread; each write logs the new value
// and the host stack. Re-applied periodically so threads created later are covered too.
uintptr_t g_watch_host[4] = {};
uint32_t g_watch_guest[4] = {};
int g_watch_count = 0;
std::string g_watch_path;
volatile LONG g_watch_hits = 0;

LONG CALLBACK WatchHandler(PEXCEPTION_POINTERS info) {
  if (info->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
  const DWORD64 dr6 = info->ContextRecord->Dr6;
  if (!(dr6 & 0xF)) return EXCEPTION_CONTINUE_SEARCH;
  info->ContextRecord->Dr6 = 0;
  for (int i = 0; i < g_watch_count; ++i) {
    if (!(dr6 & (1ull << i))) continue;
    uint32_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(g_watch_host[i]), 4);
    v = _byteswap_ulong(v);
    // MW12_WATCH_DECREASE=1: only report writes that make the (big-endian) value smaller,
    // e.g. a generation counter going backwards.
    static const bool only_decrease = std::getenv("MW12_WATCH_DECREASE") != nullptr;
    static uint32_t last[4] = {};
    static bool have_last[4] = {};
    const bool decreased = have_last[i] && v < last[i] && v != 0;
    const uint32_t prev = last[i];
    last[i] = v;
    have_last[i] = true;
    if (only_decrease && !decreased) continue;
    if (InterlockedIncrement(&g_watch_hits) > 300) break;
    char title[128];
    std::snprintf(title, sizeof(title), "watch hit #%ld value=%08X (was %08X)%s", g_watch_hits, v,
                  prev, decreased ? " DECREASE" : "");
    if (FILE* f = std::fopen(g_watch_path.c_str(), "a")) {
      PrintStack(f, title, g_watch_guest[i], true);
      std::fclose(f);
    }
  }
  return EXCEPTION_CONTINUE_EXECUTION;
}

void ArmAllThreads() {
  const DWORD self = GetCurrentThreadId();
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snap == INVALID_HANDLE_VALUE) return;
  THREADENTRY32 te{sizeof(te)};
  for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
    if (te.th32OwnerProcessID != GetCurrentProcessId() || te.th32ThreadID == self) continue;
    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE,
                           te.th32ThreadID);
    if (!th) continue;
    if (SuspendThread(th) != static_cast<DWORD>(-1)) {
      CONTEXT ctx{};
      ctx.ContextFlags = CONTEXT_DEBUG_REGISTERS;
      if (GetThreadContext(th, &ctx) && ctx.Dr0 != g_watch_host[0]) {
        DWORD64* dr[4] = {&ctx.Dr0, &ctx.Dr1, &ctx.Dr2, &ctx.Dr3};
        for (int i = 0; i < g_watch_count; ++i) {
          *dr[i] = g_watch_host[i];
          // Li enable, RW=01 (write), LEN=11 (4 bytes)
          ctx.Dr7 = (ctx.Dr7 & ~((3ull << (2 * i)) | (0xFull << (16 + 4 * i)))) | (1ull << (2 * i)) |
                    (1ull << (16 + 4 * i)) | (3ull << (18 + 4 * i));
        }
        SetThreadContext(th, &ctx);
      }
      ResumeThread(th);
    }
    CloseHandle(th);
  }
  CloseHandle(snap);
}

}  // namespace

void StartWatchIfRequested(rex::Runtime* runtime) {
  const char* spec = std::getenv("MW12_WATCH");
  if (!spec || !*spec || !runtime) return;
  std::string s(spec);
  const auto c = s.find(',');
  if (c == std::string::npos) return;
  g_watch_path = s.substr(0, c);
  // Up to four comma-separated guest addresses (one per debug register).
  const char* p = s.c_str() + c + 1;
  while (*p && g_watch_count < 4) {
    char* end = nullptr;
    const uint32_t a = static_cast<uint32_t>(std::strtoul(p, &end, 16));
    if (end == p) break;
    g_watch_guest[g_watch_count] = a;
    g_watch_host[g_watch_count] = reinterpret_cast<uintptr_t>(runtime->virtual_membase()) + a;
    ++g_watch_count;
    p = *end == ',' ? end + 1 : end;
  }
  if (!g_watch_count) return;
  SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
  AddVectoredExceptionHandler(1, WatchHandler);
  mw12::KeepThread(std::thread([] {
    for (;;) {
      ArmAllThreads();
      Sleep(200);
    }
  }));
}

// ---- CPU profiler: MW12_PC_PROFILE=<file>,delay_s,duration_s,name1;name2;... ---------------------------
// Every millisecond, the threads whose description contains one of the names are suspended and their stacks walked
// (12 frames); at the end each thread's self and inclusive time by function is written, named from the PDBs. What
// the renderer's threads spend their CPU on, per function, where the phase timers only give coarse parts.
namespace {

void ProfilerThread(std::string path, int delay, int duration, std::string names) {
  Sleep(DWORD(delay) * 1000);
  HANDLE proc = GetCurrentProcess();
  SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
  SymInitialize(proc, nullptr, TRUE);
  std::vector<std::string> wanted;
  for (size_t at = 0; at <= names.size();) {
    const size_t semi = names.find(';', at);
    const std::string n = names.substr(at, semi == std::string::npos ? std::string::npos : semi - at);
    if (!n.empty()) wanted.push_back(n);
    if (semi == std::string::npos) break;
    at = semi + 1;
  }
  struct Target {
    HANDLE handle;
    std::string name;
    std::unordered_map<DWORD64, uint32_t> self, inclusive;
    uint32_t samples = 0;
  };
  std::vector<Target> targets;
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  THREADENTRY32 te{sizeof(te)};
  for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
    if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                           te.th32ThreadID);
    if (!th) continue;
    PWSTR desc = nullptr;
    std::string name;
    if (SUCCEEDED(GetThreadDescription(th, &desc)) && desc) {
      for (const wchar_t* c = desc; *c; ++c) name += char(*c < 128 ? *c : '?');
      LocalFree(desc);
    }
    bool match = false;
    for (const std::string& w : wanted) match |= name.find(w) != std::string::npos;
    if (match) {
      targets.push_back({th, name, {}, {}, 0});
    } else {
      CloseHandle(th);
    }
  }
  CloseHandle(snap);
  // The executable's code range: words on the stack inside it are taken for return addresses (callers).
  const auto* image = reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
      image + reinterpret_cast<const IMAGE_DOS_HEADER*>(image)->e_lfanew);
  const uint64_t image_begin = uint64_t(image), image_end = image_begin + nt->OptionalHeader.SizeOfImage;
  const auto end = GetTickCount64() + uint64_t(duration) * 1000;
  timeBeginPeriod(1);
  constexpr size_t kStackCopy = 4096;
  static uint64_t stack_copy[kStackCopy / 8];
  while (GetTickCount64() < end) {
    for (Target& t : targets) {
      // Suspended: nothing that allocates or takes a lock (the thread may hold the heap's), only its registers
      // and a copy of the top of its stack.
      if (SuspendThread(t.handle) == DWORD(-1)) continue;
      CONTEXT ctx{};
      ctx.ContextFlags = CONTEXT_CONTROL;
      const bool got = GetThreadContext(t.handle, &ctx) != 0;
      size_t copied = 0;
      if (got) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(reinterpret_cast<void*>(ctx.Rsp), &mbi, sizeof(mbi))) {
          const uint64_t region_end = uint64_t(mbi.BaseAddress) + mbi.RegionSize;
          copied = size_t(std::min<uint64_t>(kStackCopy, region_end - ctx.Rsp)) & ~size_t(7);
          std::memcpy(stack_copy, reinterpret_cast<const void*>(ctx.Rsp), copied);
        }
      }
      ResumeThread(t.handle);
      if (!got) continue;
      ++t.samples;
      ++t.self[ctx.Rip];
      ++t.inclusive[ctx.Rip];
      DWORD64 seen[64];
      int n_seen = 0;
      for (size_t i = 0; i < copied / 8 && n_seen < 64; ++i) {
        const uint64_t v = stack_copy[i];
        if (v < image_begin || v >= image_end) continue;
        bool dup = false;
        for (int j = 0; j < n_seen && !dup; ++j) dup = seen[j] == v;
        if (!dup) {
          seen[n_seen++] = v;
          ++t.inclusive[v];
        }
      }
    }
    Sleep(1);
  }
  timeEndPeriod(1);
  FILE* out = std::fopen(path.c_str(), "w");
  if (!out) return;
  alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO) + 512];
  const auto name_of = [&](DWORD64 pc) {
    auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 511;
    DWORD64 disp = 0;
    return SymFromAddr(proc, pc, &disp, sym) ? std::string(sym->Name) : std::string("?");
  };
  for (Target& t : targets) {
    std::fprintf(out, "=== %s: %u samples\n", t.name.c_str(), t.samples);
    for (int kind = 0; kind < 2; ++kind) {
      // By function (a stack counts a function once even when it recurses).
      std::unordered_map<std::string, uint32_t> by_function;
      std::unordered_map<DWORD64, std::string> names_cache;
      for (const auto& [pc, count] : kind ? t.inclusive : t.self) {
        by_function[name_of(pc)] += count;
      }
      std::vector<std::pair<uint32_t, std::string>> sorted;
      for (auto& [n, c] : by_function) sorted.push_back({c, n});
      std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first > b.first; });
      std::fprintf(out, "--- %s\n", kind ? "inclusive" : "self");
      for (size_t i = 0; i < sorted.size() && i < 60; ++i) {
        std::fprintf(out, "%6.2f%%  %s\n", 100.0 * sorted[i].first / std::max(t.samples, 1u), sorted[i].second.c_str());
      }
    }
  }
  std::fclose(out);
}

}  // namespace

void StartStackSamplerIfRequested(rex::Runtime* runtime) {
  if (const char* profile = std::getenv("MW12_PC_PROFILE"); profile && *profile) {
    // <file>,delay_s,duration_s,names
    std::string s(profile);
    std::string parts[4];
    for (int i = 0, at = 0; i < 4; ++i) {
      const size_t comma = i < 3 ? s.find(',', size_t(at)) : std::string::npos;
      parts[i] = s.substr(size_t(at), comma == std::string::npos ? std::string::npos : comma - size_t(at));
      if (comma == std::string::npos) break;
      at = int(comma) + 1;
    }
    mw12::KeepThread(std::thread(ProfilerThread, parts[0], parts[1].empty() ? 60 : std::atoi(parts[1].c_str()),
                                 parts[2].empty() ? 20 : std::atoi(parts[2].c_str()),
                                 parts[3].empty() ? std::string("MW12 GPU") : parts[3]));
  }
  if (runtime) g_sampler_membase = runtime->virtual_membase();
  const char* spec = std::getenv("MW12_SAMPLE_STACKS");
  if (!spec || !*spec) return;
  std::string s(spec);
  int delay = 20, interval = 10, count = 3;
  std::string path = s;
  if (auto c = s.find(','); c != std::string::npos) {
    path = s.substr(0, c);
    std::sscanf(s.c_str() + c + 1, "%d,%d,%d", &delay, &interval, &count);
  }
  mw12::KeepThread(std::thread(SamplerThread, path, delay, interval, count));
}
#else
void InstallCrashTraceIfRequested(rex::Runtime*) {}
void StartStackSamplerIfRequested(rex::Runtime*) {}
void StartWatchIfRequested(rex::Runtime*) {}
#endif
