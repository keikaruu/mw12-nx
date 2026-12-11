#include "image_dump.h"
#include "keep_thread.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <rex/runtime.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

constexpr uint32_t kDefaultBase = 0x88F00000;
constexpr uint32_t kDefaultSize = 0x00CF0000;
constexpr uint32_t kPage = 0x1000;

uint32_t EnvHex(const char* name, uint32_t fallback) {
  const char* v = std::getenv(name);
  return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 16)) : fallback;
}

#ifdef _WIN32
bool PageReadable(const uint8_t* p) {
  MEMORY_BASIC_INFORMATION mbi{};
  if (!VirtualQuery(p, &mbi, sizeof(mbi))) return false;
  if (mbi.State != MEM_COMMIT) return false;
  if (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) return false;
  return true;
}
#else
bool PageReadable(const uint8_t*) { return true; }
#endif

bool AnyNonZero(const uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i]) return true;
  return false;
}

void DumpThread(rex::Runtime* runtime, std::string path, uint32_t base, uint32_t size) {
  using namespace std::chrono_literals;
  const uint8_t* mem = runtime->virtual_membase();
  const uint32_t first = base + 0x190000;  // first code page of hawaii.xex.dll
  const uint32_t last = base + size - kPage;

  // Wait until the first code page and the last page are committed and non-empty.
  for (;;) {
    if (PageReadable(mem + first) && PageReadable(mem + last) &&
        AnyNonZero(mem + first, 64)) {
      break;
    }
    std::this_thread::sleep_for(1ms);
  }
  // Let the loader finish copying.
  std::this_thread::sleep_for(100ms);

  std::vector<uint8_t> out(size, 0);
  uint32_t copied = 0;
  for (uint32_t off = 0; off < size; off += kPage) {
    if (PageReadable(mem + base + off)) {
      std::memcpy(out.data() + off, mem + base + off, kPage);
      ++copied;
    }
  }

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "[mw12] image dump: cannot open %s\n", path.c_str());
    return;
  }
  std::fwrite(out.data(), 1, out.size(), f);
  std::fclose(f);
  std::fprintf(stderr, "[mw12] image dump: wrote %s (base=%08X size=%08X, %u/%u pages mapped)\n",
               path.c_str(), base, size, copied, size / kPage);
}

}  // namespace

void StartImageDumpIfRequested(rex::Runtime* runtime) {
  const char* path = std::getenv("MW12_DUMP_IMAGE");
  if (!path || !*path || !runtime) return;
  const uint32_t base = EnvHex("MW12_DUMP_BASE", kDefaultBase);
  const uint32_t size = EnvHex("MW12_DUMP_SIZE", kDefaultSize);
  mw12::KeepThread(std::thread(DumpThread, runtime, std::string(path), base, size));
}
