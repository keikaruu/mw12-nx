#include "kthread_clock.h"
#include "keep_thread.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <rex/chrono/clock.h>
#include <rex/runtime.h>
#include <rex/system/kernel_state.h>
#include <rex/system/util/object_table.h>
#include <rex/system/xthread.h>

namespace {

constexpr uint32_t kKThreadClockOffset = 0x58;  // X_KTHREAD::unk_58

void ClockLoop(rex::Runtime* runtime) {
  using namespace std::chrono_literals;
  auto* ks = runtime->kernel_state();
  if (!ks) return;
  // The thread list is refreshed every 100 ms, not every tick: GetObjectsByType walks the whole object
  // table under the kernel's global critical region, the lock every guest wait and event goes through.
  // A walk per millisecond kept taking it from the game, which on the Switch's three slow cores showed
  // up as the game's threads spending most of their time in svcArbitrateLock. The references keep the
  // threads (and their KTHREADs) alive until the next refresh.
  std::vector<rex::system::object_ref<rex::system::XThread>> threads;
  uint32_t ticks_to_refresh = 0;
  for (;;) {
    const uint32_t now_ms = rex::chrono::Clock::QueryGuestUptimeMillis();
    const uint32_t be = __builtin_bswap32(now_ms);
    if (ticks_to_refresh-- == 0) {
      threads = ks->object_table()->GetObjectsByType<rex::system::XThread>();
      ticks_to_refresh = 99;
    }
    for (auto& t : threads) {
      // Host threads (XMA decoder, audio, GPU) have no guest object: guest_object<T>() then returns the
      // guest base itself, not null. Page 0 is mapped on the PC but not on the Switch.
      if (!t || !static_cast<const rex::system::XObject*>(t.get())->guest_object()) continue;
      uint8_t* kthread = t->guest_object<uint8_t>();
      if (kthread) std::memcpy(kthread + kKThreadClockOffset, &be, sizeof(be));
    }
    std::this_thread::sleep_for(1ms);
  }
}

// MW12_DUMP_THREADS="<file>,<delay_s>": write the guest thread list once after the delay.
void DumpThreads(rex::Runtime* runtime, std::string path, int delay_s) {
  std::this_thread::sleep_for(std::chrono::seconds(delay_s));
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  auto threads = runtime->kernel_state()->object_table()->GetObjectsByType<rex::system::XThread>();
  for (auto& t : threads) {
    if (!t) continue;
    const auto* cp = t->creation_params();
    std::fprintf(f,
                 "tid=%-5u running=%d guest=%d suspend=%u prio=%d start=%08X ctx=%08X flags=%08X "
                 "name=%s\n",
                 t->thread_id(), t->is_running(), t->is_guest_thread(), t->suspend_count(),
                 t->priority(), cp->start_address, cp->start_context, cp->creation_flags,
                 t->name().c_str());
  }
  std::fclose(f);
}

}  // namespace

void StartKThreadClock(rex::Runtime* runtime) {
  if (!runtime) return;
  mw12::KeepThread(std::thread(ClockLoop, runtime));
  if (const char* spec = std::getenv("MW12_DUMP_THREADS"); spec && *spec) {
    std::string s(spec);
    int delay = 80;
    if (auto c = s.find(','); c != std::string::npos) {
      delay = std::atoi(s.c_str() + c + 1);
      s = s.substr(0, c);
    }
    mw12::KeepThread(std::thread(DumpThreads, runtime, s, delay));
  }
}
