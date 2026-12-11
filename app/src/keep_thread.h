#pragma once
// Background threads that run until the process ends. On the PC they are detached; on Horizon
// std::thread::detach() terminates the process (libnx), so the thread object is kept alive forever instead.

#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace mw12 {

inline void KeepThread(std::thread&& thread) {
#if defined(__SWITCH__)
  static std::mutex mutex;
  static auto* threads = new std::vector<std::thread>();  // Never destroyed: the threads never end.
  std::lock_guard<std::mutex> lock(mutex);
  threads->push_back(std::move(thread));
#else
  thread.detach();
#endif
}

}  // namespace mw12
