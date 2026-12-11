// Nintendo Switch only: the recompiled hawaii.xex module is linked into the NRO instead of being loaded
// as a shared library (Horizon has no dynamic loading). Its exports are compiled under module-specific
// names (see the Switch branch of CMakeLists.txt) and registered here under the library stem the runtime
// asks for, so KernelState's module loader finds them through rex::platform::DynamicLibrary.

#include <rex/platform/dynlib.h>

namespace rex {
struct PPCImageInfo;
namespace runtime {
class IModuleRegistrar;
}  // namespace runtime
}  // namespace rex

extern "C" void ReXModule_Register_hawaii(rex::runtime::IModuleRegistrar* registrar);
extern "C" const rex::PPCImageInfo* ReXModule_GetImageInfo_hawaii();

namespace {

const bool registered_hawaii = [] {
  static const rex::platform::StaticLibrarySymbol symbols[] = {
      {"ReXModule_Register", reinterpret_cast<void*>(&ReXModule_Register_hawaii)},
      {"ReXModule_GetImageInfo", reinterpret_cast<void*>(&ReXModule_GetImageInfo_hawaii)},
  };
  rex::platform::RegisterStaticLibrary("mw12_hawaii_xex", symbols, sizeof(symbols) / sizeof(symbols[0]));
  return true;
}();

}  // namespace
