from compile import *
source=r/'sdk-v/src/system/kernel_state.cpp'
s=source.read_text(encoding='utf-8-sig')
before='  auto recomp = FindRecompiledModule(path);'
assert s.count(before)==1
s=s.replace(before,before+'''
  // The DLC-only NRO contains Ultimate Speed, not the retail or Update 1 code.
  if (title_id() == 0x45410961 && module->is_dll_module() &&
      NormalizeGuestPath(name) == "hawaii.xex.dll") {
    const auto entry = module->entry_point();
    REXLOG_WARN("[mw12-dlc-native] image={} entry={:08X} binding={}", path, entry,
                recomp ? recomp->guest_path : "missing");
    if (entry != 0x899B5228 || !recomp || recomp->shared_lib_name != "mw12_hawaii_xex") {
      REXLOG_ERROR("[mw12-dlc-native] Wrong Hawaii version. This build requires Multiplayer Ultimate Speed.");
      auto global_lock = global_critical_region_.Acquire();
      object_table()->ReleaseHandle(module->handle());
      return nullptr;
    }
  }''')
before='      if (static_cast<uint32_t>(dllmain_ret) == 0) {'
assert s.count(before)==1
s=s.replace(before,'''      if (module->entry_point() == 0x899B5228) {
        REXLOG_WARN("[mw12-dlc-native] Ultimate Speed DLL_PROCESS_ATTACH returned {:08X}", uint32_t(dllmain_ret));
      }
'''+before)
f=local/'kernel_state.cpp'
f.write_text(s)
compile(f,flags('system/kernel_state.cpp'))
