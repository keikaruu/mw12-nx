from size4 import *
for fg in (a/'generated/hawaii_xex',o.parent/'dlc-native/d5/generated/hawaii_xex',o.parent/'ultimate/fixed/generated/hawaii_xex'):
 init=re.findall(r'\{ (0x\w+), (\w+) \}',(fg/'mw12_init.cpp').read_text())
 reg=re.findall(r'SetFunction\((0x\w+), (\w+)\);',(fg/'mw12_register.cpp').read_text())
 print(fg,len(init),len(reg),init==reg)
 assert init==reg and len(init)>55000
p=target/'register.cpp'
p.write_text('''#include <rex/system/function_dispatcher.h>
#include <rex/image_info.h>
#include <rex/ppc/func.h>
extern "C" const rex::PPCImageInfo PPCImageConfig_hawaii;
extern "C" const rex::PPCImageInfo* ReXModule_GetImageInfo_hawaii() {
  return &PPCImageConfig_hawaii;
}
extern "C" void ReXModule_Register_hawaii(rex::runtime::IModuleRegistrar* registrar) {
  for (auto p=PPCImageConfig_hawaii.func_mappings; p->host; ++p)
    registrar->SetFunction(static_cast<uint32_t>(p->guest), p->host);
}
''')
run(flags('system/kernel_state.cpp')+' -c '+p.as_posix()+' -o '+(target/'mw12_register.cpp.obj').as_posix())
