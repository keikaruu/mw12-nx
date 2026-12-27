from common import *
import shutil
dlc=o.parent/'dlc-native'
k=(dlc/'native/kernel_state.cpp').read_text()
k=k.replace('namespace rex::system {','''extern "C" const rex::PPCImageInfo speed_PPCImageConfig_hawaii, update_PPCImageConfig_hawaii;
extern "C" unsigned mw12_auto_entry();
namespace rex::system {''',1)
k=k.replace('entry != 0x899C68B8','entry != mw12_auto_entry()').replace('Wrong Hawaii version. This build requires Multiplayer Update 2.','Selected shader package and loaded Hawaii version differ.').replace('The DLC-only NRO contains Update 2, not the retail or Update 1 code.','Check the real loaded DLL before any guest code runs.')
at=k.index('      if (!register_func)')
k=k[:at]+'''      if (module->entry_point() == 0x899B5228) {
        get_image_info = [] { return &speed_PPCImageConfig_hawaii; };
        register_func = [](runtime::IModuleRegistrar* r) {
          for (auto p = speed_PPCImageConfig_hawaii.func_mappings; p->host; ++p)
            r->SetFunction(p->guest, p->host);
        };
      } else if (module->entry_point() == 0x899C68B8) {
        get_image_info = [] { return &update_PPCImageConfig_hawaii; };
        register_func = [](runtime::IModuleRegistrar* r) {
          for (auto p = update_PPCImageConfig_hawaii.func_mappings; p->host; ++p)
            r->SetFunction(p->guest, p->host);
        };
      }
'''+k[at:]
k=k.replace('if (module->entry_point() == 0x899C68B8) {\n        REXLOG_WARN("[mw12-dlc-native] Update 2','if (module->entry_point() == mw12_auto_entry()) {\n        REXLOG_WARN("[mw12-u2]')
p=local/'kernel_state.cpp'
p.write_text(k)
compile(p,flags('system/kernel_state.cpp'))
sel=(o.parents[2]/'tools/switch/universal/launcher.c').read_text().split('int main(')[0]
sel+="""
static unsigned select_version() {
    const char* root = "sdmc:/switch/mw12/user";
    if (matches(root, UPDATE, UPDATE_SHA)) return 0x899C68B8;
    if (matches(root, SPEED, SPEED_SHA)) return 0x899B5228;
    return 0x899AC1F8;
}
extern "C" unsigned mw12_auto_entry() {
    static const unsigned entry = select_version();
    return entry;
}
extern "C" const char* mw12_romfs_library() {
    static const Result rc = romfsInit();
    if (R_FAILED(rc)) return nullptr;
    switch (mw12_auto_entry()) {
    case 0x899C68B8: return "romfs:/update.bin";
    case 0x899B5228: return "romfs:/speed.bin";
    default: return "romfs:/base.bin";
    }
}
"""
p=local/'select.cpp'
p.write_text(sel)
compile(p,'E:/devkitPro/devkitA64/bin/aarch64-none-elf-g++.exe -std=c++20 -D__SWITCH__ -O2 -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE -IE:/devkitPro/libnx/include')
p=local/'shader_library.cpp'
s=(src/'render/shader_library.cpp').read_text(encoding='utf-8-sig')
s='extern "C" const char* mw12_romfs_library();\n'+s.replace('ShaderLibrary::Load(const std::filesystem::path& path) {','''ShaderLibrary::Load(const std::filesystem::path&) {
  const char* selected = mw12_romfs_library();
  if (!selected) {
    REXLOG_ERROR("[mw12-u2] Cannot mount embedded RomFS");
    return false;
  }
  const std::filesystem::path path(selected);
  REXLOG_WARN("[mw12-u2] shaders {}", selected);''')
p.write_text(s)
compile(p,flags('render/shader_library.cpp')+' -I'+(src/'render').as_posix())
rom=o/'romfs'
rom.mkdir(exist_ok=True)
for label,path in [('speed',o.parent/'ultimate'),('update',dlc),('base',r/'delivery/local-test/switch/mw12')]:
 shutil.copyfile(path/'mw12_shaders.bin',rom/(label+'.bin'))
s=(dlc/'d5_link.py').read_text().replace('app/out/dlc-native','app/out/u2').replace("native/'d5/obj/module_registry.cpp.obj'","native.parent/'dlc-native/d5/obj/module_registry.cpp.obj'")
s=s.replace("link=link.replace('libmw12_hawaii_xex.a',(native/'d5/hawaii.a').as_posix())","""link=link.replace('libmw12_hawaii_xex.a','libmw12_hawaii_xex.a '+prefix+'/../speed/hawaii.o '+prefix+'/../update/hawaii.o '+prefix+'/../obj/select.cpp.obj')
 link=link.replace(prev+'/render_shader_library.cpp.obj',prefix+'/../obj/shader_library.cpp.obj')
 assert prefix+'/../obj/shader_library.cpp.obj' in link""").replace("startswith('D')","startswith('U')").replace('DLC 2','Universal').replace("+'/icon.jpg')","+'/icon.jpg --romfsdir='+prefix+'/../romfs')")
(o/'link.py').write_text(s)
