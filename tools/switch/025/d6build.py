from common import *
import zlib
d=o.parent/'dlc-native'
folder=o/'d6'
(folder/'romfs').mkdir(exist_ok=True,parents=True)
raw=(d/'mw12_shaders.bin').read_bytes()
packed=zlib.compress(raw,9)
assert len(raw)==27674224 and zlib.decompress(packed)==raw
(folder/'romfs/shaders.bin').write_bytes(packed)
p=folder/'shader_library.cpp'
s=(o/'u3/shader_library.cpp').read_text()
s=s[:s.index('  if (count != 1225')]+s[s.index('  shaders_.resize(count);'):]
s=s.replace('    at = offsets[i];','').replace('#include "offsets.h"','').replace('31366616','27674224')
p.write_text(s)
run(flags('render/shader_library.cpp')+' -I'+(src/'render').as_posix()+' -o '+(folder/'shader.o').as_posix()+' -c '+p.as_posix())
paths=[o/'update/audio_dsp.cpp.obj']+[Path(l) if not l.endswith('hawaii_overrides.cpp.obj') else o/'u3/update/hooks.o' for l in (d/'d5/archive.rsp').read_text().splitlines()]
rsp=folder/'archive.rsp'
rsp.write_text('\n'.join(p.as_posix() for p in paths))
sp.run(['E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe','rcs',folder/'hawaii.a','@'+str(rsp)],check=True)
s=(d/'d5_link.py').read_text().replace("out=root/'app/out/dlc-native'/label","out=root/'app/out/u2'/label")
s=s.replace("(native/'d5/hawaii.a').as_posix()", "prefix+'/../d6/hawaii.a '+prefix+'/../obj/select.cpp.obj'").replace(' run(link)',""" link=link.replace(prev+'/render_shader_library.cpp.obj',prefix+'/../d6/shader.o')
 assert prefix+'/../d6/shader.o' in link
 run(link)""").replace("+'/icon.jpg')","+'/icon.jpg --romfsdir='+prefix+'/../d6/romfs')").replace('DLC 2','Update 2')
(o/'d6link.py').write_text(s)
