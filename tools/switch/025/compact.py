from common import *
import struct,hashlib
pool=bytearray(b'MW12SHDR'+struct.pack('<II',2,0))
seen={}
hdr=['#include <cstdint>','extern "C" unsigned mw12_auto_entry();']
dest=o/'shared'
dest.mkdir(exist_ok=True)
for version in ['base','speed','update']:
 data=(o/'romfs'/(version+'.bin')).read_bytes()
 pos=16; indexes=[]
 for i in range(struct.unpack_from('<I',data,12)[0]):
  t,key,c,f,l,w=struct.unpack_from('<IQIIII',data,pos)
  end=pos+28+4*(c+f)+l
  record=data[pos:end]
  if record not in seen:
   seen[record]=len(pool)
   pool.extend(record)
  indexes.append(seen[record])
  pos=end
 assert pos==len(data)
 hdr.append('static constexpr uint32_t offsets_'+version+'[] = {'+','.join(map(str,indexes))+'};')
 rebuilt=bytearray(data[:16])
 for idx in indexes:
  _,_,c,f,l,_=struct.unpack_from('<IQIIII',pool,idx)
  rebuilt.extend(pool[idx:idx+28+4*(c+f)+l])
 assert rebuilt==data
 print(version,len(indexes),hashlib.sha256(rebuilt).hexdigest())
struct.pack_into('<I',pool,12,len(seen))
(dest/'shaders.bin').write_bytes(pool)
print('unique',len(seen),len(pool))
(local/'offsets.h').write_text('\n'.join(hdr)+'\n')
p=local/'shader_library.cpp'
s=p.read_text()
if 'offsets.h' not in s:
 s='#include <rex/cvar.h>\nREXCVAR_DEFINE_BOOL(mw12_dlc_dsp, true, "MW12", "Use native IIR, biquad and scale in DLC modules");\nextern "C" bool mw12_dlc_dsp_enabled() {return REXCVAR_GET(mw12_dlc_dsp);}\n'+'#include "offsets.h"\n'+s.replace('  shaders_.resize(count);','''  if (count != %d || data.size() != %d) return false;
  const uint32_t* offsets = offsets_base;
  count = std::size(offsets_base);
  const unsigned entry = mw12_auto_entry();
  if (entry == 0x899B5228) {
    offsets = offsets_speed;
    count = std::size(offsets_speed);
  } else if (entry == 0x899C68B8) {
    offsets = offsets_update;
    count = std::size(offsets_update);
  }
  shaders_.resize(count);'''%(len(seen),len(pool))).replace('    Shader& shader = shaders_[i];','    at = offsets[i];\n    Shader& shader = shaders_[i];')
 p.write_text(s)
compile(p,flags('render/shader_library.cpp')+' -I'+(src/'render').as_posix())
p=local/'select.cpp'
s=p.read_text().split('    switch (mw12_auto_entry())')[0].split('    return "romfs:')[0]+'    return "romfs:/shaders.bin";\n}\n'
p.write_text(s)
compile(p,'E:/devkitPro/devkitA64/bin/aarch64-none-elf-g++.exe -std=c++20 -D__SWITCH__ -O2 -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE -IE:/devkitPro/libnx/include')
p=o/'link.py'
p.write_text(p.read_text().replace('/../romfs','/../shared'))
