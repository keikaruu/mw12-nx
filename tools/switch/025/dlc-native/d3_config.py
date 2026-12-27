import json,struct,shutil
from pathlib import Path
src=Path('complete')
out=Path('d3')
out.mkdir(exist_ok=True)
x=Path('update.bin').read_bytes()
d=json.load(open(src/'generated/hawaii_xex/codegen.partition.json'))['assignments']
def w(p):return struct.unpack_from('>I',x,p-0x88f00000)[0]
extra=[]
for i in range(0x89090000,0x89ab2430,4):
 if w(i+12)!=0x4e800420 or '%08X'%i in d or (w(i)&0xfc1fffff)!=0x80030000:continue
 r=w(i)>>21&31;t=w(i+4)>>21&31
 if (w(i+4)&0xfc1f0000)!=(0x80000000|(r<<16)) or w(i+8)!=(0x7c0903a6|(t<<21)):continue
 b=w(i-4)
 if b in (0,0x4e800420,0x4e800020) or (b&0xfc000003)==0x48000000:extra.append(i)
assert 0x89886760 in extra
for mod in ['default','hawaii_xex']:
 dest=out/'generated'/mod
 dest.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src/'generated'/mod/'codegen.partition.json',dest/'codegen.partition.json')
shutil.copyfile(src/'mw12_manifest.toml',out/'mw12_manifest.toml')
(out/'hawaii_xex.toml').write_text((src/'hawaii_xex.toml').read_text()+'\n# Update 2 virtual dispatch thunks with established entry boundaries\n'+''.join('0x%08X = { name = "sub_%08X" }\n'%(i,i) for i in extra))
(out/'entries.json').write_text(json.dumps(['%08X'%i for i in extra]))
