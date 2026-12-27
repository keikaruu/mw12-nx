import json,re,struct,shutil
from pathlib import Path
src=Path('../dlc-native')
m=json.load(open('mapping.json'))
x=Path('update.bin').read_bytes()
def w(i):return struct.unpack_from('>I',x,i-0x88f00000)[0]
def end(b):return b in (0,0x4e800020,0x4e800420) or b&0xfc000003==0x48000000
more=set()
for a in range(0x89090000,0x89aa1138,4):
 b=w(a)
 if b>>26==32 and b>>16&31==3 and end(w(a-4)):
  for i in range(a,a+48,4):
   t=w(i)
   if t==0x4e800420:
    if any(w(j)&0xfc1fffff==0x7c0903a6 for j in range(a,i,4)):more.add(a)
    break
   if t>>26 not in (32,31,14,24,58,40,34,36,21):break
for block in (x[:0x190000],x[0xba1138:]):
 for v, in struct.iter_unpack('>I',block):
  if 0x89090000<=v<0x89aa1138 and not v%4 and end(w(v-4)) and w(v) and (v<0x89600000 or w(v-4)==0x4e800420 or w(v)>>16 in (0x3863,0x38a0) and w(v+4)>>26==18):more.add(v)
t=(src/'d5/hawaii_xex.toml').read_text().split('[functions]')[0]+'[functions]\n'
entries={0x896CB560}|more|{int(v,16) for v in m.values()}
print(len(entries))
Path('hawaii_xex.toml').write_text(t+''.join('0x%08X = { name = "sub_%08X" }\n'%(i,i) for i in sorted(entries)))
Path('mw12_manifest.toml').write_text((src/'d5/mw12_manifest.toml').read_text().replace('../game','game'))
m['8964A808']='89639520'
Path('native').mkdir(exist_ok=True)
for f in [src/'d5/spin_waits.cpp',src/'native/hawaii_overrides.cpp']:
 s=re.sub(r'(?<=sub_)[8][9][A-F0-9]{6}|(?<=0x)89[A-F0-9]{6}',lambda x:m.get(x[0],x[0]),f.read_text())
 (Path('native')/f.name).write_text(s)
p=Path('loader.py')
p.write_text(p.read_text().replace('899C68B8','899B5228').replace('Update 2','Ultimate Speed'))
