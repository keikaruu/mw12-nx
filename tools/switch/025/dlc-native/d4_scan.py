import json,struct,collections
from pathlib import Path
x=Path('update.bin').read_bytes()
d={int(k,16) for k in json.load(open('d3/generated/hawaii_xex/codegen.partition.json'))['assignments']}
base=0x88f00000
def w(a):return struct.unpack_from('>I',x,a-base)[0]
def end(b):return b in (0,0x4e800020,0x4e800420) or b&0xfc000003==0x48000000
refs=collections.defaultdict(list)
short=set()
for a in range(0x89090000,0x89ab2430,4):
 b=w(a)
 if b&0xfc1f0000==0x3c000000 and 0x8909<=b&65535<=0x89ac:
  r=b>>21&31
  for i in range(a+4,a+68,4):
   t=w(i)
   if t>>26==14 and t>>16&31==r or t>>26==24 and t>>21&31==r:
    v=((b&65535)<<16)+(t&65535)-(65536 if t>>26==14 and t&32768 else 0)
    if 0x89090000<=v<0x89ab2430 and v%4==0 and v not in d and w(v) and end(w(v-4)):refs[v].append(a)
   if t>>21&31==r and t>>26 in (14,15,32,34,40,58):break
 if a not in d and end(w(a-4)) and b>>26==32 and b>>16&31==3:
  for i in range(a,a+48,4):
   t=w(i)
   if t==0x4e800420:
    if any(w(j)&0xfc1fffff==0x7c0903a6 for j in range(a,i,4)):short.add(a)
    break
   if t>>26 not in (32,31,14,24,58,40,34,36,21):break
print(len(refs),len(short),len(short&refs.keys()),[hex(v) for v in refs[0x8982f660]])
print(collections.Counter(hex(w(a)>>16) for a in refs).most_common(25))
print([hex(a) for a in sorted(short)[:20]])
for a in sorted(refs):
 if not 0x89090000<=w(a)<0x89ab2430:print('%08X'%a,len(refs[a]),x[a-base:a-base+16].hex())
import shutil
out=Path('d4')
src=Path('d3')
assert 0x8982f660 in short and len(refs[0x8982f660])==85
for mod in ['default','hawaii_xex']:
 p=Path('generated')/mod/'codegen.partition.json'
 (out/p).parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src/p,out/p)
shutil.copyfile(src/'mw12_manifest.toml',out/'mw12_manifest.toml')
(out/'hawaii_xex.toml').write_text((src/'hawaii_xex.toml').read_text()+'\n# Update 2 indirect tail calls\n'+''.join('0x%08X = { name = "sub_%08X" }\n'%(i,i) for i in sorted(short)))
(out/'entries.json').write_text(json.dumps(json.loads((src/'entries.json').read_text())+['%08X'%i for i in sorted(short)]))
for f in ['finish.py','link.py','verify.py','package.py','assemble.ps1']:
 s=Path('d3_'+f).read_text().replace('d3','d4').replace('D3','D4').replace("prior=o/'complete'","prior=o/'d3'").replace('==23','==36').replace('all 23','all 36').replace('in (0x89886760','in (0x8982f660,0x89886760')
 Path('d4_'+f).write_text(s)
