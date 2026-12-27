import json,struct,collections
from pathlib import Path
x=Path('update.bin').read_bytes()
d={int(k,16) for k in json.load(open('d4/generated/hawaii_xex/codegen.partition.json'))['assignments']}
base=0x88f00000
def w(a):return struct.unpack_from('>I',x,a-base)[0]
refs=collections.defaultdict(list)
for off,(a,) in enumerate(struct.iter_unpack('>I',x)):
 if 0x89090000<=a<0x89ab2430 and not a%4 and a not in d and w(a) and w(a-4)==0x4e800420:refs[a].append(base+4*off)
print(len(refs),[hex(i) for i in refs[0x89406110]])
print(collections.Counter(hex(w(a)>>16) for a in refs).most_common(20))
for a in sorted(refs)[:12]: print(hex(a),hex(refs[a][0]),hex(w(a)))
import shutil
short=set(refs)
out=Path('d5')
src=Path('d4')
assert short=={0x89406110,0x890dadc8}
for mod in ['default','hawaii_xex']:
 p=Path('generated')/mod/'codegen.partition.json'
 (out/p).parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src/p,out/p)
shutil.copyfile(src/'mw12_manifest.toml',out/'mw12_manifest.toml')
(out/'hawaii_xex.toml').write_text((src/'hawaii_xex.toml').read_text()+'\n# Update 2 callbacks referenced after bctr\n'+''.join('0x%08X = { name = "sub_%08X" }\n'%(i,i) for i in sorted(short)))
(out/'entries.json').write_text(json.dumps(json.loads((src/'entries.json').read_text())+['%08X'%i for i in sorted(short)]))
for f in ['finish.py','link.py','verify.py','package.py','assemble.ps1','compare.py']:
 s=Path('d4_'+f).read_text().replace('d4','d5').replace('D4','D5').replace("prior=o/'d3'","prior=o/'d4'").replace('==36','==38').replace('all 36','all 38').replace('in (0x8982f660','in (0x89406110,0x8982f660').replace('D3','D4').replace('[-13:]','[-2:]')
 Path('d5_'+f).write_text(s)
