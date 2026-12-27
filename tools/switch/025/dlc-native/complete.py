import json,struct,shutil,re
from pathlib import Path
src=Path('update.bin').read_bytes()
d=json.load(open('candidates.json'))
def w(v):return struct.unpack_from('>I',src,v-0x88f00000)[0]
known=set(int(x,16) for x in json.load(open('generated/hawaii_xex/codegen.partition.json'))['assignments'])
more={v for v in d if w(v)>>16 in [0x3863,0x38a0] and w(v+4)>>26==18 and w(v+4)&3==0}
more.update(v for v in d if v<0x89600000 or v in (0x898de620,0x898de650,0x89aa8318,0x89aab000))
for off in range(0x190000,0xbb2400,4):
 if src[off:off+2]==b'\x3d\x60' and src[off+4:off+6]==b'\x3d\x40' and src[off+8:off+10]==b'\x38\x8b' and src[off+12:off+14]==b'\x38\x6a' and src[off+16:off+18]==b'\x38\xa0' and src[off+20]>>2==18:
  more.add(0x88f00000+off)
more-=known
print('additional entries',len(more))
o=Path('complete')
o.mkdir(exist_ok=True)
for mod in ['default','hawaii_xex']:
 dest=o/'generated'/mod
 dest.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(Path('generated')/mod/'codegen.partition.json',dest/'codegen.partition.json')
(o/'mw12_manifest.toml').write_text(Path('mw12_manifest.toml').read_text().replace('"game','"../game').replace('device/harddisk0/partition1/hawaii.xex.dll','hawaii.xex.dll'))
(o/'hawaii_xex.toml').write_text(Path('hawaii_xex.toml').read_text()+''.join('0x%08X = { name = "sub_%08X" }\n'%(i,i) for i in sorted(more)))
