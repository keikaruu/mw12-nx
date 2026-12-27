from pathlib import Path
import re,json,struct
src=Path('../dlc-native')
exec(Path('match.py').read_text().split('ids=set()')[0].replace('../browser-shaders/hawaii-decoded.bin','../dlc-native/update.bin'))
ids={int(i,16) for i in re.findall('0x([0-9A-F]{8})',(src/'d5/hawaii_xex.toml').read_text())}
hooks=[src/'d5/spin_waits.cpp',src/'native/hawaii_overrides.cpp']
required=set()
for f in hooks:
 required.update(int(i,16) for i in re.findall(r'REX_HOOK_RAW\(sub_(89[0-9A-F]{6})',f.read_text()))
required.update([0x8964a808,0x89999018,0x898c1160,0x890a0890])
exec((src/'map.py').read_text().split('def mapset')[1].split('m=mapset')[0].join(['def mapset','']))
m=mapset(ids|required)
for i in required|{int(k,16) for k in json.load(open(src/'d5/entries.json'))}:
 if i not in m:
  v,n=match(i)
  if v:m[i]=v
for i in sorted(required):print(hex(i),hex(m.get(i,0)),flush=True)
print(len(m),len(ids))
Path('mapping.json').write_text(json.dumps({f'{k:08X}':f'{v:08X}' for k,v in m.items()}))
