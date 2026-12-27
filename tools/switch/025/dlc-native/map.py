exec(open('match.py').read().split('ids=set()')[0])
import tomllib
ids=set()
for name in ['hawaii_xex_missing','hawaii_xex']:
 ids.update(int(i,16) for i in tomllib.loads((a/'config'/(name+'.toml')).read_text(encoding='utf-8-sig'))['functions'])
def mapset(ids):
 result={}
 for n in (64,32):
  keys={x[i-base:i-base+n]:i for i in ids-result.keys()}
  seen={}
  for k in range(0x190000,len(y)-n,4):
   key=y[k:k+n]
   if key in keys:
    i=keys[key];seen[i]=k+base if i not in seen else 0
  for i,t in seen.items():
   if t and x.count(x[i-base:i-base+n])==1:result[i]=t
 return result
m=mapset(ids)
print(len(m),len(ids))
json.dump(m,open('remap.json','w'))
for i in [0x896c25b8,0x896c2c98,0x89a8bf88,0x89a8bff8]:
 print(hex(i),hex(m.get(i,0)),match(i))
extra={0x895ED088,0x893FE430,0x893F6A38,0x893FE448,0x89664418,0x890a0890}
for i in (0x896c25b8,0x896c2c98,0x89a8bf88,0x89a8bff8):
 v,n=match(i)
 if v:extra.add(v)
t='plain_memory_access = true\nmsr_sections_by_address = true\nfixed_flush_mode = true\nsingle_precision_fma = true\n[functions]\n'
for i in sorted(set(m.values())|extra):
 t+='0x%08X = { name = "sub_%08X" }\n'%(i,i)
Path('hawaii_xex.toml').write_text(t)
