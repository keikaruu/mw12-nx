import json,struct,collections,tomllib
from pathlib import Path
base=0x88f00000
def scan(raw,gen):
 data=Path(raw).read_bytes()
 funcs=set(int(x,16) for x in json.load(open(gen+'/codegen.partition.json'))['assignments'])
 hi=max(funcs)
 def w(i):return struct.unpack_from('>I',data,i-base)[0]
 refs=collections.Counter()
 for block in (data[:0x190000],data[hi-base+4:]):
  for v, in struct.iter_unpack('>I',block):
   if 0x89090000<=v<=hi and not v%4 and v not in funcs:refs[v]+=1
 print(raw,len(refs),'refs',len(funcs),'funcs',hex(hi))
 valid={v for v in refs if w(v) and (w(v-4) in (0x4e800020,0) or w(v-4)>>26==18 and w(v-4)&3==0)}
 print(len(valid),'candidates',[(hex(k),hex(w(k)),refs[k]) for k in sorted(valid,key=refs.get,reverse=True)[:10]])
 return valid
a=scan('../browser-shaders/hawaii-decoded.bin','../mw12-review/app/generated/hawaii_xex')
b=scan('update.bin','generated/hawaii_xex')
Path('candidates.json').write_text(json.dumps(sorted(b)))
