import struct,re,json
from pathlib import Path
base=0x88f00000
a=Path('../mw12-review/app')
def norm(p):
 d=Path(p).read_bytes()
 return b''.join(struct.pack('>I',v & (0xfc000003 if v>>26==18 else 0xffff0003 if v>>26==16 else 0xffff0000 if v>>26 in (14,15,24,25) else 0xffffffff)) for v, in struct.iter_unpack('>I',d))
x=norm('../browser-shaders/hawaii-decoded.bin')
y=norm('update.bin')
def match(addr):
 at=addr-base
 for n in (256,128,64,40,24,16):
  key=x[at:at+n]
  pos=y.find(key)
  if pos>=0 and not pos%4 and y.find(key,pos+1)<0 and x.find(key)==at and x.find(key,at+1)<0:return (pos+base,n)
 return (0,0)
ids=set()
for f in ['hawaii_overrides','spin_waits','audio_dsp','frame_trace_hooks','gpu_wait_diag','frame_trace_d3d']:
 s=(a/'src'/(f+'.cpp')).read_text()
 if f=='hawaii_overrides':s=s.split('#if MW12_DIAGNOSTICS  // ---- diagnostics ---')[0]
 ids.update(int(i,16) for i in re.findall(r'\b(89[0-9A-F]{6})\b|', '') if i)
 ids.update(int(i,16) for i in re.findall(r'(?:sub_|0x|\()([8][9][0-9A-F]{6})',s))
for i in sorted(ids):
 p,n=match(i);print('%08X %08X %d'%(i,p,n),flush=True)
