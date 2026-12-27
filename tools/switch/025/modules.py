from common import *
import struct
tool='E:/devkitPro/devkitA64/bin/aarch64-none-elf-'
disc=(o.parent/'browser-shaders/hawaii-decoded.bin').read_bytes()
for tag,folder,sub,addr in [('speed','ultimate','fixed',[0x89887330,0x89888038,0x8988df10,0x88f56748]),('update','dlc-native','d5',[0x898989e0,0x898996e8,0x8989f5b8,0x88f57e68])]:
 d=o.parent/folder
 out=o/tag
 out.mkdir(exist_ok=True)
 raw=(d/'update.bin').read_bytes()
 base=0x88f00000
 def check(a,b,size):
  for j in range(0,size,4):
   w=struct.unpack_from('>I',disc,a-base+j)[0]
   t=struct.unpack_from('>I',raw,b-base+j)[0]
   assert w==t or (w>>26==18 and (t^w)&0xfc000003==0) or (w in (0xc0a85ba8,0xc1275ba8) and t==(w&0xffff0000)|(addr[-1]&65535)),(hex(a),hex(j))
 assert raw[addr[-1]-base:addr[-1]-base+4]==disc[0x55ba8:0x55bac]
 audio=(src/'audio_dsp.cpp').read_text(encoding='utf-8-sig')
 s=audio[:audio.index('// The generated timer leaf')]+'}\n'
 for a,v,n in zip([0x8987E3B8,0x8987F0C0,0x89884F90],addr,[460,304,444]):
  check(a,v,n)
  start=audio.index('REX_HOOK_RAW(sub_%08X)'%a)
  s+=audio[start:audio.index('\n}',start)+2]+'\n'
  s=s.replace('%08X'%a,'%08X'%v)
 s='extern "C" bool mw12_dlc_dsp_enabled();\n'+s.replace('return on;', 'return on || !mw12_dlc_dsp_enabled();',1)
 s=s.replace('88F55BA8','%08X'%addr[-1])
 spin=(d/('native' if tag=='speed' else 'd5')/'spin_waits.cpp').read_text()
 def decl(m):return 'REXCVAR_DECLARE('+dict(BOOL='bool',DOUBLE='double',INT32='int32_t')[m[1]]+', '+m[2]+');'
 paths=[]
 for name,code in [('audio_dsp.cpp',s),('spin_waits.cpp',spin)]:
  p=out/name
  code=re.sub(r'REXCVAR_DEFINE_(\w+)\((\w+),.*?\);(?=\n)',decl,code,flags=re.S)
  p.write_text(code)
  objp=out/(name+'.obj')
  run(flags(name)+' -o '+objp.as_posix()+' -c '+p.as_posix())
  paths.append(objp)
 paths.extend(Path(l) for l in (d/sub/'archive.rsp').read_text().splitlines() if not l.endswith(('spin_waits.cpp.obj','mw12_register.cpp.obj')))
 rsp=out/'objects.rsp'
 rsp.write_text('\n'.join(p.as_posix() for p in paths))
 print(tag,len(paths),flush=True)
 sp.run([tool+'ld.exe','-r','-o',out/'all.o','@'+str(rsp)],check=True)
 nm=sp.check_output([tool+'nm.exe','-g','--defined-only',out/'all.o'],text=True)
 names=[l.split()[-1] for l in nm.splitlines() if l.split()[-2] in ('T','D','B','R','W','V') and (not l.split()[-1].startswith('_Z') or l.split()[-2] not in ('W','V'))]
 print(len(names),[k for k in names if 'sub_' not in k][:24],flush=True)
 (out/'symbols').write_text(''.join(k+' '+tag+'_'+k+'\n' for k in names))
 sp.run([tool+'objcopy.exe','--redefine-syms='+str(out/'symbols'),out/'all.o',out/'hawaii.o'],check=True)
