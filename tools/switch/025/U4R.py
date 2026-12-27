from pathlib import Path
import subprocess as sp,sys,shutil,concurrent.futures as cf,os,zipfile,hashlib,time
root=Path.cwd()
r=root/'app/out/release-validation'
b=r/'w-build'
d=r/'delivery'
a=root/'app/out/mw12-review/app/src'
t=d/'tester-x/src'
cmd=sp.check_output(['E:/Tools/Ninja/ninja.exe','-t','commands','mw12'],cwd=b,text=True).splitlines()
def run(line):
 print(line.split()[-1],flush=True)
 sp.run(line,cwd=b,check=True)
for label in sys.argv[1:]:
 test=label.endswith('T')
 old=d/('tester-x' if test else 'perf-x')
 out=root/'app/out/u2'/label
 out.mkdir(exist_ok=True)
 base=d/'cpu-y'/('YT' if test else 'Y')
 src=base/'src'
 prefix=os.path.relpath(out,b).replace('\\','/')
 link=cmd[-1].split(' && ')[1].replace(' -o mw12 ',' -o '+prefix+'/mw12.elf ')
 prev=os.path.relpath(base,b).replace('\\','/')
 for l in cmd:
  if ' -o CMakeFiles/mw12.dir/src/' not in l:continue
  obj=l.split(' -o ')[1].split()[0]
  new=prev+'/'+obj.split('/src/')[1].replace('/','_')
  assert (b/new).exists()
  link=link.replace(obj,new)
  print('Y object',new)
 if not test:
  for name in ['switch_perf.cpp.obj','switch_crash_hooks.c.obj']:
   obj=next(i for i in link.split() if i.endswith('/'+name))
   link=link.replace(obj,prev+'/'+name)
 lib='rexglue-out/librexruntime.a'
 newlib=prefix+'/librexruntime.a'
 shutil.copyfile(d/'rumble-z'/('ZT' if test else 'Z')/'librexruntime.a',b/newlib)
 native=root/'app/out/u2'
 obj=(native/'obj/kernel_state.cpp.obj').as_posix()
 print('kernel_state.cpp',obj,flush=True)
 reg='CMakeFiles/mw12_recomp.dir/generated/default/module_registry.cpp.obj'
 assert reg in link and 'libmw12_hawaii_xex.a' in link
 link=link.replace(reg,(native.parent/'dlc-native/d5/obj/module_registry.cpp.obj').as_posix())
 link=link.replace('libmw12_hawaii_xex.a',prefix+'/../size4/base.a '+prefix+'/../size4/speed/hawaii.o '+prefix+'/../size4/update/hawaii.o '+prefix+'/../obj/select.cpp.obj')
 link=link.replace(prev+'/render_shader_library.cpp.obj',prefix+'/../u3/shader.o')
 assert prefix+'/../u3/shader.o' in link
 print('Update 2 registry and archive',flush=True)
 run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+newlib+' '+obj)
 link=link.replace(b.as_posix()+'/'+lib,(out/'librexruntime.a').as_posix()).replace(lib,newlib)
 link=link.replace(prev+'/switch_crash_hooks.c.obj',prefix+'/switch_crash_hooks.c.obj')
 assert prefix+'/switch_crash_hooks.c.obj' in link
 run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+newlib+' '+prefix+'/../support025/logging.cpp.obj '+prefix+'/../support025/exception_handler_switch.cpp.obj')
 run(link)
 run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-strip.exe --strip-all -o '+prefix+'/strip.elf '+prefix+'/mw12.elf')
 x=(old/'mw12.nro').read_bytes()
 at=int.from_bytes(x[24:28],'little')
 off=int.from_bytes(x[at+24:at+32],'little')
 (out/'icon.jpg').write_bytes(x[at+56:at+off])
 nacp=bytearray(x[at+off:at+off+16384])
 if label.startswith('U'):
  ver=('0.2.5-'+label).encode()
  nacp[0x3060:0x3070]=ver.ljust(16,b'\0')
 for off in range(0,0x3000,0x300):
  if nacp[off]:nacp[off:off+512]=('MW12 NX - Universal'+(' TESTER' if test else '')).encode().ljust(512,b'\0')
 (out/'mw12.nacp').write_bytes(nacp)
 run('E:/devkitPro/tools/bin/elf2nro.exe '+prefix+'/strip.elf '+prefix+'/mw12.nro --nacp='+prefix+'/mw12.nacp --icon='+prefix+'/icon.jpg --romfsdir='+prefix+'/../u3/romfs')
 y=(out/'mw12.nro').read_bytes()
 print(label,len(x),len(y),x==y,hashlib.sha256(y).hexdigest(),flush=True)
