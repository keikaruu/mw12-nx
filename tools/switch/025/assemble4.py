from size4 import *
import shutil,zlib
ar=tool+'gcc-ar.exe'
def replace(tag,paths):
 dst=target/(tag+'-Os')
 result=[dst/p.name if p.name.startswith('mw12_recomp.') else target/p.name if p.name=='mw12_register.cpp.obj' else p for p in paths]
 assert all(p.exists() and p.stat().st_size>0 for p in result)
 assert {p for p in result if p.parent==dst}==set(dst.glob('*.obj'))
 return result
def archive(path,paths):
 rsp=path.with_suffix('.rsp')
 rsp.write_text('\n'.join(p.as_posix() for p in paths))
 sp.run([ar,'rcs',path,'@'+str(rsp)],check=True)
 assert len(sp.check_output([ar,'t',path],text=True).splitlines())==len(paths)
def partial(tag):
 out=target/tag
 out.mkdir(exist_ok=True)
 paths=replace(tag,[Path(l) for l in (o/'u3'/tag/'objects.rsp').read_text().splitlines()])
 rsp=out/'objects.rsp'
 rsp.write_text('\n'.join(p.as_posix() for p in paths))
 sp.run([tool+'ld.exe','-r','-o',out/'all.o','@'+str(rsp)],check=True)
 nm=sp.check_output([tool+'nm.exe','-g','--defined-only',out/'all.o'],text=True)
 names=[l.split()[-1] for l in nm.splitlines() if l.split()[-2] in ('T','D','B','R','W','V') and (not l.split()[-1].startswith('_Z') or l.split()[-2] not in ('W','V'))]
 assert not any('XamShowDeviceSelectorUI' in k or 'XamUserGetXUID' in k for k in names)
 (out/'symbols').write_text(''.join(k+' '+tag+'_'+k+'\n' for k in names))
 sp.run([tool+'objcopy.exe','--redefine-syms='+str(out/'symbols'),out/'all.o',out/'hawaii.o'],check=True)
def build(label):
 if label=='D7':
  archive(target/'update.a',replace('update',[Path(l) for l in (o/'D6/archive.rsp').read_text().splitlines()]))
  s=(o/'d6link.py').read_text().replace('/../d6/hawaii.a','/../size4/update.a')
 elif label=='Z4':
  lib=b/'libmw12_hawaii_xex.a'
  names=sp.check_output([ar,'t',lib],text=True).splitlines()
  tmp=target/'base_native'
  tmp.mkdir(exist_ok=True)
  sp.run([ar,'x',lib,*[k for k in names if not k.startswith('mw12_recomp.')]],cwd=tmp,check=True)
  archive(target/'base.a',replace('base',[tmp/k for k in names]))
  raw=(o/'romfs/base.bin').read_bytes()
  packed=zlib.compress(raw,9)
  assert len(raw)==28042400 and zlib.decompress(packed)==raw
  (target/'base_romfs').mkdir(exist_ok=True)
  (target/'base_romfs/shaders.bin').write_bytes(packed)
  p=target/'base_shader.cpp'
  p.write_text((o/'D6/shader_library.cpp').read_text().replace('27674224','28042400').replace('mw12-u2','mw12-z4'))
  run(flags('render/shader_library.cpp')+' -I'+(src/'render').as_posix()+' -o '+(target/'base_shader.o').as_posix()+' -c '+p.as_posix())
  s=(o/'d6link.py').read_text()
  s=s[:s.index(' shutil.copyfile(d/')]+""" shutil.copyfile(d/'dlc-fix3'/('Z3T' if test else 'Z3')/'librexruntime.a',b/newlib)
 link=link.replace('libmw12_hawaii_xex.a',prefix+'/../size4/base.a '+prefix+'/../obj/select.cpp.obj')
"""+s[s.index(' link=link.replace(b.as_posix()'):]
  s=s.replace('/../d6/shader.o','/../size4/base_shader.o').replace('/../d6/romfs','/../size4/base_romfs').replace('Update 2','Base').replace("startswith('D')","startswith('Z')")
 else:
  for tag in ('speed','update'):partial(tag)
  s=(o/'u3link.py').read_text().replace("'libmw12_hawaii_xex.a '+prefix+'/../u3/speed/hawaii.o '","prefix+'/../size4/base.a '+prefix+'/../size4/speed/hawaii.o '").replace('/../u3/update/hawaii.o','/../size4/update/hawaii.o')
  assert 'size4/base.a' in s
 driver=target/(label+'link.py')
 driver.write_text(s)
 for suffix in ('T',''):
  dest=o/(label+suffix)
  dest.mkdir(exist_ok=True)
  with (dest/'build.log').open('w') as log:
   sp.run([sys.executable,driver,label+suffix],cwd=o.parents[2],stdout=log,stderr=sp.STDOUT,check=True)
  print((dest/'build.log').read_text().splitlines()[-1],flush=True)
if __name__=='__main__':
 for label in sys.argv[1:]:build(label)
