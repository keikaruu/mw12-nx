from compile import *
from hashlib import sha256
import shutil,json
final=o/'d5'
fg=final/'generated/hawaii_xex'
fo=final/'obj'
fo.mkdir(exist_ok=True)
def digest(f):
 return sha256(f.read_bytes()).digest() if f.exists() else None
def build(p,opts):
 output=fo/(p.name+'.obj')
 if not output.exists() or output.stat().st_mtime < p.stat().st_mtime:
  run(opts+' -o '+output.as_posix()+' -c '+p.as_posix())
  print(time.strftime('%H:%M:%S'),p.name,flush=True)
 return output
def native():
 s=(local/'spin_waits.cpp').read_text()
 # Use the game's own traffic and physics policy; disc-only object offsets differ.
 i=s.index('REX_HOOK_RAW(sub_892115B8)')
 j=s.index('REX_HOOK_RAW(sub_8964A770)',i)
 s=s[:i]+s[j:]
 i=s.index('  static uint64_t calls = 0, sum_ret')
 j=s.index('\n}',i)
 s=s[:i]+'  __imp__sub_8964A770(ctx, base);'+s[j:]
 p=final/'spin_waits.cpp'
 if not p.exists() or p.read_text()!=s:p.write_text(s)
 return build(p,flags('spin_waits.cpp'))
def finish():
 paths=[native(),obj/'hawaii_overrides.cpp.obj']
 assert 'Done in' in (final/'codegen.log').read_text()
 reg=final/'generated/default/module_registry.cpp'
 assert '"hawaii.xex.dll"' in reg.read_text() and 'device/harddisk0' not in reg.read_text()
 build(reg,flags('default/module_registry.cpp'))
 opts=flags('hawaii_xex/mw12_recomp.0.cpp').replace(g.as_posix(),fg.as_posix())
 pch=final/'dlc.hpp'
 if not pch.exists():pch.write_text('#include "'+(fg/'mw12_pch.h').as_posix()+'"\n')
 if not (final/'dlc.hpp.gch').exists():run(opts+' -x c++-header '+pch.as_posix()+' -o '+pch.as_posix()+'.gch')
 prior=o/'d4'
 prior_src=prior/'generated/hawaii_xex'
 previous={Path(l).name:Path(l) for l in (prior/'archive.rsp').read_text().splitlines()}
 jobs=[]
 identical=digest(fg/'mw12_pch.h')==digest(prior_src/'mw12_pch.h')
 for p in sorted(fg.glob('*.cpp')):
  old=previous.get(p.name+'.obj',obj/(p.name+'.obj'))
  if identical and digest(p)==digest(prior_src/p.name) and old.exists() and p.name.startswith('mw12_recomp.'):
   paths.append(old)
  else:jobs.append(p)
 print('compile',len(jobs),'reuse',len(paths)-2,flush=True)
 with cf.ThreadPoolExecutor(6) as pool:
  paths.extend(pool.map(lambda p:build(p,opts.replace('-O3','-O0') if p.name=='mw12_register.cpp' else opts+' -include '+pch.as_posix()),jobs))
 assert len(paths)==len(list(fg.glob('*.cpp')))+2
 rsp=final/'archive.rsp'
 rsp.write_text('\n'.join(p.as_posix() for p in paths))
 run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+(final/'hawaii.a').as_posix()+' @'+rsp.as_posix())
 print('archive ready',len(paths))
if __name__=='__main__':finish()
