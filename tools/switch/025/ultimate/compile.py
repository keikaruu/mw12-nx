from pathlib import Path
import subprocess as sp,re,sys,concurrent.futures as cf,os,time
o=Path.cwd()
r=o.parent/'release-validation'
b=r/'w-build'
a=o.parent/'mw12-review/app'
src=r/'delivery/cpu-y/Y/src'
g=o/'generated/hawaii_xex'
obj=o/'obj'
obj.mkdir(exist_ok=True)
local=o/'native'
local.mkdir(exist_ok=True)
cmd=sp.check_output(['E:/Tools/Ninja/ninja.exe','-t','commands','mw12'],cwd=b,text=True).splitlines()
def flags(name):
 l=next(l for l in cmd if l.endswith('/'+name) and ' -c ' in l)
 return l.split(' -MD ')[0].split(' -Winvalid-pch')[0].replace((a/'generated/hawaii_xex').as_posix(),g.as_posix()).replace('-DMW12_HOT_REWRITES=1','')+' -I'+src.as_posix()
def run(line):
 p=sp.run(line,cwd=b,capture_output=True,text=True,errors='replace')
 if p.returncode:print(p.stdout[-900:],p.stderr[:1600],flush=True);raise RuntimeError(line[-120:])
def compile(source,opts):
 output=obj/(source.name+'.obj')
 if output.exists() and output.stat().st_mtime>source.stat().st_mtime:return output
 run(opts+' -o '+output.as_posix()+' -c '+source.as_posix())
 print(time.strftime('%H:%M:%S'),source.name,flush=True)
 return output
def hooks():
 m={k:v for k,v,n in (l.split() for l in Path('matches.txt').read_text().splitlines()) if int(n)>=64}
 m.update({'89649DA0':'89664418','89630428':'8964A808'})
 for name in ['hawaii_overrides.cpp','spin_waits.cpp']:
  s=(src/name).read_text(encoding='utf-8-sig')
  if name.startswith('hawaii'):
   lines=s.splitlines(True)
   s=''.join(lines[:342]+lines[1002:1018])
  s=re.sub(r'(?<=sub_)[8][9][A-F0-9]{6}|(?<=0x)89[A-F0-9]{6}',lambda x:m.get(x[0],x[0]),s)
  (local/name).write_text(s,encoding='utf-8')
if __name__=='__main__':
 hooks()
 opts=flags('hawaii_xex/mw12_recomp.0.cpp')
 print(opts,flush=True)
 pch=local/'dlc.hpp'
 if not pch.exists():pch.write_text('#include "'+(g/'mw12_pch.h').as_posix()+'"\n')
 if not (local/'dlc.hpp.gch').exists():run(opts+' -x c++-header '+pch.as_posix()+' -o '+pch.as_posix()+'.gch')
 jobs=[(s,flags(s.name)) for s in local.glob('*.cpp') if s.name in ('hawaii_overrides.cpp','spin_waits.cpp')]
 jobs.extend((s,opts+' -include '+pch.as_posix()) for s in sorted(g.glob('*.cpp')))
 print(len(jobs),'units',flush=True)
 with cf.ThreadPoolExecutor(9) as pool:
  paths=list(pool.map(lambda j:compile(*j),jobs))
 Path('archive.rsp').write_text('\n'.join(p.as_posix() for p in paths))
 run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+(o/'hawaii.a').as_posix()+' @'+(o/'archive.rsp').as_posix())
