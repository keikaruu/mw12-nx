from common import *
target=o/'size4'
target.mkdir(exist_ok=True)
tool='E:/devkitPro/devkitA64/bin/aarch64-none-elf-'
def prepare(tag,option):
 fg={'base':a/'generated/hawaii_xex','update':o.parent/'dlc-native/d5/generated/hawaii_xex','speed':o.parent/'ultimate/fixed/generated/hawaii_xex'}[tag]
 opts=flags('hawaii_xex/mw12_recomp.0.cpp').replace(g.as_posix(),fg.as_posix()).replace('-O3',option)
 dst=target/(tag+option)
 dst.mkdir(exist_ok=True)
 pch=dst/'compact.hpp'
 if not (dst/'compact.hpp.gch').exists():
  pch.write_text('#include "'+(fg/'mw12_pch.h').as_posix()+'"\n')
  run(opts+' -x c++-header '+pch.as_posix()+' -o '+pch.as_posix()+'.gch')
 return fg,dst,opts+' -include '+pch.as_posix()
def unit(arg):
 p,dst,opts=arg
 out=dst/(p.name+'.obj')
 if not out.exists():run(opts+' -c '+p.as_posix()+' -o '+out.as_posix())
 return out
if __name__=='__main__':
 for opt in ['-Oz','-Os','-O3']:
  fg,dst,opts=prepare('update',opt)
  with cf.ThreadPoolExecutor(5) as pool:
   paths=list(pool.map(unit,[(fg/('mw12_recomp.%d.cpp'%i),dst,opts) for i in [3,20,50,100,170]]))
  print(opt,sp.check_output([tool+'size.exe','-t',*paths],text=True).splitlines()[-1],flush=True)
