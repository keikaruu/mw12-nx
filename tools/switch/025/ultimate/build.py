from compile import *
import loader
compile(o/'generated/default/module_registry.cpp',flags('default/module_registry.cpp'))
opts=flags('hawaii_xex/mw12_recomp.0.cpp')
pch=local/'dlc.hpp'
pch.write_text('#include "'+(g/'mw12_pch.h').as_posix()+'"\n')
run(opts+' -x c++-header '+pch.as_posix()+' -o '+pch.as_posix()+'.gch')
jobs=[(s,flags(s.name)) for s in local.glob('*.cpp') if s.name in ('hawaii_overrides.cpp','spin_waits.cpp')]
jobs.extend((s,opts.replace('-O3','-O0') if s.name=='mw12_register.cpp' else opts+' -include '+pch.as_posix()) for s in sorted(g.glob('*.cpp')))
with cf.ThreadPoolExecutor(8) as pool:
 paths=list(pool.map(lambda j:compile(*j),jobs))
Path('archive.rsp').write_text('\n'.join(p.as_posix() for p in paths))
run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+(o/'hawaii.a').as_posix()+' @'+(o/'archive.rsp').as_posix())
