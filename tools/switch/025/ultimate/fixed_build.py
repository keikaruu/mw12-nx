from compile import *
from hashlib import sha256
final=o/'fixed'
fg=final/'generated/hawaii_xex'
fo=final/'obj'
fo.mkdir(exist_ok=True)
log=(final/'codegen.log').read_text()
assert 'Done in' in log and 'Unresolved' not in log
def same(p,q): return q.exists() and p.read_bytes()==q.read_bytes()
assert same(fg/'mw12_pch.h',g/'mw12_pch.h')
assert same(final/'generated/default/module_registry.cpp',o/'generated/default/module_registry.cpp')
opts=flags('hawaii_xex/mw12_recomp.0.cpp').replace(g.as_posix(),fg.as_posix())
pch=final/'dlc.hpp'
pch.write_text('#include "'+(fg/'mw12_pch.h').as_posix()+'"\n')
def make(p):
 out=fo/(p.name+'.obj')
 flags1=opts.replace('-O3','-O0') if p.name=='mw12_register.cpp' else opts+' -include '+pch.as_posix()
 run(flags1+' -o '+out.as_posix()+' -c '+p.as_posix())
 print(p.name,flush=True)
 return out
paths=[obj/(k+'.cpp.obj') for k in ('spin_waits','hawaii_overrides')]
jobs=[]
for p in sorted(fg.glob('*.cpp')):
 if same(p,o/"final/generated/hawaii_xex"/p.name):paths.append(o/'final/obj'/(p.name+'.obj'))
 else:jobs.append(p)
print('changed',len(jobs),flush=True)
if jobs:
 run(opts+' -x c++-header '+pch.as_posix()+' -o '+pch.as_posix()+'.gch')
 with cf.ThreadPoolExecutor(8) as pool:paths.extend(pool.map(make,jobs))
assert all(p.exists() for p in paths)
rsp=final/'archive.rsp'
rsp.write_text('\n'.join(p.as_posix() for p in paths))
run('E:/devkitPro/devkitA64/bin/aarch64-none-elf-gcc-ar.exe rcs '+(final/'hawaii.a').as_posix()+' @'+rsp.as_posix())
