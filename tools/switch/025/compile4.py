from size4 import *
for tag in ['update','base','speed']:
 fg,dst,opts=prepare(tag,'-Os')
 jobs=[(p,dst,opts) for p in sorted(fg.glob('mw12_recomp.*.cpp'))]
 print(tag,len(jobs),flush=True)
 with cf.ThreadPoolExecutor(8) as pool:
  for i,p in enumerate(pool.map(unit,jobs)):
   if i%40==0:print(time.strftime('%H:%M:%S'),tag,i,flush=True)
 print('completed',tag,flush=True)
