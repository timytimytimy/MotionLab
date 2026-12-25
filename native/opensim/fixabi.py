from pathlib import Path
import subprocess as sp,shlex,re
with open('adapter2.c','w') as c,open('remap2.h','w') as h:
 for s,n,k in [('dgeqrf_',8,8),('dtrsv_',11,8),('dgbtrs_',12,11),('dgbtrf_',8,8)]:
    print('#define',s,'mlwrap_'+s,file=h)
    print('extern int %s(%s);void mlwrap_%s(%s){ %s(%s); }'%(s,','.join(['int']*k),s,','.join('int a%d'%i for i in range(n)),s,','.join('a%d'%i for i in range(k))),file=c)
sp.run(['emcc','-c','adapter2.c','-o','adapter2.o'],check=True)
for path,obj,archive in [('simbuild','cpodes_lapack.c.o','adapted/libSimTKmath.a'),('osimbuild','WrapEllipsoid.cpp.o','osimbuild/libosimSimulation.a')]:
 commands=sp.check_output(['ninja','-C',path,'-t','commands'],text=True).splitlines()
 cmd=next(c for c in commands if ' -c ' in c and c.endswith('/'+obj[:-2]))
 cmd=re.sub(r'-Xclang -include-pch -Xclang [^ ]+','',cmd)
 cmd=re.sub(r'-Xclang -include -Xclang [^ ]+','',cmd)
 args=shlex.split(cmd)
 dest=Path('adapted')/obj
 args[args.index('-o')+1]=str(dest.resolve())
 sp.run(args+['-include',str(Path('remap.h').resolve()),'-include',str(Path('remap2.h').resolve())],cwd=path,check=True)
 sp.run(['emar','r',archive,str(dest)],check=True)
