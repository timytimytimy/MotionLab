"""Generate typed adapters for Fortran trailing string lengths and f2c return types.
Run in tmp after the initial smoke link. Only rebuild Simbody callers, never change BLAS.
"""
import re,subprocess,shlex,shutil
from pathlib import Path
src=Path('smoke.log').read_text()
groups=re.findall(r'function signature mismatch: (\w+)\n>>> defined as \((.*?)\) -> (\w+) in prefix/[^\n]*\n>>> defined as \((.*?)\) -> (\w+) in lapack/',src)
assert len(groups)>60,len(groups)
T={'void':'void','i32':'int','f64':'double','f32':'float'}
with open('adapter.c','w') as c,open('remap.h','w') as h:
 for sym,ai,ao,bi,bo in groups:
    n,m=ai.count('i32'),bi.count('i32')
    assert n>=m and (ao=='void' or ao==bo),(sym,n,m)
    print(f'#define {sym} mlwrap_{sym}',file=h)
    args=','.join(f'int p{i}' for i in range(n))
    use=','.join(f'p{i}' for i in range(m))
    ret='' if ao=='void' else 'return '
    print('extern %s %s(%s); %s mlwrap_%s(%s){ %s%s(%s); }'%(T[bo],sym,','.join(['int']*m),T[ao],sym,args,ret,sym,use),file=c)
subprocess.run(['emcc','-O2','-c','adapter.c','-o','adapter.o'],check=True)
cmds=subprocess.check_output(['ninja','-C','simbuild','-t','commands'],text=True).splitlines()
symset={g[0] for g in groups}
Path('adapted').mkdir(exist_ok=True)
for lib in Path('prefix/lib').glob('libSimTK*.a'):
 new=Path('adapted')/lib.name
 shutil.copy(lib,new)
 lines=subprocess.check_output(['install/bin/llvm-nm','-u','-A',str(lib)],text=True).splitlines()
 users={s.split(':')[1] for s in lines if s.split()[-1] in symset}
 for obj in sorted(users):
    args=next(shlex.split(c) for c in cmds if ' -c ' in c and c.endswith('/'+obj[:-2]))
    dest=Path('adapted')/obj
    args[args.index('-o')+1]=str(dest.resolve())
    print(obj,flush=True)
    subprocess.run(args+['-include',str(Path('remap.h').resolve())],cwd='simbuild',check=True)
    subprocess.run(['emar','r',str(new),str(dest)],check=True)
