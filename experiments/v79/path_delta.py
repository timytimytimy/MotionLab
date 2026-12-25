"""Frame-level signed residual comparison and total absolute tension change on matched IDs."""
import sys,json,numpy as np
from pathlib import Path
from collections import defaultdict
def values(d,file):return map(json.loads,open(d/file))
a,b=map(Path,sys.argv[1:3])
before,after=list(values(a,'ids')),list(values(b,'ids'))
group=defaultdict(list)
indices=[]
for x,y in zip(before,after,strict=True):
    assert set(x)<=set(y) and len(set(y))==len(y)
    indices.append([y.index(k) for k in x])
for x,y in zip(values(a,'all'),values(b,'all'),strict=True):
    k=[x[l] for l in ['id','key','name','i']]
    assert k==[y[l] for l in ['id','key','name','i']]
    f,g=np.array(x['forces']),np.array(y['forces'])
    ix=indices[int(k[0]=='elbow-demo')]
    diff=float(abs(f-g[ix]).sum())
    group[k[0]].append((diff,abs(f).sum()))
    print(json.dumps([*k,x['unmet'],y['unmet'],x['worst'],y['worst'],diff,y.get('diagnosis')]))
for key,rows in group.items():
    num,den=np.sum(rows,axis=0)
    print(key,'L1',num/den,file=sys.stderr)
