"""Audit grounded end frames. Bound hand preload with the original plate share."""
import json,sys,numpy as np
from pathlib import Path
from scipy.optimize import linprog
from activation import limits
root=Path(sys.argv[1])
for path in sorted(root.glob('sumo-deadlift-*.json')):
    data=json.loads(path.read_text())
    motion=json.loads((Path(sys.argv[2])/path.name).read_text())
    a=motion[59]['a'][:40]
    bounds=[limits(x,4/60) for x in a]
    last=data[-1]
    M=np.array(last['arms'])
    t=np.array(last['demand'])-M@last['passive']
    F=np.array(last['capacity'])
    # Sample contact direction using the last two constant-pose frames and
    # their distinct vertical supports. The framewise WASM solver instead
    # recomputes the complete inverse problem for this perturbation.
    a,b=motion[-2:]
    df=sum(x['forceN'][1] for x in a['contact'])-sum(x['forceN'][1] for x in b['contact'])
    def original(r):
        return np.array([v[1] for v in r['moments'][:4]])
    delta=(original(a)-original(b))/df
    lp=linprog([0]*40+[1],A_eq=np.c_[M*F,-delta],b_eq=t,bounds=bounds+[(0,981)])
    print(path.stem,round(lp.fun,2) if lp.success else 'unresolved')
