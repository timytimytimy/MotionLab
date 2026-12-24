"""Determine the least change in bar/foot axial load consistent with static capacity."""
from pathlib import Path
import numpy as np,json,sys
from scipy.optimize import linprog
from scipy.linalg import block_diag
for path in sorted(Path(sys.argv[1]).glob('*.json')):
    bench=path.name.startswith('bench')
    refs=json.loads((Path(sys.argv[2])/path.name).read_text())
    out=[]
    for i,r in enumerate(json.loads(path.read_text())):
        a,b,c=r['data']
        if bench:
            B=block_diag(*[np.array(t['arms']).T*t['caps'] for t in (b,c)])
            delta=np.array(b['d']+c['d'])
            demand=np.array(b['target']+c['target'])
            x,y,z=r['hand']
            lower,upper=-.25*y-x,.25*y-x
        else:
            t=refs[i]
            arms=np.array(t['arms'])
            B=arms*t['capacity']
            delta=np.array(a['d'])
            demand=t['demand']-arms@t['passive']
            limit=sum(x[1] for x in r['foot'])*.5
            lower,upper=-limit,limit
        result=linprog([0]*B.shape[1]+[1,1],A_eq=np.c_[B,-delta,delta],b_eq=demand,
                       bounds=[(0,1)]*B.shape[1]+[(0,max(0,upper)),(0,max(0,-lower))])
        out.append(result.x[-2]-result.x[-1] if result.success else np.nan)
    print(path.stem,'minmax',round(np.nanmin(out),1),round(np.nanmax(out),1),'changed',sum(abs(np.array(out))>.001),'infeasible',sum(np.isnan(out)))
