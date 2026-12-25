"""Frame-level native joint path comparison. Reads the V66 exported frames."""
import json,sys,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from hip import human,pose,path,atlas
source=Path(sys.argv[2])
output=Path(sys.argv[3])
tendons=json.loads(Path('src/biomechanics/human/leg/tendons.json').read_text())['paths']
def solve(case,q):
    pose(case,q)
    arms=[];caps=[];preload=[];lengths=[]
    for b in atlas['blocks']:
        for name in b['names']:
            axes=b['indices']
            length,*arm,cap,passive=path(case,name,axes)
            f0,slack,opt,alpha=tendons[name]
            arms.append([dict(zip(axes,arm)).get(i,0) for i in range(4)])
            caps.append(2.5*cap/(1+.04*slack*math.cos(alpha)**2/opt))
            preload.append(passive)
            lengths.append(length)
    return np.array(arms).T,np.array(caps),np.array(preload),np.array(lengths)
for key in ['base','long','short','forearm','wide']:
    scale=json.loads((source/('squat-'+key+'.json')).read_text())[0]['scale']
    case=human([scale[k] for k in ['thigh','hip','shin','h']])
    for motion in ['squat','sumo-deadlift','deadlift','bench']:
        rows=json.loads((source/(motion+'-'+key+'.json')).read_text())
        cache={}
        result=[]
        for r in rows:
            q=r['q']['l'].copy()
            g=r['angles']
            if '--pelvis' not in sys.argv:q[0]+=math.degrees(g['pelvis']-g['pitch'])
            label=tuple(np.round(q,6))
            if label not in cache:cache[label]=solve(case,q)
            M,F,P,L=cache[label]
            demand=np.array([v[1] for v in r['moments'][:4]])
            lp=linprog(np.ones(len(F)),A_eq=M*F,b_eq=demand-M@P,bounds=(0,1))
            result.append(dict(q=q,demand=demand.tolist(),feasible=bool(lp.success),arms=M.round(8).tolist(),
                               length=L.round(7).tolist(),capacity=F.round(4).tolist(),passive=P.round(4).tolist()))
        print(motion,key,len(cache),'infeasible',[i for i,x in enumerate(result) if not x['feasible']],flush=True)
        (output/(motion+'-'+key+'.json')).write_text(json.dumps(result,allow_nan=False))
