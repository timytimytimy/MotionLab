"""One controlled angle sweep. Reuse the V79 native equilibrium calculation."""
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim,atlas,endpoints
x=json.loads(Path(sys.argv[2]).read_text().splitlines()[8])
case=make(x['scale'])
m,s,c=case
for knee in [60,x['q'][2],100]:
    previous={}
    for q in sorted([*range(80,156),x['q'][0]]):
        pose(case,[q,x['q'][1],knee,x['q'][3]])
        terms={}
        for block in atlas['blocks']:
            if 0 not in block['indices']:continue
            for k in block['names']:
                a=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
                r=-a.computeMomentArm(s,c[0])
                l=a.getLength(s)
                passive,full=endpoints(a,l)
                terms[k]=[r*passive,r*(full-passive) if r>0 else 0,r,l]
        total=np.sum(list(terms.values()),axis=0)
        if q in [90,110,120,x['q'][0],130,140,150,155]:
            print(round(knee,2),round(q,2),np.round(total[:2],1),round(sum(total[:2]),1),
              ' '.join(k+'='+str(round(sum(t[:2]),1)) for k,t in sorted(terms.items(),key=lambda z:-abs(sum(z[1][:2])))[:6]))
        if previous:
            for k,t in terms.items():
                diff=sum(t[:2])-sum(previous[k][:2])
                if abs(diff)>10:print('step',k,knee,q,diff)
        previous=terms
