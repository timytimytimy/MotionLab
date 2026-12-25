"""python experiments/d13/thorax.py "$TL" BASELINE OUTPUT"""
import sys,json,math,functools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,'experiments/column')
import sample as tl
levels=list(range(6,17))
inputs=Path(sys.argv[2])
output=Path(sys.argv[3])
def riblines():
    for m,g in tl.muscles:
        if g!=6:continue
        path=m.getGeometryPath().getCurrentPath(tl.state)
        assert path.getSize()==2
        ends=[]
        for i in [0,1]:
            p=path.get(i)
            ends.append((tl.level(p.getParentFrame().findBaseFrame().getName()),p.getLocationInGround(tl.state).to_numpy().copy()))
        (low,u),(high,v)=sorted(ends)
        assert low+1==high
        j=high-1
        x,y=v[:2]-tl.pos(tl.frames[j])
        d=(u-v)/np.linalg.norm(u-v)
        yield m,j,np.array([x*d[1]-y*d[0],*d[:2]])
groups,caps,f,w=tl.sample(0,0)
names={}
for m,j,a in riblines():
    names[m.getName()]=int(a[0]<0)
    # Verify geometric cross product against OpenSim generalized virtual work.
    arm=m.computeMomentArm(tl.state,tl.model.getCoordinateSet().get(9+3*j))
    assert abs(a[0]-arm)<1e-6,(a,arm)
indices=[i for i,g in enumerate(groups) if g==6]
assert [np.argmax(abs(w[i,:,0])) for i in indices]==levels
def split():
    pools=np.zeros((2,11,4))
    for m,j,a in riblines():
        pools[names[m.getName()],j-6]+=m.getMaxIsometricForce()*np.r_[1,a]
    return pools
pools=split()
assert np.allclose(pools[:,:,0].sum(axis=0),caps[indices])
assert np.allclose(pools[:,:,1:].sum(axis=0),np.array([w[i,j,:]*caps[i] for i,j in zip(indices,levels)]))
def get(L,T):
    for i in range(17):
        tl.model.getCoordinateSet().get(9+3*i).setValue(tl.state,-math.radians(L/5 if i<5 else T/12),False)
    tl.model.getCoordinateSet().get('Abs_FE').setValue(tl.state,-math.radians(.6*L),False)
    tl.model.realizePosition(tl.state)
    return split()
grid=np.array([get(L,T) for L in range(-4,37,4) for T in range(0,19,6)])
for j in [7,8,9,10]:
    print('T',11-j,'Nm by pool',pools[:,j,1],pools[:,j,0],flush=True)
(output/'rib.json').write_text(json.dumps(dict(indices=indices,data=grid.round(8).tolist()),separators=(',',':'))+'\n')
# Check negative cut capacity at every frame with a separate bounded LP.
report={}
for file in sorted(inputs.glob('*.json')):
    if file.name.startswith('elbow'):continue
    fail=0
    peak=0
    for frame in json.loads(file.read_text()):
        g=frame['angles']
        L=math.degrees(g['pitch']-g['pelvis'])+(g.get('flex') or {}).get('lumbar',0)
        data=get(L,(g.get('flex') or {}).get('thoracic',0))
        for j in range(11):
            target=frame['moments'][-11+j][1]
            if target>=0:continue
            arm=data[:,j,1]*2.5*frame['scale']['torso']
            assert math.isfinite(target)
            r=linprog([1,1],A_eq=arm[None],b_eq=[target],bounds=(0,1))
            if not r.success:fail+=1
            else:peak=max(peak,max(r.x))
    report[file.stem]=[fail,round(float(peak),5)]
print(report)
(output/'rib-check.json').write_text(json.dumps(report,indent=2)+'\n')
