"""Measure arcs from the actual OpenSim tangency stations, independent of the JS solver."""
import sys,json,math,numpy as np
sys.path.insert(0,'experiments/d13')
from hip import human,pose
from native import osim
def length(case,k):
    m,s,_=case
    muscle=m.getMuscles().get(k+'_r')
    raw=muscle.getLength(s)
    points=muscle.getGeometryPath().getCurrentPath(s)
    total=0.
    for j in range(1,points.getSize()):
        a,b=points.get(j-1),points.get(j)
        def world(p):
            return p.getParentFrame().findStationLocationInGround(s,p.getLocation(s)).to_numpy()
        if a.getName()=='pwpt1' and b.getName()=='pwpt2':
            frame=a.getParentFrame()
            key=('GasMed' if k=='gasmed' else 'GasLat')+('_at_shank_r' if frame.getName()=='tibia_r' else '_at_condyles_r')
            obj=osim.WrapCylinder.safeDownCast(m.getBodySet().get(frame.getName()).getWrapObjectSet().get(key))
            t=obj.getTransform()
            axis=np.array([t.R().get(i,2) for i in range(3)])
            r=obj.get_radius()
            v=b.getLocation(s).to_numpy()-a.getLocation(s).to_numpy()
            rise=v@axis
            arc=2*r*math.asin(min(1,np.linalg.norm(v-rise*axis)/(2*r)))
            total+=math.hypot(arc,rise)
        else:
            total+=np.linalg.norm(world(a)-world(b))
    return [raw,total,points.getSize()]
out=[]
for row in json.load(open('experiments/d12/heldout.json')):
    case=human(row['scales'])
    trial=[]
    for q in json.load(open('experiments/d12/reference.json'))['poses']:
        pose(case,q)
        trial.append({k:length(case,k) for k in ('gasmed','gaslat')})
    out.append(trial)
print(json.dumps(out))
