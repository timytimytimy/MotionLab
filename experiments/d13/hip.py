"""Generate extended-angle properties, preserving the reference model on disk."""
from pathlib import Path
import math,sys,numpy as np,json,itertools
sys.path.insert(0,'experiments/d12')
from native import model,leg,atlas
def human(scales):
    m,s=model(leg,scales)
    c=m.getCoordinateSet().get('hip_flexion_r')
    c.setRangeMax(math.radians(145))
    s=m.initSystem()
    return m,s,[m.getCoordinateSet().get(k+'_r') for k in atlas['axes']]
def pose(case,q):
    m,s,coords=case
    for c,v in zip(coords,q):
        c.setValue(s,math.radians(v),False)
    m.assemble(s)
    m.realizeVelocity(s)
    assert max(abs(math.degrees(c.getValue(s))-v) for c,v in zip(coords,q))<.001
def path(case,k,axes):
    m,s,coords=case
    u=m.getMuscles().get(k+'_r')
    force=u.getMaxIsometricForce()*u.getCosPennationAngle(s)
    return [u.getLength(s),*[u.computeMomentArm(s,coords[j]) for j in axes],
            force*u.getActiveForceLengthMultiplier(s)*u.getForceVelocityMultiplier(s),
            force*u.getPassiveForceMultiplier(s)]
def table(case,grid):
    out=[]
    for b in atlas['blocks'][:2]:
        axes=b['indices']
        rows=[]
        for a in itertools.product(*(grid[i] for i in axes)):
            q=list(a)+[0.]*(4-len(a))
            pose(case,q)
            values=[path(case,k,axes) for k in b['names']]
            if q[2]==140:
                j=b['names'].index('recfem')
                if values[j][3]>0:
                    # Do not mix the opposite wrapping branch into lower angles.
                    for a in range(139,129,-1):
                        pose(case,[*q[:2],a,0])
                        v=path(case,'recfem',axes)
                        if v[3]<0:
                            values[j]=v
                            print('branch',q,a,flush=True)
                            break
            rows.append(values)
        out.append(np.array(rows))
    return out
if __name__=='__main__':
    base=human([1]*4)
    if '--probe' in sys.argv:
        for i in [115,120,125,130,135,140,145]:
            for knee in [90,130,140]:
                pose(base,[i,-25,knee,10])
                print(i,knee,[(k,round(v[0],3),round(v[1]*1000),round(v[2]*1000),round(v[-1])) for k in ['glmax1','recfem','bflh','psoas'] for v in [path(base,k,[0,2])]])
        sys.exit()
    grids=[list(range(110,146,5)),list(range(-50,21,10)),list(range(0,141,10))]
    data=table(base,grids)
    blocks=[]
    for b,x in enumerate(data):
        print(b,x.shape,flush=True)
        a=np.rint(x*np.array([1e5]+[1e6]*(b+2)+[10,10])).astype(int)
        blocks.append(a[..., :-2].flatten().tolist())
    output=dict(sha=atlas['sha256'],grids=grids,blocks=blocks)
    Path(sys.argv[2]).write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
