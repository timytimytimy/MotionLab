"""Recompute cut loads of extrinsic shoulder and hip bundles from the published TL model."""
import sys,json
sys.path.insert(0,'experiments/column')
from sample import *
def anchor(name):
    if name.startswith(('humerus','scapula','clavicle')):return 18
    if name.startswith('femur'):return 0
    return level(name)
def extra(L,T):
    sample(L,T)
    origins=[pos(f) for f in frames]
    rows={}
    for m in model.getMuscles():
        n=m.getName()
        family=next((k for k in ('LD_','trap_','Ps_','SerrAnt','longissi','iliocost') if n.startswith(k)),None)
        if not family:continue
        path=m.getGeometryPath().getCurrentPath(state)
        p=[path.get(i) for i in range(path.getSize())]
        nodes=[(anchor(x.getParentFrame().findBaseFrame().getName()),x.getLocationInGround(state).to_numpy().copy()) for x in p]
        mask=0; row=np.zeros((17,3))
        for (k,a),(l,b) in zip(nodes,nodes[1:]):
            if k>l:k,l,a,b=l,k,b,a
            u=(a-b)/np.linalg.norm(a-b)
            for i,h in enumerate(cuts):
                if k<h<=l:
                    mask|=1<<i
                    x,y=b[:2]-origins[i]
                    row[i]+=[x*u[1]-y*u[0],*u[:2]]
        if not mask:continue
        cap=m.getMaxIsometricForce()
        key=(family,0 if family in ('LD_','Ps_') else mask)
        rows.setdefault(key,np.zeros(52))[:] += cap*np.r_[1,row.flatten()]
    return rows
if __name__=='__main__':
    data=[]
    for L in range(-4,37,4):
        for T in range(0,19,6):
            rows=extra(L,T)
            if not data:
                keys=sorted(rows)
                caps=[round(rows[k][0],5) for k in keys]
                print([(k,c) for (k,_),c in zip(keys,caps)])
            assert sorted(rows)==keys
            data.append([[int(round(v*1e6)) for v in rows[k][1:]/rows[k][0]] for k in keys])
    # Persist only nonzero columns. Preserve every pose including zeros.
    packed=[[j,*v] for j,v in enumerate(np.array(data).reshape(44,-1).T.tolist()) if any(v)]
    json.dump(dict(keys=keys,caps=caps,sparse=packed),open(sys.argv[2],'w'),separators=(',',':'))
