"""Virtual work of a transverse material strain on reference TL abdominal fibres.
The scalar coordinate e dilates the transverse plane by 1+e at fixed height.
dL/de is computed from all path segments. Check it by central differences."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/column')
from sample import *
def anchor(n):
    if n.startswith('Abd_'):return 6-int(n[-1])
    return level(n)
def extract(L,T):
    g,c,f,w=sample(L,T)
    centers=[pos(v) for v in frames]
    rows={};keys=set()
    for m in model.getMuscles():
        n=m.getName();k=group(n)
        if k is None and not n.startswith('TR'):continue
        tr=n.startswith('TR')
        path=m.getGeometryPath().getCurrentPath(state)
        p=[path.get(i) for i in range(path.getSize())]
        nodes=[(anchor(x.getParentFrame().findBaseFrame().getName()),x.getLocationInGround(state).to_numpy().copy()) for x in p]
        mask=0; row=np.zeros((17,3));dL=0
        for (i,a),(j,b) in zip(nodes,nodes[1:]):
            if i>j:i,j,a,b=j,i,b,a
            v=a-b;ell=np.linalg.norm(v)
            if ell<1e-10:continue
            u=v/ell
            dl=(v[0]**2+v[2]**2)/ell
            def span(e):return np.linalg.norm(v*[1+e,1,1+e])
            assert abs(dl-(span(1e-5)-span(-1e-5))/2e-5)<1e-8
            dL+=dl
            for z,h in enumerate(cuts):
                if i<h<=j:
                    mask|=1<<z
                    x,y=b[:2]-centers[z]
                    row[z]+=[x*u[1]-y*u[0],*u[:2]]
        if mask and not tr:keys.add((k,mask))
        if k not in (2,3,4) and not tr:continue
        cap=m.getMaxIsometricForce()
        code=(10 if tr else k,mask,n.split('_')[0] if tr or not mask else '')
        rows.setdefault(code,np.zeros(53))[:] += cap*np.r_[1,dL,row.flatten()]
    order=sorted(keys)
    assert [k for k,_ in order]==g
    out=[]
    for (family,mask,name),v in sorted(rows.items()):
        index=order.index((family,mask)) if family!=10 and mask else -1
        if index>=0:assert abs(v[0]-c[index])<1e-5 and np.allclose(v[2:]/v[0],w[index].flatten())
        out.append(([family,index,name,float(v[0])],(v[1:2] if index>=0 else v[1:])/v[0]))
    return out
data=[]
for L in range(-4,37,4):
 for T in range(0,19,6):
    out=extract(L,T)
    if not data:
        keys=[v[0] for v in out]
        print(keys)
        print('dilation capacity at first sample',sum(k[-1]*v[0] for k,v in out))
    assert keys==[k for k,v in out]
    data.append([np.round(v,9).tolist() for k,v in out])
json.dump(dict(keys=keys,data=data),open(sys.argv[2],'w'),separators=(',',':'))
