import sys
sys.path.insert(0,'experiments/recruit')
from sample import *
for L,T in [(0,0),(24,18)]:
 sample(L,T)
 for j,h in enumerate(cuts):
  c=model.getCoordinateSet().get(9+3*(h-1))
  vals=[]
  for m,g in muscles:
   path=m.getGeometryPath().getCurrentPath(state)
   z=0
   for i in range(path.getSize()-1):
    a,b=path.get(i),path.get(i+1)
    x,y=[level(p.getParentFrame().findBaseFrame().getName()) for p in [a,b]]
    if (x<h)==(y<h):continue
    if x>y:a,b=b,a
    a,b=[p.getLocationInGround(state).to_numpy().copy() for p in [a,b]]
    u=(a-b)/np.linalg.norm(a-b);px,py=b[:2]-pos(frames[j])
    z+=px*u[1]-py*u[0]
   d=m.computeMomentArm(state,c)
   vals.append((abs(d-z),m.getName(),d,z))
  print(c.getName(),max(vals),sum(v[0]>1e-5 for v in vals))
  assert max(vals)[0]<1e-7
