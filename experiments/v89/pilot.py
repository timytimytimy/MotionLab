"""Mechanisms, no motion identifiers. RLU native femoral stations and arcs."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/v88')
from brim import make,released,pose,atlas,osim
from native_hip import endpoints
case=released(make(dict(thigh=1,hip=1,shin=1,h=1)))
m,s,c=case
c[1].setRangeMin(np.radians(-50))
c[0].setRangeMax(np.radians(156))
s=m.initSystem();case=(m,s,c)
fem=m.getBodySet().get('femur_r')
def station(p):
 return p.getParentFrame().findStationLocationInAnotherFrame(s,p.getLocation(s),fem).to_numpy()
def length(u,q,r):
 pose(case,q)
 p=u.getGeometryPath().getPathPointSet()
 a,b=[station(p.get(i)) for i in [0,1]]
 A,B=np.linalg.norm(a[:2]),np.linalg.norm(b[:2])
 t=np.arctan2(a[0]*b[1]-a[1]*b[0],a[:2]@b[:2])
 cut=np.arccos(r/A)+np.arccos(r/B)
 run=np.sqrt(A*A-r*r)+np.sqrt(B*B-r*r)+r*(t%(2*np.pi)-cut)
 d=np.hypot(run,b[2]-a[2])-np.linalg.norm(b-a) if t%(2*np.pi)>cut else 0
 return u.getLength(s)+d
for a in [0,-30,-45]:
 for x in range(0,156,5):
  for key in ['semimem','semiten','bflh','addmagIsch']:
   u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(key+'_r'))
   def read(q):return length(u,[q,a,90,0],.02303131741)
   L=read(x)
   d=x+.001
   arm=(read(d)-read(x-.001))/np.radians(d-x+.001)
   pose(case,[x,a,90,0])
   i,f=endpoints(u,L)
   print(json.dumps([x,a,key,L,arm,arm*i,arm*(f-i),-u.computeMomentArm(s,c[0])]))
