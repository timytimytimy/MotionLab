"""Sweep at fixed frontal rotation and knee, measuring arm, active and passive torques."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/v88')
from brim import make,released,pose,atlas,osim
from native_hip import endpoints
case=released(make(dict(thigh=1,hip=1,shin=1,h=1)))
m,s,c=case
for q in range(0,156,5):
 pose(case,[q,0,90,0])
 out={}
 for b in atlas['blocks']:
  if not 0 in b['indices']:continue
  for k in b['names']:
   u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
   a=-u.computeMomentArm(s,c[0])
   i,f=endpoints(u,u.getLength(s))
   out[k]=[a,u.getLength(s),max(0,a)*(f-i),a*i]
 print(json.dumps([q,out]))
