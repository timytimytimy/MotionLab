"""Same 90° knee as PMC5534143, hip flexion sweep. Isolated positive
extension envelope and signed passive offset. Not a dynamometer replication."""
import sys,numpy as np
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim,atlas,endpoints
case=make(dict(thigh=1,hip=1,shin=1,h=1))
m,s,c=case
for q in (0,30,60,90,120,125,130,135,140):
 pose(case,[q,0,90,0])
 cap=pas=0
 for b in atlas['blocks']:
  if not 0 in b['indices']:continue
  for k in b['names']:
   u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
   a=-u.computeMomentArm(s,c[0])
   i,f=endpoints(u,u.getLength(s))
   cap+=max(0,a)*(f-i);pas+=a*i
 print(q,cap,pas,cap/(75.337*1.71670807153))
