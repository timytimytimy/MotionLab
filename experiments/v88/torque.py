"""Static torque audit for the released paths. Keep F0 and passive curves unchanged."""
from brim import make,released,pose,atlas,osim
from native_hip import endpoints
base=make(dict(thigh=1,hip=1,shin=1,h=1))
candidate=released(base)
def capacity(case,angle):
 m,s,c=case
 pose(case,[angle,0,90,0])
 flex=ext=passive=0
 for name in ['psoas','iliacus']:
  u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(name+'_r'))
  a=u.computeMomentArm(s,c[0])
  i,f=endpoints(u,u.getLength(s))
  ext+=max(0,-a)*(f-i);flex+=max(0,a)*(f-i);passive+=a*i
 return [round(x,3) for x in (ext,flex,passive)]
print('hip, old and new [active extension, active flexion, signed passive] Nm')
for angle in (0,30,60,90,110,120,125,130,135,140,145,150,155):
 print(angle,capacity(base,angle),capacity(candidate,angle))
