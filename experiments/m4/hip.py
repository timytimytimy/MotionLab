"""Static limit on hip extension from native OpenSim at observed angles and orientations."""
import sys,json,numpy as np,math
from scipy.optimize import brentq
sys.path.insert(0,'experiments/m3')
from transfer import make,pose,osim
from native import atlas
from envelope import envelope
case=make(dict(thigh=1,hip=1,shin=1,h=1))
m,s,coords=case
for r in map(json.loads,open(sys.argv[2])):
 if r['i'] not in (0,8,19,30) or r['id']=='bench':continue
 pose(case,r['q'])
 a=[];cap=[];idle=[]
 for block in atlas['blocks']:
  for k in block['names']:
   u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
   a.append([u.computeMomentArm(s,c) for c in coords])
   L=u.getLength(s);o=u.getOptimalFiberLength();T=u.getTendonSlackLength()
   h=math.sin(u.getPennationAngleAtOptimalFiberLength())
   def force(act):
    def residual(e):
     z=max(u.getMinimumFiberLength()/o,math.hypot(max(0,(L-T*(1+e))/o),h))
     return (u.getActiveForceLengthCurve().calcValue(z)*act+u.getFiberForceLengthCurve().calcValue(z))*math.sqrt(1-(h/z)**2)-u.getTendonForceLengthCurve().calcValue(1+e)
    e=brentq(residual,0,2) if residual(0)>0 else 0
    return u.getMaxIsometricForce()*u.getTendonForceLengthCurve().calcValue(1+e)
   idle.append(force(0));cap.append(force(1))
 l=r['leg'];A=np.array(a)[:,0]
 b=dict(arms=a,passive=idle,caps=np.array(cap)-idle,target=l['target'])
 print(r['id'],r['i'],round(r['q'][0],1),'required',round(-l['target'][0],1),'max isolated',round(-(np.where(A<0,cap,idle)@A),1),'joint LP',envelope(b,slice(4)), 'max arm error mm',round(max(abs(A-np.array(l['arms'])[:,0]))*1000,3))
