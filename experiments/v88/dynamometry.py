"""Constrained dynamometry. Keep the assumed support condition explicit."""
import sys, numpy as np
from scipy.optimize import linprog
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim,atlas,endpoints
case=make(dict(thigh=1,hip=1,shin=1,h=1));m,s,c=case
for q in (0,30,60,90,120,135,150):
 pose(case,[q,0,90,0])
 cap=[];pas=[];arms=[];names=[]
 for b in atlas['blocks']:
  for k in b['names']:
   u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
   a=np.array([u.computeMomentArm(s,z) for z in c[:4]])
   i,f=endpoints(u,u.getLength(s))
   names.append(k);arms.append(a);pas.append(i);cap.append(f)
 A=np.array(arms).T;I=np.array(pas);C=np.array(cap)
 def best(js):
  r=linprog(A[0],A_eq=A[js],b_eq=np.zeros(len(js)),bounds=list(zip(I,C)),method='highs')
  return round(-r.fun,2) if r.success else None
 print(q, 'independent, adduction, knee, all',*[best(j) for j in ([],[1],[2],[1,2,3])],'psoas mm',A[0,names.index('psoas')]*1000)
