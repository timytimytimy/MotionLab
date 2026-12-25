"""Static perturbation at the same measured-section demands. Only the cage operator changes."""
import sys,json,numpy as np,collections
sys.path.insert(0,'experiments/v79')
from shoulder import patches,geometry
from classify import matrix,feasible
# Rigid thorax distributes the resultant to its costal attachments. Each
# element can transmit two forces, no free actuator at the disc.
def bridge(D,F,M,h,mode):
 u,v=D.T; t=D[-1]-D[0];t=t/np.linalg.norm(t);n=np.array([t[1],-t[0]])
 pos=D@t/h
 out=[]
 for edge in [0,1]:
  Q=D.copy()
  if mode=='points':w=np.ones(len(u))
  elif mode=='plates':
   Q+=np.outer((.1048 if edge else -.0301)*h-Q@n,n)
   lo,hi=(-.1514,.0101) if edge else (-.1307,.0348)
   w=np.maximum(0,np.minimum(np.r_[(pos[1:]+pos[:-1])/2,np.inf],hi)-np.maximum(np.r_[-np.inf,(pos[1:]+pos[:-1])/2],lo))
  elif mode=='ribs':
   Q+=np.outer((.1048 if edge else -.0301)*h-Q@n,n)
   w=np.ones(len(u))
   w[:2]=0
  out.append([Q,w])
 R=np.concatenate([q for q,w in out])
 weights=np.concatenate([w for q,w in out])
 B=np.zeros((3,2*len(R)));B[0,0::2]=B[1,1::2]=1;B[2,0::2]=-R[:,1];B[2,1::2]=R[:,0]
 C=B.T*weights.repeat(2)[:,None]
 load=(C@np.linalg.solve(B@C,[*F,M])).reshape(-1,2)
 vals=np.c_[load,R[:,0]*load[:,1]-R[:,1]*load[:,0]].reshape(2,-1,3).sum(0)
 f=vals[::-1].cumsum(axis=0)[::-1]
 assert np.max(abs(f[0]-[*F,M]))<1e-8
 return f[:,2]-u*f[:,1]+v*f[:,0]
if __name__=='__main__':
 count=collections.Counter()
 for x in map(json.loads,open(sys.argv[1])):
  if not x.get('audit'):continue
  if x['i']%4:continue
  axes,A,y=matrix(x['audit'])
  xy=geometry(x)[5:]
  S=np.array(x['points']['upper_arm_l'])[[2,1]]
  # For paired upper-arm joint reactions. Reflect application points about midline only for symmetric trials.
  if x['name'] not in ['standard','high','low','narrow','wide']:continue
  r=[x['net']['upper_arm_'+s] for s in 'lr']
  F=sum(np.array(a['forceN'])[[2,1]] for a in r)
  M=-sum(a['momentNm'][0] for a in r)
  h=x['scale']['torso'];D=xy-S
  orig=patches(D,F,M,h,True)
  for mode in ('old','points','plates','ribs'):
   Y=y.copy()
   if mode!='old':Y[-13:-1]+=bridge(D,F,M,h,mode)-orig
   count[mode]+=feasible(A[-18:],Y[-18:])
  count['n']+=1
 print(count)
