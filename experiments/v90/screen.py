"""Static screening intervention, same V89 bar wrench and muscle force budgets."""
import numpy as np,json,sys
from scipy.spatial.transform import Rotation
from collections import Counter
sys.path.insert(0,'experiments/v89')
from relaxed import test
def unit(x):return x/np.linalg.norm(x)
def cross(x,y):return np.array([x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]])
def span(A,B,r):
 r=min(r,np.linalg.norm(A),np.linalg.norm(B))
 a=unit(A);b=unit(B)
 if np.arccos(np.clip(a@b,-1,1))<=np.arccos(min(1,r/np.linalg.norm(A)))+np.arccos(min(1,r/np.linalg.norm(B))):
  return unit(A-B),unit(A-B)
 def tangent(u,v,R):
  return R*unit(v-u*(u@v))-np.sqrt(max(0,1-R*R))*u
 return tangent(b,a,r/np.linalg.norm(B)),-tangent(a,b,r/np.linalg.norm(A))
def remap(d,side,mode):
 if mode=='old':return
 sc=d['sc'];h=d['hum'];j=d['joints']
 T,S,C,Q=[Rotation.from_quat(u[1]).as_matrix() for u in j[:4]]
 a=unit(cross(Q@[-.971809,-.193455*side,.134766*side],h))
 l=side*cross(a,h)
 A=np.array(d['A']);B=np.array([v['terms'] for v in d['c']]);H=np.array(d['H'])
 def update(i,origin,insert,r):
  pull,line=span(origin,insert,r*sc['shoulder'])
  A[i,:3]=cross(insert,pull);B[:,i]=-H@line
 k=11
 for group in cuff.values():
  for id,F,org,it,opt in group:
   x,y,z=org
   update(k,S@np.array([side*z,y,x])*sc['shoulder'],np.column_stack([a,-np.array(h),l])@U@it*sc['upper'],.02170200579)
   k+=1
 d['A']=A.tolist()
 for i,c in enumerate(d['c']):c['terms']=B[i].tolist()
cuff=json.load(open('src/biomechanics/human/cuff.json'))
# Express the OpenSim elbow hinge in a long-axis frame.
Y=unit(np.array([-.00741394545,.24622301326,.01267257156]));X=unit(cross(Y,[.04940001,.03660001,.99810825]))
U=np.array([X,Y,cross(X,Y)])
for mode in ['old','new']:
 c=Counter();mx=0
 for line in open(sys.argv[1]):
  x=json.loads(line)
  for d,s in zip(x['arms'],[1,-1]):remap(d,s,mode)
  v=test(x['arms'])
  c[(x['key'][0],'moment' if v is None else 'off' if v>.01 else 'candidate')]+=1
  mx=max(mx,v or 0)
 print(mode,c,'max',mx,flush=True)
