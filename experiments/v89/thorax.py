"""Mannen et al. 400 N follower, sagittal stiffnesses (Nm/deg).
Convert each series group into its per-level secant under uniform curvature."""
import numpy as np,json,sys
def regional(T):
 t=abs(T)/12
 k=[]
 for i in range(12):
  n,nz,a,b=(4,3.09,1.79,2.97) if i<5 else (4,1.13,3.27,4.74) if i<9 else (3,2.01,1.05,2.29)
  k.append(n*(a if t==0 else b+(a-b)*min(1,nz/(2*n*t))))
 return np.array(k)
def reference(d,w,T):
 B=np.zeros((3,24));B[0,0::2]=1;B[1,1::2]=1;B[2,0::2]=d[:,0];B[2,1::2]=-d[:,1]
 scale=np.sqrt(regional(T)).repeat(2)
 return np.linalg.lstsq(B*scale,w,rcond=None)[0]*scale
if __name__=='__main__':
 peak=0;count=0
 for x in map(json.loads,open(sys.argv[1])):
  if not x.get('ribs'):continue
  t=(x['pitch'].get('flex') or {}).get('thoracic',0)
  d=np.array([[r['z'],r['y']] for r in x['ribs']])
  f=np.array([[r['down'],r['back']] for r in x['ribs']])
  def wrench(f):return np.r_[f.sum(0),d[:,0]@f[:,0]-d[:,1]@f[:,1]]
  w=wrench(f);y=reference(d,w,t).reshape(-1,2)
  peak=max(peak,max(abs(w-wrench(y))))
  count+=1
 print(count,peak)
 assert count==5856 and peak<1e-8
