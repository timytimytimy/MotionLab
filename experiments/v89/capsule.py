"""Frozen V88 force maps. Incremental passive law and study sensitivity."""
import numpy as np,sys,json
from scipy.optimize import brentq
from collections import Counter
def cable(x,k,length):
 e=max(0,x/length)
 return k*(e**2/.12 if e<=.06 else e-.03)
def resolve(normal,ap,sup,size=1,travel=1.7):
 r=.02170200579
 slopes=np.array([.02625311947,.02877239073])/2
 slopes/=np.sqrt(r*r-slopes**2)
 shear=np.hypot(ap,sup)
 rim=np.linalg.norm([ap,sup]/slopes)
 ratio=shear/rim if rim else min(slopes)
 intact=np.array([.35 if ap<0 else .33,.64 if sup>=0 else .59])
 bed=np.array([.28 if ap<0 else .25,.41 if sup>=0 else .47])
 fraction=1-np.linalg.norm([ap,sup]/intact)/np.linalg.norm([ap,sup]/bed) if rim else 0
 def tissue(u):
  f=ratio*max(0,normal)
  return [f*(1-fraction)*u,f*fraction*u*u,cable(u*travel,600,35.5)*size**2]
 def residual(u):return shear-sum(tissue(u))
 u=1 if residual(1)>0 else brentq(residual,0,1)
 return [u,*tissue(u),residual(u)]
if __name__=='__main__':
 counts=Counter()
 for row in map(json.loads,open(sys.argv[1])):
  for travel in [0,1,1.7,2.1]:
   ok=True
   for a in row['arms']:
    z,x,y=[c['offset']+np.dot(c['terms'],a['y']) for c in a['c']]
    u,b,l,c,e=resolve(z,x*.7595471976959169,y*.8853849078635031,travel=travel)
    if e>.01 or z<0:ok=False
   counts[travel]+=int(ok)
 print(counts)
