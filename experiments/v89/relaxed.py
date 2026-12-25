"""Optimistic feasibility certificate. No wrist or dynamic caps. A polygon
circumscribes each Coulomb-style force cone. Keep the two hand wrenches
equivalent on the shaft. If this LP fails, the stricter case also fails."""
import sys,json,numpy as np
from scipy.optimize import linprog
from itertools import product
from collections import Counter
from capsule import cable
def skew(p):
 x,y,z=p
 return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
ph=np.arange(32)*np.pi/16
H=np.array([-np.ones_like(ph),np.cos(ph),np.sin(ph)]).T
directions=np.array([v for v in product([-1,0,1],repeat=3) if any(v)],float)
directions/=np.linalg.norm(directions,axis=1)[:,None]
def test(arms):
 axis=np.subtract(*[d['hand']['point'] for d in arms])
 axis/=np.linalg.norm(axis)
 n=len(arms[0]['cap'])
 W=2*(n+8)+1
 I=np.eye(W);U=[];B=[];A=[];b=[];bounds=[]
 bar=np.zeros((6,W));target=np.zeros(6)
 for i,d in enumerate(arms):
  k=i*(n+8);act=I[k:k+n]
  bounds.extend((0,x) for x in d['cap'])
  hand=d['hand'];p=np.array(hand['point']);force=np.array(hand['forceN']);tau=np.array(hand['coupleNm'])
  limit=d['budget']
  bounds.extend([(None,None)]*6+[(-limit*.0145,limit*.0145),(0,limit)])
  left,right=I[k+n:k+n+3],I[k+n+3:k+n+6]
  for mat,side in [(left,1),(right,-1)]:
   U.extend(directions@mat+side*I[k+n+7]);B.extend([limit if side==1 else 0]*len(directions))
  F=left+right
  T=skew(axis*d['half'])@(right-left)+np.outer(axis,I[k+n+6])
  bar+=np.vstack([F,skew(p)@F+T])
  target+=np.r_[force,np.cross(p,force)+tau]
  def arm(at):return skew(p-at)@F+T
  def old(at):return np.cross(p-at,force)+tau
  M=np.vstack([arm(d['S']),np.array(d['elbow'])@arm(d['E'])])
  prior=np.r_[old(d['S']),np.array(d['elbow'])@old(d['E'])]
  A.extend(np.array(d['A']).T@act-M);b.extend(d['M']-prior)
  mat=np.array([c['terms'] for c in d['c']])@act+np.array(d['H'])@F
  v=np.array([c['offset'] for c in d['c']])-np.array(d['H'])@force
  # Use an upper bound on the passive shift in normalized coordinates.
  cap=cable(1.7,600,35.5)*d['scale']**2/.7595471976959169
  U.extend(H@mat-I[-1]);B.extend(-H@v+cap)
 A.extend(bar);b.extend(target)
 r=linprog(I[-1],U,B,A,b,bounds=bounds+[(0,None)],method='highs')
 assert r.success or r.status==2
 return r.fun if r.success else None
if __name__=='__main__':
 totals=Counter()
 for x in map(json.loads,open(sys.argv[1])):
  v=test(x['arms'])
  totals[(x['key'][0],'moment' if v is None else 'off' if v>.01 else 'candidate')]+=1
  print(json.dumps([x['key'],v]))
 print(totals,file=sys.stderr)
