"""Static outer LP bound. Free axial hand reaction, no wrist constraint.
A feasible point is only a candidate, a failed LP rules out this subset."""
import json,sys,numpy as np,collections
from scipy.optimize import linprog
from scipy.linalg import block_diag
ph=np.arange(24)*np.pi/12
H=np.array([-np.ones_like(ph),np.cos(ph),np.sin(ph)]).T
counts=collections.defaultdict(collections.Counter)
values=[]
for x in map(json.loads,open(sys.argv[1])):
 mats=[];targets=[];cols=[];caps=[];F=[];bias=[];lo,hi=-1e5,1e5
 for side,r in enumerate(x['arms']):
  s=1-2*side
  B=np.array([row['terms'] for row in r['c']])
  f=np.array([row['offset'] for row in r['c']])
  old=f+B@r['y']
  gap=max(0,np.linalg.norm(old[1:])-old[0])
  assert abs(r['gap']-gap)<1e-5
  hand=r['hand'];p=np.array(hand['point']);a=np.array([s,0,0])
  v=hand['forceN'];limit=np.sqrt(max(0,r['budget']**2-v[1]**2-v[2]**2))
  lo=max(lo,-limit-s*v[0]);hi=min(hi,limit-s*v[0])
  arm=np.r_[np.cross(p-r['S'],a),np.cross(p-r['E'],a)@r['elbow']]
  cols.extend(-arm);mats.append(np.array(r['A']).T)
  targets.extend(np.array(r['A']).T@r['y'])
  caps.extend(r['cap'])
  # Net shoulder force changes by the hand shear. Recover its projection
  # directly from the three-dimensional pull directions in freeze.mjs.
  F.append(H@B);bias.extend(-H@f)
  r['d']=H@np.array(r['axis'])*s
 c=counts[x['key'][0]]
 A=np.c_[block_diag(*mats),cols,np.zeros(len(cols))]
 G=np.c_[block_diag(*F),np.concatenate([r['d'] for r in x['arms']]),-np.ones(len(bias))]
 for label,bounds in [('fixed',(0,0)),('free',(lo,hi))]:
  res=linprog(np.r_[np.zeros(len(caps)+1),1],G,bias,A,targets,bounds=[*( (0,t) for t in caps),bounds,(0,None)],method='highs')
  c[label+'-ok' if res.success and res.fun<.01 else label+'-off']+=1
  if res.success:values.append([label,res.fun])
print(counts)
for k in ['fixed','free']:print(k,np.percentile([t for a,t in values if a==k],[0,25,50,75,95,100]))
