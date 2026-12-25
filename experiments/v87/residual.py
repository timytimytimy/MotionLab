"""Audit whether a change is confined to a failed frame or affects later history."""
import sys,json,collections,numpy as np
from math import hypot
records=collections.defaultdict(list)
traces={}
for x,y in zip(*(map(json.loads,open(p)) for p in sys.argv[1:]),strict=True):
 key=tuple(y[k] for k in ('id','key','name','i'))
 assert key==tuple(x[k] for k in ('id','key','name','i'))
 if not y['i']:history=False
 def norm(r):
    return hypot(*(v[2] for v in r['audit']['model'] if v[0]!='abdominalWall'))
 partial=y['unmet']>.1
 assert partial==(x['unmet']>.1)
 dx=norm(y)-norm(x) if partial else 0
 dt=max(abs(a-b) for a,b in zip(x['forces'],y['forces'],strict=True))
 dm=max(abs(a-b) for k in x['net'] for a,b in zip(x['net'][k]['momentNm'],y['net'][k]['momentNm']))
 group='partial' if partial else 'after-gap' if history else 'continuous'
 records[group].append([dx,dt,dm])
 if partial:traces[key]=(dt,dx,dm,x['unmet'],y['unmet'])
 history|=partial
for group,rows in records.items():
 v=np.asarray(rows)
 print(group,len(v),'peak path and moment delta',np.max(v[:,1:],axis=0),'changed >.01',np.sum(v[:,1:]>.01,axis=0))
 if group=='partial':
  print('L2 norm delta, mean',np.quantile(v[:,0],[0,.05,.5,.95,1]),v[:,0].mean(),'improved/worse >.1',sum(v[:,0]<-.1),sum(v[:,0]>.1))
for j in range(3):
 k=max(traces,key=lambda k:traces[k][j])
 print(k,traces[k])
