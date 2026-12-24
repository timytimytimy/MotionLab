"""Report sensitivity to interpolation near the reference geometry domain."""
import sys,json,numpy as np
x=np.array([v[4:] for v in map(json.loads,open(sys.argv[1]))])
assert x.shape==(2043,4)
print('absolute difference, Nm',np.quantile(abs(x[:,2]-x[:,3]),[.5,.95,1]))
for i in [2,3]:
 bad=x[:,1]-x[:,i]>.1
 print('extension outside, including >120',sum(bad),sum(bad&(x[:,0]>120)))
print('disagreements',x[(x[:,1]-x[:,2]>.1)!=(x[:,1]-x[:,3]>.1)])
for k in ['deadlift','sumo-deadlift']:
 rows=[x for x in map(json.loads,open(sys.argv[2])) if x['id']==k and x['name']=='standard' and x['key']=='base']
 print(k,'lift phase peak, hip / L5-S1',max(r['net']['thigh_l']['momentNm'][0] for r in rows[:31]),max(r['discs'][0][0] for r in rows[:31]))
