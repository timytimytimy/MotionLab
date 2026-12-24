"""Audit adjacent section feasibility and the geometric bar arm at L5.
Equal-and-opposite cut pair is a necessary, not sufficient, condition."""
import json,sys,numpy as np,collections
sys.path.insert(0,'experiments/v79')
from classify import matrix
from shoulder import geometry
count=collections.Counter()
for r in map(json.loads,open(sys.argv[1])):
    if 'discs' not in r:continue
    xy=geometry(r)
    if r['i'] in (8,30) and r['key']=='base' and r['name']=='standard':
        bar=r['parts'][-1]
        arm=bar['pos'][2]-xy[0,0]
        print(r['id'],r['i'],arm,arm*bar['m']*9.81,r['discs'][0][0],r['discs'][1][0])
    if 'audit' not in r:continue
    axes,M,b=matrix(r['audit'])
    v=np.diff(M[-18:-1],axis=0);w=np.diff(b[-18:-1])
    gap=np.maximum(w-np.maximum(v,0).sum(axis=1),np.minimum(v,0).sum(axis=1)-w)
    if max(gap)>.2:count[axes[-18+np.argmax(gap)]]+=1
    if r['i']==8 and r['key']=='base' and r['name']=='standard':print('L5-L4 required/max, Nm',-w[0],-np.minimum(v[0],0).sum())
print(count)
