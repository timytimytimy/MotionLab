"""One intervention at a time. Do not change muscles, contacts, moments or IAP together."""
import sys,json,numpy as np,collections
from classify import matrix,feasible
mom={tuple(k[:4]):k[6] for k in map(json.loads,open(sys.argv[2]))}
c=collections.defaultdict(collections.Counter)
for x in map(json.loads,open(sys.argv[1])):
 if not x.get('audit'):continue
 k=tuple(x[j] for j in ('id','key','name','i'))
 a=x['audit'];axes,M,b=matrix(a)
 delta=np.zeros(len(b));delta[-12:]=mom[k]
 a['floor']=[0]*len(a['caps'])
 _,A,y=matrix(a)
 trunk=np.array(['/' in z for z in axes])
 flags=[feasible(J,v) for J,v in [(M,b),(M,b+delta),(A,y),(A,y+delta)]]
 sp=[feasible(J[trunk],v[trunk]) for J,v in [(M,b),(M,b+delta),(A,y),(A,y+delta)]]
 for name in ['all',x['id']]:
    c[name].update({**dict(zip(['old','frame','wall','both'],flags)),**dict(zip(['oldS','frameS','wallS','bothS'],sp))})
    c[name]['n']+=1
 if x['name']=='standard' and x['key']=='base' and x['i'] in (8,30):print(k,flags,sp,'wall flexion Nm',np.round((y-b)[-17:][::4],1))
for k,v in c.items():print(k,dict(v))
