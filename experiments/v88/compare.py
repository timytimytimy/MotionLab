"""Frame comparison and an independent 24-variable least-norm rib solve."""
import numpy as np,sys,json
from collections import Counter,defaultdict
from itertools import groupby
sys.path.insert(0,'experiments/v79')
from wrench import key,moments
counts=defaultdict(Counter)
peak=Counter()
def check_bridge(r,D,F,M):
 y=np.array([[d['down'],d['back']] for d in r['ribs']]).ravel()
 A=np.zeros((3,24))
 A[0,::2]=1;A[1,1::2]=1;A[2,::2]=D[:,0];A[2,1::2]=-D[:,1]
 w=[F[1],F[2],M]
 reference=np.linalg.lstsq(A,w,rcond=None)[0]
 peak['ribN']=max(peak['ribN'],max(abs(reference-y)))
 peak['wrench']=max(peak['wrench'],max(abs(A@y-w)))
 peak['interior']+=1
a,b=[map(json.loads,open(f)) for f in sys.argv[1:]]
pairs=zip(a,b,strict=True)
for k,g in groupby(pairs,lambda t:key(t[0])):
 rows=[]
 for old,r in g:
  assert all(old.get(f)==r.get(f) for f in ['id','name','key','i','seconds','q','points','parts'])
  assert not r.get('error')
  rows.append(r);c=counts[r['id']]
  c['n']+=1
  prev=old['unmet']>.1;now=r['unmet']>.1
  c['old']+=prev;c['new']+=now;c['resolved']+=prev and not now;c['introduced']+=now and not prev
  if 'discs' not in r:continue
  off=max(r['sockets'])>.01
  assert off==any(i['code']=='socket-support' for i in r['issues'])
  c['outside']+=off;c['outsideOnly']+=off and not now
  c['oldSpine']+=max(abs(d[1]) for d in old['discs'])>.1
  c['spine']+=max(abs(d[1]) for d in r['discs'])>.1
  peak['wall']=max(peak['wall'],abs(r['wall']['error']))
 if 'discs' in rows[0]:
  for r,h,l,d,u in moments(rows,check_bridge):
   peak['hip']=max(peak['hip'],abs(h-r['net']['thigh_l']['momentNm'][0]))
   peak['L5']=max(peak['L5'],abs(l-r['discs'][0][0]))
for m,c in counts.items():print(m,dict(c))
print('sum',sum(counts.values(),Counter()))
print(peak)
assert sum(c['n'] for c in counts.values())==6222
assert max(peak[t] for t in ['hip','L5','wrench','ribN'])<1e-4
