"""Frame comparison and an independent 24-variable least-norm rib solve."""
import numpy as np,sys,json
from scipy.optimize import linprog
from thorax import reference
from capsule import resolve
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
 ref=reference(D,w,(r['pitch'].get('flex') or {}).get('thoracic',0))
 peak['ribN']=max(peak['ribN'],max(abs(ref-y)))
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
  before=max(old['sockets'])>.01
  c['before']+=before;c['restored']+=before and not off;c['newOff']+=off and not before
  c['hand']+=r.get('retry',False)
  c['geometric']+=max(g['geometricGapN'] for g in r['bearing'])>.01
  c['reference']+=any(g['referenceRatio'] is None or g['referenceRatio']>1 for g in r['bearing'])
  c['hipSingle']+=any(k['axis'].endswith('.hip') for k in r.get('bounds',[]))
  c['hipSingleOld']+=any(k['axis'].endswith('.hip') for k in old.get('bounds',[]))
  for g in r['bearing']:
   sol=resolve(g['axial'],g['ap'],g['superior'],g['size'])
   y=[g['translationMM']/1.7/g['size'],g['bedN'],g['labrumN'],g['capsuleN'],g['unbalancedShearN']]
   peak['passive']=max(peak['passive'],max(abs(np.array(y)-sol)))
   peak['capsuleN']=max(peak['capsuleN'],g['capsuleN'])
  if 'hipCurve' in r:
   for curve in r['hipCurve'].values():
    if curve['maxNm'] is None:c['unknownSide']+=1
    else:assert abs(sum(curve['contribution'].values())-curve['maxNm'])<1e-5
  if 'hipLP' in r:
   q=r['hipLP'];A=np.zeros((4,40))
   for j,(name,rhs,terms) in enumerate(q['axes']):
    for idx,arm in terms:A[j,idx]=arm
   b=[v[1] for v in q['axes'][1:]]
   low=np.array(q['min']);high=low+q['span']
   low[16]=high[16]=r['forces'][16]
   sol=linprog(A[0],A_eq=A[1:],b_eq=b,bounds=list(zip(low,high)),method='highs')
   actual=r['hipCurve']['l']['maxNm']
   if sol.success!=(actual is not None):c['mismatch']+=1
   elif sol.success:
    peak['LP']=max(peak['LP'],abs(sol.fun+actual))
    peak['solved']+=1
   else:peak['infeasible']+=1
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

assert peak['passive']<1e-5
if peak['solved']:
 assert peak['LP']<.001 and not sum(v['mismatch'] for v in counts.values())
assert peak['interior']==5664 and peak['solved']+peak['infeasible']==384
assert not any(c['introduced'] for c in counts.values())
assert sum(c['before'] for c in counts.values())==1130
assert sum(c['geometric'] for c in counts.values())<1130
