"""Frame comparison and an independent 24-variable least-norm rib solve."""
import numpy as np,sys,json
from scipy.optimize import linprog
sys.path.insert(0,"experiments/v89")
from thorax import reference
from capsule import resolve
from collections import Counter,defaultdict
from itertools import groupby
sys.path.insert(0,'experiments/v79')
from wrench import key,moments
counts=defaultdict(Counter)
peak=Counter()
def check_loads(r,loads,wrench):
 # Force from hand to bar is opposite the load on the hand. Subtract
 # the latter from the required inertial wrench of the entire arm.
 for i,s in enumerate('lr'):
  h=next(v for v in r['grips'] if v['id']=='hand-'+s)
  cut=[loads[k+'_'+s] for k in ('upper_arm','forearm','hand')]
  cut.append((h['point'],h['forceN'],h['coupleNm']))
  # Recover S from midpoints (S+E)/2, (E+W)/2, (W+G)/2 and grip G.
  shoulder=2*(cut[0][0]-cut[1][0]+cut[2][0])-h['point']
  if i==0:assert np.linalg.norm(shoulder-r['points']['upper_arm_l'])<1e-7
  point=shoulder+r['shoulders'][i]['centre']['offset']
  F,T=wrench(cut,point)
  peak['forceN']=max(peak['forceN'],np.max(abs(F-r['net']['upper_arm_'+s]['forceN'])))
  peak['shoulderNm']=max(peak['shoulderNm'],np.max(abs(T-np.array(r['balance'])[3*i:3*i+3,0])))
  peak['shoulderCuts']+=1
def check_bridge(r,D,F,M):
 y=np.array([[d['down'],d['back']] for d in r['ribs']]).ravel()
 A=np.zeros((3,24))
 A[0,::2]=1;A[1,1::2]=1;A[2,::2]=D[:,0];A[2,1::2]=-D[:,1]
 w=[F[1],F[2],M]
 ref=reference(D,w,(r['pitch'].get('flex') or {}).get('thoracic',0))
 dy=np.array([[d.get('deltaDown',0),d.get('deltaBack',0)] for d in r['ribs']]).ravel()
 peak['ribN']=max(peak['ribN'],max(abs(ref+dy-y)))
 peak['ribDeltaN']=max(peak['ribDeltaN'],max(abs(dy)))
 peak['closedTransfer']=max(peak['closedTransfer'],max(abs(A@dy)))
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
  assert r['unmet']<=.1 and np.isfinite(r['forces']).all()
  if 'discs' not in r:continue
  assert r['validity']!='partial'
  if any(k['axis'].endswith('.hip') for k in r.get('bounds',[])):
   for k in r['bounds']:
    if k['axis'].endswith('.hip'):
     margin=r['hipCurve'][k['axis'][0]]['marginNm']
     assert margin is not None and margin>=-1e-5
     print('static hip exceedance / dynamic margin',r['id'],r['key'],r['name'],r['i'],k['gap'],margin)
  if any('deltaDown' in d for d in r['ribs']):
   deltas=np.array([[d['deltaDown'],d['deltaBack'],d['z']*d['deltaDown']-d['y']*d['deltaBack']] for d in r['ribs']])
   assert max(abs(deltas.sum(axis=0)))<1e-5
  for axis in ['arm','wrist','leg','spine']:
   def deficit(x):
    if axis=='spine':return max(abs(d[1]) for d in x['discs'])
    return max(x[side][axis] for side in ['side','other'])
   past=deficit(old);current=deficit(r)
   c[axis+'Before']+=past>.1
   c[axis+'After']+=current>.1
   peak[axis+'Increase']=max(peak[axis+'Increase'],current-past)
   assert current<=.1 or past>.1
  assert len(r['discs'])==17
  mobile=any(abs(x[4])>1e-4 for x in r['discs'])
  c['bearing']+=mobile
  c['adjusted']+=any('deltaDown' in d for d in r['ribs'])
  c['patches']+=r['patches']>0
  c['otherPartial']+=r['validity']=='partial'
  c['assistedOldValid']+=mobile and not prev
  peak['drive']=max(peak['drive'],r['peakDrive'])
  peak['unmet']=max(peak['unmet'],r['unmet'])
  for j,(demand,residual,p,passive,extra,N,M,core,muscle,err,front,rear) in enumerate(r['discs']):
   peak['moment']=max(peak['moment'],abs(demand-muscle-passive-p-extra-residual))
   peak['compression']=max(peak['compression'],N)
   if err is not None:peak['stressError']=max(peak['stressError'],err)
   if mobile:
    assert N>0 and err is not None and min(front,rear)>0
    kern=(17-7*j/16)*.001*r['scale']['torso']*(1-.6**4)*35/(4*(60*.36+35*.64))
    assert abs(kern-core)<1e-10
    peak['coreExcess']=max(peak['coreExcess'],abs(M)-N*core)
    peak['eccentricityMM']=max(peak['eccentricityMM'],1000*abs(M)/N)
    peak['bearingNm']=max(peak['bearingNm'],abs(extra))
  for side in r['fiberCheck']:
   for label,(F,P,L,a,err,out) in side.items():
    peak['forceErr']=max(peak['forceErr'],abs(err))
    peak['passiveN']=max(peak['passiveN'],P)
    peak['length']=max(peak['length'],L)
    assert not out and -1e-7<=a<=1.00001
  for site in r['contacts']:
   if not site.get('patches'):continue
   edges=site['patches']
   assert len(edges)==2
   for edge in edges:
    x,y,z=edge['forceN']
    assert abs(x)+abs(z)<=.5*y+1e-5
   F=np.sum([p['forceN'] for p in edges],axis=0)
   T=np.sum([np.cross(np.subtract(p['point'],site['point']),p['forceN']) for p in edges],axis=0)
   assert max(abs(F-site['forceN']))<1e-6 and max(abs(T-site['coupleNm']))<1e-6
  off=max(r['sockets'])>.01
  assert off==any(i['code']=='socket-support' for i in r['issues'])
  before=max(old['sockets'])>.01
  c['before']+=before;c['restored']+=before and not off;c['newOff']+=off and not before
  c['hand']+=r.get('retry',False)
  c['geometric']+=max(g['geometricGapN'] for g in r['bearing'])>.01
  c['reference']+=any(g['referenceRatio'] is None or g['referenceRatio']>1 for g in r['bearing'])
  c['hipSingle']+=any(k['axis'].endswith('.hip') for k in r.get('bounds',[]))
  c['hipSingleOld']+=any(k['axis'].endswith('.hip') for k in old.get('bounds',[]))
  assert not off
  assert abs(r['axial']['axialN']-.5*np.dot(np.subtract(*[z['forceN'] for z in r['grips'] if z['id'].startswith('hand-')]),r['axial']['axis']))<1e-6
  for i,s in enumerate('lr'):
   j=r['shoulders'][i];g=r['bearing'][i]
   assert abs(np.linalg.norm(j['centre']['shiftMM'])-g['translationMM'])<1e-7
   target,generated,residual=np.array(r['balance'][3*i:3*i+3]).T
   net=r['net']['upper_arm_'+s]
   predicted=net['momentNm']-np.cross(j['centre']['offset'],net['forceN'])
   peak['transport']=max(peak['transport'],np.max(abs(predicted-target)))
   peak['balance']=max(peak['balance'],np.max(abs(generated+residual-target)))
   peak['armNm']=max(peak['armNm'],np.max(abs(residual)))
   for a in j['pectoral']:
    assert a['forceN']>=0 and a['length']>0 and np.isfinite(a['arm']).all()
   if g['geometricGapN']>.01:
    peak['capsuleUse']+=1
   if np.linalg.norm(j['reactionN'])>peak['shoulderN']:
    maxCase=k,r['i'],i,r['unmet'],g['axial'],g['referenceRatio']
    peak['shoulderN']=np.linalg.norm(j['reactionN'])
   if len(rows)>1:
    local=rows[-2]['shoulders'][i]['centre']['localMM']
    moved=local[0]*np.array(g['apAxis'])+local[1]*np.array(g['up']) if local else np.zeros(3)
    assert np.linalg.norm(moved*.001-j['centre']['offset'])<1e-8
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
  for r,h,l,d,u in moments(rows,check_bridge,check_loads):
   peak['hip']=max(peak['hip'],abs(h-r['net']['thigh_l']['momentNm'][0]))
   peak['L5']=max(peak['L5'],abs(l-r['discs'][0][0]))
for m,c in counts.items():print(m,dict(c))
print('sum',sum(counts.values(),Counter()))
print(peak,maxCase)
assert sum(c['n'] for c in counts.values())==6222
assert max(peak[t] for t in ['hip','L5','wrench','ribN'])<1e-4

assert peak['passive']<1e-5
if peak['solved']:
 assert peak['LP']<.001 and not sum(v['mismatch'] for v in counts.values())
assert peak['interior']==5664 and peak['solved']+peak['infeasible']==384
assert not any(c['introduced'] for c in counts.values())
assert sum(c['before'] for c in counts.values())==0
assert sum(c['old'] for c in counts.values())==966
assert sum(c['new'] for c in counts.values())==0
assert peak['drive']<=1.00001 and peak['forceErr']<.01
assert max(peak[t] for t in ['closedTransfer','moment','coreExcess','stressError','unmet','wall'])<.001
assert sum(c['geometric'] for c in counts.values())==0
assert counts['bench']['before']==0 and counts['bench']['new']==0
assert not any(c['armAfter'] or c['wristAfter'] for c in counts.values())

assert peak['transport']<1e-5 and peak['balance']<1e-5 and peak['armNm']<.1

assert peak['shoulderCuts']==11328 and max(peak['forceN'],peak['shoulderNm'])<1e-4
