"""Frame-paired comparison. The same number of gaps alone is insufficient."""
from collections import Counter,defaultdict
import json,sys,math
stats=defaultdict(Counter)
def rows(path):
 for line in open(path):
  yield json.loads(line)
def check(a,b):
 keys=('id','name','key','i','seconds','kg','points','parts','q','angle')
 assert all(a.get(k)==b.get(k) for k in keys)
 assert not a.get('error') and not b.get('error')
 for k in ('forces','unmet'):
  assert k in a and k in b
 assert all(math.isfinite(x) for x in b['forces']+[b['unmet']])
 def delta(k):
  return max(abs(x-y) for j in a['net'] for x,y in zip(a['net'][j][k],b['net'][j][k]))
 dm,df=delta('momentNm'),delta('forceN')
 if a.get('diagnosis',{}).get('cause')!=b.get('diagnosis',{}).get('cause'):
  print(a['id'],a['key'],a['name'],a['i'],a['diagnosis']['cause'],b['diagnosis']['cause'],dm,df)
 old,new=(r['unmet']>.1 for r in (a,b))
 c=stats[b['id']]
 for v in (c,stats['all']):
  v['frames']+=1
  v['old']+=old;v['new']+=new
  v['introduced']+=new and not old;v['resolved']+=old and not new
  v['invalid']+=b['validity']=='invalid'
  v['partial']+=b['validity']=='partial'
  v['classification']+=a.get('diagnosis',{}).get('cause')!=b.get('diagnosis',{}).get('cause')
  v['netTorqueDelta>.01Nm']+=dm>.01
  v['peakNetDeltaNm']=max(v['peakNetDeltaNm'],dm)
  v['peakNetDeltaN']=max(v['peakNetDeltaN'],df)
  v['peakForceDeltaN']=max(v['peakForceDeltaN'],max(abs(x-y) for x,y in zip(a['forces'],b['forces'])))
  v['tensionDelta>.01N']+=any(abs(x-y)>.01 for x,y in zip(a['forces'],b['forces'],strict=True))
  if 'wall' in b:
   v['oldWorkGap']+=abs(a['wall']['error'])>.1
   v['newWorkGap']+=abs(b['wall']['error'])>.1
   v['maxWorkErrorJ']=max(v['maxWorkErrorJ'],abs(b['wall']['error']))
   v['maxTorqueGapNm']=max(v['maxTorqueGapNm'],b['unmet'])
   v['oldMaxTorqueGapNm']=max(v['oldMaxTorqueGapNm'],a['unmet'])
for a,b in zip(rows(sys.argv[1]),rows(sys.argv[2]),strict=True):check(a,b)
for k,c in stats.items():print(k,dict(c))
a=stats['all']
assert a['frames']==6222 and a['old']==1164 and a['oldWorkGap']==439
assert not (a['newWorkGap'] or a['invalid'] or a['introduced'])
