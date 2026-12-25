"""Cross-tabulate shoulder changes against independent relaxed static LP."""
import json,sys,collections,numpy as np

lp={tuple(k):v for k,v in map(json.loads,open(sys.argv[1]))}
files=[map(json.loads,open(p)) for p in sys.argv[2:]]
fail=collections.Counter();c=collections.Counter();arm=[];pressure=[];new=[];examples=[]
for a,b in zip(*files,strict=True):
 if 'sockets' not in a:continue
 key=tuple(a[n] for n in ('id','key','name','i'))
 old=max(a['sockets'])>.01;now=max(b['sockets'])>.01
 if not old and now:new.append([key,max(b['sockets']),b['unmet']])
 if old:
  bound=lp[key]
  if bound is None or bound>.01:fail[key[2]]+=1
  c['excluded' if bound is None or bound>.01 else 'possible',now]+=1
  c['restoredByHands']+=bool(not now and b['retry'])
  c['restoredWithPassive']+=bool(not now and max(r['geometricGapN'] for r in b['bearing'])>.01)
  arm.append([max(a['sockets']),max(b['sockets'])])
 if b['retry']:pressure.append(max(np.linalg.norm(x['forceN']) for x in b['grips'] if x['id'].startswith('hand-')))
 if key[1:]==('base','standard',1) or key[1:]==('base','high',30):
  examples.append([key,round(b['q'][0],1),round(a['unmet'],2),round(b['unmet'],2),b['hipCurve']['l']['maxNm']])
print(c,'median and max on original subset',np.percentile(arm,[50,100],axis=0))
print('peak hand force after retry',max(pressure))
print('new',new)
print(examples)

print('relaxed exclusions by preset',fail)
assert sum(fail.values())==650 and len(arm)==len(lp)==1130
