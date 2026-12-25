"""Fixed pressure and one force per fascicle. Test which regional equations bind."""
import numpy as np,sys,json,collections
sys.path.insert(0,'experiments/v79')
from classify import matrix,feasible
counts=collections.Counter()
for r in map(json.loads,open(sys.argv[1])):
 if r.get('diagnosis',{}).get('cause') not in ('both','spine'): continue
 axes,M,b=matrix(r['audit'])
 M,b=M[-18:],b[-18:]
 def ok(idx):return feasible(M[idx],b[idx])
 low=ok([0,1,-1]); lumbar=ok([0,1,2,3,4,-1]);thorax=ok(list(range(5,18)))
 reason='both' if not lumbar and not thorax else 'thorax' if not thorax else 'lumbar' if not lumbar else 'coupled'
 counts[reason]+=1
 if not low:counts['L5+L4']+=1
 if r['i']==8 and r['key']=='base' and r['name']=='standard':print(r['id'],low,lumbar,thorax,reason)
print(counts)
