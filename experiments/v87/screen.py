"""Leave-one-constraint-family-out tests on the same wrench, no rescaling."""
import numpy as np,sys,json,collections
sys.path.insert(0,'experiments/v79')
from classify import matrix,feasible
C=collections.Counter()
for r in map(json.loads,open(sys.argv[1])):
 if 'audit' not in r:continue
 a=r['audit'];axes,M,b=matrix(a)
 spine=np.array(['/' in t or t=='abdominalWall' for t in axes])
 limb=~spine
 leg=np.array([t.endswith(('.hip','.adduction','.ankle','.knee')) for t in axes])
 hip=np.array([t.endswith('.hip') for t in axes])
 add=np.array([t.endswith('.adduction') for t in axes])
 wall=np.array([t=='abdominalWall' for t in axes])
 diag=r['diagnosis']
 C[diag['cause']]+=1
 def fits(mask):return feasible(M[mask],b[mask])
 if diag['cause'] in ('both','limb'):
  for key,mask in [('withoutHip',limb&~hip),('withoutAdd',limb&~add),('withoutLeg',limb&~leg),('isolatedHip',hip)]:
   C[key]+=int(fits(mask))
 if diag['cause'] in ('spine','both'):
  C['withoutWall']+=int(fits(spine&~wall))
  C['baseTwo']+=int(fits(wall|np.isin(axes,['L5/S1','L4/L5'])))
 C['wall_gap']+=int(abs(r['wall']['error'])>.1)
 C['deep']+=int(r['q'][0]>120)
print(C)
