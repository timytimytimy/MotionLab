from arm import *
import csv
rows=[]
for rack,points in arms.items():
 pose=solveik(points)
 for i in [50,0,6,12,18,24,30,36,37,42,46,-1]:
  pitch=json.loads((here/'squat.json').read_text())[rack]['frames'][i]['pitch'] if i!=-1 else (33.4 if rack=='high' else 45.)
  for load in ([0,-24.525,5] if i in (37,-1) else [5]):
   try:r=solve(pose,pitch,load)
   except RuntimeError as err:print('rejected',rack,i,load,err);continue
   rows.append(dict(rack=rack,i=i,load=load,pitch=pitch,**r))
with open(here/'extra.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
