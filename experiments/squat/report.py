import pandas as pd
from pathlib import Path
root=Path(__file__).parent
d=pd.read_csv(root/'dynamic.csv')
out=[]
for k,g in d.groupby(['rack','p','g','loss','assist','step']):
 a,b=[g[g.amp==i].reset_index(drop=True) for i in [0,15]]
 if k[-1]<.005:
  ref=d[(d.rack==k[0])&(d.p==k[1])&(d.g==k[2])&(d.loss==k[3])&(d.assist==k[4])&(d.step==.005)&(d.amp==15)]
  print("step diff",max(abs(ref.deg.values-b.deg.values)));continue
 if len(a)!=len(b):print("cut",k,len(a),len(b))
 out.append([*k,a.initial_deficit.iloc[0],a.deg.max(),b.deg.max(),(b.deg-a.deg).max(),b.pressure.max(),b.deg.get(40)])
f=pd.DataFrame(out,columns='rack p g loss assist step deficit drift peak delta maxP at400'.split())
print(f[f.rack=='high'].round(4).to_string(index=False))
f.to_csv(root/'summary.csv',index=False)
