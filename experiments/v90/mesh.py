import sys
sys.path.insert(0,'experiments/v88')
from anatomy import *
p=next(x for x in d['meshes'][0]['primitives'] if x['extras']['layer']=='muscles')
v,uv=[read(p['attributes'][k]).astype(float) for k in ['POSITION','TEXCOORD_0']]
cells=(uv[:,0]*512).astype(int)
G=np.array([161.066,1315.096,75.001])
for k in ['pectoralis_major_sternocostal','pectoralis_major_clavicular']:
 r=v[cells==names[k+'_l']]*1000-G
 r=r[(r[:,0]>=-40)&(r[:,0]<-20)]
 for x in ([r[r[:,1]>=-75],r[r[:,1]<-75]] if k.endswith('costal') else [r]):
  print(k,len(x),np.round(x.mean(axis=0),3))
