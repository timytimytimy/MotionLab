import sys
sys.path.insert(0,'experiments/v88')
from anatomy import *
seed=1000*np.array(json.load(open('assets/body.json'))['axes']['thigh_l']['position'])
p=next(x for x in d['meshes'][0]['primitives'] if x['extras']['layer']=='muscles')
v,uv=[read(p['attributes'][k]).astype(float) for k in ['POSITION','TEXCOORD_0']]
cells=(uv[:,0]*512).astype(int)
t=1000*v[cells==names['adductor_magnus_l']]-seed
radius=np.linalg.norm(t[t[:,2]<0,1:],axis=1).min()
print('posterior bed radius (mm)',radius)
# Round down at 0.1 mm resolution to stay inside the mesh.
assert np.floor(radius*10)/10==43.8
