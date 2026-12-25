"""CC-BY-4.0 Human Muscle Rig 1.1.0, see assets/human-muscle-rig.NOTICE.md."""
import json,struct,numpy as np
from pathlib import Path
with open('assets/human-muscle-rig.glb','rb') as f:
 f.read(12);size,tag=struct.unpack('<II',f.read(8));d=json.loads(f.read(size));f.read(8);raw=f.read()
def read(i):
 a=d['accessors'][i];b=d['bufferViews'][a['bufferView']]
 return np.frombuffer(raw,{5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']],count=a['count']*{'VEC3':3,'VEC2':2,'SCALAR':1}[a['type']],offset=b.get('byteOffset',0)+a.get('byteOffset',0)).reshape(a['count'],-1)
p=next(x for x in d['meshes'][0]['primitives'] if x['extras']['layer']=='bones')
v,n,uv=[read(p['attributes'][k]).astype(float) for k in ['POSITION','NORMAL','TEXCOORD_0']]
faces=read(p['indices']).reshape(-1,3)
cells=(uv[:,0]*512).astype(int)
names={x['id']:x['cell'] for x in json.load(open('assets/human-muscle-rig.json'))['structures']}
def verts(name):return v[cells==names[name]]
if __name__=='__main__':
 for k in ['scapula_l','humerus_l','clavicle_l']:
  r=verts(k)
  print(k,len(r),r.min(0),r.max(0))
 print([k for k in names if 'rib' in k or 'sternum' in k or 'vertebra' in k])
from scipy.optimize import least_squares
def surface():
 # Absolute mm. The neutral rig joint is the seed, not a prescribed glenoid normal.
 seed=np.array([161.06633065,1315.09639287,75.00068242])
 h=1000*verts('humerus_l')
 a=h[np.linalg.norm(h-seed,axis=1)<25]
 ball=least_squares(lambda x:np.linalg.norm(a-x[:3],axis=1)-x[3],[*seed,23])
 centre=ball.x[:3];r=ball.x[-1]
 u=centre-1000*v
 dist=np.linalg.norm(u,axis=1)
 mask=(cells==names['scapula_l'])&(dist<r+6)&(np.sum(n*u,axis=1)>.8*dist)&(u[:,0]>0)
 x=v[mask]*1000
 axis=np.linalg.svd(x-x.mean(0),full_matrices=False)[-1][-1]
 if axis[0]<0:axis=-axis
 ap=np.cross(axis,[0,1,0]);ap/=np.linalg.norm(ap)
 sup=np.cross(ap,axis)
 y=(x-x.mean(0))@np.array([ap,sup,axis]).T
 print('sphere',ball.x,'rms',np.sqrt(np.mean(ball.fun**2)),'socket',len(x),x.mean(0)-centre,'axis',axis,'range',y.min(0),y.max(0))
 print('span',np.ptp(y,axis=0),'normals',np.mean(n[mask],axis=0))
if __name__=='__main__':surface()
