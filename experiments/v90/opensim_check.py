"""Independent native stations + generalized moment arms. From repository root."""
import numpy as np, opensim as os, tempfile, gzip, json, sys
from pathlib import Path
os.Logger.setLevelString('error')
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'arm.osim'
 p.write_bytes(gzip.decompress(Path('vendor/opensim/bench.osim.gz').read_bytes()))
 if '--no-wrap' in sys.argv:
  import xml.etree.ElementTree as ET
  tree=ET.parse(p)
  for wrap in tree.findall('.//PathWrapSet/objects'):wrap.clear()
  tree.write(p)
 m=os.Model(str(p));s=m.initSystem()
cs=[m.getCoordinateSet().get(i) for i in range(17)]
for c in cs[:6]:c.setValue(s,0,False)
m.assemble(s);m.realizePosition(s)
J=m.getJointSet().get('GlenoHumeral')
def joint(j):return m.getJointSet().get(j).getChildFrame().getPositionInGround(s).to_numpy().copy()
def R(k):
 T=m.getBodySet().get(k).getTransformInGround(s)
 r=T.R()
 A=np.array([[r.get(i,j) for j in range(3)] for i in range(3)])
 assert np.linalg.norm(A.T@A-np.eye(3))<1e-10 and np.linalg.det(A)>0
 return A
def unit(x):return x/np.linalg.norm(x)
G=joint('GlenoHumeral')
assert np.max(abs(R('thorax')-np.eye(3)))<1e-9
def groups(root):return json.loads((root/'src/biomechanics/human/cuff.json').read_text())
previous=groups(Path(sys.argv[1]));correct=groups(Path('.'))
delta=[];err=[]
for name,rows in correct.items():
 for i,(key,F,a,b,L) in enumerate(rows):
  muscle=m.getMuscles().get(key)
  pts=muscle.getGeometryPath().getPathPointSet()
  A=pts.get(0).getLocationInGround(s).to_numpy()-G
  B=R('humerus').T@(pts.get(1).getLocationInGround(s).to_numpy()-G)
  assert abs(F-muscle.getMaxIsometricForce())<1e-6
  delta.append(1000*np.linalg.norm(A-previous[name][i][2]))
  err.append(1000*max(np.linalg.norm(A-a),np.linalg.norm(B-b)))
  print(key,'mm',delta[-1],err[-1],file=sys.stderr)
assert max(err)<1e-4
hinge=np.array([.04940001,.03660001,.99810825])
def pose(q):
 for c,v in zip(cs[12:15],q):c.setValue(s,float(v),False)
 m.realizePosition(s)
def muscle(key):return m.getMuscles().get(key)
names=[r[0] for group in correct.values() for r in group]
pec=['PectoralisMajorThorax_M','PectoralisMajorClavicle_S','PectoralisMajorThorax_I']
diff=[];summary={}
for plane in [0,30,60]:
 for elev in [30,45,60,75,90]:
  for twist in [-20,0,20]:
   q=np.radians([plane,elev,twist]);pose(q)
   h=unit(joint('elbow')-G)
   front=unit(np.cross(R('humerus')@hinge,h))
   out=unit(np.cross(h,front))
   assert np.linalg.det(np.array([front,-h,out]))>.99999
   stations={k:(muscle(k).getGeometryPath().getPathPointSet().get(1).getLocationInGround(s).to_numpy()-G).tolist() for k in names}
   print(json.dumps(dict(q=q.tolist(),hum=h.tolist(),front=front.tolist(),out=out.tolist(),stations=stations)))
   for j in range(3):
    dz=np.eye(3)[j]*1e-5
    def read(z):
     pose(z)
     return np.array([muscle(k).getLength(s) for k in names+pec])
    v=(read(q-dz)-read(q+dz))/2e-5
    pose(q)
    ref=np.array([muscle(k).computeMomentArm(s,cs[12+j]) for k in names+pec])
    for k,i,jj in zip(names+pec,v,ref):
     summary.setdefault(k,[]).append(abs(i-jj))
    diff.extend(abs(v-ref))
print('native moment arms n, percentiles (mm)',len(diff),np.percentile(diff,[50,95,100])*1000,file=sys.stderr)

for k,vs in summary.items():print(k,np.percentile(vs,[50,95,100])*1000,file=sys.stderr)

if '--no-wrap' in sys.argv:assert max(diff)<1e-6
