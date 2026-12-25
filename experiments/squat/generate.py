from arm import *
from squat import family,FE
from native_probe import top,bottom
import gzip,xml.etree.ElementTree as ET,hashlib
out=Path('src/motions/squat/wasm')
source=Path(sys.argv[3])
assert hashlib.sha256(source.read_bytes()).hexdigest()=='53f84b9552b1c5eceee3768fa820b75bd675daeea473f918cffeb5c6337f0c13'
def vec(p):return list(p.to_numpy())
def mass(m,s):
 return [dict(name=b.getName(),kg=b.getMass(),point=vec(b.findStationLocationInGround(s,b.getMassCenter()))) for b in m.getBodySet() if b.getMass()>0]
def shoulder(pts):
 p=solveik(pts);m=model();s=m.initSystem()
 for c,v in zip(m.getCoordinateSet(),p.q):c.setValue(s,v,False)
 m.assemble(s);m.realizePosition(s)
 return dict(q=p.q.tolist(),bar=list(p.bar),gravity=mass(m,s))
poses={k:shoulder(p) for k,p in arms.items()}
m=o.Model(str(source))
fs=m.updForceSet()
for i in reversed(range(fs.getSize())):
 if not family(fs.get(i).getName()):fs.remove(i)
s=m.initSystem()
locked=[c.getName() for c in m.getCoordinateSet() if not c.isConstrained(s) and c.getName()!=FE]
for name in locked:m.updCoordinateSet().get(name).setDefaultLocked(True)
s=m.initSystem();m.realizePosition(s)
def pt(name,v):return np.array(vec(m.getBodySet().get(name).findStationLocationInGround(s,v)))
t=pt('torso',top);b=pt('pelvis',bottom)
muscles=[u.getName() for u in m.getMuscles()]
assert len(muscles)==238
spec=dict(coordinates=[c.getName() for c in m.getCoordinateSet()],muscles=muscles,controls=[],joints=[],gravity=[0,0,0])
data=dict(poses=poses,spec=spec,gravity=mass(m,s),hip=list(pt('femur_l',o.Vec3(0))),top=list(t),axis=list((t-b)/np.linalg.norm(t-b)),groups=list(map(family,muscles)),fe=spec['coordinates'].index(FE))
(out/'setup.json').write_text(json.dumps(data,indent=1))
import tempfile
with tempfile.TemporaryDirectory() as tmp:
 name=tmp+'/spine.osim';m.printToXML(name);tree=ET.parse(name).getroot()
for e in tree.iter():
 for ch in list(e):
  if ch.tag in ('attached_geometry','MarkerSet'):e.remove(ch)
ET.indent(tree,space='')
Path('vendor/opensim/spine.osim.gz').write_bytes(gzip.compress(ET.tostring(tree),mtime=0))
