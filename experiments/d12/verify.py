"""Generate held-out values independently of the D1 sensitivity tables."""
from pathlib import Path
import json
from native import model, sample, elbow, leg, arm
report=json.loads(Path('experiments/d12/reference.json').read_text())
out=[]
for case in ['mixed','reverse']:
    scales=report['results'][case]['scales']
    data,pts=sample(scales,report['poses'])
    out.append(dict(scales=scales,leg=[x.round(7).tolist() for x in data],
                    elbow=elbow(scales)[::3].round(7).tolist(),anchor=pts['glmax1']))
m,s=model(arm,[1]*4)
points={}
for name,key in zip(['BIC_long','BIC_brevis','TRIlong'],['biceps_brachii_long','biceps_brachii_short','triceps_long']):
    path=m.getMuscles().get(name).getGeometryPath().getPathPointSet()
    points[key]=[]
    for i in [0,path.getSize()-1]:
        p=path.get(i)
        points[key].append([p.getParentFrame().getName(),*p.getLocation(s).to_numpy().round(7).tolist()])
Path('src/biomechanics/human/leg/elbow-points.json').write_text(json.dumps(points)+'\n')
Path('experiments/d12/heldout.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
