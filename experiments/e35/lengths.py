"""Generate lengths at the exact nodes already used by the leg atlas."""
from pathlib import Path
import math,itertools,sys,json,hashlib
import opensim as os
root=Path('src/biomechanics/human/leg')
atlas=json.loads((root/'physiology.json').read_text())
knee=json.loads((root/'knee.json').read_text())
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()==atlas['sha256']
os.Logger.setLevelString('error')
m=os.Model(str(src));s=m.initSystem()
axes=[m.getCoordinateSet().get(n+'_r') for n in atlas['axes']]
tables=[]
for block in atlas['blocks']:
    grids=knee['grids'] if block['indices']==[2] else atlas['grids']
    names=block['names']
    paths=[m.getMuscles().get(n+'_r') for n in names]
    table=[]
    for angles in itertools.product(*(range(lo,hi+1,step) if i in block['indices'] else [0] for i,(lo,hi,step) in enumerate(grids))):
        def set_pose(q):
            for c,d in zip(axes,q):c.setValue(s,math.radians(d),False)
            m.assemble(s)
            m.realizePosition(s)
        set_pose(angles)
        # 0.01 mm; the path-switch node uses the same branch as the
        # corresponding force atlas. Never erase the boundary warning.
        lengths=[round(1e5*u.getLength(s)) for u in paths]
        if 'recfem' in names and angles[0]==120 and angles[2]==140:
            i=names.index('recfem')
            if paths[i].computeMomentArm(s,axes[2])>0:
                set_pose([120,angles[1],139,0])
                lengths[i]=round(1e5*paths[i].getLength(s))
        table.extend(lengths)
    tables.append(table)
(root/'lengths.json').write_text(json.dumps(dict(source=atlas['sha256'],blocks=tables),separators=(',',':'))+'\n')
