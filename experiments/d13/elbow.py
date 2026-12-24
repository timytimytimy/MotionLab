"""Cross-check three native paths at every replayed hinge angle."""
from pathlib import Path
import math,sys,json
import numpy as np
sys.path.insert(0,'experiments/d12')
from native import arm,model
errors=[]
for path in sorted(Path(sys.argv[2]).glob('elbow-demo-*.json')):
    rows=json.loads(path.read_text())
    scale=rows[0]['scale']
    m,s=model(arm,[scale[k] for k in ['upper','shoulder','lower','h']])
    c=m.getCoordinateSet().get('elbow_flexion')
    muscles=[m.getMuscles().get(k) for k in ('BIC_long','BIC_brevis','TRIlong')]
    for r in rows:
        c.setValue(s,math.radians(r['angle']),False)
        m.assemble(s)
        m.realizePosition(s)
        native=[[u.getLength(s),u.computeMomentArm(s,c)] for u in muscles]
        errors.extend(np.abs(np.array(native)-np.array(r['elbow']))*1000)
assert len(errors)==915 and np.isfinite(errors).all()
print('length, arm errors mm p95/max',np.percentile(errors,[95,100],axis=0))
