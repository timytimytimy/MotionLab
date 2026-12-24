"""Supplement the original RLU properties outside nominal hip ROM. No fitted forces."""
import sys,json,math,itertools
from pathlib import Path
sys.path.insert(0,'experiments/pull')
from reference import atlas,model,state,coords
coords[0].setRangeMax(math.radians(140))
state=model.initSystem()
coords[0].setClamped(state,False)
out=[]
for block in atlas['blocks'][:2]:
    ids=block['indices']
    table=[]
    for angles in itertools.product(range(125,141,5),range(-50,21,10),*([range(0,141,10)] if 2 in ids else [])):
        for c,v in zip(coords,(*angles,0,0)): c.setValue(state,math.radians(v),False)
        model.assemble(state)
        model.realizeVelocity(state)
        assert abs(math.degrees(coords[0].getValue(state))-angles[0])<.001
        for name in block['names']:
            m=model.getMuscles().get(name+'_r')
            scale=m.getMaxIsometricForce()*m.getCosPennationAngle(state)
            table.extend(round(m.computeMomentArm(state,coords[i])*1e6) for i in ids)
            table.extend([round(10*scale*m.getActiveForceLengthMultiplier(state)*m.getForceVelocityMultiplier(state)),round(10*scale*m.getPassiveForceMultiplier(state))])
    out.append(table)
Path('src/families/lower-body/hip-high.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
