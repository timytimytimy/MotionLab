"""Refine rectus femoris leverage near the deep-flexion atlas boundary."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pull'))
from reference import model,state,coords,muscles,names,atlas
m=muscles[names.index('recfem')]
def sample(adduction,knee):
    for c,v in zip(coords,[120,adduction,knee,0]):
        c.setValue(state,math.radians(v),False)
    model.assemble(state)
    model.realizeVelocity(state)
    assert all(abs(math.degrees(c.getValue(state))-v)<.001 for c,v in zip(coords,[120,adduction,knee,0]))
    scale=m.getMaxIsometricForce()*m.getCosPennationAngle(state)
    return [*[round(m.computeMomentArm(state,c)*1e6) for c in coords[:3]],round(10*scale*m.getActiveForceLengthMultiplier(state)),round(10*scale*m.getPassiveForceMultiplier(state))]
data=[sample(a,139) for a in range(-50,21,10)]
assert all(row[2]<0 for row in data)
for a in range(-50,21,10):
    print(a,[sample(a,k)[2] for k in (130,135,138,139,140)])
Path('src/biomechanics/human/leg/rectus.json').write_text(json.dumps(dict(sha256=atlas['sha256'],data=data),separators=(',',':'))+'\n')
