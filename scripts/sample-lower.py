"""Generate muscle properties, NOT pose/force answers. See docs/C11.md."""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
import opensim as osim

source = Path(sys.argv[1])
osim.Logger.setLevelString('error')
model = osim.Model(str(source.resolve()))
muscles = model.updMuscles()
for i in range(muscles.getSize()):
    muscle = muscles.get(i)
    muscle.set_ignore_tendon_compliance(True)
    muscle.set_ignore_activation_dynamics(True)

state = model.initSystem()
axes = ['hip_flexion', 'hip_adduction', 'knee_angle', 'ankle_angle']
coords = [model.getCoordinateSet().get(n + '_r') for n in axes]
grids = [[-20, 120, 10], [-50, 20, 10], [0, 140, 10], [-20, 50, 5]]
groups = [
    ([0, 1], 'glmax1 glmax2 glmax3 glmed1 glmed2 glmed3 glmin1 glmin2 glmin3 addmagDist addmagIsch addmagMid addmagProx addlong addbrev iliacus psoas piri'),
    ([0, 1, 2], 'bflh semimem semiten recfem grac sart tfl'),
    ([2], 'vasint vaslat vasmed bfsh'),
    ([2, 3], 'gasmed gaslat'),
    ([3], 'soleus tibant tibpost perlong perbrev edl ehl fdl fhl'),
]
dense='--knee' in sys.argv
if dense:
    grids[2]=[0,140,1]
    groups=groups[2:3]
result = dict(model=model.getName(), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              axes=axes, grids=grids, blocks=[])
if '--check' in sys.argv:
    cases = json.load(sys.stdin)
    for case in cases:
        for c, v, (lo, hi, _) in zip(coords, case['q'], grids):
            c.setValue(state, math.radians(max(lo, min(hi, v))), False)
        model.assemble(state)
        model.realizeVelocity(state)
        case.update(arms=[], capacity=[], passive=[], limited=[])
        for _, names in groups:
            for name in names.split():
                u = muscles.get(name+'_r')
                scale = u.getMaxIsometricForce()*u.getCosPennationAngle(state)
                case['arms'].append([u.computeMomentArm(state,c) for c in coords])
                case['capacity'].append(scale*u.getActiveForceLengthMultiplier(state)*u.getForceVelocityMultiplier(state))
                case['passive'].append(scale*u.getPassiveForceMultiplier(state))
    print(json.dumps(cases))
    sys.exit(0)

for indices, names in groups:
    selected = [muscles.get(n + '_r') for n in names.split()]
    table = []
    for row in itertools.product(*(range(lo, hi+1, step) for lo,hi,step in (grids[i] for i in indices))):
        q = dict(zip(indices,row))
        for i,c in enumerate(coords):
            c.setValue(state,math.radians(q.get(i,0)),False)
        model.assemble(state)
        model.realizeVelocity(state)
        for i,c in enumerate(coords):
            assert abs(math.degrees(c.getValue(state))-q.get(i,0)) < .001
        for u in selected:
            scale = u.getMaxIsometricForce()*u.getCosPennationAngle(state)
            # Signed lever arms in micrometres, active/passive capacities in decinewtons.
            table.extend(round(u.computeMomentArm(state,coords[i])*1e6) for i in indices)
            table.extend([round(10*scale*u.getActiveForceLengthMultiplier(state)*u.getForceVelocityMultiplier(state)),
                          round(10*scale*u.getPassiveForceMultiplier(state))])
    print(names,len(table),flush=True)
    result['blocks'].append(dict(indices=indices,names=names.split(),data=table))
Path('src/biomechanics/human/leg', 'knee.json' if dense else 'physiology.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
