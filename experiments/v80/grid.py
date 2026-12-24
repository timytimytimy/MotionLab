"""Generate OpenSim hip sweep for three body shapes and the two pelvic wraps."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim
scales={}
for x in map(json.loads,open(sys.argv[2])):scales[x['key']]=x['scale']
for profile,scale in scales.items():
 for code in ['all','-y']:
    m,s,c=make(scale)
    for n in ('2','3'):
        w=m.getBodySet().get('pelvis').getWrapObjectSet().get('Gmax'+n+'_at_pelvis_r')
        w.set_quadrant(code)
    m.finalizeFromProperties();s=m.initSystem()
    paths=[m.getMuscles().get('glmax'+n+'_r') for n in ('2','3')]
    for ad in [-50,-40,-30,-20,-10,0,10,20]:
        for deg in range(0,156):
            q=[deg,ad,60,0]
            pose((m,s,c),q)
            print(json.dumps([profile,code,scale,q,[[a.getLength(s),a.computeMomentArm(s,c[0])] for a in paths]]))
