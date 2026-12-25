"""Path continuity test. Reference side selected by continuation from 90 degrees."""
import sys,json,numpy as np
sys.path.insert(0,'experiments/v79')
from native_hip import make,pose,osim
x=json.loads(open(sys.argv[2]).readlines()[8])
for code in ['all','-x','+x','-y','+y','+z','-z']:
 m,s,c=make(x['scale'])
 for n in ('2','3'):
    w=m.getBodySet().get('pelvis').getWrapObjectSet().get('Gmax'+n+'_at_pelvis_r')
    w.set_quadrant(code)
 m.finalizeFromProperties();s=m.initSystem()
 paths=[m.getMuscles().get('glmax'+n+'_r') for n in ('2','3')]
 for deg in [90,120,149,150,155]:
    pose((m,s,c),[deg,*x['q'][1:]])
    print(code,deg,*[np.round([a.getLength(s),a.computeMomentArm(s,c[0])],6) for a in paths])
