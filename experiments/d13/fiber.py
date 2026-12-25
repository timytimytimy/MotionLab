"""Use native Millard curves and posture-independent length scales."""
from hip import human,atlas
from pathlib import Path
import numpy as np,sys,json,opensim as osim
names=[n for b in atlas['blocks'] for n in b['names']]
def lengths(factors,curves=None):
    m,s,c=human(factors)
    out=[]
    for k in names:
        u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
        if curves is not None:
            ac=u.getActiveForceLengthCurve()
            pc=u.getFiberForceLengthCurve()
            curves.append([[round(f.calcValue(i/100),7) for i in range(0,301)] for f in [ac,pc]])
        out.append([u.getOptimalFiberLength(),u.getTendonSlackLength(),u.getMinimumFiberLength()/u.getOptimalFiberLength()])
    return np.array(out)
curves=[]
base=lengths([1]*4,curves)
grad=[]
for d in np.eye(4)[1:]*.04:
    a,b=lengths(1+d),lengths(1-d)
    assert np.max(abs(a[:,0]/base[:,0]-a[:,1]/base[:,1]))<1e-6
    grad.append((a[:,0]-b[:,0])/base[:,0]/.08)
def pack(curves,grad,base):
    assert all(c[0]==curves[0][0] for c in curves)
    return dict(grad=np.array(grad).round(8).tolist(),mins=base[:,2].round(8).tolist(),
                active=curves[0][0],passive=[c[1] for c in curves])
Path(sys.argv[2]).write_text(json.dumps(pack(curves,grad,base),separators=(',',':'))+'\n')
