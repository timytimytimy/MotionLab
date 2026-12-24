"""Prescribe successive fibre lengths; solve for musculotendon length with native curves."""
from transfer import *
from native import atlas
from scipy.optimize import brentq
import itertools
m,_,_=make(dict(thigh=1,hip=1,shin=1,h=1))
out=[]
for k in [n for b in atlas['blocks'] for n in b['names']]:
    u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
    h=math.sin(u.getPennationAngleAtOptimalFiberLength())
    T=u.getTendonSlackLength()
    o=u.getOptimalFiberLength()
    for z,change,a in itertools.product([.8,1.,1.3],[-.15,-.02,.02,.15],[.1,.7]):
        last=z-change
        dt=.05
        fv=u.getForceVelocityCurve().calcValue(change/(u.getMaxContractionVelocity()*dt))
        active=a*fv*u.getActiveForceLengthCurve().calcValue(z)
        passive=u.getFiberForceLengthCurve().calcValue(z)
        force=math.sqrt(1-(h/z)**2)*(active+passive)
        e=brentq(lambda x:u.getTendonForceLengthCurve().calcValue(1+x)-force,0,.4)
        L=T*(1+e)+o*math.sqrt(z*z-h*h)
        out.append([k,L,T,o,a,force,e,last,dt])
json.dump(out,open(sys.argv[2],'w'))
