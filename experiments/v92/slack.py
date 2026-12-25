"""ST onset at fixed 0° hip flexion. Activation 0.01 per PMC8799393."""
from probes import build,route,osim,np
from scipy.optimize import brentq
case=build(1,1,1,1)
m,s,c=case
u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get('semiten_r'))
T=u.getTendonSlackLength()
o=u.getOptimalFiberLength()
h=np.sin(u.getPennationAngleAtOptimalFiberLength())
def onset(k):
    for coord,v in zip(c,[0,0,k,0]):coord.setValue(s,np.deg2rad(v),False)
    m.realizePosition(s)
    L,_=route(case,u,'semiten',(1,1,1,1))
    def fiber(e):
        return max(u.getMinimumFiberLength()/o,np.hypot(max(0,(L-T*(1+e))/o),h))
    def balance(e):
        z=fiber(e)
        return (.01*u.getActiveForceLengthCurve().calcValue(z)+u.getFiberForceLengthCurve().calcValue(z))*np.sqrt(1-(h/z)**2)-u.getTendonForceLengthCurve().calcValue(1+e)
    strain=brentq(balance,0,2) if balance(0)>0 else 0
    return fiber(strain)-1-u.getFiberForceLengthCurve().get_strain_at_zero_force()
angles=np.linspace(90,0,361)
diff=np.array([onset(k) for k in angles])
assert np.isfinite(diff).all()
print('hip 0 deg, ST maximum slack excess',diff.max(),'at',angles[diff.argmax()])
j=np.flatnonzero(diff>0)
if len(j) and j[0]>0:print('continuous onset deg',brentq(onset,angles[j[0]],angles[j[0]-1]))
else:print('no crossing observed within [0,90]')
