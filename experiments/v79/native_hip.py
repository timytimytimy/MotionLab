"""Audit signed static hip capacity independently using native RLU geometry and curves."""
import sys,json,numpy as np,math,collections
from scipy.optimize import brentq
sys.path.insert(0,'experiments/m3')
from transfer import make,pose,osim
from native import atlas
def endpoints(u,L):
    T=u.getTendonSlackLength();o=u.getOptimalFiberLength()
    h=math.sin(u.getPennationAngleAtOptimalFiberLength())
    def solve(a):
        def residual(e):
            z=max(u.getMinimumFiberLength()/o,math.hypot(max(0,(L-T*(1+e))/o),h))
            return (u.getActiveForceLengthCurve().calcValue(z)*a+u.getFiberForceLengthCurve().calcValue(z))*math.sqrt(max(0,1-(h/z)**2))-u.getTendonForceLengthCurve().calcValue(1+e)
        e=brentq(residual,0,2) if residual(0)>0 else 0
        return u.getMaxIsometricForce()*u.getTendonForceLengthCurve().calcValue(1+e)
    return solve(0),solve(1)
if __name__=='__main__':
    cases={};cache={}
    for x in map(json.loads,open(sys.argv[2])):
     if 'audit' not in x:continue
     key=x['key'];q=x['q']
     if key not in cases:cases[key]=make(x['scale'])
     case=cases[key];m,s,coords=case
     tag=(key,*np.round(q,7))
     if tag not in cache:
        pose(case,q)
        total=0;contrib={}
        for block in atlas['blocks']:
            if 0 not in block['indices']:continue
            for k in block['names']:
                u=osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
                a=u.computeMomentArm(s,coords[0])
                idle,full=endpoints(u,u.getLength(s))
                contrib[k]=-a*(full if a<0 else idle)
        # Share the V78 area hypothesis so the difference only tests geometry and muscle curves.
        cache[tag]=sum(contrib.values())*x['kg']/(75.337*x['scale']['h'])
     a=x['audit'];_,target,_,terms=a['model'][0]
     web=-sum(r*(a['passive'][j]+(a['caps'][j] if r<0 else 0)) for j,r in terms)
     print(json.dumps([x['id'],key,x['name'],x['i'],q[0],-target,web,cache[tag]]))
