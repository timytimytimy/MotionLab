"""Numerically integrate normalized excitation limits, including irregular times."""
import opensim as o
from scipy.integrate import solve_ivp
import json
from pathlib import Path
model=o.MuscleFirstOrderActivationDynamicModel()
model.set_minimum_activation(0)
model.set_activation_time_constant(.01)
model.set_deactivation_time_constant(.04)
model.finalizeFromProperties()
def limits(p,dt):
    def endpoint(u):
        return solve_ivp(lambda t,a:[model.calcDerivative(float(a[0]),u)],[0,dt],[p],rtol=1e-10,atol=1e-12).y[0,-1]
    return [float(endpoint(u)) for u in [0.,1.]]
if __name__=='__main__':
    rows=[[x,t,*limits(x,t)] for t in [.005,.033,4/60,.14] for x in [.01,.1,.4,.7,.98]]
    Path('experiments/d13/activation.json').write_text(json.dumps(rows,indent=2)+'\n')
