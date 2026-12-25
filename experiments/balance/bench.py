"""Independent SciPy minimum-norm check for prescribed vertical contacts."""
import json,sys
import numpy as np
from scipy.optimize import minimize
errors=[]
for row in json.load(sys.stdin):
    j={k:np.array(v) for k,v in row['joints'].items()}
    hips=(j['thigh_l']+j['thigh_r'])/2
    shoulder=(j['upper_arm_l']+j['upper_arm_r'])/2
    bar=np.array(row['bar'])
    hand=bar.copy()
    hand[0]=0
    parts=[(row['kg'],bar),(11.777,hips),(26.8266,j['spine_04']),(7.41,.55*shoulder+.45*hand)]
    for s in ['l','r']:
        h,k,a,t=[j[n+'_'+s] for n in ['thigh','shin','foot','toes']]
        parts.extend([(1.5666,(a+t)/2),(3.7075,.55*k+.45*a),(.0862,k),(9.3014,.6*h+.4*k)])
    def column(p):return np.array([1,p[0],p[2]])
    A=np.array([column(c['point']) for c in row['contacts']]).T
    b=sum(m*column(p) for m,p in parts)
    fit=minimize(lambda x:x@x/2,np.ones(6)*b[0]/6,jac=lambda x:x,
        constraints={'type':'eq','fun':lambda x:A@x-b,'jac':lambda x:A},
        bounds=[(0,None)]*6,method='SLSQP',options={'ftol':1e-9})
    assert fit.success and max(abs(A@fit.x-b))<1e-7
    errors.append(max(abs(fit.x*9.81-[c['forceN'][1] for c in row['contacts']])))
print(len(errors),max(errors))
assert len(errors)==99 and max(errors)<1e-5
