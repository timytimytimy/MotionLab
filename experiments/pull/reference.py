"""Independent static distal-to-proximal equilibrium with Python OpenSim 4.6."""
import json,sys,hashlib
import numpy as np
from math import sin,cos,tan,atan2,hypot
from pathlib import Path
from scipy.optimize import minimize
import opensim as osim
atlas=json.loads(Path('src/biomechanics/human/leg/physiology.json').read_text())
source=Path(sys.argv[1])
assert hashlib.sha256(source.read_bytes()).hexdigest()==atlas['sha256']
osim.Logger.setLevelString('error')
model=osim.Model(str(source.resolve()))
names=sum((b['names'] for b in atlas['blocks']),[])
muscles=[model.updMuscles().get(n+'_r') for n in names]
for m in muscles:
    m.set_ignore_tendon_compliance(True)
    m.set_ignore_activation_dynamics(True)
state=model.initSystem()
coords=[model.getCoordinateSet().get(n+'_r') for n in atlas['axes']]
def vec(v): return np.array([v[k] for k in 'xyz'])
def solve(q,tau,restriction=None):
    for c,v in zip(coords,np.radians(q)):
        c.setValue(state,v,False)
    model.assemble(state)
    model.realizeVelocity(state)
    arms=np.array([[m.computeMomentArm(state,c) for m in muscles] for c in coords])
    scale=np.array([m.getMaxIsometricForce()*m.getCosPennationAngle(state) for m in muscles])
    caps=scale*2.5*[m.getActiveForceLengthMultiplier(state)*m.getForceVelocityMultiplier(state) for m in muscles]
    passive=scale*[m.getPassiveForceMultiplier(state) for m in muscles]
    if restriction is not None:
        caps*=np.array([restriction if n in ('recfem','vasmed','vasint','vaslat') else 1 for n in names])
    A=arms*caps
    b=tau-arms@passive
    r=minimize(lambda x:x@x,np.zeros(len(caps)),jac=lambda x:2*x,method='SLSQP',
            constraints=dict(type='eq',fun=lambda x:A@x-b,jac=lambda x:A),bounds=[(0,None if restriction is None else 1)]*len(caps),options={'ftol':1e-10})
    if restriction is not None:
        if not r.success or max(abs(A@r.x-b))>1e-6:return None
        return caps*r.x,max(r.x),float(r.x@r.x)
    assert r.success and max(abs(A@r.x-b))<1e-6,r.message
    return caps*r.x
def simulate(row,barMass=100,shearScale=1,restriction=None):
    a=row['pitch']
    toe=row['toe']
    hip,bar=vec(row['hip']),vec(row['bar'])
    legs=[[vec(v) for v in leg] for leg in row['legs']]
    axis=np.array([0,cos(a),sin(a)])
    shoulder=hip+.504*axis
    def mass(*parts): return sum(m*p for m,p in parts)
    whole=mass((barMass,bar),(11.777,hip),(26.8266,hip+.32*axis),(7.41,.55*shoulder+.45*bar))
    distal=[]
    for s,(H,K,A) in zip([1,-1],legs):
        foot=A+.06*np.array([s*sin(toe),0,cos(toe)])
        parts=[(1.5666,foot),(3.7075,.55*K+.45*A),(.0862,K),(9.3014,.6*H+.4*K)]
        distal.append(parts)
        whole+=mass(*parts)
    # Smooth handover on the floor, retaining enough bar tension to
    # keep the combined centre of pressure ahead of the heel.
    rear=-.065*cos(toe)
    bare=whole-barMass*bar
    minimum=max(0,(75.337*rear-bare[2])/(bar[2]-rear))
    t=min(row['t'],1-row['t'])
    fraction=.5-.5*cos(np.pi*min(1,t/.04))
    carried=minimum+(barMass-minimum)*fraction
    whole=bare+carried*bar
    total=75.337+carried
    x,_,z=whole/total
    half=legs[0][2][0]
    along=min(.185,z/cos(toe))
    inward=(z-along*cos(toe))/sin(toe) if z>.185*cos(toe) else 0
    assert inward<=.045+1e-8 and along>=-.065-1e-8
    span=half+along*sin(toe)-inward*cos(toe)
    loads=9.81*total*np.array([.5+.5*x/span,.5-.5*x/span])
    shear=0
    denom=0
    for s,(H,K,A),F in zip([1,-1],legs,loads):
        for J in [H,K]:
            shear+=J[1]*(span-s*J[0])*F
            denom+=J[1]**2+(.85*H[1])**2
    shear=np.clip(shearScale*shear/denom,0,.5*min(loads))
    out=[]
    for s,(H,K,A),F,parts in zip([1,-1],legs,loads,distal):
        cop=np.array([s*span,0,z])
        grf=np.array([-s*shear,F,0])
        def moment(J,n):
            return np.cross(cop-J,grf)+sum(np.cross(P-J,[0,-9.81*m,0]) for m,P in parts[:n])
        Mh,Mk,Ma=moment(H,4),moment(K,3),moment(A,1)
        u=K-H
        v=A-K
        tilt=atan2(u[2],-u[1])
        knee=np.cross(u,v)
        angle=atan2(np.linalg.norm(knee),u@v)
        knee/=np.linalg.norm(knee)
        ankle=np.array([cos(toe),0,-s*sin(toe)])
        q=np.degrees([.55*a+tilt,-atan2(s*u[0],hypot(u[1],u[2])),angle,atan2(-s*sin(toe)*v[0]-cos(toe)*v[2],-v[1])])
        tau=np.array([Mh[0],s*(Mh[2]*cos(tilt)+Mh[1]*sin(tilt)),-Mk@knee,Ma@ankle])
        assert all(lo-.001<=a<=hi+.001 for a,(lo,hi,_) in zip(q,atlas['grids'])),q
        y=solve(q,tau,restriction)
        if restriction is not None:y=y[0]
        out.append(dict(plateN=9.81*(barMass-carried),q=q.tolist(),tau=tau.tolist(),cop=cop.tolist(),grf=grf.tolist(),y=y.tolist(),quad=sum(y[names.index(n)] for n in ['recfem','vasmed','vasint','vaslat'])))
    return out
if __name__=='__main__':
    data=json.load(sys.stdin)
    for row in data:
        row['ref']=simulate(row)
    json.dump(data,sys.stdout)
