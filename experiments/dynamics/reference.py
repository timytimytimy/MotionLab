"""Python OpenSim muscle torque probe, pin-joint check and distal inverse dynamics."""
import sys, json, runpy
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import opensim as o
root=Path(__file__).resolve().parents[1]
trial=runpy.run_path(str(root/'balance/reference.py'))['trial']
sys.path.insert(0,str(root/'squat'))
from squat import Experiment

def pressure(scale,q):
    a=np.pi*np.array([.06606,.01,.01])
    kkt=np.block([[np.diag([1600000,90000,120000]),a[:,None]],[a[None,:],np.zeros((1,1))]])
    return np.linalg.solve(kkt,[2400*scale,355*scale,317.5*scale,-np.pi*.01*.04251*q])[-1]/1000

def experiment(row,data):
    f=row['frame']
    initial=pressure(1,0)
    e=Experiment(sys.argv[2],f,pressure=initial)
    d=e.balance(.15,0)
    forces=e.read(e.s)
    back=(forces['longissimus']+forces['iliocostalis'])/2
    unit=-e.response(d,.15,0,1)
    gain=e.response(d+.1,.15,0)/(.1*unit)
    ab=e.response(d,.05,0)/unit
    dry=Experiment(sys.argv[2],f)
    air=-dry.response(d,.15,0)/(initial*unit)
    h=np.array([row['hip'][k] for k in 'xyz'])
    a=row['pitch']
    axis=np.array([np.sin(a),np.cos(a)])
    bar=np.array([f['x'],f['y']])
    X=np.array([bar,.32*axis,.55*.504*axis+.45*bar])
    m=np.array([100,26.8266,7.41])
    I=m@(X**2).sum(axis=1)
    # Pin joint in x-right y-up space, positive OpenSim rotation is extension.
    c=m@X/m.sum()
    native=o.Model()
    native.setGravity(o.Vec3(0,-9.81,0))
    iz=I-m.sum()*c@c
    body=o.Body('rack',m.sum(),o.Vec3(*c,0),o.Inertia(iz,iz,iz))
    j=o.PinJoint('pitch',native.getGround(),o.Vec3(0),o.Vec3(0),body,o.Vec3(0),o.Vec3(0))
    native.addBody(body);native.addJoint(j)
    motor=o.CoordinateActuator(j.updCoordinate().getName())
    motor.setOptimalForce(1)
    native.addForce(motor)
    state=native.initSystem()
    def rhs(t,y,out=False):
        q,v,r,b=y
        target=loss if .1<=t<.35 else 0
        R=np.array([[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]])
        P=X@R
        p=pressure(1-2.5*r,q)
        torque=9.81*m@X[:,0]+b-gain*d*r+2.5*r*ab+(p-initial)*air+550*q+95*v
        acc=(9.81*m@P[:,0]-torque)/I
        if not out:
            return [v,acc,(target-r)/.045,(850*q+100*v-b)/.06]
        coord=j.updCoordinate()
        coord.setValue(state,-q);coord.setSpeedValue(state,-v)
        native.setControls(state,o.Vector(1,float(torque)))
        native.realizeAcceleration(state)
        assert abs(coord.getAccelerationValue(state)+acc)<1e-6
        A=acc*P[:,::-1]*[1,-1]-v*v*P
        dynamic=[(kg,h+[0,Y,Z],np.array([0,ay,az])) for kg,(Z,Y),(az,ay) in zip(m,P,A)]
        r2=dict(row,pitch=a+q,bar=dict(zip('xyz',dynamic[0][1])))
        leg=trial(r2,1,data,1,dynamic)
        assert leg
        return dict(acceleration=A.tolist(),pitch=np.degrees(a+q),bar=(P[0,0]-bar[0])*1000,pressure=p,
                    back=back*(1-r+b/(gain*d)),F=175.337*9.81+m@A[:,1],**leg)
    for loss in [0,.1,.2]:
        def run(step):
            sol=solve_ivp(rhs,[0,1.6],np.zeros(4),rtol=1e-10,atol=1e-12,max_step=step,dense_output=True)
            assert sol.success
            return sol.sol(np.arange(81)*.02).T
        ys=run(.004)
        assert np.max(abs(ys[:,0]-run(.002)[:,0]))<np.radians(.001)
        if not loss:assert abs(ys).max()<1e-10
        result=[rhs(i*.02,y,True) for i,y in enumerate(ys)]
        peak=max(result,key=lambda r:r['bar'])
        print(row['rack'],loss,d,air,gain,ab,peak['bar'],peak['pitch'],peak['sums'][:2],file=sys.stderr)
        print(json.dumps(dict(rack=row['rack'],loss=loss,rows=result)),flush=True)
data=json.load(sys.stdin)
for row in data['rows']:
    if not row['ds'] and not row['db']:experiment(row,data)
