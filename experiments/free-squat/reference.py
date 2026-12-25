"""Python OpenSim muscle torque probe, three-joint inverse dynamics and distal inverse dynamics."""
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
    H,K,A=np.array(row['joints'][0])
    shin=(K-A)[[2,1]]
    thigh=(H-K)[[2,1]]
    # Each link uses its neutral pose as body axes. The two legs are merged.
    links=[[(7.415,.55*shin),(.1724,shin)],[(18.6028,.6*thigh),(11.777,thigh)],list(zip(m,X))]
    D=np.array([[1.,0,0],[-1.,1,0],[0,-1.,1]])
    native=o.Model()
    native.setGravity(o.Vec3(0,-9.81,0))
    parent=native.getGround()
    joints=[]
    for i,link in enumerate(links):
        mass=sum(k for k,u in link)
        com=sum(k*u for k,u in link)/mass
        iz=sum(k*((u-com)@(u-com)) for k,u in link)
        body=o.Body('link'+str(i),mass,o.Vec3(*com,0),o.Inertia(iz,iz,iz))
        loc=[np.zeros(2),shin,thigh][i]
        j=o.PinJoint(['ankle','knee','hip'][i],parent,o.Vec3(*loc,0),o.Vec3(0),body,o.Vec3(0),o.Vec3(0))
        native.addBody(body);native.addJoint(j)
        joints.append(j);parent=body
    state=native.initSystem()
    ids=o.InverseDynamicsSolver(native)
    mass=np.array([k for link in links for k,u in link])
    points=np.zeros((7,3,2))
    n=0
    for i,link in enumerate(links):
        for k,u in link:
            points[n,:i+1]=[shin,thigh,u][:i]+[u]
            n+=1
    total=mass.sum()+3.1332
    g0=9.81*(mass@points[:,:,0])
    def rhs(t,y,out=False):
        q,v,r,b=y[:3],y[3:6],y[6],y[7]
        target=loss if .1<=t<.35 else 0
        C,S=np.cos(q),np.sin(q)
        Z=points[:,:,0]*C+points[:,:,1]*S
        Y=points[:,:,1]*C-points[:,:,0]*S
        P=np.column_stack([Z.sum(axis=1),Y.sum(axis=1)])
        M=Y.T@(mass[:,None]*Y)+Z.T@(mass[:,None]*Z)
        cent=-np.column_stack([Z@(v*v),Y@(v*v)])
        bias=Y.T@(mass*cent[:,0])-Z.T@(mass*cent[:,1])
        rel=D@q;vel=D@v
        p=pressure(1-2.5*r,rel[2])
        lost=gain*d*r-2.5*r*ab-(p-initial)*air
        z=mass@(P[:,0]-points[:,:,0].sum(axis=1))/total
        zd=mass@Y@v/total
        feedback=-rel*[1400,950,550]-vel*[180,130,95]
        feedback[2]+=lost-b
        torque=-g0+D.T@feedback-(mass@Y/total)*(2400*z+700*zd)
        acc=np.linalg.solve(M,torque+9.81*(mass@Z)-bias)
        if not out:
            return np.r_[v,acc,(target-r)/.045,(850*rel[2]+100*vel[2]-b)/.06]
        udot=o.Vector(3,0.)
        for i,j in enumerate(joints):
            c=j.updCoordinate()
            c.setValue(state,-rel[i],False);c.setSpeedValue(state,-vel[i])
            udot.set(i,-(D@acc)[i])
        native.realizeVelocity(state)
        tau=ids.solve(state,udot).to_numpy().copy()
        assert max(abs(-D.T@tau-torque))<1e-5,(tau,torque)
        accs=cent+np.column_stack([Y@acc,-Z@acc])
        def xyz(u):return np.array([0,u[1],u[0]])
        dyn=[(kg,A*[0,1,1]+xyz(pos),xyz(ac)) for kg,pos,ac in zip(mass,P,accs)]
        legs=np.array(row['joints'])
        legs[:,0,1:]=dyn[3][1][1:]
        legs[:,1,1:]=dyn[1][1][1:]
        r2=dict(row,joints=legs,pitch=a+q[2],hip=dict(zip('xyz',dyn[3][1])),bar=dict(zip('xyz',dyn[4][1])))
        ground=mass@accs+[0,total*9.81]
        assert abs(ground[0])<.5*ground[1]
        leg=trial(r2,1,data,1,dyn,np.array([np.zeros(3),*[xyz(v) for v in accs[:3]]]))
        assert leg is not None,(t,q,ground)
        return dict(sec=t,q=q.tolist(),angles=np.degrees(rel).tolist(),pitch=np.degrees(a+q[2]),
            bar=(dyn[4][1][2]-row['bar']['z'])*1000,pressure=p,back=back*(1-r+(b+(mass@Y)[2]/total*(2400*z+700*zd))/(gain*d)),
            F=ground[1],com=z*1000,acceleration=accs[4:].tolist(),**leg)
    for loss in [0,.1,.2]:
        def run(step):
            sol=solve_ivp(rhs,[0,4.0],np.zeros(8),rtol=1e-9,atol=1e-11,max_step=step,dense_output=True)
            assert sol.success
            return sol.sol(np.arange(201)*.02).T
        ys=run(.004)
        assert np.max(abs(ys[:,:3]-run(.002)[:,:3]))<np.radians(.001)
        if not loss:assert abs(ys).max()<1e-9
        result=[rhs(i*.02,y,True) for i,y in enumerate(ys)] if loss else [dict(zero,sec=i*.02) for zero in [rhs(0,ys[0],True)] for i in range(201)]
        print(row['rack'],loss,np.degrees(abs(ys[:,:3]@D.T).max(axis=0)),[(k,round(min(r[k] for r in result),4),round(max(r[k] for r in result),4)) for k in ['bar','com','z','pitch']],ys[-1,:3],file=sys.stderr)
        print(json.dumps(dict(rack=row['rack'],loss=loss,rows=result)),flush=True)
data=json.load(sys.stdin)
for row in data['rows']:
    if (len(sys.argv)<4 or sys.argv[3]==row["rack"]) and not row["ds"] and not row['db']:experiment(row,data)
