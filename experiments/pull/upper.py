"""Direct OpenSim shoulder paths and independent SciPy static reference."""
from atlas import Shoulder, spine, unit, np, sys, json
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
def reference(d,pressure=12,lever=1,limit=None):
    pitch=d['pitch'];hand=d['load']*9.81/2
    H,B=np.array(d['hip']),np.array(d['bar'])
    S,E,W=np.array(d['arm'])
    G=B-[d['p']['grip']/200,0,0]
    # World to thorax (anterior, superior, right).
    R=Rotation.from_rotvec([-pitch,0,0]).as_matrix()[[2,1,0]]
    R[2]*=-1
    down=R@np.array([0,-1,0])
    u=unit(R@(E-S))
    f,a=np.degrees([np.arctan2(u[0],-u[1]),np.arcsin(u[2])])
    data=np.array(model.sample(f,a))
    J=data[:12].reshape(2,6)
    F=hand+3.705*9.81
    mom=np.cross(R@(G-S),down)*(hand+.45*3.705*9.81)
    elbow=np.cross(R@(W-E),u)
    tau=np.cross(R@(G-E),down)@unit(-elbow)*(hand+.45*1.65*9.81)
    demand=np.r_[-J@np.r_[F*down,mom],-mom,-tau,F*(u@down)]
    A=np.zeros((36,7));A[:33]=data[12:].reshape(-1,7)
    A[33:,5]=[.028,.047,-.021]
    C=np.r_[model.cap,900,450,1400]
    M=A.T*C
    eq=lambda x:(M@x-demand)[:6]/100
    lower=lambda x:(M@x-demand)[6]/1000
    res=minimize(lambda x:x@x,np.zeros(36),jac=lambda x:2*x,bounds=[(0,limit)]*36,
        constraints=[dict(type='eq',fun=eq,jac=lambda x:M[:6]/100),dict(type='ineq',fun=lower,jac=lambda x:M[6]/1000)],
        method='SLSQP',options={'ftol':1e-11})
    assert res.success,res.message
    sin=np.sin(pitch)
    l5=H[2]+.105*sin
    net=9.81*(d['load']*(B[2]-l5)+26.8266*.215*sin+7.41*(.55*.504*sin+.45*(B[2]-H[2])-.105*sin))
    cap,r=np.array([np.interp(np.degrees(pitch)*.45,np.arange(11)*5,row) for row in sp.T]).reshape(6,2).T
    r[[0,1,5]]*=lever
    force=cap*(.05+.2*pressure*2*np.pi*.1*.3303*1000/4800)
    idx=[0,1,5]
    force[idx]=0
    force[idx]=cap[idx]*(net/2-pressure*np.pi*5*.04251-r@force)/(r[idx]@cap[idx])
    # Wrist in world axes (right, superior, forward). Solve two directions
    # independently of the shoulder optimizer, with no finger force proxy.
    wrist=np.cross(G-W,[0,-hand,0])
    caps=np.array([550,650,750,500])
    arms=np.array([[14,15,-12,-13],[11,-14,13,-12]])*.001*caps
    w=minimize(lambda x:x@x,np.zeros(4),jac=lambda x:2*x,bounds=[(0,limit)]*4,
        constraints=[dict(type='eq',fun=lambda x:arms@x-[wrist[0],-wrist[2]],jac=lambda x:arms)],
        method='SLSQP',options={'ftol':1e-11})
    assert w.success
    return dict(raw=list(C*res.x),wrist=list(w.x*caps),core=list(force),net=net,hand=hand,flex=f,abd=a)
model=Shoulder(sys.argv[1]);sp=np.array(spine())
if __name__=='__main__':
 out=[]
 for d in json.load(sys.stdin):
     result=reference(d)
     if d['t']==.04 and d['key']=='standard':
         print(d['id'],result['net'],result['core'],[reference(d,lever=x)['core'][0] for x in [.9,1.1]],file=sys.stderr)
     out.append(dict(**d,ref=result))
 json.dump(out,sys.stdout)
