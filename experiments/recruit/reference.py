"""Independent ungridded OpenSim paths and constrained static balance in SciPy."""
import json,sys,math
from pathlib import Path
from sample import sample,np
from scipy.optimize import minimize,linprog

def minimum(A,b,z):
    # Minimum common capacity multiplier. z is the pre-activation.
    n=len(z)
    fit=linprog(np.r_[np.zeros(n),1],np.c_[np.eye(n),-np.ones(n)],-z,np.c_[A,b*0],b)
    assert fit.success
    return fit.fun
sys.path.insert(0,'experiments/pull')
sys.argv[1]=sys.argv[2]
import reference as legs
def lower(row,com):
    # Symmetric lift-off with both hands supporting the entire bar.
    H,K,A=np.array(row['legs'][0]);toe=row['toe']
    foot=A+.06*np.array([np.sin(toe),0,np.cos(toe)])
    parts=[(1.5666,foot),(3.7075,.55*K+.45*A),(.0862,K),(9.3014,.6*H+.4*K)]
    kg=100+11.777+26.8266+7.41+2*sum(m for m,_ in parts)
    z=((kg-2*sum(m for m,_ in parts))*H[2]+100*row['bar']+7.41*row['arm']+com+2*sum(m*p[2] for m,p in parts))/kg
    span=A[0]+z*np.tan(toe)
    F=kg*9.81/2
    shear=sum(J[1]*(span-J[0])*F for J in [H,K])/sum(J[1]**2*(1+.85**2) for J in [H,K])
    def moment(J,n):
        return np.cross(np.array([span,0,z])-J,[-np.clip(shear,0,.5*F),F,0])+sum(np.cross(P-J,[0,-9.81*m,0]) for m,P in parts[:n])
    h,k,a=moment(H,4),moment(K,3),moment(A,1)
    u=K-H;axis=np.cross(u,A-K);axis/=np.linalg.norm(axis)
    t=np.arctan2(u[2],-u[1])
    tau=np.array([h[0],h[2]*np.cos(t)+h[1]*np.sin(t),-k@axis,a@[np.cos(toe),0,-np.sin(toe)]])
    q=np.array(row['q']);q[0]=min(120.,np.degrees(t+row['pelvis']))
    y,peak,_=legs.solve(q,tau,1.)
    arms=np.array([m.computeMomentArm(legs.state,legs.coords[0]) for m in legs.muscles])
    passive=np.array([m.getMaxIsometricForce()*m.getCosPennationAngle(legs.state)*m.getPassiveForceMultiplier(legs.state) for m in legs.muscles])
    C=np.array([2.5*m.getMaxIsometricForce()*m.getCosPennationAngle(legs.state)*m.getActiveForceLengthMultiplier(legs.state)*m.getForceVelocityMultiplier(legs.state) for m in legs.muscles])
    H=np.array([[m.computeMomentArm(legs.state,c) for m in legs.muscles] for c in legs.coords])
    gain=minimum(H*C,tau-H@passive,C*0)
    assert abs(arms@(y+passive)-tau[0])<1e-5
    assert abs(np.degrees(legs.coords[0].getValue(legs.state))-q[0])<.001
    return sum(y[:3]),tau.tolist(),y.tolist(),(-arms*y).tolist(),(-arms*passive).tolist(),peak,gain
def run(row, passive_scale=1., exponent=2, brace=.5):
    L,T,p=row['L'],row['T'],row['pelvis']
    groups,C,B,W=sample(np.degrees(row['pitch']-p)+L,T)
    cs,sn=np.cos(p),np.sin(p)
    x=B[:,0]*cs+B[:,1]*sn
    angle=p+B[:,2]
    kg=B[:,3]+107.41
    first=B[:,4]*cs+B[:,5]*sn
    M=9.81*(first+100*row['bar']+7.41*row['arm']-kg*x)
    passive=np.array([65,60,38,25])*np.array([L/40,L/40,(L/40+T/30)/2,T/30])**2.4
    passive*=passive_scale
    air=120*np.pi*np.array([1,.85,.45,0])
    wall=120*np.pi*6.606/4800
    force0=C*wall*np.choose(groups,[0.,0.,.2,.2,.2,.2])
    D=M-passive-air*.04251
    A=W[:,:,0].T
    # Co-recruit posterior paths across loaded lumbar cuts. The EMG
    # evidence supports concurrent activity, not a measured gain.
    posterior=np.isin(groups,[0,5])
    for a,d in zip(A[:2],D[:2]):
        cross=posterior & (a>0)
        relative=brace*max(0,d)/(a[cross]@C[cross])
        force0[cross]=np.maximum(force0[cross],C[cross]*relative)
    mat=A*C
    # Explicit unknowns are additional activation and the two components
    # of each reaction. Eliminate reactions for the browser only.
    ante=W[:,:,1]*np.cos(B[:,2])-W[:,:,2]*np.sin(B[:,2])
    up=W[:,:,1]*np.sin(B[:,2])+W[:,:,2]*np.cos(B[:,2])
    bias=kg*9.81*np.cos(angle)+passive/.045-air
    shear=kg*9.81*np.sin(angle)
    I=np.eye(4)*1000;Z=I*0
    E=np.block([[mat,Z,Z],[up.T*C,I,Z],[ante.T*C,Z,-I]])
    b=np.r_[D-A@force0,bias-up.T@force0,-shear-ante.T@force0]
    n=len(C)
    weights=C/1000
    result=minimize(lambda a:np.sum(weights*a[:n]**exponent),np.zeros(n+8),jac=lambda a:np.r_[weights*exponent*a[:n]**(exponent-1),np.zeros(8)],
      method='SLSQP',bounds=[(0,2.5-x) for x in force0/C]+[(None,None)]*8,
      constraints=dict(type='eq',fun=lambda a:(E@a-b)/100,jac=lambda a:E/100),options={'ftol':1e-11,'maxiter':300})
    assert result.success and np.max(abs(E@result.x-b))<1e-6,result.message
    forces=result.x[:n]*C+force0
    core=np.bincount(groups,weights=forces)/2
    glute,tau,y,hipAct,hipPass,legPeak,legMin=lower(row,first[0])
    new=[result.x[-7]*1000,result.x[-3]*1000,core[0],glute]
    # Independent world-frame balance. Rotate pelvis-frame muscle vectors
    # directly to ground, then project the applied upper-body load.
    local=forces@W.reshape(n,-1)
    world=local.reshape(4,3)[:,1:]@np.array([[cs,-sn],[sn,cs]])
    world[:,1]-=kg*9.81
    axis=np.stack((np.sin(angle),np.cos(angle)),axis=1)
    front=np.stack((np.cos(angle),-np.sin(angle)),axis=1)
    world+=axis*(air-passive/.045)[:,None]
    assert np.allclose(-np.sum(world*axis,axis=1),result.x[n:n+4]*1000,atol=1e-6,rtol=0)
    assert np.allclose(np.sum(world*front,axis=1),result.x[-4:]*1000,atol=1e-6,rtol=0)
    print('ratios',np.round([max((forces/C)[np.array(groups)==i]) for i in range(6)],2), 'arm',np.round(np.bincount(groups,weights=A[1]*forces),1),file=sys.stderr)
    print(row['id'],L,T,'V56',np.round(new),'peak',round(max(forces/C)/2.5,2),'moments',M.round(),file=sys.stderr)
    return dict(legMin=legMin,backMin=minimum(mat,b[:4],force0/C),hipAct=hipAct,hipPass=hipPass,legPeak=legPeak,groups=groups,
      momentsByGroup=[np.bincount(groups,weights=a*forces).tolist() for a in A],
      shearByGroup=[np.bincount(groups,weights=a*forces).tolist() for a in ante.T],
      passive=passive.tolist(),air=(air*.04251).tolist(),externalShear=shear.tolist(),new=new,core=core.tolist(),moments=M.tolist(),forces=forces.tolist(),tau=tau,leg=y,loads=(result.x[-8:]*1000).tolist())
if __name__=='__main__':
    rows=json.loads(Path('experiments/sections/v54.json').read_text())
    out=[run(r) for r in rows]
    for case in [dict(exponent=3)]:
        print(case,file=sys.stderr)
        for i,row in enumerate(rows):out[i]['cube']=run(row,**case)
    # Freeze scale from neutral conventional alone. 80% of benchmark
    # is an engineering convention, not an observed subject MVC.
    print(out[0]["backMin"],out[0]["legMin"],file=sys.stderr)
    assert math.ceil(out[0]['backMin']/.8*2)/2==2.5
    assert math.ceil(out[0]['legMin']*2.5/.8*2)/2==2.5
    for r in out:
        assert r['legPeak']<=1.000001
        for z in (r,r['cube']):
            assert z['momentsByGroup'][1][5]>0 and z['momentsByGroup'][1][0]>0
            assert z['new'][0]>0 and z['new'][1]>0
    for i in [0,3,4,7]:
        for f in [.25,.75]:
            out[i][str(f)]=run(rows[i],brace=f)['new']
    json.dump(out,sys.stdout)
