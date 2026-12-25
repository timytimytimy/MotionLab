"""Independent native ungridded path and constrained static replay, SI."""
import json,sys
from sample import sample,np
from scipy.optimize import minimize
def case(row):
    p,L,T=row['pelvis'],row['L'],row['T']
    groups,C,B,W=sample(np.degrees(row['pitch']-p)+L,T)
    c,s=np.cos(p),np.sin(p)
    x=B[:,0]*c+B[:,1]*s
    H=B[:,2]+p
    j=np.arange(17)
    tap=np.clip((16-j)/9,0,1)
    M=9.81*(B[:,4]*c+B[:,5]*s-B[:,3]*x+tap*(100*row['bar']+7.41*row['arm']-107.41*x))
    weight=(B[:,3]+107.41*tap)*9.81
    air=120*np.pi*np.clip(1-j/9,0,1)
    f=np.where(j<5,L/40,T/30)
    k=np.where(j<5,1-.05*j,.55*(17-j)/12)
    soft=k*(24*np.maximum(0,(f-.25)/.75)**3/.035+13*f**2/.065+20*f**2/.05)
    passive=k*(24*np.maximum(0,(f-.25)/.75)**3+33*f**2+8*f)
    A=W[:,:,0].T
    anterior=W[:,:,1]*np.cos(B[:,2])-W[:,:,2]*np.sin(B[:,2])
    superior=W[:,:,1]*np.sin(B[:,2])+W[:,:,2]*np.cos(B[:,2])
    D=M-air*.04251-passive
    g=np.array(groups)
    wall=120*np.pi*6.606/4800
    floor=C*wall*.2*((g>=2)&(g<=4))
    for a,d in zip(A[:5],D[:5]):
        use=np.isin(g,[0,5]) & (a>0)
        floor[use]=np.maximum(floor[use],C[use]*(.25+.35*wall)*max(0,d)/(a[use]@C[use]))
    E=A*C
    b=D-A@floor
    n=len(C)
    from scipy.optimize import linprog
    fit=linprog(np.r_[np.zeros(n),1],np.c_[np.eye(n),-np.ones(n)],-floor/C,np.c_[E,b*0],b)
    print(fit.fun,file=sys.stderr)
    r=minimize(lambda u:C@(u*u)/1000,np.zeros(n),jac=lambda u:2*C*u/1000,
         method='SLSQP',bounds=[(0,2.5-x) for x in floor/C],
         constraints=dict(type='eq',fun=lambda u:(E@u-b)/100,jac=lambda u:E/100),
         options={'ftol':1e-10,'maxiter':400})
    if not r.success:raise ValueError(r.message)
    F=floor+C*r.x
    assert np.max(abs(A@F-D))<1e-6
    comp=weight*np.cos(H)-superior.T@F+soft-air
    shear=weight*np.sin(H)+anterior.T@F
    print(row['id'],L,T,round(comp[1]),round(shear[1]),round(max(F/C)/2.5,3),file=sys.stderr)
    return dict(force=F.tolist(),comp=comp.tolist(),shear=shear.tolist(),moments=M.tolist())
rows=json.load(open('experiments/sections/v54.json'))
json.dump([case(row) for row in rows],sys.stdout)
