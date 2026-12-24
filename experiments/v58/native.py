"""Independent native ungridded path and constrained static replay, SI."""
import json,sys
sys.path.insert(0,"experiments/column")
from sample import sample,np
from scipy.optimize import minimize
from functools import lru_cache
sample=lru_cache(None)(sample)
def state(row):
    p=row['p']
    _,_,B,_=sample(np.degrees(row['pitch']-p)+row['L'],row['T'])
    delta=-np.diff(B[:,3:],axis=0,append=np.zeros((1,3)))
    x,y=(delta[:,1:]/delta[:,:1]).T
    c,s=np.cos(p),np.sin(p)
    return np.c_[row['hip']+x*c+y*s,row['hy']+y*c-x*s],delta[:,0]

def case(row):
    kg=row['kg']
    P=row['P']
    p,L,T=row['p'],row['L'],row['T']
    groups,C,B,W=sample(np.degrees(row['pitch']-p)+L,T)
    c,s=np.cos(p),np.sin(p)
    x=B[:,0]*c+B[:,1]*s
    H=B[:,2]+p
    j=np.arange(17)
    y=B[:,1]*c-B[:,0]*s
    sx=(row['arm']-.45*row['bar'])/.55
    sy=(row['ay']-.45*row['by'])/.55
    u=x[5:]-sx
    K=np.exp(-.5*((y[5:]-sy)/.105)**2)
    X=np.array([np.ones(12),u])
    b0=np.array([kg+7.41,kg*(row['bar']-sx)+7.41*(row['arm']-sx)])*9.81
    z=np.linalg.solve((X*K)@X.T+np.diag([0,.085**2*K.sum()]),b0)
    acc=lambda v:np.cumsum(v[::-1])[::-1]
    R=np.r_[np.zeros(5),K*(X.T@z)]
    F=acc(R)
    M=9.81*(B[:,4]*c+B[:,5]*s-B[:,3]*x)+acc(R*x+np.r_[np.zeros(5),K*.085**2*z[1]])-x*F
    down=B[:,3]*9.81+F
    back=np.zeros(17)
    if row['mode']:
        pos,mass=state(row)
        adj=lambda i:state(rows[row['id'],row['mode'],min(100,max(0,row['i']+i))])[0]
        ax,ay=((adj(2)-2*pos+adj(-2))*mass[:,None]/.08**2).T
        back=acc(ax)
        down+=acc(ay)
        M+=acc(pos[:,0]*ay-pos[:,1]*ax)-(x+row['hip'])*acc(ay)+(y+row['hy'])*back
    air=P*10*np.pi*np.clip(1-j/9,0,1)
    f=np.where(j<5,L/40,T/30)
    k=np.where(j<5,1-.05*j,.55*(17-j)/12)
    soft=k*(24*np.maximum(0,(f-.25)/.75)**3/.035+13*f**2/.065+20*f**2/.05)
    passive=k*(24*np.maximum(0,(f-.25)/.75)**3+33*f**2+8*f)
    A=W[:,:,0].T
    anterior=W[:,:,1]*np.cos(B[:,2])-W[:,:,2]*np.sin(B[:,2])
    superior=W[:,:,1]*np.sin(B[:,2])+W[:,:,2]*np.cos(B[:,2])
    D=M-air*.04251-passive
    g=np.array(groups)
    wall=row.get("wall",P*10*np.pi*6.606/4800)
    floor=C*wall*.2*((g>=2)&(g<=4))
    for a,d in zip(A[:5],D[:5]):
        use=np.isin(g,[0,5]) & (a>0)
        floor[use]=np.maximum(floor[use],C[use]*(.25+.35*wall)*max(0,d)/(a[use]@C[use]))
    E=A*C
    b=D-A@floor
    n=len(C)
    from scipy.optimize import linprog
    fit=linprog(np.r_[np.zeros(n),1],np.c_[np.eye(n),-np.ones(n)],-floor/C,np.c_[E,b*0],b)
    peak=fit.fun/2.5

    U=2.5*(row["cap"] if peak<=row["cap"] else peak*1.002+.00001)
    r=minimize(lambda u:C@(u*u)/1000,np.zeros(n),jac=lambda u:2*C*u/1000,
         method='SLSQP',bounds=[(0,U-x) for x in floor/C],
         constraints=dict(type='eq',fun=lambda u:(E@u-b)/100,jac=lambda u:E/100),
         options={'ftol':1e-10,'maxiter':400})

    F=floor+C*r.x
    assert np.max(abs(A@F-D))<1e-6
    comp=down*np.cos(H)+back*np.sin(H)-superior.T@F+soft-air
    shear=down*np.sin(H)-back*np.cos(H)+anterior.T@F

    assert r.success and fit.success
    return [peak,comp[1],M[1],max(abs(M-row['M'])),max(abs(comp-row['C'])),max(abs(shear-row['S'])),abs(peak-row['min']),abs(comp[1]-row['web']),max(abs(A@F-D))]

rows={(r['id'],r['mode'],r['i']):r for r in map(json.loads,open(sys.argv[2]))}
assert len(rows)==808
for key,row in rows.items():
    result=case(row)
    assert max(np.array(result[3:])/[.2,10,5,.002,10,1e-6])<1, (key,result)
    print(*key,*result,flush=True)
