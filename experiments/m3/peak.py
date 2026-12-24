"""One-pose ablations. Supply the record printed by peak.mjs. Never adjust force to make a task feasible."""
from transfer import *
from native import atlas
from scipy.optimize import minimize,linprog
p=json.load(open(sys.argv[2]))
q=p['q'];case=make(p['scale'])
pt,r,_=sample(case,q)
model,state,axes=case
names=[n for b in atlas['blocks'] for n in b['names']]
muscles=[osim.Millard2012EquilibriumMuscle.safeDownCast(model.getMuscles().get(k+'_r')) for k in names]
tgt=np.array(p['target'])
quad=[names.index(k) for k in keys]
arm=np.array([[m.computeMomentArm(state,a) for m in muscles] for a in axes])
F,L,T,O,A,minimum=np.array([[m.getMaxIsometricForce(),m.getLength(state),m.getTendonSlackLength(),m.getOptimalFiberLength(),m.getPennationAngleAtOptimalFiberLength(),m.getMinimumFiberLength()/m.getOptimalFiberLength()] for m in muscles]).T
volume=F*O
def capacity(a,elastic):
    y=np.zeros_like(F)
    for i,m in enumerate(muscles):
        def unit(e):
            x=max(0,(L[i]-T[i]*(1+e))/O[i])
            h=math.sin(A[i]);z=max(minimum[i],math.hypot(x,h))
            return math.sqrt(1-(h/z)**2)*(a*m.getActiveForceLengthCurve().calcValue(z)+m.getFiberForceLengthCurve().calcValue(z))
        lo=0;hi=.5
        if elastic:
            for j in range(45):
                mid=(lo+hi)/2
                if unit(mid)>m.getTendonForceLengthCurve().calcValue(1+mid):lo=mid
                else:hi=mid
        y[i]=F[i]*unit(lo)
    return y
def run(scale,elastic,weighted,ratio):
    passive=capacity(0,elastic)*scale
    cap=capacity(1,elastic)*scale-passive
    if not elastic:cap/=1+.04*T*np.cos(A)**2/O
    R=arm.copy()
    if ratio:R[2,quad]=pt*ratio
    w=volume/volume.mean() if weighted else np.ones(40)
    E=R*cap
    opt=minimize(lambda x:w@x**2,np.zeros(40),jac=lambda x:2*w*x,bounds=[(0,1)]*40,
      constraints=dict(type='eq',fun=lambda x:E@x+R@passive-tgt,jac=lambda x:E),method='SLSQP',options={'ftol':1e-10,'maxiter':600})
    if not opt.success:
        lp=linprog(np.zeros(40),A_eq=E,b_eq=tgt-R@passive,bounds=(0,1))
        if lp.status!=2:raise RuntimeError(opt.message)
        return "infeasible (LP)"
    f=passive+cap*opt.x
    return np.round([*f[quad],R[2,quad]@f[quad],max(opt.x)],3)
print('RF VI VL VM in N, quad Nm, utilization')
for v in [(2.5,False,False,0),(2.5,True,False,0),(2.5,True,True,0),(2.5,True,True,.70),(1,True,True,0),(p['kg']/75.337/p['scale']['h'],True,True,0),(p['kg']/75.337/p['scale']['h'],True,True,.70)]:
    print(v,run(*v))
