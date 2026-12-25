"""Generate native angle and activation sweep before any runtime comparisons."""
from transfer import *
from native import atlas
from scipy.optimize import brentq
import itertools
names=[n for b in atlas['blocks'] for n in b['names']]
def muscle(m,k):
    return osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r'))
case=make(dict(thigh=1,hip=1,shin=1,h=1))
t=muscle(case[0],'vaslat').getTendonForceLengthCurve()
x=np.linspace(0,.15,1501)
y=[t.calcValue(1+e) for e in x]
for k in names:
    c=muscle(case[0],k).getTendonForceLengthCurve()
    assert max(abs(c.calcValue(1+e)-y[j]) for j,e in enumerate(x) if j%50==0)<1e-6
json.dump([round(v,10) for v in y],open(sys.argv[3],'w'),separators=(',',':'))
def solve(u,L,a):
    T=u.getTendonSlackLength()
    opt=u.getOptimalFiberLength()
    h=math.sin(u.getPennationAngleAtOptimalFiberLength())
    def residual(e):
        along=max(0,(L-T*(1+e))/opt)
        z=max(u.getMinimumFiberLength()/opt,math.hypot(along,h))
        cs=math.sqrt(max(0,1-(h/z)**2))
        A=u.getActiveForceLengthCurve().calcValue(z)
        P=u.getFiberForceLengthCurve().calcValue(z)
        return cs*(a*A+P)-t.calcValue(1+e)
    e=0. if residual(0)<1e-10 else brentq(residual,0,2)
    return [t.calcValue(1+e),e]
rows=[r for r in map(json.loads,open(sys.argv[2])) if 'q' in r]
cases={};data=[];cache={}
with open(sys.argv[4],'w') as f:
 for r in rows:
    key=r['key']
    if key not in cases:cases[key]=make(r['scale'])
    cs=cases[key];q=r['q']
    tag=key,round(q[2],7)
    if tag not in cache:
        pt,R,m=sample(cs,q)
        cache[tag]=[pt.tolist(),R.tolist()]
    print(json.dumps(cache[tag]),file=f)
    if len(data)<144 and len(data)%3==['base','long','stress'].index(key) and r['i']%10==0:
        pose(cs,q)
        j=len(data)
        k=names[(j*7)%40]
        u=muscle(cs[0],k);L=u.getLength(cs[1]);a=[0,.03,.3,.7,1][(j//8+j)%5]
        data.append([k,L,u.getTendonSlackLength(),u.getOptimalFiberLength(),a,*solve(u,L,a)])
# Add a controlled sweep on every fibre at lengths independent of trajectory sampling.
for k in names:
    u=muscle(case[0],k)
    T=u.getTendonSlackLength();o=u.getOptimalFiberLength()
    for a,z in itertools.product([0,.05,.35,.85,1],[.6,1.,1.4,1.65]):
        L=T+z*o
        data.append([k,L,T,o,a,*solve(u,L,a)])
json.dump(data,open(sys.argv[5],'w'),separators=(',',':'))
print('unique knees',len(cache),'frames',len(rows),'tissue tests',len(data))
