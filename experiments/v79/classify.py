"""Static counterfactual on frozen observed moments, same passive forces and pressure floor."""
import sys,json,numpy as np,collections
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
def matrix(a):
    rows=a['model'];axes=[k for k,*_ in rows]
    R=np.zeros((len(rows),len(a['caps'])))
    for i,(_,_,_,terms) in enumerate(rows):
        for j,r in terms:R[i,j]=r
    lo=np.array(a['passive'])+a['floor']
    span=np.array(a['caps'])-a['floor']
    b=np.array([v[1] for v in rows])-R@lo
    return axes,R*span,b
def feasible(M,b,tol=.1):
    if (b>M.clip(min=0).sum(axis=1)+tol).any() or (b<M.clip(max=0).sum(axis=1)-tol).any():return False
    A=M[:,np.any(M!=0,axis=0)]
    r=linprog(np.zeros(A.shape[1]),csr_matrix(np.vstack((A,-A))),np.r_[b+tol,tol-b],bounds=(0,1),method='highs')
    assert r.status in (0,2),r.message
    return r.success
def classify(x):
    a=x['audit'];axes,M,b=matrix(a)
    out=np.maximum(b-M.clip(min=0).sum(axis=1),M.clip(max=0).sum(axis=1)-b)
    single=[axes[j] for j in np.flatnonzero(out>.1)]
    assert set(single)==set(p['axis'] for p in x['bounds'])
    trunk=np.array(['/' in k or k=='abdominalWall' for k in axes])
    spinal=not feasible(M[trunk],b[trunk])
    limb=not feasible(M[~trunk],b[~trunk])
    cause='both' if spinal and limb else 'spine' if spinal else 'limb' if limb else 'cross' if not feasible(M,b) else 'dynamic'
    if 'diagnosis' in x:
        d=x['diagnosis']
        assert set(d['outside'])==set(single)
        assert d['cause']==cause,(d,cause,x['id'],x['i'])
        if cause=='dynamic':
            r=a['range']
            _,D,y=matrix(dict(a,passive=r['min'],caps=r['span']))
            assert feasible(D,y)==d['dynamicPossible'],d
    return dict(cause=cause,single=single,peak=x['worst'],gap=x['unmet'])
if __name__=='__main__':
    c=collections.defaultdict(collections.Counter)
    for x in map(json.loads,open(sys.argv[1])):
        if x['unmet']<=.1:continue
        info=classify(x)
        single=info['single'];k=info['cause']
        l=any('.hip' in v for v in single);s=any('/' in v for v in single)
        for key in ('total',x['id'],x['key']):
            c[key].update([k,'single' if single else 'combined','hip_spine' if l and s else 'only_hip' if l else 'only_spine' if s else 'neither'])
        print(json.dumps([x['id'],x['key'],x['name'],x['i'],info]))
    for k,v in c.items():print(k,dict(v),file=sys.stderr)
