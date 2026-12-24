"""Re-solve E4 audit matrices in native Clarabel. Same inputs as WASM."""
import sys,json,clarabel
import numpy as np
from scipy import sparse
def qp(x):
    E=np.array(x['E']); n,m=E.shape
    w=np.array(x['weights'],float); g=np.array(x['gradient'])
    if x['reserve']:
        E=np.c_[E,.01*np.eye(n)]
        w=np.r_[w,np.full(n,2.)];g=np.r_[g,np.zeros(n)]
    I=np.eye(m,len(g))
    A=sparse.csc_matrix(np.vstack((E,I,-I)))
    b=np.r_[x['b'],np.ones(m),np.zeros(m)]
    settings=clarabel.DefaultSettings();settings.verbose=False
    sol=clarabel.DefaultSolver(sparse.diags(2*w,format='csc'),g,A,b,[clarabel.ZeroConeT(n),clarabel.NonnegativeConeT(2*m)],settings).solve()
    assert str(sol.status) in ('Solved','AlmostSolved')
    forces=np.array(x['fixed'])+np.clip(sol.x[:m],0,1)*x['capacity']
    return max(abs(forces-x['forces']))
rows=list(map(json.loads,open(sys.argv[1])))
assert len(rows)==80 and all(len(x['capacity'])==213 for x in rows)
errors=np.asarray([qp(x) for x in rows])
print('samples, mean and max per-frame peak delta (N)',len(rows),errors.mean(),errors.max())
assert errors.max()<.1
