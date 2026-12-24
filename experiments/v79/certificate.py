"""Find a separating hyperplane for each failed static trunk block.
If y.b > sum(max(y.M,0)) + .1 ||y||_1 then no recruitment can meet
all demands even with independent tolerance on every cut."""
from classify import matrix
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from collections import Counter
import json,numpy as np,sys
def certificate(M,b):
    A=M[:,np.any(M!=0,axis=0)]
    U=np.c_[np.vstack([A,-A]),-np.ones(2*len(b))]
    lp=linprog(np.r_[np.zeros(A.shape[1]),1],csr_matrix(U),np.r_[b,-b],bounds=[(0,1)]*A.shape[1]+[(0,None)],method='highs')
    assert lp.success
    y,z=np.split(lp.ineqlin.marginals,2)
    v=y-z
    gap=v@b-np.maximum(v@A,0).sum()
    assert abs(gap-lp.fun)<1e-5 and abs(np.linalg.norm(v,1)-1)<1e-5 and gap>.1
    return v,gap
c=Counter();bands=Counter()
for x in map(json.loads,open(sys.argv[1])):
    if x.get('diagnosis',{}).get('cause') not in ('spine','both'):continue
    axes,M,b=matrix(x['audit'])
    mask=np.array(['/' in v or v=='abdominalWall' for v in axes])
    v,gap=certificate(M[mask],b[mask])
    names=np.array(axes)[mask];key=names[np.argmax(abs(v))]
    c[str(key)]+=1
    bands[x['id'],'combination' if np.sum(abs(v)>1e-6)>1 else 'single']+=1
    if x['name']=='standard' and x['key']=='base' and x['i']==8:print(x['id'],gap,[(str(k),round(float(a),4)) for k,a in zip(names,v) if abs(a)>.01])
print(c,bands)
