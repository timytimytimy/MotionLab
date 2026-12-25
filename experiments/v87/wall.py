"""Prescribed IAP is work per unit strain, not a reserve torque.
Bound the pressure work exactly on the activation box, keeping all other rows."""
import sys,json,numpy as np,collections
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
c=collections.Counter()
for r in map(json.loads,open(sys.argv[1])):
 if not r.get('audit'):continue
 a=r['audit'];lo,span=map(np.asarray,(a['range']['min'],a['range']['span']))
 M=[];b=[]
 for axis,target,_,terms in a['model']:
    row=np.zeros(len(lo))
    for j,k in terms:row[j]+=k
    M.append(row*span);b.append(target-row@lo)
 assert axis=='abdominalWall'
 low,high=M[-1].clip(max=0).sum(),M[-1].clip(min=0).sum()
 gap=max(0,low-b[-1],b[-1]-high)
 c['wallOutside']+=int(gap>1e-6)
 if abs(r['wall']['error'])<=.1:continue
 c['originalMiss']+=1
 if gap>1e-6:continue
 A=np.array(M)[:-1];y=np.array(b[:-1])
 A=np.c_[np.vstack((A,-A)),-np.ones(2*len(y))]
 res=linprog(np.r_[np.zeros(len(lo)),1],csr_matrix(A),np.r_[y,-y],A_eq=np.array([np.r_[M[-1],0]]),b_eq=[b[-1]],bounds=[(0,1)]*len(lo)+[(0,None)],method='highs')
 assert res.success
 c['restoredWork']+=1
 c['residualTorque']+=int(res.fun>.1)
print(c)
