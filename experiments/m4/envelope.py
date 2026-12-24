"""Minimum peak activation under prescribed quasistatic moments, no reserve."""
import numpy as np,json,sys
from scipy.optimize import linprog
def envelope(block,axes):
    R=np.array(block['arms']).T[axes]
    f=np.array(block.get('passive',block.get('floor',np.zeros(R.shape[1]))))
    A=R*(np.array(block['caps'])-(f if 'floor' in block else 0))
    b=np.array(block['target'])[axes]-R@f
    n=A.shape[1]
    lp=linprog(np.r_[np.zeros(n),1.],np.c_[np.eye(n),-np.ones(n)],np.zeros(n),np.c_[A,np.zeros(len(b))],b)
    if not lp.success:return None
    return round(lp.fun,3)
if __name__=='__main__':
 for r in map(json.loads,open(sys.argv[1])):
    if r['i'] not in (0,8,19,30):continue
    s=r['block'];l=r['leg']
    print(r['id'],r['i'],[envelope(s,slice(i)) for i in [1,5,11,17]],'hip',[envelope(l,slice(i)) for i in [1,2,4]],'targets',np.round(l['target']),np.round(np.array(s['target'])[::4]))
