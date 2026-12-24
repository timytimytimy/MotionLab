"""Check individual muscle recruitment conditional on the same poses and demands."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pull'))
import reference as legs
sys.argv[1]=sys.argv[2]
import upper
def relative(x,y):
    return np.sum(np.abs(np.subtract(x,y)))/np.sum(np.abs(y))
errors=[]
for row in json.load(sys.stdin):
    leg=legs.solve(np.array(row['q']),np.array(row['demand']))
    arm=upper.reference(row)['raw']
    errors.append([relative(row['leg'],leg),relative(row['raw'],arm)])
print(len(errors),'poses, L1 leg / arm, mean',np.mean(errors,axis=0),'worst',np.max(errors,axis=0))
assert len(errors)==40 and np.max(errors)<.05
