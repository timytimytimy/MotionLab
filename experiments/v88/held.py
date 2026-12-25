"""Recompute the original held-out points in the modified native model."""
from brim import make,released,pose,json,atlas
result=[]
for r in json.load(open('experiments/d12/heldout.json')):
 case=released(make(dict(zip(['thigh','hip','shin','h'],r['scales']))))
 m,s,c=case
 tests=[]
 for q in json.load(open('experiments/d12/reference.json'))['poses']:
  pose(case,q)
  rows={}
  for block in atlas['blocks']:
   for name in set(block['names'])&{'iliacus','psoas'}:
    u=m.getMuscles().get(name+'_r')
    rows[name]=[u.getLength(s),*[u.computeMomentArm(s,c[j]) for j in block['indices']]]
  tests.append(rows)
 result.append(tests)
print('export default '+json.dumps(result,sort_keys=True))
