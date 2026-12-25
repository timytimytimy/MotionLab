"""Existing D12 held-out poses. Only replace paths that changed in this revision."""
from pilot import make,released,atlas,length,json,np
result=[]
for r in json.load(open('experiments/d12/heldout.json')):
 scale=dict(zip(['thigh','hip','shin','h'],r['scales']))
 case=released(make(scale))
 tests=[]
 for q in json.load(open('experiments/d12/reference.json'))['poses']:
  rows={}
  for block in atlas['blocks']:
   for name in sorted(set(block['names'])&{'semimem','semiten','bflh'}):
    u=case[0].getMuscles().get(name+'_r')
    radius=(.0438+(.0025 if name=='semimem' else .007))*scale['hip']
    def read(q):return length(case,u,q,radius)
    def arm(j):
     h=np.eye(4)[j]*.001
     return (read(q-h)-read(q+h))/np.radians(.002)
    rows[name]=[read(q),*[arm(j) for j in block['indices']]]
  tests.append(rows)
 result.append(tests)
print('export default '+json.dumps(result,sort_keys=True))
