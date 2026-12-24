"""Independent native virtual work reference, using the original geometry."""
from reference import *
cases={}; cache={}
with open(sys.argv[3],'w') as f:
 for r in map(json.loads,open(sys.argv[2])):
    if 'q' not in r:continue
    k=r['key']
    if k not in cases:cases[k]=make(r['scale'])
    m,s,c=case=cases[k]
    q=r['q']
    idx=(k,*np.round(q[:2],7))
    if idx not in cache:
        def length(d):
            pose(case,[q[0]+d,q[1],0,0])
            return m.getMuscles().get('glmax1_r').getLength(s)
        cache[idx]=(length(-.01)-length(.01))/math.radians(.02)
    print(cache[idx],file=f)
