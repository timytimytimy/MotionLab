"""Rejoin all named frames; check that admissibility is not a display-only change."""
import numpy as np,sys,json,collections,itertools
from operator import itemgetter
key=itemgetter('id','key','name','i')
counts=collections.Counter()
original={key(r):r for r in map(json.loads,open(sys.argv[1]))}
timing={}
peak=0
for r in map(json.loads,open(sys.argv[2])):
    old=original.pop(key(r))
    i=r['i']
    assert [b['pos'] for b in old['parts']]==[b['pos'] for b in r['parts']]
    assert r['validity']=='experimental' and r['unmet']<=.1 and not r['limited'],key(r)
    counts[r['id'],r.get('redistributed')]+=1
    plan=r.get('timing')
    if plan:timing[key(r)[:3]]=plan
    assert abs(r['seconds']-i/60*(4 if 'q' in r else 3)*(plan or {}).get('factor',1))<1e-8
    for c in r.get('grips',[]):
        if not c['id'].startswith('hand-'):continue
        F,M=map(np.array,[c['forceN'],c['coupleNm']])
        if 'patches' in c:
            edges=c['patches']
            assert np.linalg.norm(F-sum(np.array(p['forceN']) for p in edges))<1e-6
            axial=M-sum(np.cross(np.subtract(p['point'],c['point']),p['forceN']) for p in edges)
            assert np.linalg.norm(axial)<=550*.0145+1e-5
            assert np.linalg.norm(np.cross(axial,np.subtract(edges[0]['point'],edges[1]['point'])))<1e-6
            assert sum(np.linalg.norm(p['forceN']) for p in edges)<=550+1e-5
        peak=max(peak,np.linalg.norm(F))
assert peak<550.00001 and not original
print('contact allocations',counts,'peak resultant',peak)
for k,p in timing.items():print(k,p)
