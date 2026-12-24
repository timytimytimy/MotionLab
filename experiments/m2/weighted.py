"""One-sided force weighting for the same three paths. Report error in N m per path, not net moment."""
import sys,json,numpy as np,collections
from operator import itemgetter
ids=[n for b in json.load(open('src/biomechanics/human/leg/physiology.json'))['blocks'] for n in b['names']]
key=itemgetter('id','key','name','i')
m=collections.defaultdict(list)
force={key(r):r['forces'][:40] for r in map(json.loads,open(sys.argv[1])) if 'q' in r}
for x,a,b,d in zip(*(map(json.loads,open(f)) for f in sys.argv[2:]),strict=True):
    assert key(x)==key(a)==key(b)
    v=force.pop(key(x))
    for k,j in [('glmax1',1),('recfem',-1),('vaslat',-1)]:
        raw=a['native'][k][j]
        err=x['values'][k][j]*.001
        ref=d if j==1 else b['native'][k][j] if raw>0 else raw
        F=v[ids.index(k)]
        m[k].append((abs(err)*F,abs(err+raw-ref)*F,F))
assert not force
for k,vs in m.items():
    p=np.asarray(vs)
    print(k,'raw N m / branch+FD N m / muscle N, p95 & max',np.percentile(p,[95,100],axis=0).round(5).tolist())
