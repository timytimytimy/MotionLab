"""Unseen test. Print raw results first. Never substitute corrected values in the raw gate."""
import sys,json,numpy as np
rows=lambda p:map(json.loads,open(p))
raw=[];trio=[];branch=[]
for r,n,a,d in zip(*map(rows,sys.argv[1:]),strict=True):
    assert (r['key'],r['i'])==(a['key'],a['i'])==(n['key'],n['i'])
    raw.extend(abs(v) for y in r['values'].values() for v in y[1:])
    for k,j in [('glmax1',1),('recfem',-1),('vaslat',-1)]:
        e=r['values'][k][j]
        ref=n['native'][k][j]
        corrected=d if j==1 else a['native'][k][j] if ref>0 else ref
        if j==-1:assert ref+e*.001<0
        trio.append(abs(e))
        branch.append(abs(e+(ref-corrected)*1000))
for name,v in [('all raw',raw),('trio raw',trio),('branch+FD',branch)]:
    print(name,len(v),np.percentile(v,[95,100]))
assert len(raw)==17760 and np.percentile(raw,95)<1 and np.percentile(branch,95)<1
