"""Reproduce the finite search independently from the JS solver."""
import json,sys
rows=list(map(json.loads,sys.stdin))
for rack in ('high','low'):
 for mode in ('core','quad'):
    candidates=[]
    for r in rows:
        if r['rack']!=rack:continue
        v=r[mode]
        back=v['drive']/(.5 if mode=='core' else 1)
        leg=v['leg']
        if not leg or back>1:continue
        cost=max(back,leg['peak'])**2+.08*(leg['effort']+back**2)+.10*(r['ds']/8)**2+.08*(r['db']/2)**2
        candidates.append((cost,r['shin'],r['balance'],v['back'],*leg['sums'][:2]))
    print(rack,mode,len(candidates),sorted(candidates)[:2])
