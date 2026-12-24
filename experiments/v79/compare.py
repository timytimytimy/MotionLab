"""Frame-locked V78/V79 comparison including regressions. Use -O only at your own risk."""
import numpy as np,sys,json,collections
from itertools import zip_longest
def key(x):return tuple(x[k] for k in ['id','key','name','i'])
def read(path):return map(json.loads,open(path))
mom={tuple(x[:4]):x[6] for x in read(sys.argv[3])}
stats=collections.defaultdict(collections.Counter)
seen=set();delta=[];peak={};bad=[];wall=[];shift=[]
for a,b in zip_longest(read(sys.argv[1]),read(sys.argv[2])):
    k=key(a)
    assert k==key(b) and k not in seen
    seen.add(k)
    for field in ['seconds','timing','kg','scale','q','angle','parts','points','pitch']:
        assert a.get(field)==b.get(field),(k,field)
    old=a['unmet']>.1;new=b['unmet']>.1
    assert np.isfinite(b['forces']).all()
    if old:assert k in mom
    if not old and new:bad.append([k,b['worst'],b['unmet'],b['diagnosis']])
    if 'wall' in b:
        w=b['wall'];wall.append(abs(w['target']-w['actual']-w['error']))
        assert abs(w['error'])<=b['unmet']+1e-6
        if k in mom:
            d=np.array(b['discs'])[:,0]-np.array(a['discs'])[:,0]
            vals=max(abs(d[5:]-mom[k]))
            if abs(a['plate']-b['plate'])<1e-6 and abs(d[0])<1e-6:delta.append((float(vals),k))
            elif vals>1e-5:shift.append((float(vals),k))
    for block in (k[0],'all'):
        c=stats[block];c.update(dict(n=1,old=old,new=new,recovered=old and not new,added=new and not old,
            higher=b['unmet']>a['unmet']+.1,contactsChanged=a.get('contacts')!=b.get('contacts'),
            partial=b['validity']=='partial',invalid=b['validity']=='invalid'))
        if new:
            c.update([b['diagnosis']['cause']])
            if b['diagnosis']['cause']=='dynamic':c.update(['dynamicFeasible='+str(b['diagnosis']['dynamicPossible'])])
        peak[block]=np.maximum(peak.get(block,[0,0]),[a['unmet'],b['unmet']])
    if k[1:3]==('base','standard') and k[3] in [8,30] and 'wall' in b:
        print(k,a['unmet'],b['unmet'],b.get('diagnosis'),b['wall'])
for block,c in stats.items():print(block,dict(c),'peak',peak[block])
print('added',len(bad),sorted(bad,key=lambda x:-x[2])[:5])
print('wall',max(wall),'transfer',len(delta),sorted(delta,reverse=True)[:4],'redistributed',len(shift),sorted(shift,reverse=True)[:2])
assert len(seen)==6222 and stats['all']['old']==2043
assert max(wall)<1e-6 and max(delta)[0]<1e-5 and len(delta)>4000
