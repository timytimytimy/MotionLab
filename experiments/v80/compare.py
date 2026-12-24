"""Frame correspondence, observed regression counts and independent free-body contributions."""
import numpy as np,sys,json,collections
sys.path.insert(0,'experiments/v79')
from shoulder import geometry
from classify import matrix,feasible
from itertools import groupby
def rows(d):return map(json.loads,open(d))
def key(x):return x['id'],x['key'],x['name']
def trace(d):return groupby(rows(d),key)
stats=collections.defaultdict(collections.Counter);peak=np.zeros(4);reasons=collections.Counter()
for (k,old),(q,new) in zip(trace(sys.argv[1]),trace(sys.argv[2]),strict=True):
 assert k==q
 old=list(old);new=list(new)
 assert len(old)==len(new)==61
 for i,(a,b) in enumerate(zip(old,new,strict=True)):
    assert all(a.get(f)==b.get(f) for f in ('seconds','i','kg','scale','q','angle','parts','points','pitch'))
    x=a['unmet']>.1;y=b['unmet']>.1
    assert np.isfinite(b['forces']).all()
    diff=np.max(abs(np.array(a['forces'])-b['forces']))
    for block in (k[0],'all'):
        stats[block].update(dict(total=1,old=x,new=y,recovered=x and not y,added=y and not x,changed=int(diff>.01),invalid=b['validity']=='invalid',extended=b.get('q',[0])[0]>120))
    if y and b['diagnosis']['cause'] in ('both','spine'):
        r=b['diagnosis']['regions'];axes,M,h=matrix(b['audit'])
        def ok(idx):return feasible(M[-18:][idx],h[-18:][idx])
        lumbar=ok([0,1,2,3,4,-1]);thorax=ok(list(range(5,18)));caudal=ok([0,1,-1])
        assert r==dict(lumbar=lumbar,thorax=thorax,caudal=caudal),(k,i,r,lumbar,thorax,caudal)
        reasons['both' if not lumbar and not thorax else 'thorax' if not thorax else 'lumbar' if not lumbar else 'coupled']+=1
        reasons['caudal']+=int(not caudal)
    if 'transfer' not in b:continue
    report=b['transfer']
    origins=geometry(b)
    arm=b['parts'][-1]['pos'][2]-origins[0,0]
    wt=arm*b['parts'][-1]['m']*9.81
    support=-b['plate']*arm
    torque=0
    for contact in b['grips']:
        p=contact['point']
        torque+=np.cross(np.array([0,*origins[0,::-1]])-p,contact['forceN'])[0]-contact.get('coupleNm',[0])[0]
    peak=np.maximum(peak,abs(np.array([arm-report['arm'],wt-report['weight'],support-report['support'],torque-wt-support-report['inertia']])))
    assert abs(sum(report[t] for t in ['weight','inertia','support','trunk'])-b['discs'][0][0])<1e-6
    for j,d in enumerate(report['changes']):
        assert abs(b['discs'][j][0]-b['discs'][j+1][0]-d['transport']-d['local'])<1e-6
    if y and not x:print('new gap',k,i,b['unmet'])
for k,c in stats.items():print(k,dict(c))
print('regions',reasons,'maximum arm, weight, support and dynamic errors',peak)
assert stats['all']['total']==6222 and stats['all']['old']==1164 and max(peak)<1e-4
