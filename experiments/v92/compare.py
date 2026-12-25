"""Numerical gates only. Never select any model with gap counts or fit a multiplier."""
from collections import Counter,defaultdict
from disc import section,ref
from pathlib import Path
import numpy as np,sys,json
def rows(p):
    with open(p) as f:
        yield from map(json.loads,f)
def key(r):return r['id'],r['key'],r['name'],r['i']
base,current,native,browser=sys.argv[1:]
checks=json.loads(Path(browser).read_text().splitlines()[-1])
assert len(checks)==6
for j,N,M,p,cop in checks:
    sec=section(j,N,M)
    assert abs(p-sec['nucleus'])<.001 and abs(cop-sec['cop'])<.01
roll=defaultdict(Counter)
peak=Counter()
obs=iter(rows(native))
for a,b in zip(rows(base),rows(current),strict=True):
    detail=b.pop('v92',None)
    assert a==b,key(a)
    k=key(a)
    c=roll[k[0]]
    c['frames']+=1
    c['gap']+=a['unmet']>.1
    if 'discs' not in a:
        assert detail is None
        continue
    for s,leg in enumerate(detail['ham']):
        p=leg['passiveNm']
        assert abs(leg['netNm']-leg['otherNm']-leg['residualNm']-p-leg['activeNm'])<1e-6
        for muscle in leg['rows']:
            F,P,*_=a['fiberCheck'][s][muscle['id']]
            assert abs(P-muscle['passiveN'])<1e-7
            assert abs(F-P-muscle['activeN'])<1e-7
            assert abs(P*muscle['armMM']/1000-muscle['passiveNm'])<1e-6
    centres=detail['centres']
    ds=a['discs']
    for d,entry in zip(ds,centres,strict=True):
        if d[5]<=0:
            assert entry is None
            continue
        assert abs(1000*d[6]/d[5]-entry['netMM'])<1e-8
        if entry['mixed']:c['mixedSections']+=1
        else:assert abs(entry['pressureMM']-entry['netMM'])<1e-8
    if k[0] not in ref['lift']['hipExtensionNm']:continue
    *idx,paths=next(obs)
    assert tuple(idx)==k
    leg=detail['ham'][0]
    c['outsideLength']+=leg['outsideLengthSpan']
    c['outsidePassive']+=leg['outsidePassiveSpan']
    sign=all(v and abs(v['pressureMM'])>=.005 for v in centres[:2])
    c['opposing']+=sign and centres[0]['pressureMM']*centres[1]['pressureMM']<0
    c['offset']+=abs(ds[0][4])>1e-4
    for (length,arm),r in zip(paths,leg['rows'],strict=True):
        assert np.isfinite([length,arm,r['armMM'],r['lengthMM']]).all()
        peak['lengthMM']=max(peak['lengthMM'],abs(length*1000-r['lengthMM']))
        peak['armMM']=max(peak['armMM'],abs(arm*1000-r['armMM']))
        c['paths']+=1
    for i in [0,1]:
        d=ds[i]
        sec=section(i,d[5],d[6],a['scale']['torso'])
        peak['CoPdiffMM']=max(peak['CoPdiffMM'],abs(sec['cop']-centres[i]['pressureMM']))
        peak['CoPmm']=max(peak['CoPmm'],abs(sec['cop']))
        peak['nucleusMPa']=max(peak['nucleusMPa'],sec['nucleus'])
    if k[1:3]==('base','standard') and k[3] in [0,3,4,5,8,14,15,30]:
        print(*k,'net activeHam passiveHam other L5 L4 N e5 e4',
              *np.round([leg['netNm'],leg['activeNm'],leg['passiveNm'],leg['otherNm'],ds[0][0],ds[1][0],ds[0][5],centres[0]['pressureMM'],centres[1]['pressureMM']],3))
assert next(obs,None) is None
print(dict(roll))
print(peak)
assert sum(c['frames'] for c in roll.values())==6222
assert sum(c['paths'] for c in roll.values())==7686
assert peak['lengthMM']<.3 and peak['armMM']<.5 and peak['CoPdiffMM']<.01
