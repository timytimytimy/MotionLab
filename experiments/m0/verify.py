"""Check consistency of the M0 evidence, not the physical acceptability of a model."""
import collections,json,sys
from pathlib import Path
base=Path(__file__).parent
rows=list(map(json.loads,Path(sys.argv[1] if len(sys.argv)>1 else base/'sweep.jsonl').read_text().splitlines()))
assert len({(r['id'],r['name'],r['key']) for r in rows})==len(rows)==102
assert all(r['n']==61 and 'exception' not in r for r in rows)
assert all(set(r['key'] for r in rows if (r['id'],r['name'])==pair)=={'base','long','stress'} for pair in {(r['id'],r['name']) for r in rows})
for r in rows:
    for k in ('balance','gap','above550'):
        assert r[k]==len(set(r['flags'].get(k,[])))
    domain=set()
    for k,v in r['flags'].items():
        assert all(1<=n<=61 for n in v)
        if k not in ('balance','gap','above550'):domain.update(v)
    assert r['domain']==len(domain)
groups=collections.defaultdict(collections.Counter)
for r in rows:
    for k in [r['id'],r['key'],'total']:
        groups[k].update({a:r[a] for a in ('n','balance','gap','domain','above550')})
for k,c in groups.items():print(k,*[c[a] for a in ('n','balance','gap','domain','above550')])
if len(sys.argv)>1:
    ref=list(map(json.loads,(base/'sweep.jsonl').read_text().splitlines()))
    changed=[(a['id'],a['key'],a['name']) for a,b in zip(rows,ref) if a['flags']!=b['flags']]
    print('Changed flags compared to M0 (inspect improvements and regressions):', changed)
ablations=list(map(json.loads,(base/'ablation.jsonl').read_text().splitlines()))
key=lambda r:(r['id'],r['key'],r['name'])
baseline={key(r):r for r in map(json.loads,(base/'sweep.jsonl').read_text().splitlines())}
assert {key(r) for r in ablations}=={k for k,r in baseline.items() if r['balance'] or r['gap']}
for a in ablations:
    b=baseline[key(a)]
    assert a['balance']==b['balance'] and a['gap']==b['gap']
    assert 0<=a['staticBalanced']<=b['balance']
    assert 0<=a['noHistoryFeasible']<=b['gap'] and 0<=a['doubleStrengthFeasible']<=b['gap']
print('Frozen M0 ablations',*[sum(r[k] for r in ablations) for k in ('staticBalanced','noHistoryFeasible','doubleStrengthFeasible')])
