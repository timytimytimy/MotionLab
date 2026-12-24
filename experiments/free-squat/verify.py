"""Check recovery against the fixed-hip Python control before porting."""
import sys,json,numpy as np
fixed={(d['rack'],d['loss']):d['rows'] for d in map(json.loads,open(sys.argv[1]))}
free={(d['rack'],d['loss']):d['rows'] for d in map(json.loads,sys.stdin)}
assert set(free)==set(fixed) and len(free)==6
for k,rows in free.items():
    peak=max(rows,key=lambda r:r['bar'])
    delta=np.abs([r['angles'] for r in rows]).max(axis=0)
    assert len(rows)==201 and all(r['peak']<1 and r['F']>0 and len(r['sums'])==19 for r in rows)
    assert abs(rows[-1]['bar'])<.1 and np.max(np.abs(rows[-1]['angles']))<.01
    if k[1]:
        assert delta.min()>.05 and 0<peak['bar']<max(r['bar'] for r in fixed[k])
    else:
        assert delta.max()<1e-8
    print(k,'peak',peak['sec'],peak['bar'],'max joint excursions',delta,'peak activation',max(r['peak'] for r in rows))
