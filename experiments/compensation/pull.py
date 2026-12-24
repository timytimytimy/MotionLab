"""Recompute the top three accepted pull solutions per nonempty trial."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('experiments/pull').resolve()))
import reference as leg
sys.argv[1]=sys.argv[2]
import upper
import numpy as np
rows=json.load(sys.stdin)
assert len(rows)==9
for row in rows:
    a=upper.reference(row,pressure=row['pressure'],limit=1)
    g=dict(row,hip=dict(zip('xyz',row['hip'])),bar=dict(zip('xyz',row['bar'])))
    a['y']=leg.simulate(g,restriction=.6 if row['mode']=='quad' else 1)[1]['y']
    errors=[np.sum(abs(np.array(a[k])-row[k]))/sum(a[k]) for k in ('core','raw','wrist','y')]
    print(row['id'],row['mode'],max(errors))
    assert max(errors)<.05
