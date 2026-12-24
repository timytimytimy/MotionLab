"""Cross-check coverage. Keep the scientific uncertainties separate from numerical errors."""
from pathlib import Path
import numpy as np,json,re,sys
def records(file):
    return [json.loads(v) for v in open(file)]
hip,ground,wrench,classes=sys.argv[1:]
h=records(hip)
ids=lambda r: [tuple(t[:4]) for t in r]
assert ids(h)==ids(records(classes)) and len(set(ids(h)))==1164
w=records(wrench)
assert len(w)==len(set(ids(w)))==5664
x=np.asarray([r[4:] for r in h])
assert x.shape==(1164,4) and np.isfinite(x).all()
web,native=(x[:,1]-x[:,i]>.1 for i in [2,3])
print('isolated extension capacity difference Nm, p50 p95 max',np.quantile(abs(x[:,2]-x[:,3]),[.5,.95,1]))
print('web outside, native outside, disagree',web.sum(),native.sum(),(web!=native).sum())
for row,disagree in zip(h,web!=native):
 if disagree:print('sensitive',row)
lines=Path(ground).read_text().strip().splitlines()
assert len(lines)==4 and len({l.split()[0] for l in lines})==4
assert sum(int(l.split()[1]) for l in lines)==11435
for line in lines:
 err=np.fromstring(re.search(r'\[(.*?)\]',line).group(1),sep=' ')
 assert len(err)==3 and np.isfinite(err).all()
 print('held out',line)
print('Coverage checked. Review the external direction tests separately.')
