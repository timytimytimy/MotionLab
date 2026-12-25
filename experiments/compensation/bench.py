"""Native OpenSim replay of the locked and first-ranked bench candidates."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('experiments/scapula').resolve()))
from check_effort import analyze,Direct
s=Direct(Path(sys.argv[1]).resolve())
rows=json.load(sys.stdin)
assert len(rows)==6
for row in rows:
    ids=dict(major=[17,18,19],front=[11],long=[30])[row['mode']]
    r=analyze(s,row['req'],0,.5,.6,ids)
    values=[r[k] for k in ['major_N','front_N','long_N','elbow_Nm','gh_N']]
    err=max(abs(a-b) for a,b in zip(values,row['values'][3:]))
    print(row['mode'],row['values'][:2],err)
    assert err<.05
