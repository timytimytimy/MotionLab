"""Re-evaluate the exact pose grid in the RLU model via OpenSim 4.6."""
from pathlib import Path
import json,sys,math
import numpy as np
sys.path.insert(0,'experiments/d13')
# hip imports the D12 model loader by name.
sys.path.insert(0,'experiments/d12')
from hip import human,pose,path,atlas
probes={v['probe']:v for v in map(json.loads,Path(sys.argv[2]).read_text().splitlines())}
for profile in ['base','long']:
    s=probes['scale-'+profile]
    case=human([s[k] for k in ['thigh','hip','shin','h']])
    def at(x):
        pose(case,[x,-19,109,15])
        return {name:path(case,name,[0]) for b in atlas['blocks'][:2] for name in b['names']}
    diff=[]
    for x in np.arange(91.25,144,2.5):
        lo,mid,hi=at(x-.01),at(x),at(x+.01)
        for k,r in mid.items():
            gradient=(lo[k][0]-hi[k][0])/math.radians(.02)
            diff.append(abs(r[1]-gradient)*1000)
            if k=='tfl' and x==probes['virtualWork-'+profile]['max']['x']:
                print(profile,x,k,'arm/negative gradient mm',r[1]*1000,gradient*1000,'active/passive N',r[-2:])
    print(profile,len(diff),'p95/max mm',sorted(diff)[int(.95*len(diff))],max(diff))
