"""Independent audit of the 100 kg core grid and the reuse rule.

Rebuild all 50 columns in OpenSim using changed active capacities rather than
rescaling the original columns. Verify re-used solutions as well as fresh ones.
"""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from strength import (upstream,osIM,HERE,new_model,fit,prepare,geometry,
                      conic,replay,STRENGTHS)

def audit(root,folder):
    api,_=upstream(root)
    osIM.Logger.setLevelString("error")
    cases={(0,.51),(0,.82),(0,1),(10,.51),(10,.82),(5,.82)}
    rows=json.loads((folder/'core.0.-5.100.json').read_text())
    grid={(r[6],r[5]):r for r in rows if r[4]==2}
    frames=json.loads(subprocess.check_output(['node',str(HERE/'render_frames.mjs'),'core','0']))
    poses=list(fit(new_model(root),[dict(f,elevation_shift=-5) for f in frames
      if (f['retract'],f['phase']) in cases],adapt_reach=True))
    assert len(poses)==len(cases)
    count=blocked=0
    worst=0.
    for s in STRENGTHS:
        for f in prepare(new_model(root),api,poses,100):
            r,t=f.pose.retract,f.pose.phase
            record=grid[r,t]
            f.active=f.params._forceActive=f.active*s
            f.system=f.api.constructAccelerationConstraint_GH(f.params,np.zeros(17),50,17)
            need=conic(f,demand=True)
            assert abs(need*s-record[-2])<1e-4
            if need>1:
                blocked+=1
                assert s<record[-2]
                continue
            x=conic(f)
            met=replay(f,x)
            expected=[v for v in record[-1] if v[0]>=s][-1]
            active=f.active*x[:33]
            error=max(abs(active-expected[3:]))
            worst=max(worst,error)
            assert error<.1 and abs(met['elbow_Nm']-expected[2])<.01,(r,t,s,error)
            count+=1
            if r==0 and t==.82:
                print('factor',s,'min',need*s,'minor',active[23],'peak',max(x[:33]))
    print(count,'feasible',blocked,'capacity limited, worst bundle discrepancy N',worst)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    audit(args.root.resolve(),args.folder)
