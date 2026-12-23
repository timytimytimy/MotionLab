"""Compute elbow actuator moments and reach-adjusted top poses using the same solver."""
from run import upstream, osIM, HERE
from render_grid import SWEEPS, SHIFTS, MASSES, LEVELS, new_model, prepare, geometry, conic, replay
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from pathlib import Path
from ik import fit
import numpy as np
import argparse,json,subprocess

def compute(job):
    root, folder, key, value, shift = job
    target=folder/f'{key}.{value}.{shift}.json'
    if target.exists():return
    rmr,_=upstream(root)
    osIM.Logger.setLevelString("error")
    frames=json.loads(subprocess.check_output(["node",str(HERE/"render_frames.mjs"),key,str(value)]))
    for f in frames:f["elevation_shift"]=shift
    poses=list(fit(new_model(root),frames,skip_unreachable=True,adapt_reach=True))
    entries=[]
    for kg in MASSES:
        for f in prepare(new_model(root),rmr,poses,kg):
            gh, limb, arms, _=geometry(f)
            external=limb+np.cross(f.pose.bar-gh,[-f.force,0,0])
            for i,d in enumerate(LEVELS):
                test=SimpleNamespace(**vars(f))
                test.limit=f.limit+(d or 0)
                cone=d is not None
                if conic(test,cone=cone,demand=True)>1:continue
                x=conic(test,cone=cone)
                met=replay(test,x,cone=cone)
                active=x[:33]*f.active
                residual=np.linalg.norm((active+f.passive)@arms+external)
                if not residual<1e-4 or met['reserve_Nm']>1e-8:raise ValueError(met)
                entries.append([key,value,shift,kg,i,f.pose.phase,f.pose.retract,
                    f.pose.audit['lower_mm'],met['elbow_Nm'],*active.tolist()])
    target.write_text(json.dumps(entries,separators=(',',':')))
    print(target.name,len(entries),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rmr-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cases=[('core',0,s) for s in SHIFTS]+[(k,v,-5) for k,vs in SWEEPS.items() for v in vs]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(compute,[(a.rmr_root.resolve(),a.out,*c) for c in cases]))
