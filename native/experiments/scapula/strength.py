"""Re-solve uniform voluntary strength scenarios, holding passive tension fixed.

Run with the same verified --rmr-root as supplement.py. The 33 active-force
columns scale linearly; the bias, GH constraint and external load do not.
A feasible optimum from a looser bound is also optimal for tighter bounds
that it satisfies. Store that solution once, with the corresponding range.
"""
import argparse, json, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from supplement import (HERE, SWEEPS, SHIFTS, LEVELS, upstream, fit, new_model,
                        prepare, geometry, conic, replay, osIM)

MASSES=(100,40,16,32,60,80,120)
LEGACY=(1.,1.5,2.,2.5,3.)
# At 100 kg, 1x working strength is 2.5 times the original active ceiling.
STRENGTHS=(1.,1.5)+tuple(i/4 for i in range(8,21))

def stronger(frame,scale):
    a,b,r,c=frame.system
    a,r=a.copy(),r.copy()
    a[:,:33]*=scale
    r[:,:33]*=scale
    clone=SimpleNamespace(**vars(frame))
    clone.system=(a,b,r,c)
    clone.active=frame.active*scale
    clone.params=SimpleNamespace(**vars(frame.params))
    clone.params._forceActive=clone.active
    return clone

def solve(frame,level,arms,external):
    test=SimpleNamespace(**vars(frame))
    test.limit=frame.limit+(LEVELS[level] or 0)
    cone=level!=0
    need=conic(test,cone=cone,demand=True)
    entries=[]
    for scale in reversed(STRENGTHS if frame.force==100*9.81/2 else LEGACY):
        if need>scale:break
        if entries and entries[-1][1]<=scale:continue
        variant=stronger(test,scale)
        try:
            x=conic(variant,cone=cone)
        except RuntimeError:
            if not cone:
                raise
            # Re-express both sides of the same homogeneous GH cone in
            # different units. Keep the residual threshold and replay the
            # solution in the original units below.
            effect,target,reaction,bias=variant.system
            for factor in (10.,.1):
                scaled=SimpleNamespace(**vars(variant))
                scaled.system=(effect,target,reaction*factor,bias*factor)
                try:
                    x=conic(scaled,cone=True)
                    break
                except RuntimeError:
                    if factor==.1:
                        raise
        met=replay(variant,x,cone=cone)
        active=x[:33]*variant.active
        residual=np.linalg.norm((active+frame.passive)@arms+external)
        if residual>=1e-4 or met['reserve_Nm']>1e-8:raise ValueError(met)
        peak=max(x[:33])*scale
        entries.append([scale,float(peak),float(met['elbow_Nm']),*active.tolist()])
    return float(need),entries

def compute(job):
    root,folder,key,v,shift=job
    rmr,_=upstream(root)
    osIM.Logger.setLevelString('error')
    frames=json.loads(subprocess.check_output(['node',str(HERE/'render_frames.mjs'),key,str(v)]))
    for f in frames:f['elevation_shift']=shift
    poses=list(fit(new_model(root),frames,skip_unreachable=True,adapt_reach=True))
    for kg in MASSES:
        target=folder/f'{key}.{v}.{shift}.{kg}.json'
        if target.exists():continue
        rows=[]
        for f in prepare(new_model(root),rmr,poses,kg):
            gh,limb,arms,_=geometry(f)
            external=limb+np.cross(f.pose.bar-gh,[-f.force,0,0])
            for i in (range(len(LEVELS)) if key=='core' else [2]):
                need,solutions=solve(f,i,arms,external)
                rows.append([key,v,shift,kg,i,f.pose.phase,f.pose.retract,
                    f.pose.audit['lower_mm'],need,solutions])
        target.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
        print(target.name,len(rows),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rmr-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cases=[('core',0,s) for s in SHIFTS]+[(k,v,-5) for k,vs in SWEEPS.items() for v in vs]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks=[pool.submit(compute,(a.rmr_root.resolve(),a.out,*c)) for c in cases]
        for task in tasks:task.result()
