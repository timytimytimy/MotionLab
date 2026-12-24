"""From repo root: python experiments/scapula/check_effort.py /path/to/rmr-solver-py tests/fixtures/effort.csv"""
import sys, csv
from pathlib import Path
sys.path[:0]=[str(Path('experiments/scapula').resolve()),str(Path('src').resolve())]
from bench_direct import Direct,fit,prepare_pose,geometry,stronger,replay,osIM,np
from bench_clips import Paths
from simulation.recruitment import ReactionCone,solve_equilibrium

def analyze(s,req,lat,share,capacity,indices=slice(17,20)):
    t=req["target"]
    ref={0.51:np.array(req['neutralBottom']), t['phase']:np.array(req['neutral'])}
    p=next(fit(s.rig,[t],state=s.state,neutral=ref,adapt_reach=True,try_root=False))
    s.index+=1
    for v,c in zip(p.bar,s.points):c.setValue(float(v))
    F=np.array([-981*share,0.,-490.5*lat])
    osIM.Constant.safeDownCast(s.load.updForceFunctions().get(2)).setValue(float(F[2]))
    osIM.Constant.safeDownCast(s.load.updForceFunctions().get(0)).setValue(float(F[0]))
    f=prepare_pose(s.model,s.rmr,s.engine,s.index,p,-F[0])
    gh,limb,arms,fd=geometry(f)
    scales=np.full(33,2.5)
    scales[indices]*=capacity
    variant=stronger(f,scales)
    effect,target,reaction,bias=variant.system
    A,b,_=f.api.reduceAccelerationConstraint(effect,target,list(range(len(target))),prune=True)
    weights=np.r_[np.ones(33),np.zeros(8)]
    x=solve_equilibrium(A[:,:41],b,33,weights=weights,limits=[ReactionCone(reaction[:,:41],bias,f.axis,f.limit)])
    active=x[:33]*variant.active
    m=replay(variant,np.pad(x,(0,9)))
    err=np.linalg.norm((active+f.passive)@arms+limb+np.cross(p.bar-gh,F))
    assert err<1e-4 and m['reserve_Nm']<=1e-8
    return dict(major_N=sum(active[17:20]),minor_N=active[23],long_N=active[30],front_N=active[11],elbow_Nm=m['elbow_Nm'],gh_N=m['gh_N'],residual_Nm=err,majorArmError_mm=1000*np.max(abs(arms[17:20,1]-fd[17:20])),minorArmNorm_mm=1000*np.linalg.norm(arms[23]),majorTorque_Nm=np.linalg.norm(active[17:20]@arms[17:20]),majorActivationMean=np.mean(x[17:20]),offset_mm=p.audit['lower_mm'])
if __name__=='__main__':
 s=Direct(Path(sys.argv[1]).resolve());paths=Paths()
 rows=[]
 try:
  for key in ['optimal','neutralScapula','wide']:
   for i in [120,180,197,228,240]:
    req=paths.get(preset=key,frame=i)['current']
    for lat,share,capacity in [(0,.5,1),(.1,.5,1),(-.1,.5,1),(0,.55,1),(0,.45,1),(0,.5,.8),(.1,.55,.8)]:
     try:
      r=analyze(s,req,lat,share,capacity)
      rows.append(dict(case=key,frame=i,lateral=lat,share=share,capacity=capacity,**r))
     except (ValueError,RuntimeError,StopIteration) as e:
      print('Excluded',key,i,lat,share,capacity,str(e)[:100])
   print(key,len(rows),flush=True)
 finally:paths.close()
 assert len(rows)==105
 with Path(sys.argv[2]).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
