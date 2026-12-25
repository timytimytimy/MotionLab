"""Recompute held-out force predictions from synchronized optical trial data."""
import sys,glob,numpy as np,mujoco as mj
sys.path.insert(0,'experiments/v59')
from ground import read,reference
from pathlib import Path
for folder in sys.argv[1:]:
 files=sorted(glob.glob(folder+'/*squat*.c3d'))
 assert len(files)>=3
 for i,file in enumerate(files):
    m,x,obs=read(file,5)
    if i==0:
        bw=obs[:,2].mean()
        continue
    masses=m*bw/(9.81*m.sum())
    engine=reference(masses,x)[100:-100]
    bodies=''.join(f'<body><freejoint/><inertial mass="{v}" pos="0 0 0" diaginertia=".01 .01 .01"/></body>' for v in masses)
    model=mj.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')
    data=mj.MjData(model);out=np.zeros(model.nv);pred=[]
    for p,a in zip(x[101:-101],np.diff(x,n=2,axis=0)[100:-100]*250**2,strict=True):
        data.qpos.reshape(-1,7)[:,:3]=p
        mj.mj_forward(model,data)
        data.qacc.reshape(-1,6)[:,:3]=a
        mj.mj_rne(model,data,1,out)
        pred.append(out.reshape(-1,6)[:,:3].sum(0))
    assert np.max(abs(engine-pred))<1e-5
    err=engine-obs[101:-101]
    print(Path(file).name,len(err),'xyz RMSE N',np.round(np.sqrt((err**2).mean(0)),3),'peak delta',round(engine[:,2].max()-obs[101:-101,2].max(),2),flush=True)
