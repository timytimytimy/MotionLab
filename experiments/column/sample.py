"""OpenSim 4.6. Local sagittal section mechanics, SI. Run from repo root."""
from pathlib import Path
import json,hashlib,sys
import opensim as o
import numpy as np
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='b7c708228e8e9bc8d6e3ebae3d8a6d84ce058b503bebd3fc097486ac035394ac'
o.Logger.setLevelString('error')
model=o.Model(str(src.resolve()))
state=model.initSystem()
cuts=list(range(1,18))
frames=[model.getJointSet().get(i+2).getChildFrame() for i in cuts]
hip=model.getJointSet().get('hip_r').getChildFrame()
def pos(frame):
    return frame.getPositionInGround(state).to_numpy().copy()[:2]
def level(name):
    if name in ('pelvis','sacrum'):return 0
    if name=='Abdomen':return 0  # Abdjnt is a separate branch rooted at sacrum
    if name.startswith('lumbar'):return 6-int(name[6:])
    if name.startswith('thoracic'):return 18-int(name[8:])
    if name.startswith('rib'):return 18-int(name[3:].split('_')[0])
    if name=='head_neck':return 18
    raise ValueError(name)
def group(n):
    for i,p in enumerate([('IL_','LTpT_','LTpL_'),'QL_','rect_abd','IO','E0_',('MF_','multifidus_'),('ExtIC','IntIC'),('splen_','scalenus_','long_col_','deepmult-','supmult-')]):
        if n.startswith(p):return i
muscles=[(a,group(a.getName())) for a in model.getMuscles() if group(a.getName()) is not None]
bodies=[b for b in model.getBodySet() if b.getName().startswith(('lumbar','thoracic','head_neck'))]
def sample(L,T):
    for i in range(17):
        model.getCoordinateSet().get(9+3*i).setValue(state,-np.radians(L/5 if i<5 else T/12),False)
    model.getCoordinateSet().get('Abs_FE').setValue(state,-np.radians(.6*L),False)
    model.realizePosition(state)
    center=pos(hip)
    origins=[pos(f) for f in frames]
    # Positive local x = anterior, positive local y = superior.
    angle=[-f.getTransformInGround(state).R().convertRotationToBodyFixedXYZ().get(2) for f in frames]
    frame=[]
    total=sum(b.getMass() for b in bodies)
    for j,cut in enumerate(cuts):
        com=np.zeros(2);mass=0
        for b in bodies:
            if level(b.getName())<cut:continue
            kg=b.getMass()*26.8266/total
            com+=kg*(b.findStationLocationInGround(state,b.getMassCenter()).to_numpy()[:2]-center)
            mass+=kg
        frame.append([*(origins[j]-center),angle[j],mass,*com])
    # Pool only fascicles with the same group and crossing set. Shared
    # activation preserves the summed force and torque at every crossing.
    pools={}
    for muscle,g in muscles:
        path=muscle.getGeometryPath().getCurrentPath(state)
        points=[]
        for i in range(path.getSize()):
            p=path.get(i)
            points.append((level(p.getParentFrame().findBaseFrame().getName()),p.getLocationInGround(state).to_numpy().copy()))
        row=np.zeros((17,3));mask=0
        for (k,a),(l,b) in zip(points,points[1:]):
            if k>l:k,l,a,b=l,k,b,a
            for j,h in enumerate(cuts):
                if not k<h<=l:continue
                mask|=1<<j
                u=(a-b)/np.linalg.norm(a-b)
                x,y=b[:2]-origins[j]
                row[j]+=[x*u[1]-y*u[0],*u[:2]]
        if mask:
            cap=muscle.getMaxIsometricForce()
            pools.setdefault((g,mask),np.zeros(52))[:] += cap*np.r_[1,row.flatten()]
    keys=sorted(pools)
    return [k[0] for k in keys],np.array([pools[k][0] for k in keys]),np.array(frame),np.array([pools[k][1:]/pools[k][0] for k in keys]).reshape(-1,17,3)
if __name__=='__main__':
    data=[]
    for L in range(-4,37,4):
        for T in range(0,19,6):
            g,c,f,w=sample(L,T)
            if data:assert g==groups and np.allclose(c,caps)
            groups,caps=g,c
            data.append(np.round(np.r_[f.flatten(),w.flatten()],9).tolist())
    print(groups,caps.round(),len(data))
    Path('src/biomechanics/human/column.json').write_text(json.dumps(dict(groups=g,caps=c.tolist(),data=data),separators=(',',':'))+'\n')
