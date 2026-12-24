"""GroundLink s001 C3D trials, right handed lab frame in m, Z up.
Usage: python ground.py /path/to/s001_20220513
"""
import sys,glob,ezc3d,numpy as np,opensim as osim
from scipy.signal import butter,sosfiltfilt
from scipy.spatial.transform import Rotation
from pathlib import Path

def read(file,cutoff):
    c=ezc3d.c3d(file,extract_forceplat_data=True)
    p=c['parameters']['POINT']
    assert p['RATE']['value'][0]==250 and c['parameters']['ANALOG']['RATE']['value'][0]==2000
    pts=c['data']['points'][:3].T/1000
    assert p['UNITS']['value'][0].strip()=='mm'
    labels=[s.replace('QTMMod_','') for s in p['LABELS']['value']]
    def marker(*names):
        arr=pts[:,[labels.index(k) for k in names]].copy()
        for col in arr.reshape(len(arr),-1).T:
            ok=np.isfinite(col)
            assert ok.mean()>.9,(file,names,ok.mean())
            col[:]=np.interp(np.arange(len(col)),np.flatnonzero(ok),col[ok])
        return arr.mean(1)
    platforms=c['data']['platform']
    F=sum(a['force'].T for a in platforms[:2])
    assert len(F)==8*len(pts) and platforms[0]['unit_force']=='N'
    filt=lambda x,fs:sosfiltfilt(butter(4,cutoff,fs=fs,output='sos'),x,axis=0)
    pelvis=marker('pelvis_l_asis','pelvis_r_asis','pelvis_l_psis','pelvis_r_psis')
    shoulders=marker('trunk_l_acro','trunk_r_acro')
    parts=[(11.777,pelvis),(26.8266*.18,marker('head_l_ant','head_r_ant','head_l_post','head_r_post'))]
    for j,w in enumerate([.14,.16,.18,.19,.15]):
        parts.append((26.8266*w,pelvis+(shoulders-pelvis)*((j+.5)/5)))
    for side in ['l_','r_']:
        mid=lambda k:marker(side+k+'_lat',side+k+'_med')
        h,k,a=marker(side+'hip_grtr'),mid('knee'),mid('ank')
        s,e,r=marker(side+'sho_ant',side+'sho_post'),mid('elb'),mid('wri')
        parts.extend([(9.3014,h+.4*(k-h)),(.0862,k),(3.7075,k+.45*(a-k)),(1.5666,marker(side+'foot_heel',side+'foot_m2')),
          (3.705*.55,(s+e)/2),(3.705*.30,(e+r)/2),(3.705*.15,marker(side+'hand'))])
    return np.array([m for m,_ in parts]),filt(np.stack([x for _,x in parts],1),250),filt(F,2000).reshape(len(pts),8,3).mean(1)

def reference(masses,pos):
    model=osim.Model()
    model.setGravity(osim.Vec3(0,0,-9.81))
    for i,mass in enumerate(masses):
        b=osim.Body('b'+str(i),mass,osim.Vec3(0),osim.Inertia(.01))
        model.addBody(b)
        model.addJoint(osim.FreeJoint('j'+str(i),model.getGround(),b))
    state=model.initSystem()
    ids=osim.InverseDynamicsSolver(model)
    out=[]
    # Whole-system force is independent of spin. Free bodies at their COM.
    for i in range(1,len(pos)-1):
        acc=(pos[i+1]-2*pos[i]+pos[i-1])*250**2
        udot=osim.Vector(len(masses)*6,0.)
        for j,a in enumerate(acc):
            for d in range(3):udot.set(6*j+3+d,float(a[d]))
        out.append(ids.solve(state,udot).to_numpy().reshape(-1,6)[:,3:].sum(0))
    pred=np.array(out)
    direct=np.diff(np.einsum('i,tij->tj',masses,pos),n=2,axis=0)*250**2
    direct[:,2]+=9.81*masses.sum()
    assert np.max(abs(pred-direct))<1e-6
    return pred

if __name__=='__main__':
    files=sorted(glob.glob(sys.argv[1]+'/*squat*.c3d'))
    assert len(files)==3
    for cutoff in [5,3,7]:
        for trial,file in enumerate(files):
            m,pos,F=read(file,cutoff)
            if trial==0:BW=F.mean(0)[2]
            mass=m*BW/(9.81*m.sum())
            if cutoff==5:pred=reference(mass,pos)
            else:
                pred=np.diff(np.einsum('i,tij->tj',mass,pos),n=2,axis=0)*250**2
                pred[:,2]+=BW
            ref=F[1:-1][100:-100]
            pred=pred[100:-100]
            rmse=np.mean((pred-ref)**2,axis=0)**.5
            corr=[np.corrcoef(a,b)[0,1] for a,b in zip(pred.T,ref.T)]
            print(Path(file).stem,cutoff,round(BW,2),len(pred),'RMSE_N',rmse.round(2),'r',np.round(corr,3),'Fz peaks',round(pred[:,2].max()),round(ref[:,2].max()),'static RMSE',round(np.mean((ref[:,2]-BW)**2)**.5,1),flush=True)
