"""No-loss initialization sensitivity, same limits, no disabled constraints."""
import json,sys,numpy as np,mujoco as mj
from pathlib import Path
for name in ['sumo-deadlift','bench','deadlift','squat']:
 x=json.load(open(Path(sys.argv[1])/(name+'.json')))
 s=x['seed']
 for ramp in [0,30,60,120]:
    m=mj.MjModel.from_xml_string(s['xml']);d=mj.MjData(m)
    peak=[]
    for i in range(-ramp,35):
        w=(1+np.cos(i*np.pi/ramp))/2 if i<0 else 1
        d.qfrc_applied[6:-6]=[w*(a['external']+sum(t['active']+t['passive'] for t in a['terms'])) for a in s['axes']]
        d.xfrc_applied[:,:3]=np.outer(m.body_mass,m.opt.gravity)*(w-1)
        mj.mj_step(m,d)
        peak.append(max(np.linalg.norm(d.efc_force[:3]),np.linalg.norm(d.efc_force[3:6])))
    print(name,ramp,np.round([peak[0],max(peak),np.argmax(peak)-ramp,peak[-1],max(abs(d.qpos[7:-7]))],4))
