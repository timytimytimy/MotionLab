"""Re-integrate the browser seed with an independent vectorized controller."""
import sys,json,numpy as np,mujoco as mj
from pathlib import Path
for name in ['squat','bench','deadlift','sumo-deadlift','elbow-demo']:
    packet=json.loads((Path(sys.argv[1])/(name+'.json')).read_text())
    s=packet['seed']; paths=s['paths']; axes=s['axes']; idx={v['id']:i for i,v in enumerate(paths)}
    m=mj.MjModel.from_xml_string(s['xml']); d=mj.MjData(m)
    mj.mj_forward(m,d); start=d.xpos[s['object']].copy()
    R=np.zeros((len(paths),len(axes)))
    for j,row in enumerate(axes):
        for v in row['terms']:R[idx[v['id']],j]=v['arm']
    norm=np.linalg.norm(R,axis=1)
    field=lambda k:np.array([p[k] for p in paths])
    initial=field('activation');a=initial.copy();force=field('force')
    k=np.where(initial>1e-5,np.maximum(0,force-field('passive'))/np.maximum(initial,1e-5),field('capacity')*(1-field('fatigue')))
    ext=np.array([v['external'] for v in axes])
    mask=np.array([p['id'].startswith('spine.') or not s['full'] for p in paths])
    history=np.zeros((35,len(axes)))
    q=7 if s['full'] else 0;v=6 if s['full'] else 0
    peak=0; dev=0; torque=0; released=False
    ramp=round(s.get('preloadSeconds',0)/m.opt.timestep)
    for i in range(-ramp,0):
        w=(1+np.cos(i*np.pi/ramp))/2
        d.qfrc_applied[v:v+len(axes)]=w*(R.T@force+ext)
        d.xfrc_applied[:,:3]=np.outer(m.body_mass,m.opt.gravity)*(w-1)
        mj.mj_step(m,d)
        if not released:
            peak=max(peak,*np.linalg.norm(d.efc_force[:6].reshape(2,3),axis=1))
            if peak>s['grip']:
                d.eq_active[:]=0;released=True
    d.xfrc_applied[:]=0
    for i,(ref,r) in enumerate(packet['trace']):
        if i and s['full'] and not released:
            peak=max(peak,*np.linalg.norm(d.efc_force[:6].reshape(2,3),axis=1))
            if peak>s['grip']:
                d.eq_active[:]=0;released=True
        assert released==r,(name,i)
        signal=(R@history[i%35])/np.maximum(norm,1e-15)
        target=np.clip(initial*(1+signal),0,1)
        if i>=100:target[mask]*=.4
        tau=np.where(target>a,.01*(.5+1.5*a),.04/(.5+1.5*a))
        a+=(target-a)*(1-np.exp(-.001/tau))
        F=np.maximum(0,force+k*(a-initial))
        d.qfrc_applied[v:v+len(axes)]=R.T@F+ext
        torque=max(torque,np.max(np.abs(d.qfrc_applied-ref)))
        history[i%35]=-(d.qpos[q:q+len(axes)]+.06*d.qvel[v:v+len(axes)])
        if not i%20:
            mj.mj_forward(m,d)
            mj.mj_rnePostConstraint(m,d)
            if not i:start=d.xpos[s['object']].copy()
            p=packet['rows'][i//20]
            dev=max(dev,np.linalg.norm(d.xpos[s['object']]-start-p['delta']))
        mj.mj_step(m,d)
    print(name,'peak deviation m, Nm',dev,torque,'grip',peak)
    assert dev<1e-5 and torque<.01
