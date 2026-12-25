"""Reconstruct section moments independently in MuJoCo using free-body RNE.
Raw ground reactions are reused only for the unilateral bottom-up leg cut.
The L5/S1 and thoracic shoulder checks use the upper-body free body."""
import sys,json,numpy as np,mujoco as mj
from itertools import groupby
from scipy.spatial.transform import Rotation
from shoulder import patches,geometry
from classify import matrix,feasible
from collections import Counter
import os
def body_model(parts):
    bodies=''
    for p in parts:
        inertia=' '.join(str(v) for v in p['I'])
        bodies+=f'<body><freejoint/><inertial pos="0 0 0" mass="{p["m"]}" diaginertia="{inertia}"/></body>'
    return mj.MjModel.from_xml_string('<mujoco><compiler balanceinertia="true"/><option gravity="0 -9.81 0"/><worldbody>'+bodies+'</worldbody></mujoco>')
def moments(rows,check_bridge=None,check_loads=None):
    parts=rows[0]['parts'];m=body_model(parts);d=mj.MjData(m)
    P=np.array([[p['pos'] for p in r['parts']] for r in rows])
    Q=np.array([[p['q'] for p in r['parts']] for r in rows])
    dt=rows[1]['seconds']-rows[0]['seconds']
    acc=np.pad(np.diff(P,2,axis=0)/dt**2,((1,1),(0,0),(0,0)),mode='edge')
    keys=[p['name'] for p in parts]
    for i,r in enumerate(rows):
        if not i or i==len(rows)-1:continue # central stencil only
        cur=Rotation.from_quat(Q[i])
        w1=(Rotation.from_quat(Q[i+1])*cur.inv()).as_rotvec()/dt
        w0=(cur*Rotation.from_quat(Q[i-1]).inv()).as_rotvec()/dt
        d.qpos.reshape(-1,7)[:]=np.c_[P[i],np.roll(Q[i],1,axis=1)]
        d.qvel.reshape(-1,6)[:]=np.c_[(P[i+1]-P[i-1])/(2*dt),cur.inv().apply((w1+w0)/2)]
        mj.mj_forward(m,d)
        d.qacc.reshape(-1,6)[:]=np.c_[acc[i],cur.inv().apply((w1-w0)/dt)]
        out=np.zeros(m.nv);mj.mj_rne(m,d,1,out)
        vals=out.reshape(-1,6)
        loads=dict(zip(keys,zip(P[i],vals[:,:3],cur.apply(vals[:,3:]))))
        def inv(a):return np.array(a['point']),-np.array(a['forceN']),-np.array(a.get('coupleNm',[0]*3))
        def wrench(items,point):
            p,f,t=map(np.array,zip(*items))
            return f.sum(0),(np.cross(p-point,f)+t).sum(0)
        if check_loads:check_loads(r,loads,wrench)
        foot=[inv(a) for a in r['contacts'] if a['id']=='foot-l']
        legs=[loads[k+'_l'] for k in ['thigh','knee','shin','foot']]
        H=r['points']['thigh_l']
        hip=wrench(legs+foot,H)[1][0]
        arms=[loads[k] for k in keys if k.startswith(('upper_arm','forearm','hand'))]+[loads['bar']]
        if r['plate']:arms.append(([P[i,-1,0],0,P[i,-1,2]],[0,-r['plate'],0],[0]*3))
        arms+=[inv(a) for a in r['contacts'] if a['id'].startswith('back-')]
        trunk=[loads[k] for k in keys if k.startswith(('spine','neck'))]+[inv(a) for a in r['contacts'] if a['id']=='head']
        xy=geometry(r);p=[0,*xy[0,::-1]]
        lumbar=-wrench(arms+trunk,p)[1][0]
        S=sum(loads['upper_arm_'+s][0]-loads['forearm_'+s][0]+loads['hand_'+s][0] for s in 'lr')-loads['bar'][0]
        force,moment=wrench(arms,S)
        D=xy[5:]-S[[2,1]]
        if check_bridge:check_bridge(r,D,force,-moment[0])
        delta=patches(D,force[[2,1]],-moment[0],r['scale']['torso'],True)-patches(D,force[[2,1]],-moment[0],1,False)
        gravity=sum(v['m']*9.81*(v['pos'][2]-p[2]) for v in parts if v['name'].startswith(('upper_arm','forearm','hand','bar','spine','neck')))
        yield r,hip,lumbar,delta,gravity
def key(r):return r['id'],r['key'],r['name']
if __name__=='__main__':
    peak=np.zeros(2);n=0;counts=Counter()
    for k,g in groupby(map(json.loads,open(sys.argv[1])),key):
        rows=list(g)
        if 'discs' not in rows[0]:continue
        for r,hip,lumbar,delta,gravity in moments(rows):
            errors=[hip-r['net']['thigh_l']['momentNm'][0],lumbar-r['discs'][0][0]]
            peak=np.maximum(peak,np.abs(errors));n+=1
            if 'audit' in r and 'wall' not in r:
                axes,M,b=matrix(r['audit']);old=feasible(M,b)
                b[-12:]+=delta
                new=feasible(M,b)
                counts[old,new]+=1
            if r['key']=='base' and r['name']=='standard' and r['i'] in (8,30):print(k,r['i'],hip,lumbar,gravity,delta[3],errors,file=sys.stderr)
            print(json.dumps([*k,r['i'],hip,lumbar,delta.tolist(),gravity]))
    print(n,peak,counts,file=sys.stderr)
    assert max(peak)<1e-4
