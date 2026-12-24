"""OpenSim 4.6 free bodies at COM. World coordinates, SI, +Y up."""
import numpy as np,sys,json,opensim as o
from scipy.spatial.transform import Rotation as R

def verify(seq,h):
    model=o.Model()
    model.setGravity(o.Vec3(0,-9.81,0))
    parts=seq[0]['parts']
    for p in parts:
        b=o.Body(p['name'],p['m'],o.Vec3(0),o.Inertia(*p['I']))
        model.addBody(b)
        model.addJoint(o.FreeJoint('j_'+p['name'],model.getGround(),b))
    s=model.initSystem()
    solver=o.InverseDynamicsSolver(model)
    dt=h*seq[0]['duration']/100
    out=[]
    for i,row in enumerate(seq):
        def get(j,k):return np.array([p[k] for p in seq[max(0,min(j,len(seq)-1))]['parts']])
        a=(get(i+h,'pos')-2*get(i,'pos')+get(i-h,'pos'))/dt**2
        rot=R.from_quat(get(i,'q'))
        wp=(R.from_quat(get(i+h,'q'))*rot.inv()).as_rotvec()/dt
        wm=(rot*R.from_quat(get(i-h,'q')).inv()).as_rotvec()/dt
        omega=(wp+wm)/2
        alpha=(wp-wm)/dt
        acc=o.Vector(6*len(parts),0.)
        angles=rot.as_euler('XYZ')
        getpos=get(i,"pos")
        for j,b in enumerate(parts):
            for k in range(3):
                s.updQ().set(7*j+k,float(angles[j,k]))
                s.updQ().set(7*j+k+3,float(getpos[j,k]))
                s.updU().set(6*j+k,float(omega[j,k]))
                acc.set(6*j+k,float(alpha[j,k]))
                acc.set(6*j+k+3,float(a[j,k]))
        v=solver.solve(s,acc).to_numpy().reshape(-1,6)
        inertia=rot.as_matrix()@np.array([np.diag(p['I']) for p in parts])@rot.as_matrix().transpose(0,2,1)
        moment=(inertia@alpha[:,:,None])[:,:,0]+np.cross(omega,(inertia@omega[:,:,None])[:,:,0])
        force=np.array([p['m'] for p in parts])[:,None]*(a+[0,9.81,0])
        err=np.max(abs(v-np.c_[moment,force]))
        assert err<1e-6,(i,err,v[:2],moment[:2])
        out.append(v)
    return np.array(out)

rows=list(map(json.loads,open(sys.argv[1])))
for id in dict.fromkeys(r['id'] for r in rows):
    seq=[r for r in rows if r['id']==id]
    for h in [1,2,3]:
        v=verify(seq,h)
        fy=v[:,:,4].sum(1)-[r['plate'] for r in seq]
        print(id,h,'vertical range',fy.min(),fy.max(),'peak bar change',abs(v[:,-1,4]-981).max(),'peak angular',abs(v[:,:,:3]).max(),file=sys.stderr)
        if h==2:
            for i,z in enumerate(v):print(json.dumps(dict(id=id,i=i,w=z.tolist())))
