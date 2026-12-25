"""Common free spans from native OpenSim stations, using complex planar tangents."""
import numpy as np
from scipy.spatial.transform import Rotation
from pilot import station,osim

def arc(p,q,centre,axis,r,half,posterior):
    R=Rotation.align_vectors(np.array([[0.,0.,1.]]),axis[None])[0]
    a,b=R.apply(np.array([p,q])-centre)
    u,v=complex(*a[:2]),complex(*b[:2])
    if min(abs(u),abs(v))<=r:
        # The guide is an effective contact surface only along the free span.
        if posterior:assert abs(u)<=r and (v-u).real*u.real+(v-u).imag*u.imag>0
        return
    theta=np.angle(v/u)
    alpha,beta=np.arccos(r/abs(u)),np.arccos(r/abs(v))
    if abs(theta)<=alpha+beta and not (posterior and theta<-np.pi/2):return
    direction=1 if posterior or theta>=0 else -1
    sweep=(direction*theta)%(2*np.pi)-alpha-beta
    lengths=np.array([np.sqrt(abs(u)**2-r*r),sweep*r,np.sqrt(abs(v)**2-r*r)])
    z=a[2]+(b[2]-a[2])*np.cumsum(lengths)[:2]/lengths.sum()
    if min(z)>half or max(z)<-half:return
    uv=r*np.exp(1j*np.array([np.angle(u)+direction*alpha,np.angle(v)-direction*beta]))
    start,end=R.inv().apply(np.c_[uv.real,uv.imag,z])+centre
    return start,end,np.hypot(sweep*r,z[1]-z[0])

def route(case,u,name,scale):
    m,s,c=case
    pts=u.getGeometryPath().getPathPointSet()
    a,b,*tail=[station(case,pts.get(i)) for i in range(pts.getSize())]
    r=(.0438+(.0025 if name=='semimem' else .007))*scale[1]
    hip=np.zeros(3),np.array([0.,0.,1.]),r,np.inf,True
    knee=None
    if name!='bflh':
        tib=m.getBodySet().get('tibia_r')
        fem=m.getBodySet().get('femur_r')
        # Preserve owning Transform while reading both vectors.
        tf=tib.findTransformBetween(s,fem)
        R=np.array([[tf.R().get(i,j) for j in range(3)] for i in range(3)])
        assert np.allclose(R.T@R,np.eye(3))
        w=osim.WrapCylinder.safeDownCast(tib.getWrapObjectSet().get(('SM' if name=='semimem' else 'ST')+'_at_condyles_r'))
        at=tf.p().to_numpy()+R@w.get_translation().to_numpy()
        axis=R@Rotation.from_euler('XYZ',w.get_xyz_body_rotation().to_numpy()).as_matrix()[:,2]
        knee=at,axis,w.get_radius(),w.get_length()/2,False
    distal=None
    for _ in range(40):
        prox=arc(a,distal[0] if distal else b,*hip)
        if not knee:break
        other=arc(prox[1] if prox else a,b,*knee)
        if other is None and distal is None:break
        if other and distal and np.linalg.norm(other[0]-distal[0])<1e-11:
            distal=other
            break
        distal=other
    else:raise RuntimeError('tangency')
    free=[a]
    length=0.
    for obj in [prox,distal]:
        if obj:
            free.extend(obj[:2])
            length+=obj[2]
    free.append(b)
    length+=sum(np.linalg.norm(x-y) for x,y in zip(free[::2],free[1::2]))
    if tail:length+=np.linalg.norm(tail[0]-b)
    # Envelope theorem: only the origin moves in the femoral frame as
    # hip flexion varies. Tangency keeps the path stationary at the guides.
    x=c[0].getValue(s)
    def origin(delta):
        c[0].setValue(s,x+delta,False)
        m.realizePosition(s)
        return station(case,pts.get(0))
    deriv=(origin(1e-5)-origin(-1e-5))/2e-5
    origin(0)
    return length,deriv@(a-free[1])/np.linalg.norm(a-free[1])
