"""Paired quasi-static trials. Only segment mass changes. Run from project root."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pull'))
from reference import solve,atlas,vec,np,sin,cos,atan2,hypot,model,state


assert abs(model.getTotalMass(state)-75.337)<.01
def trial(row,scale,data,restriction=None,dynamic=None,distal_acc=None):
    a,toe=row['pitch'],row['toe']
    hip,bar=map(vec,[row['hip'],row['bar']])
    axis=np.array([0,cos(a),sin(a)])
    body=[(11.777,hip),(26.8266,hip+.32*axis),(7.41,.55*(hip+.504*axis)+.45*bar)]
    legs=[]
    for s,joints in zip([1,-1],row['joints']):
        H,K,A=np.array(joints)
        foot=A+.06*np.array([s*sin(toe),0,cos(toe)])
        parts=[(1.5666,foot),(3.7075,.55*K+.45*A),(.0862,K),(9.3014,.6*H+.4*K)]
        legs.append((s,H,K,A,parts))
        body.extend(parts)
    masses=[(100,bar)]+[(scale*m,P) for m,P in body]
    W=9.81*sum(m for m,P in masses)
    M=sum(np.cross(P,[0,-9.81*m,0]) for m,P in masses)
    shear=0
    for m,P,acc in dynamic or []:
        W+=m*acc[1]
        shear+=m*acc[2]
        M-=np.cross(P,m*acc)
    z=M[0]/W
    span=legs[0][3][0]+z*np.tan(toe)
    forces=np.linalg.solve([[1,1],[span,-span]],[W,-M[2]])
    assert -.065<=z/cos(toe)<=.185 and min(forces)>0
    out=[]
    for (s,H,K,A,parts),F in zip(legs,forces):
        cop=np.array([s*span,0,z])
        ground=[0,F,shear/2]
        M+=np.cross(cop,ground)
        def moment(J,n):
            acc=distal_acc if distal_acc is not None else np.zeros((4,3))
            return np.cross(cop-J,ground)+sum(np.cross(P-J,m*scale*([0,-9.81,0]-acc[i])) for i,(m,P) in enumerate(parts[:n]))
        u,v=K-H,A-K
        tilt=atan2(u[2],-u[1])
        axis=np.array([cos(toe),0,-s*sin(toe)])
        q=np.degrees([a+tilt,-atan2(s*u[0],hypot(u[1],u[2])),atan2(np.linalg.norm(np.cross(u,v)),u@v),atan2(-s*sin(toe)*v[0]-cos(toe)*v[2],-v[1])])
        qc=np.clip(q,*np.array(atlas['grids']).T[:2])
        tau=np.array([moment(H,4)[0],s*moment(H,4)[2]*cos(tilt),-moment(K,3)@axis,moment(A,1)@axis])
        if restriction is not None:
            result=solve(qc,tau,restriction)
            if result is None:return None
            y,peak,effort=result
            sums=[float(sum(y[g['indices']])) for g in data['groups']]
            return dict(peak=peak,effort=effort,sums=sums,tau=tau.tolist(),z=z)
        y=solve(qc,tau)
        sums=[float(sum(y[g['indices']])) for g in data['groups']]
        out.append(dict(force=F,z=z,tau=tau.tolist(),sums=sums,limited=bool(max(abs(qc-q))>.001)))
    assert max(abs(M))<1e-8
    return out
if __name__=='__main__':
    data=json.load(sys.stdin)
    for row in data['rows']:
        for key,scale in [('barOnly',0),('whole',1)]:
            row[key]=trial(row,scale,data)
        if row['t']==.5:
            print(row['key'],[(np.round(row[k][0]['tau'],1),np.round(row[k][0]['sums'][:7],1)) for k in ['barOnly','whole']],file=sys.stderr)
    json.dump(data,sys.stdout)
