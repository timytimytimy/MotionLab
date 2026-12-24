"""Sample OpenSim path properties, never solved forces. Run from repository root."""
import gzip, json, sys, tempfile
from pathlib import Path
import numpy as np
import opensim as o
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
o.Logger.setLevelString('error')
root=Path('src/families/deadlift')
def unit(x): return x/np.linalg.norm(x)
def spine():
    with tempfile.NamedTemporaryFile(suffix='.osim') as tmp:
        tmp.write(gzip.decompress(Path('vendor/opensim/spine.osim.gz').read_bytes()));tmp.flush()
        m=o.Model(tmp.name)
    s=m.initSystem(); c=m.getCoordinateSet().get('L5_S1_Flex_Ext')
    groups=json.loads(Path('src/motions/squat/wasm/setup.json').read_text())['groups']
    c.setValue(s,.001,True);m.realizePosition(s)
    ratio=m.getBodySet().get('torso').getTransformInGround(s).R().convertRotationToBodyFixedXYZ().get(2)/.001
    out=[]
    for deg in range(0,51,5):
        c.setValue(s,-np.radians(deg)/ratio,True);m.realizePosition(s)
        row=[]
        for names in [('iliocostalis','longissimus'),('ql',),('rectus',),('int_obl',),('ext_obl',),('multifidus',)]:
            parts=[(a.getMaxIsometricForce()/2,a.computeMomentArm(s,c)/ratio) for a,g in zip(m.getMuscles(),groups) if g in names]
            cap=sum(f for f,r in parts)
            row.extend([cap,sum(f*r for f,r in parts)/cap])
        out.append(row)
    return np.round(out,7).tolist()

class Shoulder:
    def __init__(self,path):
        m=self.m=o.Model(path); s=self.s=m.initSystem();cs=self.cs=m.getCoordinateSet()
        for i in range(6):cs.get(i).setValue(s,0,False)
        for i,v in [(15,3.63),(16,75)]: cs.get(i).setValue(s,np.radians(v),False)
        m.assemble(s)
        self.joints=[m.getJointSet().get(n).getChildFrame() for n in ('GlenoHumeral','elbow','rc')]
        self.names=[a.getName() for a in m.getMuscles()]
        self.cap=[round(a.getMaxIsometricForce(),4) for a in m.getMuscles()]
    def pose(self):
        self.m.realizePosition(self.s)
        a,b,c=[j.getPositionInGround(self.s).to_numpy() for j in self.joints]
        rot=self.m.getBodySet().get('humerus').getTransformInGround(self.s).R()
        return a,unit(b-a),np.array([[rot.get(i,j) for j in range(3)] for i in range(3)])
    def sample(self,flex,abd):
        m,s,cs=self.m,self.s,self.cs
        f,z=np.radians([flex,abd])
        target=np.array([np.sin(f)*np.cos(z),-np.cos(f)*np.cos(z),np.sin(z)])
        # Set the humeral axis, retaining neutral axial rotation relative to plane.
        def fit(q):
            for i,v in enumerate([*q,0]):cs.get(12+i).setValue(s,v,False)
            return self.pose()[1]-target
        r=least_squares(fit,[np.arctan2(f,z),np.hypot(f,z)],gtol=1e-11)
        assert np.linalg.norm(fit(r.x))<1e-6,(flex,abd,r.x,r.fun)
        m.assemble(s);a,u,R=self.pose()
        assert np.linalg.norm(u-target)<1e-5
        # Angular and linear Jacobians map generalized moment arms to
        # equivalent physical moments at GH plus two scapular coordinates.
        J=[];h=1e-5
        for i in [8,9,12,13,14]:
            c=cs.get(i);q=c.getValue(s);c.setValue(s,q+h,True)
            b,_,T=self.pose()
            J.append(np.r_[(b-a)/h,Rotation.from_matrix(T@R.T).as_rotvec()/h])
            c.setValue(s,q,True)
        m.realizePosition(s)
        J=np.array(J)
        rows=[]
        for muscle in m.getMuscles():
            g=np.array([muscle.computeMomentArm(s,cs.get(i)) for i in [8,9,12,13,14,15]])
            torque=np.linalg.solve(J[2:,3:],g[2:5])
            # Force on the distal free body at the first path crossing.
            path=muscle.getGeometryPath().getCurrentPath(s)
            pull=0
            for i in range(1,path.getSize()):
                p,q=path.get(i-1),path.get(i)
                if q.getParentFrame().getName() in ('humerus','ulna','radius'):
                    pull=unit(q.getLocationInGround(s).to_numpy()-p.getLocationInGround(s).to_numpy())@u
                    break
            rows.extend([*g[:2],*torque,g[5],pull])
        return np.round(np.r_[J[:2].ravel(),rows],6).tolist()
if __name__=='__main__':
    arm=Shoulder(sys.argv[1])
    out=dict(spine=spine(),names=arm.names,capacity=arm.cap,
             table=[[arm.sample(f,a) for a in range(0,31,5)] for f in range(5,81,5)])
    (root/'pull-atlas.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    high=[[arm.sample(f,a) for a in range(0,31,5)] for f in range(85,101,5)]
    (root/'shoulder-high.json').write_text(json.dumps(high,separators=(',',':'))+'\n')
