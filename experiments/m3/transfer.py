"""Independent native station velocities. The patellar ligament runs from the patella to the tibial tuberosity."""
import sys,json,math,numpy as np
sys.path.insert(0,'experiments/m2')
from reference import make,pose
from native import osim
keys=['recfem','vasint','vaslat','vasmed']
def sample(case,q):
    model,state,coords=case
    get=model.getBodySet().get
    def stations(d):
        pose(case,[*q[:2],q[2]+d,q[3]])
        def ends(k):
            path=model.getMuscles().get(k+'_r').getGeometryPath().getPathPointSet()
            def p(i):
                node=path.get(path.getSize()+i)
                return node.getParentFrame().findStationLocationInAnotherFrame(state,node.getLocation(state),get('femur_r')).to_numpy()
            return p(-2),p(-1)
        return np.array([ends(k) for k in keys])
    lo=stations(-.001);hi=stations(.001)
    a=stations(0)
    line=a[:,0]-a[:,1]
    line/=np.linalg.norm(line,axis=1)[:,None]
    arm=((hi[:,1]-lo[:,1])*line).sum(1)/math.radians(.002)
    mus=[osim.Millard2012EquilibriumMuscle.safeDownCast(model.getMuscles().get(k+'_r')) for k in keys]
    raw=np.array([u.computeMomentArm(state,coords[2]) for u in mus])
    return arm,raw,mus
if __name__=='__main__':
    peak=max((r for r in map(json.loads,open(sys.argv[2])) if 'q' in r),key=lambda r:r['forces'][26])
    case=make(peak['scale'])
    print(peak['id'],peak['name'],peak['key'],peak['i'],peak['forces'][26])
    for angle in [5,15,30,45,60,75,90,peak['q'][2],120,130,138]:
        q=peak['q'][:];q[2]=angle
        pt,r,m=sample(case,q)
        print(round(angle,2),np.round([pt[2]*1000,r[2]*1000,r[2]/pt[2]],3))
        if angle==peak['q'][2]:
            for u in m:print(u.getName(),np.round([u.getLength(case[1]),u.getOptimalFiberLength(),u.getTendonSlackLength(),u.getMaxIsometricForce()],6))
            curve=m[2].getTendonForceLengthCurve()
            print(curve.getStrainAtOneNormForce())
