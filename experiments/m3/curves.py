from transfer import *
from native import arm,atlas,model as scaled
m,s,c=make(dict(thigh=1,hip=1,shin=1,h=1))
muscles=[osim.Millard2012EquilibriumMuscle.safeDownCast(m.getMuscles().get(k+'_r')) for b in atlas['blocks'] for k in b['names']]
curve=muscles[0].getForceVelocityCurve()
assert all(u.getMaxContractionVelocity()==10 for u in muscles)
assert all(abs(u.getForceVelocityCurve().calcValue(v)-curve.calcValue(v))<1e-7 for u in muscles for v in [-1,-.5,.1,.8,1])
json.dump([round(curve.calcValue(i/500.),9) for i in range(-500,501)],open(sys.argv[2]+'/velocity.json','w'),separators=(',',':'))
model,state=scaled(arm,[1]*4)
model.realizePosition(state)
joint=model.getJointSet().get('GlenoHumeral')
# The OpenSim rotation proxy borrows the parent transform. A temporary
# transform can be destroyed before .get(i,j) reads its first column.
frame=joint.getParentFrame().findTransformInBaseFrame()
origin=frame.p().to_numpy().copy()
transform=model.getBodySet().get('scapula').findTransformBetween(state,model.getBodySet().get('thorax'))
M=transform.R()
R=np.array([[M.get(i,j) for j in range(3)] for i in range(3)])
assert np.allclose(R.T@R,np.eye(3),atol=1e-10) and abs(np.linalg.det(R)-1)<1e-10
def get(n):
    u=model.getMuscles().get(n)
    pts=u.getGeometryPath().getPathPointSet()
    a,b=[pts.get(i) for i in range(2)]
    if a.getParentFrame().getName()=='humerus':a,b=b,a
    assert a.getParentFrame().getName()=='scapula' and b.getParentFrame().getName()=='humerus'
    observed=a.getLocationInGround(state).to_numpy()-joint.getParentFrame().getPositionInGround(state).to_numpy()
    X=model.getBodySet().get('thorax').getTransformInGround(state)
    rot=X.R()
    B=np.array([[rot.get(i,j) for j in range(3)] for i in range(3)])
    assert np.linalg.norm(B@R@(a.getLocation(state).to_numpy()-origin)-observed)<1e-9
    return [n,u.getMaxIsometricForce(),(R@(a.getLocation(state).to_numpy()-origin)).round(8).tolist(),b.getLocation(state).to_numpy().round(8).tolist(),u.getOptimalFiberLength()]
groups={'subscapularis':['Subscapularis_'+i for i in 'SMI'],'supraspinatus':['Supraspinatus_'+i for i in 'AP'],'infraspinatus':['Infraspinatus_'+i for i in 'IS'],'teres_minor':['TeresMinor']}
json.dump({k:[get(n) for n in v] for k,v in groups.items()},open(sys.argv[2]+'/cuff.json','w'),separators=(',',':'))
