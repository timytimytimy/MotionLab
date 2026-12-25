import numpy as np, json
from scipy.optimize import minimize
body=json.load(open('assets/body.json'))
offset={n['name']:np.array(n['translation']) for n in body['nodes']}
links=np.array([offset['spine_01']-offset['thigh_l'],*[offset[f'spine_0{i}'] for i in range(2,6)]])[:,1:]
def moved(q):
 c,s=np.cos(q),np.sin(q)
 y,z=links.T
 return np.array([y*c-z*s,z*c+y*s]).T
import sys,opensim as o
o.Logger.setLevelString('error')
def fit(r):
    target=np.radians(np.array([-1,-3,-2,-1,6])+r*np.array([-6,-7,-4,1,6]))
    opt=minimize(lambda q:sum((q-target)**2),np.zeros(5),constraints={'type':'eq','fun':lambda q:(moved(q)-links).sum(axis=0)},tol=1e-13)
    assert opt.success and max(abs((moved(opt.x)-links).sum(axis=0)))<1e-8
    return opt.x
grid=[fit(i/10) for i in range(-5,17)]
m=o.Model()
ground=m.getGround()
parent=ground
chain=[]
for i in range(6):
    v=o.Vec3(0) if not i else o.Vec3(*links[i-1,::-1],0)
    b=o.Body('region'+str(i),1,o.Vec3(0),o.Inertia(.01))
    j=o.PinJoint('joint'+str(i),parent,v,o.Vec3(0),b,o.Vec3(0),o.Vec3(0))
    m.addBody(b);m.addJoint(j)
    chain.append((b,j))
    parent=b
# Independent idealized muscle excursion checks in the rib cage frame.
sliders=[]
for i in range(3):
    b=o.Body('boundary'+str(i),.01,o.Vec3(0),o.Inertia(.001))
    j=o.SliderJoint('slide'+str(i),parent,o.Vec3(0),o.Vec3(0,0,-np.pi/2),b,o.Vec3(0),o.Vec3(0))
    m.addBody(b);m.addJoint(j)
    line=o.PathActuator()
    line.setName('line'+str(i));line.setOptimalForce(1)
    line.addNewPathPoint('origin',parent,o.Vec3(0,-.12,0))
    line.addNewPathPoint('insertion',b,o.Vec3(0))
    m.addForce(line)
    sliders.append((j,line))
s=m.initSystem()
def pressure(u):
    a=np.pi*np.array([.06606,.01,.01])
    kkt=np.block([[np.diag([1600000,90000,120000]),a[:,None]],[a[None,:],np.zeros((1,1))]])
    return np.linalg.solve(kkt,np.r_[np.array([4800,710,635])*u,0])
def probe(u):
    x=pressure(u)
    # Display shortening, not inferred shortening of real fibres.
    delta=np.array([.012,.024,.008])*u+x[:3]
    for (j,_),v in zip(sliders,delta):j.updCoordinate().setValue(s,v,False)
    m.realizePosition(s)
    lengths=np.array([line.getLength(s) for j,line in sliders])
    assert np.max(abs(.12-lengths-delta))<1e-7
    return dict(u=u.tolist(),pressure=x[3]/1000,travel=delta.tolist())
tests=[probe(np.ones(3)*v) for v in [0,.2,.3,.5,.65,.8]]
for k in [6,12,16]:
    tests.append(probe(k*10*np.pi*np.array([6.606/4800,1/710,1/635])))
    assert abs(tests[-1]['pressure']-k)<1e-8
assert (np.diff([t['travel'] for t in tests[:6]],axis=0)>0).all()
poses=json.load(sys.stdin)
for row in poses:
    a=row['pitch']
    r=.12+.48*row['f'] if row['id']=='squat' else .12+.72*(1-row['f'])
    q=fit(r)
    for (_,j),v in zip(chain,np.diff(np.r_[0,a+q,a])):
        j.updCoordinate().setValue(s,-v,False)
    m.realizePosition(s)
    pos=np.array([b.getPositionInGround(s).to_numpy()[1::-1] for b,j in chain])
    assert max(abs(np.linalg.norm(np.diff(pos,axis=0),axis=1)-np.linalg.norm(links,axis=1)))<1e-8
    assert max(abs(pos[-1]-moved(np.full(5,a)).sum(axis=0)))<1e-7
    row['positions']=pos.tolist()
    row['q']=q.tolist()
print('OpenSim',o.__version__,len(poses),'poses',len(tests),'drive states',tests[3],file=sys.stderr)
json.dump(dict(poses=poses,tests=tests,grid=np.round(grid,11).tolist()),sys.stdout)
