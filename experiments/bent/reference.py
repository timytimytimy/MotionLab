"""Static, symmetric lift-off benchmark. SI units, positive z anterior."""
import json, sys, numpy as np, opensim as o
from scipy.optimize import brentq
o.Logger.setLevelString('error')
offset={n['name']:np.array(n['translation'][1:]) for n in json.load(open('assets/body.json'))['nodes']}
links=np.array([offset['spine_0'+str(i)] for i in range(1,6)])
links[0]-=offset['thigh_l']
grid=np.array(json.load(open('src/biomechanics/human/stack-grid.json')))
q=.6*grid[13]+.4*grid[14]
def rotate(a,v):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])@v
def path(a):
    return np.cumsum([rotate(x,v) for x,v in zip(a,links)],axis=0)
# Remove interpolation error at the neutral endpoint independently.
from scipy.optimize import minimize
q=minimize(lambda a:np.sum((a-q)**2),q,constraints={"type":"eq","fun":lambda a:path(a)[-1]-links.sum(axis=0)},tol=1e-14).x
def moments(points,loads):
    # Four virtual disc pins. Each mass stays fixed to its cut's superior body.
    m=o.Model()
    m.setGravity(o.Vec3(0,-9.81,0))
    parent=m.getGround()
    prev=np.zeros(2)
    for i,point in enumerate(points):
        parts=loads[i]
        mass=sum(w for w,_ in parts)
        center=sum(w*(r-point) for w,r in parts)/mass
        body=o.Body('trunk'+str(i),mass,o.Vec3(*center[::-1],0),o.Inertia(.1))
        joint=o.PinJoint('disc'+str(i),parent,o.Vec3(*(point-prev)[::-1],0),o.Vec3(0),body,o.Vec3(0),o.Vec3(0))
        m.addBody(body);m.addJoint(joint)
        parent,prev=body,point
    state=m.initSystem()
    m.realizeVelocity(state)
    solver=o.InverseDynamicsSolver(m)
    tau=solver.solve(state,o.Vector(4,0.)).to_numpy().copy()
    check=[sum(w*9.81*(r[1]-pt[1]) for parts in loads[i:] for w,r in parts) for i,pt in enumerate(points)]
    assert max(abs(tau-check))<1e-6
    return tau
def run(row,L,T):
    bar=np.subtract(row['bar'][1:],row['hip'][1:])
    S=np.array(row['shoulder'][1:])
    w=bar-row['palm'][1:]
    dx=row['grip']/200-row['palm'][0]-row['shoulder'][0]
    reach=((row['arm']*.9995)**2-dx**2)**.5
    inc=np.radians([0,.45*L,L,L+T/3,L+2*T/3,L+T])
    delta=path(q+inc[:5])-path(q)
    sh=path(q+inc[:5])[-1]+rotate(inc[5],S-links.sum(axis=0))
    pitch=brentq(lambda a:np.linalg.norm(rotate(a,sh)-w)-reach,-.1,1.6)
    def pt(y,i):return rotate(pitch,np.array([y,0])+delta[i])
    cuts=[pt(.105,0),pt(.16,1),pt(.235,2),pt(.30,3)]
    trunk=26.8266
    arm=.55*rotate(pitch,sh-S+[.504,0])+.45*bar
    loads=[[(.1*trunk,pt(.14,0))],[(.15*trunk,pt(.21,1))],[(.25*trunk,pt(.27,2))],[(.50*trunk,pt(.414,4)),(7.41,arm),(100,bar)]]
    tau=moments(cuts,loads)
    passive=np.array([65,60,38,25])*(np.array([L/40,L/40,(L/40+T/30)/2,T/30])**2.4)
    forces=[]
    for i,M in enumerate(tau):
        weight=sum(w*9.81 for parts in loads[i:] for w,r in parts)
        angle=pitch+inc[i]
        muscle=(M-passive[i]-12*10*np.pi*.04251*[1,.85,.45,0][i])/.06
        compression=weight*np.cos(angle)+muscle*np.cos(np.radians(5))+passive[i]/.045
        shear=weight*np.sin(angle)-muscle*np.sin(np.radians(5))
        forces.append([float(M),passive[i],compression,shear])
    return dict(id=row['id'],L=L,T=T,pitch=pitch,forces=forces,shoulder=rotate(pitch,sh).tolist())
out=[]
for row in json.load(sys.stdin):
    runs=[run(row,l,t) for l in [0,6,12,18,24] for t in [0,6,12,18]]
    out+=runs
    for i in [0,3,16,19]:print(row['id'],runs[i]['L'],runs[i]['T'],np.round(runs[i]['forces'][1],2),file=sys.stderr)
    assert all(np.isfinite(r['forces']).all() and r['forces'][1][2]>0 for r in runs)
    assert all(runs[i]['forces'][0][1]<runs[i+4]['forces'][0][1] for i in range(16))
assert out[20]['forces'][1][0]<out[0]['forces'][1][0]
json.dump(out,sys.stdout)
