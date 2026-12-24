"""Independent spring balance, constrained volume, DOP853 and OpenSim reference."""
from arm import *
from squat import Experiment,profiles,linear
from scipy.integrate import solve_ivp
def contacts(pre,s):
 # Unknowns: hand deflection, hand force and back force.
 return np.linalg.solve([[500,-1,0],[120000,0,-1],[0,2,1]],[-pre,120000*.045*s,981])[1:]
def pressure(activation,l,t):
 areas=np.pi*np.array([.06606,.01,.01])
 mat=np.block([[np.diag([1600000,90000,120000]),areas[:,None]],[areas[None,:],np.zeros((1,1))]])
 return np.linalg.solve(mat,[*(np.array(activation)*[4800,710,635]),-areas[1]*(.04251*l+.012*t)])[-1]/1000
def case(rack,pre,activation,loss):
 frame=profiles[rack]['frames'][50]
 pitch=frame['pitch'];a=np.radians(pitch)
 h,b=(.521,-.107) if rack=='high' else (.453,-.11)
 p0=pressure(activation,0,0);hand,back=contacts(pre,0)
 e=Experiment(sys.argv[3],frame,pressure=p0)
 ab=.05+.2*activation[0]
 drive=e.balance(ab,0)
 I=linear(e,drive,ab,0)['inertia']
 moment=-I*e.response(0,ab,0)
 def pos(q):
  l,t,s=q
  u=np.array([np.sin(a+l),np.cos(a+l)])
  v=a+l+t
  top=np.array([(h-.29)*np.sin(v)+b*np.cos(v)+.045*s,(h-.29)*np.cos(v)-b*np.sin(v)])
  return np.stack([top+.29*u,top])
 origin=pos([0,0,0])
 mass=np.diag([4.2,1.1,.12]);mass[:2,:2]+=100*origin@origin.T
 def rhs(time,y):
  l,t,s=y[:3]
  dp=(pressure(activation,l,t)-p0)*10*np.pi
  change=contacts(pre,s)[1]-back
  dis=(pos(y[:3])-origin)[:,0]
  hit=15*np.clip(min((time-.1)/.01,(.2-time)/.01),0,1)
  release=loss*np.clip(min((time-.05)/.05,(.4-time)/.05),0,1)
  torque=np.r_[981*dis,.045*change]+hit*np.array([1,.55,0])+release*moment*np.array([1,.32,0])-dp*np.array([.04251,.012,0])
  torque-=y[:3]*[1100,550,14]+y[3:]*[165,64,2.8]
  torque-=28*(s-.8*t)*np.array([0,-.8,1])
  return np.r_[y[3:],np.linalg.solve(mass,torque)]
 sol=solve_ivp(rhs,[0,1.6],np.zeros(6),t_eval=np.linspace(0,1.6,161),rtol=1e-10,atol=1e-12,method='DOP853',max_step=.01)
 assert sol.success
 results=[]
 for i,(l,t,s) in enumerate(sol.y[:3].T):
  f,g=contacts(pre,s)
  row=[*np.degrees([l,t,s]),(pos([l,t,s])-origin)[0,0]*1000,pressure(activation,l,t),f,g]
  if i in (0,40):
   pose=solveik(arms[rack],-row[2])
   r=solve(pose,pitch+row[0]+row[1],f,.01*g)
   row.extend(list(r.values())[6:])
  results.append(row)
 return dict(rack=rack,pitch=pitch,preload=pre,loss=loss,share=.02,wall=activation[0],diaphragm=activation[1],floor=activation[2],rows=results)
out=[case(r,pre,ac,l) for r in ['high','low'] for pre,ac,l in [(0,[.5,.5,.5],.2),(-15,[.42,.65,.38],.1),(0,[.5,.5,.5],0)]]
(here/'coupled.json').write_text(json.dumps(out,separators=(',',':'),default=float))
