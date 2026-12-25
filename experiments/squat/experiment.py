from squat import *
from native_probe import sep
from concurrent.futures import ProcessPoolExecutor
import csv
source=Path(sys.argv[1]).resolve()
assert hashlib.sha256(source.read_bytes()).hexdigest()=='53f84b9552b1c5eceee3768fa820b75bd675daeea473f918cffeb5c6337f0c13'
def write(name,rows):
 with open(root/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def static(task):
 rack,i,p,g,flex,ab=task
 frame=profiles[rack]['frames'][i]
 e=Experiment(source,frame,flex,pressure=p,gain=g)
 a=e.balance(ab,0)
 if a is None:return
 r=linear(e,a,ab,0)
 f=e.read(e.s)
 return dict(rack=rack,i=i,p=p,g=g,flex=flex,ab=ab,pitch=frame['pitch'],drive=a,**r,**{k:f[k] for k in e.muscles})
def dynamic(task):
 rack,p,g,loss,amp,assist,step=task
 frame=profiles[rack]['frames'][50]
 e=Experiment(source,frame,pressure=p,gain=g)
 a=e.balance(.15,0)
 r=linear(e,a,.15,0)
 moment=-e.response(a*(1-loss),.15,0)*r['inertia']
 u=signals(a,e.counter,dict(back=a*(1-loss),wall=0),amp)
 for k in ['wall','floor','dia']:u[k]=[(0,0),(3,0)]
 e=Experiment(source,frame,drives=u,k=977.7660624*assist,b=155.9419406*assist,pressure=p,gain=g)
 rows=[]
 for t in range(0,161 if assist else 41):
  if not t:
   m=o.Manager(e.m);m.setPerformAnalyses(False);m.setWriteToStorage(False)
   m.setIntegratorAccuracy(1e-7);m.setIntegratorMaximumStepSize(step);m.setIntegratorConstraintTolerance(1e-8);m.initialize(e.s)
  s=m.integrate(.01*t) if t else e.s
  f=e.read(s)
  rows.append(dict(rack=rack,p=p,g=g,loss=loss,amp=amp,assist=assist,step=step,initial_deficit=moment,pressure=p*math.exp(g*(e.d0-sep(e.m,s))),**f))
  if abs(f['deg'])>8:break
 return rows
if __name__=='__main__':
 racks=['high','low']
 tasks=[(rack,i,12,100,0,.15) for rack in racks for i in [*range(0,46,2),46,50]]
 tasks+=[(rack,50,p,g,f,a) for rack in racks for p,g in [(0,0),(6,100),(12,0),(12,50),(12,100),(12,200),(18,100)] for f,a in [(0,.15),(3,.15),(0,.05)] if (p,g,f,a)!=(12,100,0,.15)]
 trials=[(rack,p,g,l,amp,b,.005) for rack in racks for p,g in [(0,0),(12,0),(12,100),(12,200)] for l in [0,.2] for amp in [0,15] for b in [0,1]]
 trials+=[('high',12,100,l,15,1,.0025) for l in [0,.2]]
 with ProcessPoolExecutor(4) as pool:
  rows=list(pool.map(static,tasks));print('missing', [t for t,r in zip(tasks,rows) if not r],flush=True);write('static',[r for r in rows if r])
  write('dynamic',[r for trial in pool.map(dynamic,trials) for r in trial])
