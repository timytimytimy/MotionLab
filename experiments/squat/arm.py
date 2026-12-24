import os,sys,json
from pathlib import Path
here=Path(__file__).parent
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'experiments/scapula'))
from run import upstream,MODEL,osIM as o,add_load
from recruitment import conic,make_engine,prepare_pose
from ik import fit
import numpy as np
o.Logger.setLevelString('error')
root=Path(sys.argv[2]).resolve()
rmr,_=upstream(root)
def model():return o.Model(str(root/MODEL))
arms=json.loads((here/'arms.json').read_text())
from scipy.optimize import least_squares
from types import SimpleNamespace
def solveik(points,ret=0,elev=0):
 m=model();s=m.initSystem();cs=m.getCoordinateSet()
 for i in range(6):cs.get(i).setValue(s,0,False)
 cs.get(16).setValue(s,np.radians(75),False);m.assemble(s)
 joints=[m.getJointSet().get(n).getChildFrame() for n in ('GlenoHumeral','elbow','rc')]
 def xyz():
  m.realizePosition(s)
  return np.array([j.getPositionInGround(s).to_numpy() for j in joints])
 S,E,W,G=np.array(points);shift=xyz()[0]-S;shift[2]=0
 S,E,W,G=np.array(points)+shift
 cs.get(8).setValue(s,cs.get(8).getDefaultValue()-np.radians(ret),False);cs.get(9).setValue(s,cs.get(9).getDefaultValue()+np.radians(elev),False);m.assemble(s)
 a=xyz()[0];v=W-a;v/=np.linalg.norm(v)
 u=E-S;u-=v*(u@v);u/=np.linalg.norm(u)
 n=np.cross(v,u)
 def err(x):
  for i,q in enumerate(x):cs.get(12+i).setValue(s,q,False)
  a,b,c=xyz()
  return np.r_[c-W,(b-a)@n,min(0,(b-a)@u)]
 bounds=np.array([(cs.get(i).getRangeMin(),cs.get(i).getRangeMax()) for i in range(12,16)]).T
 best=1
 for plane in [-65,10,110,165]:
  for rot in [-75,0,75]:
   r=least_squares(err,np.radians([plane,45,rot,100]),bounds=bounds,gtol=1e-12)
   if np.linalg.norm(r.fun)<best:best=np.linalg.norm(r.fun);res=r
 err(res.x);m.assemble(s)
 assert best<1e-6 and np.linalg.norm(xyz()[2]-W)<1e-6
 print('fit',best,np.degrees(res.x),res.fun,xyz()[2]-W,flush=True)
 return SimpleNamespace(q=np.array([cs.get(i).getValue(s) for i in range(17)]),bar=G)
def solve(pose,pitch,load,patch=0,gravity=None,direction=None):
 a=np.radians(pitch);down=np.array([np.sin(a),-np.cos(a),0.])
 m=model();m.setGravity(o.Vec3(*(down*9.81 if gravity is None else gravity)))
 if direction is not None:down=direction
 add_load(m,'hand',[pose.bar,pose.bar],load*down)
 if patch:add_load(m,'scapula',[np.r_[pose.bar[:2],.11]]*2,patch*down)
 e=make_engine(m,rmr)
 f=prepare_pose(m,rmr,e,0,pose,load)
 x=conic(f)
 if x is None or x[0] is None:raise ValueError('infeasible')
 acc,gh=f.api.getInducedAcceleration_GH(x,f.params)
 angle=np.degrees(np.arccos(np.clip(gh@f.axis/np.linalg.norm(gh),-1,1)))
 aux=x[33:]*e.actuatorReserveOptimalForce
 assert np.max(np.abs(acc))<.01 and angle<=f.limit+.001 and np.max(np.abs(aux[8:]))<1e-8
 return dict(accerr=max(abs(acc)),angle=angle,limit=f.limit,GH=np.linalg.norm(gh),elbow=aux[6],forearm=aux[7],**dict(zip(e.muscleNames,x[:33]*f.active)))
if __name__=='__main__':
 import csv
 rows=[]
 for rack,points in arms.items():
  pose=solveik(points)
  for i in [50,0,6,12,18,24,30,36,42,46]:
   pitch=json.loads((here/'squat.json').read_text())[rack]['frames'][i]['pitch']
   for load in [0,-24.525,24.525]:
    try:r=solve(pose,pitch,load)
    except RuntimeError as err:
     print("rejected",rack,i,load,err,flush=True);continue
    rows.append(dict(rack=rack,i=i,load=load,pitch=pitch,**r))
    print(rack,i,load,r['GH'],flush=True)
 with open(here/'shoulder.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
