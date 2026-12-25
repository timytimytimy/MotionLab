"""Independent Python E2.2 trial, starting from an unmodified E2.1 rigid scene."""
import json, math, sys
import numpy as np
import mujoco as mj
from math import sin, cos

def build(job,mu=.45,tc=.008,roll=.00002,dt=.001,slope=None):
 import xml.etree.ElementTree as E
 g=job['seed']
 slope=math.radians(-2.5) if slope is None else slope
 e=E.fromstring(job['xml']);e.find('option').set('timestep',str(dt))
 e.find('option').attrib.update(tolerance='0',ls_tolerance='1e-8',iterations='8',ls_iterations='45')
 b=e.find('.//body[@name="bar"]');p=np.fromstring(b.get('pos'),sep=' ')
 t=e.find('.//body[@name="torso"]')
 r=.0145
 norm=np.array([0,cos(slope),sin(slope)])
 tang=np.array([0,-sin(slope),cos(slope)])
 v=lambda a:' '.join(map(str,a))
 co=E.SubElement(e,'contact')
 for i in (-1,1):
  a='s'+str(i);h='p'+str(i)
  E.SubElement(t,'geom',name=h,type='box',pos=v(p-(r+.018)*norm+[i*.11,0,0]),quat=v([cos(slope/2),sin(slope/2),0,0]),size='.045 .018 .06',contype='0',conaffinity='0')
  E.SubElement(b,'geom',name=a,type='sphere',pos=v([i*.11,0,0]),size='.0145',contype='0',conaffinity='0')
  E.SubElement(co,'pair',geom1=h,geom2=a,condim='6',friction=v([mu,mu,.0001,roll,roll]),solref=v([tc,1]),solimp='.95 .99 .001')
 b.find('inertial').attrib.update(mass='12',diaginertia='.0013 2 2')
 for axis in [norm,tang]:E.SubElement(b,'joint',type='slide',axis=v(axis))
 E.SubElement(b,'joint',axis='1 0 0')
 plate=E.SubElement(b,'body',name='plates')
 E.SubElement(plate,'joint',axis='1 0 0',damping='.035')
 E.SubElement(plate,'inertial',pos='0 0 0',mass='88',diaginertia='1.9587 62 62')
 return E.tostring(e,encoding='unicode'),slope

def simulate(job,mu=.45,grip=1,k=9000,loss=.2,tc=.008,roll=.00002,dt=.001,slope=None,length=4):
 xml,slope=build(job,mu,tc,roll,dt,slope)
 g=job['seed']
 m=mj.MjModel.from_xml_string(xml)
 d=mj.MjData(m)
 mj.mj_forward(m,d)
 mass=m.body_mass.sum()
 com=d.subtree_com[1,2]
 y=d.xipos[:,1]
 upper=np.dot(m.body_mass[2:6], y[2:6]-g['hip'][1])/mass
 gradient=[upper]
 for j,key in [(6,'H'),(7,'K'),(9,'A')]:
  h=g[key][1]
  gradient.append(np.dot(m.body_mass[j:10],y[j:10]-h)/mass-.5*(d.subtree_com[1,1]-h))
 gradient=np.array(gradient+gradient[1:])
 ids=[6,*range(11,17)]
 initial=d.qfrc_bias[ids].copy()
 initial[1:]+=(com-d.xanchor[6:,2])*mass*9.81/2
 c=g['control']
 cur,feedback=0.,np.zeros(7)
 stiffness=np.array([550,770,680,720,770,680,720])
 kp=np.array([850,550,450,500,550,450,500])
 kd=np.array([100,70,55,60,70,55,60])
 compliance=(np.pi*.2*.3303)**2/1.6e6+(np.pi*.01)**2*(1/90000+1/120000)
 rows=[]
 for i in range(-round(2.5/dt),round(length/dt)+1):
  q,v=d.qpos[1:][ids],d.qvel[ids]
  target=loss if round(.1/dt)<=i<round(.35/dt) else 0
  gas=c['neutral']['pressure']*(1-2.5*cur)+.04251*np.pi*.01*q[0]/compliance/1000
  change=(c['back']-2.5*c['ab'])*cur+(c['neutral']['pressure']-gas)*c['pressureArm']
  d.qfrc_applied[ids]=initial-stiffness*q+feedback
  d.qfrc_applied[6]+=change
  a,s,w=d.qpos[8:11];da,ds,dw=d.qvel[7:10]
  u=grip+(1-grip)*math.exp(-max(0,i*dt-.1)/.06)
  hn=u*(-5-2000*a-80*da)
  ht=u*(-981*sin(slope)/2-k*s-450*ds)
  torque=u*(-4*w-.054*dw)
  d.qfrc_applied[7:10]=2*np.array([hn,ht,torque])
  ratio=math.hypot(hn,ht,torque/.0145)/100
  if ratio>1:
   hn/=ratio
   ht/=ratio
   torque/=ratio
   d.qfrc_applied[7:10]=2*np.array([hn,ht,torque])
  if abs(s)>.025 or a>.001:break
  if i>=0 and i%round(.02/dt)==0:
   mj.mj_forward(m,d)
   n=t=tr=contact_moment=0.;wrench=np.zeros(6);F=0
   pitch=math.atan2(d.xmat[2,7],d.xmat[2,4])
   alpha=slope+pitch
   for j in range(d.ncon):
    ct=d.contact[j];mj.mj_contactForce(m,d,j,wrench)
    f=ct.frame.reshape(3,3).T@wrench[:3]
    if ct.dim==6:
     if m.geom_bodyid[ct.geom2]!=4:f=-f
     lever=ct.pos-d.xpos[4]
     contact_moment+=lever[1]*f[2]-lever[2]*f[1]
     n+=f[1]*cos(alpha)+f[2]*sin(alpha)
     t+=f[2]*cos(alpha)-f[1]*sin(alpha)
     tr+=(ct.frame.reshape(3,3).T@wrench[3:])[0]*(1 if m.geom_bodyid[ct.geom2]==4 else -1)
    else:F+=f[1]
   mj.mj_rnePostConstraint(m,d)
   acc=np.zeros(6)
   mj.mj_objectAcceleration(m,d,mj.mjtObj.mjOBJ_BODY,4,acc,0)
   force_y=(n+2*hn)*cos(alpha)-(t+2*ht)*sin(alpha)
   force_z=(n+2*hn)*sin(alpha)+(t+2*ht)*cos(alpha)
   reaction=.035*d.qvel[10]
   angular=contact_moment+tr+2*torque+reaction
   assert abs(angular-.0013*acc[0])<1e-6,(i,angular,.0013*acc[0],d.solver_niter[:2],a,s,w,mu,d.ncon,tr)
   assert abs(force_y-100*acc[4])+abs(force_z-100*acc[5])<1e-6,(i,force_y-100*acc[4],force_z-100*acc[5],d.solver_niter[:2])
   assert n>0 and math.hypot(t/mu,tr/roll)<n+1e-5
   mj.mj_objectAcceleration(m,d,mj.mjtObj.mjOBJ_BODY,5,acc,0)
   assert abs(reaction+1.9587*acc[0])<1e-6
   rows.append([i*dt,1000*d.xpos[4,2],pitch*180/np.pi,s*1000,math.degrees(w),1000*(s-.0145*w),a*1000,n,t,tr,hn,ht,torque,F,gas,contact_moment,reaction,angular,force_y,force_z])
  command=-kp*q-kd*v-gradient*(5000*(gradient@q)+1250*(gradient@v))
  cur+=dt*(target-cur)/.045
  feedback+=dt*(command-feedback)/.06
  mj.mj_step(m,d)
 return np.asarray(rows)


if __name__=='__main__':
 assert mj.__version__=='4.2.0'
 json.dump([simulate(job,**case).tolist() for job in json.load(sys.stdin) for case in job['cases']],sys.stdout,allow_nan=False)
