"""Prescribed drives and forward dynamics in OpenSim 4.6. No custom integrator."""
from native_probe import os as o, D,P,R,FE,build
import json, math, sys, time, hashlib
from pathlib import Path
from collections import defaultdict
rad=math.pi/180
root=Path(__file__).parent
profiles=json.loads((root/'squat.json').read_text())
names={'IL_':'iliocostalis','LTp':'longissimus','MF_':'multifidus','rect_abd':'rectus','EO':'ext_obl','IO':'int_obl',
       'QL_':'ql','LD_':'lats','Ps_':'psoas_spinal','transverse_':'wall','diaphragm_':'dia','floor_proxy':'floor'}
post=['iliocostalis','longissimus','multifidus']
abs_=['rectus','ext_obl','int_obl']
ref={'ab':.15,'wall':30.}
pulse=[(0,0),(.1,0),(.11,1),(.19,1),(.2,0),(3.,0)]
def family(n):return next((v for k,v in names.items() if n.startswith(k)),None)
def zangle(m,s,b):
    return m.getBodySet().get(b).getTransformInGround(s).R().convertRotationToBodyFixedXYZ().get(2)
def position(m,s,b):
    return m.getBodySet().get(b).getPositionInGround(s)
def setpose(m,s,frame,flex,ratio):
    cs=m.getCoordinateSet()
    q={FE:-flex*rad/ratio,'pelvis_tilt':(flex-frame['pitch'])*rad}
    for side in ['r','l']:
        for k,v in [('hip_flexion',frame['hip']-flex),('knee_angle',frame['knee'])]:
            q[k+'_'+side]=v*rad
    # Assign all dependent coordinates through native assembly.
    for k,v in q.items():cs.get(k).setValue(s,v,False)
    m.assemble(s)
    m.realizeVelocity(s)
    assert abs(zangle(m,s,'torso')/rad+frame['pitch'])<1e-4
    assert abs((zangle(m,s,'torso')-zangle(m,s,'pelvis'))/rad+flex)<1e-4
def curve(seq):
    f=o.PiecewiseLinearFunction()
    for x,y in seq:f.addPoint(x,y)
    return f
def forces(back,ab,wall,counter,torque=0):
    return {**dict.fromkeys(post,back),**dict.fromkeys(abs_,ab),'ql':.05,'lats':.05,'psoas_spinal':.05,
            'wall':wall,'dia':wall*counter,'floor':wall*counter,'disturbance':-torque}

class Experiment:
    def __init__(self,path,frame,flex=0,drives=None,k=0,b=0,pressure=0,gain=0):
        self.frame=frame
        m=self.m=o.Model(str(path))
        m.set_assembly_accuracy(1e-10)
        m.setGravity(o.Vec3(0,-9.81,0))
        fs=m.updForceSet()
        for i in reversed(range(fs.getSize())):
            f=fs.get(i)
            if not family(f.getName()):fs.remove(i)
            elif o.Muscle.safeDownCast(f):
                o.Muscle.safeDownCast(f).set_ignore_activation_dynamics(True)
        s=m.initSystem()
        c=m.getCoordinateSet().get(FE)
        c.setValue(s,.001,True);m.realizePosition(s)
        ratio=self.ratio=(zangle(m,s,'torso')-zangle(m,s,'pelvis'))/.001
        setpose(m,s,frame,flex,ratio)
        from native_probe import top,bottom,sep
        self.d0=sep(m,s)
        hip=position(m,s,'femur_l')
        pt=o.Vec3(hip.get(0)+frame['x'],hip.get(1)+frame['y'],0)
        torso=m.getBodySet().get('torso')
        offset=m.getGround().findStationLocationInAnotherFrame(s,pt,torso)
        self.q0=-flex*rad/ratio
        self.counter=math.pi*.1/.3303
        # The 100 kg follows the thorax in a disturbance, so both gravitational
        # leverage and inertia vary with the body. Polar inertia about bar axis.
        bar=o.Body('bar',100,o.Vec3(0),o.Inertia(55,55,1))
        joint=o.WeldJoint('rack',torso,offset,o.Vec3(0),bar,o.Vec3(0),o.Vec3(0))
        m.addBody(bar);m.addJoint(joint)
        torque=o.TorqueActuator()
        torque.setName('pulse')
        torque.set_bodyA('torso');torque.set_bodyB('pelvis')
        torque.set_axis(o.Vec3(0,0,1));torque.set_torque_is_global(True)
        torque.setOptimalForce(1);m.addForce(torque)
        if pressure:
            f=o.ExpressionBasedPointToPointForce()
            f.setName('cavity')
            f.setBody1Name('torso');f.setBody2Name('pelvis')
            f.setPoint1(top);f.setPoint2(bottom)
            f.setExpression(f"-{pressure*math.pi*10}*exp({gain}*({self.d0}-d))")
            m.addForce(f)
        if k or b:
            # Optional sensitivity analysis, at a constant matched stiffness
            # and damping across conditions in global trunk-angle units.
            spring=o.SpringGeneralizedForce()
            spring.setName('sensitivity')
            spring.set_coordinate(FE);spring.set_rest_length(self.q0)
            spring.set_stiffness(k*ratio**2);spring.set_viscosity(b*ratio**2)
            m.addForce(spring)
        if drives is not None:
            ctrl=o.PrescribedController()
            for i in range(fs.getSize()):
                a=o.ScalarActuator.safeDownCast(fs.get(i))
                if not a:continue
                g=family(a.getName()) or 'disturbance'
                ctrl.addActuator(a)
                ctrl.prescribeControlForActuator(a.getName(),curve(drives[g]))
            m.addController(ctrl)
        self.s=s=m.initSystem()
        setpose(m,s,frame,flex,ratio)
        cs=m.getCoordinateSet()
        for i in range(cs.getSize()):
            c=cs.get(i)
            if not c.isConstrained(s) and c.getName()!=FE:c.setLocked(s,True)
        m.realizeVelocity(s)
        self.c=cs.get(FE)
        self.muscles=defaultdict(list)
        self.act=[]
        for i in range(fs.getSize()):
            a=o.ScalarActuator.safeDownCast(fs.get(i))
            if a:
                g=family(a.getName()) or 'disturbance'
                self.act.append((a,g))
                u=o.Muscle.safeDownCast(a)
                if u:self.muscles[g].append(u)
        assert abs(position(m,s,'bar').get(0)-position(m,s,'femur_l').get(0)-frame['x'])<1e-6
        assert abs(position(m,s,'bar').get(1)-position(m,s,'femur_l').get(1)-frame['y'])<1e-6
    def response(self,back,ab,wall,torque=0):
        s=self.s;m=self.m
        controls=o.Vector(m.getNumControls(),0.)
        vals=forces(back,ab,wall,self.counter,torque)
        for a,g in self.act:a.setControls(o.Vector(1,vals[g]),controls)
        m.setControls(s,controls)
        m.realizeAcceleration(s)
        return self.c.getAccelerationValue(s)*self.ratio
    def balance(self,ab,wall):
        a,b=[self.response(x,ab,wall) for x in [.01,.95]]
        x=.01-.94*a/(b-a)
        if not .01<=x<=1:return None
        assert abs(self.response(x,ab,wall))<1e-6
        return x
    def read(self,s):
        self.m.realizeAcceleration(s)
        f={k:sum(u.getActiveFiberForceAlongTendon(s) for u in us) for k,us in self.muscles.items()}
        for a,g in self.act:
            if g not in self.muscles:f[g]=f.get(g,0)+a.getActuation(s)
        return dict(t=s.getTime(),deg=-(self.c.getValue(s)-self.q0)*self.ratio/rad,
                    speed=-self.c.getSpeedValue(s)*self.ratio/rad,acc=-self.c.getAccelerationValue(s)*self.ratio,
                    **f)
    def run(self,end=1.5,dt=.01,maxdt=.005):
        m=self.m
        man=o.Manager(m)
        man.setPerformAnalyses(False);man.setWriteToStorage(False)
        man.setIntegratorAccuracy(1e-6);man.setIntegratorMaximumStepSize(maxdt)
        man.setIntegratorConstraintTolerance(1e-8)
        man.initialize(self.s)
        rows=[self.read(self.s)]
        for i in range(1,round(end/dt)+1):
            s=man.integrate(i*dt)
            rows.append(self.read(s))
            if abs(rows[-1]['deg'])>8:break
        return rows

def signals(base,counter,targets,amp=15,restore=.35):
    start=forces(base,**ref,counter=counter)
    mid=forces(**dict({'back':base,**ref},**targets),counter=counter)
    out={g:[(0,u),(.05,u),(.1,mid[g]),(restore,mid[g]),(restore+.05,u),(3.,u)] for g,u in start.items()}
    out['disturbance']=[(t,-amp*v) for t,v in pulse]
    return out

def linear(e,back,ab,wall,h=.001):
    s=e.s;c=e.c
    def acc(dx,dv,tq=0):
        c.setValue(s,e.q0+dx/e.ratio,True)
        c.setSpeedValue(s,dv/e.ratio)
        if dv:
            # Satisfy velocity constraints with the native coupler slopes.
            cs=e.m.getCoordinateSet()
            for i in range(e.m.getConstraintSet().getSize()):
                con=o.CoordinateCouplerConstraint.safeDownCast(e.m.getConstraintSet().get(i))
                if not con: continue
                names=con.getIndependentCoordinateNames()
                keys=[names.get(j) for j in range(names.getSize())]
                if FE not in keys:continue
                slope=con.getFunction().calcValue(o.Vector([float(n==FE) for n in keys]))
                cs.get(con.getDependentCoordinateName()).setSpeedValue(s,dv/e.ratio*slope)
        e.m.realizeVelocity(s)
        return e.response(back,ab,wall,tq)
    free=e.response(back,ab,wall)
    I=1/(free-e.response(back,ab,wall,1.))
    K=-I*(acc(h,0)-acc(-h,0))/(2*h)
    B=-I*(acc(0,h)-acc(0,-h))/(2*h)
    # reset all speeds
    for i in range(e.m.getCoordinateSet().getSize()):e.m.getCoordinateSet().get(i).setSpeedValue(s,0)
    acc(0,0)
    return dict(inertia=I,K=K,B=B,net_extension_Nm=I*free)
