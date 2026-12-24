"""MotionLab research only. OpenSim 4.6 in-process, no new web solver."""
import math
from pathlib import Path
import opensim as os
os.Logger.setLevelString('error')
FE = 'L5_S1_Flex_Ext'
D, P, R = 'diaphragm_down', 'floor_down', 'hemi_wall_excursion'
radius = .10  # reference cylinder, m; not a subject fit
top = os.Vec3(.051, .19, 0)
bottom = os.Vec3(-.043, -.045, 0)

def sep(m,s):
    b = m.getBodySet()
    a = b.get('torso').findStationLocationInGround(s,top)
    p = b.get('pelvis').findStationLocationInGround(s,bottom)
    return math.dist([a.get(i) for i in range(3)],[p.get(i) for i in range(3)])

def setq(m,s,k,x):
    m.getCoordinateSet().get(k).setValue(s,x,True)
    m.realizePosition(s)

def slider(m,name,parent,pos,angle):
    v=os.Vec3
    body=os.Body(name+'_surface',.01,v(0),os.Inertia(.00001))
    j=os.SliderJoint(name+'_joint',m.getBodySet().get(parent),pos,v(0,0,angle),
                     body,v(0),v(0))
    c=j.updCoordinate()
    c.setName(name)
    c.setRangeMin(-.02)
    c.setRangeMax(.02)
    m.addBody(body)
    m.addJoint(j)
    return body,c

def actuator(name):
    a=os.PathActuator()
    a.setName(name)
    a.setOptimalForce(1)
    a.setMinControl(0)
    return a

def build(source,out):
    m=os.Model(str(source))
    s=m.initSystem()
    m.realizePosition(s)
    h=sep(m,s)
    eps=1.e-5
    setq(m,s,FE,eps)
    plus=sep(m,s)
    setq(m,s,FE,-eps)
    dh=(plus-sep(m,s))/(2*eps)
    # Native kinematic constraint. First variation of pi*r^2*h = const.
    # half-circumference excursion = k*(D-P-dh*FE). Polynomial ordering is constant,last,...,first.
    k=math.pi*radius/(2*h)
    del s,m
    m=os.Model(str(source))
    m.setName('MotionLab_native_feasibility_only')
    dia,_=slider(m,D,'torso',top,-math.pi/2)
    pf,_=slider(m,P,'pelvis',bottom,-math.pi/2)
    wall,_=slider(m,R,'Abdomen',os.Vec3(0),0)
    c=os.CoordinateCouplerConstraint()
    c.setName('abdominal_volume_linearized')
    inputs=os.ArrayStr()
    for n in [D,P,FE]: inputs.append(n)
    c.setIndependentCoordinateNames(inputs)
    c.setDependentCoordinateName(R)
    c.setFunction(os.MultivariatePolynomialFunction(os.Vector([0.,-k*dh,-k,k]),3,1))
    m.addConstraint(c)
    # Reduced action lines: shortening diaphragm pulls caudally, whereas
    # a shortening pelvic sling pulls cranially. No Hill parameters invented.
    for name,parent,pos,child in [
        ('diaphragm_proxy','torso',os.Vec3(.051,.09,0),dia),
        ('floor_proxy','pelvis',os.Vec3(-.043,.055,0),pf)]:
        a=actuator(name)
        a.addNewPathPoint('base',m.getBodySet().get(parent),pos)
        a.addNewPathPoint('moving',child,os.Vec3(0))
        m.addForce(a)
    for side,sign in [('r',1),('l',-1)]:
        a=actuator('transverse_proxy_'+side)
        # Unrolled hemi-circumference. A real mobile endpoint transmits
        # reaction through the native joint, without a moving-point surrogate.
        a.addNewPathPoint('base',m.getBodySet().get('Abdomen'),os.Vec3(-math.pi*radius,0,sign*.002))
        a.addNewPathPoint('moving',wall,os.Vec3(0,0,sign*.002))
        m.addForce(a)
    m.initSystem()
    m.printToXML(str(out))
    return h,dh

if __name__=='__main__':
    import sys
    print(build(sys.argv[1],sys.argv[2]))
