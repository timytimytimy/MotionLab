"""Nonuniform timestamps, analytic moments vs Python OpenSim inverse dynamics."""
import opensim as o
import math
o.Logger.setLevelString('error')
times=[0,.029,.074,.114,.141,.184,.23]
angles=[.2+t+1.25*t*t for t in times]
for length in [.22,.25,.28]:
    m=o.Model()
    m.setGravity(o.Vec3(0,-9.81,0))
    mass=6.
    b=o.Body('load',mass,o.Vec3(length,0,0),o.Inertia(.012,.012,.012))
    j=o.PinJoint('elbow',m.getGround(),b)
    m.addBody(b)
    m.addJoint(j)
    s=m.initSystem()
    solver=o.InverseDynamicsSolver(m)
    for i,t in enumerate(times):
        k=max(1,min(i,len(times)-2))
        u,v,w=times[k-1:k+2]
        x,y,z=angles[k-1:k+2]
        a=2*((z-y)/(w-v)-(y-x)/(v-u))/(w-u)
        j.updCoordinate().setValue(s,angles[i])
        j.updCoordinate().setSpeedValue(s,1+2.5*t)
        m.realizeVelocity(s)
        tau=solver.solve(s,o.Vector(1,a)).get(0)
        err=tau-(mass*length*9.81*math.cos(angles[i])+(.012+mass*length**2)*2.5)
        assert abs(err)<1e-8,err
    print(length,'m',round(tau,5),'Nm')
