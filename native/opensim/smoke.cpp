#include <Simbody.h>
#include <iostream>
using namespace SimTK;
int main(){
 MultibodySystem system;SimbodyMatterSubsystem matter(system);GeneralForceSubsystem forces(system);
 Force::Gravity gravity(forces,matter,-YAxis,9.81);
 Body::Rigid body(MassProperties(1.0,Vec3(0),Inertia(1)));
 MobilizedBody::Pin pin(matter.Ground(),Transform(),body,Transform(Vec3(1,0,0)));
 State state=system.realizeTopology();system.realize(state,Stage::Acceleration);
 std::cout << "pin acceleration " << pin.getUDot(state) << std::endl;
}
