// MotionLab OpenSim quasi-static adapter. One model per worker.
#include <emscripten.h>
#include <OpenSim/Common/RegisterTypes_osimCommon.h>
#include <OpenSim/Simulation/RegisterTypes_osimSimulation.h>
#include <OpenSim/Actuators/RegisterTypes_osimActuators.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <OpenSim/Simulation/Model/PrescribedForce.h>
#include <OpenSim/Actuators/Millard2012EquilibriumMuscle.h>
#include <OpenSim/Common/Constant.h>
#include <OpenSim/Simulation/Model/Marker.h>
#include <OpenSim/Simulation/SimbodyEngine/Joint.h>
#include <OpenSim/Simulation/SimbodyEngine/Coordinate.h>
using namespace OpenSim;
using SimTK::Vec3;
#include <fstream>
#include <vector>
#include <string>
using namespace OpenSim;
using SimTK::Vec3;
using SimTK::Vector;
using Names=std::vector<std::string>;
static Model *rig,*model;
static SimTK::State *kin,*dyn;
static std::vector<PrescribedForce*> loads;
static std::vector<double> dataBuf,capacity,passive;
static Names coords,muscles,controls,joints,markers;
static std::vector<int> freeIndices;
static std::string reaction;
static int seq=0,n,m,d,width;
static void store(double*& out,const Vec3& p){for(int i=0;i<3;i++)*out++=p[i];}
static void check(bool ok){if(!ok)throw std::runtime_error("Invalid model contract");}
static Names names(std::istream& f) {
    int count=0; f>>count;check(f.good()&&count>=0&&count<=4096);
    Names result(count);
    for(auto& x:result){f>>x;check(!x.empty());}
    return result;
}
static void initialize(){
    check(!rig);
    std::ifstream input("model.spec");
    double x,y,z;input>>x>>y>>z>>reaction;
    coords=names(input);muscles=names(input);controls=names(input);
    joints=names(input);markers=names(input);
    auto bodies=names(input);
    for(auto& name:names(input)){
        auto it=std::find(coords.begin(),coords.end(),name);
        check(it!=coords.end());freeIndices.push_back(it-coords.begin());
    }
    n=coords.size();m=muscles.size();d=m+controls.size();width=n+(reaction=="-"?0:3);
    check(n&&m&&(markers.empty()||(markers.size()==3&&reaction!="-")));
    dataBuf.resize(std::max<size_t>({size_t(3*n),size_t(n+3*joints.size()),size_t(n+6*bodies.size()+m),size_t(4+m+width*(d+1))}));
    capacity.resize(m);passive.resize(m);
    RegisterTypes_osimCommon();RegisterTypes_osimSimulation();RegisterTypes_osimActuators();
    Logger::setLevelString("error");
    rig=new Model("model.osim");
    rig->setGravity(Vec3(x,y,z));kin=&rig->initSystem();
    model=new Model("model.osim");
    model->setGravity(Vec3(x,y,z));
    for(auto& name:bodies){
        auto load=new PrescribedForce();
        load->setName("external_"+std::to_string(loads.size()));load->setBodyName("/bodyset/"+name);
        load->setForceIsInGlobalFrame(true);load->setPointIsInGlobalFrame(true);
        load->setForceFunctions(new Constant(0),new Constant(0),new Constant(0));
        load->setPointFunctions(new Constant(0),new Constant(0),new Constant(0));
        model->addForce(load);loads.push_back(load);
    }
    check(model->getMuscles().getSize()==m&&rig->getCoordinateSet().getSize()==n);
    for(int i=0;i<m;i++){
        auto& muscle=model->updMuscles().get(i);
        check(muscle.getName()==muscles[i]);
        muscle.set_ignore_tendon_compliance(true);muscle.set_ignore_activation_dynamics(true);
    }
    model->finalizeConnections();dyn=&model->initSystem();
    for(int i=0;i<m;i++)model->getMuscles().get(i).overrideActuation(*dyn,true);
    for(auto& name:controls)check(model->getActuators().get(name).numControls()==1);
    for(int i=0;i<n;i++){
        auto& c=rig->getCoordinateSet().get(i);check(c.getName()==coords[i]);
        dataBuf[i]=c.getDefaultValue();dataBuf[i+n]=c.getRangeMin();dataBuf[i+2*n]=c.getRangeMax();
    }
}
static void pose(bool assemble){
    auto set=[](int i){rig->getCoordinateSet().get(i).setValue(*kin,dataBuf[i],false);};
    if(assemble){for(int i=0;i<n;i++)set(i);rig->assemble(*kin);}
    else for(int i:freeIndices)set(i);
    rig->realizePosition(*kin);
    double *out=dataBuf.data();
    for(auto& name:joints)store(out,rig->getJointSet().get(name).getChildFrame().getPositionInGround(*kin));
    for(int i=0;i<n;i++)*out++=rig->getCoordinateSet().get(i).getValue(*kin);
}
static void apply(const double* x,double* out){
    Vector u=model->getControls(*dyn);
    for(int i=0;i<m;i++)model->getMuscles().get(i).setOverrideActuation(*dyn,passive[i]+capacity[i]*x[i]);
    for(int i=m;i<d;i++)model->getActuators().get(controls[i-m]).setControls(Vector(1,x[i]),u);
    model->realizeVelocity(*dyn);model->setControls(*dyn,u);model->realizeAcceleration(*dyn);
    for(int i=0;i<n;i++)*out++=model->getCoordinateSet().get(i).getAccelerationValue(*dyn);
    if(reaction!="-")store(out,model->getJointSet().get(reaction).calcReactionOnParentExpressedInGround(*dyn)[1]);
}
static void systemAt(){
    dyn->setTime(++seq);
    for(int i=0;i<n;i++){
        auto& c=model->getCoordinateSet().get(i);
        c.setValue(*dyn,dataBuf[i],false);c.setSpeedValue(*dyn,0);
    }
    int j=n;
    for(auto load:loads){
        for(int i=0;i<3;i++)dynamic_cast<Constant&>(load->updPointFunctions().get(i)).setValue(dataBuf[j++]);
        for(int i=0;i<3;i++)dynamic_cast<Constant&>(load->updForceFunctions().get(i)).setValue(dataBuf[j++]);
    }
    model->assemble(*dyn);model->equilibrateMuscles(*dyn);model->realizeVelocity(*dyn);
    for(int i=0;i<m;i++){
        auto& muscle=model->getMuscles().get(i);
        double scale=muscle.getMaxIsometricForce()*muscle.getCosPennationAngle(*dyn);
        capacity[i]=dataBuf[j++]*scale*muscle.getActiveForceLengthMultiplier(*dyn)*muscle.getForceVelocityMultiplier(*dyn);
        passive[i]=scale*muscle.getPassiveForceMultiplier(*dyn);
    }
    double* out=dataBuf.data();
    if(!markers.empty()){
        auto pt=[](int i){return model->getMarkerSet().get(markers[i]).getLocationInGround(*dyn);};
        Vec3 a=pt(0)-pt(1),b=pt(2)-pt(1);
        store(out,a/a.norm());*out++=SimTK::dot(a,b)/(a.norm()*b.norm());
    }
    for(double c:capacity)*out++=c;
    std::vector<double> x(d);
    for(int k=-1;k<d;k++){
        if(k>=0)x[k]=1;
        apply(x.data(),out);out+=width;
        if(k>=0)x[k]=0;
    }
}
extern "C" EMSCRIPTEN_KEEPALIVE double* bufferML(){return dataBuf.data();}
extern "C" EMSCRIPTEN_KEEPALIVE int callML(int op){
    try{
        if(!op)initialize();
        else if(op==1||op==2)pose(op==1);
        else if(op==3)systemAt();
        else if(op==4)apply(dataBuf.data(),dataBuf.data());
        else return 3;
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"OpenSim: %s\n",e.what());return 1;}
    catch(...){return 2;}
}
