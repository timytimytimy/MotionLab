// Thin host bridge for DiffNeuSim 1.1.1 M416C-SRC. Caller validates both table hashes.
#include <cmath>
#include "soft/muscle.h"
using namespace js;
using namespace js::so3;
using namespace js::soft;
extern "C" void evaluate(const void **a, const double *q, double *length, double *arms) {
  MuscleTables<double> t{};
  int i=0;
#define TAKE(field) t.field = static_cast<decltype(t.field)>(a[i++])
  TAKE(site_off); TAKE(row_off); TAKE(row_dof); TAKE(jent_off); TAKE(jent_body);
  TAKE(jent_mask); TAKE(jent_slot); TAKE(site_body); TAKE(site_off3); TAKE(site_moving);
  TAKE(site_cdof_q); TAKE(site_slot); TAKE(site_coef); TAKE(body_jtype);
  TAKE(body_jaxis); TAKE(body_cpl_qadr); TAKE(body_cpl_coef);
#undef TAKE
  auto parent=static_cast<const int*>(a[i++]);
  auto type=static_cast<const int*>(a[i++]);
  auto addr=static_cast<const int*>(a[i++]);
  auto pos=static_cast<const double*>(a[i++]);
  auto rot=static_cast<const double*>(a[i++]);
  kin::Pose<double> pose[264]{};
  pose[0].q={1,0,0,0};
  for (int j=1;j<264;j++) {
    const auto &base=pose[parent[j]];
    const auto c=t.body_cpl_coef+5*j;
    int k=t.body_cpl_qadr[j];
    double angle=0;
    if (k>=0) for(int h=4;h>=0;--h) angle=angle*q[k]+c[h];
    const auto axis=t.body_jaxis+3*j;
    Quat<double> R;
    Vec3<double> v;
    kin::joint_transform(static_cast<kin::JointType>(type[j]),{axis[0],axis[1],axis[2]},k<0?q+addr[j]:&angle,R,v);
    auto r=rot+4*j;
    Quat<double> Q{r[0],r[1],r[2],r[3]};
    auto p=pos+3*j;
    Vec3<double> offset{p[0],p[1],p[2]};
    pose[j].q=quat_normalize(quat_mul(base.q,quat_mul(Q,R)));
    pose[j].p=add(base.p,quat_rotate(base.q,add(offset,quat_rotate(Q,v))));
  }
  gpu::ModelView<gpu::MVShared> view(0);
  for(int m=0;m<416;m++){
    Vec3<double> p[12],g[12];
    int n;
    double row[8];
    length[m]=muscle_path<12,double>(t,view,pose,q,m,p,n);
    muscle_path_grad<12,double>(p,n,g);
    int nd=muscle_row<12,8,double>(t,view,pose,q,m,p,g,n,row);
    for(int j=0;j<nd;j++) arms[m*77+t.row_dof[t.row_off[m]+j]]=-row[j];
  }
}

template <class Activation>
static void solve_fibers(const void **a, const double *length, const double *prev, Activation input,
                      double dt, double *next, double *force, double *residual) {
  MuscleTables<double> t{};
  int i=0;
#define TAKE(field) t.field = static_cast<decltype(t.field)>(a[i++])
  TAKE(fmax); TAKE(lopt); TAKE(lslack); TAKE(vmax); TAKE(beta); TAKE(rigid);
  TAKE(mset); TAKE(pen_h); TAKE(lce_min); TAKE(pfl_a); TAKE(pfl_b); TAKE(pfl_curve);
  TAKE(mc_i); TAKE(mc_f); TAKE(mc_knot); TAKE(mc_sinmax);
#undef TAKE
  t.law=kLawMillard; t.nmset=7; t.ncurve=100;
  gpu::ModelView<gpu::MVShared> view(0);
  for(int m=0;m<416;m++){
    const double activation=input(m);
    auto p=millard_par<double>(t,view,m);
    next[m]=millard_fiber<double>(t,length[m],prev[m],activation,dt,p,40,1e-12,force+m);
    residual[m]=p.rigid ? 0 : millard_eval<double>(t,next[m],length[m],prev[m],activation,dt,p).R;
  }
}

extern "C" void fiber(const void **a, const double *length, const double *prev, double activation,
                 double dt, double *next, double *force, double *residual) {
  solve_fibers(a,length,prev,[activation](int i){return activation;},dt,next,force,residual);
}

extern "C" void fiber_vector(const void **a, const double *length, const double *prev, const double *activation,
                 double dt, double *next, double *force, double *residual) {
  solve_fibers(a,length,prev,[activation](int i){return activation[i];},dt,next,force,residual);
}

extern "C" void law_at_rest(const void **a, int m, double fiber, double length, double *out) {
  MuscleTables<double> t{};
  int i=0;
#define TAKE(field) t.field = static_cast<decltype(t.field)>(a[i++])
  TAKE(fmax); TAKE(lopt); TAKE(lslack); TAKE(vmax); TAKE(beta); TAKE(rigid);
  TAKE(mset); TAKE(pen_h); TAKE(lce_min); TAKE(pfl_a); TAKE(pfl_b); TAKE(pfl_curve);
  TAKE(mc_i); TAKE(mc_f); TAKE(mc_knot); TAKE(mc_sinmax);
#undef TAKE
  t.law=kLawMillard; t.nmset=7; t.ncurve=100;
  gpu::ModelView<gpu::MVShared> view(0);

  auto p=millard_par<double>(t,view,m);
  auto e=millard_eval<double>(t,fiber,length,fiber,0.01,0.001,p);
  out[0]=e.f_pe;
  out[1]=e.f_se;
  out[2]=e.f_l;
}
