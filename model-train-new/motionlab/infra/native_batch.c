// One independent mjData per lane. The caller owns every buffer, including the
// MuJoCo model. Resolve functions from the same shared library as Python.
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "double precision is required");

typedef struct {
  void (*step)(const mjModel*, mjData*);
  void (*forward)(const mjModel*, mjData*);
  void (*contactForce)(const mjModel*, const mjData*, int, mjtNum*);
  void (*kinematics)(const mjModel*, mjData*);
  void (*comPos)(const mjModel*, mjData*);
  void (*comVel)(const mjModel*, mjData*);
  void (*subtreeVel)(const mjModel*, mjData*);
  mjData* (*copyData)(mjData*, const mjModel*, const mjData*);
} Physics;

int header_version(void) { return mjVERSION_HEADER; }

static int advance_tick(const Physics *api, const mjModel *m, mjData *d,
                        const int *groups, int floor_id, const double *command,
                        double *loads, const int *joints, int count, double *margin,
                        double *joint_trace) {
    const double before = d->time;
    double clearance = INFINITY;
    memcpy(d->ctrl, command, m->nu * sizeof(double));
    for (int t = 0; t < 5; ++t) {
      api->step(m, d);
      for (int k = 0; k < count; ++k) {
        const int j = joints[k];
        const double q = d->qpos[m->jnt_qposadr[j]];
        if (joint_trace) joint_trace[(t)*count+k] = q;
        if (!isfinite(q)) return 0;
        const double lo = q - m->jnt_range[2*j];
        const double hi = m->jnt_range[2*j+1] - q;
        if (lo < clearance) clearance = lo;
        if (hi < clearance) clearance = hi;
      }
      double *load = loads + t * 3;
      for (int j = 0; j < d->ncon; ++j) {
        const mjContact *contact = d->contact + j;
        const int a = contact->geom[0], b = contact->geom[1];
        if (a != floor_id && b != floor_id) continue;
        const int other = a == floor_id ? b : a;
        const int group = other < 0 ? 2 : groups[m->geom_bodyid[other]];
        double force[6];
        api->contactForce(m, d, j, force);
        const double *r = contact->frame;
        const double z = force[0]*r[2] + force[1]*r[5] + force[2]*r[8];
        load[group] += a == floor_id ? z : -z;
      }
    }
    if (count) *margin = clearance;
    if (!isfinite(d->time) || fabs(d->time - before - 0.01) > 1e-8) return 0;
    for (int j = 0; j < mjNWARNING; ++j)
      if (d->warning[j].number) return 0;
    return 1;
}

int integrate(const Physics *api, const mjModel *const *models, mjData *const *ds,
              const int *groups, int floor_id, const double *commands,
              double *loads, int begin, int end, const int *joints,
              int count, double *margin, double *joint_trace, const int *indices) {
  for (int kslot = begin; kslot < end; ++kslot) {
    const int i = indices ? indices[kslot] : kslot;
    const mjModel *m = models[i];
    mjData *d = ds[i];
    if (!advance_tick(api, m, d, groups, floor_id, commands + i * m->nu,
                      loads + 15*i, joints, count, margin + i,
                      joint_trace ? joint_trace + 5*i*count : NULL)) return i;
    api->forward(m, d);
  }
  return -1;
}

// Evaluate all commands of one window per lane before returning to Python.
// Only sample kinematic values and velocities requested by the caller.
// No extra integration. The next mj_step always recomputes full dynamics.
int ml_window(const Physics *api, const mjModel *const *models, mjData *const *ds,
              const mjData *const *sources, const int *groups, int floor,
              const int *joints, int count, const int *layout, int stride,
              const double *commands, int lanes, const int *schedule, int ticks,
              const int *indices, int begin, int end, double *records) {
  const int nq = layout[0], nv = layout[1], nb = layout[2], root = layout[3];
  const int *qi = layout+4, *vi = qi+nq, *ids = vi+nv;
  if (stride != nq+nv+6+3*nb+16) return lanes;
  for (int slot=begin; slot<end; ++slot) {
    const int i=indices[slot];
    const mjModel *m=models[i];
    mjData *d=ds[i];
    if (sources && !api->copyData(d,m,sources[i])) return i;
    for (int t=0; t<ticks; ++t) {
      const double *cmd=commands+((size_t)schedule[t]*lanes+i)*m->nu;
      double *row=records+((size_t)i*ticks+t)*stride;
      double *load=row+stride-16;
      load[15]=INFINITY;
      if (!advance_tick(api,m,d,groups,floor,cmd,load,joints,count,load+15,NULL))
        return i;
      api->kinematics(m,d);
      api->comPos(m,d);
      api->comVel(m,d);
      api->subtreeVel(m,d);
      for (int j=0; j<nq; ++j) *row++=d->qpos[qi[j]];
      for (int j=0; j<nv; ++j) *row++=d->qvel[vi[j]];
      memcpy(row,d->subtree_com+3*root,3*sizeof(double)); row+=3;
      memcpy(row,d->subtree_linvel+3*root,3*sizeof(double)); row+=3;
      for (int j=0; j<nb; ++j) {
        memcpy(row,d->xpos+3*ids[j],3*sizeof(double)); row+=3;
      }
      for (int j=0; j<mjNWARNING; ++j) if (d->warning[j].number) return i;
    }
  }
  return -1;
}
