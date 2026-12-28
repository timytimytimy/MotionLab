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
} Physics;

int header_version(void) { return mjVERSION_HEADER; }

int integrate(const Physics *api, const mjModel *const *models, mjData *const *ds,
              const int *groups, int floor_id, const double *commands,
              double *loads, int begin, int end, const int *joints,
              int count, double *margin, double *joint_trace, const int *indices) {
  for (int kslot = begin; kslot < end; ++kslot) {
    const int i = indices ? indices[kslot] : kslot;
    const mjModel *m = models[i];
    mjData *d = ds[i];
    const double before = d->time;
    double clearance = INFINITY;
    memcpy(d->ctrl, commands + i * m->nu, m->nu * sizeof(double));
    for (int t = 0; t < 5; ++t) {
      api->step(m, d);
      for (int k = 0; k < count; ++k) {
        const int j = joints[k];
        const double q = d->qpos[m->jnt_qposadr[j]];
        if (joint_trace) joint_trace[(5*i+t)*count+k] = q;
        const double lo = q - m->jnt_range[2*j];
        const double hi = m->jnt_range[2*j+1] - q;
        if (lo < clearance) clearance = lo;
        if (hi < clearance) clearance = hi;
      }
      double *load = loads + (5 * i + t) * 3;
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
    if (count) margin[i] = clearance;
    if (!isfinite(d->time) || fabs(d->time - before - 0.01) > 1e-8) return i;
    for (int j = 0; j < mjNWARNING; ++j)
      if (d->warning[j].number) return i;
    api->forward(m, d);
  }
  return -1;
}
