// Native evaluation loop. One lane owns its mjData. No state writes
// between decisions except the excitation and MuJoCo's own integration.
#include <math.h>
#include <string.h>
#include <mujoco/mujoco.h>

_Static_assert(sizeof(mjtNum) == sizeof(double), "require double MuJoCo");
typedef void (*Stage)(const mjModel*, mjData*);
typedef struct {
  Stage step, forward, kinematics, comPos, collision;
  void (*contactForce)(const mjModel*, const mjData*, int, mjtNum*);
} Api;

typedef struct {
  double metrics[7], legs[6], excess[3], load[5][3];
} Frame;

int header_version(void) { return mjVERSION_HEADER; }
int frame_size(void) { return sizeof(Frame); }

// Process a block of held excitation. The model and record buffer are checked
// by the Python binding. A positive return is the number of ticks produced.
// Negative values denote invalid physics, never a normal termination.
static int advance_lane(const Api* api, const mjModel* m, mjData* d,
            const int* ids, const int* group, const double* origin,
            const double* u, double* states, Frame* out, int start, int ticks, int full) {
  if (m->opt.timestep != .002 || m->opt.integrator != mjINT_EULER) return -1;
  const int floor_id = ids[0], head = ids[1];
  const int* foot = ids + 2;
  const int* leg = ids + 6;
  const int flex = ids[12];
  const double deg = 180.0 / mjPI;
  for (int k = 0; k < m->nu; ++k)
    if (!(u[k] >= 0 && u[k] <= 1)) return -2;
  memcpy(d->ctrl, u, m->nu*sizeof(double));
  for (int t = start; t < start+ticks; ++t) {
    Frame* f = out + t;
    double excess[3] = {0,0,0};
    for (int sub = 0; sub < 5; ++sub) {
      api->step(m, d);
      for (int j = 0; j < m->njnt; ++j) {
        const int g = group[j];
        if (g < 0) continue;
        const double q = d->qpos[m->jnt_qposadr[j]];
        if (!isfinite(q)) return -3;
        const double lo = m->jnt_range[2*j] - q, hi = q - m->jnt_range[2*j+1];
        if (lo > excess[g]) excess[g] = lo;
        if (hi > excess[g]) excess[g] = hi;
      }
      double* load = f->load[sub];
      load[0] = load[1] = load[2] = 0;
      for (int j = 0; j < d->ncon; ++j) {
        const mjContact* c = d->contact + j;
        const int a = c->geom[0], b = c->geom[1];
        if (a != floor_id && b != floor_id) continue;
        const int other = a == floor_id ? b : a;
        if (other < 0 || other >= m->ngeom) return -4;
        const int body = m->geom_bodyid[other];
        const int k = (body == foot[0] || body == foot[1]) ? 0 :
                      (body == foot[2] || body == foot[3]) ? 1 : 2;
        double force[6];
        api->contactForce(m, d, j, force);
        const double* r = c->frame;
        const double z = force[0]*r[2] + force[1]*r[5] + force[2]*r[8];
        load[k] += a == floor_id ? z : -z;
      }
    }
    if (!isfinite(d->time) || fabs(d->time - (t+1)*.01) > 1e-7) return -5;
    // No integration here. The next mj_step always computes full dynamics.
    // The lean readout supplies exactly the pose, COM and ncon used below.
    if (full) {
      api->forward(m, d);
    } else {
      api->kinematics(m, d);
      api->comPos(m, d);
      api->collision(m, d);
    }
    for (int j = 0; j < mjNWARNING; ++j)
      if (d->warning[j].number) return -6;
    double* state = states + (t+1)*(m->nq+m->nv+m->na);
    memcpy(state, d->qpos, m->nq*sizeof(double));
    memcpy(state + m->nq, d->qvel, m->nv*sizeof(double));
    memcpy(state + m->nq + m->nv, d->act, m->na*sizeof(double));
    for (int j = 0; j < 3; ++j) {
      f->metrics[j] = (origin[j] - d->subtree_com[3+j])*1000;
      f->excess[j] = excess[j]*(j == 2 ? 1000 : deg);
    }
    double slip2 = 0;
    for (int j = 0; j < 4; ++j) {
      const double dx = d->xpos[3*foot[j]] - origin[3+2*j];
      const double dy = d->xpos[3*foot[j]+1] - origin[4+2*j];
      const double dist = dx*dx + dy*dy;
      if (dist > slip2) slip2 = dist;
    }
    f->metrics[3] = sqrt(slip2)*1000;
    f->metrics[4] = d->ncon;
    f->metrics[5] = d->qpos[flex]*deg;
    for (int j = 0; j < 6; ++j) f->legs[j] = d->qpos[leg[j]]*deg;
    f->metrics[6] = f->legs[1];
    // Same *safety* stop as validation.evaluate. The scoring prefix and the
    // actual attempt have different lengths. Never discard diagnostic tails.
    if (fabs(f->metrics[0]) > 200 || fabs(f->metrics[1]) > 200 ||
        d->xpos[3*head+2] < .7) return t+1;
  }
  return 0;
}

// Preserve the public scalar ABI. Always bind the call from the tile to a
// file-local symbol, independent of other libraries loaded in Python.
int advance(const Api* api, const mjModel* m, mjData* d,
            const int* ids, const int* group, const double* origin,
            const double* u, double* states, Frame* out, int start, int ticks, int full) {
  return advance_lane(api, m, d, ids, group, origin, u, states, out, start, ticks, full);
}

// This is a batch of independent mjData objects. Reduce Python transitions
// without changing any order of operations inside a physical lane.
typedef struct {
  const mjModel* model;
  mjData* data;
  const int *ids, *groups;
  const double* origin;
  double *states, *commands;
  Frame* frames;
} Slot;

int slot_size(void) { return sizeof(Slot); }

int advance_group(const Api* api, const Slot* slots, int count, int nu, int nx,
                  const double* inputs, double* observations, int* ended,
                  int period, int tick, int n, int full) {
  if (count < 1 || n < 1 || tick < 0 || n > period - tick) return -7;
  int alive = 0;
  for (int i = 0; i < count; ++i) {
    if (ended[i]) continue;
    const Slot* s = slots + i;
    const mjModel* m = s->model;
    if (m->nu != nu || m->nq + m->nv + m->na != nx) return -8;
    const double* cmd = inputs + i*nu;
    int end = advance_lane(api, m, s->data, s->ids, s->groups, s->origin,
                      cmd, s->states, s->frames, tick, n, full);
    if (end < 0) return end;
    if (end && (end <= tick || end > tick + n)) return -9;
    int stop = end ? end : tick + n;
    for (int j = tick; j < stop; ++j)
      memcpy(s->commands + j*nu, cmd, nu*sizeof(double));
    memcpy(observations + i*nx, s->states + stop*nx, nx*sizeof(double));
    if (end || stop == period) ended[i] = stop;
    else ++alive;
  }
  return alive;
}
