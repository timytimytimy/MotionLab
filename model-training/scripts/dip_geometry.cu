// Same FP64 implementation for CPU parity tests and CUDA execution.
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FN __device__ inline
#else
#define FN inline
#endif
namespace ml {
struct V {
  double x, y, z;
};
struct Pose {
  V p, a, b, c;
};
FN V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN V operator*(V a, double k) { return {a.x * k, a.y * k, a.z * k}; }
FN double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
FN double norm(V a) { return sqrt(dot(a, a)); }
FN V unit(V a) { return a * (1. / fmax(norm(a), 1.e-30)); }
FN V rot(Pose t, V p) { return t.a * p.x + t.b * p.y + t.c * p.z; }
FN V apply(Pose t, V p) { return t.p + rot(t, p); }
FN V load(const double *a) { return {a[0], a[1], a[2]}; }
FN Pose pose(const double *a) {
  return {load(a), load(a + 3), load(a + 6), load(a + 9)};
}
FN Pose compose(Pose x, Pose y) {
  return {apply(x, y.p), rot(x, y.a), rot(x, y.b), rot(x, y.c)};
}
FN V spin(V n, V v, double s, double c) {
  return v * c + cross(n, v) * s + n * ((1 - c) * dot(v, n));
}
FN Pose local(const double *model, const double *q, int id) {
  const double *b = model + id * 16;
  Pose t = pose(b);
  if (id == 1) {
    V v = load(q + 4);
    Pose r = {load(q), {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    r.a = r.a + cross(v, r.a * q[3] + cross(v, r.a)) * 2;
    r.b = r.b + cross(v, r.b * q[3] + cross(v, r.b)) * 2;
    r.c = r.c + cross(v, r.c * q[3] + cross(v, r.c)) * 2;
    return r;
  }
  for (int j = int(b[13]); j < int(b[14]); ++j) {
    const double *spec = model + 102 * 16 + 8 * j;
    V axis = rot(t, load(spec));
    double x = q[int(spec[6])];
    if (spec[7] == 2)
      t.p = t.p + axis * x;
    else {
      V center = load(spec + 3), p = apply(t, center);
      double s = sin(x), c = cos(x);
      t.a = spin(axis, t.a, s, c);
      t.b = spin(axis, t.b, s, c);
      t.c = spin(axis, t.c, s, c);
      t.p = p - rot(t, center);
    }
  }
  return t;
}
FN void fk(const double *model, const double *q, Pose *poses, int id) {
  Pose t = local(model, q, id);
  for (int k = int(model[16 * id + 12]); k > 0; k = int(model[16 * k + 12]))
    t = compose(local(model, q, k), t);
  poses[id] = t;
}
FN void twist(const double *model, const double *q, const Pose *poses, V *axis,
              int id) {
  const double *b = model + 16 * id;
  if (id == 1) {
    for (int k = 0; k < 3; k++) {
      axis[2 * k] = {};
      axis[2 * k + 1] = {double(k == 0), double(k == 1), double(k == 2)};
      V a = k == 0 ? poses[1].a : (k == 1 ? poses[1].b : poses[1].c);
      axis[6 + 2 * k] = a;
      axis[7 + 2 * k] = cross(poses[1].p, a);
    }
    return;
  }
  Pose t = compose(poses[int(b[12])], pose(b));
  for (int j = int(b[13]); j < int(b[14]); ++j) {
    const double *spec = model + 102 * 16 + j * 8;
    int k = 2 * (int(spec[6]) - 1);
    V a = rot(t, load(spec));
    double x = q[int(spec[6])];
    if (spec[7] == 2) {
      axis[k] = {};
      axis[k + 1] = a;
      t.p = t.p + a * x;
    } else {
      V center = load(spec + 3), p = apply(t, center);
      axis[k] = a;
      axis[k + 1] = cross(p, a);
      double s = sin(x), c = cos(x);
      t.a = spin(a, t.a, s, c);
      t.b = spin(a, t.b, s, c);
      t.c = spin(a, t.c, s, c);
      t.p = p - rot(t, center);
    }
  }
}
// Tangency construction in the wrap plane, with helical arc on cylinders.
FN double wrap(V p, V q, V center, V z, V side, double r, bool cylinder,
               bool has, V &a, V &b) {
  V x = p - center, y = q - center;
  if (!cylinder)
    z = unit(cross(x, y));
  double h = dot(x, z), k = dot(y, z);
  x = x - z * h;
  y = y - z * k;
  double l = norm(x), m = norm(y);
  if (l <= r || m <= r)
    return -1;
  V diff = y - x;
  double dd = dot(diff, diff);
  if (dd < 1e-15)
    return -1;
  V near = x + diff * fmin(1., fmax(0., -dot(diff, x) / dd));
  double arc = 0;
  if (has && norm(side) < r) {
    if (norm(near) <= r)
      return -1;
    double u = r / l, v = r / m,
           angle = acos(fmin(1., fmax(-1., dot(x, y) / (l * m))));
    double t = 1 - 1e-7;
    a = unit(x + y) * r;
    for (int i = 0; i < 20; i++) {
      double f = asin(t * u) + asin(t * v) - 2 * asin(t) + angle;
      if (fabs(f) < 1e-6) {
        bool pos = dot(cross(x, y), z) > 0;
        double th = asin(t) - asin((pos ? u : v) * t);
        a = spin(z, unit(pos ? x : y), sin(th), cos(th)) * r;
        break;
      }
      if (f > 0)
        break;
      t -= f / (u / sqrt(1 - t * t * u * u) + v / sqrt(1 - t * t * v * v) -
                2 / sqrt(1 - t * t));
    }
    b = a;
  } else {
    if (norm(near) > r && (!has || dot(near, side) >= 0))
      return -1;
    double best = -1e20;
    for (int sign = -1; sign <= 1; sign += 2) {
      V s =
          (x * r + cross(z, x) * (sign * sqrt(l * l - r * r))) * (r / (l * l));
      V t =
          (y * r - cross(z, y) * (sign * sqrt(m * m - r * r))) * (r / (m * m));
      V u = s - x, v = t - y;
      double det = dot(cross(u, v), z);
      if (fabs(det) > 1e-20) {
        double alpha = dot(cross(diff, v), z) / det,
               beta = dot(cross(diff, u), z) / det;
        if (alpha >= 0 && beta >= 0 && alpha <= 1 && beta <= 1)
          continue;
      }
      double quality = has ? dot(unit(s + t), side) : -dot(s - t, s - t);
      if (quality >= best) {
        best = quality;
        a = s;
        b = t;
        double angle = acos(fmin(1., fmax(-1., dot(unit(a), unit(b)))));
        if (sign * dot(cross(a, b), z) < 0)
          angle = 6.283185307179586 - angle;
        arc = r * angle;
      }
    }
    if (best < -1e19)
      return -1;
  }
  double L = norm(x - a), R = norm(y - b);
  double slope = (k - h) / fmax(1e-30, L + R + arc);
  a = center + a + z * (h + L * slope);
  b = center + b + z * (k - R * slope);
  return arc * sqrt(1 + slope * slope);
}
// The two ends of a straight segment exert opposite collinear forces.
// Shared upstream twists cancel, including the two halves of a wrap.
FN int common(const double *model, int a, int b) {
  while (a != b) {
    if (a > b)
      a = int(model[a * 16 + 12]);
    else
      b = int(model[b * 16 + 12]);
  }
  return a;
}
FN void moment(const double *model, const V *axis, int body, V point, V dir,
               double *row, int stop) {
  V torque = cross(point, dir);
  while (body > 1 && body != stop) {
    const double *b = model + body * 16;
    for (int j = int(b[13]); j < int(b[14]); ++j) {
      int i = int(model[102 * 16 + 8 * j + 6]) - 1;
      row[i] += dot(axis[2 * i], torque) + dot(axis[2 * i + 1], dir);
    }
    body = int(b[12]);
  }
}
FN void path(const double *model, const double *routes, const double *q,
             const Pose *poses, const V *axis, double *out, int id) {
  double *row = out + 136 * id;
  const double *meta = routes + 2 * id;
  V last = {}, deriv = {};
  int parent = 0, coord = -1;
  double total = 0;
  const double *obstacle = nullptr;
  for (int j = int(meta[0]); j < int(meta[1]); ++j) {
    const double *p = routes + 876 + 32 * j;
    int body = int(p[0]);
    if (p[1] > 3) {
      obstacle = p;
      continue;
    }
    V pt = load(p + 2), gradient = {};
    int index = int(p[5]);
    if (index >= 0) {
      double angle = q[index];
      int interval = (angle >= p[6]) + (angle >= p[7]);
      const double *c = p + 8 + 8 * interval;
      double t = angle - c[0];
      pt = {c[1] + c[2] * t, c[3] + c[4] * t, c[5] + t * (c[6] + t * c[7])};
      gradient = rot(poses[body], {c[2], c[4], c[6] + 2 * t * c[7]});
    }
    V next = apply(poses[body], pt);
    if (j != int(meta[0])) {
      V a = next, b = last;
      double arc = -1;
      int owner = 0;
      if (obstacle) {
        owner = int(obstacle[0]);
        Pose g = poses[owner];
        V center = apply(g, load(obstacle + 2));
        int sid = int(obstacle[9]);
        V side =
            sid >= 0 ? apply(poses[sid], load(obstacle + 10)) - center : V{};
        arc = wrap(last, next, center, rot(g, load(obstacle + 5)), side,
                   obstacle[8], obstacle[1] == 5, sid >= 0, a, b);
        if (arc < 0) {
          a = next;
          b = last;
        }
      }
      V u = unit(a - last), v = unit(next - b);
      total += norm(a - last);
      int left = common(model, parent, arc >= 0 ? owner : body);
      int right = arc >= 0 ? common(model, body, owner) : left;
      if (arc >= 0) {
        total += arc + norm(next - b);
        moment(model, axis, owner, a, u * (-1), row, left);
        moment(model, axis, owner, b, v, row, right);
      }
      moment(model, axis, parent, last, u, row, left);
      moment(model, axis, body, next, v * (-1), row, right);
      if (coord >= 0)
        row[coord - 1] += dot(deriv, u);
      if (index >= 0)
        row[index - 1] -= dot(gradient, v);
    }
    last = next;
    parent = body;
    coord = index;
    deriv = gradient;
    obstacle = nullptr;
  }
  row[135] = total;
}
#ifdef __CUDACC__
__global__ void geometry(int phase, int n, const double *m, const double *r,
                         const double *q, Pose *p, V *a, double *y) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int count = phase == 2 ? 438 : 102;
  if (id >= n * count)
    return;
  // Neighboring threads follow the same anatomical path across independent
  // worlds. Only the work assignment changes. Preserve the per-route reduction
  // order.
  int w = id % n;
  int route = id / n;
  q += 136 * w;
  p += 102 * w;
  a += 270 * w;
  if (r)
    y += 438 * 136 * w;
  if (phase == 0)
    fk(m, q, p, route);
  if (phase == 1)
    twist(m, q, p, a, route);
  if (phase == 2)
    path(m, r, q, p, a, y, route);
}
#endif
extern "C" int evaluate_paths(void *stream, int n, const double *m,
                              const double *r, const double *q, Pose *p, V *a,
                              double *y) {
#ifdef __CUDACC__
  for (int phase = 0; phase < (r ? 3 : 1); phase++) {
    int count = phase == 2 ? 438 : 102;
    geometry<<<(count * n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(
        phase, n, m, r, q, p, a, y);
  }
  return cudaGetLastError();
#else
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < 102; j++)
      fk(m, q, p, j);
    if (!r) {
      q += 136;
      p += 102;
      continue;
    }
    for (int j = 0; j < 102; j++)
      twist(m, q, p, a, j);
    for (int j = 0; j < 438; j++)
      path(m, r, q, p, a, y, j);
    q += 136;
    p += 102;
    a += 270;
    y += 438 * 136;
  }
  return 0;
#endif
}
} // namespace ml
namespace ml {
struct Tri {
  V x[3];
};
struct Hit {
  double d;
  V rib, blade;
};
FN V inverse(Pose p, V x) {
  V t = x - p.p;
  return {dot(t, p.a), dot(t, p.b), dot(t, p.c)};
}
FN double sat(double x) { return fmax(0., fmin(1., x)); }
FN void test(Hit &h, V a, V b) {
  double d = dot(a - b, a - b);
  if (d < h.d) {
    h.d = d;
    h.rib = a;
    h.blade = b;
  }
}
FN void face(Hit &h, Tri t, V p, V q, bool flip) {
  V n = cross(t.x[1] - t.x[0], t.x[2] - t.x[0]);
  double nn = dot(n, n);
  if (nn < 1e-36)
    return;
  double d = dot(n, p - t.x[0]);
  V project = p - n * (d / nn);
  double e = dot(n, q - t.x[0]);
  bool inside = true, cut = (d * e <= 0 && d != e);
  V crossing = cut ? p + (q - p) * (d / (d - e)) : p;
  for (int j = 0; j < 3; j++) {
    V v = cross(n, t.x[(j + 1) % 3] - t.x[j]);
    inside = inside && dot(v, project - t.x[j]) >= 0;
    cut = cut && dot(v, crossing - t.x[j]) >= 0;
  }
  if (cut)
    test(h, crossing, crossing);
  else if (inside)
    test(h, flip ? p : project, flip ? project : p);
}
FN void distance(Hit &h, Tri a, Tri b) {
  for (int i = 0; i < 3; i++) {
    face(h, a, b.x[i], b.x[(i + 1) % 3], false);
    face(h, b, a.x[i], a.x[(i + 1) % 3], true);
    V u = a.x[(i + 1) % 3] - a.x[i];
    for (int j = 0; j < 3; j++) {
      V v = b.x[(j + 1) % 3] - b.x[j], w = a.x[i] - b.x[j];
      double l = dot(u, u), m = dot(v, v), e = dot(u, v), f = dot(u, w),
             g = dot(v, w);
      double det = l * m - e * e;
      double s = det > 0 ? sat((e * g - m * f) / det) : 0.;
      double t = sat((g + e * s) / fmax(m, 1e-30));
      s = sat((e * t - f) / fmax(l, 1e-30));
      test(h, a.x[i] + u * s, b.x[j] + v * t);
    }
  }
}
FN double separation(double lo, double hi, double a, double b) {
  double x = fmax(0., fmax(a - hi, lo - b));
  return x * x;
}
FN V lower(V a, V b) {
  return {fmin(a.x, b.x), fmin(a.y, b.y), fmin(a.z, b.z)};
}
FN V upper(V a, V b) {
  return {fmax(a.x, b.x), fmax(a.y, b.y), fmax(a.z, b.z)};
}
// Packed preorder BVH. Skip to the next sibling whenever the distance
// between the two bounding boxes already exceeds a known vertex pair.
FN void query(const double *tree, const Tri *faces, const Pose *p, Hit *out,
              int idx, const Pose *ref, const Hit *best, const Hit *old,
              bool refresh) {
  int w = idx / 3100, j = idx % 3100, side = j / 1550;
  const double *meta = tree + side * 8;
  Pose rib = p[102 * w + int(meta[0])], blade = p[102 * w + int(meta[1])];
  V seed = inverse(rib, apply(blade, load(meta + 5))) - load(meta + 2);
  // Keep an expanded search radius for a certified lower bound on pruned
  // triangles.
  double radius = norm(seed) + 0.0005;
  Hit hit = {radius * radius, {}, {}};
  Tri b = faces[j];
  for (int i = 0; i < 3; i++)
    b.x[i] = inverse(rib, apply(blade, b.x[i]));
  if (ref) {
    Pose prevR = ref[102 * w + int(meta[0])],
         prevB = ref[102 * w + int(meta[1])];
    const Hit &last = best[2 * w + side];
    V current =
        inverse(rib, apply(blade, inverse(prevB, apply(prevR, last.blade))));
    double upper = norm(current - last.rib) + 1e-12;
    double motion = 0;
    for (int i = 0; i < 3; i++) {
      V before = inverse(prevR, apply(prevB, faces[j].x[i]));
      motion = fmax(motion, norm(b.x[i] - before));
    }
    // Distance to a fixed set is 1-Lipschitz. A triangle moves by at most
    // its largest vertex displacement. Re-query all remaining candidates.
    double bound = old[idx].d;
    if (bound >= 1e20)
      bound = old[idx].rib.x;
    // The next tick may reuse the lower bound only after subtracting
    // this tick's displacement. When it expires, renew with extra slack.
    double lower_bound = sqrt(bound) - motion - 1e-12;
    if (lower_bound > upper) {
      out[idx] = {1e20, {lower_bound * lower_bound, 0., 0.}, {}};
      return;
    }
    if (refresh)
      upper += 0.0005;
    hit.d = upper * upper;
  }
  V lo = lower(b.x[0], lower(b.x[1], b.x[2])),
    hi = upper(b.x[0], upper(b.x[1], b.x[2]));
  bool found = false;
  for (int i = 0; i < int(tree[16]);) {
    const double *node = tree + 17 + 17 * i;
    if (separation(lo.x, hi.x, node[0], node[3]) +
            separation(lo.y, hi.y, node[1], node[4]) +
            separation(lo.z, hi.z, node[2], node[5]) >
        hit.d) {
      i = int(node[6]);
      continue;
    }
    if (node[7] > 0) {
      double prev = hit.d;
      Tri t = {{load(node + 8), load(node + 11), load(node + 14)}};
      distance(hit, t, b);
      found = found || hit.d < prev;
    }
    ++i;
  }
  if (!found) {
    hit.rib.x = hit.d;
    hit.d = 1e20;
  }
  out[idx] = hit;
}
#ifdef __CUDACC__
__global__ void queries(int n, const double *tree, const Tri *faces,
                        const Pose *p, Hit *out, const Pose *ref,
                        const Hit *best, const Hit *old, bool refresh) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n * 3100)
    query(tree, faces, p, out, (idx % n) * 3100 + idx / n, ref, best, old,
          refresh);
}
#endif
static int launch_blades(bool refresh, void *stream, int n, const double *tree,
                         const Tri *faces, const Pose *p, Hit *out,
                         const Pose *ref, const Hit *best, const Hit *old) {
#ifdef __CUDACC__
  queries<<<(n * 3100 + 127) / 128, 128, 0, (cudaStream_t)stream>>>(
      n, tree, faces, p, out, ref, best, old, refresh);
  return cudaGetLastError();
#else
  for (int i = 0; i < n * 3100; i++)
    query(tree, faces, p, out, i, ref, best, old, refresh);
  return 0;
#endif
}
extern "C" int blade_contact(void *stream, int n, const double *tree,
                             const Tri *faces, const Pose *p, Hit *out,
                             const Pose *ref, const Hit *best, const Hit *old) {
  return launch_blades(false, stream, n, tree, faces, p, out, ref, best, old);
}
extern "C" int blade_refresh(void *stream, int n, const double *tree,
                             const Tri *faces, const Pose *p, Hit *out,
                             const Pose *ref, const Hit *best, const Hit *old) {
  return launch_blades(true, stream, n, tree, faces, p, out, ref, best, old);
}
} // namespace ml

#ifdef __CUDACC__
#include <cublas_v2.h>
// Column-major matrices, independent LU pivots and status per environment.
__global__ void pointers(double *a, double *b, double **pool, int n, int k,
                         int batch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < batch) {
    pool[i] = a + i * n * n;
    pool[i + batch] = b + i * n * k;
  }
}
extern "C" int solve_lu(cudaStream_t stream, cublasHandle_t handle, int n,
                        int k, int batch, double *a, double *b, double **pool,
                        int *pivots, int *info) {
  pointers<<<(batch + 127) / 128, 128, 0, stream>>>(a, b, pool, n, k, batch);
  int rc = cublasDgetrfBatched(handle, n, pool, n, pivots, info, batch);
  if (rc)
    return rc;
  int err = 0;
  rc = cublasDgetrsBatched(handle, CUBLAS_OP_N, n, k, pool, n, pivots,
                           pool + batch, n, &err, batch);
  return rc ? rc : err;
}
#endif

#ifdef __CUDACC__
// Single RHS candidate for a reduced Newton solve. One world per SM.
// Keep every multiplier in the original pivot column until all updates
// finish. The caller verifies the nonlinear residual before accepting.
constexpr int nd = 121, pitch = 123;
constexpr int tile_bytes = (nd * pitch + nd) * sizeof(double);
template <int nd, int pitch>
__global__ void tile_solve(const double *matrix, const double *rhs,
                           double *answer, int *info) {
  extern __shared__ double work[];
  double *x = work + nd * pitch;
  int w = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
  for (int i = t; i < nd * nd; i += blockDim.x)
    work[(i / nd) * pitch + i % nd] = matrix[w * nd * nd + i];
  if (t < nd)
    x[t] = rhs[w * nd + t];
  if (!t)
    info[w] = 0;
  __syncthreads();
  for (int k = 0; k < nd; k++) {
    double pivot = work[k * pitch + k];
    if (!t && (!(pivot > 0.) || !isfinite(pivot)))
      info[w] = k + 1;
    for (int i = k + 1 + warp; i < nd; i += blockDim.x / 32) {
      double u = work[i * pitch + k] / pivot;
      for (int j = k + 1 + lane; j < nd; j += 32)
        work[i * pitch + j] -= u * work[k * pitch + j];
      if (!lane)
        x[i] -= u * x[k];
    }
    __syncthreads();
  }
  for (int k = nd - 1; k >= 0; --k) {
    if (t < k)
      x[t] -= work[t * pitch + k] * (x[k] / work[k * pitch + k]);
    __syncthreads();
  }
  if (t < nd)
    answer[w * nd + t] = x[t] / work[t * pitch + t];
}
extern "C" int enable_tile() {
  return cudaFuncSetAttribute(tile_solve<nd, pitch>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              tile_bytes);
}
extern "C" int solve_tile(cudaStream_t stream, int batch, const double *a,
                          const double *b, double *result, int *info) {
  tile_solve<nd, pitch><<<batch, 512, tile_bytes, stream>>>(a, b, result, info);
  return cudaGetLastError();
}
extern "C" int solve_contact(cudaStream_t stream, int batch, const double *a,
                             const double *b, double *result, int *info) {
  tile_solve<34, 35>
      <<<batch, 256, 34 * 36 * sizeof(double), stream>>>(a, b, result, info);
  return cudaGetLastError();
}
#endif

#ifdef __CUDACC__
// Upper triangle stores the live Schur complement. Lower triangle stores
// off-diagonal entries of the elimination matrix E in transposed order.
// E A E^T = D, hence A^-1 = R^T R with R = D^-1/2 E.
__global__ void sparse_factor(int n, int count, const int *index,
                              const int2 *offset, const short4 *ops,
                              const double *matrix, double *root, int *info) {
  extern __shared__ double z[];
  int w = blockIdx.x, t = threadIdx.x;
  matrix += w * n * n;
  root += w * n * n;
  for (int a = t; a < count; a += blockDim.x) {
    int r = index[a];
    z[a] = r / n <= r % n ? matrix[r] : 0.;
  }
  __syncthreads();
  for (int step = 0; step < n; ++step) {
    int2 entry = offset[step];
    double pivot = z[entry.x], inv = 1. / pivot;
    if (t == 0) {
      if (!(pivot > 0.) || !isfinite(pivot))
        info[w] = step + 1;
      root[(n - 1 - step) * (n + 1)] = 1. / sqrt(pivot);
    }
    for (int a = entry.y + t; a < offset[step + 1].y; a += blockDim.x) {
      short4 op = ops[a];
      z[op.x] -= (z[op.y] * inv) * (op.z < 0 ? 1. : z[op.z]);
    }
    __syncthreads();
  }
  for (int a = t; a < count; a += blockDim.x) {
    int r = index[a], j = r / n, i = r % n;
    if (i < j)
      root[i * n + j] = z[a] * root[i * (n + 1)];
  }
}
extern "C" int factor_tree_packed(cudaStream_t stream, int batch, int n,
                                  int count, const int *index,
                                  const int2 *offset, const short4 *ops,
                                  const double *matrix, double *root,
                                  int *info) {
  sparse_factor<<<batch, 512, count * sizeof(double), stream>>>(
      n, count, index, offset, ops, matrix, root, info);
  return cudaGetLastError();
}
#endif
#ifdef __CUDACC__
extern "C" int enable_sparse() {
  return cudaFuncSetAttribute(
      sparse_factor, cudaFuncAttributeMaxDynamicSharedMemorySize, 64000);
}
namespace ml {
// Emit a symmetric mass matrix directly from composite spatial momenta.
// Only ancestor/descendant pairs can have a nonzero product.
__global__ void mass_terms(int n, const V *axis, const V *angular,
                           const V *momentum, const double *related,
                           const double *arm, double *mass) {
  int w = blockIdx.y, k = blockDim.x * blockIdx.x + threadIdx.x;
  if (k >= n * n)
    return;
  int i = k / n, j = k % n;
  if (i > j)
    return;
  double x = arm[k];
  if (related[k]) {
    int a = 2 * (w * n + i), b = w * n + j;
    x += dot(axis[a], angular[b]) + dot(axis[a + 1], momentum[b]);
  }
  mass[w * n * n + k] = x;
  if (i != j)
    mass[w * n * n + j * n + i] = x;
}
// Every row in this coordinate chart depends on one independent axis.
// CSR lists the nonzero rows of each column of P, including its own axis.
__global__ void project_terms(int n, int d, const int *offset, const int *ids,
                              const double *p, const double *mass,
                              const double *damping, double h, double *a,
                              double *system) {
  int w = blockIdx.y, k = blockDim.x * blockIdx.x + threadIdx.x;
  if (k >= d * d)
    return;
  int i = k / d, j = k % d;
  if (i > j)
    return;
  p += w * n * d;
  mass += w * n * n;
  double x = 0., y = 0.;
  for (int t = offset[i]; t < offset[i + 1]; ++t) {
    int r = ids[t];
    double left = p[r * d + i];
    if (i == j)
      y += left * damping[r] * left;
    for (int u = offset[j]; u < offset[j + 1]; ++u) {
      int c = ids[u];
      x += left * mass[r * n + c] * p[c * d + j];
    }
  }
  a[w * d * d + k] = x;
  system[w * d * d + k] = x + h * y;
  if (i != j) {
    a[w * d * d + j * d + i] = x;
    system[w * d * d + j * d + i] = x;
  }
}
} // namespace ml
extern "C" int project_mass(cudaStream_t stream, int batch, int n, int d,
                            double h, const int *offset, const int *ids,
                            const ml::V *axis, const ml::V *angular,
                            const ml::V *momentum, const double *related,
                            const double *arm, const double *p,
                            const double *damping, double *mass, double *a,
                            double *system) {
  ml::mass_terms<<<dim3((n * n + 255) / 256, batch), 256, 0, stream>>>(
      n, axis, angular, momentum, related, arm, mass);
  ml::project_terms<<<dim3((d * d + 255) / 256, batch), 256, 0, stream>>>(
      n, d, offset, ids, p, mass, damping, h, a, system);
  return cudaGetLastError();
}
#endif
#ifdef __CUDACC__
namespace ml {
// Relative displacement is affine on each blade. Its norm is convex, so
// the largest displacement of the eight box vertices bounds every triangle.
__global__ void sweep_bounds(int n, const double *tree, const V *box,
                             const Pose *p, const Pose *ref, const Hit *best,
                             double2 *limits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * 2)
    return;
  int side = i % 2, w = i / 2;
  const double *m = tree + 8 * side;
  Pose rib = p[102 * w + int(m[0])], blade = p[102 * w + int(m[1])];
  Pose r = ref[102 * w + int(m[0])], b = ref[102 * w + int(m[1])];
  double motion = 0;
  for (int j = 0; j < 8; j++) {
    V x = box[side * 8 + j];
    motion = fmax(
        motion, norm(inverse(rib, apply(blade, x)) - inverse(r, apply(b, x))));
  }
  V now = inverse(rib, apply(blade, inverse(b, apply(r, best[i].blade))));
  limits[i] = make_double2(motion + 1e-12, norm(now - best[i].rib) + 1e-12);
}
__global__ void screen(int n, const double *tree, const Tri *faces,
                       const Pose *p, const double2 *limits, const double *old,
                       Hit *hits, double *key, double *bounds) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3100 * n)
    return;
  int w = i % n, j = i / n, id = w * 3100 + j;
  if (old) {
    double2 lim = limits[2 * w + j / 1550];
    double lower = old[i] - lim.x;
    if (lower > lim.y) {
      key[i] = 1e20;
      bounds[i] = lower;
      return;
    }
  }
  query(tree, faces, p, hits, id, nullptr, nullptr, nullptr, false);
  Hit a = hits[id];
  key[i] = a.d;
  bounds[i] = sqrt(a.d >= 1e20 ? a.rib.x : a.d);
}
} // namespace ml
extern "C" int blade_screen(cudaStream_t stream, int n, const double *tree,
                            const ml::Tri *faces, const ml::Pose *p,
                            ml::Hit *out, const ml::Pose *ref,
                            const ml::Hit *best, const double *old,
                            const ml::V *box, double2 *limits, double *key,
                            double *bounds) {
  if (ref)
    ml::sweep_bounds<<<(2 * n + 63) / 64, 64, 0, stream>>>(n, tree, box, p, ref,
                                                           best, limits);
  ml::screen<<<(3100 * n + 127) / 128, 128, 0, stream>>>(
      n, tree, faces, p, limits, old, out, key, bounds);
  return cudaGetLastError();
}
#endif
#ifdef __CUDACC__
namespace ml {
__global__ void point_jac(int n, int m, const V *axis, const V *point,
                          const double *mask, double *out) {
  int w = blockIdx.y, i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= m * n)
    return;
  int site = i / n, dof = i % n;
  int a = 2 * (w * n + dof);
  V v = {};
  if (mask[i] != 0.)
    v = (axis[a + 1] + cross(axis[a], point[w * m + site])) * mask[i];
  double *row = out + 3 * n * (w * m + site) + dof;
  row[0] = v.x;
  row[n] = v.y;
  row[2 * n] = v.z;
}
} // namespace ml
extern "C" int point_terms(cudaStream_t stream, int batch, int n, int m,
                           const ml::V *axis, const ml::V *points,
                           const double *mask, double *out) {
  ml::point_jac<<<dim3((m * n + 255) / 256, batch), 256, 0, stream>>>(
      n, m, axis, points, mask, out);
  return cudaGetLastError();
}
#endif

#ifdef __CUDACC__
namespace ml {
struct Tensor {
  V a, b, c;
};
FN V mat(Tensor t, V x) { return {dot(t.a, x), dot(t.b, x), dot(t.c, x)}; }
FN V unrot(Pose t, V x) { return {dot(t.a, x), dot(t.b, x), dot(t.c, x)}; }
FN V iterm(Pose t, Tensor inertia, V v) {
  return rot(t, mat(inertia, unrot(t, v)));
}
// One world per block. Adjacency lists are sorted by the model's own
// DOF/body order, independent of state, phase or muscle excitation.
__global__ void spatial(int n, int nb, const int *rows, const int *cols,
                        const Pose *p, const V *axis, const double *v,
                        const double *mass, const V *ip, const Tensor *inertia,
                        const V *gravity, const double *submass, V *centers,
                        V *angular, V *momentum, double *bias) {
  constexpr int cap = 160;
  __shared__ V w[cap], l[cap], dw[cap], dl[cap], force[cap], torque[cap],
      mx[cap];
  __shared__ Tensor origin[cap];
  int world = blockIdx.x, i = threadIdx.x;
  axis += world * 2 * n;
  v += world * n;
  p += world * nb;
  V omega = {}, linear = {};
  if (i < n) {
    omega = axis[2 * i];
    linear = axis[2 * i + 1];
    w[i] = omega * v[i];
    l[i] = linear * v[i];
  }
  __syncthreads();
  if (i < n) {
    V W = {}, U = {};
    for (int j = rows[i]; j < rows[i + 1]; j++) {
      int k = cols[j];
      W = W + w[k];
      U = U + l[k];
    }
    if (i >= 3 && i < 6) {
      dw[i] = {};
      dl[i] = cross(l[0] + l[1] + l[2], w[i]);
    } else {
      dw[i] = cross(W, w[i]);
      dl[i] = cross(W, l[i]) + cross(U, w[i]);
    }
  }
  __syncthreads();
  if (i < nb) {
    Pose body = p[i];
    V x = apply(body, ip[i]);
    centers[world * nb + i] = x;
    V W = {}, U = {}, alpha = {}, acc = {};
    for (int j = rows[n + i]; j < rows[n + i + 1]; j++) {
      int k = cols[j];
      W = W + w[k];
      U = U + l[k];
      alpha = alpha + dw[k];
      acc = acc + dl[k];
    }
    V velocity = U + cross(W, x);
    V f = (acc + cross(alpha, x) + cross(W, velocity) - gravity[0]) * mass[i];
    Tensor ic = inertia[i];
    V t = iterm(body, ic, alpha) + cross(W, iterm(body, ic, W));
    torque[i] = t + cross(x, f);
    force[i] = f;
    V m = x * mass[i];
    mx[i] = m;
    V a = {1, 0, 0}, b = {0, 1, 0}, c = {0, 0, 1};
    origin[i] = {iterm(body, ic, a) - cross(x, cross(m, a)),
                 iterm(body, ic, b) - cross(x, cross(m, b)),
                 iterm(body, ic, c) - cross(x, cross(m, c))};
  }
  __syncthreads();
  if (i < n) {
    V f = {}, t = {}, m = {};
    Tensor sum = {};
    int row = n + nb + i;
    for (int j = rows[row]; j < rows[row + 1]; j++) {
      int k = cols[j];
      f = f + force[k];
      t = t + torque[k];
      m = m + mx[k];
      sum.a = sum.a + origin[k].a;
      sum.b = sum.b + origin[k].b;
      sum.c = sum.c + origin[k].c;
    }
    angular[world * n + i] = mat(sum, omega) + cross(m, linear);
    momentum[world * n + i] = linear * submass[i] - cross(m, omega);
    bias[world * n + i] = dot(omega, t) + dot(linear, f);
  }
}
} // namespace ml
extern "C" int spatial_terms(cudaStream_t stream, int batch, int n, int nb,
                             const int *rows, const int *cols,
                             const ml::Pose *p, const ml::V *axis,
                             const double *v, const double *mass,
                             const ml::V *ip, const ml::Tensor *inertia,
                             const ml::V *gravity, const double *submass,
                             ml::V *centers, ml::V *angular, ml::V *momentum,
                             double *bias) {
  if (n > 160 || nb > 160 || n < 6)
    return -1;
  ml::spatial<<<batch, 160, 0, stream>>>(n, nb, rows, cols, p, axis, v, mass,
                                         ip, inertia, gravity, submass, centers,
                                         angular, momentum, bias);
  return cudaGetLastError();
}
#endif

#ifdef __CUDACC__
// Assemble a Newton correction in the condensed basis. Each cone contributes
// its projected force and its exact branch derivative. A separate full-space
// residual check is mandatory before committing any candidate.
__global__ void cone_terms(const double *data, const double *weights,
                           int stride, const double *a, double stiffness,
                           double *h, double *r) {
  constexpr int n = 34, pitch = n + 1, c = 48;
  __shared__ double j[c][pitch], dj[c][pitch], coeff[c], g[c], gap[2];
  int w = blockIdx.x, t = threadIdx.x;
  data += w * (n + c + 6) * pitch;
  weights += w * stride;
  a += w * n;
  auto foot = data + n * pitch;
  auto direction = foot + (c + 1) * pitch;
  auto tissue = direction + 2 * pitch;
  for (int i = t; i < c * pitch; i += blockDim.x)
    j[i / pitch][i % pitch] = foot[i];
  __syncthreads();
  if (t < c + 2) {
    const double *row = t < c ? j[t] : tissue + (t - c) * pitch;
    double x = 0.;
    for (int i = 0; i < n; ++i)
      x += row[i] * a[i];
    if (t < c)
      g[t] = x - row[n];
    else
      gap[t - c] = fmax(0., row[n] - x) * stiffness;
  }
  __syncthreads();
  for (int i = t; i < 16 * pitch; i += blockDim.x) {
    int k = 3 * (i / pitch), u = i % pitch;
    double z = g[k], x = g[k + 1], y = g[k + 2], s = sqrt(x * x + y * y);
    double weight = weights[k], v0 = j[k][u], v1 = j[k + 1][u],
           v2 = j[k + 2][u];
    if (z >= s)
      weight = 0.;
    else if (fabs(z) < s) {
      double norm = fmax(s, 1.e-30), scale = (s - z) * 0.5;
      x /= norm;
      y /= norm;
      double radial = 0.5 * (x * v1 + y * v2 - v0),
             side = (scale / norm) * (x * v2 - y * v1);
      v0 = -radial;
      v1 = x * radial - y * side;
      v2 = y * radial + x * side;
      z = -scale;
      x *= scale;
      y *= scale;
    }
    dj[k][u] = weight * v0;
    dj[k + 1][u] = weight * v1;
    dj[k + 2][u] = weight * v2;
    if (!u) {
      coeff[k] = weight * z;
      coeff[k + 1] = weight * x;
      coeff[k + 2] = weight * y;
    }
  }
  __syncthreads();
  if (t < n) {
    double x = 0.;
    for (int i = 0; i < n; ++i)
      x += data[t * pitch + i] * a[i];
    x -= data[t * pitch + n];
    for (int i = 0; i < c; ++i)
      x += j[i][t] * coeff[i];
    for (int i = 0; i < 2; ++i)
      x -= direction[i * pitch + t] * gap[i];
    r[w * n + t] = x;
  }
  for (int id = t; id < n * n; id += blockDim.x) {
    int i = id / n, k = id % n;
    double x = data[i * pitch + k];
#pragma unroll 8
    for (int b = 0; b < c; ++b)
      x += j[b][i] * dj[b][k];
    for (int b = 0; b < 2; ++b)
      if (gap[b] > 0.)
        x += direction[b * pitch + i] * stiffness * tissue[b * pitch + k];
    h[w * n * n + id] = x;
  }
}
extern "C" int newton_terms(cudaStream_t stream, int batch, const double *data,
                            const double *weights, int stride, const double *a,
                            double stiffness, double *h, double *r) {
  cone_terms<<<batch, 256, 0, stream>>>(data, weights, stride, a, stiffness, h,
                                        r);
  return cudaGetLastError();
}
#endif
