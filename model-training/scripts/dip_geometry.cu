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
FN void moment(const double *model, const V *axis, int body, V point, V dir,
               double *row) {
  V torque = cross(point, dir);
  while (body > 1) {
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
      if (arc >= 0) {
        total += arc + norm(next - b);
        moment(model, axis, owner, a, u * (-1), row);
        moment(model, axis, owner, b, v, row);
      }
      moment(model, axis, parent, last, u, row);
      moment(model, axis, body, next, v * (-1), row);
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
  // Neighboring threads follow the same anatomical path across independent worlds.
  // Only the work assignment changes. Preserve the per-route reduction order.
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
    query(tree, faces, p, out, (idx % n) * 3100 + idx / n, ref, best, old, refresh);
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
