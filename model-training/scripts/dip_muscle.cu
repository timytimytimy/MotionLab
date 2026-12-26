// MotionLab CUDA bridge. Compile with the same private headers as dn_probe.cpp.
#include <cuda_runtime.h>
#include "soft/muscle.h"
using namespace js;
using namespace js::soft;

__global__ void advance(const void **a, const double *param, const double *drive,
                        const double *length, double *act, double *fiber,
                        double *force, double *error, double h, int worlds) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = param ? 438 : 416;
  if (i >= width * worlds) return;
  int m = i % width;
  double x = act[i];
  if (m < 416) {
    MuscleTables<double> t{};
    int k = 0;
#define TAKE(field) t.field = static_cast<decltype(t.field)>(a[k++])
    TAKE(fmax); TAKE(lopt); TAKE(lslack); TAKE(vmax); TAKE(beta); TAKE(rigid);
    TAKE(mset); TAKE(pen_h); TAKE(lce_min); TAKE(pfl_a); TAKE(pfl_b); TAKE(pfl_curve);
    TAKE(mc_i); TAKE(mc_f); TAKE(mc_knot); TAKE(mc_sinmax);
#undef TAKE
    t.law = kLawMillard; t.nmset = 7; t.ncurve = 100;
    gpu::ModelView<gpu::MVShared> view(0);
    auto p = millard_par<double>(t, view, m);
    int j = i / width * 416 + m;
    double prev = fiber[j];
    double next = millard_fiber<double>(t, length[j], prev, x, h, p, 40, 1e-12, force+j);
    fiber[j] = next;
    error[j] = p.rigid ? 0.0 : millard_eval<double>(t, next, length[j], prev, x, h, p).R;
  }
  if (!param) return;
  const double *p = param + m * 3;
  double scale = 0.5 + 1.5 * x;
  double delta = drive[i] - x;
  double tau = delta > 0 ? p[0] * scale : p[1] / scale;
  act[i] = fmax(p[2], x + h * (delta / tau));
}

extern "C" int launch(cudaStream_t stream, const void **a, const double *param,
                      const double *drive, const double *length, double *act,
                      double *fiber, double *force, double *error, double h, int n) {
  advance<<<(438*n+127)/128,128,0,stream>>>(a,param,drive,length,act,fiber,force,error,h,n);
  return cudaGetLastError();
}
