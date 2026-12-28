// CUDA sparse tree LDL' factorization with a precomputed column schedule.
// The unscaled upper part of every source row stays immutable until its last
// read. No atomics on global memory and no per-level launches.
#include <cuda_runtime.h>
namespace {
__global__ void tree_solve(int model_nv, int model_nc, int model_depth,
    const int* __restrict__ diag, const int* __restrict__ offsets,
    const int* __restrict__ rows, const ushort4* __restrict__ work,
    const ushort4* __restrict__ source, const float* __restrict__ matrix,
    const float* __restrict__ rhs, float* L, float* inverse, float* solution) {
    const int lane=blockIdx.x, tid=threadIdx.x;
    constexpr int stride=256;
#ifdef ML_DEPTH
    constexpr int nv=ML_DOF, nc=ML_PACKED, depth=ML_DEPTH;
    constexpr int begin[]=ML_BEGIN, start[]=ML_START;
    __shared__ ushort4 back[ML_PACKED-ML_DOF];
    for (int i=tid;i<nc-nv;i+=stride) back[i]=source[i];
#else
    const int nv=model_nv, nc=model_nc, depth=model_depth;
    const ushort4* back=source;
#endif
    // The factor and state exposed to Warp stay float32. Accumulate inside
    // each independent solve in double to protect low-inertia coordinates.
    extern __shared__ double tmp[];
    double* v=tmp+nc;
    double* ratio=v+nv;
#ifndef ML_DEPTH
    int* begin=reinterpret_cast<int*>(ratio+nv);
    int* start=begin+depth+1;
    for(int i=tid;i<=depth;i+=stride) { begin[i]=offsets[i]; start[i]=rows[i]; }
#endif
    for(int i=tid;i<nc;i+=stride) tmp[i]=matrix[lane*nc+i];
    for(int i=tid;i<nv;i+=stride) v[i]=rhs[lane*nv+i];
    __syncthreads();
#ifdef ML_DEPTH
    #pragma unroll
#endif
    for(int level=depth-1;level>=0;--level) {
        // Each child appears once per level. The checked schedule therefore
        // guarantees that the ratio buffer has at most nv live entries.
        for(int j=start[level]+tid;j<start[level+1];j+=stride) {
            const ushort4 e=back[j];
            ratio[j-start[level]]=tmp[e.z]/tmp[e.w];
        }
        __syncthreads();
        // Assign each destination to a warp subgroup. Size the subgroup to
        // the available parallelism of this tree level. No atomic updates.
        const int count=begin[level+1]-begin[level];
        const int width=count<=8 ? 32 : count<=16 ? 16 : count<=32 ? 8 :
                        count<=64 ? 4 : count<=128 ? 2 : 1;
        const int rank=tid&(width-1);
        for(int off=0;off<count;off+=stride/width) {
            const int i=off+tid/width;
            const ushort4 job=i<count ? work[begin[level]+i] : make_ushort4(0,0,0,0);
            double sum=0.0;
            for(int j=rank;j<job.z;j+=width) {
                const int p=job.y+j;
                const ushort4 e=back[start[level]+p];
                const int src=job.w==65535 ? nc+e.y : e.z-job.w;
                sum=fma(tmp[src],ratio[p],sum);
            }
            for(int delta=width/2;delta>0;delta>>=1)
                sum+=__shfl_down_sync(0xffffffffu,sum,delta,width);
            if(!rank && i<count) tmp[job.x]-=sum;
        }
        __syncthreads();
    }
    for(int i=tid;i<nc-nv;i+=stride) {
        const ushort4 e=back[i];
        tmp[e.z]/=tmp[e.w];
    }
    for(int i=tid;i<nv;i+=stride) {
        const double inv=1.0/tmp[diag[i]];
        inverse[lane*nv+i]=inv;
        v[i]*=inv;
    }
    __syncthreads();
    for(int i=tid;i<nc;i+=stride) L[lane*nc+i]=tmp[i];
#ifdef ML_DEPTH
    #pragma unroll
#endif
    for(int level=0;level<depth;++level) {
        for(int j=start[level]+tid;j<start[level+1];j+=stride) {
            const ushort4 e=back[j];
            v[e.y]-=tmp[e.z]*v[e.x];
        }
        __syncthreads();
    }
    for(int i=tid;i<nv;i+=stride) solution[lane*nv+i]=v[i];
}
}
extern "C" int ml_factor(cudaStream_t stream, int lanes, int nv, int nc, int levels,
    const int* diag, const int* offsets, const int* rows, const ushort4* work, const ushort4* back,
    const float* matrix, const float* rhs, float* L, float* D, float* x) {
#ifdef ML_DEPTH
    if(nv!=ML_DOF || nc!=ML_PACKED || levels!=ML_DEPTH) return int(cudaErrorInvalidValue);
#endif
    tree_solve<<<lanes,256,(nc+2*nv+levels+1)*sizeof(double),stream>>>(
        nv,nc,levels,diag,offsets,rows,work,back,matrix,rhs,L,D,x);
    return cudaPeekAtLastError();
}
