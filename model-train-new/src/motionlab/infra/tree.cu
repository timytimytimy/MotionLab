// One block per world. The depth schedule is derived from the actual tree.
// Sources and destinations are disjoint inside a level. Each component has
// one writer, so siblings sum in body index order rather than racing atomics.
#include <cuda_runtime.h>
namespace {
template<int Width>
__global__ void reduce_tree(int nbody, int depth, const int* __restrict__ bounds,
                            const int4* __restrict__ jobs, const int* __restrict__ children,
                            const float* input, float* output) {
    const int t = threadIdx.x;
    const int n = nbody * Width;
    const int offset = blockIdx.x * n;
    extern __shared__ float work[];
    int* start = reinterpret_cast<int*>(work+n);
    for (int i=t; i<n; i+=blockDim.x) work[i] = input[offset+i];
    for (int i=t; i<=depth; i+=blockDim.x) start[i] = bounds[i];
    __syncthreads();
    // Composite inertia does not accumulate into the fixed world body.
    const int last = Width == 10 ? 1 : 0;
    for (int level=depth-1; level>=last; --level) {
        const int begin = start[level];
        const int count = (start[level+1] - begin) * Width;
        for (int i=t; i<count; i+=blockDim.x) {
            const int4 job = jobs[begin + i / Width];
            const int col = i % Width;
            float sum = work[job.x * Width + col];
            for (int j=job.y; j<job.z; ++j)
                sum += work[children[j]*Width + col];
            work[job.x * Width + col] = sum;
        }
        __syncthreads();
    }
    for (int i=t; i<n; i+=blockDim.x) output[offset+i]=work[i];
}
}
extern "C" int ml_reduce(cudaStream_t stream, int worlds, int bodies, int depth, int width,
                         const int* bounds, const int4* jobs, const int* children,
                         const float* input, float* output) {
    const int bytes = (bodies * width + depth + 1) * sizeof(float);
    #define ML_LAUNCH(W) reduce_tree<W><<<worlds,128,bytes,stream>>>(bodies,depth,bounds,jobs,children,input,output)
    switch(width) {
        case 3: ML_LAUNCH(3); break;
        case 6: ML_LAUNCH(6); break;
        case 10: ML_LAUNCH(10); break;
        default: return int(cudaErrorInvalidValue);
    }
    #undef ML_LAUNCH
    return cudaPeekAtLastError();
}
