#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// A SIMD group works on eight rows at a time. Probe the hardware's accumulator
// layout on first use to reject incompatible hardware.
typedef simdgroup_float8x8 Frag;
constant float scale = 0.1767766952966369f;
constant float log2e = 1.4426950408889634f;
inline uint row(uint l) {return ((l >> 1) & 3) + ((l >> 2) & 4);}
inline uint col(uint l) {return (l & 1) * 2 + ((l >> 1) & 4);}
inline float reduce_max(float x) {
    x=max(x,simd_shuffle_xor(x,1));
    return max(x,simd_shuffle_xor(x,8));
}
inline float reduce_sum(float x) {
    x+=simd_shuffle_xor(x,1);
    return x+simd_shuffle_xor(x,8);
}
inline Frag zero_frag() {return make_filled_simdgroup_matrix<float,8,8>(0.0f);}
inline Frag load8(device const float *p, int i, int n, int d, uint l, bool t=false) {
    Frag r;
    if(i+8<=n) {
        simdgroup_load(r,p+i*32+d,32,ulong2(0),t);
    } else {
        uint a = i + (t?col(l):row(l));
        uint b = d + (t?row(l):col(l));
        r.thread_elements()[0] = a<n ? p[a*32+b] : 0.0f;
        a+=t; b+=!t;
        r.thread_elements()[1] = a<n ? p[a*32+b] : 0.0f;
    }
    return r;
}
inline void write8(device float* p, int i,int n,int d, uint l, Frag r) {
    if (i+8<=n) {
        simdgroup_store(r,p+i*32+d,32);
    } else if (i+row(l)<n) {
        uint off=(i+row(l))*32+d+col(l);
        p[off]=r.thread_elements()[0]; p[off+1]=r.thread_elements()[1];
    }
}
inline Frag times(Frag x, float v) {
    x.thread_elements()[0]*=v;
    x.thread_elements()[1]*=v;
    return x;
}
kernel void layout_probe(device float* p, uint l [[thread_index_in_simdgroup]]){
    Frag x;
    x.thread_elements()[0]=float(row(l)*8+col(l));
    x.thread_elements()[1]=float(row(l)*8+col(l)+1);
    simdgroup_store(x,p,8);
}

// Keep a running softmax maximum and denominator for each row.
// Pad only the compute tiles. Out-of-range keys have zero probability.
#define R 1
#define C 4
kernel void attn_fwd(
device const float* q, device const float* k, device const float* v,
device float* o, device float2* stats,constant int& n, constant int& m,
uint group [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    const int nq=(n+R*8-1)/(R*8), h=group/nq, i=group%nq*(R*8);
    q+=h*n*32; k+=h*m*32; v+=h*m*32; o+=h*n*32; stats+=h*n;
    Frag Q[R][4],O[R][4];
    float mx[R],sum[R];
    #pragma clang loop unroll(full)
    for(int a=0;a<R;a++) {
        mx[a]=-INFINITY; sum[a]=0.0f;
        for(int d=0;d<4;d++) {
            Q[a][d]=load8(q,i+a*8,n,d*8,l);
            O[a][d]=zero_frag();
        }
    }
    for(int j=0;j<m;j+=C*8) {
        Frag S[R][C];
        for(int b=0;b<C;b++){
            for(int a=0;a<R;a++) S[a][b]=zero_frag();
            for(int d=0;d<4;d++) {
                Frag K=load8(k,j+b*8,m,d*8,l,true);
                for(int a=0;a<R;a++) simdgroup_multiply_accumulate(S[a][b],Q[a][d],K,S[a][b]);
            }
        }
        for(int a=0;a<R;a++){
            float hi=mx[a];
            for(int b=0;b<C;b++){
                for(int f=0;f<2;f++){
                    float s=(j+8*b+col(l)+f < m) ? S[a][b].thread_elements()[f]*scale : -INFINITY;
                    S[a][b].thread_elements()[f]=s;
                    hi=max(hi,s);
                }
            }
            hi=reduce_max(hi);
            float adj=metal::precise::exp2((mx[a]-hi)*log2e);
            mx[a]=hi;
            float part=0.0f;
            for(int b=0;b<C;b++){
                for(int f=0;f<2;f++){
                    float p=metal::precise::exp2((S[a][b].thread_elements()[f]-hi)*log2e);
                    part+=p;
                    S[a][b].thread_elements()[f]=p;
                }
            }
            sum[a]=sum[a]*adj+reduce_sum(part);
            for(int d=0;d<4;d++)O[a][d]=times(O[a][d],adj);
        }
        for(int b=0;b<C;b++) {
            for(int d=0;d<4;d++){
                Frag V=load8(v,j+b*8,m,d*8,l);
                for(int a=0;a<R;a++)simdgroup_multiply_accumulate(O[a][d],S[a][b],V,O[a][d]);
            }
        }
    }
    for(int a=0;a<R;a++){
        int r=i+a*8;
        float inv=1.0f/sum[a];
        if(col(l)==0 && r+row(l)<n)stats[r+row(l)]=float2(mx[a],inv);
        for(int d=0;d<4;d++)write8(o,r,n,d*8,l,times(O[a][d],inv));
    }
}
#undef R
#undef C

// Recompute probabilities from the saved statistics. Split dQ and dK/dV
// so each output row has a single writer and requires no atomics.
#define BQ 1
#define BK 1
#define TILES 1
// First pass: one SIMD group owns BQ*8 queries and accumulates dQ in registers.
kernel void attn_dq(
    device const float* q, device const float* k, device const float* v,
    device const float* o, device const float2* stats, device const float* dy,
    device float* dq, device float* dot_y, constant int& n, constant int& m,
    uint group [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
    const int nq=(n+BQ*8-1)/(BQ*8), h=group/nq, i=group%nq*BQ*8;
    q+=h*n*32; k+=h*m*32; v+=h*m*32; o+=h*n*32; dy+=h*n*32;
    stats+=h*n; dot_y+=h*n; dq+=h*n*32;
    Frag Q[BQ][4],G[BQ][4],A[BQ][4];
    float D[BQ];
    float2 norm[BQ];
    for(int a=0;a<BQ;a++) {
        float dot_val=0.0f;
        uint r=i+8*a+row(l);
        for(int d=0;d<4;d++) {
            Q[a][d]=load8(q,i+a*8,n,d*8,l);
            G[a][d]=load8(dy,i+a*8,n,d*8,l);
            A[a][d]=zero_frag();
            Frag Y=load8(o,i+a*8,n,d*8,l);
            for(int t=0;t<2;t++)dot_val+=Y.thread_elements()[t]*G[a][d].thread_elements()[t];
        }
        D[a]=reduce_sum(dot_val);
        if(col(l)==0 && r<n) dot_y[r]=D[a];
        norm[a]=r<n ? stats[r] : float2(0.0f);
    }
    for(int j=0;j<m;j+=8*TILES) {
        Frag dS[BQ][TILES];
        for(int b=0;b<TILES;b++){
            Frag DP[BQ];
            for(int a=0;a<BQ;a++) {dS[a][b]=zero_frag();DP[a]=zero_frag();}
            for(int d=0;d<4;d++) {
                Frag K=load8(k,j+b*8,m,d*8,l,true);
                Frag V=load8(v,j+b*8,m,d*8,l,true);
                for(int a=0;a<BQ;a++){
                    simdgroup_multiply_accumulate(dS[a][b],Q[a][d],K,dS[a][b]);
                    simdgroup_multiply_accumulate(DP[a],G[a][d],V,DP[a]);
                }
            }
            for(int a=0;a<BQ;a++) {
                for(int t=0;t<2;t++){
                    float s=(dS[a][b].thread_elements()[t]*scale-norm[a].x);
                    float p=metal::precise::exp2(s*log2e)*norm[a].y;
                    float ds=(DP[a].thread_elements()[t]-D[a])*p*scale;
                    dS[a][b].thread_elements()[t]=(j+b*8+col(l)+t<m)?ds:0.0f;
                }
            }
        }
        for(int b=0;b<TILES;b++){
            for(int d=0;d<4;d++){
                Frag K=load8(k,j+b*8,m,d*8,l);
                for(int a=0;a<BQ;a++)simdgroup_multiply_accumulate(A[a][d],dS[a][b],K,A[a][d]);
            }
        }
    }
    for(int a=0;a<BQ;a++)for(int d=0;d<4;d++)write8(dq,i+8*a,n,8*d,l,A[a][d]);
}
// Second pass: own a block of keys. Access transposed probabilities so
// gradients need no cross-workgroup reductions or floating-point atomics.
kernel void attn_dkv(
    device const float* q, device const float* k, device const float* v,
    device const float2* stats, device const float* dy, device const float* dot_y,
    device float* dk, device float* dv, constant int& n, constant int& m,
    uint group [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]) {
    const int nk=(m+BK*8-1)/(BK*8), h=group/nk, j=group%nk*BK*8;
    q+=h*n*32; k+=h*m*32; v+=h*m*32; dy+=h*n*32;
    stats+=h*n; dot_y+=h*n; dk+=h*m*32; dv+=h*m*32;
    Frag K[BK][4],V[BK][4],DK[BK][4],DV[BK][4];
    for(int a=0;a<BK;a++) {
        for(int d=0;d<4;d++) {
            K[a][d]=load8(k,j+a*8,m,d*8,l);
            V[a][d]=load8(v,j+a*8,m,d*8,l);
            DK[a][d]=zero_frag(); DV[a][d]=zero_frag();
        }
    }
    for(int i=0;i<n;i+=TILES*8){
        Frag P[BK][TILES],DS[BK][TILES];
        for(int b=0;b<TILES;b++) {
            for(int a=0;a<BK;a++) {P[a][b]=zero_frag();DS[a][b]=zero_frag();}
            for(int d=0;d<4;d++) {
                Frag Q=load8(q,i+b*8,n,d*8,l,true);
                Frag G=load8(dy,i+b*8,n,d*8,l,true);
                for(int a=0;a<BK;a++) {
                    simdgroup_multiply_accumulate(P[a][b],K[a][d],Q,P[a][b]);
                    simdgroup_multiply_accumulate(DS[a][b],V[a][d],G,DS[a][b]);
                }
            }
            for(int t=0;t<2;t++){
                int r=i+b*8+col(l)+t;
                float2 norm=(r<n)?stats[r]:float2(0.0f);
                float dot_val=(r<n)?dot_y[r]:0.0f;
                for(int a=0;a<BK;a++){
                    float s=(P[a][b].thread_elements()[t]*scale-norm.x);
                    float p=metal::precise::exp2(s*log2e)*norm.y;
                    P[a][b].thread_elements()[t]=p;
                    DS[a][b].thread_elements()[t]=(DS[a][b].thread_elements()[t]-dot_val)*p*scale;
                }
            }
        }
        for(int b=0;b<TILES;b++) {
            for(int d=0;d<4;d++){
                Frag Q=load8(q,i+b*8,n,d*8,l);
                Frag G=load8(dy,i+b*8,n,d*8,l);
                for(int a=0;a<BK;a++){
                    simdgroup_multiply_accumulate(DK[a][d],DS[a][b],Q,DK[a][d]);
                    simdgroup_multiply_accumulate(DV[a][d],P[a][b],G,DV[a][d]);
                }
            }
        }
    }
    for(int a=0;a<BK;a++)for(int d=0;d<4;d++){
        write8(dk,j+8*a,m,8*d,l,DK[a][d]); write8(dv,j+8*a,m,8*d,l,DV[a][d]);
    }
}
#undef BQ
#undef BK
#undef TILES
