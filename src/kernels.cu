// NovaASR 1.5 Base.en. Compiled for sm_89 and sm_90. All block reductions use 256 threads.
#include <cuda_fp16.h>
using h=__half;
constexpr int D=512, HEADS=8, V=51864, STEPS=225, EOT=50256;
#define K extern "C" __global__ void
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x
__device__ __forceinline__ float wsum(float x) {
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__device__ __forceinline__ float wmax(float x) {
    for(int d=16;d;d>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
    return x;
}
template<bool M> __device__ __forceinline__ float block(float x) {
    __shared__ float tmp[8];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    x=M?wmax(x):wsum(x);
    if(!lane)tmp[warp]=x;
    __syncthreads();
    x=lane<8?tmp[lane]:(M?-1.e30f:0.f);
    __syncthreads();
    return M?wmax(x):wsum(x);
}
__device__ __forceinline__ float gelu(float x){
    return .5f*x*(1.f+erff(x*.7071067811865475f));
}
// im2col over time, retaining the batch and zero padding edges.
K unfold(const h *src,h *dst,int count,int stride,int channels,int T){
    INDEX; if(i>=count)return;
    int c=i%channels,r=i/channels,k=r%3,rout=r/3;
    int width=T*2/stride,b=rout/width,t=(rout%width)*stride+k-1;
    dst[i]=(t<0||t>=T*2)?__float2half(0.f):src[(b*2*T+t)*channels+c];
}
// apply bias, optional residual, optional activation and audio position.
K finish(h *x,const float *bias,h *res,const float *pos,int count,int cols,int mode,int T){
    INDEX;if(i>=count)return;
    float v=__half2float(x[i])+bias[i%cols];
    if(mode==1 || mode==3)v=gelu(v);
    if(mode==3)v+=pos[i%(T*D)];
    if(mode==2)res[i]=__float2half(__half2float(res[i])+v);
    else x[i]=__float2half(v);
}
K layernorm(const h *x,const float *w,const float *bias,h *y){
    int off=blockIdx.x*D;
    float sum=0.f;
    for(int c=threadIdx.x;c<D;c+=256)sum+=__half2float(x[off+c]);
    float mean=block<false>(sum)/D;
    float var=0.f;
    for(int c=threadIdx.x;c<D;c+=256){float u=__half2float(x[off+c])-mean;var+=u*u;}
    float scale=rsqrtf(block<false>(var)/D+1.e-5f);
    for(int c=threadIdx.x;c<D;c+=256)y[off+c]=__float2half((__half2float(x[off+c])-mean)*scale*w[c]+bias[c]);
}
// Scatter fused QKV rows into [3,batch,head,time,64].
K heads(const h *x,const float *bias,h *packed,int count,int T){
    INDEX;if(i>=count)return;
    int c=i%(3*D),row=i/(3*D),b=row/T,t=row%T;
    int p=(c/D)*(count/3)+((b*HEADS+(c%D)/64)*T+t)*64+c%64;
    packed[p]=__float2half(__half2float(x[i])+bias[c]);
}
K unheads(const h *x,h *out,int count,int T){
    INDEX;if(i>=count)return;
    int row=i/D,c=i%D;
    out[i]=x[((row/T*HEADS+c/64)*T+row%T)*64+c%64];
}
K softmax(h *scores,int T){
    h *s=scores+blockIdx.x*T;
    int tid=threadIdx.x;
    float v[6],mx=-1.e30f,total=0.f;
    #pragma unroll
    for(int j=0;j<6;j++){
        int i=tid+j*256;
        v[j]=i<T?__half2float(s[i])*.125f:-1.e30f;
        mx=fmaxf(mx,v[j]);
    }
    mx=block<true>(mx);
    #pragma unroll
    for(int j=0;j<6;j++){v[j]=__expf(v[j]-mx);total+=v[j];}
    total=1.f/block<false>(total);
    #pragma unroll
    for(int j=0;j<6;j++)if(tid+j*256<T)s[tid+j*256]=__float2half(v[j]*total);
}
__device__ __forceinline__ int pos(const int *s,int row){
    return s[3]<0?s[0]+s[4+row]:!s[0] && s[3] && row>=s[3] ? 1 : s[0];
}
K embed(const signed char *word,const float *position,const int *state,const int *tokens,h *out,int n,const int *ids,const unsigned *delta){
    INDEX;if(i>=n*D)return;
    int step=pos(state,i/D),b=ids[i/D],c=i%D;
    int tok=step==0?50257:step==1?50362:tokens[(step-2)*64+b];
    // The output matrix holds 99.46% of input bytes exactly. Look up
    // sparse differences without staging a second dense GPU vocabulary.
    const unsigned *start=delta+V,*patch=start+V+1;
    unsigned lo=start[tok],stop=start[tok+1],hi=stop;
    signed char val=word[tok*D+c];
    while(lo<hi){
        unsigned mid=(lo+hi)>>1;
        if((patch[mid]>>8)<(unsigned)c)lo=mid+1;else hi=mid;
    }
    if(lo<stop&&(patch[lo]>>8)==(unsigned)c)val=(signed char)(patch[lo]&255);
    out[i]=__float2half((float)val*((const float*)delta)[tok]+position[step*D+c]);
}
K cache_qkv(const h *qkv,const float *bias,h *q,h *cache,const int *state,int n,const int *ids){
    INDEX;if(i>=n*3*D)return;
    int b=i/(3*D),c=i%(3*D);
    h v=__float2half(__half2float(qkv[i])+bias[c]);
    if(c<D)q[b*D+c]=v;
    else cache[(ids[b]*STEPS+pos(state,b))*2*D+c-D]=v;
}
// One block per active row/head, eight warps, one key per warp per iteration.
// K and V for an audio window are projected just once per layer.
K attend(const h *query,const h *kv,h *out,const int *state,int cross,int T,const int *ids){
    __shared__ float prob[1536];
    __shared__ float2 partial[256];
    int tid=threadIdx.x,lane=tid%32,warp=tid/32,b=blockIdx.x/HEADS,g=blockIdx.x%HEADS;
    T=state[2];int cap=cross?T:STEPS,n=cross?T:pos(state,b)+1;
    const half2 *base=(const half2*)(kv+ids[b]*cap*2*D+g*64);
    float2 q=__half22float2(((const half2*)query)[blockIdx.x*32+lane]);
    float hi=-1.e30f;
    for(int j=warp;j<n;j+=8){
        float2 k=__half22float2(base[j*D+lane]);
        float s=wsum(q.x*k.x+q.y*k.y)*.125f;
        if(!lane)prob[j]=s;
        hi=fmaxf(hi,s);
    }
    hi=block<true>(hi);
    __syncthreads();
    float sum=0.f;
    for(int j=tid;j<n;j+=256){float a=__expf(prob[j]-hi);prob[j]=a;sum+=a;}
    float inv=1.f/block<false>(sum);
    __syncthreads();
    float x=0.f,y=0.f;
    for(int j=warp;j<n;j+=8){
        float2 v=__half22float2(base[j*D+D/2+lane]);
        float a=prob[j];
        x+=a*v.x;y+=a*v.y;
    }
    partial[tid]=make_float2(x,y);
    __syncthreads();
    if(!warp){
        for(int j=1;j<8;j++){float2 p=partial[j*32+lane];x+=p.x;y+=p.y;}
        ((half2*)out)[blockIdx.x*32+lane]=__floats2half2_rn(x*inv,y*inv);
    }
}
// 32 partial log-sum-exp and argmax reductions per row. Keep all tokens
// and termination flags on device until a block of steps has completed.
K shortlist(const h *scores,const unsigned char *mask,const int *state,float *mx,float *mass,int *arg){
    int row=blockIdx.x/32,part=blockIdx.x%32,s=pos(state,row),tid=threadIdx.x;
    int start=part*1792+tid;
    float vals[7],best=-1.e30f;
    int which=V;
    #pragma unroll
    for(int j=0;j<7;j++){
        int i=start+j*256;
        float x=-1.e30f;
        if(i<V && (s==0 || mask[i]==0 || (mask[i]==2 && s>1)))x=__half2float(scores[row*V+i]);
        vals[j]=x;
        if(x>best){best=x;which=i;}
    }
    float high=block<true>(best);
    float total=0.f;
    #pragma unroll
    for(int j=0;j<7;j++)total+=__expf(vals[j]-high);
    total=block<false>(total);
    float index=block<true>(best==high?-(float)which:-(float)V);
    float sub=-1.e30f;int other=V;
    #pragma unroll
    for(int j=0;j<7;j++){
        int i=start+j*256;
        if(i!=int(-index) && vals[j]>sub){sub=vals[j];other=i;}
    }
    float high2=block<true>(sub);
    float index2=block<true>(sub==high2?-(float)other:-(float)V);
    if(!tid){mx[blockIdx.x+gridDim.x]=high2;arg[blockIdx.x+gridDim.x]=int(-index2);}
    if(tid==0){mx[blockIdx.x]=high;mass[blockIdx.x]=total;arg[blockIdx.x]=int(-index);}
}
// state[0] is position. state[1] counts completed rows. lengths initialized to -1.
struct Trace {float score,gap;int alt;};
K choose(const h *scores,const float *mx,const float *mass,const int *arg,int *state,
         int *tokens,int *lengths,float *logs,float *ns,int n,const int *ids,Trace *trace){
    int row=blockIdx.x,lane=threadIdx.x,s=pos(state,row),idx=row*32+lane;
    float high=wmax(mx[idx]);
    float total=wsum(mass[idx]*__expf(mx[idx]-high));
    int token=int(-wmax(mx[idx]==high?-(float)arg[idx]:-(float)V));
    int secondIdx=arg[idx]==token?idx+n*32:idx;
    float sub=wmax(mx[secondIdx]);
    int second=int(-wmax(mx[secondIdx]==sub?-(float)arg[secondIdx]:-(float)V));
    if(lane==0){
        row=ids[row];
        if(s==0){ns[row]=__expf(__half2float(scores[row*V+50361])-high)/total;return;}
        trace[(s-1)*64+row]={-logf(total),high-sub,second};
        if(lengths[row]>=0)token=EOT;
        else {
            logs[row]-=logf(total);
            if(token==EOT){lengths[row]=s-1;atomicAdd(state+1,1);}
        }
        tokens[(s-1)*64+row]=token;
    }
}
K advance(int* state){if(threadIdx.x==0)state[0]+=(!state[0]&&state[3])?2:1;}

// Four warps each own 16 columns. Reuse a weight tile across up to 64
// active decoder rows. Audio QK and probability times V use strided batches.
#include <mma.h>
using namespace nvcuda;
template<int R, bool Transpose,bool Fuse=false> __device__ void matmul(const h* a,const h* b,h* c,int m,int n,int k,const float *bias=nullptr){
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int col=(blockIdx.x*4+warp)*16;
    int row=blockIdx.y*(16*R),batch=blockIdx.z;
    a+=batch*m*k; b+=batch*n*k; c+=batch*m*n;
    if(col>=n)return;
    __shared__ __align__(32) h edges[4][16*16];
    __shared__ __align__(32) float tmp[4][16*16];
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[R];
    #pragma unroll
    for(int j=0;j<R;j++)wmma::fill_fragment(acc[j],0.f);
    for(int l=0;l<k;l+=16){
        wmma::fragment<wmma::matrix_b,16,16,16,h,wmma::col_major> wt;
        wmma::fragment<wmma::matrix_b,16,16,16,h,wmma::row_major> val;
        if(Transpose){
            if(col+16<=n)wmma::load_matrix_sync(wt,b+col*k+l,k);
            else {
                for(int i=lane;i<256;i+=32)edges[warp][i]=col+i/16<n?b[(col+i/16)*k+l+i%16]:__float2half(0);
                __syncwarp();wmma::load_matrix_sync(wt,edges[warp],16);__syncwarp();
            }
        }else wmma::load_matrix_sync(val,b+l*n+col,n);
        #pragma unroll
        for(int j=0;j<R;j++){
            int r=row+16*j;
            if(r>=m)break;
            wmma::fragment<wmma::matrix_a,16,16,16,h,wmma::row_major> x;
            if(r+16<=m)wmma::load_matrix_sync(x,a+r*k+l,k);
            else {
                for(int i=lane;i<256;i+=32)edges[warp][i]=r+i/16<m?a[(r+i/16)*k+l+i%16]:__float2half(0);
                __syncwarp();wmma::load_matrix_sync(x,edges[warp],16);__syncwarp();
            }
            if(Transpose)wmma::mma_sync(acc[j],x,wt,acc[j]);
            else wmma::mma_sync(acc[j],x,val,acc[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<R;j++){
        int r=row+16*j;
        if(r>=m)break;
        wmma::store_matrix_sync(tmp[warp],acc[j],16,wmma::mem_row_major);
        __syncwarp();
        for(int i=lane;i<256;i+=32)
            if(r+i/16<m&&col+i%16<n){
                h v=__float2half(tmp[warp][i]);
                if(Fuse)v=__float2half(gelu(__half2float(v)+bias[col+i%16]));
                c[(r+i/16)*n+col+i%16]=v;
            }
        __syncwarp();
    }
}
#define MM(NAME,R,TR) K NAME(const h *a,const h *b,h *c,int m,int n,int k){matmul<R,TR>(a,b,c,m,n,k);}
MM(gemm64,4,true)
MM(gemm16,1,true)
MM(values,4,false)

// 400 point real STFT via a 25-by-16 Cooley-Tukey decomposition.
// twiddle table [400], followed by window [400] and sparse mel filters.
K spectrum(const short *samples,const int *spans,int length,int T,const float2 *tw,const float *window,
           const float *bank,const int2 *limits,float *logmel,int ahead){
    __shared__ float sig[400],power[201];
    __shared__ float2 stage[400];
    int lane=threadIdx.x,b=blockIdx.y,t=blockIdx.x;
    int start=spans[2*b],end=spans[2*b+1];
    float *dst=logmel+(b*2*T+t)*80;
    if(t<ahead||start+t-ahead>=end){if(lane<80)dst[lane]=-10.f;return;}
    for(int i=lane;i<400;i+=256){
        int off=(start+t-ahead)*160+i-200;
        if(off<0)off=-off;
        sig[i]=(off<length?samples[off]:0)*window[i];
    }
    __syncthreads();
    for(int i=lane;i<400;i+=256){
        int j=i%16,f=i/16;
        float x=0,y=0;
        #pragma unroll 5
        for(int a=0;a<25;a++){
            float2 u=tw[(a*f%25)*16];float v=sig[a*16+j];
            x+=v*u.x;y+=v*u.y;
        }
        stage[i]=make_float2(x,y);
    }
    __syncthreads();
    if(lane<=200){
        float x=0,y=0;
        #pragma unroll
        for(int j=0;j<16;j++){
            float2 s=stage[(lane%25)*16+j],u=tw[j*lane%400];
            x+=s.x*u.x-s.y*u.y;y+=s.x*u.y+s.y*u.x;
        }
        power[lane]=x*x+y*y;
    }
    __syncthreads();
    if(lane<80){
        int2 range=limits[lane];float a=0;
        for(int i=range.x;i<range.y;i++)a+=bank[lane*201+i]*power[i];
        dst[lane]=log10f(fmaxf(1.e-10f,a));
    }
}
K normalize(const float *src,h *mel,int n){
    int off=blockIdx.x*n;float hi=-10.f;
    for(int i=threadIdx.x;i<n;i+=256)hi=fmaxf(hi,src[off+i]);
    hi=block<true>(hi);
    for(int i=threadIdx.x;i<n;i+=256)mel[off+i]=__float2half(fmaxf(hi-8.f,src[off+i])*.25f+1.f);
}

// 16 rows by 64 vocabulary entries. Stream 16x16 int8 panels directly into
// shared memory. The tensor core product uses exact integer-to-half expansion
// and FP32 accumulators. Fold the trained per-token affine transform into store.
K qproject(const h *x,const signed char *w,h *out,int rows){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int r=blockIdx.y*16,col=(blockIdx.x*4+warp)*16;
    if(col>=V)return;
    __shared__ __align__(32) h a[4][256],b[4][256];
    __shared__ __align__(32) float tmp[4][256];
    const float *gain=(const float*)(w+V*D)+V,*bias=gain+V;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.f);
    #pragma unroll 3
    for(int j=0;j<D;j+=16){
        for(int i=lane;i<256;i+=32){
            int t=col+i/16;
            b[warp][i]=__float2half(t<V?(float)w[t*D+j+i%16]:0.f);
            if(r+16>rows)a[warp][i]=r+i/16<rows?x[(r+i/16)*D+j+i%16]:__float2half(0);
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_b,16,16,16,h,wmma::col_major> wt;
        wmma::fragment<wmma::matrix_a,16,16,16,h,wmma::row_major> input;
        wmma::load_matrix_sync(wt,b[warp],16);
        if(r+16>rows)wmma::load_matrix_sync(input,a[warp],16);
        else wmma::load_matrix_sync(input,x+r*D+j,D);
        wmma::mma_sync(acc,input,wt,acc);
        __syncwarp();
    }
    wmma::store_matrix_sync(tmp[warp],acc,16,wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<256;i+=32){
        int t=col+i%16;
        if(r+i/16<rows&&t<V)out[(r+i/16)*V+t]=__float2half(tmp[warp][i]*gain[t]+bias[t]);
    }
}

// Exact full-context attention with online softmax. Each warp handles 16
// queries and 64 keys at a time. Only a tile, never the T x T matrix, is
// materialized. Two adjacent lanes own one query and 32 channels each.
K local_attention(const h *qkv,h *out,int T){
    int lane=threadIdx.x%32,warp=threadIdx.x/32,head=blockIdx.y;
    int r=blockIdx.x*64+warp*16,row=lane/2,col=lane%2;
    int span=gridDim.y*T*64;
    const h *q=qkv+(head*T+r)*64,*k=qkv+span+head*T*64,*v=k+span;
    __shared__ __align__(32) float tmp[4][1024];
    __shared__ __align__(32) h prob[4][1024];
    float answer[32]={},hi=-1.e30f,den=0.f;
    wmma::fragment<wmma::matrix_a,16,16,16,h,wmma::row_major> qf[4];
    #pragma unroll
    for(int j=0;j<4;j++)wmma::load_matrix_sync(qf[j],q+j*16,64);
    for(int t=0;t<T;t+=64){
        #pragma unroll
        for(int c=0;c<4;c++){
            wmma::fragment<wmma::accumulator,16,16,16,float> s;
            wmma::fill_fragment(s,0.f);
            #pragma unroll
            for(int j=0;j<4;j++){
                wmma::fragment<wmma::matrix_b,16,16,16,h,wmma::col_major> kt;
                wmma::load_matrix_sync(kt,k+(t+c*16)*64+j*16,64);
                wmma::mma_sync(s,qf[j],kt,s);
            }
            wmma::store_matrix_sync(tmp[warp]+c*16,s,64,wmma::mem_row_major);
        }
        __syncwarp();
        float peak=hi,sum=0;
        #pragma unroll
        for(int i=0;i<32;i++)peak=fmaxf(peak,tmp[warp][row*64+2*i+col]*.125f);
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
        float keep=__expf(hi-peak);
        #pragma unroll
        for(int i=0;i<32;i++){
            int o=row*64+2*i+col;
            float p=__expf(tmp[warp][o]*.125f-peak);
            prob[warp][o]=__float2half(p);sum+=p;
        }
        den=den*keep+(sum+__shfl_xor_sync(0xffffffff,sum,1));hi=peak;
        __syncwarp();
        #pragma unroll
        for(int c=0;c<4;c++){
            wmma::fragment<wmma::accumulator,16,16,16,float> a;
            wmma::fill_fragment(a,0.f);
            #pragma unroll
            for(int j=0;j<4;j++){
                wmma::fragment<wmma::matrix_a,16,16,16,h,wmma::row_major> p;
                wmma::fragment<wmma::matrix_b,16,16,16,h,wmma::row_major> val;
                wmma::load_matrix_sync(p,prob[warp]+j*16,64);
                wmma::load_matrix_sync(val,v+(t+j*16)*64+c*16,64);
                wmma::mma_sync(a,p,val,a);
            }
            wmma::store_matrix_sync(tmp[warp]+c*16,a,64,wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for(int i=0;i<32;i++)answer[i]=answer[i]*keep+tmp[warp][row*64+2*i+col];
        __syncwarp();
    }
    int dest=(head/HEADS*T+r+row)*D+(head%HEADS)*64+col;
    #pragma unroll
    for(int i=0;i<32;i++)out[dest+2*i]=__float2half(answer[i]/den);
}

K fused_ff(const h *x,const h *weight,h *out,int rows,const float *bias,int d){
    matmul<4,true,true>(x,weight,out,rows,4*d,d,bias);
}
