static int fftidx11[200];
static float fftcos11[16][200],fftsin11[16][200];
static void setup11(void){
 for(int k=0;k<200;k++){
  fftidx11[k]=(k%25)*16;
  for(int j=0;j<16;j++){
   int pos=(k*j%400)*2;
   fftcos11[j][k]=trig[pos];fftsin11[j][k]=trig[pos+1];
  }
 }
}
#include "cpuvec.h"
// Independent host operations for validating the same NovaASR schedules, cache
// layout, active lane mapping, model packing and text pipeline on Linux.
#ifdef BUILTIN_BLAS
#include "matrix.h"
#elif defined(PORTABLE)
#include "compare/mathlib.h"
#else
extern void cblas_sgemm(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
#endif
#include "dense8.h"
static U weights;
static int halfbytes=4;
static U reserve(size_t n){return (U)mem(n);}
static void sendbuf(U dst,const void *src,U n){memcpy((void*)dst,src,n);}
static void readbuf(void *dst,U src,U n){memcpy(dst,(void*)src,n);}
static void fillbuf(U dst,int k,U n){memset((void*)dst,k,n);}
static void syncgpu(void){}
static void init_device(void){}
static void replay(int b){step(b);}
static void resetgraphs(int t){}
static U upload_weights(void){return (U)model;}
#include "qcore.h"
static float *embsc;
static const signed char *lookup10(int);
static void soft(float *s,int n){
 float hi=-1e30f,v=0;for(int i=0;i<n;i++)hi=fmaxf(hi,s[i]);
 #ifdef ASR_AVX
 v=exp_sum(s,n,hi,1);
 #else
 for(int i=0;i<n;i++){s[i]=expf(s[i]-hi);v+=s[i];}
 #endif
 for(int i=0;i<n;i++)s[i]/=v;
}
#include "cpu10.h"
#define F(j) ((float*)a[j])
#define I(j) ((int*)a[j])
static int pos(int *s,int row){return s[3]<0?s[0]+s[4+row]:!s[0]&&s[3]&&row>=s[3]?1:s[0];}
typedef struct {const _Float16 *src;float *dst;} Expansion;
static void expand_range(void *ctx,U start,U stop,int tid){
 Expansion *e=ctx;
 for(int j=start;j<stop;j++)e->dst[j]=e->src[j];
}
typedef struct {int op,gx,gy,gz,block;U *args;} HostOp;
static void host_range(void *ctx,U lo,U hi,int worker_id){
 HostOp *job=ctx;
 int op=job->op,gx=job->gx,gy=job->gy,gz=job->gz,block=job->block;
 U *a=job->args;
 int n;
 switch(op){
 case K_spectrum:{
  #ifndef ASR_POOL
  #pragma omp parallel for
  #endif
  for(int t=lo;t<(int)hi;t++){
   int b=t/gx,start=I(1)[b*2]+t%gx,end=I(1)[b*2+1];
   float sig[400],re[400],im[400],power[201];
   int lead14=(int)a[9];
   if(start<I(1)[b*2]+lead14||start-lead14>=end){for(int k=0;k<80;k++)F(8)[t*80+k]=-10;continue;}
   start-=lead14;
   for(int j=0;j<400;j++){int idx=abs(start*160+j-200);sig[j]=(idx<a[2]?((short*)a[0])[idx]:0)*hann[j];}
   // Two independent SIMD lanes of eight complex frequencies per sample.
// Preserve scalar inner summation order and fall back for bin 200.
   for(int k=0;k<25;k++){
    __m256 ar=_mm256_setzero_ps(),ai=ar,br=ar,bi=ar;
    for(int q=0;q<25;q++){
     int f=(k*q%25)*32;
     __m256 cr=_mm256_set1_ps(trig[f]),ci=_mm256_set1_ps(trig[f+1]);
     __m256 u=_mm256_loadu_ps(sig+q*16),v=_mm256_loadu_ps(sig+q*16+8);
     ar=_mm256_fmadd_ps(cr,u,ar);ai=_mm256_fmadd_ps(ci,u,ai);
     br=_mm256_fmadd_ps(cr,v,br);bi=_mm256_fmadd_ps(ci,v,bi);
    }
    _mm256_storeu_ps(re+k*16,ar);_mm256_storeu_ps(im+k*16,ai);
    _mm256_storeu_ps(re+k*16+8,br);_mm256_storeu_ps(im+k*16+8,bi);
   }
   for(int k=0;k<200;k+=8){
    __m256 ar=_mm256_setzero_ps(),ai=ar;
    for(int j=0;j<16;j++){
     __m256 r=_mm256_i32gather_ps(re+j,_mm256_loadu_si256((const __m256i*)(fftidx11+k)),4);
     __m256 z=_mm256_i32gather_ps(im+j,_mm256_loadu_si256((const __m256i*)(fftidx11+k)),4);
     __m256 a=_mm256_loadu_ps(fftcos11[j]+k),b=_mm256_loadu_ps(fftsin11[j]+k);
     ar=_mm256_add_ps(ar,_mm256_fmsub_ps(r,a,_mm256_mul_ps(z,b)));
     ai=_mm256_add_ps(ai,_mm256_fmadd_ps(r,b,_mm256_mul_ps(z,a)));
    }
    _mm256_storeu_ps(power+k,_mm256_fmadd_ps(ar,ar,_mm256_mul_ps(ai,ai)));
   }
   float tail11=0;
   for(int j=0;j<16;j++)tail11+=re[j]*trig[(200*j%400)*2]-im[j]*trig[(200*j%400)*2+1];
   power[200]=tail11*tail11;
   for(int k=0;k<80;k++){float v=0;for(int j=ranges[2*k];j<ranges[2*k+1];j++)v+=filters[k*201+j]*power[j];
    F(8)[t*80+k]=log10f(fmaxf(v,1e-10f));}
  }break;}
 case K_normalize:
  n=a[2];
  for(int j=0;j<gx;j++){
   float hi=-10;for(int i=j*n;i<(j+1)*n;i++)hi=fmaxf(hi,F(0)[i]);
   for(int i=j*n;i<(j+1)*n;i++)F(1)[i]=fmaxf(hi-8,F(0)[i])*.25f+1;
  }break;
 case K_gemm64:case K_gemm16:case K_values:{
  int m=a[3],n=a[4],k=a[5],pv=op==K_values;
  #ifdef BYTE_DENSE
  if(a[1]>=weights+2*rebased(W_dnorm)&&a[1]<weights+2*BASE_BYTES&&quantized_layer((a[1]-weights)/2)){
   dense8(F(0),(signed char*)a[1],F(2),m,n,k);break;
  }
  #endif
  const float *rhs=F(1);
  if(a[1]>=weights && a[1]<weights+2*BASE_BYTES){
   qmul(F(0),(const signed char*)a[1],F(2),m,n,k);break;
  }
  for(int j=0;j<gz;j++)cblas_sgemm(101,111,pv?111:112,m,n,k,1,F(0)+j*m*k,k,rhs+j*n*k,pv?n:k,0,F(2)+j*m*n,n);
  break;}
 case K_unfold:{
  int stride=a[3],c=a[4],width=2*T/stride;
  for(int i=0;i<a[2]/c;i++){
   int j=i/3,p=j%width*stride+i%3-1;float *dst=F(1)+i*c;
   if(p<0||p>=T*2)memset(dst,0,4*c);else memcpy(dst,F(0)+(j/width*2*T+p)*c,4*c);
  }break;}
 case K_finish:{
  int cols=a[5],mode=a[6],rows=a[4]/cols;
  #ifndef ASR_POOL
  #pragma omp parallel for if(rows>512)
  #endif
  for(int r=lo;r<(int)hi;r++){
   #ifdef ASR_AVX
   if((mode==1||mode==3)&&cols%8==0){
    for(int j=0;j<cols;j+=8){
     int i=r*cols+j;
     __m256 q=gelu8(_mm256_loadu_ps(F(0)+i)+_mm256_loadu_ps(F(1)+j));
     if(mode==3)q+=_mm256_loadu_ps(F(3)+i%(T*DIM));
     _mm256_storeu_ps(F(0)+i,q);
    }
    continue;
   }
   #endif
   for(int j=0;j<cols;j++){
   int i=r*cols+j;float v=F(0)[i]+F(1)[j];
   if(mode==1||mode==3)v*=.5f*(1+erff(.707106781f*v));
   if(mode==3)v+=F(3)[i%(T*DIM)];
   if(mode==2)F(2)[i]+=v;else F(0)[i]=v;
   }
  }break;}
 case K_layernorm:
  #ifndef ASR_POOL
  #pragma omp parallel for if(gx>512)
  #endif
  for(int i=lo;i<(int)hi;i++){
   float *q=F(0)+i*DIM,*r=F(3)+i*DIM,mu=0,ss=0;
   for(int j=0;j<DIM;j++)mu+=q[j];mu/=DIM;
   for(int j=0;j<DIM;j++){float t=q[j]-mu;ss+=t*t;}
   float inv=1/sqrtf(ss/DIM+1e-5f);
   for(int j=0;j<DIM;j++)r[j]=(q[j]-mu)*inv*F(1)[j]+F(2)[j];
  }break;
 case K_heads:
  for(int r=lo;r<hi;r++){
   for(int h=0;h<24;h++){
    float *dst=F(2)+(h*T+r)*64;
    float *in=F(0)+(r*24+h)*64,*bias=F(1)+h*64;
    for(int j=0;j<64;j+=8)_mm256_storeu_ps(dst+j,_mm256_loadu_ps(in+j)+_mm256_loadu_ps(bias+j));
   }
  }break;
 case K_unheads:
  for(int r=lo;r<hi;r++)for(int h=0;h<8;h++)
   memcpy(F(1)+(r*8+h)*64,F(0)+(h*T+r)*64,256);
  break;
 case K_softmax:
  #ifndef ASR_POOL
  #pragma omp parallel for
  #endif
  for(int i=lo;i<(int)hi;i++){float *q=F(0)+i*T;for(int j=0;j<T;j++)q[j]*=.125f;soft(q,T);}break;
 case K_embed:
  for(int i=0;i<a[5];i++){
   int b=I(6)[i],s=pos(I(2),i),id=s==0?50257:s==1?50362:I(3)[(s-2)*64+b];
   const signed char *in=lookup10(id);for(int j=0;j<DIM;j++)F(4)[i*DIM+j]=in[j]*embsc[id]+F(1)[s*DIM+j];
  }break;
 case K_cache_qkv:
  for(int i=0;i<a[5];i++)for(int j=0;j<3*DIM;j++){
   float v=F(0)[i*3*DIM+j]+F(1)[j];
   if(j<DIM)F(2)[i*DIM+j]=v;
   else F(3)[(I(6)[i]*STEPS+pos(I(4),i))*2*DIM+j-DIM]=v;
  }break;
 case K_attend:
  #ifndef ASR_POOL
  #pragma omp parallel for if(gx>18)
  #endif
  for(int i=lo;i<(int)hi;i++){
   int b=I(6)[i/8],cap=a[4]?T:STEPS,n=a[4]?T:pos(I(3),i/8)+1;
   float s[1536],*q=F(0)+i*64,*out=F(2)+i*64;
   int idx=b*cap*DIM*2+(i%8)*64;
   if(a[4]){
    const Cache10 *base=(const Cache10*)a[1]+idx/64;
    __m256 q8[8],y8[8];
    for(int k=0;k<8;k++){q8[k]=_mm256_loadu_ps(q+8*k);y8[k]=_mm256_setzero_ps();}
    for(int j=0;j<n;j++){
     const Cache10*v=base+j*16;
     __m256 a0=_mm256_setzero_ps(),a1=a0;
     for(int k=0;k<8;k+=2){
      a0=_mm256_fmadd_ps(q8[k],unpack10(v->q+8*k),a0);
      a1=_mm256_fmadd_ps(q8[k+1],unpack10(v->q+8*(k+1)),a1);
     }
     s[j]=.125f*v->scale*sum8(a0+a1);
    }
    soft(s,n);
    for(int j=0;j<n;j++){
     const Cache10*v=base+j*16+8;
     __m256 t=_mm256_set1_ps(s[j]*v->scale);
     for(int k=0;k<8;k++)y8[k]=_mm256_fmadd_ps(t,unpack10(v->q+8*k),y8[k]);
    }
    for(int k=0;k<8;k++)_mm256_storeu_ps(out+8*k,y8[k]);
   }else{
    const float *base=F(1)+idx;
    for(int j=0;j<n;j++){float v=0;for(int l=0;l<64;l++)v+=q[l]*base[j*DIM*2+l];s[j]=v*.125f;}
    soft(s,n);memset(out,0,256);
    for(int j=0;j<n;j++)for(int l=0;l<64;l++)out[l]+=s[j]*base[j*DIM*2+DIM+l];
   }
  }break;
 case K_shortlist:
  #ifndef ASR_POOL
  #pragma omp parallel for if(gx>128)
  #endif
  for(int i=lo;i<(int)hi;i++){
   int s=pos(I(2),i),best=0,second=0;float *p=F(0)+i*VOC;
   int end=s?50257:VOC;
   if(s){
    for(int j=0;j<sizeof banned/sizeof(U);j++){
     int t=banned[j];if(t<50256&&t!=1&&t!=366&&t!=220)p[t]=-1e30f;
    }
    if(s==1)p[220]=p[50256]=-1e30f;
   }
   float high=-1e30f,other=high;
   // Skip blocks below the current runner-up without changing ties.
   int h=0;
   for(;h+32<=end;h+=32){
    __m256 a0=_mm256_max_ps(_mm256_loadu_ps(p+h),_mm256_loadu_ps(p+h+8));
    __m256 a1=_mm256_max_ps(_mm256_loadu_ps(p+h+16),_mm256_loadu_ps(p+h+24));
    if(!_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a0,a1),_mm256_set1_ps(other),_CMP_GT_OQ)))continue;
    for(int j=h;j<h+32;j++)if(p[j]>other){
     if(p[j]>high){other=high;second=best;best=j;high=p[j];}
     else {other=p[j];second=j;}
    }
   }
   for(int j=h;j<end;j++)if(p[j]>other){
    if(p[j]>high){other=high;second=best;best=j;high=p[j];}
    else {other=p[j];second=j;}
   }
   I(5)[gx+i]=second;F(3)[gx+i]=high-other;
   #ifdef ASR_AVX
   float sum=exp_sum(p,end,high,0);
   #else
   float sum=0;for(int j=0;j<end;j++)sum+=expf(p[j]-high);
   #endif
   I(5)[i]=best;F(3)[i]=1.f/sum;if(!s)p[50361]=expf(p[50361]-high)/sum;
  }break;
 case K_choose:
  for(int i=0;i<gx;i++){
   int b=I(10)[i],s=pos(I(4),i),id=I(3)[i];
   if(!s){F(8)[b]=F(0)[i*VOC+50361];continue;}
   ((Trace*)a[11])[(s-1)*64+b]=(Trace){logf(F(1)[i]),F(1)[gx*32+i],I(3)[gx*32+i]};
   if(I(6)[b]>=0)id=50256;
   else{F(7)[b]+=logf(F(1)[i]);if(id==50256){I(6)[b]=s-1;I(4)[1]++;}}
   I(5)[(s-1)*64+b]=id;
  }break;
 case K_advance:I(0)[0]+=(!I(0)[0]&&I(0)[3])?2:1;break;
 default:fail("Unknown CPU op");
 }
}
#undef F
#undef I

static void invoke(int op,int gx,int gy,int gz,int block,U *a){
 HostOp j={op,gx,gy,gz,block,a};int n=1,threshold=1;
 switch(op){
  case K_spectrum:n=gx*gy;threshold=32;break;
  case K_finish:n=a[4]/a[5];threshold=256;break;
  case K_layernorm:n=gx;threshold=256;break;
  case K_heads:n=a[3]/(DIM*3);threshold=256;break;
  case K_unheads:n=a[2]/DIM;threshold=256;break;
  case K_softmax:n=gx;threshold=128;break;
  case K_attend:n=gx;threshold=a[4]?12:48;break;
  case K_shortlist:n=gx/32;threshold=4;break;
 }
 #ifdef ASR_POOL
 if(n>=threshold && n>=4){schedule(host_range,&j,n,4);return;}
 #endif
 host_range(&j,0,n,0);
}
