// Dynamic affine activation panel. Weight sums remove the input zero point.
#include <cpuid.h>
typedef struct{int m,n,k;const float *a;unsigned char *qa;float *as;const signed char *w;const float *ws;const int *bias;float *out;} QJob;
static void quantA(void *raw,U lo,U hi,int tid){
 QJob *p=raw;int k=p->k;
 for(int i=lo;i<hi;i++){
  const float *a=p->a+i*k;unsigned char *q=p->qa+i*k;
  __m256 top=_mm256_set1_ps(1e-12f);
  for(int l=0;l<k;l+=8)top=_mm256_max_ps(top,_mm256_andnot_ps(_mm256_set1_ps(-0.f),_mm256_loadu_ps(a+l)));
  float v[8];_mm256_storeu_ps(v,top);float s=v[0];for(int u=1;u<8;u++)s=fmaxf(s,v[u]);
  p->as[i]=s/127.f;__m256 inv=_mm256_set1_ps(127.f/s);
  for(int l=0;l<k;l+=8){
   __m256i x=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a+l),inv));
   __m128i t=_mm_packs_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));
   _mm_storel_epi64((void*)(q+l),_mm_add_epi8(_mm_packs_epi16(t,t),_mm_set1_epi8(-128)));
  }
 }
}
// AVX2 fallback splits the input byte so saturated pair sums remain exact.
static inline __m256i dp2(__m256i a,__m256i b,__m256i c){
 __m256i mask=_mm256_set1_epi8(127),ones=_mm256_set1_epi16(1);
 __m256i u=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(b,mask),c),ones);
 __m256i v=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_andnot_si256(mask,b),c),ones);
 return _mm256_add_epi32(a,_mm256_add_epi32(u,v));
}
#define DOT dp2
#define KERNEL rows2
#define ENABLE
#include "qtiles.h"
#define DOT _mm256_dpbusd_avx_epi32
#define KERNEL rowsV
#define ENABLE __attribute__((target("avxvnni")))
#include "qtiles.h"
#define DOT _mm256_dpbusd_epi32
#define KERNEL rowsVL
#define ENABLE __attribute__((target("avx512f,avx512vl,avx512vnni")))
#include "qtiles.h"
#include "qwide.h"
static RangeFn qkernel=rows2;
static const char *qname="AVX2";
static void selectq(void){
 unsigned a,b,c,d;
 if(!__get_cpuid_count(7,0,&a,&b,&c,&d))return;
 unsigned last=a;
 if((b&(1u<<16)) && (b&(1u<<31)) && (c&(1u<<11)) && (_xgetbv(0)&0xe6)==0xe6){qkernel=rows512;qname="AVX512-VNNI";}
 if(last && __get_cpuid_count(7,1,&a,&b,&c,&d) && (a&16)){qkernel=rowsV;qname="AVX-VNNI";}
 if(getenv("NOVAASR_AVX2")){qkernel=rows2;qname="AVX2";}
 fprintf(stderr,"NovaASR matrix path %s\n",qname);
}
// The encoder uses the first MAXT*DIM floats in z. Use the tail only
// while encoding. Decoder KV owns that same region during generation.
static unsigned char *encode_scratch13;
static void qmul(const float *a,const signed char *w,float *out,int m,int n,int k){
 static unsigned char *fallback; static float sa[2048];
 if(!encode_scratch13&&!fallback)fallback=mem(2048*1024);
 unsigned char *qa=encode_scratch13?encode_scratch13:fallback;
 if(m>2048||m*k>2048*1024||n%16||k%8)fail("Matrix shape");
 const float *sc=(const float*)(w+n*k);
 QJob q={m,n,k,a,qa,sa,w,sc,(const int*)(sc+n),out};
 schedule(quantA,&q,m,4);schedule(qkernel,&q,n/16,4);
}
