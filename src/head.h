#if defined(__AVX2__) && defined(__FMA__)
typedef struct {const signed char *code;const float *gain,*bias,*scale;const short *q;float *out;int n;} ProjectRows;
static void project_rows(void *ptr,U lo,U hi,int worker_id){
 ProjectRows *job=ptr;
 const signed char *code=job->code;const float *gain=job->gain,*bias=job->bias,*scale=job->scale;
 const short *q=job->q;float *out=job->out;int n=job->n;
 #ifndef ASR_POOL
 #pragma omp parallel for schedule(static)
 #endif
 for(int j=lo;j<(int)hi;j++){
  const signed char *v=code+j*DIM;
  for(int row=0;row<n;row+=8){
   int count=least(8,n-row);
   const short *in=q+row*DIM;
   __m256i acc[8];
   for(int k=0;k<8;k++)acc[k]=_mm256_setzero_si256();
   for(int d=0;d<DIM;d+=16){
    __m256i w=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(v+d)));
    #define A(k) acc[k]=_mm256_add_epi32(acc[k],_mm256_madd_epi16(w,_mm256_loadu_si256((const __m256i*)(in+k*DIM+d))))
    A(0);if(count>1)A(1);if(count>2)A(2);if(count>3)A(3);
    if(count>4)A(4);if(count>5)A(5);if(count>6)A(6);if(count>7)A(7);
    #undef A
   }
   for(int k=0;k<count;k++){
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(acc[k]),_mm256_extracti128_si256(acc[k],1));
    s=_mm_add_epi32(s,_mm_srli_si128(s,8));
    int dot=_mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4)));
    out[(row+k)*VOC+j]=dot*scale[row+k]*gain[j]+bias[j];
   }
  }
 }
}
#endif
#if defined(ASR_POOL) && defined(__AVX2__) && defined(__FMA__)
#include "dot14.h"
#endif
// Packed int8 tied table [token,512] followed by three FP32 row arrays.
// Only the projection uses the fitted affine correction. Embeddings use their own scale.
static void cpu_projection(const float *x,float *out,int n,int limit){
 const signed char *code=(const signed char*)word;
 const float *gain=(const float*)(code+VOC*DIM)+VOC,*bias=gain+VOC;
 #if defined(__AVX2__) && defined(__FMA__)
 // Dynamic signed 16-bit activations. Even the worst 512-term dot
 // (32767*127*512) fits int32. A single weight load serves eight streams.
 short q[2*MAXB*DIM];float scale[2*MAXB];
 for(int k=0;k<n;k++){
  float m=1e-15f;
  for(int d=0;d<DIM;d++)m=fmaxf(m,fabsf(x[k*DIM+d]));
  scale[k]=m/32767.f;
  for(int d=0;d<DIM;d++)q[k*DIM+d]=(short)nearbyintf(x[k*DIM+d]/scale[k]);
 }
 ProjectRows args={code,gain,bias,scale,q,out,n};
 #ifdef ASR_POOL
 static RangeFn project14; if(!project14)project14=choose_head14();
 schedule(project14,&args,limit,4);
 #else
 project_rows(&args,0,limit,0);
 #endif
 #else
 // Panel expansion bounds scratch space independently of vocabulary size.
 static float *panel;
 if(!panel)panel=mem(1024*DIM*4);
 for(int j=0;j<limit;j+=1024){
  int block=least(1024,limit-j);
  for(int i=0;i<block*DIM;i++)panel[i]=code[j*DIM+i];
  cblas_sgemm(101,111,112,n,block,DIM,1,x,DIM,panel,DIM,0,out+j,VOC);
  for(int r=0;r<n;r++)for(int c=j;c<j+block;c++)out[r*VOC+c]=out[r*VOC+c]*gain[c]+bias[c];
 }
 #endif
}
