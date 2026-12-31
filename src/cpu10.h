// Store one signed-byte vector and a float scale per head per K or V.
typedef struct { signed char q[64]; float scale; } Cache10;
static inline void write10(Cache10*d, const float *in,const float *b){
 __m256 v[8],top=_mm256_set1_ps(1e-12f);
 for(int j=0;j<8;j++){
  v[j]=_mm256_loadu_ps(in+j*8)+_mm256_loadu_ps(b+j*8);
  top=_mm256_max_ps(top,_mm256_andnot_ps(_mm256_set1_ps(-0.f),v[j]));
 }
 float a[8];_mm256_storeu_ps(a,top);float m=a[0];for(int i=1;i<8;i++)m=fmaxf(m,a[i]);
 d->scale=m/127.f;
 __m256 inv=_mm256_set1_ps(127.f/m);
 for(int j=0;j<8;j++){
  __m256i u=_mm256_cvtps_epi32(v[j]*inv);
  __m128i t=_mm_packs_epi32(_mm256_castsi256_si128(u),_mm256_extracti128_si256(u,1));
  _mm_storel_epi64((void*)(d->q+8*j),_mm_packs_epi16(t,t));
 }
}
static inline __m256 unpack10(const signed char *v){
 return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((void*)v)));
}
// Each worker processes complete heads so it can reuse one block of scores.
typedef struct {const float *p;float *o;} Heads10;
static void attention10(void *raw,U first,U last,int tid){
 Heads10*h=raw;
 float block[96*MAXT] __attribute__((aligned(64)));
 for(int g=first;g<last;g++){
  const float*q=h->p+g*T*64,*k=q+T*DIM,*v=k+T*DIM;
  for(int start=0;start<T;start+=96){
   int rows=least(96,T-start);
   PanelJob j={rows,T,64,1,q+start*64,k,block};
   mat_columns(&j,0,T/16,tid);
   for(int a=0;a<rows;a++){
    float *l=block+a*T;
    for(int b=0;b<T;b++)l[b]*=.125f;
    soft(l,T);
   }
   PanelJob u={rows,64,T,0,block,v,h->o+(g*T+start)*64};
   mat_columns(&u,0,4,tid);
  }
 }
}
