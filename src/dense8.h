// Decoder INT8 groups of 64. Quantize activations to signed short per row.
// Eight products per accumulator fit in int32 before conversion to float.
#ifdef BYTE_DENSE
typedef struct {const signed char *w;const float *sc;const short *x;const float *xs;float *z;int m,k,n;} DenseJob;
static inline float sum8(__m256 x){
 __m128 s=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
 s=_mm_add_ps(s,_mm_movehl_ps(s,s));return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1)));
}
static void dense_rows(void *p,U lo,U hi,int tid){
 DenseJob*j=p;int k=j->k,m=j->m;
 for(int rr=0;rr<m;rr+=4){
  int rows=least(m-rr,4);
  for(int col=lo;col<(int)hi;col++){
   __m256 s[4]={0};
   for(int d=0;d<k;d+=64){
    const signed char *b=j->w+col*k+d;
    __m256i w[4];for(int z=0;z<4;z++)w[z]=_mm256_cvtepi8_epi16(_mm_loadu_si128((void*)(b+16*z)));
    __m256 scale=_mm256_set1_ps(j->sc[(col*k+d)/64]);
    for(int r=0;r<rows;r++){
     const short *a=j->x+(r+rr)*k+d;
     __m256i dot=_mm256_setzero_si256();
     for(int z=0;z<4;z++)dot=_mm256_add_epi32(dot,_mm256_madd_epi16(w[z],_mm256_loadu_si256((void*)(a+z*16))));
     s[r]=_mm256_fmadd_ps(scale,_mm256_cvtepi32_ps(dot),s[r]);
    }
   }
   for(int r=0;r<rows;r++)j->z[(r+rr)*j->n+col]=sum8(s[r])*j->xs[r+rr];
  }
 }
}
static void dense8(const float *x,const signed char *w,float *z,int m,int n,int k){
 if(m>2*MAXB||k>2048||k%64)fail("Invalid dense shape");
 short q[2*MAXB*2048];float sc[2*MAXB];
 for(int i=0;i<m;i++){
  float top=1.e-12f;for(int a=0;a<k;a++)top=fmaxf(top,fabsf(x[i*k+a]));
  sc[i]=top/32767.f;float inv=1/sc[i];
  for(int a=0;a<k;a++)q[i*k+a]=lrintf(x[i*k+a]*inv);
 }
 DenseJob job={w,(float*)(w+n*k),q,sc,z,m,k,n};
 if(n*k>=384*768)schedule(dense_rows,&job,n,4);
 else dense_rows(&job,0,n,0);
}
#endif
