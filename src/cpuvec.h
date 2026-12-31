// Host path for the comparison app. NovaASR supplies schedule(), with
// Win32 thread pool work items on Windows and a pthread team on Linux.
// A BLAS call is never nested inside the NovaASR range dispatch.
#if defined(PORTABLE) && !defined(NOVAASR_OMP) && !defined(TRAINING)
#define ASR_POOL
#endif
#if defined(ASR_POOL) && defined(__AVX2__) && defined(__FMA__) && !defined(NOVAASR_SCALAR_MATH)
#define ASR_AVX
#define VV(x) _mm256_set1_ps(x)
static inline __m256 exp_neg8(__m256 x){
 // Only non-positive arguments. Reduce to +/- ln(2)/2. The minimum
 // exponent stays normal on processors with flush-to-zero enabled.
 x=_mm256_max_ps(x,VV(-87.f));
 __m256 k=_mm256_round_ps(x*VV(1.44269504089f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 __m256 r=_mm256_fnmadd_ps(k,VV(.693145751953125f),x);
 r=_mm256_fnmadd_ps(k,VV(.0000014286068203f),r);
 __m256 p=VV(1.f/5040.f);
 p=_mm256_fmadd_ps(p,r,VV(1.f/720.f));p=_mm256_fmadd_ps(p,r,VV(1.f/120.f));
 p=_mm256_fmadd_ps(p,r,VV(1.f/24.f));p=_mm256_fmadd_ps(p,r,VV(1.f/6.f));
 p=_mm256_fmadd_ps(p,r,VV(.5f));p=_mm256_fmadd_ps(p,r,VV(1.f));p=_mm256_fmadd_ps(p,r,VV(1.f));
 return p*_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k),_mm256_set1_epi32(127)),23));
}
static inline __m256 gelu8(__m256 x){
 // Normal CDF, five-term rational approximation of the tail.
 __m256 a=_mm256_and_ps(_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),x);
 __m256 t=VV(1.f)/_mm256_fmadd_ps(a,VV(.2316419f),VV(1.f));
 __m256 p=_mm256_fmadd_ps(t,VV(1.330274429f),VV(-1.821255978f));
 p=_mm256_fmadd_ps(p,t,VV(1.781477937f));p=_mm256_fmadd_ps(p,t,VV(-.356563782f));
 p=_mm256_fmadd_ps(p,t,VV(.319381530f));
 __m256 q=(p*t)*VV(.3989422804f)*exp_neg8(VV(-.5f)*a*a);
 return x*_mm256_blendv_ps(VV(1.f)-q,q,x);
}
static inline float exp_sum(float *v,int n,float high,int writeback){
 __m256 s=_mm256_setzero_ps();int j=0;
 for(;j<=n-8;j+=8){
  __m256 w=exp_neg8(_mm256_loadu_ps(v+j)-VV(high));s+=w;
  if(writeback)_mm256_storeu_ps(v+j,w);
 }
 float w[8];_mm256_storeu_ps(w,s);float sum=0;
 for(int i=0;i<8;i++)sum+=w[i];
 for(;j<n;j++){float f=expf(v[j]-high);sum+=f;if(writeback)v[j]=f;}
 return sum;
}
#endif
