// Dot signed 16-bit activations by signed 8-bit weights exactly. Split a
// 512-channel row into four sums to shorten the dependency chain. A worker
// receives a disjoint vocabulary range. All lanes share one weight stream.
__attribute__((target("avxvnni")))
static void head256(void *ptr,U lo,U hi,int tid){
 ProjectRows*t=ptr;
 if(t->n>3){project_rows(ptr,lo,hi,tid);return;}
 for(int j=lo;j<(int)hi;j++){
  __m256i acc[3][4]={0};
  for(int d=0;d<DIM;d+=64){
   for(int k=0;k<4;k++){
    __m256i w=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(t->code+j*DIM+d+16*k)));
    for(int r=0;r<t->n;r++)acc[r][k]=_mm256_dpwssd_avx_epi32(acc[r][k],w,_mm256_loadu_si256((const __m256i*)(t->q+r*DIM+d+16*k)));
   }
  }
  for(int r=0;r<t->n;r++){
   __m256i z=_mm256_add_epi32(_mm256_add_epi32(acc[r][0],acc[r][1]),_mm256_add_epi32(acc[r][2],acc[r][3]));
   __m128i s=_mm_add_epi32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
   s=_mm_add_epi32(s,_mm_srli_si128(s,8));
   int dot=_mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4)));
   t->out[r*VOC+j]=dot*t->scale[r]*t->gain[j]+t->bias[j];
  }
 }
}
#if defined(__clang__) && __clang_major__ >= 19
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,evex512")))
#else
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#endif
static void head512(void *ptr,U lo,U hi,int tid){
 ProjectRows*t=ptr;
 if(t->n>3){project_rows(ptr,lo,hi,tid);return;}
 for(int j=lo;j<(int)hi;j++){
  __m512i acc[3][4]={0};
  for(int d=0;d<DIM;d+=128){
   for(int k=0;k<4;k++){
    __m512i w=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(t->code+j*DIM+d+32*k)));
    for(int r=0;r<t->n;r++)acc[r][k]=_mm512_dpwssd_epi32(acc[r][k],w,_mm512_loadu_si512(t->q+r*DIM+d+32*k));
   }
  }
  for(int r=0;r<t->n;r++){
   __m512i z=_mm512_add_epi32(_mm512_add_epi32(acc[r][0],acc[r][1]),_mm512_add_epi32(acc[r][2],acc[r][3]));
   int dot=_mm512_reduce_add_epi32(z);
   t->out[r*VOC+j]=dot*t->scale[r]*t->gain[j]+t->bias[j];
  }
 }
}
static RangeFn choose_head14(void){
 unsigned a,b,c,d;
 if(qkernel==rowsV)return head256;
 if(qkernel==rows512&&__get_cpuid_count(7,0,&a,&b,&c,&d)&&(b&(1u<<30)))return head512;
 return project_rows;
}
