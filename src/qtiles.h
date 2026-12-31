// 6 x 16 int32 output tile, variable row tail is rounded down to one row.
ENABLE static void KERNEL(void *raw,U lo,U hi,int thread){
 QJob *p=raw;int m=p->m,k=p->k,n=p->n;
 for(int col=lo*16;col<hi*16;col+=16){
  const signed char*w=p->w+col*k;
  int r=0;
  #define ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5)
  #define BEGIN(i) __m256i u##i=_mm256_loadu_si256((void*)(p->bias+col)),v##i=_mm256_loadu_si256((void*)(p->bias+col+8));
  #define ADD(i) {int av;memcpy(&av,x+(i)*k+l,4);__m256i a=_mm256_set1_epi32(av);u##i=DOT(u##i,a,b);v##i=DOT(v##i,a,c);}
  #define END(i) {__m256 a=_mm256_set1_ps(p->as[r+i]);float *o=p->out+(r+i)*n+col;_mm256_storeu_ps(o,_mm256_cvtepi32_ps(u##i)*a*_mm256_loadu_ps(p->ws+col));_mm256_storeu_ps(o+8,_mm256_cvtepi32_ps(v##i)*a*_mm256_loadu_ps(p->ws+col+8));}
  #define READ __m256i b=_mm256_loadu_si256((void*)(w+l*16)),c=_mm256_loadu_si256((void*)(w+l*16+32));
  for(;r+6<=m;r+=6){
   const unsigned char*x=p->qa+r*k;
   ROWS(BEGIN)
   for(int l=0;l<k;l+=4){READ ROWS(ADD)}
   ROWS(END)
  }
  for(;r<m;r++){
   const unsigned char*x=p->qa+r*k;BEGIN(0)
   for(int l=0;l<k;l+=4){READ ADD(0)}
   END(0)
  }
  #undef READ
  #undef ROWS
  #undef BEGIN
  #undef ADD
  #undef END
 }
}
#undef DOT
#undef KERNEL
#undef ENABLE
