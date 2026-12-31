// An eight-row VNNI tile consumes each 64-byte weight panel once.
// All encoder dimensions in the model are multiples of eight.
#if defined(__clang__) && __clang_major__ >= 19
__attribute__((target("avx512f,avx512vl,avx512vnni,evex512")))
#else
__attribute__((target("avx512f,avx512vl,avx512vnni")))
#endif
static void rows512(void *raw,U lo,U hi,int thread){
 QJob *p=raw; int m=p->m,k=p->k,n=p->n;
 if(m%8){rowsVL(raw,lo,hi,thread);return;}
 for(int col=lo*16;col<hi*16;col+=16){
  const signed char *w=p->w+col*k;
  __m512i zero=_mm512_loadu_si512(p->bias+col);
  __m512 scale=_mm512_loadu_ps(p->ws+col);
  for(int r=0;r<m;r+=8){
   const unsigned char*x=p->qa+r*k;
   #define EIGHT(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
   #define INIT(i) __m512i s##i=zero;
   #define ACC(i) {int v;memcpy(&v,x+(i)*k+l,4);s##i=_mm512_dpbusd_epi32(s##i,_mm512_set1_epi32(v),b);}
   #define QSTORE(i) _mm512_storeu_ps(p->out+(r+i)*n+col,_mm512_cvtepi32_ps(s##i)*_mm512_set1_ps(p->as[r+i])*scale);
   EIGHT(INIT)
   for(int l=0;l<k;l+=4){
    __m512i b=_mm512_loadu_si512(w+l*16);
    EIGHT(ACC)
   }
   EIGHT(QSTORE)
   #undef QSTORE
   #undef INIT
   #undef ACC
   #undef EIGHT
  }
 }
}
