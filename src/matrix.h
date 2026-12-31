// NovaASR CPU matrix worker, row-major A x B, with B either transposed or contiguous.
// Accumulate 6 by 16 outputs, strip-mine K and reuse each packed B panel.
typedef struct {int m,n,k,trans;const float *a,*b;float *c;} PanelJob;
static void mat_columns(void *ptr,U first,U last,int thread){
 PanelJob *p=ptr;int m=p->m,k=p->k,n=p->n;
 float packed[16*192] __attribute__((aligned(32)));
 for(int h=0;h<k;h+=192){
  int stop=least(192,k-h);
  for(int col=16*first;col<16*last;col+=16){
   if(p->trans==2){
    for(int a=0;a<16;a+=4)for(int l=0;l<stop;l+=4){
      const _Float16 *q=(const _Float16*)p->b+(col+a)*k+h+l;
      #define HALFROW(j) _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(q+(j)*k)))
      __m128 u=HALFROW(0),v=HALFROW(1),w=HALFROW(2),x=HALFROW(3);
      #undef HALFROW
      _MM_TRANSPOSE4_PS(u,v,w,x);
      float*r=packed+l*16+a;_mm_store_ps(r,u);_mm_store_ps(r+16,v);_mm_store_ps(r+32,w);_mm_store_ps(r+48,x);
    }
   }else if(p->trans){
    for(int a=0;a<16;a+=4)for(int l=0;l<stop;l+=4){
     const float *q=p->b+(col+a)*k+h+l;
     __m128 u=_mm_loadu_ps(q),v=_mm_loadu_ps(q+k),w=_mm_loadu_ps(q+2*k),x=_mm_loadu_ps(q+3*k);
     _MM_TRANSPOSE4_PS(u,v,w,x);
     float*r=packed+l*16+a;_mm_store_ps(r,u);_mm_store_ps(r+16,v);_mm_store_ps(r+32,w);_mm_store_ps(r+48,x);
    }
   }else for(int l=0;l<stop;l++)memcpy(packed+l*16,p->b+(h+l)*n+col,64);
   int row=0;
   for(;row+6<=m;row+=6){
    const float *a=p->a+row*k+h;float*c=p->c+row*n+col;
    #define ROWS(op) op(0) op(1) op(2) op(3) op(4) op(5)
    #define ACC(i) __m256 x##i=h?_mm256_loadu_ps(c+i*n):_mm256_setzero_ps(),y##i=h?_mm256_loadu_ps(c+i*n+8):_mm256_setzero_ps();
    ROWS(ACC)
    for(int l=0;l<stop;l++){
     __m256 b=_mm256_load_ps(packed+l*16),d=_mm256_load_ps(packed+l*16+8);
     #define UPDATE(i) {__m256 v=_mm256_broadcast_ss(a+i*k+l);x##i=_mm256_fmadd_ps(v,b,x##i);y##i=_mm256_fmadd_ps(v,d,y##i);}
     ROWS(UPDATE)
    }
    #define STORE(i) _mm256_storeu_ps(c+i*n,x##i);_mm256_storeu_ps(c+i*n+8,y##i);
    ROWS(STORE)
    #undef STORE
    #undef ACC
    #undef ROWS
    #undef UPDATE
   }
   for(;row<m;row++){
    float*c=p->c+row*n+col;
    __m256 u=h?_mm256_loadu_ps(c):_mm256_setzero_ps(),v=h?_mm256_loadu_ps(c+8):_mm256_setzero_ps();
    for(int l=0;l<stop;l++){
     __m256 f=_mm256_set1_ps(p->a[row*k+h+l]);
     u=_mm256_fmadd_ps(f,_mm256_load_ps(packed+l*16),u);
     v=_mm256_fmadd_ps(f,_mm256_load_ps(packed+l*16+8),v);
    }_mm256_storeu_ps(c,u);_mm256_storeu_ps(c+8,v);
   }
  }
 }
}
static void cblas_sgemm(int order,int ta,int tb,int m,int n,int k,float alpha,const float*a,int lda,const float*b,int ldb,float beta,float*c,int ldc){
 if(ta!=111||order!=101||n%16||k%4||ldc!=n||lda!=k||ldb!=(tb==112?k:n)||alpha!=1||beta!=0)fail("Unsupported matrix shape");
 PanelJob job={m,n,k,tb==112,a,b,c};schedule(mat_columns,&job,n/16,4);
}
static void bind_math(void){}
