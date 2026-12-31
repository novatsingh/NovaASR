// Portable little-endian v6 checkpoint. Blocks of 64 matrix elements use one
// binary16 scale and 64 signed bytes. Execution uses expanded fp16 and fp32.
// The 1024 encoder and 225 decoder positions cover every supported context.
#define RAW_BYTES (IMAGE_BYTES+50257*8+TABLE_BYTES)
#define BIT6 0x36415352u
static unsigned storedsize(void){
 unsigned n=4+HEAD_BYTES+TABLE_BYTES+50257*4;
 for(int j=0;j<sizeof layout/sizeof layout[0];j++){
  unsigned off=layout[j][0],len=layout[j][1];if(off==W_word)continue;
  if(off==W_encpos)n+=1024*DIM*2;
  else if(off==W_decpos)n+=STEPS*DIM*2;
  else n+=layout[j][2]?len/64*66:len*4;
 }
 return n;
}
#ifdef EXPORT_Q8
static void put(FILE *f,const void *data,size_t n){if(fwrite(data,1,n,f)!=n)abort();}
static void writeq(FILE *f,unsigned char *model){
 unsigned head=BIT6;put(f,&head,4);
 for(int j=0;j<sizeof layout/sizeof layout[0];j++){
  unsigned off=layout[j][0],n=layout[j][1];if(off==W_word)continue;
  unsigned char *src=model+rebased(off);
  if(off==W_encpos||off==W_decpos){
   n=(off==W_encpos?1024:STEPS)*DIM;
   for(int i=0;i<n;i++){_Float16 v=((float*)src)[i];put(f,&v,2);}
  }else if(!layout[j][2])put(f,src,n*4);
  else{
   if(n%64)abort();
   for(int i=0;i<n;i+=64){
    const _Float16 *v=(const _Float16*)src+i;float m=1e-7f;
    for(int k=0;k<64;k++)m=fmaxf(m,fabsf(v[k]));
    signed char codes[64];float scale=m/127.f;
    for(int pass=0;pass<3;pass++){
     float num=0,den=0;
     scale=fmaxf(6.e-8f,(_Float16)scale);
     for(int k=0;k<64;k++){
      int q=lrintf(fminf(127,fmaxf(-127,(float)v[k]/scale)));
      codes[k]=q;num+=q*(float)v[k];den+=q*q;
     }
     if(pass<2&&den>0)scale=num/den;
    }
    _Float16 s=scale;put(f,&s,2);put(f,codes,64);
   }
  }
 }
 put(f,model+BASE_BYTES,HEAD_BYTES);
 for(int i=0;i<50257;i++){unsigned a=((U*)(model+IMAGE_BYTES))[i];put(f,&a,4);}
 put(f,model+IMAGE_BYTES+50257*8,TABLE_BYTES);
 if(ftell(f)!=storedsize())abort();
}
#else
static void fetchq(FILE *f,void *p,size_t n){if(fread(p,1,n,f)!=n)fail("Truncated compact weights");}
static void readq(FILE *f,unsigned char *dst){
 unsigned version=0;fetchq(f,&version,4);if(version!=BIT6)fail("Incompatible weights");
 for(int j=0;j<sizeof layout/sizeof layout[0];j++){
  unsigned off=layout[j][0],n=layout[j][1];if(off==W_word)continue;
  unsigned char *ptr=dst+rebased(off);
#ifdef REFERENCE
  ptr=dst+rebased(off)*2;
#endif
  if(off==W_encpos||off==W_decpos){
   n=(off==W_encpos?1024:STEPS)*DIM;
   _Float16 *p=(_Float16*)ptr;fetchq(f,p,2*n);
   for(int i=n-1;i>=0;i--){_Float16 value;memcpy(&value,ptr+2*i,2);float val=value;memcpy(ptr+4*i,&val,4);}
  }else if(!layout[j][2])fetchq(f,ptr,n*4);
  else{
#ifdef REFERENCE
   if(!quantized_layer(rebased(off))){
    int k=inner10(off),rows=n/k;
    if(n%k||rows%16||k>2048)fail("Unsupported packed shape");
    float *scale=(float*)(ptr+n);int *zero=(int*)(scale+rows);
    float vals[2048];unsigned char block[66];
    for(int r=0;r<rows;r++){
     float hi=1e-10f;
     for(int a=0;a<k;a++){
      if((r*k+a)%64==0)fetchq(f,block,66);
      _Float16 d;memcpy(&d,block,2);
      vals[a]=((signed char*)block)[2+(r*k+a)%64]*(float)d;
      hi=fmaxf(hi,fabsf(vals[a]));
     }
     float inv=127.f/hi;scale[r]=hi/127.f;
     int sum=0;
     for(int a=0;a<k;a++){
      int v=lrintf(vals[a]*inv);sum+=v;
      ptr[(r/16)*k*16+(a/4)*64+(r%16)*4+(a%4)]=(unsigned char)v;
     }
     zero[r]=-128*sum;
    }
    continue;
   }
#endif
   for(int i=0;i<n;){
    unsigned char block[66*128];int chunk=least(n-i,64*128);
    fetchq(f,block,chunk/64*66);
    for(int k=0;k<chunk;k+=64){
     const signed char *b=(signed char*)block+k/64*66;
     _Float16 h;memcpy(&h,b,2);float s=h;
     #ifdef BYTE_DENSE
     if(quantized_layer(rebased(off))){
      memcpy(ptr+i+k,b+2,64);
      ((float*)(ptr+n))[(i+k)/64]=s;
      continue;
     }
     #endif
     for(int t=0;t<64;t++)((_Float16*)ptr)[i+k+t]=s*b[2+t];
    }
    i+=chunk;
   }
  }
 }
 fetchq(f,dst+BASEMEM,HEAD_BYTES);
 for(int i=0;i<50257;i++){unsigned a;fetchq(f,&a,4);((U*)(dst+IMAGEMEM))[i]=a;}
 fetchq(f,dst+IMAGEMEM+50257*8,TABLE_BYTES);
}
#endif
