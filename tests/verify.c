#define REFERENCE
#define PORTABLE
#define BUILTIN_BLAS
#include "native.c"
#include <assert.h>
static void rows_test14(void){
 static signed char w[128*DIM];static short q[6*DIM];
 static float gain[128],scale[6],bias[128],test[6*VOC],ref[6*VOC];
 for(int i=0;i<128;i++){
  for(int d=0;d<DIM;d++)w[i*DIM+d]=i==0?127:i==1?-127:(i*113+d*107)%255-127;
  gain[i]=1;
 }
 for(int r=0;r<6;r++){scale[r]=1;
  for(int d=0;d<DIM;d++)q[r*DIM+d]=r==0?32767:r==1?-32767:((r*131+d*719)%65535)-32767;
 }
 selectq();RangeFn fast=choose_head14();
 for(int n=1;n<=6;n++){
  ProjectRows a={w,gain,bias,scale,q,ref,n};project_rows(&a,0,128,0);
  a.out=test;memset(test,0,sizeof test);
  fast(&a,0,59,0);fast(&a,59,128,0);
  for(int r=0;r<n;r++)for(int i=0;i<128;i++){
   int sum=0;for(int j=0;j<DIM;j++)sum+=w[i*DIM+j]*q[r*DIM+j];
   assert(test[r*VOC+i]==(float)sum&&ref[r*VOC+i]==(float)sum);
  }
 }
 puts("Exact 512-channel CPU head for batches 1 through 6");
}
int main(int argc,char **argv){
 rows_test14();
 assert(argc==2);FILE*f=fopen(argv[1],"rb");assert(f);
 fseek(f,0,SEEK_END);long n=ftell(f);
 fseek(f,storedsize()-50257*4-TABLE_BYTES-HEAD_BYTES,SEEK_SET);
 signed char *raw=mem(HEAD_BYTES);assert(fread(raw,1,HEAD_BYTES,f)==HEAD_BYTES);
 word=(U)raw;fseek(f,storedsize(),SEEK_SET);delta14=read_delta14(f,n-storedsize());fclose(f);
 const unsigned *a=delta14+VOC,*patch=a+VOC+1;
 unsigned changes=0;
 FILE*out=NULL;
 for(int id=0;id<VOC;id++){
  const signed char *got=lookup10(id);
  if(out)assert(fwrite(got,1,DIM,out)==DIM);
  for(int d=0;d<DIM;d++){
   unsigned lo=a[id],stop=a[id+1],hi=stop;
   while(lo<hi){unsigned mid=(hi+lo)>>1;if((patch[mid]>>8)<(unsigned)d)lo=mid+1;else hi=mid;}
   signed char v=raw[id*DIM+d];
   if(lo<stop&&(patch[lo]>>8)==(unsigned)d){v=(signed char)(patch[lo]&255);changes++;}
   assert(v==got[d]);
  }
 }
 if(out){assert(fwrite(delta14,4,VOC,out)==VOC);assert(!fclose(out));}
 assert(changes==nedit14);
 printf("Checked %d input rows and %u corrections against a host simulation of the device lookup.\n",VOC,changes);
}
