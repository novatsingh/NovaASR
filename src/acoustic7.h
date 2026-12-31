// 25 Hz acoustic coverage estimator, trained on 16 kHz speech. The CTC
// space occupancy and the frame density head estimate missing words.
// No training transcript or benchmark vocabulary is stored here.
#include "student.h"
static float kernels7[19968],taps7[512],c7[256],s7[256];
static int rev7[512],freq7[34];
static const short *recording7;
static void prepare7(void){
 const unsigned char *p=acoustic_codes;float *w=kernels7;
 for(int l=0;l<4;l++){
  int n=l==3?32:48,k=l==0?96:l==3?48:144;
  for(int r=0;r<n;r++){
   float scale;memcpy(&scale,p,4);p+=4;
   for(int i=0;i<k;i+=2){*w++=((*p&15)-7)*scale;*w++=((*p>>4)-7)*scale;p++;}
  }
 }
 if(p-acoustic_codes!=sizeof acoustic_codes||w-kernels7!=19968)fail("Inconsistent acoustic weights");
 for(int i=0;i<512;i++){
  taps7[i]=(.5-.5*cos(2*PI*i/511))/16;
  int b=0;for(int j=0;j<9;j++)b=b*2+((i>>j)&1);rev7[i]=b;
  if(i<256){c7[i]=cos(2*PI*i/512);s7[i]=-sin(2*PI*i/512);}
 }
 for(int i=0;i<34;i++)freq7[i]=lround(700*(exp(log(1.+8000./700)*i/33)-1)*512/16000);
}
static void bands7(const short *pcm,int count,float *v){
 float re[512],im[512]={0},pow2[257];
 for(int l=0;l<512;l++)re[rev7[l]]=l<count?pcm[l]*taps7[l]:0;
 for(int w=1;w<512;w*=2)for(int i=0;i<512;i+=2*w)for(int j=0;j<w;j++){
  int a=i+j,b=a+w,k=j*(256/w);
  float x=c7[k]*re[b]-s7[k]*im[b],y=c7[k]*im[b]+s7[k]*re[b];
  re[b]=re[a]-x;im[b]=im[a]-y;re[a]+=x;im[a]+=y;
 }
 for(int i=0;i<=256;i++)pow2[i]=re[i]*re[i]+im[i]*im[i];
 for(int j=0;j<32;j++){
  float s=0;int l=freq7[j],m=freq7[j+1],r=freq7[j+2];
  for(int z=l;z<m;z++)s+=pow2[z]*(z-l)/(m-l);
  for(int z=m;z<r;z++)s+=pow2[z]*(r-z)/(r-m);
  v[j]=fminf(127,nearbyintf(8*logf(1+s)-128));
 }
}
static int estimate7(const short *pcm,int samples){
 int t=(samples+639)/640;if(t<1||t>500)return 0;
 float *buf=mem(2*48*t*sizeof(float)),*x=buf,*y=buf+48*t;
 float means[32]={0};
 for(int i=0;i<t;i++){bands7(pcm+640*i,samples-640*i,x+i*32);for(int j=0;j<32;j++)means[j]+=x[i*32+j];}
 for(int i=0;i<32*t;i++)x[i]=fminf(4,fmaxf(-4,(x[i]-means[i%32]/t)*.05f));
 float *w=kernels7;
 for(int l=0;l<4;l++){
  int n=l==3?32:48,d=l==0?32:48,k=l==3?48:3*d,g=l==3?0:1<<l;
  for(int i=0;i<t;i++){
   float tile[144];
   for(int u=0;u<k/d;u++)memcpy(tile+u*d,x+most(0,least(t-1,i+(u-1)*g))*d,d*4);
   for(int j=0;j<n;j++){
    float dot=0;const float *row=w+j*k;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 h=_mm256_setzero_ps();
    for(int z=0;z<k;z+=8)h=_mm256_fmadd_ps(_mm256_loadu_ps(tile+z),_mm256_loadu_ps(row+z),h);
    float tmp7[8];_mm256_storeu_ps(tmp7,h);for(int z=0;z<8;z++)dot+=tmp7[z];
    #else
    for(int z=0;z<k;z++)dot+=tile[z]*row[z];
    #endif
    y[i*n+j]=g?fmaxf(0,fminf(6,dot)):dot;
   }
  }
  float *swap=x;x=y;y=swap;w+=n*k;
 }
 float density=0,spaces=1;
 for(int i=0;i<t;i++){
  float *v=x+i*32,hi=v[0],z=0;
  for(int j=1;j<29;j++)hi=fmaxf(hi,v[j]);
  for(int j=0;j<29;j++)z+=expf(v[j]-hi);
  spaces+=expf(v[27]-hi)/z;density+=1/(1+expf(3-v[29]));
 }
 free(buf);return (int)lrintf(.8f*density+.2f*spaces);
}
typedef struct {Segment**seg;const short *audio;int samples,*bounds;} Check7;
static void check7(void *raw,U a,U b,int tid){
 Check7*c=raw;
 for(int i=a;i<b;i++){
  int start=c->bounds[2*i]*160,stop=least(c->samples,c->bounds[2*i+1]*160);
  if(stop>start)c->seg[i]->estimate=estimate7(c->audio+start,stop-start);
 }
}
static int words7(const char *s){
 int space=1,n=0;for(;*s;s++){if((unsigned char)*s>32&&space)n++;space=(unsigned char)*s<=32;}return n;
}
