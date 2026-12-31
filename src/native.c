#define main novaasr_cli
#include "engine.h"
#undef main
#include "model.h"
#include <time.h>
#include <stdarg.h>
#include <errno.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#ifdef _WIN32
#include <io.h>
#include <wchar.h>
#else
#include <sys/time.h>
#endif
#define AR(a,n) ((Array){a,n})
#define PI 3.14159265358979323846
#define KINDS(X) X(unfold,6) X(finish,8) X(layernorm,4) X(heads,5) X(unheads,4) X(softmax,2) X(embed,8) X(cache_qkv,7) X(attend,7) X(shortlist,6) X(choose,12) X(advance,1) X(gemm64,6) X(gemm16,6) X(values,6) X(spectrum,10) X(normalize,3) X(qproject,4) X(local_attention,3) X(fused_ff,6)
#define ENUM(k,n) K_##k,
#define STR(k,n) #k,
#define COUNT(k,n) n,
enum { KINDS(ENUM) NK };
static const char *names[]={KINDS(STR)};
static int argcuda[]={KINDS(COUNT)};
enum {DIM=512,VOC=51864,STEPS=225,MAXT=1024,MAXS=16000*3600};
enum {BASE_BYTES=MODEL_BYTES-2*VOC*DIM,HEAD_BYTES=VOC*(DIM+12),IMAGE_BYTES=BASE_BYTES+HEAD_BYTES};
#ifdef REFERENCE
enum {MAXB=3,EB=1,ON_GPU=0};
#else
enum {MAXB=64,EB=4,ON_GPU=1};
#endif
typedef struct {float score,gap;int alt;} Trace;
static U word,trace,emb9;
static int continuous13;
static int search_depth=5,rounds=1,view12=0;


static unsigned rebased(unsigned w){return w>=W_enorm?w-2*VOC*DIM:w;}
#if defined(REFERENCE) && defined(__AVX2__) && defined(__FMA__) && !defined(NO_DENSE8) && !defined(TRAINING)
#define BYTE_DENSE
static int quantized_layer(int off){
 if(off<rebased(W_dnorm))return 0;
 for(int i=0;i<6;i++)if(off==rebased(dkv[i]))return 0;
 return 1;
}
#endif
#ifdef REFERENCE
#define BASEMEM (2*BASE_BYTES)
static int inner10(unsigned off){
 if(off==W_conv1)return 240;
 if(off==W_conv2)return 3*DIM;
 for(int j=0;j<6;j++)if(off==edown[j])return DIM*4;
 return DIM;
}
#else
#define BASEMEM BASE_BYTES
#endif
#define IMAGEMEM (BASEMEM+HEAD_BYTES)
#include "archive.h"
static int serial_prompt=0,classic=0;
static int T,batchsize=MAXB,direct=0,static_lanes=0,verify_only=0;
static unsigned char *model;static U *offsets;static D table;
static char device[160]="CPU reference";
static void step(int b);
static double timer(void){
#ifdef _WIN32
 LARGE_INTEGER t,f;QueryPerformanceFrequency(&f);QueryPerformanceCounter(&t);return t.QuadPart/(double)f.QuadPart;
#else
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;
#endif
}
static void *mem(size_t n){void *p=calloc(1,n);if(!p)fail("Out of host memory");return p;}
static float trig[800],hann[400],filters[80*201];static int ranges[160];
static void tables(void){
 for(int i=0;i<400;i++){double a=2*PI*i/400;trig[2*i]=cos(a);trig[2*i+1]=-sin(a);hann[i]=(.5-.5*cos(a))/32768;}
 double e[82];for(int i=0;i<82;i++){double m=i*(15+log(8.)*27/log(6.4))/81;e[i]=m<15?m*200/3:1000*exp((m-15)*log(6.4)/27);}
 for(int i=0;i<80;i++){
  ranges[2*i]=201;
  for(int j=0;j<=200;j++){
   double f=j*40,v=fmin((f-e[i])/(e[i+1]-e[i]),(e[i+2]-f)/(e[i+2]-e[i+1]));
   if(v>0){filters[i*201+j]=2*v/(e[i+2]-e[i]);ranges[i*2]=least(j,ranges[i*2]);ranges[i*2+1]=j+1;}
  }
 }
}
#ifdef REFERENCE
#include "reference.h"
#include "head.h"
#else
#include "driver.h"
#endif
#define LAUNCH(k,gx,gy,gz,block,...) invoke(K_##k,gx,gy,gz,block,(U[]){__VA_ARGS__})
#define GO(k,blocks,...) LAUNCH(k,blocks,1,1,256,__VA_ARGS__)
#define FLAT(k,count,...) GO(k,((count)+255)/256,__VA_ARGS__)
#define W(key) (weights+(U)rebased(key)*(halfbytes/2))
static U weights,mask,pcm,spans,tw,win,melbank,limits,logmel,mel,x,z,tmp,wide,packed,scores,kv[6],cache[6],logits,mx,mass,argmax,state,tokens,lengths,logs,ns,lanes;
static U enc[96],dec[96];static int ne,nd;
static U halfbuf(U n){return reserve(n*halfbytes);}
static U upload(const void *a,U len){U p=reserve(len);sendbuf(p,a,len);return p;}
static void embed9(void);
static void allocate(void){
 if(fn_batch_limit(ON_GPU)!=MAXB)fail("NovaASR batch bound mismatch");
 init_device();weights=upload_weights();
 #ifdef REFERENCE
 word=(U)(model+BASEMEM);
#else
 word=upload(model+BASE_BYTES,HEAD_BYTES);
#endif
#ifndef REFERENCE
 unsigned char *vocab=mem(50257*8+TABLE_BYTES);
 memcpy(vocab,model+IMAGEMEM,50257*8+TABLE_BYTES);
 offsets=(U*)vocab;table=(D){vocab+50257*8,TABLE_BYTES};
 free(model);model=NULL;
#endif
 embed9();
 U suppressed[VOC]={0};unsigned char bytes[VOC];
 fn_policy(AR(banned,sizeof banned/sizeof(U)),AR(suppressed,VOC));
 for(int i=0;i<VOC;i++)bytes[i]=suppressed[i];
 mask=upload(bytes,VOC);
 tw=upload(trig,sizeof trig);win=upload(hann,sizeof hann);melbank=upload(filters,sizeof filters);limits=upload(ranges,sizeof ranges);
 int capacity=batchsize;spans=reserve(capacity*8);
 logmel=reserve(capacity*MAXT*160*4);mel=ON_GPU?halfbuf(capacity*MAXT*160):logmel;
 U n=EB*MAXT*DIM;
 x=halfbuf(n*2);z=halfbuf(n*2);wide=halfbuf(n*4);packed=halfbuf(n*3);
 // Temporary projections never overlap encoder head tiles on CPU.
 tmp=ON_GPU?halfbuf(n*2):packed;
 scores=halfbuf(ON_GPU?(classic?EB*8*MAXT*MAXT:1):MAXT*MAXT);
 // Empty encoder regions become decoder self-attention storage.
 U regions[6]={wide,wide,packed,packed,x,z};
 if(!ON_GPU && (fn_cache_offset10(2,capacity,1)>n*4*halfbytes ||
    fn_cache_offset10(2,capacity,0)>n*3*halfbytes ||
    fn_cache_offset10(1,capacity,0)>n*2*halfbytes))fail("Invalid NovaASR decoder workspace");
 for(int i=0;i<6;i++){
  kv[i]=reserve((U)capacity*MAXT*(ON_GPU?DIM*4:16*68));
  cache[i]=ON_GPU?halfbuf(capacity*STEPS*DIM*2):regions[i]+fn_cache_offset10(i<4?i%2:0,capacity,i<2);
 }
 logits=ON_GPU?halfbuf(2*MAXB*VOC):wide;mx=reserve(4*MAXB*128);mass=reserve(2*MAXB*128);argmax=reserve(4*MAXB*128);
 tokens=reserve(64*STEPS*4);state=reserve(68*4);trace=reserve(64*STEPS*sizeof(Trace));lengths=reserve(MAXB*4);logs=reserve(MAXB*4);ns=reserve(MAXB*4);lanes=reserve(2*MAXB*4);
 ne=fn_schedule(0,AR(enc,96));nd=fn_schedule(1,AR(dec,96));
 if(ne!=51||nd!=69)fail("NovaASR schedule mismatch");syncgpu();
}
static void mm(U a,U b,U c,int m,int n,int k,int reps,int pv){
 int tile=(m<=64&&n<4096&&!pv)?16:64;
 invoke(pv?K_values:(tile==16?K_gemm16:K_gemm64),(n+63)/64,(m+tile-1)/tile,reps,128,(U[]){a,b,c,m,n,k});
}
#define mul(a,b,c,m,n,k) mm(a,b,c,m,n,k,1,0)
static void finish_op(U data,U bias,U res,int rows,int cols,int mode){
 FLAT(finish,rows*cols,data,W(bias),res,W(W_encpos),rows*cols,cols,mode,T);
}
static void common(int op,int l,int r,int text){
 unsigned w,b;
 switch(op){
 case 3:w=text?dsln[l]:esln[l];b=text?dslnb[l]:eslnb[l];break;
 case 7:w=text?dfln[l]:efln[l];b=text?dflnb[l]:eflnb[l];break;
 case 10:w=text?W_dnorm:W_enorm;b=text?W_dbias:W_ebias;break;
 case 13:w=dcln[l];b=dclnb[l];break;
 case 6:case 9:case 16:
  w=op==16?dco[l]:op==9?(text?ddown[l]:edown[l]):(text?dso[l]:eso[l]);
  b=op==16?dcob[l]:op==9?(text?ddownb[l]:edownb[l]):(text?dsob[l]:esob[l]);
  mul(op==9?wide:z,W(w),tmp,r,DIM,op==9?4*DIM:DIM);
  finish_op(tmp,b,x,r,DIM,2);return;
 case 8:
#ifndef REFERENCE
  if(!classic){
   LAUNCH(fused_ff,32,(r+63)/64,1,128,z,W(text?dexpand[l]:eup[l]),wide,r,W(text?dexpandb[l]:eupb[l]),DIM);
   return;
  }
#endif
  mul(z,W(text?dexpand[l]:eup[l]),wide,r,4*DIM,DIM);
  finish_op(wide,text?dexpandb[l]:eupb[l],0,r,4*DIM,1);return;
 default:fail("Invalid NovaASR operation");
 }
 GO(layernorm,r,x,W(w),W(b),z);
}
static void encode(int batch_n,int offset){
 int r=batch_n*T,n=r*DIM;
 for(int i=0;i<ne;i++){
  int op=enc[i]%256,l=enc[i]/256;
  if(op==1||op==2){
   int cols=op==1?80:DIM,rows=op==1?2*r:r,sz=rows*3*cols;
   U src=op==1?mel+offset*T*160*halfbytes:x;
   FLAT(unfold,sz,src,wide,sz,op,cols,T);
   mul(wide,W(op==1?W_conv1:W_conv2),x,rows,DIM,3*cols);
   finish_op(x,op==1?W_bias1:W_bias2,0,rows,DIM,op==1?1:3);
  }else if(op==4){
   mul(z,W(eqkv[l]),wide,r,DIM*3,DIM);
   FLAT(heads,n*3,wide,W(eqkvb[l]),packed,n*3,T);
  }else if(op==5){
#ifdef REFERENCE
   Heads10 attention={(const float*)packed,(float*)wide};
   schedule(attention10,&attention,8,4);
#else
   if(!classic){LAUNCH(local_attention,T/64,8*batch_n,1,128,packed,z,T);continue;}
   mm(packed,packed+n*halfbytes,scores,T,T,64,8*batch_n,0);
   GO(softmax,8*r,scores,T);
   mm(scores,packed+2*n*halfbytes,wide,T,64,T,8*batch_n,1);
#endif
   FLAT(unheads,n,wide,z,n,T);
  }else if(op==11){
#ifdef REFERENCE
   U dst=wide;
#else
   U dst=kv[l]+offset*T*DIM*2*halfbytes;
#endif
   mul(z,W(dkv[l]),dst,r,DIM*2,DIM);
#ifdef REFERENCE
   Cache10 *buf=(Cache10*)kv[l]+offset*T*16;
   float *bb=(float*)W(dkvb[l]);
   for(int t=0;t<r;t++)for(int j=0;j<16;j++)write10(buf+t*16+j,(float*)dst+t*2*DIM+j*64,bb+j*64);
#else
   finish_op(dst,dkvb[l],0,r,DIM*2,0);
#endif
  }else common(op,l,r,0);
 }
}
static void step(int b){
 for(int i=0;i<nd;i++){
  int op=dec[i]%256,l=dec[i]/256;
  switch(op){
   case 12:FLAT(embed,b*DIM,word,W(W_decpos),state,tokens,x,b,lanes,emb9);break;
   case 4:mul(z,W(dqkv[l]),wide,b,DIM*3,DIM);FLAT(cache_qkv,b*3*DIM,wide,W(dqkvb[l]),tmp,cache[l],state,b,lanes);break;
   case 5:case 15:GO(attend,b*8,tmp,op==5?cache[l]:kv[l],z,state,op==15,T,lanes);break;
   case 14:mul(z,W(dcq[l]),tmp,b,DIM,DIM);finish_op(tmp,dcqb[l],0,b,DIM,0);break;
   case 17:
#ifdef REFERENCE
    cpu_projection((float*)z,(float*)logits,b,*(int*)state?50257:VOC);
#else
    LAUNCH(qproject,(VOC+63)/64,(b+15)/16,1,128,z,word,logits,b);
#endif
    GO(shortlist,b*32,logits,mask,state,mx,mass,argmax);
    LAUNCH(choose,b,1,1,32,logits,mx,mass,argmax,state,tokens,lengths,logs,ns,b,lanes,trace);
    LAUNCH(advance,1,1,1,1,state);break;
   default:common(op,l,b,1);
  }
 }
}
#ifdef _WIN32
typedef wchar_t PathChar; static wchar_t *custom;
#define CUSTOM() _wfopen(custom,L"rb")
#define seek64 _fseeki64
#define tell64 _ftelli64
#else
typedef char PathChar; static char *custom;
#define CUSTOM() fopen(custom,"rb")
#define seek64 fseeko
#define tell64 ftello
#endif

int frame_index(const uint8_t*,int,int*,int,int*);
int decode_part(const uint8_t*,const int*,int,int,int,short*);
void convert_part(const short*,const float*,int,short*,int,int,int,int);
// Each worker independently decodes a bounded range with reservoir pre-roll,
// 31 samples of left context and 32 samples of right context for resampling.
typedef struct {const unsigned char *raw;int *off;int rate;short *out;int pad,tail,nf,bad[8],origin;U *energy;int samples;float melbank[160*64];} MP3;
static MP3 *indexed;static int index_requested;
// A local seek buffer keeps compressed recording size out of the working set.
static int decode8(MP3 *s,int first,int last,short *x){
 if(s->raw)return decode_part(s->raw,s->off,first,last,s->rate,x);
 int pre=first>32?first-32:0,count=last-pre,at=s->off[pre],size=s->off[last]-at;
 if(count<=0||count>560||size<1||size>1100000)return 0;
 int off[561];for(int i=0;i<=count;i++)off[i]=s->off[pre+i]-at;
 FILE*f=CUSTOM(); if(!f)return 0;
 unsigned char *bytes=mem(size);
 int ok=!seek64(f,at,SEEK_SET)&&fread(bytes,1,size,f)==size;
 fclose(f);if(ok)ok=decode_part(bytes,off,first-pre,count,s->rate,x);
 free(bytes);return ok;
}
static void convert_chunk(void *ptr,U a,U b,int id){
 MP3 *s=ptr;
  if(s->rate==16000&&s->nf==0){
  FILE*f=CUSTOM();
  if(!f||a<s->origin||b<a||b>s->samples||seek64(f,44+2*a,SEEK_SET)||fread(s->out+(a-s->origin),2,b-a,f)!=b-a)fail("PCM window read");
  fclose(f);return;
 }
 const int span=98304,step=s->rate/100;
 short *x=mem(((U)span*3+1152*4)*2);
 for(U pos=a;pos<b;pos+=span){
   U end=least(b,pos+span);
   int start=most(31,pos*step/160+s->pad)-31;
   int stop=(end-1)*step/160+s->pad+33;
   int frame=start/1152,last=least(s->nf,(stop+1151)/1152);
   int first=frame*1152,used=(last-frame)*1152;
   if(last<=frame || used+64>span*3+1152*4 ||
      !decode8(s,frame,last,x+31)){s->bad[id]=1;break;}
   if(first<s->pad)memset(x+31,0,least(used,s->pad-first)*2);
   int keep=s->nf*1152-s->tail-first;
   if(keep<0){s->bad[id]=1;break;}
   if(keep<used)memset(x+31+keep,0,(used-keep)*2);
   memset(x+31+used,0,66);
   convert_part(x,s->melbank,step,s->out,pos,end,first-s->pad,s->origin);
 }
 free(x);
}
static void energy_tiles(void *raw,U a,U b,int worker){
 MP3 *s=raw;MP3 part=*s;
 int span=1200*160;part.out=mem(span*2);
 for(U i=a;i<b;i++){
  int first=i*span,stop=least(s->samples,first+span);
  part.origin=first;convert_chunk(&part,first,stop,0);
  if(part.bad[0])fail("Decode error in energy scan");
  fn_energy((D){(unsigned char*)part.out,2*(stop-first)},AR(s->energy+i*1200,(stop-first+159)/160));
 }
 free(part.out);
}
static unsigned rd(const unsigned char *p){unsigned v;memcpy(&v,p,4);return v;}
static short *audio(const unsigned char *raw,int size,int *count){
 if(size>44&&!memcmp(raw,"RIFF",4)&&!memcmp(raw+8,"WAVE",4)){
  int fmt=0;
  for(U i=12;i+8<=size;){
   U len=rd(raw+i+4);if(i+8+len>size)break;
   if(!memcmp(raw+i,"fmt ",4)&&len>=16)fmt=rd(raw+i+8)==65537&&rd(raw+i+12)==16000&&rd(raw+i+20)==1048578;
   if(!memcmp(raw+i,"data",4)&&fmt&&len&&!(len%2)&&len<=2*MAXS){
    short *out=mem(len);memcpy(out,raw+i+8,len);*count=len/2;return out;
   }
   i+=8+len+(len&1);
  }
  fail("Use mono 16 kHz PCM16 WAV, up to 1 hour.");
 }
 MP3 *s=mem(sizeof(MP3));s->raw=raw;s->off=mem(300010*4);
 int info[3]={0};int nf=frame_index(raw,size,s->off,300010,info);
 if(!nf)fail("Use MPEG-1 Layer III MP3 or mono 16 kHz PCM16 WAV.");
 s->rate=info[0];s->pad=info[1];U samples=(U)nf*1152;
 if(samples<=s->pad+info[2])fail("Invalid MP3 delay");
 U n=((samples-s->pad-info[2])*16000+s->rate/2)/s->rate;
 if(!n||n>MAXS)fail("Expected up to 1 hour of audio");
 s->nf=nf;s->tail=info[2];
 for(int p=0;p<160;p++){
  double sum=0,c=14800./s->rate;
  for(int j=0;j<64;j++){
   double d=PI*c*(j-31-p/160.);double v=c*(d?sin(d)/d:1)*(.5-.5*cos(2*PI*j/63));
   s->melbank[p*64+j]=v;sum+=v;
  }
  for(int j=0;j<64;j++)s->melbank[p*64+j]/=sum;
 }
 if(index_requested && n>=16000*180 && size<96000000){
  s->samples=n;s->energy=mem(8*((n+159)/160));int tiles=(n+191999)/192000;
  schedule(energy_tiles,s,tiles,least(8,tiles));indexed=s;*count=n;return NULL;
 }
 s->out=mem(n*2);schedule(convert_chunk,s,n,least(8,1+n/160000));
 for(int i=0;i<8;i++)if(s->bad[i])fail("Broken MP3 frame");
 short *r=s->out;free(s->off);free(s);
 *count=n;return r;
}
typedef struct {int key,a,b,nt,cap,active,loop,estimate,flag,uncertain,rescued,tail,checked;float confidence;char text[6144];} Segment;
typedef struct {double read,plan,features,encoder,decoder,total,duration;int explored,accepted,removed,rows,kept,all,words,empty,limited,retry,used;U hash;} Stats;
#include "search.h"
#include "acoustic7.h"
// Rebuild just the requested PCM spans with enough context for the 400-sample STFT.
typedef struct {int *bounds,count;short *buf;Segment **list;} Gather;
static void gather_windows(void *p,U a,U b,int worker){
 Gather *g=p;
 for(int i=a;i<b;i++){
  MP3 part=*indexed;
  int first=(g->list[i]->a<2?0:g->list[i]->a-2)*160,stop=least(g->count,(g->list[i]->b+2)*160);
  int target=(i*2010+2)*160;
  int skip=160*g->list[i]->a-first;
  if(stop-first>2004*160)fail("Unsupported gather length");
  part.out=g->buf+target-skip;part.origin=first;
  convert_chunk(&part,first,stop,0);
  if(part.bad[0])fail("Failed to decode MP3 section");
  if(!first)for(int j=1;j<=200;j++)part.out[-j]=part.out[j];
  g->bounds[i*2]=target/160;g->bounds[i*2+1]=target/160+g->list[i]->b-g->list[i]->a;
 }
}
static void infer(Segment **seg,int n,int samples,Stats *st){
 int ranges_[128],maxlen=0;
 for(int i=0;i<n;i++){ranges_[2*i]=seg[i]->a;ranges_[2*i+1]=seg[i]->b;maxlen=most(maxlen,seg[i]->b-seg[i]->a);}
 T=fn_pad13(maxlen,ON_GPU,view12,continuous13);resetgraphs(T);
 if(T*2<maxlen||T>MAXT||T%(ON_GPU?64:32))fail("Audio context outside bounds");
 double start=timer();
 short *local=NULL;
 if(indexed){
  // The spectrum consumes these samples before the first projection.
  if(ON_GPU||(U)n*2010*320>4ULL*MAXT*DIM*4)fail("Invalid PCM buffer");
  local=(short*)wide;memset(local,0,(U)2010*320*n);Gather g={ranges_,samples,local,seg};
  schedule(gather_windows,&g,n,least(n,4));samples=n*2010*160;pcm=(U)local;
 }
 if(rounds&&seg[0]->active){
  Check7 job={seg,indexed?local:recording7,samples,ranges_};
  schedule(check7,&job,n,least(n,4));
 }
 sendbuf(spans,ranges_,8*n);
 int shift14=fn_onset14(continuous13,view12,maxlen,T);
 LAUNCH(spectrum,2*T,n,1,256,pcm,spans,samples,T,tw,win,melbank,limits,logmel,shift14);

 GO(normalize,n,logmel,mel,T*160);syncgpu();
 double t1=timer();st->features+=t1-start;
#ifdef REFERENCE
 _Static_assert(MAXT*DIM*4>=2048*1024,"Activation buffer");
 encode_scratch13=(unsigned char*)z+MAXT*DIM*4;
#endif
 for(int i=0;i<n;i+=EB)encode(least(n-i,EB),i);
#ifdef REFERENCE
 encode_scratch13=NULL;
#endif
 syncgpu();double t2=timer();st->encoder+=t2-t1;
 int ids[128],len[64],counters[2],tok[STEPS*64];float lp[64],sil[64];
 for(int i=0;i<n;i++)ids[i]=ids[i+n]=i;
 int initial[4]={0,0,T,serial_prompt?0:n};
 sendbuf(lanes,ids,n*8);sendbuf(state,initial,16);fillbuf(lengths,255,n*4);fillbuf(logs,0,n*4);
 int b=n;
 // Parallel causal prefill. Each lane supplies two prompt positions.
 if(!serial_prompt)step(2*b);
 for(int s=serial_prompt?0:2;s<STEPS&&b;){
  int times=least(STEPS-s,fn_advance_count(b,ON_GPU));
  for(int j=0;j<times;j++)replay(b);
  s+=times;st->all+=times*n;st->kept+=times*b;
  syncgpu();readbuf(counters,state,8);readbuf(len,lengths,4*n);
  if(counters[0]!=s||counters[1]>n)fail("GPU step counter mismatch");
  if(counters[1]==n)break;
  if(!static_lanes&&counters[1]!=n-b){
   U finished[64],active[64];for(int j=0;j<n;j++)finished[j]=len[j]>=0;
   b=fn_compact(AR(finished,n),AR(active,n));
   if(b!=n-counters[1])fail("NovaASR compaction mismatch");
   for(int j=0;j<b;j++)ids[j]=active[j];
   sendbuf(lanes,ids,b*4);
  }
 }
 readbuf(tok,tokens,64*(counters[0]-1)*4);readbuf(lp,logs,n*4);readbuf(sil,ns,n*4);
 if(rounds)refine(tok,len,n,counters[0]-1,st);
 for(int i=0;i<n;i++){
  if((rd((unsigned char*)&lp[i])&0x7f800000)==0x7f800000||(rd((unsigned char*)&sil[i])&0x7f800000)==0x7f800000||sil[i]<0||sil[i]>1.01f)fail("Nonfinite output");
  Segment *q=seg[i];q->cap=len[i]<0;q->nt=q->cap?STEPS-1:len[i];
  if(q->nt>=STEPS)fail("Invalid token length");
  q->confidence=lp[i]/(q->nt+1);
  if(!fn_accept(sil[i],lp[i]/(q->nt+1))){q->nt=0;continue;}
  U words[STEPS],out[32768];int bytes=0;
  for(int j=0;j<q->nt;j++){
   int id=tok[j*64+i];if(id<0||id>=50256)fail("Invalid token");
   words[j]=id;bytes+=(offsets[id+1]-offsets[id])/2;
  }
  if(bytes>=sizeof q->text)fail("Token overflow");
  q->loop=rounds>0&&q->b-q->a>=800&&fn_looped(AR(words,q->nt));
  int sz=fn_decode(AR(words,q->nt),table,AR(offsets,50257),AR(out,32768));
  int k=0;for(int j=0;j<sz;j++)if(k||out[j]>32)q->text[k++]=(char)out[j];
  q->text[k]=0;
 }
 if(!serial_prompt){st->kept+=2*n;st->all+=2*n;}st->decoder+=timer()-t2;st->rows+=n;
}
static int by_context(const void *a,const void *b){
 const Segment *l=*(Segment *const*)a,*r=*(Segment *const*)b;
 return l->key==r->key ? l->a-r->a : l->key-r->key;
}
static void groups(Segment **list,int n,int samples,Stats *s){
 qsort(list,n,sizeof(*list),by_context);
 for(int j=0;j<n;){
  int count=1; continuous13=list[j]->key>2048;
  while(count<batchsize && j+count<n && list[j]->key==list[j+count]->key)count++;
  infer(list+j,count,samples,s);j+=count;
 }
}
#include "shared14.h"
static void load_assets(FILE *f){
 if(!f||seek64(f,0,SEEK_END))fail("Cannot open novaasr-q8.bin");
 U bytes=tell64(f);rewind(f);
 if(bytes<=storedsize()||bytes>storedsize()+4000000)fail("Bad model size");
 model=mem(IMAGEMEM+50257*8+TABLE_BYTES);
 readq(f,model);delta14=read_delta14(f,bytes-storedsize());
 fclose(f);offsets=(U*)(model+IMAGEMEM);table=(D){model+IMAGEMEM+50257*8,TABLE_BYTES};
 for(int i=0;i<50256;i++)if(offsets[i+1]<offsets[i]||offsets[i+1]>TABLE_BYTES||(offsets[i]%2))fail("Bad vocabulary");
 tables(); prepare7(); allocate();
}
static short *read_pcm(int *samples){
 FILE *f=CUSTOM();if(!f)fail("Cannot open audio");
 seek64(f,0,SEEK_END);U n=tell64(f);rewind(f);
 if(!n||n>256*1024*1024)fail("Expected a file up to 256 MiB");
  // Direct PCM reads for canonical mono WAV files. Other WAVs keep the v1 loader.
 if(index_requested&&custom&&n>=5760044&&n<=44+2ULL*MAXS){
  unsigned char h[44];rewind(f);
  if(fread(h,1,44,f)==44&&!memcmp(h,"RIFF",4)&&!memcmp(h+8,"WAVEfmt ",8)&&
     rd(h+16)==16&&rd(h+20)==65537&&rd(h+24)==16000&&rd(h+32)==1048578&&
     !memcmp(h+36,"data",4)&&rd(h+40)==n-44&&!(n&1)){
   fclose(f);MP3*s=mem(sizeof(MP3));s->rate=16000;*samples=s->samples=(n-44)/2;
   s->energy=mem(8*((s->samples+159)/160));int tiles=(s->samples+191999)/192000;
   schedule(energy_tiles,s,tiles,least(tiles,4));indexed=s;return NULL;
  }
  rewind(f);
 }
 unsigned char *raw=mem(n);if(fread(raw,1,n,f)!=n)fail("Short audio read");fclose(f);
 short *s=audio(raw,n,samples);
 if(indexed)indexed->raw=NULL;
 free(raw);return s;
}

// Retry only when acoustic and token evidence justify a split. Keep
// candidate scores within this utterance. No transcript state crosses clips.
static void select_pair(Segment *r,Segment *u,Segment *v,int bed){
   int adopt=strlen(u->text)+strlen(v->text)>strlen(r->text);
   if(r->uncertain&&!r->cap){
    float combined=(u->confidence*(u->nt+1)+v->confidence*(v->nt+1))/(u->nt+v->nt+2);
    adopt=u->nt&&v->nt&&!u->loop&&!v->loop&&!u->cap&&!v->cap&&
       fn_revise9(r->confidence,combined,words7(r->text),words7(u->text)+words7(v->text));
   }
   if(r->loop&&!r->cap)adopt=!u->cap&&!v->cap&&!u->loop&&!v->loop&&u->nt&&v->nt&&
       (u->nt+v->nt)*3>=r->nt*2&&(u->nt+v->nt)*4<=5*r->nt;
   if(r->tail||fn_missing13(bed,r->b-r->a,r->estimate,words7(r->text))){
    int wc=words7(u->text)+words7(v->text);
    adopt=u->nt&&v->nt&&!u->loop&&!v->loop&&!u->cap&&!v->cap&&wc>=words7(r->text)+3&&
        wc<=r->estimate*2 && u->confidence>-.75f && v->confidence>-.75f;
   }
   // Separate halves must both be plausible. A fluent second half
   // cannot mask a weak first half over music.
   if(r->tail&&(u->confidence<-.39f||v->confidence<-.39f))adopt=0;
   if(bed&&!r->cap&&(u->confidence<-.70f||v->confidence<-.70f))adopt=0;
   if(strlen(u->text)+strlen(v->text)+2>=sizeof r->text)adopt=0;
   if(adopt){
    snprintf(r->text,sizeof r->text,"%s%s%s",u->text,*u->text&&*v->text?" ":"",v->text);
    r->cap=u->cap||v->cap;r->rescued=u->nt&&v->nt&&u->confidence>-.55f&&v->confidence>-.55f&&
       !fn_sparse(r->b-r->a,words7(r->text),r->estimate);
   }
}

// NovaASR scheduling for batches of independent utterances. Frames in
// the split planner are local. Decoder start/end addresses are global.
typedef struct {
 short *audio;
 int samples,base,frames,bed,count;
 U *energy;
 Segment *segments;
} Clip;
static void job15(Segment **work,int *used,Segment *s,int bed){
 s->key=fn_bucket15(s->b-s->a,ON_GPU,bed);
 work[(*used)++]=s;
}
static void plan15(Clip *c){
 int n=c->frames=(c->samples+159)/160;
 c->energy=indexed?indexed->energy:mem(n*sizeof(U));
 if(!indexed)fn_energy((D){(unsigned char*)c->audio,c->samples*2},AR(c->energy,n));
 c->bed=fn_bed(AR(c->energy,n));
 int upper=fn_limit12(c->bed,0),cap=fn_capacity13(n);
 U *ends=mem(cap*sizeof(U)),*order=mem(cap*sizeof(U));
 int count=fn_plan(AR(c->energy,n),upper*3/5,upper,AR(ends,cap),AR(order,cap));
 c->count=order[count];
 if(c->count>=cap)fail("Invalid NovaASR plan");
 c->segments=mem(c->count*sizeof(Segment));
 for(int j=0;j<c->count;j++){
  Segment *s=c->segments+j;
  s->a=ends[j]+c->base;s->b=ends[j+1]+c->base;
 }
 for(int i=0;i<count;i++)c->segments[order[i]].active=1;
 free(ends);free(order);
}
static void submit15(short *s,int samples){
#ifdef REFERENCE
 pcm=(U)s;
#else
 static int capacity=0;
 if(samples>capacity){
  if(capacity){CALL(cuMemFree_v2(pcm));gpu_reserved-=2*capacity;}
  capacity=(samples+65535)&~65535;pcm=reserve(2*capacity);
 }
 sendbuf(pcm,s,2*samples);syncgpu();
#endif
}
static void run15(Clip *clips,int count,int framed){
 int total=0,samples=0;
 Stats stats={0};
 short *s=clips[0].audio;
 if(count>1){
  for(int i=0;i<count;i++)samples+=fn_guard15(clips[i].samples);
  s=mem(samples*sizeof(short));
  int cursor=0;
  for(int i=0;i<count;i++){
   Clip *c=clips+i;int at=cursor+320;c->base=at/160;
   memcpy(s+at,c->audio,2*c->samples);
   for(int j=1;j<=200&&j<c->samples;j++)s[at-j]=s[at+j];
   cursor+=fn_guard15(c->samples);
  }
 }else samples=clips->samples;
 for(int i=0;i<count;i++){plan15(clips+i);total+=clips[i].count;}
 Segment **work=mem(2*total*sizeof(*work));
 Segment **parents=mem(total*sizeof(*parents));
 int used=0;
 for(int i=0;i<count;i++){
  Clip *c=clips+i;
  for(int j=0;j<c->count;j++)if(c->segments[j].active)job15(work,&used,c->segments+j,c->bed);
 }
 if(used){
  submit15(s,samples);recording7=s;groups(work,used,samples,&stats);recording7=NULL;
 }
 int retry=0;used=0;
 Segment *pairs=mem(2*total*sizeof(Segment));
 for(int i=0;i<count;i++){
  Clip *c=clips+i;
  for(int j=0;j<c->count;j++){
   Segment *r=c->segments+j;if(!r->active)continue;
   int len=r->b-r->a,w=words7(r->text);
   r->flag=fn_sparse(len,w,r->estimate);
   r->uncertain=fn_review9(len,r->nt,r->confidence,r->flag);
   r->tail=fn_tail13(c->bed,len,r->estimate,w,r->confidence);
   int miss=fn_missing13(c->bed,len,r->estimate,w);
   if(!fn_split15(len,r->loop||r->tail||r->uncertain||miss||fn_retry(len,r->nt,r->cap)))continue;
   int a=r->a-c->base,b=r->b-c->base,mid=(a+b)/2;
   int cut=fn_pause9(AR(c->energy,c->frames),miss?a+200:mid-100,miss?b-200:mid+101);
   Segment *u=pairs+2*retry,*v=u+1;
   parents[retry++]=r;
   u->a=r->a;u->b=v->a=cut+c->base;v->b=r->b;
   job15(work,&used,u,c->bed);job15(work,&used,v,c->bed);
  }
 }
 if(used)groups(work,used,samples,&stats);
 for(int j=0;j<retry;j++)select_pair(parents[j],pairs+2*j,pairs+2*j+1,parents[j]->key>2048);
 for(int i=0;i<count;i++){
  Clip *c=clips+i;
  size_t size=0;
  char *out=mem((sizeof(c->segments[0].text)+1)*c->count+1);
  for(int j=0;j<c->count;j++){
   Segment *r=c->segments+j;
   if(!*r->text || fn_doubt12(c->bed,r->b-r->a,words7(r->text),r->flag,r->confidence,r->rescued))continue;
   if(size)out[size++]='\n';
   size_t z=strlen(r->text);memcpy(out+size,r->text,z);size+=z;
  }
  uint32_t bytes=size;
  if(framed&&fwrite(&bytes,4,1,stdout)!=1)fail("Short response");
  if(fwrite(out,1,size,stdout)!=size)fail("Short response");
  if(!framed)putchar('\n');
  free(out);free(c->energy);free(c->segments);free(c->audio);
 }
 if(fflush(stdout))fail("Output unavailable");
 free(pairs);free(parents);free(work);if(count>1)free(s);
 if(indexed){free(indexed->off);free(indexed);indexed=NULL;}
}
