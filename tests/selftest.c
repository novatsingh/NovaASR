#define main novaasr_test_main
#include "engine.h"
#undef main
#include <assert.h>
#define V(p,n) ((Array){(p),(n)})
int main(void) {
 for(int n=1;n<2001;n++){assert(fn_guard15(n*160-1)==(n+4)*160);assert(fn_bucket15(n,1,0)==fn_pad13(n,1,0,0));assert(fn_bucket15(n,0,1)==2048+fn_pad13(n,0,0,1));assert(fn_split15(n,1)==(n>=420));assert(!fn_split15(n,0));}
 U e[10001],order[40],ends[40],tape[96];int trials=0;
 assert(fn_review9(1000,18,-.9,0));assert(!fn_review9(900,30,-.05,1));
 assert(fn_forks9(60,15,0)==4&&fn_forks9(60,20,1)==8&&fn_forks9(20,0,1)==0);
 assert(fn_revise9(-.8,-.5,12,10)&&!fn_revise9(-.8,-.5,12,5));
 assert(fn_compatible9(900,900)&&!fn_compatible9(300,1500));
 for(int i=0;i<1600;i++)e[i]=(i>=602&&i<611)?0:900;
 assert(fn_plan(V(e,1600),1200,2000,V(ends,20),V(order,20))==2 && ends[1]==606);
 for(int i=602;i<611;i++)e[i]=1;
 assert(fn_plan(V(e,1600),1200,2000,V(ends,20),V(order,20))==1);
 assert(fn_onset14(0,0,1000,512)==8 && fn_onset14(0,0,1023,512)==0);
 assert(fn_onset14(1,0,1000,512)==0 && fn_onset14(0,2,1000,512)==20);
 assert(fn_hint14(3)<fn_hint14(5));
 assert(fn_missing13(0,772,17,4) && !fn_missing13(1,772,17,4));
 // A strong gap just after the hard maximum must not strand a short prefix.
 for(int i=0;i<3800;i++)e[i]=(i>=2130 && i<2150)?0:190000;
 assert(fn_plan(V(e,3800),1200,2000,V(ends,40),V(order,40))==3);
 assert(ends[1]>=950 && ends[1]<=1180 && ends[2]>=2130 && ends[2]<=2150);
 // Preserve cuts on a continuous soundtrack.
 for(int i=0;i<3800;i++)e[i]=(i>=2130&&i<2150)?0:290000000;
 assert(fn_bed(V(e,3800)));
 fn_plan(V(e,3800),940,1568,V(ends,40),V(order,40));
 U prev[40]={0};
 fn_windows12(V(e,3800),940,1568,V(prev,40),V(order,40),1,0);
 assert(!memcmp(ends+1,prev+1,3*sizeof(U)));
 int p=fn_schedule(1,V(tape,96));assert(p==47||p==69);
 assert(fn_schedule(0,V(tape,96))==(p==47?35:51));
 for(int m=0;m<6;m++)for(int n=1;n<=10000;n+=7){
   memset(ends,0,sizeof ends); memset(order,0,sizeof order);
   for(int i=0;i<n;i++) e[i]=(m==0 || (m==2 && i%610>534) || (m==3&&i%501>468) || (m==4&&i%404>=395) || (m==5&&i%399>=371))?0:10000;
   int hi=m%2?1280:2000;
   int nonzero=fn_plan(V(e,n),hi*3/5,hi,V(ends,fn_capacity13(n)),V(order,fn_capacity13(n)));
   int total=order[nonzero];assert(total>0&&total<fn_capacity13(n)&&ends[total]==n);
   for(int j=0;j<total;j++)assert(ends[j]<ends[j+1]&&ends[j+1]-ends[j]<=hi);
   for(int j=0;j<nonzero;j++)assert(order[j]<total);
   if(m==0)assert(nonzero==0);trials++;
 }
 printf("Validated %d plans and both schedules for decoder tape %d.\n",trials,p);
}
