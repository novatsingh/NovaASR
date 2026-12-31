// Fast path for MPEG-1 Layer III. Reject unsupported layouts.
#define MINIMP3_ONLY_MP3
#define MINIMP3_IMPLEMENTATION
#include "minimp3.h"
#include <string.h>
#include <math.h>
#ifdef _WIN32
#define EXPORT
#else
#define EXPORT __attribute__((visibility("default")))
#endif
EXPORT int frame_index(const uint8_t *b,int n,int *off,int cap,int *meta){
    static const int rates[]={44100,48000,32000};
    static const int br[]={0,32,40,48,56,64,80,96,112,128,160,192,224,256,320,0};
    int a=0,i=0,first=1;
    if(n<10)return 0;
    if(!memcmp(b,"ID3",3)){
        a=0;for(int k=6;k<10;k++)a=a*128+(b[k]&127);
        a+=10;
    }
    while(a+4<=n && b[a]==255 && (b[a+1]&254)==250){
        int r=(b[a+2]>>2)&3,bit=br[b[a+2]>>4];
        if(r==3||!bit||i>=cap-1)return 0;
        int rate=rates[r],size=(144000*bit)/rate+((b[a+2]>>1)&1);
        if(a+size>n)return 0;
        if(first){
            meta[0]=rate; first=0;
            int j=a+4+((b[a+3]>>6)==3?17:32);
            if(j+8<=a+size && (!memcmp(b+j,"Xing",4)||!memcmp(b+j,"Info",4))){
                int flag=b[j+7];j+=8;
                j+=(flag&1?4:0)+(flag&2?4:0)+(flag&4?100:0)+(flag&8?4:0);
                if(j+24<=a+size && (!memcmp(b+j,"Lavc",4)||!memcmp(b+j,"LAME",4)||!memcmp(b+j,"Lavf",4))){
                    int delay=b[j+21]*16+(b[j+22]>>4),pad=(b[j+22]&15)*256+b[j+23];
                    meta[1]=delay+529;meta[2]=pad>529?pad-529:0;
                }
                a+=size;continue;
            }
        }
        if(rate!=meta[0])return 0;
        off[i++]=a;a+=size;
    }
    if(n!=a && !(n-a==128 && !memcmp(b+a,"TAG",3)))return 0;
    off[i]=a;return i;
}
EXPORT int decode_part(const uint8_t *b,const int *off,int start,int stop,int rate,short *mono){
    mp3dec_t dec={0};mp3dec_init(&dec);
    short frame[2304];
    for(int j=start>32?start-32:0;j<stop;j++){
        mp3dec_frame_info_t info={0};
        int len=off[j+1]-off[j];
        int got=mp3dec_decode_frame(&dec,b+off[j],len,frame,&info);
        if(j<start)continue;
        if(got!=1152 || info.hz!=rate || info.frame_bytes!=len || info.frame_offset)return 0;
        short *dst=mono+1152*(j-start);
        if(info.channels==1)memcpy(dst,frame,2304);
        else for(int k=0;k<1152;k++)dst[k]=(frame[k*2]+frame[k*2+1])/2;
    }
    return 1;
}
// Windowed-sinc polyphase resampling with 160 precomputed phase filters.
EXPORT void convert_part(const short *x,const float *bank,int step,short *y,int begin,int end,int first,int origin){
    for(int i=begin;i<end;i++){
        long long pos=(long long)i*step;
        const short *p=x+(pos/160-first);
        const float *coef=bank+64*(pos%160);
        float y0=0;
        for(int j=0;j<64;j++)y0+=p[j]*coef[j];
        y[i-origin]=(short)fminf(32767.f,fmaxf(-32768.f,nearbyintf(y0)));
    }
}
