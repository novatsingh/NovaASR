// Optional offline CUDA rebuild with NVRTC 12.6 on Linux x86-64.
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do{nvrtcResult r=(x);if(r){fprintf(stderr,"%s\n",nvrtcGetErrorString(r));exit(1);}}while(0)
static void save(char *path,void *p,size_t n){FILE *f=fopen(path,"wb");if(!f||fwrite(p,1,n,f)!=n||fclose(f))exit(1);}
int main(int argc,char **argv){
 if(argc!=4){puts("nvbuild -I/path/to/cuda_runtime/include -I/path/to/cuda_nvcc/include");return 1;}
 FILE *f=fopen("kernels.cu","rb");if(!f)return 1;
 fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);char *s=calloc(n+1,1);
 if(fread(s,1,n,f)!=n)return 1;fclose(f);
 const char *opt[]={argv[3],"--std=c++17","--use_fast_math","--device-as-default-execution-space",argv[1],argv[2]};
 nvrtcProgram p;CHECK(nvrtcCreateProgram(&p,s,"whisper.cu",0,NULL,NULL));
 nvrtcResult rc=nvrtcCompileProgram(p,6,opt);size_t z;
 CHECK(nvrtcGetProgramLogSize(p,&z));char *log=malloc(z);CHECK(nvrtcGetProgramLog(p,log));puts(log);
 CHECK(rc);CHECK(nvrtcGetCUBINSize(p,&z));char *a=malloc(z);
 CHECK(nvrtcGetCUBIN(p,a));save("bin/kernel.cubin",a,z);
 CHECK(nvrtcGetPTXSize(p,&z));char *b=malloc(z);
 CHECK(nvrtcGetPTX(p,b));save("bin/kernel.ptx",b,z);CHECK(nvrtcDestroyProgram(&p));
}
