#include "cuda_blobs.h"
// Windows x64 and Linux x86-64. Load the display driver's CUDA API at runtime.
#ifdef _WIN32
typedef HMODULE Module;
static Module load_driver(void){return LoadLibraryExW(L"nvcuda.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);}
#define SYMBOL(m,k) GetProcAddress(m,k)
#else
#include <dlfcn.h>
typedef void *Module;
static Module load_driver(void){return dlopen("libcuda.so.1",RTLD_NOW);}
#define SYMBOL(m,k) dlsym(m,k)
#endif
#define API_LIST(F) \
 F(cuInit,unsigned) F(cuDeviceGet,int*,int) F(cuDeviceGetName,char*,int,int) \
 F(cuDeviceGetAttribute,int*,int,int) F(cuDevicePrimaryCtxRetain,U*,int) F(cuCtxSetCurrent,U) \
 F(cuStreamCreate,U*,unsigned) F(cuModuleLoadData,U*,const void*) F(cuModuleGetFunction,U*,U,const char*) \
 F(cuStreamSynchronize,U) F(cuMemFree_v2,U) F(cuMemAlloc_v2,U*,size_t) F(cuMemcpyHtoD_v2,U,const void*,size_t) \
 F(cuMemcpyDtoH_v2,void*,U,size_t) F(cuMemsetD8Async,U,unsigned char,size_t,U) \
 F(cuLaunchKernel,U,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,U,void**,void**) \
 F(cuStreamBeginCapture_v2,U,int) F(cuStreamEndCapture,U,U*) F(cuGraphInstantiateWithFlags,U*,U,U) \
 F(cuGraphDestroy,U) F(cuGraphLaunch,U,U) F(cuGraphExecDestroy,U) F(cuCtxSynchronize,void) F(cuGetErrorString,int,const char**)
#define DECL(name,...) static int (*name)(__VA_ARGS__);
API_LIST(DECL)
#define CALL(expr) do{int code_=(expr); if(code_){const char *msg=NULL;cuGetErrorString(code_,&msg);fprintf(stderr,"%s CUDA %d %s\n",#expr,code_,msg?msg:"");fail("Check NVIDIA driver and free VRAM. Try --direct if graph capture failed.");}}while(0)
static U ctx,stream,module,func[NK];
static int halfbytes=2;
static void init_device(void){
 Module lib=load_driver();if(!lib)fail("NVIDIA display driver missing. Install the NVIDIA driver for your GPU.");
 #define BIND(name,...) name=(void*)SYMBOL(lib,#name);if(!name)fail("Missing driver function " #name);
 API_LIST(BIND)
 CALL(cuInit(0));int dev,major,minor;
 CALL(cuDeviceGet(&dev,0));CALL(cuDeviceGetName(device,sizeof device,dev));
 CALL(cuDeviceGetAttribute(&major,75,dev));CALL(cuDeviceGetAttribute(&minor,76,dev));
 fprintf(stderr,"GPU %s (SM %d.%d)\n",device,major,minor);
 const void *cubin=NULL;
 if(major==8&&minor==9)cubin=sm89;
 if(major==9&&minor==0)cubin=sm90;
 if(!cubin)fail("Supported CUDA targets are SM 8.9 and 9.0.");
 CALL(cuDevicePrimaryCtxRetain(&ctx,dev));CALL(cuCtxSetCurrent(ctx));CALL(cuStreamCreate(&stream,0));
 CALL(cuModuleLoadData(&module,cubin));
 for(int i=0;i<NK;i++)CALL(cuModuleGetFunction(&func[i],module,names[i]));
}
static U gpu_reserved;
static U reserve(size_t size){U dst;gpu_reserved+=size;CALL(cuMemAlloc_v2(&dst,size));return dst;}
static void sendbuf(U dst,const void *src,U bytes){CALL(cuMemcpyHtoD_v2(dst,src,bytes));}
static void readbuf(void *dst,U src,U bytes){CALL(cuMemcpyDtoH_v2(dst,src,bytes));}
static void fillbuf(U dst,int value,U bytes){CALL(cuMemsetD8Async(dst,value,bytes,stream));}
static void syncgpu(void){CALL(cuStreamSynchronize(stream));}
static void invoke(int op,int gx,int gy,int gz,int block,U *args){
 void *ptrs[16];for(int i=0;i<argcuda[op];i++)ptrs[i]=&args[i];
 CALL(cuLaunchKernel(func[op],gx,gy,gz,block,1,1,0,stream,ptrs,NULL));
}
static U upload_weights(void){
 U p=reserve(BASE_BYTES);sendbuf(p,model,BASE_BYTES);return p;
}
// Decoder cross attention reads the current context from state[2].
// One executable graph per live row count can serve different audio lengths.
static U graph[65];
static void resetgraphs(int t){(void)t;}
static void replay(int b){
 if(direct){step(b);return;}
 if(!graph[b]){
  U g=0;CALL(cuStreamBeginCapture_v2(stream,1));step(b);CALL(cuStreamEndCapture(stream,&g));
  CALL(cuGraphInstantiateWithFlags(graph+b,g,0));CALL(cuGraphDestroy(g));
 }
 CALL(cuGraphLaunch(graph[b],stream));
}
