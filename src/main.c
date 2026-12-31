#include "native.c"
#ifdef _WIN32
#include <fcntl.h>
#define SAME(a,b) (!wcscmp(a,L##b))
#define OPEN(a) _wfopen(a,L"rb")
#define ENTRY wmain
#else
#define SAME(a,b) (!strcmp(a,b))
#define OPEN(a) fopen(a,"rb")
#define ENTRY main
#endif
static void stream15(void){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);
 _setmode(_fileno(stdout),_O_BINARY);
#endif
 if(fwrite("SA15",1,4,stdout)!=4||fflush(stdout))fail("Handshake failed");
 for(;;){
  Clip batch[64]={0};uint32_t count=0,samples=0;
  size_t n=fread(&count,1,4,stdin);
  if(!n&&feof(stdin))return;
  if(n!=4||!count||count>64)fail("Invalid batch");
  for(unsigned i=0;i<count;i++){
   uint32_t length;
   if(fread(&length,4,1,stdin)!=1||!length||length>MAXS-samples)fail("Bad clip length");
   samples+=length;batch[i].samples=length;
   batch[i].audio=mem(2*length);
   if(fread(batch[i].audio,2,length,stdin)!=length)fail("Short PCM");
  }
  run15(batch,count,1);
 }
}
int ENTRY(int argc,PathChar **argv){
 if(argc==2&&SAME(argv[1],"--version")){
  printf("NovaASR 1.5.0 | SALT 0.13.0 | %s\n",ON_GPU?"CUDA sm89/sm90":"CPU AVX2");return 0;
 }
 if(argc!=3){
  fprintf(stderr,"NovaASR 1.5.0 | English ASR\nUsage: novaasr novaasr-q8.bin INPUT.wav (or .mp3)\n       novaasr novaasr-q8.bin --worker\nUTF-8 text on stdout. Diagnostics on stderr.\n");return argc==1?0:2;
 }
 load_assets(OPEN(argv[1]));
 if(SAME(argv[2],"--worker")){stream15();return 0;}
 custom=argv[2];index_requested=!ON_GPU;
 Clip c={0};double start=timer();c.audio=read_pcm(&c.samples);
 run15(&c,1,0);
 fprintf(stderr,"%.3f audio seconds | %.4f seconds after model load\n",c.samples/16000.,timer()-start);
 return 0;
}
