#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifdef __linux__
#include <sched.h>
#endif

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <pthread.h>
#endif
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef __AVX512BW__
#include <cpuid.h>
/* AVX512BW is a target prerequisite here. Query optional subextensions
   directly so a freestanding compiler runtime need not supply cpu_model. */
static inline bool novaasr_ext(unsigned bit){
    unsigned a,b,c,d;
    return __get_cpuid_count(7,0,&a,&b,&c,&d) && ((c>>bit)&1);
}
#endif
typedef uint64_t U;
typedef struct {const unsigned char *p; U n;} D;
static int ac;
static char **av;
static D *files;
static void fail(const char *msg){fprintf(stderr,"error: %s\n",msg);exit(1);}
static const char *arg(U i){
    if(i>=(U)ac)fail("missing argument");
    return av[i];
}
static U num(U i){
    const char *p=arg(i);
    if(!*p)fail("invalid number");
    U n=0;
    while(*p){
        unsigned c=(unsigned)(*p++-'0');
        if(c>9 || n>(UINT64_MAX-c)/10)fail("invalid number");
        n=10*n+c;
    }
    return n;
}
static D input(U i){
    const char *path=arg(i);
    static D small[4];
    if(!files){files=ac<=4?small:calloc((size_t)ac,sizeof(D));if(!files)fail("out of memory");}
    if(files[i].p)return files[i];
#ifndef _WIN32
    int fd=open(path,O_RDONLY);
    struct stat st;
    if(fd<0 || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<0 ||
       (uintmax_t)st.st_size>PTRDIFF_MAX)fail("invalid input file");
    size_t n=(size_t)st.st_size;
    const unsigned char *p=(const unsigned char*)"";
    if(n){
#if defined(NOVAASR_POPULATE) && defined(MAP_POPULATE)
        p=mmap(NULL,n,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
#elif defined(__linux__) && defined(MAP_POPULATE) && defined(NOVAASR_SHORT_LINEAR) && !defined(NOVAASR_NO_POPULATE)
        /* Modest sequential windows only. Avoid faulting in large files eagerly. */
        int flags=MAP_PRIVATE;
        if(n>=262144 && n<4194304)flags|=MAP_POPULATE;
        p=mmap(NULL,n,PROT_READ,flags,fd,0);
        if(p==MAP_FAILED && flags!=MAP_PRIVATE)p=mmap(NULL,n,PROT_READ,MAP_PRIVATE,fd,0);
#else
        p=mmap(NULL,n,PROT_READ,MAP_PRIVATE,fd,0);
#endif
        if(p==MAP_FAILED)fail("map failed");
#if defined(__linux__) && defined(MADV_SEQUENTIAL) && defined(NOVAASR_LINEAR) && !defined(NOVAASR_NO_HINT)
        if(n>=4194304)(void)madvise((void *)p,n,MADV_SEQUENTIAL);
#endif
    }
    close(fd);
#else
    HANDLE f=CreateFileA(path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
    LARGE_INTEGER size;
    if(f==INVALID_HANDLE_VALUE || !GetFileSizeEx(f,&size) || size.QuadPart<0 ||
       (uint64_t)size.QuadPart>PTRDIFF_MAX)fail("invalid input file");
    size_t n=(size_t)size.QuadPart;
    const unsigned char *p=(const unsigned char*)"";
    if(n){
        HANDLE h=CreateFileMappingA(f,NULL,PAGE_READONLY,0,0,NULL);
        if(!h)fail("file mapping failed");
        p=(const unsigned char*)MapViewOfFile(h,FILE_MAP_READ,0,0,0);
        CloseHandle(h);
        if(!p)fail("map failed");
    }
    CloseHandle(f);
#endif
    return files[i]=(D){p,n};
}
static D sub(D d,U lo,U hi){
    if(lo>hi || hi>d.n)fail("slice out of range");
    return (D){d.p+lo,hi-lo};
}
static U at(D d,U i){if(i>=d.n)fail("index out of range");return d.p[i];}
static U divsafe(U v){if(!v)fail("division by zero");return v;}
static U least(U a,U b){return a<b?a:b;}
static U most(U a,U b){return a>b?a:b;}
/* Each packed pair consumes two decimal digits. No locale or format parsing. */
static inline size_t render_u64(char *dst,U n){
    static const char pairs[]="00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";
    char digits[21];char *end=digits+21,*cur=end;
    *--cur='\n';
    while(n>=100){U q=n/100;cur-=2;memcpy(cur,pairs+2*(n-q*100),2);n=q;}
    if(n<10)*--cur=(char)('0'+n);
    else{cur-=2;memcpy(cur,pairs+2*n,2);}
    memcpy(dst,cur,(size_t)(end-cur));return (size_t)(end-cur);
}
static void output(U n){char dst[21];size_t count=render_u64(dst,n);fwrite(dst,1,count,stdout);}
static U scan(D d,U lo,U hi){
    if(lo>255 || hi<lo)return 0;
    if(hi>255)hi=255;
    if(lo==0 && hi==255)return d.n;
    U i=0, s=0;
#ifdef __AVX512BW__
    __m512i l=_mm512_set1_epi8((char)lo),h=_mm512_set1_epi8((char)hi);
    if(hi==lo){
        for(;i+64<=d.n;i+=64){
            __m512i v=_mm512_loadu_si512(d.p+i);
            s+=__builtin_popcountll(_mm512_cmpeq_epi8_mask(v,l));
        }
    } else if(hi==255){
        for(;i+64<=d.n;i+=64){
            __m512i v=_mm512_loadu_si512(d.p+i);
            s+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,l));
        }
    } else{
        for(;i+64<=d.n;i+=64){
            __m512i v=_mm512_loadu_si512(d.p+i);
            s+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,l)&_mm512_cmple_epu8_mask(v,h));
        }
    }
#endif
    for(;i<d.n;i++)s+=(d.p[i]>=lo && d.p[i]<=hi);
    return s;
}
/* A batch of threshold counts on one immutable byte region. */
static void local_frequencies(D,U*);
static void batch(D data,D cuts,U *out,bool use_hist){
    if(use_hist){
        U h[256]={0};
        local_frequencies(data,h);
        for(int k=254;k>=0;k--)h[k]+=h[k+1];
        for(U j=0;j<cuts.n;j++)out[j]=h[cuts.p[j]];
        return;
    }
    U j=0;
#ifdef __AVX512BW__
    for(;j+8<=cuts.n;j+=8){
        __m512i c[8];U sums[8]={0};
        for(int b=0;b<8;b++)c[b]=_mm512_set1_epi8((char)cuts.p[j+b]);
        U i=0,zero_bytes=0;
        bool sparse=false;
        if(data.n>=65536){
            unsigned empty=0;
            for(unsigned k=0;k<48;k++)
                empty+=_mm512_test_epi64_mask(_mm512_loadu_si512(data.p+(data.n-64)*k/48),
                                               _mm512_loadu_si512(data.p+(data.n-64)*k/48))==0;
            /* Branchless comparison avoids a misprediction for each mixed
               block. Skip empty blocks only in predominantly empty inputs. */
            sparse=empty>=32;
        }

        if(sparse)for(;i+64<=data.n;i+=64){
            __m512i v=_mm512_loadu_si512(data.p+i);
            if(!_mm512_test_epi64_mask(v,v)){zero_bytes+=64;continue;}
            for(int b=0;b<8;b++)sums[b]+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c[b]));
        }
        for(;i+64<=data.n;i+=64){
            __m512i v=_mm512_loadu_si512(data.p+i);
            for(int b=0;b<8;b++)sums[b]+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c[b]));
        }
        for(int b=0;b<8;b++){
            for(U r=i;r<data.n;r++)sums[b]+=data.p[r]>=cuts.p[j+b];
            out[j+b]=sums[b]+(cuts.p[j+b]==0?zero_bytes:0);
        }
    }
    for(;j+4<=cuts.n;j+=4){
        __m512i c0=_mm512_set1_epi8((char)cuts.p[j]),c1=_mm512_set1_epi8((char)cuts.p[j+1]);
        __m512i c2=_mm512_set1_epi8((char)cuts.p[j+2]),c3=_mm512_set1_epi8((char)cuts.p[j+3]);
        U i=0,s0=0,s1=0,s2=0,s3=0;
        for(;i+64<=data.n;i+=64){
            __m512i v=_mm512_loadu_si512(data.p+i);
            s0+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c0));
            s1+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c1));
            s2+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c2));
            s3+=__builtin_popcountll(_mm512_cmpge_epu8_mask(v,c3));
        }
        for(;i<data.n;i++){
            U v=data.p[i];
            s0+=v>=cuts.p[j];s1+=v>=cuts.p[j+1];s2+=v>=cuts.p[j+2];s3+=v>=cuts.p[j+3];
        }
        out[j]=s0;out[j+1]=s1;out[j+2]=s2;out[j+3]=s3;
    }
#endif
    for(;j<cuts.n;j++)out[j]=scan(data,cuts.p[j],255);
}

typedef struct {U *p,n;} Array;
static Array make_array(Array *slot,U n,U value){
    if(n>33554432 || n>SIZE_MAX/sizeof(U))fail("array too large");
#ifdef NOVAASR_NO_REUSE
    free(slot->p);slot->p=NULL;slot->n=0;
#endif
    if(n>slot->n || (slot->n>131072 && n<slot->n/8)){
        U *p=realloc(slot->p,(size_t)(n?n:1)*sizeof(U));
        if(!p)fail("array allocation failed");
        slot->p=p;slot->n=n;
    }
    if(!value && n)memset(slot->p,0,(size_t)n*sizeof(U));
    else for(U i=0;i<n;i++)slot->p[i]=value;
    return (Array){slot->p,n};
}
static U getval(Array a,U i){if(i>=a.n)fail("index out of range");return a.p[i];}
static void setval(Array a,U i,U v){if(i>=a.n)fail("index out of range");a.p[i]=v;}
static bool starts(D a,D b){return a.n>=b.n && (!b.n || !memcmp(a.p,b.p,(size_t)b.n));}
static bool equal(D a,D b){return a.n==b.n && starts(a,b);}
static void printstr(D s){fwrite(s.p,1,(size_t)s.n,stdout);putchar('\n');}
static double nonzero(double x){if(x==0.0)fail("division by zero");return x;}
static double finite_result(double x){if(!isfinite(x))fail("nonfinite result");return x;}

/* Bounded fork/join with the caller participating. */
#define MAX_JOBS 64
typedef void (*RangeFn)(void *,U,U,int);
typedef struct {
    RangeFn fn;
    void *ctx;
    U start,stop;
    int id;
} Task;
static void run_task(Task *t){t->fn(t->ctx,t->start,t->stop,t->id);}
#ifdef _WIN32
#ifndef NOVAASR_FRESH
typedef PTP_WORK Thread;
static void CALLBACK pool_function(PTP_CALLBACK_INSTANCE caller,void *p,PTP_WORK w){run_task(p);}
static bool spawn(Thread *t,Task *j){
    *t=CreateThreadpoolWork(pool_function,j,NULL);
    if(!*t)return false;
    SubmitThreadpoolWork(*t);
    return true;
}
static void join(Thread t){WaitForThreadpoolWorkCallbacks(t,FALSE);CloseThreadpoolWork(t);}
#else
typedef HANDLE Thread;
static DWORD WINAPI worker(LPVOID v){run_task((Task*)v);return 0;}
static bool spawn(Thread *t,Task *j){*t=CreateThread(NULL,0,worker,j,0,NULL);return *t!=NULL;}
static void join(Thread t){if(WaitForSingleObject(t,INFINITE)!=WAIT_OBJECT_0)fail("join failed");CloseHandle(t);}
#endif
static int available(void){
    DWORD_PTR proc,system;
    if(!GetProcessAffinityMask(GetCurrentProcess(),&proc,&system))return 1;
    int n=0;while(proc){n++;proc&=proc-1;}return n?n:1;
}
#else
typedef pthread_t Thread;
static void *worker(void *v){run_task(v);return NULL;}
static bool spawn(Thread *t,Task *j){return pthread_create(t,NULL,worker,j)==0;}
static void join(Thread t){if(pthread_join(t,NULL))fail("join failed");}
static int available(void){
#ifdef __linux__
    cpu_set_t mask;
    if(!sched_getaffinity(0,sizeof(mask),&mask))return CPU_COUNT(&mask);
#endif
    long n=sysconf(_SC_NPROCESSORS_ONLN);return n>0?(int)n:1;
}
#endif
static int workers(U size,U grain){
    if(size<2*grain)return 1;
    int n=available();
    const char *cfg=getenv("NOVAASR_THREADS");
    if(cfg && *cfg){
        char *end;
        long requested=strtol(cfg,&end,10);
        if(!*end && requested>0 && requested<n)n=(int)requested;
    }
    if(n>MAX_JOBS)n=MAX_JOBS;
    if(n<1)n=1;
    return size/grain<(U)n?(int)(size/grain):n;
}
static int worker_count(U n,U q){return workers(n,q>=4?1048576:4194304);}
#if !defined(_WIN32) && !defined(NOVAASR_FRESH)
static pthread_mutex_t owner=PTHREAD_MUTEX_INITIALIZER,lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready=PTHREAD_COND_INITIALIZER,done=PTHREAD_COND_INITIALIZER;
static Thread threads[MAX_JOBS];
static Task slots[MAX_JOBS];
static int pool_size,pending;
static bool stopping;
static void *serve(void *p){
    Task *slot=p;
    pthread_mutex_lock(&lock);
    for(;;){
        while(!slot->fn && !stopping)pthread_cond_wait(&ready,&lock);
        if(stopping)break;
        pthread_mutex_unlock(&lock);
        run_task(slot);
        pthread_mutex_lock(&lock);
        slot->fn=NULL;
        if(!--pending)pthread_cond_signal(&done);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
static void shutdown_pool(void){
    /* exit() can run here from a failed task while schedule owns this mutex.
       The process is already exiting. Never wait for the failing task itself. */
    if(pthread_mutex_trylock(&owner))return;
    pthread_mutex_lock(&lock);
    stopping=true;
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&lock);
    for(int i=1;i<=pool_size;i++)join(threads[i]);
    pthread_mutex_unlock(&owner);
}
static void schedule(RangeFn fn,void *ctx,U n,int count){
    if(count==1){fn(ctx,0,n,0);return;}
    U step=n/(U)count;
    if(step>=262144)step&=~UINT64_C(4095);
    else if(step>=4096)step&=~UINT64_C(63);
    if(pthread_mutex_trylock(&owner)){
        for(int k=0;k<count;k++)fn(ctx,step*k,k==count-1?n:step*(k+1),k);
        return;
    }
    pthread_mutex_lock(&lock);
    while(pool_size<count-1){
        int i=pool_size+1;
        if(pthread_create(&threads[i],NULL,serve,&slots[i]))break;
        if(!pool_size)atexit(shutdown_pool);
        pool_size++;
    }
    int m=pool_size<count-1?pool_size:count-1;
    pending=m;
    for(int k=1;k<=m;k++)slots[k]=(Task){fn,ctx,step*k,k==count-1?n:step*(k+1),k};
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&lock);
    fn(ctx,0,step,0);
    for(int k=m+1;k<count;k++)fn(ctx,step*k,k==count-1?n:step*(k+1),k);
    pthread_mutex_lock(&lock);
    while(pending)pthread_cond_wait(&done,&lock);
    pthread_mutex_unlock(&lock);
    pthread_mutex_unlock(&owner);
}
#else
static void schedule(RangeFn fn,void *ctx,U n,int count){
    if(count==1){fn(ctx,0,n,0);return;}
    Task tasks[MAX_JOBS];Thread ids[MAX_JOBS];bool active[MAX_JOBS]={0};
    U step=n/(U)count;
    if(step>=262144)step&=~UINT64_C(4095);
    else if(step>=4096)step&=~UINT64_C(63);
    for(int k=1;k<count;k++){
        tasks[k]=(Task){fn,ctx,step*k,(k==count-1?n:step*(k+1)),k};
        active[k]=spawn(ids+k,tasks+k);
    }
    fn(ctx,0,step,0);
    for(int k=1;k<count;k++){
        if(active[k])join(ids[k]);else run_task(tasks+k);
    }
}
#endif
typedef struct { D data,cuts; U lo,hi; bool hist; U *partial;U stride; } BatchJob;
static void part(void *ptr,U l,U h,int k){
    BatchJob *j=ptr;
    D d={j->data.p+l,h-l};
    U *out=j->partial+j->stride*k;
    if(j->cuts.n)batch(d,j->cuts,out,j->hist);
    else out[0]=scan(d,j->lo,j->hi);
}
static void parallel(D d,D cuts,U lo,U hi,bool hist,U *out,int count){
    U width=cuts.n?cuts.n:1;
    U stride=(width+7)&~UINT64_C(7);
    U temp[512], *p=(stride*count<=512)?temp:malloc(sizeof(U)*stride*count);
    if(!p){if(cuts.n)batch(d,cuts,out,hist);else *out=scan(d,lo,hi);return;}
    BatchJob job={d,cuts,lo,hi,hist,p,stride};
    schedule(part,&job,d.n,count);
    for(U j=0;j<width;j++){
        U sum=0;
        for(int k=0;k<count;k++)sum+=p[k*stride+j];
        out[j]=sum;
    }
    if(p!=temp)free(p);
}
static U interval(D d,U lo,U hi){
    if(lo>255 || hi<lo)return 0;
    if(lo==0 && hi>=255)return d.n;
    int count=worker_count(d.n,1);
    if(count==1)return scan(d,lo,hi);
    U out;
    parallel(d,(D){NULL,0},lo,hi,false,&out,count);
    return out;
}
static bool choose_hist(D d,U q){
    if(d.n<4096)return false;
#ifndef __AVX512BW__
    return q>=6;
#endif
    if(q<28)return false;
    if(q>=64)return true;
    /* Irregular fixed offsets avoid locking onto repeated row boundaries. Cost estimate only. */
    unsigned repeated=0;
    static const uint16_t offsets[12]={15736,11889,10775,13749,26205,55253,
                                       10398,36606,26651,45990,7691,46920};
    for(U k=0;k<12;k++){
        const unsigned char *v=d.p+((U)offsets[k]*(d.n-64)/65536);
        for(int i=1;i<64;i++)repeated+=(v[i]==v[i-1]);
    }
    return repeated<(q>=40?680:480);
}
static void reports(D data,D cuts){
    for(U pos=0;pos<cuts.n;pos+=256){
        D group={cuts.p+pos,least(256,cuts.n-pos)};
        bool hist=choose_hist(data,group.n);
        int count=worker_count(data.n,group.n);
        U out[256];
        if(count==1)batch(data,group,out,hist);
        else parallel(data,group,0,0,hist,out,count);
        for(U j=0;j<group.n;j++)output(out[j]);
    }
}
static U seek_byte(D data,U from,U value){
    if(from>=data.n)return from;
    if(value>255)return data.n;
    const unsigned char *p=memchr(data.p+from,(int)value,(size_t)(data.n-from));
    return p?(U)(p-data.p):data.n;
}
static void cached_fields(D d,U *i,U *col,U goal,U key,U end,U *start,U *found){
#ifdef __AVX512BW__
    if(*i<d.n && d.n-*i>=64 && key<=255 && *col<goal && goal-*col<=8){
        __m512i v=_mm512_loadu_si512(d.p+*i);
        U mask=_mm512_cmpeq_epi8_mask(v,_mm512_set1_epi8((char)key));
        U pos=*i;
        if(start){
            *start=pos;
            U fins=_mm512_cmpeq_epi8_mask(v,_mm512_set1_epi8((char)end));
            if(fins)*found=pos+__builtin_ctzll(fins);
            else if(d.n-pos>=128){
                U next=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(d.p+pos+64),_mm512_set1_epi8((char)end));
                *found=next?pos+64+__builtin_ctzll(next):seek_byte(d,pos+128,end);
            }else *found=seek_byte(d,pos+64,end);
        }
        if(goal-*col==2 && (mask&(mask-1))){
            *i=pos+1+__builtin_ctzll(mask&(mask-1));
            *col=goal;return;
        }
        while(mask && *col<goal){
            *i=pos+1+__builtin_ctzll(mask);++*col;mask&=mask-1;
        }
        if(*col<goal)*i=pos+64;
    }
#endif
    while(*i<d.n && *col<goal){
        *i=seek_byte(d,*i,key);
        if(*i<d.n){++*i;++*col;}
    }
}
static void fields(D d,U *i,U *col,U goal,U key){cached_fields(d,i,col,goal,key,0,NULL,NULL);}
/* Narrow storage for local arrays with statically bounded writes. */
typedef struct {uint8_t *p; U n;} Narrow8;
static Narrow8 narrow_array8(Narrow8 *slot,U n,U base){
    if(n>33554432)fail("array too large");
    if(n>slot->n || (slot->n>1048576 && n<slot->n/8)){
        uint8_t *p=realloc(slot->p,n?n*sizeof(*p):1);
        if(!p)fail("allocation failed");
        *slot=(Narrow8){p,n};
    }
    for(U i=0;i<n;i++)slot->p[i]=base;
    return (Narrow8){slot->p,n};
}
static U nget8(Narrow8 a,U i){if(i>=a.n)fail("index out of range");return a.p[i];}
static void nset8(Narrow8 a,U i,U v){if(i>=a.n)fail("index out of range");a.p[i]=(uint8_t)v;}
typedef struct {uint16_t *p; U n;} Narrow16;
static Narrow16 narrow_array16(Narrow16 *slot,U n,U base){
    if(n>33554432)fail("array too large");
    if(n>slot->n || (slot->n>1048576 && n<slot->n/8)){
        uint16_t *p=realloc(slot->p,n?n*sizeof(*p):1);
        if(!p)fail("allocation failed");
        *slot=(Narrow16){p,n};
    }
    for(U i=0;i<n;i++)slot->p[i]=base;
    return (Narrow16){slot->p,n};
}
static U nget16(Narrow16 a,U i){if(i>=a.n)fail("index out of range");return a.p[i];}
static void nset16(Narrow16 a,U i,U v){if(i>=a.n)fail("index out of range");a.p[i]=(uint16_t)v;}
typedef struct {uint32_t *p; U n;} Narrow32;
static Narrow32 narrow_array32(Narrow32 *slot,U n,U base){
    if(n>33554432)fail("array too large");
    if(n>slot->n || (slot->n>1048576 && n<slot->n/8)){
        uint32_t *p=realloc(slot->p,n?n*sizeof(*p):1);
        if(!p)fail("allocation failed");
        *slot=(Narrow32){p,n};
    }
    for(U i=0;i<n;i++)slot->p[i]=base;
    return (Narrow32){slot->p,n};
}
static U nget32(Narrow32 a,U i){if(i>=a.n)fail("index out of range");return a.p[i];}
static void nset32(Narrow32 a,U i,U v){if(i>=a.n)fail("index out of range");a.p[i]=(uint32_t)v;}
typedef struct {D d;U sep,col,scale; U row[MAX_JOBS][8];} Csv;
static void csv_part(void *p,U l,U h,int id){
    Csv *j=p;
    U out[5]={0};
    const unsigned char *a=j->d.p;U n=j->d.n;
    /* Each record belongs to the partition holding its first byte. */
    if(l && a[l-1]!=10){l=seek_byte(j->d,l,10);if(l<n)l++;}
    while(l<h){
#ifdef __AVX512BW__
        /* A bounded window can find multiple field boundaries with one load.
           Only accept a candidate when all selected separators precede LF. */
        if(n-l>=64 && j->col<8 && j->scale==3){
            __m512i buf=_mm512_loadu_si512(a+l);
            U mask=_mm512_cmpeq_epi8_mask(buf,_mm512_set1_epi8((char)j->sep));
            U lf=_mm512_cmpeq_epi8_mask(buf,_mm512_set1_epi8(10));
            if(lf)mask&=(lf&-lf)-1;
            U skip=0;
            for(U col=0;col<j->col && mask;col++){
                skip=1+__builtin_ctzll(mask);
                mask&=mask-1;
            }
            if(mask){
                const unsigned char *x=a+l+skip;
                U len=__builtin_ctzll(mask)-skip;
                if(!len || (len==1 && *x=='?'))out[1]++;
                else if((len==5 || len==6) && x[len-4]=='.'){
                    unsigned first=x[0]-'0',last=x[len-5]-'0';
                    unsigned h=x[len-3]-'0',t=x[len-2]-'0',v=x[len-1]-'0';
                    if(first>9||last>9||h>9||t>9||v>9){j->row[id][4]=1;return;}
                    U value=(len==6?10000*first:0)+1000*last+100*h+10*t+v;
                    out[0]++;out[2]+=value;out[3]=most(out[3],value);
                }else goto generic_row;
                if(lf)l+=1+__builtin_ctzll(lf);
                else l=seek_byte(j->d,l+64,10)+1;
                continue;
            }
        }
        generic_row: ;
#endif
        U end=seek_byte(j->d,l,10);
        U limit=end;
        if(limit>l && a[limit-1]==13)limit--;
        const unsigned char *field=a+l,*stop=a+limit;
        for(U c=0;c<j->col;c++){
            const unsigned char *sep=memchr(field,(int)j->sep,(size_t)(stop-field));
            if(!sep){j->row[id][4]=1;return;}
            field=sep+1;
        }
        const unsigned char *next=memchr(field,(int)j->sep,(size_t)(stop-field));
        if(next)stop=next;
        if(stop==field || (stop==field+1 && *field=='?'))out[1]++;
        else{
            U x=0,digits=0,frac=0;bool dot=false;
            for(;field<stop;field++){
                if(*field=='.' && !dot && digits && j->scale){dot=true;continue;}
                unsigned digit=(unsigned)(*field-'0');
                if(digit>9 || x>(UINT64_MAX-digit)/10){j->row[id][4]=1;return;}
                x=x*10+digit;digits++;
                if(dot)frac++;
            }
            if(!digits || frac!=j->scale){j->row[id][4]=1;return;}
            out[0]++;out[2]+=x;out[3]=most(x,out[3]);
        }
        l=end+1;
    }
    memcpy(j->row[id],out,sizeof(out));
}
static Array column_stats(Array *slot,D d,U sep,U col,U scale){
    if(sep>255 || sep==10 || sep==13 || scale>18)fail("invalid column settings");
    U start=seek_byte(d,0,10);
    if(start<d.n)start++;
    Csv job={sub(d,start,d.n),sep,col,scale,{{0}}};
    int count=workers(job.d.n,2097152);
    schedule(csv_part,&job,job.d.n,count);
    Array a=make_array(slot,4,0);
    for(int i=0;i<count;i++){
        U *r=job.row[i];if(r[4])fail("invalid decimal column");
        a.p[0]+=r[0];a.p[1]+=r[1];a.p[2]+=r[2];a.p[3]=most(a.p[3],r[3]);
    }
    return a;
}
typedef struct {const unsigned char *bytes;const U *words;const uint16_t *half;const uint32_t *full;U base,v[16],sums[8*MAX_JOBS];} Reduction;
static U reduce_range(RangeFn fn,Reduction *ctx,U n){
    int count=workers(n,1048576);
    schedule(fn,ctx,n,count);
    U total=0;
    for(int i=0;i<count;i++)total+=ctx->sums[8*i];
    return total;
}
typedef struct {D d;const unsigned char *table;U sums[MAX_JOBS*8];} Lookup;
static void lookup_work(void *ptr,U lo,U hi,int k){
    Lookup *job=ptr;U total=0;
    for(U i=lo;i<hi;i++)total+=job->table[job->d.p[i]];
    job->sums[k*8]=total;
}
static U lookup_count(D d,const unsigned char *table){
    Lookup job={d,table,{0}};
    int n=workers(d.n,1048576);
    schedule(lookup_work,&job,d.n,n);
    U result=0;for(int k=0;k<n;k++)result+=job.sums[8*k];
    return result;
}

typedef struct {D data;U part[MAX_JOBS][8];} Fusion;
typedef struct {D data; U base,part[MAX_JOBS][8];} Partitions;

/* 0.5.0. Keep each group of counters in a disjoint worker slice. */
typedef struct {D data;U *out;} Group;
static void group_run(D d,U *out,U stride,RangeFn fn){
    U rows=d.n/stride;
    int n=workers(d.n,stride==1?1048576:524288);
    Group g={d,out};
    if(n==1){fn(&g,0,rows,0);return;}
    _Alignas(64) U local[4*256];
    U *space=n<=4?memset(local,0,n*256*sizeof(U)):calloc((size_t)n*256,sizeof(U));
    if(!space){fn(&g,0,rows,0);return;}
    g.out=space;schedule(fn,&g,rows,n);
    for(int k=0;k<n;k++)for(int b=0;b<256;b++)out[b]+=space[k*256+b];
    if(n>4)free(space);
}
#if defined(__AVX512BW__) && !defined(NOVAASR_NO_COMPACT)
__attribute__((target("avx512vbmi2")))
static void compact_hist(const unsigned char *p,U n,U *out){
    uint32_t h[4][256]={{0}};
    unsigned char buf[4096];
    const U tile=n>=4194304?1024:4096;
    while(n>=64){
        U block=least(tile,n)&~UINT64_C(63);
        unsigned used=0;
        /* Split the store dependency chain and count both half-blocks in place. */
        unsigned second=0;
        for(U i=0;i+128<=block;i+=128){
            __m512i x=_mm512_loadu_si512(p+i),y=_mm512_loadu_si512(p+i+64);
            U m=_mm512_cmpneq_epi8_mask(x,_mm512_setzero_si512());
            U n2=_mm512_cmpneq_epi8_mask(y,_mm512_setzero_si512());
            _mm512_storeu_si512(buf+used,_mm512_maskz_compress_epi8(m,x));
            _mm512_storeu_si512(buf+tile/2+second,_mm512_maskz_compress_epi8(n2,y));
            used+=__builtin_popcountll(m);second+=__builtin_popcountll(n2);
        }
        if(block&64){for(U i=block-64;i<block;i++)out[p[i]]++;}
        out[0]+=(block&~UINT64_C(127))-used-second;
        for(unsigned part=0;part<2;part++){
            unsigned size=part?second:used;
            unsigned char *q=buf+(tile/2)*part;
            unsigned i=0;
            for(;i+4<=size;i+=4){
                h[0][q[i]]++;h[1][q[i+1]]++;h[2][q[i+2]]++;h[3][q[i+3]]++;
            }
            for(;i<size;i++)h[0][q[i]]++;
        }
        p+=block;n-=block;
    }
    for(U i=0;i<n;i++)out[p[i]]++;
    for(int i=0;i<256;i++)out[i]+=(U)h[0][i]+h[1][i]+h[2][i]+h[3][i];
}
#endif
static void freq_chunk(void *ptr,U start,U end,int worker_id){
    Group *g=ptr;U *out=g->out+256*worker_id;
    const unsigned char *p=g->data.p;
    while(start<end){
        U limit=start+least(end-start,UINT32_MAX);
        /* Check sparsity before choosing a path. Every skipped block has an exact zero test. */
#ifdef __AVX512BW__
        if(limit-start>=65536){
            U zeros=0;
            for(int j=0;j<12;j++){
                __m512i probe=_mm512_loadu_si512(p+start+(limit-start-64)*j/12);
                zeros+=__builtin_popcountll(_mm512_cmpeq_epi8_mask(probe,_mm512_setzero_si512()));
            }
#ifndef NOVAASR_NO_COMPACT
            if(zeros>265 && novaasr_ext(6)){
                compact_hist(p+start,limit-start,out);start=limit;continue;
            }
#endif
            if(zeros>420){
                uint32_t t[4][256]={{0}};
                U nonzero=0,base=start;
                for(;start+64<=limit;start+=64){
                    __m512i v=_mm512_loadu_si512(p+start);
                    U mask=_mm512_cmpneq_epi8_mask(v,_mm512_setzero_si512());
                    nonzero+=__builtin_popcountll(mask);
                    while(mask){unsigned b=__builtin_ctzll(mask);t[b&3][p[start+b]]++;mask&=mask-1;}
                }
                out[0]+=start-base-nonzero;
                for(int j=0;j<256;j++)out[j]+=t[0][j]+t[1][j]+t[2][j]+t[3][j];
                for(;start<limit;start++)out[p[start]]++;
                continue;
            }
        }
#endif
        uint32_t h[4][256]={{0}};
        for(;start+4<=limit;start+=4){
            h[0][p[start]]++;h[1][p[start+1]]++;
            h[2][p[start+2]]++;h[3][p[start+3]]++;
        }
        for(;start<limit;start++)h[0][p[start]]++;
        for(int i=0;i<256;i++)out[i]+=h[0][i]+h[1][i]+h[2][i]+h[3][i];
    }
}
static void local_frequencies(D d,U *out){Group g={d,out};freq_chunk(&g,0,d.n,0);}
static void frequencies(D d,U *out){group_run(d,out,1,freq_chunk);}

typedef struct {D d;unsigned char needle,lo,hi,extra;bool initial;U part[MAX_JOBS][8];} Runs;
static inline bool inside(Runs *j,unsigned char c){return (c>=j->lo && c<=j->hi)||c==j->extra;}
static void run_chunk(void *ptr,U l,U h,int k){
    Runs *j=ptr; const unsigned char *p=j->d.p;
    U hits=0,edges=0,prev=l?inside(j,p[l-1]):j->initial;
#ifdef __AVX512BW__
    __m512i a=_mm512_set1_epi8(j->lo),b=_mm512_set1_epi8(j->hi-j->lo);
    __m512i c=_mm512_set1_epi8(j->extra),d=_mm512_set1_epi8(j->needle);
#pragma GCC unroll 8
    for(;l+64<=h;l+=64){
        if(l+1024<h)__builtin_prefetch(p+l+1024,0,0);
        __m512i v=_mm512_loadu_si512(p+l);
        U mask=_mm512_cmple_epu8_mask(_mm512_sub_epi8(v,a),b)|_mm512_cmpeq_epi8_mask(v,c);
        hits+=__builtin_popcountll(_mm512_cmpeq_epi8_mask(v,d));
        edges+=__builtin_popcountll(~mask&((mask<<1)|prev));
        prev=mask>>63;
    }
#elif defined(__AVX2__)
    __m256i a=_mm256_set1_epi8(j->lo),b=_mm256_set1_epi8(j->hi);
    __m256i c=_mm256_set1_epi8(j->extra),d=_mm256_set1_epi8(j->needle);
    for(;l+32<=h;l+=32){
        __m256i v=_mm256_loadu_si256((const __m256i*)(p+l));
        __m256i clamp=_mm256_max_epu8(a,_mm256_min_epu8(v,b));
        uint32_t mask=_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(v,clamp),_mm256_cmpeq_epi8(v,c)));
        hits+=__builtin_popcount((unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,d)));
        edges+=__builtin_popcount(~mask&((mask<<1)|(uint32_t)prev));
        prev=mask>>31;
    }
#endif
    for(;l<h;l++){bool curr=inside(j,p[l]);hits+=p[l]==j->needle;edges+=prev&&!curr;prev=curr;}
    j->part[k][0]=hits;j->part[k][1]=edges;
}
static void transitions(D d,int needle,int lo,int hi,int extra,U *hits,U *edges,bool *prev){
    if(!d.n)return;
    Runs j={d,needle,lo,hi,extra,*prev,{{0}}};
    int n=workers(d.n,2097152);schedule(run_chunk,&j,d.n,n);
    for(int k=0;k<n;k++){*hits+=j.part[k][0];*edges+=j.part[k][1];}
    *prev=inside(&j,d.p[d.n-1]);
}
static void decimal_scan(D d,U *cursor,U *acc,U sep){
    U i=*cursor,v=*acc;if(i>=d.n)return;const unsigned char *p=d.p+i;
    /* Test the entire digit range once on common positive decimal fields.
       Preserve the permissive scalar fallback for arbitrary source bytes. */
    if(d.n-i>=6 && p[1]=='.' && p[5]==sep && (sep<48||sep>57) && sep!=46){
        unsigned a=p[0]-48u,x=p[2]-48u,y=p[3]-48u,z=p[4]-48u;
        if((a<10)&(x<10)&(y<10)&(z<10)){
            *acc=v*10000+(a*10+x)*100+(y*10+z);
            *cursor=i+5;return;
        }
    }
    if(d.n-i>=7 && (sep<48||sep>57) && sep!=46){
        unsigned n=p[1]==46?1:2;
        const unsigned char *q=p+n+1;
        unsigned a=p[0]-48u,b=n==1?0:p[1]-48u,x=q[0]-48u,y=q[1]-48u,z=q[2]-48u;
        if((p[n]==46)&(q[3]==sep)&(a<10)&(b<10)&(x<10)&(y<10)&(z<10)){
            *acc=((v*10+a)*(n==2?10:1)+b)*1000+x*100+y*10+z;
            *cursor=i+n+4;return;
        }
    }
    if(i<=d.n && d.n-i>=6 && p[5]==sep && p[1]=='.' &&
       p[0]!=sep && p[2]!=sep && p[3]!=sep && p[4]!=sep &&
       p[0]!='.' && p[2]!='.' && p[3]!='.' && p[4]!='.'){
        v=v*10000+((U)p[0]-48)*1000+((U)p[2]-48)*100+((U)p[3]-48)*10+p[4]-48;
        i+=5;
    }else{
        while(i<d.n && d.p[i]!=sep){
            if(d.p[i]!='.')v=v*10+d.p[i]-48;
            i++;
        }
    }
    *cursor=i;*acc=v;
}
static void fixed_output(U value,U places){
    if(places>18)fail("invalid decimal places");
    if(!places){output(value);return;}
    U scale=1;
    for(U i=0;i<places;i++)scale*=10;
    printf("%" PRIu64 ".%0*" PRIu64 "\n",value/scale,(int)places,value%scale);
}

static unsigned char *bank_alloc(U size){
    /* Width is divisible by four and every group has 16 weights. */
#if defined(__linux__)
    return aligned_alloc(64,size);
#else
    return malloc(size);
#endif
}

#ifdef __AVX512BW__
/* Reject every noncanonical row without committing a cursor or reduction.
   Two field boundaries, a d.ddd value and its terminator must precede EOL. */
static inline bool record_value(D d,U pos,U sep,U end,U miss,U *stop,U *v){
    if(d.n-pos<80)return false;
    const unsigned char *p=d.p+pos;
    __m512i first=_mm512_loadu_si512(p),lf=_mm512_set1_epi8((char)end);
    U seps=_mm512_cmpeq_epi8_mask(first,_mm512_set1_epi8((char)sep));
    U rest=seps&(seps-1);
    if(!rest)return false;
    U start=1+__builtin_ctzll(rest);
    if(start>58 || ((seps>>start)&63)!=32)return false;
    U early=_mm512_cmpeq_epi8_mask(first,lf);
    U late=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+16),lf);
    if((early&65535)||!late)return false;
    U next=16+__builtin_ctzll(late);
    if(next<=start+5)return false;
    const unsigned char *s=p+start;
    /* Unsigned arithmetic is exact even for nondigits. Reject any extra
       decimal point because the source loop ignores every such byte. */
    /* One comparison validates all five decimal-point locations. */
    __m128i field=_mm_loadl_epi64((const __m128i *)s);
    if(s[0]==miss || (_mm_movemask_epi8(_mm_cmpeq_epi8(field,_mm_set1_epi8(46)))&31)!=2)return false;
    *v=((U)s[0]*10+s[2])*100+((U)s[3]*10+s[4])-48*1111;
    *stop=pos+next;return true;
}
#endif
static U load32(D d,U i){
    if(i>d.n||d.n-i<4)fail("index out of range");
    uint32_t v;memcpy(&v,d.p+i,4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return __builtin_bswap32(v);
#else
    return v;
#endif
}
typedef struct {unsigned char *p; U n;} Flags;
static Flags make_flags(Flags *slot,U n){
    if(n>33554432)fail("array too large");
    if(!slot->p || slot->n<n){
        unsigned char *next=realloc(slot->p,n?((n+31)/32)*4:1);
        if(!next)fail("allocation failed");
        slot->p=next;
    }
    slot->n=n;
    memset(slot->p,0,((n+31)/32)*4);
    return *slot;
}
static U fget(Flags a,U i){if(i>=a.n)fail("index out of range");return (a.p[i>>3]>>(i&7))&1;}
static void fput(Flags a,U i,U v){
    if(i>=a.n)fail("index out of range");
    unsigned char m=1u<<(i&7);
    if(v)a.p[i>>3]|=m;else a.p[i>>3]&=~m;
}
static inline U squared(D a,D b){
    if(b.n<a.n)fail("index out of range");
    U sum=0,i=0;
    /* Each partial covers <= 16384 bytes. Even the horizontal sum fits i32. */
    while(i<a.n){
        U end=i+least(16384,a.n-i);
#if defined(__AVX512BW__) && !defined(NOVAASR_SCALAR)
        __m512i s=_mm512_setzero_si512();
        for(;i+32<=end;i+=32){
            __m512i x=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(a.p+i)));
            __m512i y=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(b.p+i)));
            __m512i z=_mm512_sub_epi16(x,y);
            s=_mm512_add_epi32(s,_mm512_madd_epi16(z,z));
        }
        sum+=(unsigned)_mm512_reduce_add_epi32(s);
#elif defined(__AVX2__) && !defined(NOVAASR_SCALAR)
        __m256i s=_mm256_setzero_si256();
        for(;i+16<=end;i+=16){
            __m256i x=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(a.p+i)));
            __m256i y=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b.p+i)));
            __m256i z=_mm256_sub_epi16(x,y);
            s=_mm256_add_epi32(s,_mm256_madd_epi16(z,z));
        }
        uint32_t v[8];_mm256_storeu_si256((__m256i*)v,s);
        for(int j=0;j<8;j++)sum+=v[j];
#endif
        for(;i<end;i++){int v=(int)a.p[i]-b.p[i];sum+=v*v;}
    }
    return sum;
}
typedef struct {D data,model;U *out,k,width;} Classifier;
static void infer_part(void *ctx,U l,U r,int id){
    Classifier *c=ctx;
    for(U i=l;i<r;i++){
        U label=0,minval=UINT64_MAX;
        D x={c->data.p+i*c->width,c->width};
        for(U k=0;k<c->k;k++){
            U score=squared(x,(D){c->model.p+k*c->width,c->width});
            if(score<minval){minval=score;label=k;}
        }
        c->out[i]=label;
    }
}
static void classify_rows(D data,D model,Array dst,U rows,U k,U w,RangeFn kernel){
    if(!rows)return;
    if(rows>data.n/w || k>model.n/w)fail("slice out of range");
    if(rows>dst.n)fail("index out of range");
    Classifier c={data,model,dst.p,k,w};
    schedule(kernel,&c,rows,workers(rows,most(1,1048576/(w*k))));
}
static void print_array(Array a){
    char buf[16384];size_t used=0;
    U i=0;
#if defined(__AVX512BW__) && !defined(NOVAASR_NO_LABEL_PACK)
    for(;i+32<=a.n;i+=32){
        __m512i x[4],top=_mm512_setzero_si512();
        for(int k=0;k<4;k++){
            x[k]=_mm512_loadu_si512(a.p+i+k*8);
            top=_mm512_max_epu64(x[k],top);
        }
        if(_mm512_cmpgt_epu64_mask(top,_mm512_set1_epi64(9)))break;
        __m512i v=_mm512_castsi128_si512(_mm512_cvtepi64_epi16(x[0]));
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x[1]),1);
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x[2]),2);
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x[3]),3);
        if(used+64>sizeof buf){fwrite(buf,1,used,stdout);used=0;}
        _mm512_storeu_si512(buf+used,_mm512_add_epi16(v,_mm512_set1_epi16(0x0a30)));
        used+=64;
    }
#endif
    for(;i<a.n;i++){
        if(used+24>sizeof buf){fwrite(buf,1,used,stdout);used=0;}
        if(a.p[i]<10){buf[used++]='0'+a.p[i];buf[used++]='\n';}
        else used+=render_u64(buf+used,a.p[i]);
    }
    if(used)fwrite(buf,1,used,stdout);
}
typedef struct {D data;U partial[MAX_JOBS][8];} Window;
static U window_run(D data,U first,RangeFn fn){
    if(first>=data.n)return 0;
    U n=data.n-first,total=0;
    Window w={.data=data};
    int jobs=workers(n,2097152);
    schedule(fn,&w,n,jobs);
    for(int j=0;j<jobs;j++)total+=w.partial[j][0];
    return total;
}
#include <stdatomic.h>
/* Contiguous local queues. Each task owns complete rows, including every output write. */
typedef struct {atomic_uint_fast64_t next; U end; char pad[48];} Queue;
typedef struct {Queue queues[MAX_JOBS]; int n;U tile;void *ctx;RangeFn fn;} Steal;
static void consume(void *arg,U begin,U end,int id){
    Steal *s=arg;
    for(int k=0;k<s->n;k++){
        Queue *q=s->queues+(id+k)%s->n;
        for(;;){
            U i=atomic_fetch_add_explicit(&q->next,s->tile,memory_order_relaxed);
            if(i>=q->end)break;
            s->fn(s->ctx,i,least(q->end,i+s->tile),id);
        }
    }
}
static void balance(RangeFn fn,void *arg,U n,int jobs){
    if(n<256||jobs==1){schedule(fn,arg,n,jobs);return;}
    Steal s={.n=jobs,.tile=n<(U)jobs*512?8:n>(U)jobs*8192?64:32,.ctx=arg,.fn=fn};
    for(int i=0;i<jobs;i++){
        atomic_init(&s.queues[i].next,n*i/jobs);
        s.queues[i].end=n*(i+1)/jobs;
    }
    schedule(consume,&s,jobs,jobs);
}
#if defined(__AVX512BW__) && !defined(NOVAASR_SCALAR) && (defined(__GNUC__) || defined(__clang__))
typedef struct {Classifier *c;int32_t *bias;unsigned char *packed;U div;} Matrix;
/* Rows are unsigned. Subtracting 128 from every weight adds a constant
   to every candidate score for this row. This preserves first-minimum ties. */
__attribute__((target("avx512vnni")))
static inline __attribute__((always_inline)) void dot_fixed(void *arg,U from,U end,U groups){
    Matrix *m=arg; Classifier *c=m->c;

    for(U i=from;i<end;i++){
        __m512i sums[8];
        for(U j=0;j<groups;j++)sums[j]=_mm512_setzero_si512();
        const unsigned char *x=c->data.p+i*c->width;
        U off=0;
#ifndef NOVAASR_SMALL_MASK
        if(groups==1)for(;off+256<=c->width;off+=256){
            U live=0;
            for(int lane=0;lane<4;lane++){
                __m512i v=_mm512_loadu_si512(x+off+64*lane);
                live|=(U)_mm512_test_epi32_mask(v,v)<<(16*lane);
            }
            while(live){
                U pos=off+4*__builtin_ctzll(live);live&=live-1;
                uint32_t word;memcpy(&word,x+pos,4);
                sums[0]=_mm512_dpbusd_epi32(sums[0],_mm512_set1_epi32((int)word),_mm512_loadu_si512(m->packed+16*pos));
            }
        }
#endif
        for(;off<c->width;off+=64){
            __m512i row=off+64<=c->width?_mm512_loadu_si512(x+off):_mm512_maskz_loadu_epi32((1u<<((c->width-off)/4))-1,x+off);
            unsigned active=_mm512_test_epi32_mask(row,row);
            while(active){
            U b=off+4*__builtin_ctz(active);active&=active-1;
            uint32_t word;memcpy(&word,x+b,4);
            __m512i a=_mm512_set1_epi32((int)word);
            const unsigned char *weights=m->packed+b*16*groups;
            for(U j=0;j<groups;j++)
                sums[j]=_mm512_dpbusd_epi32(sums[j],a,_mm512_loadu_si512(weights+j*64));
        }
        }
        /* Keep the lowest label per lane, then resolve ties across lanes. */
        __m512i best=_mm512_set1_epi32(INT32_MAX);
        __m512i indices=_mm512_setzero_si512();
        const __m512i lane=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        for(U j=0;j<groups;j++){
            __m512i bias=_mm512_loadu_si512(m->bias+j*16);
            __m512i value=_mm512_sub_epi32(bias,_mm512_slli_epi32(sums[j],1));
            __m512i labels=_mm512_add_epi32(lane,_mm512_set1_epi32((int)(16*j)));
            __mmask16 update=_mm512_cmplt_epi32_mask(value,best)&_mm512_cmplt_epi32_mask(labels,_mm512_set1_epi32((int)c->k));
            best=_mm512_mask_mov_epi32(best,update,value);
            indices=_mm512_mask_mov_epi32(indices,update,labels);
        }
        __m512i target=_mm512_set1_epi32(_mm512_reduce_min_epi32(best));
        U winner=_mm512_mask_reduce_min_epi32(_mm512_cmpeq_epi32_mask(best,target),indices);
        c->out[i]=winner/m->div;
    }
}
__attribute__((target("avx512vnni")))
static void dot_rows(void *arg,U from,U end,int id){
    U n=(((Matrix*)arg)->c->k+15)/16;
    switch(n){
#define CASE(M) case M:dot_fixed(arg,from,end,M);return;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}
#endif
static void plan_rows(D data,D model,Array dst,U rows,U k,U w,U div,RangeFn fallback){
    if(!rows)return;
    if(rows>data.n/w||k>model.n/w)fail("slice out of range");
    if(rows>dst.n)fail("index out of range");
    Classifier c={data,model,dst.p,k,w};
    int jobs=workers(rows,most(1,1048576/(w*k)));
#if defined(__AVX512BW__) && !defined(NOVAASR_SCALAR) && (defined(__GNUC__) || defined(__clang__))
    /* w <= 8192 bounds the dot product and doubled signed score in int32. */
    if(k>=8&&k<=128&&w<=8192&&w%4==0&&rows>=128&&novaasr_ext(11)){
        int32_t bias[128]={0};
        U groups=(k+15)/16;
        unsigned char *p=bank_alloc(w*16*groups);
        if(p){
            memset(p,0,w*16*groups);
            for(U j=0;j<k;j++)for(U b=0;b<w;b++){
                unsigned v=model.p[j*w+b];
                bias[j]+=v*v;
                p[((b/4)*groups+j/16)*64+(j%16)*4+b%4]=v^128;
            }
            Matrix m={&c,bias,p,div};
            balance(dot_rows,&m,rows,jobs);free(p);return;
        }
    }
#endif
    balance(fallback,&c,rows,jobs);
}
typedef struct {D data;Flags flags;U first;U partial[MAX_JOBS][8];} Probes;
static void probe_part(void *arg,U l,U h,int id){
    Probes *j=arg;
    U sum=0,count=0;
    const unsigned char *p=j->data.p+j->first*4;
    U i=l;
#if defined(__AVX512BW__) && !defined(NOVAASR_NO_GATHER)
    __m512i bound=_mm512_set1_epi32((int)j->flags.n);
    __m512i totals=_mm512_setzero_si512();
    for(;i+16<=h;i+=16){
        __m512i keys=_mm512_loadu_si512(p+i*4);
        if(_mm512_cmpge_epu32_mask(keys,bound))fail("index out of range");
        __m512i slots=_mm512_srli_epi32(keys,5);
        __m512i flags=_mm512_i32gather_epi32(slots,j->flags.p,4);
        __m512i bits=_mm512_sllv_epi32(_mm512_set1_epi32(1),_mm512_and_si512(keys,_mm512_set1_epi32(31)));
        __mmask16 hit=_mm512_test_epi32_mask(flags,bits);
        count+=__builtin_popcount(hit);
        __m512i v=_mm512_maskz_mov_epi32(hit,keys);
        totals=_mm512_add_epi64(totals,_mm512_add_epi64(_mm512_and_si512(v,_mm512_set1_epi64(0xffffffffu)),_mm512_srli_epi64(v,32)));
    }
    U buf[8];_mm512_storeu_si512(buf,totals);
    for(int lane=0;lane<8;lane++)sum+=buf[lane];
#endif
    for(;i<h;i++){
        uint32_t key;memcpy(&key,p+i*4,4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        key=__builtin_bswap32(key);
#endif
        U hit=fget(j->flags,key);count+=hit;sum+=hit*key;
    }
    j->partial[id][0]=count;j->partial[id][1]=sum;
}
static void probe_flags(D d,U first,Flags flags,U *count,U *sum){
    if(first>=d.n/4)return;
    U n=d.n/4-first;int jobs=workers(n,196608);
    Probes j={.data=d,.flags=flags,.first=first};
    schedule(probe_part,&j,n,jobs);
    for(int i=0;i<jobs;i++){*count+=j.partial[i][0];*sum+=j.partial[i][1];}
}
static void json_str(D d){
    putchar('"');
    for(U i=0;i<d.n;i++){
        unsigned v=d.p[i];
        if(v<32)printf("\\u%04x",v);
        else{if(v=='"'||v=='\\')putchar('\\');putchar(v);}
    }
    putchar('"');
}
/* Strict ASCII decimal. Fast division when significand and scale are both
   exactly representable. strtod handles long mantissas and signed exponents. */
static double fn_parse_f64(D x){
    if(x.n==0||x.n>1024)fail("invalid decimal length");
    U i=0,n=0,digits=0,frac=0,scale=1;
    bool neg=x.p[0]=='-';
    if(neg||x.p[0]=='+')i++;
    while(i<x.n&&x.p[i]>='0'&&x.p[i]<='9'){
        n=n*10+x.p[i++]-48;digits++;
    }
    if(i<x.n&&x.p[i]=='.'){
        i++;
        while(i<x.n&&x.p[i]>='0'&&x.p[i]<='9'){
            n=n*10+x.p[i++]-48;digits++;scale*=10;frac++;
        }
    }
    if(!digits)fail("invalid decimal");
    if(i==x.n&&digits<=15&&frac<=15){
        double v=(double)n/(double)scale;
        return neg?-v:v;
    }
    if(i<x.n&&(x.p[i]=='e'||x.p[i]=='E')){
        i++;if(i<x.n&&(x.p[i]=='-'||x.p[i]=='+'))i++;
        U first=i;
        while(i<x.n&&x.p[i]>='0'&&x.p[i]<='9')i++;
        if(i==first)fail("empty exponent");
    }
    if(i!=x.n)fail("invalid decimal");
    char buf[1025],*end;
    memcpy(buf,x.p,x.n);buf[x.n]=0;
    double result=strtod(buf,&end);
    if(end!=buf+x.n||!isfinite(result))fail("decimal outside f64 range");
    return result;
}
static void map_rows(D data,D model,Array out,U n,U w,RangeFn fn){
    if(!n)return;
    if(n>data.n/w||n>out.n)fail("row out of range");
    Classifier m={data,model,out.p,0,w};
    balance(fn,&m,n,workers(n,128));
}
#if defined(__AVX512BW__)
__attribute__((target("avx512vnni")))
static int32_t dot_simd(const unsigned char *a,const unsigned char *b,U n){
    __m512i s=_mm512_setzero_si512(),mask=_mm512_set1_epi8((char)128);
    U i=0;
    for(;i+64<=n;i+=64){
        __m512i x=_mm512_loadu_si512(a+i);
        __m512i y=_mm512_xor_si512(_mm512_loadu_si512(b+i),mask);
        s=_mm512_dpbusd_epi32(s,x,y);
    }
    if(i<n){
        U m=(UINT64_C(1)<<(n-i))-1;
        __m512i x=_mm512_maskz_loadu_epi8(m,a+i);
        __m512i y=_mm512_xor_si512(_mm512_maskz_loadu_epi8(m,b+i),mask);
        s=_mm512_dpbusd_epi32(s,x,y);
    }
    return _mm512_reduce_add_epi32(s);
}
#endif
static U signed_dot(D x,D model,U start,U n){
    if(n>x.n||start>model.n||n>model.n-start)fail("index out of range");
#if defined(__AVX512BW__)
    if(novaasr_ext(11))return (U)dot_simd(x.p,model.p+start,n);
#endif
    int32_t v=0;
    for(U i=0;i<n;i++)v+=(int)x.p[i]*((int)model.p[start+i]-128);
    return (U)v;
}
static D fn_read_view(U argno,U from,U count){
    D f=input(argno);
    if(from>f.n||count>f.n-from)fail("view out of range");
    return (D){f.p+from,count};
}
typedef struct { Classifier rows;const unsigned char *weights; } DotBatch;
#if defined(__AVX512BW__)
__attribute__((target("avx512vnni")))
static inline __attribute__((always_inline)) void bank_fixed(const unsigned char *x,const unsigned char *p,int32_t *scores,U w,U groups){
    __m512i s[8];
    for(U k=0;k<groups;k++)s[k]=_mm512_setzero_si512();
    U off=0;
    /* Combine four adjacent nonzero masks into a single sparse iteration. */
    for(;off+256<=w;off+=256){
        U active=0;
        for(int r=0;r<4;r++){
            __m512i v=_mm512_loadu_si512(x+off+r*64);
            active|=(U)_mm512_test_epi32_mask(v,v)<<(r*16);
        }
        while(active){
            U i=off+4*__builtin_ctzll(active);active&=active-1;
            uint32_t v;memcpy(&v,x+i,4);
            for(U k=0;k<groups;k++)
                s[k]=_mm512_dpbusd_epi32(s[k],_mm512_set1_epi32((int)v),_mm512_loadu_si512(p+i*16*groups+k*64));
        }
    }
    for(;off<w;off+=64){
        __m512i row=off+64<=w?_mm512_loadu_si512(x+off):_mm512_maskz_loadu_epi32((1u<<((w-off)/4))-1,x+off);
        unsigned mask=_mm512_test_epi32_mask(row,row);
        while(mask){
            U i=off+4*__builtin_ctz(mask);mask&=mask-1;
            uint32_t v;memcpy(&v,x+i,4);
            for(U k=0;k<groups;k++)
                s[k]=_mm512_dpbusd_epi32(s[k],_mm512_set1_epi32((int)v),_mm512_loadu_si512(p+i*16*groups+k*64));
        }
    }
    for(U k=0;k<groups;k++)_mm512_storeu_si512(scores+16*k,s[k]);
}
__attribute__((target("avx512vnni")))
static void bank(const unsigned char *x,const unsigned char *p,int32_t *scores,U w,U groups){
    switch(groups){
#define TILES(M) case M:bank_fixed(x,p,scores,w,M);return;
        TILES(1) TILES(2) TILES(3) TILES(4) TILES(5) TILES(6) TILES(7) TILES(8)
#undef TILES
    }
}
#else
static void bank(const unsigned char *x,const unsigned char *p,int32_t *scores,U w,U groups){fail("unavailable vector backend");}
#endif
static void dot_batch(D data,D model,Array out,U n,U w,U k,RangeFn work){
    if(!n)return;
    if(n>data.n/w||n>out.n||k>model.n/w)fail("index out of range");
    unsigned char *p=NULL;
#if defined(__AVX512BW__)
    if(n>=64&&novaasr_ext(11)){
        U groups=(k+15)/16;
        p=bank_alloc(w*16*groups);
        if(p)memset(p,0,w*16*groups);
        if(p)for(U j=0;j<k;j++)for(U i=0;i<w;i++)
            p[((i/4)*groups+j/16)*64+4*(j%16)+i%4]=model.p[j*w+i]^128;
    }
#endif
    DotBatch ctx={{data,model,out.p,k,w},p};
    balance(work,&ctx,n,workers(n,128));free(p);
}
// Hoist bounds once for affine model slices. Keep u64 modular arithmetic.
static U weighted_sum(Array a,D m,U start,U width) {
    if(width>a.n||start>m.n||width>m.n-start)fail("index out of range");
    const unsigned char *p=m.p+start;
    U s=0;
#if defined(__AVX512BW__)
    if(width==32){
        __m512i x0=_mm512_loadu_si512(a.p),x1=_mm512_loadu_si512(a.p+8);
        __m512i x2=_mm512_loadu_si512(a.p+16),x3=_mm512_loadu_si512(a.p+24);
        __m512i big=_mm512_or_si512(_mm512_or_si512(x0,x1),_mm512_or_si512(x2,x3));
#ifndef NOVAASR_NO_PAIRED_DOT
        if(!_mm512_cmpgt_epu64_mask(big,_mm512_set1_epi64(32767))){
            __m512i v=_mm512_castsi128_si512(_mm512_cvtepi64_epi16(x0));
            v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x1),1);
            v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x2),2);
            v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x3),3);
            __m512i m=_mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)p)),_mm512_set1_epi16(128));
            return (U)_mm512_reduce_add_epi32(_mm512_madd_epi16(v,m));
        }
#endif
        if(!_mm512_cmpgt_epu64_mask(big,_mm512_set1_epi64(65535))){
            __m512i lo=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(x0)),_mm512_cvtepi64_epi32(x1),1);
            __m512i hi=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(x2)),_mm512_cvtepi64_epi32(x3),1);
            __m512i a0=_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)),_mm512_set1_epi32(128));
            __m512i a1=_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p+16))),_mm512_set1_epi32(128));
            return (U)_mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_mullo_epi32(lo,a0),_mm512_mullo_epi32(hi,a1)));
        }
    }
#endif
    for(U i=0;i<width;i++)s+=a.p[i]*((U)p[i]-128);
    return s;
}

/* Preserve source-order tie handling and unsigned wrapping, including bias. */
static inline void score_max32(Array a,D model,U off,U n,U bias,U *best,U *winner){
    if(a.n<32||off>model.n||n>(model.n-off)/32)fail("index out of range");
#if defined(__AVX512BW__)
    __m512i x0=_mm512_loadu_si512(a.p),x1=_mm512_loadu_si512(a.p+8);
    __m512i x2=_mm512_loadu_si512(a.p+16),x3=_mm512_loadu_si512(a.p+24);
    __m512i bits=_mm512_or_si512(_mm512_or_si512(x0,x1),_mm512_or_si512(x2,x3));
    if(!_mm512_cmpgt_epu64_mask(bits,_mm512_set1_epi64(32767))){
        /* 32 * 32767 * 128 < INT32_MAX. One pack serves the entire bank. */
        __m512i v=_mm512_castsi128_si512(_mm512_cvtepi64_epi16(x0));
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x1),1);
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x2),2);
        v=_mm512_inserti32x4(v,_mm512_cvtepi64_epi16(x3),3);
        /* In this range every bounded dot plus bias fits without unsigned
           wrap. Reduce four independent candidate scores in parallel. */
#ifndef NOVAASR_NO_SCORE_GROUP
        if(bias>=UINT64_C(134217728) && bias<=UINT64_MAX-UINT64_C(134217728)){
            U c=0;
            for(;c+4<=n;c+=4){
                int32_t delta[4];
                #pragma GCC unroll 4
                for(unsigned row=0;row<4;row++){
                    const unsigned char *p=model.p+off+(c+row)*32;
                    __m512i w=_mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)p)),_mm512_set1_epi16(128));
                    delta[row]=_mm512_reduce_add_epi32(_mm512_madd_epi16(v,w));
                }
                unsigned x=delta[1]>delta[0],y=2+(delta[3]>delta[2]);
                unsigned lane=delta[y]>delta[x]?y:x;
                U score=bias+(U)delta[lane];
                if(score>*best){*best=score;*winner=c+lane;}
            }
            for(;c<n;c++){
                U score=bias+weighted_sum(a,model,off+c*32,32);
                if(score>*best){*best=score;*winner=c;}
            }
            return;
        }
#endif
        for(U c=0;c<n;c++){
            const unsigned char *p=model.p+off+c*32;
            __m512i w=_mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)p)),_mm512_set1_epi16(128));
            U score=bias+(U)_mm512_reduce_add_epi32(_mm512_madd_epi16(v,w));
            if(score>*best){*best=score;*winner=c;}
        }
        return;
    }
#endif
    for(U c=0;c<n;c++){
        U score=bias+weighted_sum(a,model,off+c*32,32);
        if(score>*best){*best=score;*winner=c;}
    }
}
static void rolling_sum(void *,U,U,int);
typedef struct {D data;U width,cut,partial[MAX_JOBS][8];} Stream;
static U stream_exec(D d,U first,U width,U cut,RangeFn work){
    if(d.n<=first)return 0;
    U n=d.n-first,z=0;
    int jobs=workers(n,work==rolling_sum?917504:2097152);
    Stream j={.data=d,.width=width,.cut=cut};
    schedule(work,&j,n,jobs);
    for(int i=0;i<jobs;i++)z+=j.partial[i][0];
    return z;
}
static void rolling_sum(void *v,U i,U h,int id){
    Stream *j=v;U n=j->width,s=0,hits=0;
    const unsigned char *p=j->data.p;
    if(i<h){
        for(U k=0;k<n-1;k++)s+=p[i+k];
#if defined(__AVX512BW__) && !defined(NOVAASR_NO_PREFIX)
        __m512i zero=_mm512_setzero_si512();
        if(j->cut>255*n){j->partial[id][0]=0;return;}
        if(i<h){s+=p[i+n-1];hits+=s>=j->cut;i++;}
        /* 32 simultaneous windows. Prefix arithmetic uses the ring modulo
           2^16. The final sums are exact for widths up to 65535/255. */
#ifndef NOVAASR_WIDE_PREFIX
        if(n<=257 && i+32<=h){
            __m512i carry=_mm512_set1_epi16((short)s);
            __m512i cut=_mm512_set1_epi16((short)j->cut);
            __m512i last=_mm512_set1_epi16(31);
            __m512i shuffle=_mm512_set1_epi16(0x0f0e);
            for(;i+32<=h;i+=32){
                __m512i a=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(p+i+n-1)));
                __m512i b=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(p+i-1)));
                __m512i x=_mm512_sub_epi16(a,b);
                x=_mm512_add_epi16(x,_mm512_bslli_epi128(x,2));
                x=_mm512_add_epi16(x,_mm512_bslli_epi128(x,4));
                x=_mm512_add_epi16(x,_mm512_bslli_epi128(x,8));
                __m512i z=_mm512_shuffle_epi8(x,shuffle);
                z=_mm512_alignr_epi32(z,zero,12);
                z=_mm512_add_epi16(z,_mm512_alignr_epi32(z,zero,12));
                z=_mm512_add_epi16(z,_mm512_alignr_epi32(z,zero,8));
                x=_mm512_add_epi16(x,z);
                __m512i total=_mm512_add_epi16(x,carry);
                carry=_mm512_add_epi16(carry,_mm512_permutexvar_epi16(last,x));
                hits+=__builtin_popcount(_mm512_cmpge_epu16_mask(total,cut));
            }
            s=(uint16_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
        }
#endif
        for(;i+16<=h;i+=16){
            __m512i enter=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p+i+n-1)));
            __m512i leave=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p+i-1)));
            __m512i x=_mm512_sub_epi32(enter,leave);
            #define SHIFT_ADD(D,M) x=_mm512_add_epi32(x,_mm512_alignr_epi32(x,zero,16-(D)))
            SHIFT_ADD(1,0xfffe);SHIFT_ADD(2,0xfffc);SHIFT_ADD(4,0xfff0);SHIFT_ADD(8,0xff00);
            #undef SHIFT_ADD
            x=_mm512_add_epi32(x,_mm512_set1_epi32((int)s));
            hits+=__builtin_popcount(_mm512_cmpge_epu32_mask(x,_mm512_set1_epi32((int)j->cut)));
            s=(unsigned)_mm_extract_epi32(_mm512_extracti32x4_epi32(x,3),3);
        }
        if(i<h)s-=p[i-1];
#endif
        for(;i<h;i++){
            s+=p[i+n-1];hits+=s>=j->cut;s-=p[i];
        }
    }
    j->partial[id][0]=hits;
}
static void change_count(void *v,U i,U h,int id){
    Stream *j=v;const unsigned char *p=j->data.p;
    U lag=j->width,t=j->cut,hits=0;
#if defined(__AVX512BW__)
    #pragma GCC unroll 4
    for(;i+64<=h;i+=64){
        __m512i x=_mm512_loadu_si512(p+i),y=_mm512_loadu_si512(p+i+lag);
        __m512i diff=_mm512_sub_epi8(_mm512_max_epu8(x,y),_mm512_min_epu8(x,y));
        hits+=__builtin_popcountll(_mm512_cmpgt_epu8_mask(diff,_mm512_set1_epi8((char)t)));
    }
#elif defined(__AVX2__)
    for(;i+32<=h;i+=32){
        __m256i x=_mm256_loadu_si256((const __m256i*)(p+i)),y=_mm256_loadu_si256((const __m256i*)(p+i+lag));
        __m256i diff=_mm256_sub_epi8(_mm256_max_epu8(x,y),_mm256_min_epu8(x,y));
        __m256i above=_mm256_subs_epu8(diff,_mm256_set1_epi8((char)t));
        hits+=32-__builtin_popcount(_mm256_movemask_epi8(_mm256_cmpeq_epi8(above,_mm256_setzero_si256())));
    }
#endif
    for(;i<h;i++)hits+=(p[i]+t<p[i+lag]||p[i+lag]+t<p[i]);
    j->partial[id][0]=hits;
}
static void prefix_search(void *v,U i,U h,int id){
    Stream *j=v;const unsigned char *key=j->data.p,*p=key+j->width;
    U n=j->width,hits=0;
#if defined(__AVX512BW__)
    U left=0,right=n-1;
    /* On long documents, select two positions using a sample of candidate starts.
       All matching candidates are verified against the full key. */
    bool rare=false;
    if(h-i>131072 && n>2 && n<=16){
        U freq[16]={0},best=UINT64_MAX;
        for(int r=0;r<12;r++){
            U x=i+(h-i-64)*r/12;
            for(U k=0;k<n;k++){
                __m512i v=_mm512_loadu_si512(p+x+k);
                freq[k]+=__builtin_popcountll(_mm512_cmpeq_epi8_mask(v,_mm512_set1_epi8(key[k])));
            }
        }
        for(U k=0;k<n;k++)if(freq[k]<best){best=freq[k];left=k;}
        rare=best==0;
        best=UINT64_MAX;
        for(U k=0;k<n;k++)if(k!=left){
            U hits=0;
            for(int r=0;r<12;r++){
                U x=i+(h-i-64)*r/12;
                U m=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+x+left),_mm512_set1_epi8(key[left]));
                hits+=__builtin_popcountll(m&_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+x+k),_mm512_set1_epi8(key[k])));
            }
            if(hits<best){best=hits;right=k;}
        }
    }
    __m512i a=_mm512_set1_epi8(key[left]),b=_mm512_set1_epi8(key[right]);
    /* Sampling only selects a filter. Even a lone rare byte requires
       exact verification, including overlapping matches across lanes. */
#ifndef NOVAASR_NO_RARE
    if(rare)for(;i+256<=h;i+=256){
        U m[4];
        for(int r=0;r<4;r++)m[r]=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+r*64+left),a);
        if(!(m[0]|m[1]|m[2]|m[3]))continue;
        if(__builtin_popcountll(m[0]|m[1]|m[2]|m[3])>12)break;
        for(int r=0;r<4;r++)while(m[r]){
            const unsigned char *x=p+i+64*r+__builtin_ctzll(m[r]);
            hits+=n==6?!memcmp(x,key,6):!memcmp(x,key,n);m[r]&=m[r]-1;
        }
    }
#endif
    /* Test four candidate blocks together. Resolve sparse positives exactly. */
    if(n>=3 && n<=16)for(;i+256<=h;i+=256){
        U masks[4];
        for(int k=0;k<4;k++)
            masks[k]=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+k*64+left),a)&
                     _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+k*64+right),b);
        if(!(masks[0]|masks[1]|masks[2]|masks[3]))continue;
        for(int k=0;k<4;k++){
            U m=masks[k];const unsigned char *base=p+i+k*64;
            if(__builtin_popcountll(m)>8){
                for(U t=0;t<n&&m;t++)
                    m&=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(base+t),_mm512_set1_epi8(key[t]));
                hits+=__builtin_popcountll(m);
            }else while(m){
                const unsigned char *x=base+__builtin_ctzll(m);
                hits+=n==6?!memcmp(x,key,6):!memcmp(x,key,n);
                m&=m-1;
            }
        }
    }
    for(;i+64<=h;i+=64){
        U mask=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+left),a)&
               _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+right),b);
        if(n==2){hits+=__builtin_popcountll(mask);continue;}
        if(__builtin_popcountll(mask)>8){
            for(U k=0;k<n&&mask;k++)
                mask&=_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p+i+k),_mm512_set1_epi8(key[k]));
            hits+=__builtin_popcountll(mask);
        }else while(mask){
            const unsigned char *x=p+i+__builtin_ctzll(mask);
            hits+=n==6?!memcmp(x,key,6):!memcmp(x,key,n);
            mask&=mask-1;
        }
    }
#endif
    while(i<h){
        const unsigned char *x=memchr(p+i,*key,h-i);
        if(!x)break;
        hits+=!memcmp(x+1,key+1,n-1);
        i=(U)(x-p)+1;
    }
    j->partial[id][0]=hits;
}
/* Each worker builds a private bitmap, then the caller merges the words. */
typedef struct {D d;Flags flags;unsigned char *parts;U stride;} Fill;
static void fill_part(void *ctx,U l,U h,int id){
    Fill *j=ctx;Flags f=j->flags;
    if(id)f.p=j->parts+(id-1)*j->stride;
    for(U i=l;i<h;i++)fput(f,load32(j->d,(i+1)*4),1);
}
static void fill_bits(D d,Flags f,U end){
    if(end<=1)return;
    if(end>d.n/4)fail("index out of range");
    U n=end-1,stride=((f.n+511)/512)*64;
    int jobs=workers(n,most(262144,stride));
#ifdef NOVAASR_SERIAL_BUILD
    jobs=1;
#endif
    unsigned char *tmp=NULL;
    if(jobs>1 && stride*(jobs-1)<=16777216)tmp=calloc(jobs-1,stride);
    if(!tmp){
        const unsigned char *p=d.p+4;
        for(U i=0;i<n;i++){
            uint32_t key;memcpy(&key,p+4*i,4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            key=__builtin_bswap32(key);
#endif
            fput(f,key,1);
        }
        return;
    }
    Fill c={d,f,tmp,stride};
    schedule(fill_part,&c,n,jobs);
    for(int b=1;b<jobs;b++){
        unsigned char *q=tmp+(b-1)*stride;
        for(U k=0;k<(f.n+7)/8;k++)f.p[k]|=q[k];
    }
    free(tmp);
}

static Array borrow_region(Array a,U start,U n){
    if(start>a.n||n>a.n-start)fail("borrow out of range");
    return (Array){start?a.p+start:a.p,n};
}

/* A is a set, B a bag. Every successful speculative path checks its
   preconditions. Never assume externally supplied lists are sorted. */
#ifdef __AVX512BW__
static bool ascending(const unsigned char *p,U n,U limit){
    U i=1;
    if(!n)return true;
    for(;i+16<=n;i+=16){
        __m512i a=_mm512_loadu_si512(p+4*(i-1));
        __m512i b=_mm512_loadu_si512(p+4*i);
        if(_mm512_cmpge_epu32_mask(a,b))return false;
    }
    D d={p,n*4};
    for(;i<n;i++)if(load32(d,4*(i-1))>=load32(d,4*i))return false;
    return load32(d,4*(n-1))<limit;
}
static bool sparse_join(D a,D b,U domain,U *count,U *sum){
    U m=b.n/4,n=a.n/4;
    if(!ascending(a.p,n,domain)||!ascending(b.p,m,domain))return false;
    U j=0;
    for(U i=0;i<n&&j<m;i++){
        uint32_t x=load32(a,4*i);
        while(j+16<=m && load32(b,4*(j+15))<x)j+=16;
        if(j+16<=m){
            __m512i y=_mm512_loadu_si512(b.p+4*j);
            if(_mm512_cmpeq_epi32_mask(y,_mm512_set1_epi32(x))){++*count;*sum+=x;}
        }else{
            while(j<m && load32(b,4*j)<x)j++;
            if(j<m&&load32(b,4*j)==x){++*count;*sum+=x;}
        }
    }
    return true;
}
#endif
typedef struct {D a,b;U max;U part[MAX_JOBS][8];} RangeJoin;
static U pivot(D d,U x){
    U l=0,r=d.n/4;
    while(l<r){
        U mid=l+(r-l)/2;
        if(load32(d,4*mid)<x)l=mid+1;else r=mid;
    }
    return l;
}
static void partition_join(void *ctx,U l,U h,int id){
    RangeJoin *r=ctx;
    U a0=l?pivot(r->a,l):0,a1=h==r->max?r->a.n/4:pivot(r->a,h);
    U b0=l?pivot(r->b,l):0,b1=h==r->max?r->b.n/4:pivot(r->b,h);
    if(a0>a1||b0>b1)return;
    /* The partitions share identical endpoints, even on disordered input.
       Reject a misplaced key before accessing any worker-local storage. */
    /* Padding lets the last bitmap word start a full 16-word load. */
    unsigned char *table=calloc(((h-l+31)/32+15)*4,1);
    if(!table)return;
    U hits=0,sum=0;
    #pragma GCC unroll 4
    for(U i=a0;i<a1;i++){
        U x=load32(r->a,i*4)-l;
        if(x>=h-l)goto done;
        table[x>>3]|=1u<<(x&7);
    }
    U i=b0;
#if defined(__AVX512BW__) && !defined(NOVAASR_NO_GATHER)
    /* An intersection is admitted only for domains <= 2^23. Accumulating
       256 keys per lane stays below INT32_MAX. Offset checks precede loads. */
    for(;i+16<=b1;){
        U stop=i+least(4096,b1-i);
        __m512i sums=_mm512_setzero_si512();
        for(;i+16<=stop;i+=16){
            __m512i keys=_mm512_loadu_si512(r->b.p+4*i);
            __m512i x=_mm512_sub_epi32(keys,_mm512_set1_epi32(l));
            if(_mm512_cmpge_epu32_mask(x,_mm512_set1_epi32(h-l)))goto done;
            __m512i slots=_mm512_srli_epi32(x,5),bits;
#ifndef NOVAASR_FORCE_GATHER
            unsigned first=(unsigned)_mm_cvtsi128_si32(_mm512_castsi512_si128(slots));
            __m512i off=_mm512_sub_epi32(slots,_mm512_set1_epi32(first));
            if(!_mm512_cmpge_epu32_mask(off,_mm512_set1_epi32(16))){
                bits=_mm512_permutexvar_epi32(off,_mm512_loadu_si512(table+4*first));
            }else
#endif
            bits=_mm512_i32gather_epi32(slots,table,4);
            __m512i mask=_mm512_sllv_epi32(_mm512_set1_epi32(1),_mm512_and_si512(x,_mm512_set1_epi32(31)));
            __mmask16 hit=_mm512_test_epi32_mask(bits,mask);
            hits+=__builtin_popcount(hit);
            sums=_mm512_mask_add_epi32(sums,hit,sums,keys);
        }
        sum+=(U)_mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_and_si512(sums,_mm512_set1_epi64(0xffffffffu)),_mm512_srli_epi64(sums,32)));
    }
#endif
    for(;i<b1;i++){
        U x=load32(r->b,i*4),y=x-l;
        if(y>=h-l)goto done;
        U ok=(table[y>>3]>>(y&7))&1;hits+=ok;sum+=ok*x;
    }
    r->part[id][0]=hits;r->part[id][1]=sum;r->part[id][2]=1;
done:
    free(table);
}
static void intersection(D d,U first,U domain,U *count,U *sum){
    if(first>d.n/4)fail("index out of range");
    if(first){
        D a=sub(d,4,4*first),b=sub(d,4*first,d.n);
#ifndef NOVAASR_GENERIC_JOIN
#ifdef __AVX512BW__
        if(a.n<=b.n/16 && sparse_join(a,b,domain,count,sum))return;
#endif
        if(d.n>=2097152 && domain<=d.n && domain<=8388608){
            RangeJoin job={.a=a,.b=b,.max=domain};
            int jobs=workers(d.n,1048576);
            schedule(partition_join,&job,domain,jobs);
            U c=0,s=0;bool ok=true;
            for(int i=0;i<jobs;i++){
                c+=job.part[i][0];s+=job.part[i][1];ok &= job.part[i][2]!=0;
            }
            if(ok){*count=c;*sum=s;return;}
        }
#endif
    }
    Flags storage={0},f=make_flags(&storage,domain);
    fill_bits(d,f,first);probe_flags(d,first,f,count,sum);
    free(f.p);
}

static U fn_energy(D local1, Array local2) {
    U tmp1 = local1.n;
    U tmp2 = tmp1 + UINT64_C(319);
    U tmp3 = tmp2 / divsafe(UINT64_C(320));
    U local3 = tmp3;
    U tmp4 = UINT64_C(0);
    U tmp5 = local3;
    for(U local4=tmp4;local4<tmp5;local4++) {
        U tmp6 = local4 * UINT64_C(320);
        U local5 = tmp6;
        U tmp7 = local5 + UINT64_C(320);
        U tmp8 = local1.n;
        U tmp9 = least(tmp7,tmp8);
        U local6 = tmp9;
        U local7 = UINT64_C(0);
        U tmp10 = UINT64_C(0);
        U tmp11 = local6 - local5;
        U tmp12 = tmp11 / divsafe(UINT64_C(2));
        U tmp13 = tmp12;
        for(U local8=tmp10;local8<tmp13;local8++) {
            U tmp14 = UINT64_C(2) * local8;
            U tmp15 = local5 + tmp14;
            U local9 = tmp15;
            U tmp16 = at(local1,local9);
            U tmp17 = local9 + UINT64_C(1);
            U tmp18 = at(local1,tmp17);
            U tmp19 = UINT64_C(256) * tmp18;
            U tmp20 = tmp16 + tmp19;
            U tmp21 = tmp20 ^ UINT64_C(32768);
            U local10 = tmp21;
            U tmp22 = local10 - UINT64_C(32768);
            U local11 = tmp22;
            U tmp23 = local11 * local11;
            U tmp24 = local7 + tmp23;
            local7 = tmp24;
        }
        setval(local2,local4,local7);
    }
    return local3;
}
static U fn_pause9(Array local20, U local21, U local22) {
    U local23 = local21;
    U local24 = UINT64_C(0);
    U tmp25 = local21;
    U tmp26 = local22;
    for(U local25=tmp25;local25<tmp26;local25++) {
        U local26 = UINT64_C(0);
        U tmp27 = local25 - UINT64_C(10);
        U tmp28 = tmp27;
        U tmp29 = local25 + UINT64_C(10);
        U tmp30 = local20.n;
        U tmp31 = least(tmp29,tmp30);
        U tmp32 = tmp31;
        for(U local27=tmp28;local27<tmp32;local27++) {
            U tmp33 = getval(local20,local27);
            U tmp34 = local26 + tmp33;
            local26 = tmp34;
        }
        U tmp35 = local25 - UINT64_C(3);
        U tmp36 = tmp35;
        U tmp37 = local25 + UINT64_C(3);
        U tmp38 = local20.n;
        U tmp39 = least(tmp37,tmp38);
        U tmp40 = tmp39;
        for(U local28=tmp36;local28<tmp40;local28++) {
            U tmp41 = getval(local20,local28);
            U tmp42 = UINT64_C(2) * tmp41;
            U tmp43 = local26 + tmp42;
            local26 = tmp43;
        }
        bool tmp44 = local25 == local21;
        bool tmp45 = tmp44;
        if(!tmp45) {
            bool tmp46 = local26 <= local24;
            tmp45 = tmp46;
        }
        if(tmp45) {
            local24 = local26;
            local23 = local25;
        }
    }
    return local23;
}
static U fn_splice14(Array local29, U local30, U local31, U local32) {
    U local33 = UINT64_C(0);
    U local34 = UINT64_C(0);
    U tmp47 = local29.n;
    U tmp48 = local30 + local31;
    U tmp49 = tmp48 + UINT64_C(315);
    U tmp50 = least(tmp47,tmp49);
    U local35 = tmp50;
    U tmp51 = local30 + UINT64_C(145);
    U local36 = tmp51;
    for(;;) {
        U tmp52 = local36 + UINT64_C(1);
        bool tmp53 = tmp52 < local35;
        bool tmp54 = tmp53;
        if(tmp54) {
            bool tmp55 = local34 == UINT64_C(0);
            tmp54 = tmp55;
        }
        if(!tmp54) break;
        U tmp56 = getval(local29,local36);
        bool tmp57 = tmp56 == UINT64_C(0);
        if(tmp57) {
            U tmp58 = local33 + UINT64_C(1);
            local33 = tmp58;
        }
        else {
            local33 = UINT64_C(0);
        }
        bool tmp59 = local33 >= UINT64_C(7);
        bool tmp60 = tmp59;
        if(tmp60) {
            U tmp61 = local36 + UINT64_C(1);
            U tmp62 = getval(local29,tmp61);
            bool tmp63 = tmp62 > UINT64_C(0);
            tmp60 = tmp63;
        }
        if(tmp60) {
            U tmp64 = local33 / divsafe(UINT64_C(2));
            U tmp65 = least(tmp64,UINT64_C(15));
            U tmp66 = local36 - tmp65;
            U local37 = tmp66;
            U tmp67 = local30 + UINT64_C(182);
            bool tmp68 = local37 >= tmp67;
            bool tmp69 = tmp68;
            if(tmp69) {
                U tmp70 = local37 + UINT64_C(152);
                U tmp71 = local29.n;
                bool tmp72 = tmp70 < tmp71;
                tmp69 = tmp72;
            }
            if(tmp69) {
                local34 = local37;
            }
        }
        U tmp73 = local36 + UINT64_C(1);
        local36 = tmp73;
    }
    U local38 = local32;
    bool tmp74 = local34 > UINT64_C(0);
    if(tmp74) {
        U tmp75 = local30 + local31;
        bool tmp76 = local34 <= tmp75;
        if(tmp76) {
            local38 = local34;
        }
        U tmp77 = local30 + local31;
        bool tmp78 = local34 > tmp77;
        bool tmp79 = tmp78;
        if(tmp79) {
            U tmp80 = local32 + UINT64_C(315);
            bool tmp81 = local34 < tmp80;
            tmp79 = tmp81;
        }
        if(tmp79) {
            U tmp82 = local34 - local30;
            U tmp83 = tmp82 / divsafe(UINT64_C(2));
            U tmp84 = local30 + tmp83;
            U local39 = tmp84;
            U tmp85 = local39 - UINT64_C(100);
            U tmp86 = local39 + UINT64_C(101);
            U tmp87 = fn_pause9(local29,tmp85,tmp86);
            local38 = tmp87;
        }
    }
    return local38;
}
static U fn_windows12(Array local40, U local41, U local42, Array local43, Array local44, bool local45, bool local46) {
    U local47 = UINT64_C(0);
    U local48 = UINT64_C(0);
    U local49 = UINT64_C(0);
    for(;;) {
        U tmp88 = local40.n;
        bool tmp89 = local47 < tmp88;
        if(!tmp89) break;
        U tmp90 = local40.n;
        U local50 = tmp90;
        U tmp91 = local50 - local47;
        bool tmp92 = tmp91 > local42;
        if(tmp92) {
            U tmp93 = local50 - local47;
            U tmp94 = local42 + local41;
            bool tmp95 = tmp93 < tmp94;
            if(tmp95) {
                U tmp96 = local50 - local47;
                U tmp97 = tmp96 / divsafe(UINT64_C(2));
                U tmp98 = local47 + tmp97;
                U local51 = tmp98;
                U tmp99 = local51 - UINT64_C(80);
                U tmp100 = local51 + UINT64_C(81);
                U tmp101 = fn_pause9(local40,tmp99,tmp100);
                local50 = tmp101;
            }
            else {
                U tmp102 = local47 + local41;
                U tmp103 = local47 + local42;
                U tmp104 = fn_pause9(local40,tmp102,tmp103);
                local50 = tmp104;
            }
        }
        U local52 = UINT64_C(0);
        U local53 = UINT64_C(0);
        U local54 = local50;
        U local55 = UINT64_C(515);
        U local56 = UINT64_C(470);
        if(local45) {
            local55 = UINT64_C(395);
            local56 = UINT64_C(350);
        }
        U tmp105 = local50 - local47;
        U tmp106 = local56 + UINT64_C(30);
        bool tmp107 = tmp105 >= tmp106;
        bool tmp108 = tmp107;
        if(tmp108) {
            U tmp109 = local40.n;
            U tmp110 = tmp109 - local47;
            U tmp111 = local56 + UINT64_C(330);
            bool tmp112 = tmp110 >= tmp111;
            tmp108 = tmp112;
        }
        if(tmp108) {
            U tmp113 = local47 + local56;
            U tmp114 = tmp113;
            U tmp115 = local54;
            for(U local57=tmp114;local57<tmp115;local57++) {
                U tmp116 = getval(local40,local57);
                bool tmp117 = tmp116 <= UINT64_C(160);
                if(tmp117) {
                    U tmp118 = local52 + UINT64_C(1);
                    local52 = tmp118;
                }
                else {
                    local52 = UINT64_C(0);
                }
                U tmp119 = getval(local40,local57);
                bool tmp120 = tmp119 == UINT64_C(0);
                if(tmp120) {
                    U tmp121 = local53 + UINT64_C(1);
                    local53 = tmp121;
                }
                else {
                    local53 = UINT64_C(0);
                }
                bool tmp122 = local45;
                if(tmp122) {
                    bool tmp123 = local53 >= UINT64_C(7);
                    tmp122 = tmp123;
                }
                bool tmp124 = tmp122;
                if(tmp124) {
                    bool tmp125 = local52 < UINT64_C(30);
                    tmp124 = tmp125;
                }
                bool tmp126 = tmp124;
                if(tmp126) {
                    U tmp127 = local47 + local55;
                    bool tmp128 = local57 >= tmp127;
                    tmp126 = tmp128;
                }
                bool tmp129 = tmp126;
                if(tmp129) {
                    U tmp130 = local57 + UINT64_C(300);
                    U tmp131 = local40.n;
                    bool tmp132 = tmp130 < tmp131;
                    tmp129 = tmp132;
                }
                bool tmp133 = tmp129;
                if(tmp133) {
                    bool tmp134 = local50 == local54;
                    tmp133 = tmp134;
                }
                if(tmp133) {
                    U tmp135 = local57 + UINT64_C(1);
                    U tmp136 = getval(local40,tmp135);
                    bool tmp137 = tmp136 > UINT64_C(0);
                    if(tmp137) {
                        U tmp138 = local53 / divsafe(UINT64_C(2));
                        U tmp139 = local57 - tmp138;
                        local50 = tmp139;
                    }
                }
                bool tmp140 = local52 >= UINT64_C(30);
                bool tmp141 = tmp140;
                if(tmp141) {
                    U tmp142 = local47 + local55;
                    bool tmp143 = local57 >= tmp142;
                    tmp141 = tmp143;
                }
                bool tmp144 = tmp141;
                if(tmp144) {
                    U tmp145 = local57 + UINT64_C(300);
                    U tmp146 = local40.n;
                    bool tmp147 = tmp145 < tmp146;
                    tmp144 = tmp147;
                }
                bool tmp148 = tmp144;
                if(tmp148) {
                    bool tmp149 = local50 == local54;
                    tmp148 = tmp149;
                }
                if(tmp148) {
                    U tmp150 = local57 - UINT64_C(14);
                    local50 = tmp150;
                }
            }
        }
        if(local46) {
            U tmp151 = fn_splice14(local40,local47,local42,local50);
            local50 = tmp151;
        }
        U tmp152 = local48 + UINT64_C(1);
        setval(local43,tmp152,local50);
        U local58 = local47;
        for(;;) {
            bool tmp153 = local58 < local50;
            bool tmp154 = tmp153;
            if(tmp154) {
                U tmp155 = getval(local40,local58);
                bool tmp156 = tmp155 <= UINT64_C(160);
                tmp154 = tmp156;
            }
            if(!tmp154) break;
            U tmp157 = local58 + UINT64_C(1);
            local58 = tmp157;
        }
        bool tmp158 = local58 < local50;
        if(tmp158) {
            U local59 = local49;
            bool local60 = true;
            for(;;) {
                bool tmp159 = local59 > UINT64_C(0);
                bool tmp160 = tmp159;
                if(tmp160) {
                    tmp160 = local60;
                }
                if(!tmp160) break;
                U tmp161 = local59 - UINT64_C(1);
                U tmp162 = getval(local44,tmp161);
                U local61 = tmp162;
                U tmp163 = local61 + UINT64_C(1);
                U tmp164 = getval(local43,tmp163);
                U tmp165 = getval(local43,local61);
                U tmp166 = tmp164 - tmp165;
                U tmp167 = local50 - local47;
                bool tmp168 = tmp166 < tmp167;
                if(tmp168) {
                    setval(local44,local59,local61);
                    U tmp169 = local59 - UINT64_C(1);
                    local59 = tmp169;
                }
                else {
                    local60 = false;
                }
            }
            setval(local44,local59,local48);
            U tmp170 = local49 + UINT64_C(1);
            local49 = tmp170;
        }
        U tmp171 = local48 + UINT64_C(1);
        local48 = tmp171;
        local47 = local50;
    }
    setval(local44,local49,local48);
    return local49;
}
static U fn_capacity13(U local62) {
    U tmp172 = local62 / divsafe(UINT64_C(180));
    U tmp173 = tmp172 + UINT64_C(4);
    return tmp173;
}
static bool fn_bed(Array local63) {
    U local64 = UINT64_C(0);
    U local65 = UINT64_C(0);
    U tmp174 = UINT64_C(0);
    U tmp175 = local63.n;
    U tmp176 = tmp175;
    for(U local66=tmp174;local66<tmp176;local66++) {
        U tmp177 = getval(local63,local66);
        bool tmp178 = tmp177 < UINT64_C(256000);
        if(tmp178) {
            U tmp179 = local64 + UINT64_C(1);
            local64 = tmp179;
        }
        U tmp180 = getval(local63,local66);
        bool tmp181 = tmp180 > UINT64_C(160000000);
        if(tmp181) {
            U tmp182 = local65 + UINT64_C(1);
            local65 = tmp182;
        }
    }
    U tmp183 = local63.n;
    bool tmp184 = tmp183 >= UINT64_C(2400);
    bool tmp185 = tmp184;
    if(tmp185) {
        U tmp186 = local64 * UINT64_C(16);
        U tmp187 = local63.n;
        bool tmp188 = tmp186 < tmp187;
        tmp185 = tmp188;
    }
    bool tmp189 = tmp185;
    if(tmp189) {
        U tmp190 = local65 * UINT64_C(9);
        U tmp191 = local63.n;
        bool tmp192 = tmp190 > tmp191;
        tmp189 = tmp192;
    }
    return tmp189;
}
static U fn_plan(Array local67, U local68, U local69, Array local70, Array local71) {
    bool tmp193 = fn_bed(local67);
    bool tmp194 = !tmp193;
    U tmp195 = fn_windows12(local67,local68,local69,local70,local71,true,tmp194);
    return tmp195;
}
static bool fn_accept(double local72, double local73) {
    bool tmp196 = local72 > 0.6;
    bool tmp197 = tmp196;
    if(tmp197) {
        double tmp198 = finite_result(0.0 - 0.5);
        bool tmp199 = local73 < tmp198;
        tmp197 = tmp199;
    }
    bool tmp200 = !tmp197;
    return tmp200;
}
static U fn_unescape(U local74) {
    U v0=local74;
    U v1=UINT64_C(256);
    bool v2=v0>=v1;
    U v3=UINT64_C(288);
    bool v4=v0<=v3;
    bool v5=v2&&v4;
    U v6=v0-v1;
    U v7=v5?v6:v0;
    U v8=UINT64_C(289);
    bool v9=v0>=v8;
    U v10=UINT64_C(322);
    bool v11=v0<=v10;
    bool v12=v9&&v11;
    U v13=v0-v8;
    U v14=UINT64_C(127);
    U v15=v13+v14;
    U v16=v12?v15:v7;
    U v17=UINT64_C(323);
    bool v18=v0==v17;
    U v19=UINT64_C(173);
    U v20=v18?v19:v16;
    return v20;
}
static U fn_decode(Array local76, D local77, Array local78, Array local79) {
    U local80 = UINT64_C(0);
    U local81 = UINT64_C(0);
    for(;;) {
        U tmp201 = local76.n;
        bool tmp202 = local81 < tmp201;
        bool tmp203 = tmp202;
        if(tmp203) {
            U tmp204 = getval(local76,local81);
            bool tmp205 = tmp204 != UINT64_C(50256);
            tmp203 = tmp205;
        }
        if(!tmp203) break;
        U tmp206 = getval(local76,local81);
        U local82 = tmp206;
        bool tmp207 = local82 < UINT64_C(50256);
        if(tmp207) {
            U tmp208 = getval(local78,local82);
            U local83 = tmp208;
            U tmp209 = local82 + UINT64_C(1);
            U tmp210 = getval(local78,tmp209);
            U local84 = tmp210;
            for(;;) {
                bool tmp211 = local83 < local84;
                if(!tmp211) break;
                U tmp212 = at(local77,local83);
                U tmp213 = local83 + UINT64_C(1);
                U tmp214 = at(local77,tmp213);
                U tmp215 = tmp214 * UINT64_C(256);
                U tmp216 = tmp212 + tmp215;
                U local85 = tmp216;
                U tmp217 = fn_unescape(local85);
                setval(local79,local80,tmp217);
                U tmp218 = local80 + UINT64_C(1);
                local80 = tmp218;
                U tmp219 = local83 + UINT64_C(2);
                local83 = tmp219;
            }
        }
        U tmp220 = local81 + UINT64_C(1);
        local81 = tmp220;
    }
    return local80;
}
static U fn_schedule(bool local86, Array local87) {
    U local88 = UINT64_C(0);
    if(local86) {
        setval(local87,local88,UINT64_C(12));
        U tmp221 = local88 + UINT64_C(1);
        local88 = tmp221;
    }
    else {
        setval(local87,local88,UINT64_C(1));
        U tmp222 = local88 + UINT64_C(1);
        setval(local87,tmp222,UINT64_C(2));
        U tmp223 = local88 + UINT64_C(2);
        local88 = tmp223;
    }
    U tmp224 = UINT64_C(0);
    U tmp225 = UINT64_C(6);
    for(U local89=tmp224;local89<tmp225;local89++) {
        U tmp226 = local89 * UINT64_C(256);
        U local90 = tmp226;
        U tmp227 = local90 + UINT64_C(3);
        setval(local87,local88,tmp227);
        U tmp228 = local88 + UINT64_C(1);
        U tmp229 = local90 + UINT64_C(4);
        setval(local87,tmp228,tmp229);
        U tmp230 = local88 + UINT64_C(2);
        U tmp231 = local90 + UINT64_C(5);
        setval(local87,tmp230,tmp231);
        U tmp232 = local88 + UINT64_C(3);
        U tmp233 = local90 + UINT64_C(6);
        setval(local87,tmp232,tmp233);
        U tmp234 = local88 + UINT64_C(4);
        local88 = tmp234;
        if(local86) {
            U tmp235 = local90 + UINT64_C(13);
            setval(local87,local88,tmp235);
            U tmp236 = local88 + UINT64_C(1);
            U tmp237 = local90 + UINT64_C(14);
            setval(local87,tmp236,tmp237);
            U tmp238 = local88 + UINT64_C(2);
            U tmp239 = local90 + UINT64_C(15);
            setval(local87,tmp238,tmp239);
            U tmp240 = local88 + UINT64_C(3);
            U tmp241 = local90 + UINT64_C(16);
            setval(local87,tmp240,tmp241);
            U tmp242 = local88 + UINT64_C(4);
            local88 = tmp242;
        }
        U tmp243 = local90 + UINT64_C(7);
        setval(local87,local88,tmp243);
        U tmp244 = local88 + UINT64_C(1);
        U tmp245 = local90 + UINT64_C(8);
        setval(local87,tmp244,tmp245);
        U tmp246 = local88 + UINT64_C(2);
        U tmp247 = local90 + UINT64_C(9);
        setval(local87,tmp246,tmp247);
        U tmp248 = local88 + UINT64_C(3);
        local88 = tmp248;
    }
    setval(local87,local88,UINT64_C(10));
    U tmp249 = local88 + UINT64_C(1);
    local88 = tmp249;
    if(local86) {
        setval(local87,local88,UINT64_C(17));
        U tmp250 = local88 + UINT64_C(1);
        local88 = tmp250;
    }
    else {
        U tmp251 = UINT64_C(0);
        U tmp252 = UINT64_C(6);
        for(U local91=tmp251;local91<tmp252;local91++) {
            U tmp253 = UINT64_C(256) * local91;
            U tmp254 = tmp253 + UINT64_C(11);
            setval(local87,local88,tmp254);
            U tmp255 = local88 + UINT64_C(1);
            local88 = tmp255;
        }
    }
    return local88;
}
static U fn_policy(Array local92, Array local93) {
    U tmp256 = UINT64_C(50257);
    U tmp257 = UINT64_C(51864);
    for(U local94=tmp256;local94<tmp257;local94++) {
        setval(local93,local94,UINT64_C(1));
    }
    Array tmp258 = local92;
    for(U tmp259=0;tmp259<tmp258.n;tmp259++) {
        U local95 = tmp258.p[tmp259];
        bool tmp260 = local95 < UINT64_C(50256);
        bool tmp261 = tmp260;
        if(tmp261) {
            bool tmp262 = local95 != UINT64_C(1);
            tmp261 = tmp262;
        }
        bool tmp263 = tmp261;
        if(tmp263) {
            bool tmp264 = local95 != UINT64_C(366);
            tmp263 = tmp264;
        }
        if(tmp263) {
            setval(local93,local95,UINT64_C(1));
        }
    }
    setval(local93,UINT64_C(220),UINT64_C(2));
    setval(local93,UINT64_C(50256),UINT64_C(2));
    return UINT64_C(51864);
}
static U fn_pick(Array local96, Array local97, bool local98) {
    U local99 = UINT64_C(0);
    U local100 = UINT64_C(0);
    U tmp265 = UINT64_C(0);
    U tmp266 = UINT64_C(50257);
    for(U local101=tmp265;local101<tmp266;local101++) {
        U tmp267 = getval(local97,local101);
        bool tmp268 = tmp267 == UINT64_C(0);
        bool tmp269 = tmp268;
        if(!tmp269) {
            U tmp270 = getval(local97,local101);
            bool tmp271 = tmp270 == UINT64_C(2);
            bool tmp272 = tmp271;
            if(tmp272) {
                bool tmp273 = !local98;
                tmp272 = tmp273;
            }
            tmp269 = tmp272;
        }
        bool tmp274 = tmp269;
        if(tmp274) {
            U tmp275 = getval(local96,local101);
            bool tmp276 = tmp275 > local99;
            tmp274 = tmp276;
        }
        if(tmp274) {
            U tmp277 = getval(local96,local101);
            local99 = tmp277;
            local100 = local101;
        }
    }
    return local100;
}
static U fn_context(U local102) {
    U tmp278 = local102 + UINT64_C(24);
    U tmp279 = tmp278 + UINT64_C(127);
    U tmp280 = tmp279 / divsafe(UINT64_C(128));
    U tmp281 = tmp280 * UINT64_C(64);
    U tmp282 = most(UINT64_C(128),tmp281);
    U tmp283 = least(UINT64_C(1024),tmp282);
    return tmp283;
}
static U fn_compact(Array local103, Array local104) {
    U local105 = UINT64_C(0);
    U tmp284 = UINT64_C(0);
    U tmp285 = local103.n;
    U tmp286 = tmp285;
    for(U local106=tmp284;local106<tmp286;local106++) {
        U tmp287 = getval(local103,local106);
        bool tmp288 = tmp287 == UINT64_C(0);
        if(tmp288) {
            setval(local104,local105,local106);
            U tmp289 = local105 + UINT64_C(1);
            local105 = tmp289;
        }
    }
    return local105;
}
static bool fn_retry(U local107, U local108, bool local109) {
    U v0=local107;
    U v1=local108;
    bool v2=local109;
    U v3=UINT64_C(800);
    bool v4=v0>=v3;
    U v5=UINT64_C(0);
    bool v6=v1==v5;
    bool v7=v2||v6;
    U v8=UINT64_C(1500);
    bool v9=v0>=v8;
    U v10=UINT64_C(8);
    bool v11=v1<v10;
    bool v12=v9&&v11;
    bool v13=v7||v12;
    bool v14=v4&&v13;
    return v14;
}
static U fn_advance_count(U local110, bool local111) {
    U v0=local110;
    bool v1=local111;
    U v2=UINT64_C(1);
    U v3=UINT64_C(4);
    U v4=UINT64_C(16);
    bool v5=v0>=v4;
    U v6=UINT64_C(8);
    U v7=v5?v6:v3;
    bool v8=v0>=v3;
    U v9=UINT64_C(2);
    U v10=v8?v9:v2;
    bool v11=v0>=v6;
    U v12=v11?v3:v10;
    U v13=v1?v7:v12;
    return v13;
}
static U fn_batch_limit(bool local113) {
    bool v0=local113;
    U v1=UINT64_C(3);
    U v2=UINT64_C(64);
    U v3=v0?v2:v1;
    return v3;
}
static U fn_timeline(Array local115, Array local116) {
    U local117 = UINT64_C(0);
    U local118 = UINT64_C(0);
    for(;;) {
        U tmp290 = local115.n;
        bool tmp291 = local117 < tmp290;
        if(!tmp291) break;
        U local119 = local117;
        for(;;) {
            U tmp292 = local115.n;
            bool tmp293 = local119 < tmp292;
            bool tmp294 = tmp293;
            if(tmp294) {
                U tmp295 = getval(local115,local119);
                bool tmp296 = tmp295 == UINT64_C(0);
                tmp294 = tmp296;
            }
            if(!tmp294) break;
            U tmp297 = local119 + UINT64_C(1);
            local119 = tmp297;
        }
        U tmp298 = local119 - local117;
        bool tmp299 = tmp298 >= UINT64_C(56);
        if(tmp299) {
            U tmp300 = UINT64_C(0);
            U tmp301 = UINT64_C(16);
            for(U local120=tmp300;local120<tmp301;local120++) {
                U tmp302 = local118 + local120;
                U tmp303 = local117 + local120;
                setval(local116,tmp302,tmp303);
            }
            U tmp304 = local118 + UINT64_C(16);
            local118 = tmp304;
            U tmp305 = local119 - UINT64_C(16);
            local117 = tmp305;
        }
        U tmp306 = local115.n;
        bool tmp307 = local119 < tmp306;
        if(tmp307) {
            U tmp308 = local119 + UINT64_C(1);
            local119 = tmp308;
        }
        for(;;) {
            bool tmp309 = local117 < local119;
            if(!tmp309) break;
            setval(local116,local118,local117);
            U tmp310 = local118 + UINT64_C(1);
            local118 = tmp310;
            U tmp311 = local117 + UINT64_C(1);
            local117 = tmp311;
        }
    }
    return local118;
}
static bool fn_branch(double local121, U local122, U local123) {
    bool tmp312 = local122 >= local123;
    bool tmp313 = tmp312;
    if(tmp313) {
        bool tmp314 = local121 >= 0.0;
        tmp313 = tmp314;
    }
    bool tmp315 = tmp313;
    if(tmp315) {
        bool tmp316 = local121 < 2.0;
        tmp315 = tmp316;
    }
    return tmp315;
}
static bool fn_rerank(double local124, double local125, double local126, bool local127) {
    bool tmp317 = local127;
    if(tmp317) {
        double tmp318 = finite_result(local125 + local126);
        double tmp319 = finite_result(local124 + 0.16);
        bool tmp320 = tmp318 > tmp319;
        tmp317 = tmp320;
    }
    return tmp317;
}
static bool fn_looped(Array local128) {
    bool local129 = false;
    U tmp321 = UINT64_C(4);
    U tmp322 = UINT64_C(17);
    for(U local130=tmp321;local130<tmp322;local130++) {
        U local131 = UINT64_C(0);
        U tmp323 = local130;
        U tmp324 = local128.n;
        U tmp325 = tmp324;
        for(U local132=tmp323;local132<tmp325;local132++) {
            U tmp326 = getval(local128,local132);
            U tmp327 = local132 - local130;
            U tmp328 = getval(local128,tmp327);
            bool tmp329 = tmp326 == tmp328;
            if(tmp329) {
                U tmp330 = local131 + UINT64_C(1);
                local131 = tmp330;
                U tmp331 = local130 * UINT64_C(2);
                bool tmp332 = local131 >= tmp331;
                if(tmp332) {
                    local129 = true;
                }
            }
            else {
                local131 = UINT64_C(0);
            }
        }
    }
    return local129;
}
static bool fn_sparse(U local133, U local134, U local135) {
    U v0=local133;
    U v1=local134;
    U v2=local135;
    U v3=UINT64_C(640);
    bool v4=v0>=v3;
    U v5=UINT64_C(8);
    bool v6=v2>=v5;
    bool v7=v4&&v6;
    U v8=UINT64_C(2);
    U v9=v1*v8;
    U v10=UINT64_C(3);
    U v11=v9+v10;
    bool v12=v11<v2;
    bool v13=v7&&v12;
    return v13;
}
static U fn_reader_block(U local136) {
    U v0=local136;
    U v1=UINT64_C(192000);
    bool v2=v0<v1;
    U v3=v2?v0:v1;
    return v3;
}
static U fn_forks9(U local138, U local139, bool local140) {
    U tmp333 = local139 / divsafe(UINT64_C(3));
    U tmp334 = UINT64_C(1) + tmp333;
    U tmp335 = least(UINT64_C(4),tmp334);
    U local141 = tmp335;
    if(local140) {
        U tmp336 = UINT64_C(1) + local139;
        U tmp337 = least(UINT64_C(8),tmp336);
        local141 = tmp337;
    }
    bool tmp338 = local138 < UINT64_C(6);
    bool tmp339 = tmp338;
    if(!tmp339) {
        bool tmp340 = local139 == UINT64_C(0);
        tmp339 = tmp340;
    }
    if(tmp339) {
        local141 = UINT64_C(0);
    }
    return local141;
}
static bool fn_compatible9(U local142, U local143) {
    U tmp341 = fn_context(local142);
    U tmp342 = fn_context(local143);
    bool tmp343 = tmp341 == tmp342;
    return tmp343;
}
static bool fn_review9(U local144, U local145, double local146, bool local147) {
    bool tmp344 = local144 >= UINT64_C(800);
    bool tmp345 = tmp344;
    if(tmp345) {
        bool tmp346 = local145 > UINT64_C(0);
        tmp345 = tmp346;
    }
    bool tmp347 = tmp345;
    if(tmp347) {
        double tmp348 = finite_result(0.0 - 0.7);
        bool tmp349 = local146 < tmp348;
        bool tmp350 = tmp349;
        if(!tmp350) {
            bool tmp351 = local147;
            if(tmp351) {
                double tmp352 = finite_result(0.0 - 0.35);
                bool tmp353 = local146 < tmp352;
                tmp351 = tmp353;
            }
            tmp350 = tmp351;
        }
        tmp347 = tmp350;
    }
    return tmp347;
}
static bool fn_revise9(double local148, double local149, U local150, U local151) {
    double tmp354 = finite_result(local148 + 0.06);
    bool tmp355 = local149 > tmp354;
    bool tmp356 = tmp355;
    if(tmp356) {
        U tmp357 = local151 * UINT64_C(4);
        U tmp358 = local150 * UINT64_C(3);
        bool tmp359 = tmp357 >= tmp358;
        tmp356 = tmp359;
    }
    bool tmp360 = tmp356;
    if(tmp360) {
        U tmp361 = UINT64_C(2) * local150;
        U tmp362 = tmp361 + UINT64_C(3);
        bool tmp363 = local151 <= tmp362;
        tmp360 = tmp363;
    }
    return tmp360;
}
static U fn_cache_offset10(U local152, U local153, bool local154) {
    U v0=local152;
    U v1=local153;
    bool v2=local154;
    U v3=UINT64_C(512);
    U v4=UINT64_C(51864);
    U v5=v2?v4:v3;
    U v6=UINT64_C(2);
    U v7=v1*v6;
    U v8=v5*v7;
    U v9=UINT64_C(4);
    U v10=v8*v9;
    U v11=v0*v1;
    U v12=UINT64_C(225);
    U v13=v11*v12;
    U v14=v3*v13;
    U v15=v6*v14;
    U v16=v9*v15;
    U v17=v10+v16;
    return v17;
}
static U fn_context12(U local156, bool local157) {
    U tmp364 = local156 + UINT64_C(24);
    U tmp365 = tmp364 + UINT64_C(63);
    U tmp366 = tmp365 / divsafe(UINT64_C(64));
    U tmp367 = tmp366 * UINT64_C(32);
    U tmp368 = most(UINT64_C(128),tmp367);
    U tmp369 = least(UINT64_C(1024),tmp368);
    U local158 = tmp369;
    if(local157) {
        U tmp370 = fn_context(local156);
        local158 = tmp370;
    }
    return local158;
}
static U fn_error12(U local159, U local160, U local161, U local162) {
    U tmp371 = local160 + local161;
    U tmp372 = tmp371 + local162;
    U tmp373 = tmp372 * UINT64_C(1000000);
    U tmp374 = local159 / divsafe(UINT64_C(2));
    U tmp375 = tmp373 + tmp374;
    U tmp376 = most(UINT64_C(1),local159);
    U tmp377 = tmp375 / divsafe(tmp376);
    return tmp377;
}
static U fn_limit12(bool local163, U local164) {
    bool v0=local163;
    U v1=local164;
    U v2=UINT64_C(2000);
    U v3=UINT64_C(1568);
    U v4=v0?v3:v2;
    U v5=UINT64_C(1);
    bool v6=v1==v5;
    U v7=UINT64_C(1536);
    U v8=UINT64_C(1728);
    U v9=v0?v8:v7;
    U v10=v6?v9:v4;
    U v11=UINT64_C(2);
    bool v12=v1==v11;
    U v13=UINT64_C(1792);
    U v14=UINT64_C(1056);
    U v15=v0?v14:v13;
    U v16=v12?v15:v10;
    return v16;
}
static U fn_padding12(U local166, bool local167, U local168) {
    U tmp378 = fn_context12(local166,local167);
    U local169 = tmp378;
    bool tmp379 = local168 == UINT64_C(1);
    if(tmp379) {
        U tmp380 = fn_context(local166);
        U tmp381 = tmp380 + UINT64_C(128);
        U tmp382 = least(UINT64_C(1024),tmp381);
        local169 = tmp382;
    }
    bool tmp383 = local168 == UINT64_C(2);
    if(tmp383) {
        U tmp384 = fn_context(local166);
        U tmp385 = tmp384 + UINT64_C(256);
        U tmp386 = least(UINT64_C(1024),tmp385);
        local169 = tmp386;
    }
    return local169;
}
static bool fn_doubt12(bool local170, U local171, U local172, bool local173, double local174, bool local175) {
    bool tmp387 = local170;
    if(tmp387) {
        bool tmp388 = !local175;
        tmp387 = tmp388;
    }
    bool tmp389 = tmp387;
    if(tmp389) {
        tmp389 = local173;
    }
    bool tmp390 = tmp389;
    if(tmp390) {
        bool tmp391 = local171 >= UINT64_C(800);
        tmp390 = tmp391;
    }
    bool tmp392 = tmp390;
    if(tmp392) {
        bool tmp393 = local172 > UINT64_C(0);
        tmp392 = tmp393;
    }
    bool tmp394 = tmp392;
    if(tmp394) {
        bool tmp395 = local172 <= UINT64_C(7);
        bool tmp396 = tmp395;
        if(!tmp396) {
            bool tmp397 = local172 <= UINT64_C(10);
            bool tmp398 = tmp397;
            if(tmp398) {
                double tmp399 = finite_result(0.0 - 1.5);
                bool tmp400 = local174 < tmp399;
                tmp398 = tmp400;
            }
            tmp396 = tmp398;
        }
        tmp394 = tmp396;
    }
    bool tmp401 = tmp394;
    if(tmp401) {
        double tmp402 = finite_result(0.0 - 1.25);
        bool tmp403 = local174 < tmp402;
        tmp401 = tmp403;
    }
    return tmp401;
}
static bool fn_accept13(double local176, double local177, double local178, U local179, U local180) {
    double local181 = 0.16;
    bool tmp404 = local179 != local180;
    if(tmp404) {
        local181 = 0.38;
    }
    double tmp405 = finite_result(local177 + local178);
    double tmp406 = finite_result(local176 + local181);
    bool tmp407 = tmp405 > tmp406;
    return tmp407;
}
static bool fn_missing13(bool local182, U local183, U local184, U local185) {
    bool v0=local182;
    U v1=local183;
    U v2=local184;
    U v3=local185;
    bool v4=!v0;
    U v5=UINT64_C(525);
    bool v6=v1>=v5;
    bool v7=v4&&v6;
    U v8=UINT64_C(11);
    bool v9=v2>=v8;
    bool v10=v7&&v9;
    U v11=UINT64_C(2);
    U v12=v3*v11;
    U v13=UINT64_C(3);
    U v14=v12+v13;
    bool v15=v14<v2;
    bool v16=v10&&v15;
    return v16;
}
static U fn_pad13(U local186, bool local187, U local188, bool local189) {
    U tmp408 = fn_padding12(local186,local187,local188);
    U local190 = tmp408;
    bool tmp409 = !local189;
    bool tmp410 = tmp409;
    if(tmp410) {
        bool tmp411 = local188 == UINT64_C(0);
        tmp410 = tmp411;
    }
    if(tmp410) {
        U local191 = UINT64_C(32);
        if(local187) {
            local191 = UINT64_C(64);
        }
        U tmp412 = local190 + local191;
        U tmp413 = least(UINT64_C(1024),tmp412);
        local190 = tmp413;
    }
    return local190;
}
static bool fn_tail13(bool local192, U local193, U local194, U local195, double local196) {
    bool tmp414 = local192;
    if(tmp414) {
        bool tmp415 = local193 >= UINT64_C(1000);
        tmp414 = tmp415;
    }
    bool tmp416 = tmp414;
    if(tmp416) {
        bool tmp417 = local194 >= UINT64_C(18);
        tmp416 = tmp417;
    }
    bool tmp418 = tmp416;
    if(tmp418) {
        bool tmp419 = local195 >= UINT64_C(4);
        tmp418 = tmp419;
    }
    bool tmp420 = tmp418;
    if(tmp420) {
        U tmp421 = local195 * UINT64_C(2);
        U tmp422 = tmp421 + UINT64_C(4);
        bool tmp423 = tmp422 < local194;
        tmp420 = tmp423;
    }
    bool tmp424 = tmp420;
    if(tmp424) {
        double tmp425 = finite_result(0.0 - 0.16);
        bool tmp426 = local196 > tmp425;
        tmp424 = tmp426;
    }
    return tmp424;
}
static U fn_onset14(bool local197, U local198, U local199, U local200) {
    bool v0=local197;
    U v1=local198;
    U v2=local199;
    U v3=local200;
    U v4=UINT64_C(0);
    bool v5=!v0;
    bool v6=v1==v4;
    bool v7=v5&&v6;
    U v8=UINT64_C(2);
    U v9=v3*v8;
    U v10=UINT64_C(8);
    U v11=v2+v10;
    bool v12=v9>=v11;
    bool v13=v7&&v12;
    U v14=v13?v10:v4;
    bool v15=v1==v8;
    bool v16=v5&&v15;
    U v17=UINT64_C(20);
    U v18=v2+v17;
    bool v19=v9>=v18;
    bool v20=v16&&v19;
    U v21=v20?v17:v14;
    return v21;
}
static double fn_hint14(U local202) {
    double local203 = 0.8;
    bool tmp427 = local202 < UINT64_C(4);
    if(tmp427) {
        local203 = 0.35;
    }
    return local203;
}
static U fn_guard15(U local204) {
    U tmp428 = local204 + UINT64_C(159);
    U tmp429 = tmp428 / divsafe(UINT64_C(160));
    U tmp430 = tmp429 + UINT64_C(4);
    U tmp431 = tmp430 * UINT64_C(160);
    return tmp431;
}
static U fn_bucket15(U local205, bool local206, bool local207) {
    U tmp432 = fn_pad13(local205,local206,UINT64_C(0),local207);
    U local208 = tmp432;
    if(local207) {
        U tmp433 = local208 + UINT64_C(2048);
        local208 = tmp433;
    }
    return local208;
}
static bool fn_split15(U local209, bool local210) {
    U v0=local209;
    bool v1=local210;
    U v2=UINT64_C(420);
    bool v3=v0>=v2;
    bool v4=v1&&v3;
    return v4;
}
int main(int argc,char **argv) {
    ac=argc-1; av=argv+1;
    U tmp434 = fn_guard15(UINT64_C(1));
    bool tmp435 = tmp434 != UINT64_C(800);
    bool tmp436 = tmp435;
    if(!tmp436) {
        U tmp437 = fn_bucket15(UINT64_C(100),false,true);
        bool tmp438 = tmp437 <= UINT64_C(2048);
        tmp436 = tmp438;
    }
    bool tmp439 = tmp436;
    if(!tmp439) {
        bool tmp440 = fn_split15(UINT64_C(300),true);
        tmp439 = tmp440;
    }
    if(tmp439) {
        output(UINT64_C(0));
    }
    U tmp441 = fn_onset14(true,UINT64_C(0),UINT64_C(1000),UINT64_C(512));
    U tmp442 = tmp441 + UINT64_C(1);
    bool tmp443 = tmp442 == UINT64_C(1);
    bool tmp444 = tmp443;
    if(tmp444) {
        double tmp445 = fn_hint14(UINT64_C(4));
        bool tmp446 = tmp445 > 1.0;
        tmp444 = tmp446;
    }
    if(tmp444) {
        output(UINT64_C(1));
    }
    bool tmp447 = fn_tail13(false,UINT64_C(1200),UINT64_C(24),UINT64_C(7),0.0);
    if(tmp447) {
        output(UINT64_C(1));
    }
    U tmp448 = fn_pad13(UINT64_C(780),false,UINT64_C(0),false);
    bool tmp449 = tmp448 == UINT64_C(0);
    if(tmp449) {
        output(UINT64_C(0));
    }
    bool tmp450 = fn_missing13(true,UINT64_C(1300),UINT64_C(20),UINT64_C(5));
    if(tmp450) {
        output(UINT64_C(0));
    }
    bool tmp451 = fn_accept13(0.0,0.0,0.0,UINT64_C(1),UINT64_C(2));
    if(tmp451) {
        output(UINT64_C(0));
    }
    double tmp452 = finite_result(0.0 - 1.9);
    bool tmp453 = fn_doubt12(false,UINT64_C(1000),UINT64_C(1),true,tmp452,false);
    if(tmp453) {
        output(UINT64_C(0));
    }
    U tmp454 = fn_limit12(true,UINT64_C(2));
    U tmp455 = fn_padding12(tmp454,false,UINT64_C(1));
    bool tmp456 = tmp455 > UINT64_C(1024);
    if(tmp456) {
        output(UINT64_C(0));
    }
    U tmp457 = fn_context12(UINT64_C(1024),false);
    U tmp458 = fn_context12(UINT64_C(1024),true);
    bool tmp459 = tmp457 > tmp458;
    bool tmp460 = tmp459;
    if(!tmp460) {
        U tmp461 = fn_error12(UINT64_C(10),UINT64_C(1),UINT64_C(1),UINT64_C(0));
        bool tmp462 = tmp461 != UINT64_C(200000);
        tmp460 = tmp462;
    }
    if(tmp460) {
        output(UINT64_C(0));
    }
    U tmp463 = fn_batch_limit(false);
    U tmp464 = fn_cache_offset10(UINT64_C(2),tmp463,true);
    bool tmp465 = tmp464 > UINT64_C(8388608);
    if(tmp465) {
        output(UINT64_C(0));
    }
    D tmp466 = input(UINT64_C(0));
    D local211 = tmp466;
    U tmp467 = local211.n;
    U tmp468 = tmp467 + UINT64_C(319);
    U tmp469 = tmp468 / divsafe(UINT64_C(320));
    static Array tmp470; Array local212=make_array(&tmp470,tmp469,UINT64_C(0));
    U tmp471 = fn_energy(local211,local212);
    U local213 = tmp471;
    static Array tmp472; Array local214=make_array(&tmp472,local213,UINT64_C(0));
    U tmp473 = fn_timeline(local212,local214);
    U local215 = tmp473;
    U tmp474 = fn_capacity13(local213);
    static Array tmp475; Array local216=make_array(&tmp475,tmp474,UINT64_C(0));
    U tmp476 = fn_capacity13(local213);
    static Array tmp477; Array local217=make_array(&tmp477,tmp476,UINT64_C(0));
    U tmp478 = fn_plan(local212,UINT64_C(1200),UINT64_C(2000),local216,local217);
    U local218 = tmp478;
    _Alignas(64) U tmp479[1]={0}; Array local219={tmp479,1};
    _Alignas(64) U tmp480[2]={0}; Array local220={tmp480,2};
    _Alignas(64) U tmp481[1]={0}; Array local221={tmp481,1};
    U tmp482 = fn_decode(local219,local211,local220,local221);
    U local222 = tmp482;
    _Alignas(64) U tmp483[96]={0}; Array local223={tmp483,96};
    U tmp484 = fn_schedule(true,local223);
    U local224 = tmp484;
    static Array tmp485; Array local225=make_array(&tmp485,UINT64_C(51864),UINT64_C(0));
    U tmp486 = fn_policy(local219,local225);
    U local226 = tmp486;
    static Array tmp487; Array local227=make_array(&tmp487,UINT64_C(51864),UINT64_C(0));
    U tmp488 = fn_pick(local227,local225,true);
    U local228 = tmp488;
    U tmp489 = fn_compact(local219,local221);
    U local229 = tmp489;
    U tmp490 = fn_context(local213);
    U local230 = tmp490;
    bool tmp491 = fn_compatible9(local213,local213);
    bool tmp492 = tmp491;
    if(tmp492) {
        U tmp493 = fn_forks9(UINT64_C(20),UINT64_C(5),false);
        bool tmp494 = tmp493 == UINT64_C(2);
        tmp492 = tmp494;
    }
    bool tmp495 = tmp492;
    if(tmp495) {
        bool tmp496 = fn_review9(UINT64_C(1000),UINT64_C(30),0.0,false);
        bool tmp497 = !tmp496;
        tmp495 = tmp497;
    }
    bool tmp498 = tmp495;
    if(tmp498) {
        bool tmp499 = fn_revise9(0.0,1.0,UINT64_C(10),UINT64_C(11));
        tmp498 = tmp499;
    }
    if(tmp498) {
        setval(local221,UINT64_C(0),UINT64_C(1));
    }
    bool tmp500 = fn_looped(local219);
    bool tmp501 = !tmp500;
    bool tmp502 = tmp501;
    if(tmp502) {
        bool tmp503 = fn_branch(0.5,UINT64_C(5),UINT64_C(4));
        tmp502 = tmp503;
    }
    bool tmp504 = tmp502;
    if(tmp504) {
        bool tmp505 = fn_rerank(0.0,1.0,0.0,true);
        tmp504 = tmp505;
    }
    if(tmp504) {
        setval(local221,UINT64_C(0),UINT64_C(1));
    }
    bool tmp506 = fn_bed(local212);
    bool tmp507 = tmp506;
    if(tmp507) {
        bool tmp508 = fn_sparse(local230,local229,UINT64_C(10));
        tmp507 = tmp508;
    }
    if(tmp507) {
        setval(local221,UINT64_C(0),UINT64_C(1));
    }
    bool tmp509 = fn_retry(local230,local229,false);
    if(tmp509) {
        setval(local221,UINT64_C(0),local229);
    }
    U tmp510 = fn_reader_block(local213);
    bool tmp511 = tmp510 <= UINT64_C(192000);
    bool tmp512 = tmp511;
    if(tmp512) {
        bool tmp513 = local215 <= local213;
        tmp512 = tmp513;
    }
    bool tmp514 = tmp512;
    if(tmp514) {
        U tmp515 = fn_advance_count(local218,false);
        U tmp516 = fn_batch_limit(true);
        bool tmp517 = tmp515 <= tmp516;
        tmp514 = tmp517;
    }
    bool tmp518 = tmp514;
    if(tmp518) {
        bool tmp519 = local224 > UINT64_C(0);
        tmp518 = tmp519;
    }
    bool tmp520 = tmp518;
    if(tmp520) {
        bool tmp521 = local226 > local228;
        tmp520 = tmp521;
    }
    bool tmp522 = tmp520;
    if(tmp522) {
        bool tmp523 = local222 == UINT64_C(0);
        tmp522 = tmp523;
    }
    bool tmp524 = tmp522;
    if(tmp524) {
        bool tmp525 = fn_accept(0.0,0.0);
        tmp524 = tmp525;
    }
    if(tmp524) {
        output(local218);
    }
    U tmp526 = UINT64_C(0);
    U tmp527 = local218;
    for(U local231=tmp526;local231<tmp527;local231++) {
        U tmp528 = getval(local217,local231);
        U local232 = tmp528;
        U tmp529 = getval(local216,local232);
        output(tmp529);
        U tmp530 = local232 + UINT64_C(1);
        U tmp531 = getval(local216,tmp530);
        output(tmp531);
    }
    return fflush(stdout) || ferror(stdout) ? 1 : 0;
}
