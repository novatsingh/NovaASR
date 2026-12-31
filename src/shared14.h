// One INT8 vocabulary head and lossless per-row input embedding corrections.
// Disk and device layout after the 8-byte signature and count:
// float scales[V], uint32 starts[V+1], uint32 overrides[count].
// Each override encodes (channel << 8) | original byte. Zero edits share the head.
static unsigned *delta14;
static unsigned nedit14;
static U deltaBytes14(unsigned count){return (2ULL*VOC+1+count)*4;}
static unsigned *read_delta14(FILE*f,U bytes){
 unsigned hdr[2];
 if(fread(hdr,4,2,f)!=2||hdr[0]!=0x34314453||hdr[1]>VOC*DIM||bytes!=8+deltaBytes14(hdr[1]))fail("Invalid shared vocabulary");
 nedit14=hdr[1];
 U len=deltaBytes14(nedit14);unsigned *x=mem(len);
 if(fread(x,1,len,f)!=len)fail("Truncated shared vocabulary");
 unsigned *a=x+VOC,*v=a+VOC+1;
 if(a[0]||a[VOC]!=nedit14)fail("Invalid embedding row table");
 for(int j=0;j<VOC;j++){
  if(a[j+1]<a[j]||a[j+1]>nedit14||a[j+1]-a[j]>DIM)fail("Bad embedding offsets");
  for(unsigned k=a[j];k<a[j+1];k++)
   if((v[k]>>8)>=DIM||(k>a[j]&&(v[k]>>8)<=(v[k-1]>>8)))fail("Bad embedding patch");
 }
 return x;
}
#ifdef REFERENCE
static const signed char *lookup10(int id){
 if((unsigned)id>=VOC)fail("Decoder token outside vocabulary");
 const unsigned *start=delta14+VOC,*patch=start+VOC+1;
 const signed char *row=(const signed char*)word+id*DIM;
 if(start[id]==start[id+1])return row;
 static signed char tmp[DIM];
 memcpy(tmp,row,DIM);
 for(unsigned j=start[id];j<start[id+1];j++)tmp[patch[j]>>8]=(signed char)(patch[j]&255);
 return tmp; // CPU token lookup runs in the serial embedding loop.
}
#endif
static void embed9(void){
#ifdef REFERENCE
 embsc=(float*)delta14;selectq();setup11();
#else
 emb9=upload(delta14,deltaBytes14(nedit14));syncgpu();free(delta14);delta14=NULL;
#endif
}
