// Fixed-depth two-path search. Keep encoder outputs and the text prefix KV.
// Later forks run first, so overwriting their cache never damages an earlier prefix.
static int lexical(int tok){
 if(tok<0||tok>=50256)return 0;
 const unsigned short *v=(const unsigned short*)(table.p+offsets[tok]);
 int n=(offsets[tok+1]-offsets[tok])/2;
 if(n<2||v[0]!=288)return 0;
 for(int j=1;j<n;j++)if(!(v[j]>='a'&&v[j]<='z')&&!(v[j]>='A'&&v[j]<='Z'))return 0;
 return n-1;
}
static float prior(int tok){(void)tok;return 0;}
static int letters9(int id){
 if(id<0||id>=50256)return 0;
 const unsigned short *v=(const unsigned short*)(table.p+offsets[id]);
 int n=(offsets[id+1]-offsets[id])/2,first=n&&v[0]==288;
 for(int j=first;j<n;j++)if((v[j]|32)<'a'||(v[j]|32)>'z')return 0;
 return n>first?1+first:0;
}
static void refine(int *tok,int *len,int n,int steps,Stats *st){
 int L=continuous13&&rounds==1?least(3,search_depth):search_depth,passes=0;
 int original[64];memcpy(original,len,n*sizeof(int));
 Trace *first=mem(steps*64*sizeof(Trace));
 Trace *other=mem(steps*64*sizeof(Trace));
 int *branch=mem(steps*64*4);
 int cut[64],where[64][8],count[64]={0};
 readbuf(first,trace,steps*64*sizeof(Trace));
 for(int i=0;i<n;i++){
  if(len[i]<0||len[i]>=steps)continue;
  int unsure=0;
  for(int j=0;j<len[i];j++)if(first[64*j+i].gap<1.5f)unsure++;
  int budget=fn_forks9(len[i],unsure,rounds>1);
  for(int k=0;k<budget;k++){
   float best=2.01f;int choice=-1;
   for(int j=0;j+L<len[i];j++){
    int at=64*j+i;Trace q=first[at];
    if(!fn_branch(q.gap,len[i]-j,L)||q.alt<0||q.alt>=50256)continue;
    int eligible=1;
    for(int a=0;a<k;a++)if(abs(where[i][a]-j)<=L+2)eligible=0;
    if(!eligible)continue;
    // A complete English word token on each side protects spacing and punctuation.
    if(!letters9(q.alt)||letters9(q.alt)!=letters9(tok[at]))continue;
    if(q.gap<best){best=q.gap;choice=j;}
   }
   if(choice<0)break;
   int a=k;while(a&&choice>where[i][a-1]){where[i][a]=where[i][a-1];a--;}
   where[i][a]=choice;count[i]++;passes=most(passes,count[i]);
  }
 }
 for(int k=0;k<passes;k++){
  int cfg[68]={2,0,T,-1},ids[64],b=0;
  memcpy(branch,tok,steps*64*4);
  for(int i=0;i<n;i++)if(k<count[i]){
   int j=cut[i]=where[i][k];ids[b]=i;cfg[4+b++]=j;
   branch[j*64+i]=first[j*64+i].alt;
  }
  if(!b)break;
  sendbuf(tokens,branch,steps*64*4);sendbuf(lanes,ids,b*4);sendbuf(state,cfg,sizeof cfg);
  fillbuf(lengths,255,n*4);fillbuf(logs,0,n*4);
  int depth14=0;
  for(int t=0;t<L;t++){
   replay(b);depth14++;
#ifdef REFERENCE
   // Once both continuations agree on the next two tokens the same
   // suffix will be reused. Stop the whole group only if every row joined.
   if(t==1){
    int joined14=1,*trial14=(int*)tokens;
    for(int r=0;r<b;r++){
     int i=ids[r],idx=64*cut[i]+i;
     if(trial14[idx+64]!=tok[idx+64]||trial14[idx+128]!=tok[idx+128])joined14=0;
    }
    if(joined14)break;
   }
#endif
  }
  syncgpu();readbuf(branch,tokens,steps*64*4);readbuf(other,trace,steps*64*sizeof(Trace));
  st->explored+=b;st->kept+=depth14*b;st->all+=depth14*n;
  for(int r=0;r<b;r++){
   int i=ids[r],at=cut[i]*64+i,stop=least(original[i]-cut[i]-1,L+2);
   float prior_delta=prior(branch[at])-prior(tok[at]);
   float right=-first[at].gap, left=0.f;
   int keep=0,drop=0;
   // Rejoin at the first pair of matching tokens. An alternate word may
   // take one or two more (or fewer) BPE tokens. Preserve the exact suffix.
   for(int j=1;j<=depth14&&!keep;j++){
    int p=at+j*64;
    if(branch[p]<0||branch[p]>=50256)break;
    right+=other[p].score;
    if(j<2)continue;
    for(int r=0;r<5;r++){
     int h=j+(int[]){0,-1,1,-2,2}[r];
     if(h<2||h>stop||tok[at+64*h]!=branch[p]||tok[at+64*(h-1)]!=branch[p-64])continue;
     keep=j-1;drop=h-1;break;
    }
   }
   if(!keep||len[i]+keep-drop>=STEPS)continue;
   for(int h=1;h<=drop+1;h++)left+=first[at+64*h].score;
   if(fn_accept13(left,right,prior_delta,drop,keep)){
    int rest=len[i]-cut[i]-drop;
    if(keep>drop)for(int m=rest-1;m>=0;m--)tok[at+64*(keep+m)]=tok[at+64*(drop+m)];
    if(keep<drop)for(int m=0;m<rest;m++)tok[at+64*(keep+m)]=tok[at+64*(drop+m)];
    for(int j=0;j<keep;j++)tok[at+64*j]=branch[at+64*j];
    len[i]+=keep-drop;st->accepted++;
   }
  }
 }
 free(branch);free(first);free(other);
}
